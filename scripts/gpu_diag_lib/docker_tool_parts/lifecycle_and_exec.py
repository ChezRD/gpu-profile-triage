"""High-level Docker status/warm/down/prune commands, cuobjdump fallback, and session runner."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from ..common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    DOCKER_DIR,
    DOCKER_REUSE_DEFAULT,
    DOCKER_TTL_DEFAULT,
    auto_build_default,
    find_nvidia_bin_optional,
    get_work_tmp_root,
    run_cmd,
)
from .images_and_inspect import (
    docker_daemon_ready,
    inspect_docker_image,
    list_managed_containers,
    reap_stale_containers,
)
from .session import acquire_docker_session
from .specs_and_mounts import MANAGED_IMAGES, MANAGED_LABEL_FILTER, _resolve_targets, compute_context_sha


def docker_status(targets: list[str] | None = None, *, docker_dir: Path | None = None) -> dict[str, Any]:
    """Inspect Docker daemon, skill-managed images (present/missing/stale), and active warm containers."""
    sel = _resolve_targets(targets)
    ddir = (docker_dir or DOCKER_DIR).resolve()
    daemon_ok, daemon_err = docker_daemon_ready()
    reaped = reap_stale_containers(include_running=False, docker_dir=ddir) if daemon_ok else {"removed": [], "skipped_busy": [], "remaining": []}
    images: list[dict[str, Any]] = []
    for t in sel:
        spec = MANAGED_IMAGES[t]
        expected_sha = compute_context_sha(t, docker_dir=ddir)
        info = inspect_docker_image(spec.default_tag) if daemon_ok else {"present": False, "id": None, "size_bytes": 0, "context_sha256": None}
        if not info["present"]:
            state = "missing"
        elif info.get("context_sha256") != expected_sha:
            state = "stale"
        else:
            state = "ready"
        images.append({
            "target": t,
            "image": spec.default_tag,
            "dockerfile": str(ddir / spec.dockerfile),
            "state": state,
            "present": bool(info["present"]),
            "stale": state == "stale",
            "image_id": info.get("id"),
            "size_bytes": info.get("size_bytes", 0),
            "size_mb": round(float(info.get("size_bytes", 0)) / (1024 * 1024), 1),
            "context_sha256": info.get("context_sha256"),
            "expected_sha256": expected_sha,
        })
    containers = list_managed_containers() if daemon_ok else []
    return {
        "kind": "docker_status",
        "daemon_ready": daemon_ok,
        "daemon_error": daemon_err,
        "reuse_default": DOCKER_REUSE_DEFAULT,
        "ttl_default_secs": DOCKER_TTL_DEFAULT,
        "auto_build_default": auto_build_default(),
        "images": images,
        "warm_containers": containers,
        "reaped_dead": reaped["removed"],
    }


def warm_docker_containers(
    targets: list[str] | None = None,
    *,
    mounts: list[Path] | None = None,
    ttl_secs: int | None = None,
    auto_build: bool = True,
    docker_dir: Path | None = None,
) -> dict[str, Any]:
    """Start or reuse named warm pool containers covering the given workspace/mount paths."""
    sel = _resolve_targets(targets)
    req = [p.resolve() for p in (mounts or [Path.cwd()]) if p.exists()]
    started: list[dict[str, Any]] = []
    env_pairs: list[str] = []
    for t in sel:
        with acquire_docker_session(
            t,
            required_paths=req,
            ro_paths=req,
            reuse_mode="pool",
            ttl_secs=ttl_secs,
            auto_build=auto_build,
            docker_dir=docker_dir,
        ) as sess:
            meta = sess.meta()
            started.append(meta)
            if sess.container_id:
                env_pairs.append(f"{sess.image}={sess.container_id[:12]}")
    return {
        "kind": "docker_warm",
        "targets": sel,
        "containers": started,
        "warm_env": ",".join(env_pairs),
    }


def stop_docker_containers(targets: list[str] | None = None) -> dict[str, Any]:
    """Stop and remove active `gpu_triage.managed=1` containers (all or for selected targets)."""
    sel = _resolve_targets(targets) if targets else None
    removed: list[str] = []
    skipped_busy: list[str] = []
    if sel is None:
        r = reap_stale_containers(include_running=True, target=None)
        removed.extend(r["removed"])
        skipped_busy.extend(r["skipped_busy"])
    else:
        for t in sel:
            r = reap_stale_containers(include_running=True, target=t)
            removed.extend(r["removed"])
            skipped_busy.extend(r["skipped_busy"])
    return {
        "kind": "docker_down",
        "removed": removed,
        "skipped_busy": skipped_busy,
        "remaining_count": len(list_managed_containers()),
    }


def prune_docker_resources(*, remove_images: bool = False) -> dict[str, Any]:
    """Remove all managed warm containers and optionally dangling/managed `gpu-triage-*` images."""
    down = stop_docker_containers(None)
    removed_images: list[str] = []
    if remove_images and shutil.which("docker"):
        res = run_cmd(
            ["docker", "images", "--filter", MANAGED_LABEL_FILTER, "--format", "{{.Repository}}:{{.Tag}} {{.ID}}"],
            timeout=20,
        )
        if res.returncode == 0:
            for ln in res.stdout.splitlines():
                parts = ln.strip().split()
                if not parts:
                    continue
                ref = parts[0] if parts[0] != "<none>:<none>" else parts[-1]
                rm = run_cmd(["docker", "rmi", "-f", ref], timeout=30)
                if rm.returncode == 0:
                    removed_images.append(ref)
    return {
        "kind": "docker_prune",
        "removed_containers": down["removed"],
        "skipped_busy": down["skipped_busy"],
        "removed_images": removed_images,
        "remaining_containers": len(list_managed_containers()),
    }


def _facade(name: str, default: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.docker_tool")
    return getattr(mod, name, default) if mod is not None else default


def run_cuobjdump(
    binary_path: Path,
    flags: list[str],
    *,
    timeout: int = 120,
    reuse_mode: str | None = None,
    auto_build: bool | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `cuobjdump` with strict `host -> docker` fallback.

    1. Host first: uses `find_nvidia_bin_optional("cuobjdump")` with zero Docker overhead.
    2. Docker fallback: if `cuobjdump` is absent on host, uses a warm `cuda-modern`
       container (`gpu-triage-cuda-modern:13.4`).
    """
    bin_resolved = Path(binary_path).resolve()
    host_bin = _facade("find_nvidia_bin_optional", find_nvidia_bin_optional)("cuobjdump")
    target = "cuda-modern"
    host_legacy_err: subprocess.CompletedProcess[str] | None = None
    if host_bin:
        host_res = _facade("run_cmd", run_cmd)([host_bin, *flags, str(binary_path)], timeout=timeout)
        if host_res.returncode == 0:
            return host_res
        combined = f"{host_res.stderr or ''}\n{host_res.stdout or ''}"
        if re.search(r"CUDA architecture[^\n]*deprecated|SM[567]\d[^\n]*deprecated", combined, re.IGNORECASE):
            target = "cuda-legacy"
            host_legacy_err = host_res
        else:
            return host_res

    daemon_ok, daemon_err = _facade("docker_daemon_ready", docker_daemon_ready)()
    if not daemon_ok:
        if host_legacy_err is not None:
            return host_legacy_err
        raise RuntimeError(
            "Missing NVIDIA binary 'cuobjdump' on host PATH/CUDA_HOME "
            f"and Docker fallback is unavailable: {daemon_err}"
        )

    eff_auto_build = auto_build_default() if auto_build is None else auto_build
    img_default = CUDA_LEGACY_IMAGE_DEFAULT if target == "cuda-legacy" else CUDA_MODERN_IMAGE_DEFAULT
    if not _facade("inspect_docker_image", inspect_docker_image)(img_default)["present"] and not eff_auto_build:
        if host_legacy_err is not None:
            return host_legacy_err
        raise RuntimeError(
            f"Docker image `{img_default}` is not built and `--no-auto-build` is set "
            f"(build with `gpu_diag.py docker build {target}` or install host `cuobjdump`)."
        )

    work_dir = Path(tempfile.mkdtemp(prefix="gd_cuobj_", dir=str(get_work_tmp_root())))
    try:
        with _facade("acquire_docker_session", acquire_docker_session)(
            target,
            required_paths=[bin_resolved, work_dir],
            rw_paths=[work_dir],
            ro_paths=[bin_resolved],
            reuse_mode=reuse_mode,
            auto_build=auto_build,
        ) as sess:
            from ..file_routing import docker_paths_cfg
            cuda_bin = str(docker_paths_cfg()["cuda_bin_dir"])
            return run_in_docker_session(
                sess,
                f"{cuda_bin}/cuobjdump",
                [*flags, str(bin_resolved)],
                timeout=timeout,
                env={"TMPDIR": str(work_dir)},
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_in_docker_session(
    sess: Any,
    program: str,
    args: list[str],
    *,
    timeout: int = 300,
    env: dict[str, str] | None = None,
    workdir: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute inside a `DockerExecSession` (using `.run` for orphan cleanup, or `.exec_argv` fallback for mocks)."""
    if hasattr(sess, "run"):
        from ..verify_cache import acquire_cpu_slot, is_heavy_exec_program

        if is_heavy_exec_program(program):
            with acquire_cpu_slot(cancel_event=cancel_event):
                if cancel_event is not None:
                    return sess.run(program, args, timeout=timeout, env=env, workdir=workdir, cancel_event=cancel_event)
                return sess.run(program, args, timeout=timeout, env=env, workdir=workdir)
        if cancel_event is not None:
            return sess.run(program, args, timeout=timeout, env=env, workdir=workdir, cancel_event=cancel_event)
        return sess.run(program, args, timeout=timeout, env=env, workdir=workdir)
    cmd = sess.exec_argv(program, args, env=env, workdir=workdir)
    return _facade("run_cmd", run_cmd)(cmd, timeout=timeout, cancel_event=cancel_event)
