"""Docker daemon/image inspection, container reaping, and locked image builds."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from ..common import DOCKER_DIR, auto_build_default, named_lock, run_cmd
from .specs_and_mounts import (
    MANAGED_IMAGES,
    MANAGED_LABEL_FILTER,
    VALID_TARGETS,
    _warm_lock_name,
    compute_context_sha,
    docker_namespace,
)


def docker_daemon_ready() -> tuple[bool, str | None]:
    if not shutil.which("docker"):
        return False, "`docker` CLI not found on PATH."
    try:
        res = run_cmd(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=10)
    except Exception as exc:
        return False, f"docker info failed: {exc}"
    if res.returncode != 0:
        return False, (res.stderr or res.stdout or "docker daemon unreachable").strip()[:200]
    return True, None


def inspect_docker_image(image: str) -> dict[str, Any]:
    """Inspect a local Docker image without pulling."""
    if not shutil.which("docker"):
        return {"present": False, "image": image, "id": None, "size_bytes": 0, "context_sha256": None, "target": None}
    res = run_cmd(["docker", "image", "inspect", image, "--format", "json"], timeout=15)
    if res.returncode != 0 or not res.stdout.strip():
        return {"present": False, "image": image, "id": None, "size_bytes": 0, "context_sha256": None, "target": None}
    try:
        parsed = json.loads(res.stdout)
        obj = parsed[0] if isinstance(parsed, list) and parsed else (parsed if isinstance(parsed, dict) else {})
    except Exception:
        return {"present": False, "image": image, "id": None, "size_bytes": 0, "context_sha256": None, "target": None}
    labels = ((obj.get("Config") or {}).get("Labels") or {})
    return {
        "present": True,
        "image": image,
        "id": str(obj.get("Id") or "")[:19],
        "size_bytes": int(obj.get("Size") or 0),
        "context_sha256": labels.get("gpu_triage.context_sha256"),
        "target": labels.get("gpu_triage.target"),
    }


def _inspect_containers_by_ids(cids: list[str]) -> list[dict[str, Any]]:
    if not cids or not shutil.which("docker"):
        return []
    res = run_cmd(["docker", "inspect", "--format", "json", *cids], timeout=15)
    if res.returncode != 0 or not res.stdout.strip():
        return []
    try:
        arr = json.loads(res.stdout)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for obj in (arr if isinstance(arr, list) else []):
        if not isinstance(obj, dict):
            continue
        state = obj.get("State") or {}
        cfg = obj.get("Config") or {}
        labels = cfg.get("Labels") or {}
        mounts_raw = [m.get("Source") for m in (obj.get("Mounts") or []) if isinstance(m, dict) and m.get("Source")]
        rw_mounts_raw = [
            m.get("Source")
            for m in (obj.get("Mounts") or [])
            if isinstance(m, dict) and m.get("Source") and m.get("RW", True)
        ]
        if not mounts_raw and labels.get("gpu_triage.mounts"):
            mounts_raw = [ln for ln in str(labels["gpu_triage.mounts"]).splitlines() if ln.strip()]
            if "gpu_triage.rw_mounts" in labels:
                rw_mounts_raw = [ln for ln in str(labels["gpu_triage.rw_mounts"]).splitlines() if ln.strip()]
            else:
                rw_mounts_raw = []
        out.append({
            "id": str(obj.get("Id") or "")[:12],
            "full_id": str(obj.get("Id") or ""),
            "name": str(obj.get("Name") or "").lstrip("/"),
            "running": bool(state.get("Running")),
            "status": str(state.get("Status") or "unknown"),
            "image": str(cfg.get("Image") or labels.get("gpu_triage.image") or ""),
            "target": labels.get("gpu_triage.target"),
            "role": labels.get("gpu_triage.role"),
            "namespace": labels.get("gpu_triage.namespace", ""),
            "context_sha256": labels.get("gpu_triage.context_sha256"),
            "uid_gid": labels.get("gpu_triage.uid_gid"),
            "mounts": mounts_raw,
            "rw_mounts": rw_mounts_raw,
        })
    return out


def list_managed_containers(*, target: str | None = None) -> list[dict[str, Any]]:
    """List managed containers in the active namespace (optionally filtered by target)."""
    if not shutil.which("docker"):
        return []
    ns = docker_namespace()
    cmd = ["docker", "ps", "-a", "--no-trunc", "--filter", MANAGED_LABEL_FILTER, "--format", "{{.ID}}"]
    if target:
        cmd.extend(["--filter", f"label=gpu_triage.target={target}"])
    if ns:
        cmd.extend(["--filter", f"label=gpu_triage.namespace={ns}"])
    res = run_cmd(cmd, timeout=15)
    if res.returncode != 0:
        return []
    cids = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    items = _inspect_containers_by_ids(cids)
    if not ns:
        # Default prod namespace must never interfere with isolated test namespaces.
        items = [c for c in items if not (c.get("namespace") or "")]
    return items


def inspect_single_container(cid_or_name: str) -> dict[str, Any] | None:
    items = _inspect_containers_by_ids([cid_or_name])
    return items[0] if items else None


def remove_container_force(cid_or_name: str) -> bool:
    if not shutil.which("docker"):
        return False
    res = run_cmd(["docker", "rm", "-f", cid_or_name], timeout=20)
    return res.returncode == 0


def _facade(name: str, default: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.docker_tool")
    return getattr(mod, name, default) if mod is not None else default


def reap_stale_containers(
    *,
    include_running: bool = False,
    target: str | None = None,
    docker_dir: Path | None = None,
) -> dict[str, Any]:
    """Remove dead/exited/stale managed containers without interrupting busy active `docker exec` pools."""
    _list_fn = _facade("list_managed_containers", list_managed_containers)
    _inspect_img_fn = _facade("inspect_docker_image", inspect_docker_image)
    _rm_fn = _facade("remove_container_force", remove_container_force)
    containers = _list_fn(target=target)
    expected_shas: dict[str, str] = {}
    scan_targets = (target,) if (target and target in VALID_TARGETS) else VALID_TARGETS
    for t in scan_targets:
        try:
            # Compare running pool containers against the currently built image's context SHA
            # (fallback to local context SHA only when image label is missing) so editing a shim
            # before running `docker build` does not cause infinite pool teardown/respawn churn.
            img_info = _inspect_img_fn(MANAGED_IMAGES[t].default_tag)
            img_sha = (img_info or {}).get("context_sha256")
            expected_shas[t] = str(img_sha) if img_sha else compute_context_sha(t, docker_dir=docker_dir)
        except (RuntimeError, OSError):
            pass

    removed: list[str] = []
    skipped_busy: list[str] = []
    remaining: list[dict[str, Any]] = []

    for c in containers:
        c_tgt = c.get("target") or ""
        is_dead = not c["running"]
        is_stale_sha = bool(c_tgt in expected_shas and c.get("context_sha256") and c["context_sha256"] != expected_shas[c_tgt])
        should_remove = is_dead or include_running or (c.get("role") == "pool" and is_stale_sha)
        if not should_remove:
            remaining.append(c)
            continue
        if c["running"] and c.get("role") == "pool" and c_tgt:
            # Avoid tearing down a pool container while another process holds LOCK_SH for active docker exec.
            try:
                with named_lock(_warm_lock_name(c_tgt), shared=False, nonblocking=True):
                    if _rm_fn(c["full_id"] or c["id"]):
                        removed.append(c["name"] or c["id"])
                    else:
                        remaining.append(c)
            except BlockingIOError:
                skipped_busy.append(c["name"] or c["id"])
                remaining.append(c)
        elif c.get("role") == "pool" and c_tgt:
            if c.get("status") == "removing":
                remaining.append(c)
                continue
            try:
                with named_lock(_warm_lock_name(c_tgt), shared=False, nonblocking=True):
                    if _rm_fn(c["full_id"] or c["id"]):
                        removed.append(c["name"] or c["id"])
                    else:
                        remaining.append(c)
            except BlockingIOError:
                skipped_busy.append(c["name"] or c["id"])
                remaining.append(c)
        else:
            if _rm_fn(c["full_id"] or c["id"]):
                removed.append(c["name"] or c["id"])
            else:
                remaining.append(c)

    return {
        "removed": removed,
        "skipped_busy": skipped_busy,
        "remaining": remaining,
    }



def build_docker_image(
    target: str,
    *,
    image_tag: str | None = None,
    no_cache: bool = False,
    build_args: list[str] | None = None,
    timeout_secs: int = 1200,
    docker_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a skill-bundled Docker image with deterministic context SHA-256 label."""
    ok, err = docker_daemon_ready()
    if not ok:
        raise RuntimeError(f"Cannot build Docker image `{target}`: {err}")
    spec = MANAGED_IMAGES[target]
    ddir = (docker_dir or DOCKER_DIR).resolve()
    df = ddir / spec.dockerfile
    tag = image_tag or spec.default_tag
    ctx_sha = compute_context_sha(target, docker_dir=ddir)

    cmd = [
        "docker", "build",
        "--progress=plain",
        "-f", str(df),
        "-t", tag,
        "--build-arg", f"GPU_TRIAGE_CONTEXT_SHA={ctx_sha}",
    ]
    if no_cache:
        cmd.append("--no-cache")
    for ba in (build_args or []):
        cmd.extend(["--build-arg", ba])
    cmd.append(str(ddir))

    t0 = time.monotonic()
    print(f"[gpu_diag] Building Docker image `{tag}` from {df} (context_sha={ctx_sha})...", file=sys.stderr)
    res = run_cmd(cmd, timeout=timeout_secs)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if res.returncode != 0:
        tail = "\n".join(((res.stderr or "") + "\n" + (res.stdout or "")).strip().splitlines()[-25:])
        raise RuntimeError(f"docker build failed for `{tag}` (rc={res.returncode}):\n{tail}")
    info = inspect_docker_image(tag)
    reap_stale_containers(include_running=False, target=target, docker_dir=ddir)
    return {
        "kind": "docker_build",
        "target": target,
        "image": tag,
        "dockerfile": str(df),
        "context_sha256": ctx_sha,
        "size_bytes": info["size_bytes"],
        "elapsed_ms": elapsed_ms,
        "built": True,
    }


def ensure_docker_image(
    target: str,
    *,
    image: str | None = None,
    auto_build: bool | None = None,
    rebuild_stale: bool = False,
    timeout_secs: int = 1200,
    docker_dir: Path | None = None,
) -> dict[str, Any]:
    """Ensure a required Docker image is present locally, auto-building managed images under a lock when missing."""
    if target not in MANAGED_IMAGES:
        raise RuntimeError(f"Unknown Docker target `{target}`.")
    spec = MANAGED_IMAGES[target]
    eff_image = image or spec.default_tag
    is_managed_tag = (eff_image == spec.default_tag)
    eff_auto = auto_build_default() if auto_build is None else bool(auto_build)
    ddir = (docker_dir or DOCKER_DIR).resolve()
    expected_sha = compute_context_sha(target, docker_dir=ddir) if is_managed_tag else None

    info = inspect_docker_image(eff_image)
    stale = bool(
        info["present"]
        and expected_sha is not None
        and info.get("context_sha256") != expected_sha
    )
    if info["present"] and (not stale or not rebuild_stale):
        if stale:
            print(
                f"[gpu_diag] Notice: image `{eff_image}` context_sha={info.get('context_sha256')} != {expected_sha}; "
                f"run `python3 gpu_diag.py docker build {target}` to refresh.",
                file=sys.stderr,
            )
        return {
            "target": target,
            "image": eff_image,
            "present": True,
            "built": False,
            "stale": stale,
            "context_sha256": info.get("context_sha256"),
            "expected_sha256": expected_sha,
            "size_bytes": info["size_bytes"],
        }

    if not is_managed_tag:
        raise RuntimeError(
            f"Custom Docker image `{eff_image}` is not present locally. "
            f"Pull/build it manually or omit the override to use managed `{spec.default_tag}`."
        )
    if not eff_auto:
        reason = "stale" if stale else "missing"
        raise RuntimeError(
            f"Managed Docker image `{eff_image}` is {reason} and auto-build is disabled. "
            f"Run: `python3 gpu_diag.py docker build {target}`."
        )

    with named_lock(f"docker-build-{target}", shared=False):
        # Double-checked locking: another process may have finished building while we waited.
        info2 = inspect_docker_image(eff_image)
        stale2 = bool(
            info2["present"]
            and expected_sha is not None
            and info2.get("context_sha256") != expected_sha
        )
        if info2["present"] and (not stale2 or not rebuild_stale):
            return {
                "target": target,
                "image": eff_image,
                "present": True,
                "built": False,
                "stale": stale2,
                "context_sha256": info2.get("context_sha256"),
                "expected_sha256": expected_sha,
                "size_bytes": info2["size_bytes"],
            }
        b = build_docker_image(target, image_tag=eff_image, timeout_secs=timeout_secs, docker_dir=ddir)
        return {
            "target": target,
            "image": eff_image,
            "present": True,
            "built": True,
            "stale": False,
            "context_sha256": b["context_sha256"],
            "expected_sha256": expected_sha,
            "size_bytes": b["size_bytes"],
        }

