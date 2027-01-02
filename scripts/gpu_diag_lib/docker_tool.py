"""Self-contained Docker image lifecycle, warm container pooling, RAII sessions, and zero-garbage reaping.

Design:
- Manages three lightweight skill-bundled images (`faial`, `cuda-legacy`, `cuda-modern`) built from `<skill>/docker/`.
- Stamps every built image with `gpu_triage.context_sha256` (SHA-256 of Dockerfile + context assets) to detect staleness.
- Reuses at most ONE warm detached container per target (`gpu-triage-warm-<target>-<uid>`) via `docker exec -i` with:
  * strict mounted-root coverage checks (every required path must lie under a mounted root),
  * cross-process RW locking (`LOCK_SH` during concurrent `exec`, `LOCK_EX | LOCK_NB` for replace, clean RAII fallback),
  * hard self-destruct TTL (`--rm --init --entrypoint /bin/sleep <img > <ttl>`),
  * `-u uid:gid` and isolated per-exec `TMPDIR` (zero root files, zero container overlay accumulation),
  * automatic reaping of dead/exited/stale managed containers and explicit `docker down` / `docker prune`.
"""
from __future__ import annotations

import atexit
import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Self

from .common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    DOCKER_DIR,
    DOCKER_REUSE_DEFAULT,
    DOCKER_TTL_DEFAULT,
    FAIAL_DOCKER_IMAGE_DEFAULT,
    SignalInterrupted,
    auto_build_default,
    find_nvidia_bin_optional,
    get_work_tmp_root,
    named_lock,
    run_cmd,
)

MANAGED_LABEL_KEY = "gpu_triage.managed"
MANAGED_LABEL_FILTER = f"label={MANAGED_LABEL_KEY}=1"
VALID_TARGETS = ("faial", "cuda-legacy", "cuda-modern")
VALID_REUSE_MODES = ("pool", "session", "none")


@dataclasses.dataclass(frozen=True)
class ManagedImageSpec:
    target: str
    default_tag: str
    dockerfile: str
    extra_hash_paths: tuple[str, ...] = ()
    description: str = ""


MANAGED_IMAGES: dict[str, ManagedImageSpec] = {
    "faial": ManagedImageSpec(
        target="faial",
        default_tag=FAIAL_DOCKER_IMAGE_DEFAULT,
        dockerfile="Dockerfile.faial",
        extra_hash_paths=("faial_shims",),
        description="Patched Faial static DRF/BC/UA/Sync analyzer + official tree-sitter CLI (tree-sitter-cuda) with CUDA 12.x/13.x shims",
    ),
    "cuda-legacy": ManagedImageSpec(
        target="cuda-legacy",
        default_tag=CUDA_LEGACY_IMAGE_DEFAULT,
        dockerfile="Dockerfile.cuda-legacy",
        extra_hash_paths=(),
        description="Minimal CUDA 12.4 nvcc + cuobjdump compiler for legacy SM targets (sm_61, sm_70)",
    ),
    "cuda-modern": ManagedImageSpec(
        target="cuda-modern",
        default_tag=CUDA_MODERN_IMAGE_DEFAULT,
        dockerfile="Dockerfile.cuda-modern",
        extra_hash_paths=(),
        description="Minimal modern CUDA nvcc + cuobjdump compiler (--docker-modern or nvcc-less hosts)",
    ),
}


def current_uid_gid() -> str:
    return f"{os.getuid()}:{os.getgid()}"


def resolve_dynamic_cpu_budget(*, default_cap: int = 4) -> int:
    """Resolve dynamic intra-process worker budget from `GPU_TRIAGE_JOBS` or `GPU_TRIAGE_ACTIVE_WORKERS_FILE`."""
    raw_env = os.environ.get("GPU_TRIAGE_JOBS", "").strip()
    if raw_env:
        try:
            return max(1, int(raw_env))
        except ValueError:
            pass
    cpus = os.cpu_count() or 1
    active_file = os.environ.get("GPU_TRIAGE_ACTIVE_WORKERS_FILE", "").strip()
    if active_file:
        try:
            active = max(1, int(Path(active_file).read_text(encoding="utf-8").strip()))
            return max(1, min(int(default_cap), max(1, cpus // active)))
        except (OSError, ValueError):
            pass
    return max(1, min(int(default_cap), cpus))


def resolve_jobs(jobs: int | None = None, *, default_cap: int = 4) -> int:
    """Resolve effective intra-command worker count (`--jobs` -> `GPU_TRIAGE_JOBS` -> dynamic active-worker budget)."""
    if jobs is not None:
        return max(1, int(jobs))
    return resolve_dynamic_cpu_budget(default_cap=default_cap)


def resolve_fail_fast(fail_fast: bool | None = None) -> bool:
    """Resolve early-exit policy (`--fail-fast` -> `GPU_TRIAGE_FAIL_FAST=1|true|yes|on` -> False)."""
    if fail_fast is not None:
        return bool(fail_fast)
    raw = os.environ.get("GPU_TRIAGE_FAIL_FAST", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def docker_namespace() -> str:
    """Return optional sanitized pool namespace from `GPU_TRIAGE_DOCKER_NAMESPACE` (empty = default prod pool)."""
    raw = os.environ.get("GPU_TRIAGE_DOCKER_NAMESPACE", "").strip().lower()
    if not raw:
        return ""
    cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in ("-", "_"))[:24]
    return cleaned


def warm_container_name(target: str) -> str:
    ns = docker_namespace()
    if ns:
        return f"gpu-triage-warm-{ns}-{target}-{os.getuid()}"
    return f"gpu-triage-warm-{target}-{os.getuid()}"


def _warm_lock_name(target: str) -> str:
    ns = docker_namespace()
    return f"docker-warm-{ns}-{target}" if ns else f"docker-warm-{target}"


def format_bind_mount(host_path: Path, readonly: bool = False) -> str:
    s = str(host_path)
    if ":" in s or "," in s:
        raise RuntimeError(f"Bind-mount path contains forbidden `:` or `,`: `{s}`")
    if readonly:
        return f"type=bind,src={s},dst={s},readonly"
    return f"type=bind,src={s},dst={s}"


def dedup_mount_roots(paths: list[Path]) -> list[Path]:
    """Canonicalize and deduplicate mount roots, dropping child paths covered by an ancestor directory."""
    norm: list[Path] = []
    for raw in paths:
        p = raw.resolve() if raw.exists() else raw
        d = p if p.is_dir() else p.parent
        if d == Path("/"):
            continue
        if d.exists():
            norm.append(d)
    norm.sort(key=lambda x: (len(x.parts), str(x)))
    kept: list[Path] = []
    for cand in norm:
        if any(cand == parent or cand.is_relative_to(parent) for parent in kept):
            continue
        kept.append(cand)
    return kept


def find_workspace_root(start: Path) -> Path | None:
    """Locate project workspace root (preferring `.git` root, else parent of `src`/`csrc`)."""
    cur = start.resolve() if start.exists() else start
    if cur.is_file():
        cur = cur.parent
    fallback: Path | None = None
    for cand in (cur, *cur.parents):
        if cand == Path("/"):
            break
        if (cand / ".git").exists():
            return cand
        if fallback is None and cand.name in ("src", "csrc") and cand.parent != Path("/"):
            fallback = cand.parent
    return fallback


def paths_covered_by_roots(required_paths: list[Path], mounted_roots: list[Path]) -> bool:
    """Return True iff every required path lies inside at least one mounted root."""
    if not mounted_roots:
        return False
    canon_roots = [r.resolve() if r.exists() else r for r in mounted_roots]
    for p in required_paths:
        cp = p.resolve() if p.exists() else p
        if not any(cp == r or cp.is_relative_to(r) for r in canon_roots):
            return False
    return True


def resolve_env_exec_container(
    image: str,
    *,
    exec_env: str | None = None,
    warm_env: str | None = None,
) -> str | None:
    """Resolve explicit warm container ID from `GPU_TRIAGE_DOCKER_EXEC_CONTAINER` or `GPU_TRIAGE_DOCKER_WARM_CONTAINERS`."""
    raw = exec_env if exec_env is not None else os.environ.get("GPU_TRIAGE_DOCKER_EXEC_CONTAINER", "")
    if not raw.strip():
        raw = warm_env if warm_env is not None else os.environ.get("GPU_TRIAGE_DOCKER_WARM_CONTAINERS", "")
    trimmed = raw.strip()
    if not trimmed:
        return None
    if "=" not in trimmed:
        return trimmed
    for entry in trimmed.split(","):
        if "=" not in entry:
            continue
        img_k, cid_v = entry.split("=", 1)
        if img_k.strip() == image and cid_v.strip():
            return cid_v.strip()
    return None


def compute_context_sha(target: str, *, docker_dir: Path | None = None) -> str:
    """Compute deterministic 16-hex SHA-256 over a target's Dockerfile and any bundled context files."""
    if target not in MANAGED_IMAGES:
        raise RuntimeError(f"Unknown Docker target `{target}` (expected {', '.join(VALID_TARGETS)}).")
    spec = MANAGED_IMAGES[target]
    ddir = (docker_dir or DOCKER_DIR).resolve()
    df = ddir / spec.dockerfile
    if not df.is_file():
        raise RuntimeError(f"Missing skill Dockerfile: `{df}`")
    h = hashlib.sha256()
    h.update(f"FILE:{spec.dockerfile}\n".encode())
    h.update(df.read_bytes())
    for rel in spec.extra_hash_paths:
        ep = ddir / rel
        if ep.is_file():
            h.update(f"\nFILE:{rel}\n".encode())
            h.update(ep.read_bytes())
        elif ep.is_dir():
            for child in sorted(p for p in ep.rglob("*") if p.is_file()):
                rpath = child.relative_to(ddir).as_posix()
                h.update(f"\nFILE:{rpath}\n".encode())
                h.update(child.read_bytes())
        else:
            raise RuntimeError(f"Missing required Docker build asset: `{ep}`")
    return h.hexdigest()[:16]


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


def reap_stale_containers(
    *,
    include_running: bool = False,
    target: str | None = None,
    docker_dir: Path | None = None,
) -> dict[str, Any]:
    """Remove dead/exited/stale managed containers without interrupting busy active `docker exec` pools."""
    containers = list_managed_containers(target=target)
    expected_shas: dict[str, str] = {}
    scan_targets = (target,) if (target and target in VALID_TARGETS) else VALID_TARGETS
    for t in scan_targets:
        try:
            # Compare running pool containers against the currently built image's context SHA
            # (fallback to local context SHA only when image label is missing) so editing a shim
            # before running `docker build` does not cause infinite pool teardown/respawn churn.
            img_info = inspect_docker_image(MANAGED_IMAGES[t].default_tag)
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
                    if remove_container_force(c["full_id"] or c["id"]):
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
                    if remove_container_force(c["full_id"] or c["id"]):
                        removed.append(c["name"] or c["id"])
                    else:
                        remaining.append(c)
            except BlockingIOError:
                skipped_busy.append(c["name"] or c["id"])
                remaining.append(c)
        else:
            if remove_container_force(c["full_id"] or c["id"]):
                removed.append(c["name"] or c["id"])
            else:
                remaining.append(c)

    return {
        "removed": removed,
        "skipped_busy": skipped_busy,
        "remaining": remaining,
    }


def _resolve_targets(targets: list[str] | None) -> list[str]:
    if not targets or "all" in targets:
        return list(VALID_TARGETS)
    out: list[str] = []
    for t in targets:
        if t not in MANAGED_IMAGES:
            raise RuntimeError(f"Unknown Docker target `{t}` (expected {', '.join(VALID_TARGETS)}, or all).")
        if t not in out:
            out.append(t)
    return out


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


def _start_detached_warm_container(
    *,
    target: str,
    image: str,
    context_sha: str,
    role: str,
    rw_roots: list[Path],
    ro_roots: list[Path],
    ttl_secs: int,
    name: str | None = None,
) -> tuple[str, list[Path]]:
    uid_gid = current_uid_gid()
    all_roots = dedup_mount_roots([*rw_roots, *ro_roots])
    effective_rw = dedup_mount_roots(rw_roots)
    effective_ro = [
        r for r in dedup_mount_roots(ro_roots)
        if not any(r == rw or r.is_relative_to(rw) for rw in effective_rw)
    ]
    mounts_label = "\n".join(str(p) for p in all_roots)
    rw_mounts_label = "\n".join(str(p) for p in effective_rw)

    ns = docker_namespace()
    cmd = [
        "docker", "run",
        "-d", "--rm", "--init",
        "-u", uid_gid,
        "--label", f"{MANAGED_LABEL_KEY}=1",
        "--label", f"gpu_triage.role={role}",
        "--label", f"gpu_triage.target={target}",
        "--label", f"gpu_triage.image={image}",
        "--label", f"gpu_triage.context_sha256={context_sha}",
        "--label", f"gpu_triage.uid_gid={uid_gid}",
        "--label", f"gpu_triage.mounts={mounts_label}",
        "--label", f"gpu_triage.rw_mounts={rw_mounts_label}",
    ]
    if ns:
        cmd.extend(["--label", f"gpu_triage.namespace={ns}"])
    if name:
        cmd.extend(["--name", name])
    for m in effective_rw:
        cmd.extend(["--mount", format_bind_mount(m, readonly=False)])
    for m in effective_ro:
        cmd.extend(["--mount", format_bind_mount(m, readonly=True)])
    # Keep PID 1 alive for at least `ttl_secs`, and never exit mid-command while any
    # `docker exec` tagged with `GPU_TRIAGE_EXEC_ID=` is still running inside the container.
    keepalive_sh = (
        'ttl="$1"; '
        'end=$(( $(date +%s) + ttl )); '
        'while :; do '
        'sleep 5; '
        'now=$(date +%s); '
        'if [ "$now" -ge "$end" ]; then '
        'busy=0; '
        'for f in /proc/[0-9]*/environ; do '
        'p=${f#/proc/}; p=${p%/environ}; '
        '[ "$p" = "$$" ] || [ "$p" = "1" ] && continue; '
        'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -q "^GPU_TRIAGE_EXEC_ID="; then busy=1; break; fi; '
        'done; '
        '[ "$busy" = "0" ] && exit 0; '
        'fi; '
        'done'
    )
    cmd.extend(["--entrypoint", "/bin/sh", image, "-c", keepalive_sh, "gpu_triage_warm", str(max(30, int(ttl_secs)))])

    res = run_cmd(cmd, timeout=30)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Failed to start warm Docker container for `{image}`: {(res.stderr or res.stdout).strip()[:300]}")
    return res.stdout.strip().splitlines()[0].strip(), all_roots


class DockerExecSession:
    """Context manager providing zero-churn `docker exec -i` over a warm pool or RAII session container."""

    def __init__(
        self,
        *,
        target: str,
        image: str,
        reuse_mode: str,
        container_id: str | None,
        container_reused: bool,
        role: str,
        mounted_roots: list[Path],
        rw_roots: list[Path],
        ro_roots: list[Path],
        lock_cm: Any = None,
        owns_container: bool = False,
        is_managed_image: bool | None = None,
    ) -> None:
        self.target = target
        self.image = image
        self.reuse_mode = reuse_mode
        self.container_id = container_id
        self.container_reused = container_reused
        self.role = role
        self.mounted_roots = mounted_roots
        self.rw_roots = rw_roots
        self.ro_roots = ro_roots
        self._lock_cm = lock_cm
        self._owns_container = owns_container
        self.is_managed_image = (
            bool(is_managed_image)
            if is_managed_image is not None
            else (target in MANAGED_IMAGES and image == MANAGED_IMAGES[target].default_tag)
        )
        self._closed = False
        self._recover_lock = threading.Lock()
        self._prev_int: Any = None
        self._prev_term: Any = None
        self._prev_hup: Any = None
        if self._owns_container and self.container_id:
            atexit.register(self.close)

    def __enter__(self) -> Self:
        if self._owns_container and self.container_id:
            try:
                self._prev_int = signal.getsignal(signal.SIGINT)
                self._prev_term = signal.getsignal(signal.SIGTERM)
                if hasattr(signal, "SIGHUP"):
                    self._prev_hup = signal.getsignal(signal.SIGHUP)

                def _sig(signum: int, frame: Any) -> None:
                    # Only raise inside signal context — __exit__ / run_cmd except BaseException handle cleanup safely without _ACTIVE_LOCK deadlocks.
                    raise SignalInterrupted(signum)

                signal.signal(signal.SIGINT, _sig)
                signal.signal(signal.SIGTERM, _sig)
                if hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, _sig)
            except ValueError:
                # Not in main thread
                self._prev_int = None
                self._prev_term = None
                self._prev_hup = None
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        try:
            if self._owns_container and self.container_id:
                remove_container_force(self.container_id)
                self.container_id = None
        finally:
            if self._lock_cm is not None:
                try:
                    self._lock_cm.__exit__(None, None, None)
                except Exception:
                    pass
                self._lock_cm = None
            if self._prev_int is not None:
                try:
                    signal.signal(signal.SIGINT, self._prev_int)
                except Exception:
                    pass
                self._prev_int = None
            if self._prev_term is not None:
                try:
                    signal.signal(signal.SIGTERM, self._prev_term)
                except Exception:
                    pass
                self._prev_term = None
            if self._prev_hup is not None and hasattr(signal, "SIGHUP"):
                try:
                    signal.signal(signal.SIGHUP, self._prev_hup)
                except Exception:
                    pass
                self._prev_hup = None

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        self.close()

    def exec_argv(
        self,
        program: str,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        workdir: Path | None = None,
        container_name: str | None = None,
    ) -> list[str]:
        """Build `docker exec -i` argv (or `docker run --rm --init` in `none` mode)."""
        uid_gid = current_uid_gid()
        if self.container_id:
            cmd = ["docker", "exec", "-i", "-u", uid_gid]
            if workdir is not None:
                cmd.extend(["-w", str(workdir)])
            for k, v in (env or {}).items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.extend([self.container_id, program, *args])
            return cmd

        effective_rw = dedup_mount_roots(self.rw_roots)
        effective_ro = [
            r for r in dedup_mount_roots(self.ro_roots)
            if not any(r == rw or r.is_relative_to(rw) for rw in effective_rw)
        ]
        cmd = ["docker", "run", "--rm", "--init", "-i", "-u", uid_gid]
        if container_name:
            cmd.extend(["--name", container_name])
        for m in effective_rw:
            cmd.extend(["--mount", format_bind_mount(m, readonly=False)])
        for m in effective_ro:
            cmd.extend(["--mount", format_bind_mount(m, readonly=True)])
        if workdir is not None:
            cmd.extend(["-w", str(workdir)])
        for k, v in (env or {}).items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend(["--entrypoint", program, self.image, *args])
        return cmd

    def _kill_exec_id(self, exec_id: str) -> None:
        """Best-effort fast in-container kill for any process tagged with `GPU_TRIAGE_EXEC_ID=<exec_id>`."""
        if not self.container_id or not exec_id:
            return
        # Pure POSIX sh + /proc environ match (zero ps/pkill dependency, never touches PID 1 or self).
        kill_sh = (
            'id="GPU_TRIAGE_EXEC_ID=$1"; pids=""; '
            'for f in /proc/[0-9]*/environ; do '
            'p=${f#/proc/}; p=${p%/environ}; '
            '[ "$p" = "$$" ] && continue; [ "$p" = "1" ] && continue; '
            'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -Fxq "$id"; then pids="$pids $p"; fi; '
            'done; '
            'if [ -n "$pids" ]; then '
            'kill -TERM $pids 2>/dev/null || true; '
            'sleep 0.3; '
            'kill -KILL $pids 2>/dev/null || true; '
            'fi'
        )
        try:
            subprocess.run(
                ["docker", "exec", "-u", current_uid_gid(), self.container_id, "sh", "-c", kill_sh, "gpu_triage_reap", exec_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
                start_new_session=True,
                check=False,
            )
        except Exception:
            pass

    def run(
        self,
        program: str,
        args: list[str],
        *,
        timeout: int = 300,
        env: dict[str, str] | None = None,
        workdir: Path | None = None,
        cancel_event: threading.Event | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command inside this session with in-container timeout guard and orphan-proof cancellation."""
        if cancel_event is not None and cancel_event.is_set():
            return subprocess.CompletedProcess([program, *args], -15, "", "CANCELLED")
        eff_env = dict(env or {})
        if self.container_id:
            for attempt in range(2):
                if cancel_event is not None and cancel_event.is_set():
                    return subprocess.CompletedProcess([program, *args], -15, "", "CANCELLED")
                used_cid = self.container_id
                if not used_cid:
                    break
                exec_id = f"gt_{os.getpid()}_{uuid.uuid4().hex[:10]}"
                eff_env["GPU_TRIAGE_EXEC_ID"] = exec_id
                # Bound in-container lifetime even if the host receives SIGKILL (cannot run on_terminate).
                container_timeout = max(1, int(timeout) + 2)
                wrap_sh = (
                    't="$1"; shift; '
                    'if command -v timeout >/dev/null 2>&1; then exec timeout -k 3 "$t" "$@"; '
                    'else exec "$@"; fi'
                )
                cmd = self.exec_argv(
                    "sh",
                    ["-c", wrap_sh, "gpu_triage_exec", str(container_timeout), program, *args],
                    env=eff_env,
                    workdir=workdir,
                )
                res = run_cmd(
                    cmd,
                    timeout=timeout,
                    on_terminate=lambda _eid=exec_id: self._kill_exec_id(_eid),
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    return res
                err_txt = (res.stderr or "").lower()
                container_dead = (
                    ("is not running" in err_txt)
                    or ("no such container" in err_txt)
                    or ("marked for removal" in err_txt)
                    or ("cannot exec in a stopped" in err_txt)
                    or ("removal of container" in err_txt)
                    or (res.returncode == 137 and not (res.stdout or "").strip() and not (res.stderr or "").strip())
                )
                if attempt == 0 and container_dead and self.role in ("pool", "session"):
                    # Recover safely if a warm container died mid-session (e.g. TTL exit/external stop/OOM).
                    # For shared `pool` containers, never force-remove `cname` without LOCK_EX; adopt a healthy
                    # replacement if another worker restarted it, or fall back to a private RAII `session` container.
                    with self._recover_lock:
                        if self.container_id and self.container_id != used_cid:
                            continue
                        ctx_sha = compute_context_sha(self.target) if self.target in MANAGED_IMAGES else "custom"
                        recovered = False
                        if self.role == "pool":
                            if self._lock_cm is not None:
                                try:
                                    self._lock_cm.__exit__(None, None, None)
                                except Exception:
                                    pass
                                self._lock_cm = None
                            cname = warm_container_name(self.target)
                            lock_name = _warm_lock_name(self.target)
                            try:
                                with named_lock(lock_name, shared=False, nonblocking=True):
                                    cinfo = inspect_single_container(cname)
                                    cmounts = [Path(m) for m in ((cinfo or {}).get("mounts") or [])]
                                    crw = [Path(m) for m in ((cinfo or {}).get("rw_mounts") if (cinfo or {}).get("rw_mounts") is not None else cmounts)]
                                    can_adopt = bool(
                                        cinfo
                                        and cinfo.get("running")
                                        and cinfo.get("full_id") != used_cid
                                        and cinfo.get("image") == self.image
                                        and paths_covered_by_roots(self.rw_roots, crw)
                                        and paths_covered_by_roots(self.ro_roots, cmounts)
                                    )
                                    if not can_adopt:
                                        if used_cid:
                                            remove_container_force(used_cid)
                                        remove_container_force(cname)
                                        new_cid, new_roots = _start_detached_warm_container(
                                            target=self.target,
                                            image=self.image,
                                            context_sha=ctx_sha,
                                            role="pool",
                                            rw_roots=self.rw_roots,
                                            ro_roots=self.ro_roots,
                                            ttl_secs=DOCKER_TTL_DEFAULT,
                                            name=cname,
                                        )
                                        self.container_id = new_cid
                                        self.mounted_roots = new_roots
                                        self.container_reused = False
                                    else:
                                        assert cinfo is not None
                                        self.container_id = str(cinfo["full_id"])
                                        self.mounted_roots = cmounts
                                        self.container_reused = True
                                sh_lock = named_lock(lock_name, shared=True)
                                sh_lock.__enter__()
                                self._lock_cm = sh_lock
                                recovered = True
                            except (BlockingIOError, RuntimeError):
                                recovered = False
                        if not recovered:
                            try:
                                if self.role == "session" and used_cid:
                                    remove_container_force(used_cid)
                                new_cid, new_roots = _start_detached_warm_container(
                                    target=self.target,
                                    image=self.image,
                                    context_sha=ctx_sha,
                                    role="session",
                                    rw_roots=self.rw_roots,
                                    ro_roots=self.ro_roots,
                                    ttl_secs=DOCKER_TTL_DEFAULT,
                                    name=None,
                                )
                                was_owned = self._owns_container
                                self.role = "session"
                                self.reuse_mode = "session"
                                self._owns_container = True
                                self.container_id = new_cid
                                self.mounted_roots = new_roots
                                self.container_reused = False
                                if not was_owned:
                                    atexit.register(self.close)
                                recovered = True
                            except Exception:
                                recovered = False
                        if recovered:
                            continue
                return res
            return res

        cname = f"gpu-triage-oneshot-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        cmd = self.exec_argv(program, args, env=eff_env, workdir=workdir, container_name=cname)

        def _rm_oneshot() -> None:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", cname],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                    start_new_session=True,
                    check=False,
                )
            except Exception:
                pass

        return run_cmd(cmd, timeout=timeout, on_terminate=_rm_oneshot, cancel_event=cancel_event)

    def meta(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "image": self.image,
            "reuse_mode": self.reuse_mode,
            "role": self.role,
            "container_id": self.container_id[:12] if self.container_id else None,
            "container_reused": self.container_reused,
            "is_managed_image": self.is_managed_image,
            "mounted_roots": [str(p) for p in self.mounted_roots],
        }


def acquire_docker_session(
    target: str,
    *,
    image: str | None = None,
    required_paths: list[Path],
    rw_paths: list[Path] | None = None,
    ro_paths: list[Path] | None = None,
    reuse_mode: str | None = None,
    ttl_secs: int | None = None,
    auto_build: bool | None = None,
    docker_dir: Path | None = None,
) -> DockerExecSession:
    """Ensure image, reap dead containers, and acquire a reusable pool/session DockerExecSession."""
    ok, err = docker_daemon_ready()
    if not ok:
        raise RuntimeError(f"Docker is required for `{target}`: {err}")

    ens = ensure_docker_image(target, image=image, auto_build=auto_build, docker_dir=docker_dir)
    eff_image = str(ens["image"])
    eff_sha = str(ens.get("context_sha256") or "custom")
    eff_mode = (reuse_mode or DOCKER_REUSE_DEFAULT).strip().lower()
    if eff_mode not in VALID_REUSE_MODES:
        raise RuntimeError(f"Invalid docker reuse mode `{eff_mode}` (expected {', '.join(VALID_REUSE_MODES)}).")
    eff_ttl = int(ttl_secs if ttl_secs is not None else DOCKER_TTL_DEFAULT)

    tmp_root = get_work_tmp_root()
    rw_list = dedup_mount_roots([tmp_root, *(rw_paths or [])])
    ro_candidates: list[Path] = list(ro_paths or [])
    for rp in required_paths:
        ws = find_workspace_root(rp)
        if ws is not None:
            ro_candidates.append(ws)
        ro_candidates.append(rp)
    ro_list = dedup_mount_roots(ro_candidates)
    all_req = [p.resolve() if p.exists() else p for p in required_paths]

    # Opportunistic reap of exited/dead managed containers for this target
    reap_stale_containers(include_running=False, target=target, docker_dir=docker_dir)

    # 1. Explicit external warm container override (env var)
    env_cid = resolve_env_exec_container(eff_image)
    if env_cid:
        cinfo = inspect_single_container(env_cid)
        if cinfo and cinfo["running"]:
            cmounts = [Path(m) for m in (cinfo.get("mounts") or [])]
            crw = [Path(m) for m in (cinfo.get("rw_mounts") if cinfo.get("rw_mounts") is not None else cmounts)]
            if (not all_req or (bool(cmounts) and paths_covered_by_roots(all_req, cmounts))) and (
                not rw_list or (bool(crw) and paths_covered_by_roots(rw_list, crw))
            ):
                return DockerExecSession(
                    target=target,
                    image=eff_image,
                    reuse_mode="external",
                    container_id=cinfo["full_id"] or env_cid,
                    container_reused=True,
                    role="external",
                    mounted_roots=cmounts,
                    rw_roots=rw_list,
                    ro_roots=ro_list,
                    owns_container=False,
                )

    # 2. Stateless fallback (`none`)
    if eff_mode == "none":
        return DockerExecSession(
            target=target,
            image=eff_image,
            reuse_mode="none",
            container_id=None,
            container_reused=False,
            role="stateless",
            mounted_roots=dedup_mount_roots([*rw_list, *ro_list]),
            rw_roots=rw_list,
            ro_roots=ro_list,
            owns_container=False,
        )

    uid_gid = current_uid_gid()

    def _matches_pool(cinfo: dict[str, Any] | None) -> bool:
        if not cinfo or not cinfo["running"]:
            return False
        if cinfo.get("image") != eff_image:
            return False
        if cinfo.get("uid_gid") and cinfo["uid_gid"] != uid_gid:
            return False
        if eff_sha != "custom" and (not cinfo.get("context_sha256") or cinfo["context_sha256"] != eff_sha):
            return False
        cmounts = [Path(m) for m in (cinfo.get("mounts") or [])]
        if not paths_covered_by_roots(all_req, cmounts):
            return False
        rw_mounts = [Path(m) for m in (cinfo.get("rw_mounts") if cinfo.get("rw_mounts") is not None else (cinfo.get("mounts") or []))]
        if rw_list and not paths_covered_by_roots(rw_list, rw_mounts):
            return False
        pure_ro = [r for r in ro_list if not paths_covered_by_roots([r], rw_list)]
        return not (pure_ro and any(paths_covered_by_roots([pr], rw_mounts) for pr in pure_ro))

    # 3. Shared warm pool (`pool`, default): at most 1 named container per (namespace, target, uid)
    if eff_mode == "pool":
        cname = warm_container_name(target)
        lock_name = _warm_lock_name(target)
        # Fast path: acquire shared lock and check if existing warm container already covers all paths.
        sh_lock = named_lock(lock_name, shared=True)
        sh_lock.__enter__()
        try:
            cinfo = inspect_single_container(cname)
            if _matches_pool(cinfo):
                assert cinfo is not None
                return DockerExecSession(
                    target=target,
                    image=eff_image,
                    reuse_mode="pool",
                    container_id=cinfo["full_id"] or cname,
                    container_reused=True,
                    role="pool",
                    mounted_roots=[Path(m) for m in (cinfo.get("mounts") or [])],
                    rw_roots=rw_list,
                    ro_roots=ro_list,
                    lock_cm=sh_lock,
                    owns_container=False,
                )
        except BaseException:
            sh_lock.__exit__(None, None, None)
            raise
        sh_lock.__exit__(None, None, None)

        # Slow path: try exclusive non-blocking lock to create or refresh the named pool container.
        replaced_ok = False
        try:
            with named_lock(lock_name, shared=False, nonblocking=True):
                cinfo2 = inspect_single_container(cname)
                if not _matches_pool(cinfo2):
                    if cinfo2 is not None and not remove_container_force(cname):
                        replaced_ok = False
                    else:
                        try:
                            _start_detached_warm_container(
                                target=target,
                                image=eff_image,
                                context_sha=eff_sha,
                                role="pool",
                                rw_roots=rw_list,
                                ro_roots=ro_list,
                                ttl_secs=eff_ttl,
                                name=cname,
                            )
                            replaced_ok = True
                        except RuntimeError as exc:
                            if "already in use" in str(exc).lower() or "conflict" in str(exc).lower():
                                # Another process or daemon removal still holds `cname`; fall through to isolated RAII session.
                                replaced_ok = False
                            else:
                                raise
                else:
                    replaced_ok = True
        except BlockingIOError:
            replaced_ok = False

        if replaced_ok:
            sh_lock2 = named_lock(lock_name, shared=True)
            sh_lock2.__enter__()
            try:
                cinfo3 = inspect_single_container(cname)
                if _matches_pool(cinfo3):
                    assert cinfo3 is not None
                    return DockerExecSession(
                        target=target,
                        image=eff_image,
                        reuse_mode="pool",
                        container_id=cinfo3["full_id"] or cname,
                        container_reused=False,
                        role="pool",
                        mounted_roots=[Path(m) for m in (cinfo3.get("mounts") or [])],
                        rw_roots=rw_list,
                        ro_roots=ro_list,
                        lock_cm=sh_lock2,
                        owns_container=False,
                    )
            except BaseException:
                sh_lock2.__exit__(None, None, None)
                raise
            sh_lock2.__exit__(None, None, None)

    # 4. Scoped RAII session container (`session` mode or busy-pool fallback; deterministically rm -f on exit)
    cid, roots = _start_detached_warm_container(
        target=target,
        image=eff_image,
        context_sha=eff_sha,
        role="session",
        rw_roots=rw_list,
        ro_roots=ro_list,
        ttl_secs=eff_ttl,
        name=None,
    )
    return DockerExecSession(
        target=target,
        image=eff_image,
        reuse_mode="session",
        container_id=cid,
        container_reused=False,
        role="session",
        mounted_roots=roots,
        rw_roots=rw_list,
        ro_roots=ro_list,
        owns_container=True,
    )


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
    host_bin = find_nvidia_bin_optional("cuobjdump")
    target = "cuda-modern"
    host_legacy_err: subprocess.CompletedProcess[str] | None = None
    if host_bin:
        host_res = run_cmd([host_bin, *flags, str(binary_path)], timeout=timeout)
        if host_res.returncode == 0:
            return host_res
        combined = f"{host_res.stderr or ''}\n{host_res.stdout or ''}"
        if re.search(r"CUDA architecture[^\n]*deprecated|SM[567]\d[^\n]*deprecated", combined, re.IGNORECASE):
            target = "cuda-legacy"
            host_legacy_err = host_res
        else:
            return host_res

    daemon_ok, daemon_err = docker_daemon_ready()
    if not daemon_ok:
        if host_legacy_err is not None:
            return host_legacy_err
        raise RuntimeError(
            "Missing NVIDIA binary 'cuobjdump' on host PATH/CUDA_HOME "
            f"and Docker fallback is unavailable: {daemon_err}"
        )

    eff_auto_build = auto_build_default() if auto_build is None else auto_build
    img_default = CUDA_LEGACY_IMAGE_DEFAULT if target == "cuda-legacy" else CUDA_MODERN_IMAGE_DEFAULT
    if not inspect_docker_image(img_default)["present"] and not eff_auto_build:
        if host_legacy_err is not None:
            return host_legacy_err
        raise RuntimeError(
            f"Docker image `{img_default}` is not built and `--no-auto-build` is set "
            f"(build with `gpu_diag.py docker build {target}` or install host `cuobjdump`)."
        )

    work_dir = Path(tempfile.mkdtemp(prefix="gd_cuobj_", dir=str(get_work_tmp_root())))
    try:
        with acquire_docker_session(
            target,
            required_paths=[bin_resolved, work_dir],
            rw_paths=[work_dir],
            ro_paths=[bin_resolved],
            reuse_mode=reuse_mode,
            auto_build=auto_build,
        ) as sess:
            return run_in_docker_session(
                sess,
                "/usr/local/cuda/bin/cuobjdump",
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
        from .verify_cache import acquire_cpu_slot, is_heavy_exec_program

        if is_heavy_exec_program(program):
            with acquire_cpu_slot(cancel_event=cancel_event):
                if cancel_event is not None:
                    return sess.run(program, args, timeout=timeout, env=env, workdir=workdir, cancel_event=cancel_event)
                return sess.run(program, args, timeout=timeout, env=env, workdir=workdir)
        if cancel_event is not None:
            return sess.run(program, args, timeout=timeout, env=env, workdir=workdir, cancel_event=cancel_event)
        return sess.run(program, args, timeout=timeout, env=env, workdir=workdir)
    cmd = sess.exec_argv(program, args, env=env, workdir=workdir)
    return run_cmd(cmd, timeout=timeout, cancel_event=cancel_event)
