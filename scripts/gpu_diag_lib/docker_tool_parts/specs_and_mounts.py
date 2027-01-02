"""Docker image specs (from `config/docker_images.toml`), CPU budgets, mount roots, and context SHA."""
from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

from ..common import DOCKER_DIR
from ..config_loader import load_docker_images_cfg

_DOCKER_CFG = load_docker_images_cfg()
_DOCKER_DEFAULTS = _DOCKER_CFG.get("defaults") or {}
MANAGED_LABEL_KEY = str(_DOCKER_DEFAULTS.get("managed_label_key") or "gpu_triage.managed")
MANAGED_LABEL_FILTER = f"label={MANAGED_LABEL_KEY}=1"
VALID_REUSE_MODES: tuple[str, ...] = tuple(str(x) for x in (_DOCKER_DEFAULTS.get("valid_reuse_modes") or ("pool", "session", "none")))


@dataclasses.dataclass(frozen=True)
class ManagedImageSpec:
    target: str
    default_tag: str
    dockerfile: str
    extra_hash_paths: tuple[str, ...] = ()
    description: str = ""
    tools_provided: tuple[str, ...] = ()


def _resolve_default_tag(spec: dict[str, object]) -> str:
    env_key = str(spec.get("env_override") or "").strip()
    if env_key:
        override = os.environ.get(env_key, "").strip()
        if override:
            return override
    return str(spec.get("default_tag") or "").strip()


MANAGED_IMAGES: dict[str, ManagedImageSpec] = {
    str(k): ManagedImageSpec(
        target=str(v.get("target") or k),
        default_tag=_resolve_default_tag(v),
        dockerfile=str(v["dockerfile"]),
        extra_hash_paths=tuple(str(p) for p in (v.get("extra_hash_paths") or ())),
        description=str(v.get("description") or ""),
        tools_provided=tuple(str(t) for t in (v.get("tools_provided") or ())),
    )
    for k, v in (_DOCKER_CFG.get("images") or {}).items()
}
VALID_TARGETS: tuple[str, ...] = tuple(MANAGED_IMAGES.keys())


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
