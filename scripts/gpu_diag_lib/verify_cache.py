"""Cross-process POSIX CPU slot semaphore and content-addressed disk cache for `faial` / `ptxas-matrix`."""
from __future__ import annotations

import contextlib
import copy
import fcntl
import functools
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root

_VERIFY_CACHE_VERSION = "vc_v1"
_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_HEAVY_EXEC_BINS = frozenset({
    "faial-drf",
    "faial-sync",
    "faial-cost",
    "cu-to-json",
    "nvcc",
    "ptxas",
    "cuobjdump",
    "nvdisasm",
})


def is_heavy_exec_program(program: str) -> bool:
    """Return True if `program` is a heavy analyzer/compiler binary that should share global CPU slots."""
    return Path(program).name in _HEAVY_EXEC_BINS


def max_concurrent_exec_slots() -> int:
    """Resolve global cross-process heavy-exec slot count (`GPU_TRIAGE_MAX_CONCURRENT_EXEC` or `max(1, nproc - 1)`)."""
    raw = os.environ.get("GPU_TRIAGE_MAX_CONCURRENT_EXEC", "").strip()
    if raw:
        try:
            val = int(raw)
            return max(0, val)
        except ValueError:
            pass
    cpus = os.cpu_count() or 4
    return max(1, cpus - 1) if cpus > 2 else max(1, cpus)


@contextlib.contextmanager
def acquire_cpu_slot(cancel_event: threading.Event | None = None) -> Iterator[None]:
    """Acquire one cross-process `fcntl.flock` CPU token so nested pools never oversubscribe host cores.

    Kernel-owned locks auto-release on process crash or `SIGKILL`; only acquired at leaf subprocess boundaries,
    so deadlock across nested pools is impossible.
    """
    n_slots = max_concurrent_exec_slots()
    if n_slots <= 0:
        yield
        return
    try:
        custom_dir = os.environ.get("GPU_TRIAGE_CPU_SLOTS_DIR", "").strip()
        slot_dir = Path(custom_dir) if custom_dir else (get_work_tmp_root() / f"gd_cpu_slots_{os.getuid()}")
        slot_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        yield
        return

    start_idx = (os.getpid() ^ threading.get_ident()) % n_slots
    held_fd: int | None = None
    try:
        while held_fd is None:
            if cancel_event is not None and cancel_event.is_set():
                yield
                return
            for off in range(n_slots):
                idx = (start_idx + off) % n_slots
                lock_p = slot_dir / f"slot_{idx:02d}.lock"
                fd: int | None = None
                try:
                    fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, 0o600)
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held_fd = fd
                    break
                except BlockingIOError:
                    if fd is not None:
                        os.close(fd)
                except OSError:
                    if fd is not None:
                        os.close(fd)
                    yield
                    return
            if held_fd is None:
                if cancel_event is not None:
                    cancel_event.wait(0.015)
                else:
                    time.sleep(0.015)
        yield
    finally:
        if held_fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(held_fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(held_fd)


def verify_cache_enabled() -> bool:
    """Return True unless `GPU_TRIAGE_VERIFY_CACHE` explicitly disables disk caching."""
    raw = os.environ.get("GPU_TRIAGE_VERIFY_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _verify_cache_dir() -> Path | None:
    if not verify_cache_enabled():
        return None
    try:
        d = get_work_tmp_root() / f"gd_verify_cache_{os.getuid()}"
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


def hash_cuda_tu_closure(
    source_path: Path,
    include_dirs: list[Path],
    *,
    max_files: int = 128,
) -> str | None:
    """Hash `source_path` and every transitively `#include \"...\"` local header; return None fail-closed on unresolved include."""
    try:
        root_p = source_path.resolve()
        if not root_p.is_file():
            return None
    except OSError:
        return None

    visited: dict[Path, bytes] = {}
    queue: list[Path] = [root_p]
    inc_resolved = [Path(d).resolve() for d in include_dirs]

    while queue:
        cur = queue.pop()
        if cur in visited:
            continue
        if len(visited) >= max_files:
            return None
        try:
            raw = cur.read_bytes()
        except OSError:
            return None
        visited[cur] = raw
        text = raw.decode("utf-8", errors="replace")
        for m in _LOCAL_INCLUDE_RE.finditer(text):
            inc_name = m.group(1).strip()
            if not inc_name:
                continue
            cand = (cur.parent / inc_name).resolve()
            found: Path | None = cand if cand.is_file() else None
            if found is None:
                for idir in inc_resolved:
                    c2 = (idir / inc_name).resolve()
                    if c2.is_file():
                        found = c2
                        break
            if found is None:
                return None
            if found not in visited:
                queue.append(found)

    h = hashlib.sha256()
    norm_root = _LOCAL_INCLUDE_RE.sub(
        lambda m: f'#include "{Path(m.group(1).strip()).name}"',
        visited[root_p].decode("utf-8", errors="replace"),
    )
    h.update(norm_root.encode("utf-8"))
    for p in sorted(k for k in visited if k != root_p):
        h.update(b"\0INC\0")
        h.update(p.name.encode("utf-8", errors="replace"))
        h.update(b"\0")
        norm_inc = _LOCAL_INCLUDE_RE.sub(
            lambda m: f'#include "{Path(m.group(1).strip()).name}"',
            visited[p].decode("utf-8", errors="replace"),
        )
        h.update(hashlib.sha256(norm_inc.encode("utf-8")).digest())
    return h.hexdigest()


@functools.cache
def cached_nvcc_version(nvcc_bin: str | None) -> str:
    """Return cached `nvcc --version` fingerprint for cache-key isolation."""
    if not nvcc_bin:
        return "none"
    try:
        res = subprocess.run([nvcc_bin, "--version"], capture_output=True, text=True, timeout=10, check=False)
        return (res.stdout or res.stderr or "").strip()[:240]
    except (OSError, subprocess.TimeoutExpired):
        return f"err:{nvcc_bin}"


def build_verify_cache_key(kind: str, payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 cache key for a verification request."""
    blob = json.dumps({"v": _VERIFY_CACHE_VERSION, "kind": kind, **payload}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def read_verify_cache(cache_key: str) -> dict[str, Any] | None:
    """Read a cached verification JSON payload (or None on miss/corruption)."""
    cdir = _verify_cache_dir()
    if cdir is None:
        return None
    fp = cdir / f"{cache_key}.zjson"
    try:
        if not fp.is_file():
            return None
        data = json.loads(zlib.decompress(fp.read_bytes()).decode("utf-8"))
        return copy.deepcopy(data) if isinstance(data, dict) else None
    except (OSError, zlib.error, UnicodeDecodeError, json.JSONDecodeError):
        return None


def write_verify_cache(cache_key: str, payload: dict[str, Any]) -> None:
    """Atomically write a verified passing payload into the shared disk cache."""
    cdir = _verify_cache_dir()
    if cdir is None:
        return
    fp = cdir / f"{cache_key}.zjson"
    if fp.is_file():
        return
    tmp = cdir / f".{cache_key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        tmp.write_bytes(zlib.compress(raw, level=1))
        os.replace(tmp, fp)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
