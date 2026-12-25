"""Shared utilities: locale-safe subprocess execution, GPU clock lock/unlock, tool discovery, locks, and atomic JSON I/O."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator

SKILL_DIR = Path(__file__).resolve().parent.parent.parent
DOCKER_DIR = SKILL_DIR / "docker"

FAIAL_DOCKER_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_FAIAL_IMAGE", "gpu-triage-faial:2024.08")
CUDA_LEGACY_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_CUDA_LEGACY_IMAGE", "gpu-triage-cuda-legacy:12.4")
CUDA_MODERN_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_CUDA_MODERN_IMAGE", "gpu-triage-cuda-modern:13.4")
AUTO_BUILD_DEFAULT = os.environ.get("GPU_TRIAGE_AUTO_BUILD", "1").strip().lower() not in ("0", "false", "no", "off")
DOCKER_REUSE_DEFAULT = os.environ.get("GPU_TRIAGE_DOCKER_REUSE", "pool").strip().lower() or "pool"
try:
    DOCKER_TTL_DEFAULT = max(30, int(os.environ.get("GPU_TRIAGE_DOCKER_TTL", "600") or "600"))
except ValueError:
    DOCKER_TTL_DEFAULT = 600


def get_work_tmp_root() -> Path:
    """Return a writable, Docker-bind-mountable temporary root directory."""
    raw = os.environ.get("GPU_TRIAGE_TMPDIR") or tempfile.gettempdir()
    p = Path(raw)
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def c_locale_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    if extra:
        env.update(extra)
    return env


def _coerce_text(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


_NSYS_PROGRESS_LINE_RE = re.compile(r"^\[\d+/\d+\]\s+\[[^\]]*\d+%[^\]]*\]")


def format_timeout_tail(exc: subprocess.TimeoutExpired, max_lines: int = 15) -> str:
    """Format the tail of partial stdout/stderr captured before a subprocess timed out."""
    out_s = _coerce_text(exc.output)
    err_s = _coerce_text(exc.stderr)
    combined = "\n".join(p for p in (out_s.strip(), err_s.strip()) if p).strip()
    if not combined:
        return "(no stdout/stderr captured before timeout)"
    # Normalize CRLF first, then collapse carriage-return terminal progress overwrites (`...\rfinal`),
    # and collapse consecutive `nsys` `[1/1] [NN%] ...` progress lines so target output is never pushed out.
    norm = combined.replace("\r\n", "\n")
    lines: list[str] = []
    for raw_ln in norm.split("\n"):
        if "\r" in raw_ln:
            segs = [seg for seg in raw_ln.split("\r") if seg.strip()]
            ln = segs[-1] if segs else ""
        else:
            ln = raw_ln
        if not ln.strip():
            continue
        if _NSYS_PROGRESS_LINE_RE.match(ln.strip()) and lines and _NSYS_PROGRESS_LINE_RE.match(lines[-1].strip()):
            lines[-1] = ln
            continue
        lines.append(ln)
    if not lines:
        return "(no stdout/stderr captured before timeout)"
    return "\n".join(lines[-max_lines:])


def run_cmd(
    argv: list[str],
    *,
    timeout: int = 300,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    use_pg = hasattr(os, "killpg")
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        env=c_locale_env(env),
        start_new_session=use_pg,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)
    except subprocess.TimeoutExpired as exc:
        out_parts: list[str] = [_coerce_text(exc.output)]
        err_parts: list[str] = [_coerce_text(exc.stderr)]
        # Terminate the entire process group so grandchildren (e.g. GPU apps under `nsys`/`ncu`) are never orphaned.
        if use_pg:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            d_out, d_err = proc.communicate(timeout=1.5)
            out_parts.append(_coerce_text(d_out))
            err_parts.append(_coerce_text(d_err))
        except subprocess.TimeoutExpired as exc2:
            out_parts.append(_coerce_text(exc2.output))
            err_parts.append(_coerce_text(exc2.stderr))
            if use_pg:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            try:
                proc.kill()
            except OSError:
                pass
            try:
                d_out2, d_err2 = proc.communicate(timeout=5)
                out_parts.append(_coerce_text(d_out2))
                err_parts.append(_coerce_text(d_err2))
            except Exception:
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
        raise subprocess.TimeoutExpired(
            argv,
            timeout,
            output="".join(p for p in out_parts if p),
            stderr="".join(p for p in err_parts if p),
        ) from None


def detect_no_new_privs() -> bool:
    try:
        txt = Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"^NoNewPrivs:\s*(\d+)", txt, re.M)
        return bool(m and int(m.group(1)) == 1)
    except OSError:
        return False


def find_nvidia_bin(name: str) -> str:
    """Locate an NVIDIA/CUDA binary across CUDA_HOME, CUDA_PATH, PATH, and standard system directories."""
    candidates: list[str | None] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_key, "").strip()
        if root:
            candidates.append(str(Path(root) / "bin" / name))
    candidates.extend([
        shutil.which(name),
        f"/usr/local/cuda/bin/{name}",
        f"/opt/cuda/bin/{name}",
        f"/usr/bin/{name}",
    ])
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError(f"`{name}` not found on CUDA_HOME/CUDA_PATH, PATH, or standard CUDA directories.")


def find_nvidia_bin_optional(name: str) -> str | None:
    """Return path to an NVIDIA/CUDA binary or None when absent."""
    try:
        return find_nvidia_bin(name)
    except RuntimeError:
        return None


@contextlib.contextmanager
def locked_gpu_clocks(clocks_mhz: int | None) -> Iterator[None]:
    """Pin GPU SM clocks via `sudo -n nvidia-smi -lgc M,M` and guarantee `-rgc` unlock on exit/signal."""
    if not clocks_mhz or clocks_mhz <= 0:
        yield
        return
    if detect_no_new_privs():
        raise RuntimeError(
            "Cannot lock GPU clocks (`NoNewPrivs=1` blocks `sudo -n nvidia-smi`). "
            "Omit `--clocks` or run outside a NoNewPrivs sandbox."
        )
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise RuntimeError("`nvidia-smi` not found on PATH.")
    res = run_cmd(["sudo", "-n", smi, "-lgc", f"{clocks_mhz},{clocks_mhz}"], timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to lock GPU clocks to {clocks_mhz} MHz: {(res.stderr or res.stdout).strip()}")

    unlocked = False

    def _unlock() -> None:
        nonlocal unlocked
        if not unlocked:
            unlocked = True
            try:
                run_cmd(["sudo", "-n", smi, "-rgc"], timeout=20)
            except Exception:
                pass

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _sig_handler(signum: int, frame: Any) -> None:
        _unlock()
        raise KeyboardInterrupt(f"Interrupted by signal {signum}")

    try:
        signal.signal(signal.SIGINT, _sig_handler)
        signal.signal(signal.SIGTERM, _sig_handler)
        yield
    finally:
        _unlock()
        try:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
        except Exception:
            pass


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".diag_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    kind = payload.get("kind", "report")
    print(
        f"[gpu_diag] Wrote {path} (kind={kind}). Inspect via: python3 gpu_diag.py show {path}",
        file=sys.stderr,
    )


def parse_mixed_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract all JSON objects from stdout that may mix diagnostic text lines with one or more JSON blocks."""
    dec = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = dec.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


@contextlib.contextmanager
def named_lock(
    name: str,
    *,
    enabled: bool = True,
    lock_dir: Path | None = None,
    shared: bool = False,
    nonblocking: bool = False,
) -> Iterator[Path | None]:
    """Cross-process `fcntl.flock` lock supporting exclusive/shared and blocking/non-blocking modes."""
    if not enabled:
        yield None
        return
    base = lock_dir or Path(os.environ.get("GPU_TRIAGE_LOCK_DIR") or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "default"
    path = base / f"gpu-triage-{slug}.lock"
    with open(path, "a+", encoding="utf-8") as handle:
        try:
            import fcntl
            flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            if nonblocking:
                flags |= fcntl.LOCK_NB
            fcntl.flock(handle.fileno(), flags)
        except ImportError:
            fcntl = None  # type: ignore[assignment]
        try:
            yield path
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


@contextlib.contextmanager
def gpu_lock(gpu: int = 0, *, enabled: bool = True, lock_dir: Path | None = None) -> Iterator[Path | None]:
    """Cross-process exclusive GPU lock (`fcntl.flock`) to prevent concurrent profiling/timing corruption."""
    with named_lock(f"gpu-{int(gpu)}", enabled=enabled, lock_dir=lock_dir, shared=False) as p:
        yield p


def robust_cv_and_bimodality(values: list[float]) -> dict[str, Any]:
    """Compute median, MAD-based robust_cv (%), spread (%), and bimodal cluster split on a sample series."""
    if not values:
        return {
            "count": 0,
            "median": 0.0,
            "mean": 0.0,
            "mad": 0.0,
            "robust_cv_pct": 0.0,
            "spread_pct": 0.0,
            "max_gap_pct": 0.0,
            "bimodal": False,
            "clusters": None,
        }
    vals = [float(v) for v in values]
    med = float(statistics.median(vals))
    mean = float(statistics.fmean(vals))
    if len(vals) == 1:
        return {
            "count": 1,
            "median": round(med, 4),
            "mean": round(mean, 4),
            "mad": 0.0,
            "robust_cv_pct": 0.0,
            "spread_pct": 0.0,
            "max_gap_pct": 0.0,
            "bimodal": False,
            "clusters": None,
        }
    mad = float(statistics.median([abs(x - med) for x in vals]))
    robust_sigma = 1.4826 * mad
    robust_cv_pct = round(100.0 * robust_sigma / max(1e-9, abs(med)), 3)
    lo, hi = min(vals), max(vals)
    spread_pct = round(100.0 * (hi - lo) / max(1e-9, abs(lo)), 2)

    s = sorted(vals)
    best_gap = -1.0
    split_idx = 0
    for i in range(len(s) - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            split_idx = i
    max_gap_pct = round(100.0 * best_gap / max(1e-9, abs(mean)), 2)
    bimodal = bool(spread_pct >= 10.0 and max_gap_pct >= 5.0)
    clusters: dict[str, Any] | None = None
    if bimodal:
        low_c = s[: split_idx + 1]
        high_c = s[split_idx + 1 :]
        clusters = {
            "low_median": round(float(statistics.median(low_c)), 4),
            "low_count": len(low_c),
            "high_median": round(float(statistics.median(high_c)), 4),
            "high_count": len(high_c),
            "gap_abs": round(best_gap, 4),
            "gap_pct_of_mean": max_gap_pct,
        }
    return {
        "count": len(vals),
        "median": round(med, 4),
        "mean": round(mean, 4),
        "mad": round(mad, 4),
        "robust_cv_pct": robust_cv_pct,
        "spread_pct": spread_pct,
        "max_gap_pct": max_gap_pct,
        "bimodal": bimodal,
        "clusters": clusters,
    }
