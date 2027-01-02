"""Shared utilities: locale-safe subprocess execution, GPU clock lock/unlock, tool discovery, locks, and atomic JSON I/O."""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent.parent
DOCKER_DIR = SKILL_DIR / "docker"

FAIAL_DOCKER_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_FAIAL_IMAGE", "gpu-triage-faial:2024.08")
CUDA_LEGACY_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_CUDA_LEGACY_IMAGE", "gpu-triage-cuda-legacy:12.4")
CUDA_MODERN_IMAGE_DEFAULT = os.environ.get("GPU_TRIAGE_CUDA_MODERN_IMAGE", "gpu-triage-cuda-modern:13.4")
def auto_build_default() -> bool:
    """Return dynamic `GPU_TRIAGE_AUTO_BUILD` default (never frozen at import time)."""
    return os.environ.get("GPU_TRIAGE_AUTO_BUILD", "1").strip().lower() not in ("0", "false", "no", "off")


AUTO_BUILD_DEFAULT = auto_build_default()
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


_PR_SET_PDEATHSIG = 1  # Linux <sys/prctl.h>
_LIBC: Any | None = None
if sys.platform.startswith("linux"):
    try:
        _libc_cand = ctypes.CDLL("libc.so.6", use_errno=False)
        _libc_cand.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        _libc_cand.prctl.restype = ctypes.c_int
        _LIBC = _libc_cand
    except Exception:
        _LIBC = None


class SignalInterrupted(KeyboardInterrupt):
    """Raised when the process receives SIGTERM/SIGHUP/SIGINT so `finally:` blocks clean up children and clocks."""

    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        super().__init__(f"Interrupted by signal {signum}")


_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CHILDREN: dict[int, dict[str, Any]] = {}
_SIGNAL_HANDLERS_INSTALLED = False


def _make_pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
    """Return a Linux `preexec_fn` that asks the kernel to send SIGTERM to the child if the parent dies (even via SIGKILL)."""
    if not sys.platform.startswith("linux") or _LIBC is None:
        return None
    if threading.current_thread() is not threading.main_thread():
        return None
    libc = _LIBC
    sig = int(signal.SIGTERM)

    def _preexec() -> None:
        try:
            libc.prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
            # Close the fork-to-prctl race: if parent already died before prctl(), exit immediately.
            if os.getppid() != parent_pid:
                os._exit(128 + sig)
        except Exception:
            pass

    return _preexec


def _proc_starttime(pid: int) -> str | None:
    """Read Linux `/proc/<pid>/stat` starttime (field 22) to guard against PID reuse."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    r_idx = raw.rfind(")")
    if r_idx < 0:
        return None
    fields = raw[r_idx + 2 :].split()
    return fields[19] if len(fields) > 19 else None


def _collect_descendants_with_starttime(root_pid: int) -> list[tuple[int, str | None]]:
    """Recursively snapshot all descendant PIDs of `root_pid` (including grandchildren that changed PGID/session)."""
    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        return []
    seen: set[int] = {root_pid}
    order: list[int] = []

    # Fast path: Linux `/proc/<pid>/task/*/children`
    queue: list[int] = [root_pid]
    used_task_children = False
    while queue:
        cur = queue.pop(0)
        task_dir = Path(f"/proc/{cur}/task")
        try:
            entries = list(task_dir.iterdir())
        except OSError:
            continue
        for tid_dir in entries:
            ch_file = tid_dir / "children"
            try:
                txt = ch_file.read_text(encoding="utf-8", errors="ignore").strip()
                used_task_children = True
            except OSError:
                continue
            if not txt:
                continue
            for tok in txt.split():
                try:
                    cpid = int(tok)
                except ValueError:
                    continue
                if cpid > 1 and cpid not in seen:
                    seen.add(cpid)
                    order.append(cpid)
                    queue.append(cpid)

    # Fallback (kernels without CONFIG_PROC_CHILDREN): scan `/proc/[0-9]*/stat` PPID links once.
    if not used_task_children:
        ppid_map: dict[int, list[int]] = {}
        try:
            for p in Path("/proc").iterdir():
                if not p.name.isdigit():
                    continue
                pid_i = int(p.name)
                try:
                    raw = (p / "stat").read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                r_idx = raw.rfind(")")
                if r_idx < 0:
                    continue
                fields = raw[r_idx + 2 :].split()
                if len(fields) > 1:
                    try:
                        ppid_i = int(fields[1])
                    except ValueError:
                        continue
                    ppid_map.setdefault(ppid_i, []).append(pid_i)
        except OSError:
            pass
        fb_q = [root_pid]
        while fb_q:
            cur = fb_q.pop(0)
            for cpid in ppid_map.get(cur, ()):
                if cpid > 1 and cpid not in seen:
                    seen.add(cpid)
                    order.append(cpid)
                    fb_q.append(cpid)

    return [(pid, _proc_starttime(pid)) for pid in order]


_RUN_TOKEN_ENV = "GPU_TRIAGE_RUN_TOKEN"
_ORPHAN_GUARD_BINS = frozenset({"compute-sanitizer", "ncu", "nsys"})

_REAPER_CODE = (
    "import os, signal, sys, time\n"
    "from pathlib import Path\n"
    "tok = sys.argv[1]\n"
    "try:\n"
    "    data = os.read(0, 16)\n"
    "except OSError:\n"
    "    data = b''\n"
    "if data.startswith(b'OK'):\n"
    "    os._exit(0)\n"
    "needle = ('GPU_TRIAGE_RUN_TOKEN=' + tok).encode('utf-8')\n"
    "me = os.getpid()\n"
    "for _ in range(3):\n"
    "    found = []\n"
    "    try:\n"
    "        for p in Path('/proc').iterdir():\n"
    "            if not p.name.isdigit():\n"
    "                continue\n"
    "            pid = int(p.name)\n"
    "            if pid <= 1 or pid == me:\n"
    "                continue\n"
    "            try:\n"
    "                env_b = (p / 'environ').read_bytes()\n"
    "            except OSError:\n"
    "                continue\n"
    "            if needle in env_b.split(b'\\x00'):\n"
    "                found.append(pid)\n"
    "    except OSError:\n"
    "        pass\n"
    "    if not found:\n"
    "        break\n"
    "    for pid in sorted(found, reverse=True):\n"
    "        try:\n"
    "            pg = os.getpgid(pid)\n"
    "            if pg == pid:\n"
    "                os.killpg(pid, signal.SIGKILL)\n"
    "        except OSError:\n"
    "            pass\n"
    "        try:\n"
    "            os.kill(pid, signal.SIGKILL)\n"
    "        except OSError:\n"
    "            pass\n"
    "    time.sleep(0.05)\n"
    "os._exit(0)\n"
)


def _collect_token_pids(token: str | None) -> list[tuple[int, str | None]]:
    """Find every Linux process carrying `GPU_TRIAGE_RUN_TOKEN=<token>` in `/proc/<pid>/environ`."""
    if not token or not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        return []
    needle = f"{_RUN_TOKEN_ENV}={token}".encode()
    me = os.getpid()
    found: list[tuple[int, str | None]] = []
    try:
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            pid = int(p.name)
            if pid <= 1 or pid == me:
                continue
            try:
                env_b = (p / "environ").read_bytes()
            except OSError:
                continue
            if needle in env_b.split(b"\x00"):
                found.append((pid, _proc_starttime(pid)))
    except OSError:
        pass
    return found


def _is_orphan_guard_target(argv: list[str]) -> bool:
    """Return True if `argv` launches a GPU profiler/sanitizer known to spawn detached subreaper trees."""
    for tok in argv[:3]:
        base = Path(str(tok)).name.lower()
        if base in _ORPHAN_GUARD_BINS:
            return True
    return False


def _start_orphan_reaper(token: str) -> tuple[int, subprocess.Popen[bytes]] | None:
    """Spawn a detached 0%-CPU pipe-blocked reaper that SIGKILLs `token` descendants if this process is SIGKILLed."""
    if not sys.platform.startswith("linux") or not Path("/proc").is_dir():
        return None
    r_fd, w_fd = os.pipe()
    try:
        reaper_env = {k: v for k, v in os.environ.items() if k != _RUN_TOKEN_ENV}
        rproc = subprocess.Popen(
            [sys.executable, "-c", _REAPER_CODE, token],
            stdin=r_fd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
            env=reaper_env,
        )
    except Exception:
        for fd in (r_fd, w_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        return None
    try:
        os.close(r_fd)
    except OSError:
        pass
    return w_fd, rproc


def _stop_orphan_reaper(handle: tuple[int, subprocess.Popen[bytes]] | None) -> None:
    """Signal normal completion (`OK`) so the pipe-blocked reaper exits immediately without reaping."""
    if handle is None:
        return
    w_fd, rproc = handle
    try:
        os.write(w_fd, b"OK")
    except OSError:
        pass
    try:
        os.close(w_fd)
    except OSError:
        pass
    try:
        rproc.wait(timeout=1.5)
    except Exception:
        try:
            rproc.kill()
            rproc.wait(timeout=0.5)
        except Exception:
            pass


def _pid_still_matches(pid: int, expected_starttime: str | None) -> bool:
    """Return True if `pid` is still alive and (when starttime known) has not been recycled."""
    if expected_starttime is not None:
        cur_st = _proc_starttime(pid)
        return cur_st is not None and cur_st == expected_starttime
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _close_proc_pipes(proc: subprocess.Popen[Any]) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _terminate_process_tree(
    proc: subprocess.Popen[Any],
    *,
    use_pg: bool,
    argv: list[str],
    on_terminate: Callable[[], None] | None = None,
    grace_secs: float = 1.5,
    drain_pipes: bool = False,
    run_token: str | None = None,
) -> tuple[str, str, bool]:
    """Terminate `proc`, its process group, and every descendant (even across setsid/subreaper boundaries)."""
    out_parts: list[str] = []
    err_parts: list[str] = []
    eperm = False

    # Invoke custom remote/container terminator (e.g., in-container `docker exec` cleanup) first so
    # remote workers die immediately and the host wrapper often exits cleanly on its own.
    if on_terminate is not None:
        try:
            on_terminate()
        except Exception:
            pass

    before_map: dict[int, str | None] = dict(_collect_descendants_with_starttime(proc.pid))
    for tpid, tst in _collect_token_pids(run_token):
        if tpid != proc.pid:
            before_map.setdefault(tpid, tst)
    before = list(before_map.items())

    # Phase 1: polite SIGTERM to process group, direct child, and any detached descendants.
    if proc.poll() is None:
        if use_pg:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except PermissionError:
                eperm = True
            except (ProcessLookupError, OSError):
                pass
        try:
            proc.terminate()
        except PermissionError:
            eperm = True
        except OSError:
            pass

    for dpid, dst in before:
        if not _pid_still_matches(dpid, dst):
            continue
        try:
            os.kill(dpid, signal.SIGTERM)
        except PermissionError:
            eperm = True
        except (ProcessLookupError, OSError):
            pass

    # Phase 2: wait grace period (draining pipes on timeout path so caller keeps diagnostic output).
    deadline = time.monotonic() + max(0.05, float(grace_secs))
    if drain_pipes:
        try:
            d_out, d_err = proc.communicate(timeout=grace_secs)
            out_parts.append(_coerce_text(d_out))
            err_parts.append(_coerce_text(d_err))
        except subprocess.TimeoutExpired as exc2:
            out_parts.append(_coerce_text(exc2.output))
            err_parts.append(_coerce_text(exc2.stderr))
        except Exception:
            pass
    else:
        try:
            proc.wait(timeout=grace_secs)
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass

    # Phase 3: check if direct child OR any snapshotted/new/token-tagged descendant survived (even if reparented).
    merged: dict[int, str | None] = dict(before)
    if proc.poll() is None:
        for dpid, dst in _collect_descendants_with_starttime(proc.pid):
            merged.setdefault(dpid, dst)
    for dpid in list(merged):
        for gpid, gst in _collect_descendants_with_starttime(dpid):
            merged.setdefault(gpid, gst)
    for tpid, tst in _collect_token_pids(run_token):
        if tpid != proc.pid:
            merged.setdefault(tpid, tst)

    survivors = [(dpid, dst) for dpid, dst in merged.items() if _pid_still_matches(dpid, dst)]
    if survivors and proc.poll() is not None:
        # Parent exited quickly, give detached grandchildren a brief slice of the remaining grace window.
        rem = min(0.4, max(0.0, deadline - time.monotonic()))
        if rem > 0.02:
            time.sleep(rem)
        survivors = [(dpid, dst) for dpid, dst in survivors if _pid_still_matches(dpid, dst)]

    # Phase 4: escalate to SIGKILL for direct child, its PG, and any surviving descendants (leaves first).
    if proc.poll() is None:
        if use_pg:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except PermissionError:
                eperm = True
            except (ProcessLookupError, OSError):
                pass
        try:
            proc.kill()
        except PermissionError:
            eperm = True
        except OSError:
            pass

    my_pg = os.getpgrp() if hasattr(os, "getpgrp") else -1
    for dpid, dst in reversed(survivors):
        if not _pid_still_matches(dpid, dst):
            continue
        if use_pg:
            try:
                dpg = os.getpgid(dpid)
                if dpg == dpid and dpg != my_pg:
                    os.killpg(dpid, signal.SIGKILL)
            except PermissionError:
                eperm = True
            except (ProcessLookupError, OSError):
                pass
        try:
            os.kill(dpid, signal.SIGKILL)
        except PermissionError:
            eperm = True
        except (ProcessLookupError, OSError):
            pass

    if proc.poll() is None:
        if drain_pipes and not eperm:
            try:
                d_out2, d_err2 = proc.communicate(timeout=3.0)
                out_parts.append(_coerce_text(d_out2))
                err_parts.append(_coerce_text(d_err2))
            except Exception:
                _close_proc_pipes(proc)
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        else:
            _close_proc_pipes(proc)
            try:
                proc.wait(timeout=0.5 if eperm else 2.0)
            except Exception:
                pass
    elif not drain_pipes:
        _close_proc_pipes(proc)

    if eperm:
        cmd_short = " ".join(str(x) for x in argv[:4])[:120]
        warn_msg = (
            f"[gpu_diag] WARN: EPERM terminating privileged process tree pid={proc.pid} "
            f"({cmd_short}); child may still be running under elevated uid."
        )
        print(warn_msg, file=sys.stderr)
        err_parts.append("\n" + warn_msg + "\n")

    return "".join(p for p in out_parts if p), "".join(p for p in err_parts if p), eperm


def terminate_active_children(*, grace_secs: float = 1.0) -> None:
    """Terminate all active subprocess trees spawned by `run_cmd` (safe for atexit and non-blocking under re-entrancy)."""
    if not _ACTIVE_LOCK.acquire(blocking=False):
        return
    try:
        entries = list(_ACTIVE_CHILDREN.values())
    finally:
        _ACTIVE_LOCK.release()
    for ent in entries:
        if ent.get("terminating"):
            continue
        ent["terminating"] = True
        _terminate_process_tree(
            ent["proc"],
            use_pg=bool(ent["use_pg"]),
            argv=ent["argv"],
            on_terminate=ent.get("on_terminate"),
            grace_secs=grace_secs,
            drain_pipes=False,
            run_token=ent.get("run_token"),
        )


def _install_termination_signal_handlers() -> None:
    """Ensure SIGTERM/SIGHUP raise SignalInterrupted so `except BaseException`/`finally:` unwind cleanly without signal-handler lock/subprocess deadlocks."""
    global _SIGNAL_HANDLERS_INSTALLED
    if _SIGNAL_HANDLERS_INSTALLED:
        return
    if threading.current_thread() is not threading.main_thread():
        return

    def _on_term_signal(signum: int, frame: Any) -> None:
        raise SignalInterrupted(signum)

    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            cur = signal.getsignal(sig)
            if cur in (signal.SIG_DFL, None):
                signal.signal(sig, _on_term_signal)
        except (ValueError, OSError):
            pass
    _SIGNAL_HANDLERS_INSTALLED = True


atexit.register(terminate_active_children)


def run_cmd(
    argv: list[str],
    *,
    timeout: int = 300,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    on_terminate: Callable[[], None] | None = None,
    cancel_event: threading.Event | None = None,
    orphan_guard: bool | None = None,
) -> subprocess.CompletedProcess[str]:
    if cancel_event is not None and cancel_event.is_set():
        return subprocess.CompletedProcess(argv, -15, "", "CANCELLED")
    _install_termination_signal_handlers()
    use_pg = hasattr(os, "killpg")
    use_orphan_guard = _is_orphan_guard_target(argv) if orphan_guard is None else bool(orphan_guard)
    run_token = uuid.uuid4().hex if (use_orphan_guard or use_pg) else None
    child_env = c_locale_env(env)
    if run_token is not None:
        child_env[_RUN_TOKEN_ENV] = run_token
    reaper_handle = _start_orphan_reaper(run_token) if (use_orphan_guard and run_token is not None) else None
    preexec = _make_pdeathsig_preexec(os.getpid())
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE if input_text is not None else None,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
        "cwd": str(cwd) if cwd is not None else None,
        "env": child_env,
        "start_new_session": use_pg,
    }
    if preexec is not None:
        popen_kwargs["preexec_fn"] = preexec
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except Exception:
        _stop_orphan_reaper(reaper_handle)
        raise
    entry: dict[str, Any] = {
        "proc": proc,
        "use_pg": use_pg,
        "argv": list(argv),
        "on_terminate": on_terminate,
        "run_token": run_token,
        "terminating": False,
    }
    with _ACTIVE_LOCK:
        _ACTIVE_CHILDREN[proc.pid] = entry
    cancel_stop = threading.Event()
    watcher: threading.Thread | None = None
    if cancel_event is not None:
        def _cancel_watcher() -> None:
            while not cancel_stop.is_set():
                if cancel_event.wait(0.05):
                    if cancel_stop.is_set():
                        return
                    with _ACTIVE_LOCK:
                        if entry["terminating"]:
                            return
                        entry["terminating"] = True
                    if proc.poll() is None:
                        _terminate_process_tree(
                            proc,
                            use_pg=use_pg,
                            argv=argv,
                            on_terminate=on_terminate,
                            grace_secs=0.4,
                            drain_pipes=False,
                            run_token=run_token,
                        )
                    return

        watcher = threading.Thread(target=_cancel_watcher, name="gpu_triage_cancel", daemon=True)
        watcher.start()
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
        if use_orphan_guard and run_token is not None:
            strays = _collect_token_pids(run_token)
            if strays:
                _terminate_process_tree(
                    proc,
                    use_pg=use_pg,
                    argv=argv,
                    on_terminate=on_terminate,
                    grace_secs=0.3,
                    drain_pipes=False,
                    run_token=run_token,
                )
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)
    except subprocess.TimeoutExpired as exc:
        out_parts: list[str] = [_coerce_text(exc.output)]
        err_parts: list[str] = [_coerce_text(exc.stderr)]
        with _ACTIVE_LOCK:
            already_term = bool(entry["terminating"])
            entry["terminating"] = True
        if not already_term:
            d_out, d_err, _eperm = _terminate_process_tree(
                proc,
                use_pg=use_pg,
                argv=argv,
                on_terminate=on_terminate,
                grace_secs=1.5,
                drain_pipes=True,
                run_token=run_token,
            )
            if d_out:
                out_parts.append(d_out)
            if d_err:
                err_parts.append(d_err)
        raise subprocess.TimeoutExpired(
            argv,
            timeout,
            output="".join(p for p in out_parts if p),
            stderr="".join(p for p in err_parts if p),
        ) from None
    except BaseException:
        with _ACTIVE_LOCK:
            already_term = bool(entry["terminating"])
            entry["terminating"] = True
        if not already_term:
            _terminate_process_tree(
                proc,
                use_pg=use_pg,
                argv=argv,
                on_terminate=on_terminate,
                grace_secs=0.8,
                drain_pipes=False,
                run_token=run_token,
            )
        raise
    finally:
        cancel_stop.set()
        if watcher is not None:
            watcher.join(timeout=1.0)
        with _ACTIVE_LOCK:
            _ACTIVE_CHILDREN.pop(proc.pid, None)
        _stop_orphan_reaper(reaper_handle)


def detect_no_new_privs() -> bool:
    try:
        txt = Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"^NoNewPrivs:\s*(\d+)", txt, re.MULTILINE)
        return bool(m and int(m.group(1)) == 1)
    except OSError:
        return False


def find_nvidia_bin(name: str) -> str:
    """Locate an NVIDIA/CUDA binary across CUDA_HOME, CUDA_PATH, PATH, and directories from `config/file_routing.toml`."""
    from .file_routing import host_paths_cfg

    candidates: list[str | None] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_key, "").strip()
        if root:
            candidates.append(str(Path(root) / "bin" / name))
    candidates.append(shutil.which(name))
    for d in host_paths_cfg().get("cuda_bin_dirs") or ():
        candidates.append(str(Path(str(d)) / name))
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError(f"`{name}` not found on CUDA_HOME/CUDA_PATH, PATH, or configured CUDA directories.")


def find_nvidia_bin_optional(name: str) -> str | None:
    """Return path to an NVIDIA/CUDA binary or None when absent."""
    try:
        return find_nvidia_bin(name)
    except RuntimeError:
        return None


@contextlib.contextmanager
def locked_gpu_clocks(clocks_mhz: int | None, *, gpu_idx: int | None = None) -> Iterator[None]:
    """Pin GPU SM clocks via `sudo -n nvidia-smi [-i G] -lgc M,M` and guarantee `-rgc` unlock on exit/signal."""
    if clocks_mhz and clocks_mhz > 0 and not shutil.which("nvidia-smi"):
        from .xe_profiler import _detect_intel_card, locked_xe_clocks
        if _detect_intel_card() is not None:
            with locked_xe_clocks(clocks_mhz):
                yield
            return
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
    gpu_flag = ["-i", str(int(gpu_idx))] if gpu_idx is not None else []
    res = run_cmd(["sudo", "-n", smi, *gpu_flag, "-lgc", f"{clocks_mhz},{clocks_mhz}"], timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to lock GPU clocks to {clocks_mhz} MHz: {(res.stderr or res.stdout).strip()}")

    unlocked = False

    def _unlock() -> None:
        nonlocal unlocked
        if not unlocked:
            unlocked = True
            try:
                run_cmd(["sudo", "-n", smi, *gpu_flag, "-rgc"], timeout=20)
            except Exception:
                pass

    prev_int: Any = None
    prev_term: Any = None
    prev_hup: Any = None
    installed_sigs = False

    def _sig_handler(signum: int, frame: Any) -> None:
        raise SignalInterrupted(signum)

    try:
        try:
            prev_int = signal.getsignal(signal.SIGINT)
            prev_term = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
            if hasattr(signal, "SIGHUP"):
                prev_hup = signal.getsignal(signal.SIGHUP)
                signal.signal(signal.SIGHUP, _sig_handler)
            installed_sigs = True
        except ValueError:
            installed_sigs = False
        yield
    finally:
        _unlock()
        if installed_sigs:
            try:
                signal.signal(signal.SIGINT, prev_int)
                signal.signal(signal.SIGTERM, prev_term)
                if hasattr(signal, "SIGHUP") and prev_hup is not None:
                    signal.signal(signal.SIGHUP, prev_hup)
            except Exception:
                pass


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".diag_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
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
    spread_denom = abs(lo) if abs(lo) > 1e-9 else max(1e-9, abs(med))
    spread_pct = round(100.0 * (hi - lo) / spread_denom, 2)

    s = sorted(vals)
    best_gap = -1.0
    split_idx = 0
    for i in range(len(s) - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            split_idx = i
    max_gap_pct = round(100.0 * best_gap / max(1e-9, abs(mean)), 2)
    low_c = s[: split_idx + 1]
    high_c = s[split_idx + 1 :]
    min_cluster_sz = 2 if len(vals) >= 4 else 1
    bimodal = bool(spread_pct >= 10.0 and max_gap_pct >= 5.0 and len(low_c) >= min_cluster_sz and len(high_c) >= min_cluster_sz)
    clusters: dict[str, Any] | None = None
    if bimodal:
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
