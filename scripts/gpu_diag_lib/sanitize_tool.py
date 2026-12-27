"""All-4 compute-sanitizer runner (memcheck, initcheck[global+shared], racecheck[hazard], synccheck)."""
from __future__ import annotations

import re
import subprocess
import time
from typing import Any

from .common import find_nvidia_bin, format_timeout_tail, gpu_lock, run_cmd

DEFAULT_TOOLS = ["memcheck", "initcheck", "racecheck", "synccheck"]
_ERR_SUMMARY_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error", re.I)
_RACE_SUMMARY_RE = re.compile(r"RACECHECK SUMMARY:.*?\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)", re.I)


def run_sanitize(
    cmd_argv: list[str],
    *,
    tools: list[str] | None = None,
    kernel_name: str | None = None,
    print_limit: int = 20,
    launch_timeout: int = 60,
    timeout_secs: int = 180,
    use_gpu_lock: bool = True,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Run all selected `compute-sanitizer` tools fail-closed with `--error-exitcode=1` and SMEM initcheck."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `sanitize`.")
    san_bin = find_nvidia_bin("compute-sanitizer")
    selected = tools or list(DEFAULT_TOOLS)
    results: dict[str, Any] = {}
    total_errors = 0
    all_passed = True

    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock):
        for tool in selected:
            if tool not in ("memcheck", "initcheck", "racecheck", "synccheck"):
                raise RuntimeError(f"Unsupported sanitizer tool `{tool}`")
            argv = [
                san_bin,
                "--tool", tool,
                "--error-exitcode=1",
                f"--print-limit={print_limit}",
                f"--launch-timeout={launch_timeout}",
            ]
            if tool == "initcheck":
                # Default is global only; pass `all` to also catch uninitialized __shared__ memory reads!
                argv.extend(["--initcheck-address-space", "all"])
            elif tool == "racecheck":
                argv.extend(["--racecheck-report", "all"])
            if kernel_name:
                argv.extend(["--kernel-name", kernel_name])
            argv.extend(cmd_argv)

            t0 = time.monotonic()
            try:
                res = run_cmd(argv, timeout=timeout_secs)
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                tail = format_timeout_tail(exc, max_lines=6)
                tail_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()][:5]
                all_passed = False
                total_errors += 1
                results[tool] = {
                    "passed": False,
                    "timed_out": True,
                    "errors": 1,
                    "warnings": 0,
                    "exit_code": 124,
                    "elapsed_ms": elapsed_ms,
                    "sample_errors": [f"TIMEOUT after {timeout_secs}s (process tree terminated)", *tail_lines],
                }
                continue
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            out = (res.stdout or "") + "\n" + (res.stderr or "")
            err_matches = _ERR_SUMMARY_RE.findall(out)
            missing_summary = not err_matches
            err_cnt = sum(int(x) for x in err_matches) if err_matches else 1
            warn_cnt = 0
            if tool == "racecheck":
                # `racecheck --racecheck-report all` reports intra-warp / cp.async RAW hazards
                # as warnings with `0 errors` and exit code 0 unless warnings are fail-closed!
                rc_matches = _RACE_SUMMARY_RE.findall(out)
                if rc_matches:
                    missing_summary = False
                    rc_errs = sum(int(e) for e, _ in rc_matches)
                    rc_warns = sum(int(w) for _, w in rc_matches)
                    err_cnt = max(err_cnt if err_matches else 0, rc_errs)
                    warn_cnt = rc_warns
            samples = [
                ln.strip()
                for ln in out.splitlines()
                if ln.strip().startswith("=========") and not ln.strip().startswith("========= COMPUTE-SANITIZER")
                and "ERROR SUMMARY: 0" not in ln
                and "(0 errors, 0 warnings)" not in ln
            ][:6]
            if missing_summary and res.returncode == 0:
                samples.insert(0, "compute-sanitizer emitted no ERROR SUMMARY (0 CUDA contexts or truncated output)")
            if res.returncode != 0 and err_cnt == 0 and warn_cnt == 0:
                err_cnt = 1
                if not samples:
                    tail_lines = [ln.strip() for ln in (res.stderr or res.stdout or "").splitlines() if ln.strip()][-3:]
                    samples.append(f"process exited rc={res.returncode}: {' | '.join(tail_lines)}"[:200])
            ok = (res.returncode == 0 and not missing_summary and err_cnt == 0 and warn_cnt == 0)
            if not ok:
                all_passed = False
            total_errors += err_cnt + warn_cnt
            results[tool] = {
                "passed": ok,
                "errors": err_cnt,
                "warnings": warn_cnt,
                "exit_code": res.returncode,
                "elapsed_ms": elapsed_ms,
                "sample_errors": samples if not ok else [],
            }

    return {
        "kind": "sanitize",
        "command": cmd_argv,
        "gpu_lock": use_gpu_lock,
        "passed": all_passed,
        "total_errors": total_errors,
        "tools": results,
    }
