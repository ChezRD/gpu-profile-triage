"""All-4 compute-sanitizer runner (memcheck, initcheck[global+shared], racecheck[hazard], synccheck)."""
from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .common import find_nvidia_bin, format_timeout_tail, gpu_lock, run_cmd

DEFAULT_TOOLS = ["memcheck", "initcheck", "racecheck", "synccheck"]
DEFAULT_EDGE_BLOCK_DIMS: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_EDGE_SIZES: tuple[int, ...] = (1, 17, 31, 32, 33, 65)
_ERR_SUMMARY_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error", re.IGNORECASE)
_RACE_SUMMARY_RE = re.compile(r"RACECHECK SUMMARY:.*?\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)", re.IGNORECASE)
_ORIG_RUN_CMD = run_cmd


def _resolve_sanitize_jobs(n_tools: int) -> int:
    if n_tools <= 1 or run_cmd is not _ORIG_RUN_CMD:
        return 1
    raw = os.environ.get("GPU_TRIAGE_SANITIZE_JOBS", "").strip()
    if raw:
        try:
            return max(1, min(n_tools, int(raw)))
        except ValueError:
            pass
    return max(1, min(n_tools, 4))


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
    for tool in selected:
        if tool not in ("memcheck", "initcheck", "racecheck", "synccheck"):
            raise RuntimeError(f"Unsupported sanitizer tool `{tool}`")

    def _run_one_tool(tool: str) -> tuple[str, dict[str, Any], int]:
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
            res = run_cmd(argv, timeout=timeout_secs, orphan_guard=True)
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            tail = format_timeout_tail(exc, max_lines=6)
            tail_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()][:5]
            return (
                tool,
                {
                    "passed": False,
                    "timed_out": True,
                    "errors": 1,
                    "warnings": 0,
                    "exit_code": 124,
                    "elapsed_ms": elapsed_ms,
                    "sample_errors": [f"TIMEOUT after {timeout_secs}s (process tree terminated)", *tail_lines],
                },
                1,
            )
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
        if res.returncode != 0:
            non_banner = [
                ln.strip()
                for ln in ((res.stderr or "") + "\n" + (res.stdout or "")).splitlines()
                if ln.strip() and not ln.strip().startswith("=========")
            ][-3:]
            for ln in non_banner:
                if len(samples) < 8 and ln not in samples:
                    samples.append(ln[:200])
            if not samples:
                samples.append(f"process exited rc={res.returncode}")
        ok = (res.returncode == 0 and not missing_summary and err_cnt == 0 and warn_cnt == 0)
        return (
            tool,
            {
                "passed": ok,
                "errors": err_cnt,
                "warnings": warn_cnt,
                "exit_code": res.returncode,
                "elapsed_ms": elapsed_ms,
                "sample_errors": samples if not ok else [],
            },
            err_cnt + warn_cnt,
        )

    results: dict[str, Any] = {}
    total_errors = 0
    all_passed = True
    san_jobs = _resolve_sanitize_jobs(len(selected))

    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock):
        if san_jobs > 1:
            with ThreadPoolExecutor(max_workers=san_jobs) as pool:
                tool_rows = list(pool.map(_run_one_tool, selected))
        else:
            tool_rows = [_run_one_tool(t) for t in selected]
        for tool, trow, err_sum in tool_rows:
            results[tool] = trow
            total_errors += err_sum
            if not trow["passed"]:
                all_passed = False

    caveats: list[str] = []
    if results.get("racecheck", {}).get("passed"):
        caveats.append(
            "racecheck_sm89_135_blindspot: on sm_89 + CUDA 13.5, `racecheck --racecheck-report all` can return 0 hazards "
            "on same-phase __shared__ atomicAdd/atomicMax vs plain read and cross-warp shared hazards; pair with `faial --mode drf`."
        )
    if results.get("synccheck", {}).get("passed"):
        caveats.append(
            "synccheck_sm89_135_blindspot: on sm_89 + CUDA 13.5, `synccheck` can return 0 errors on divergent "
            "`bar.warp.sync 0xffffffff` lowered via `BSSY`+`CALL.REL.NOINC` thunk; pair with `sync-check` / `faial --mode sync`."
        )

    return {
        "kind": "sanitize",
        "command": cmd_argv,
        "gpu_lock": use_gpu_lock,
        "passed": all_passed,
        "total_errors": total_errors,
        "tools": results,
        "caveats": caveats,
    }


def run_sanitize_matrix(
    cmd_builder: Callable[[int, int], list[str]],
    *,
    block_dims: tuple[int, ...] | list[int] = DEFAULT_EDGE_BLOCK_DIMS,
    sizes: tuple[int, ...] | list[int] = DEFAULT_EDGE_SIZES,
    tools: list[str] | None = None,
    kernel_name: str | None = None,
    print_limit: int = 20,
    launch_timeout: int = 60,
    timeout_secs: int = 180,
    use_gpu_lock: bool = True,
    gpu_idx: int = 0,
) -> dict[str, Any]:
    """Run `run_sanitize` (preserving `--initcheck-address-space all` and `--racecheck-report all`) across edge geometries."""
    cases: list[dict[str, Any]] = []
    failed_cases: list[str] = []
    total_errors = 0
    with gpu_lock(gpu=gpu_idx, enabled=use_gpu_lock):
        for bd in block_dims:
            for sz in sizes:
                argv = cmd_builder(int(bd), int(sz))
                rep = run_sanitize(
                    argv,
                    tools=tools,
                    kernel_name=kernel_name,
                    print_limit=print_limit,
                    launch_timeout=launch_timeout,
                    timeout_secs=timeout_secs,
                    use_gpu_lock=False,
                    gpu_idx=gpu_idx,
                )
                ok = bool(rep.get("passed"))
                err_n = int(rep.get("total_errors") or 0)
                total_errors += err_n
                label = f"b={bd},n={sz}"
                if not ok:
                    failed_cases.append(label)
                cases.append({
                    "label": label,
                    "block_dim": int(bd),
                    "size": int(sz),
                    "passed": ok,
                    "total_errors": err_n,
                    "tools": rep.get("tools") or {},
                })
    return {
        "kind": "sanitize_matrix",
        "block_dims": [int(b) for b in block_dims],
        "sizes": [int(s) for s in sizes],
        "case_count": len(cases),
        "failed_cases": failed_cases,
        "total_errors": total_errors,
        "passed": len(failed_cases) == 0 and len(cases) > 0,
        "cases": cases,
    }
