"""Parallel multi-quant batch driver for `gpu_diag.py codegen --quants ...`.

Runs independent `gpu_diag.py codegen` worker subprocesses concurrently while:
- pre-warming shared Docker pool containers once so workers share via `LOCK_SH`,
- auto-balancing outer workers (`--jobs`) and inner `GPU_TRIAGE_JOBS` to avoid CPU oversubscription,
- supporting `--fail-fast` early exit via `run_cmd(..., cancel_event=...)` (killing in-flight process trees cleanly),
- merging results strictly in the requested `--quants` order.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root, run_cmd
from .docker_tool import docker_daemon_ready, resolve_fail_fast, resolve_jobs, warm_docker_containers


def _extract_worker_summary(report: dict[str, Any] | None, quant: str, rc: int, elapsed_ms: int, stderr_s: str) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {
            "quant": quant,
            "passed": False,
            "cancelled": False,
            "exit_code": rc,
            "elapsed_ms": elapsed_ms,
            "kernel": None,
            "out_path": None,
            "selected_candidate": None,
            "regs": None,
            "stack_bytes": None,
            "occ_pct": None,
            "faial_drf": None,
            "faial_bc": None,
            "faial_ua": None,
            "failures": [f"WORKER_FAILED(rc={rc}): {(stderr_s or '').strip()[-240:]}"],
        }
    attempts = report.get("attempts") or []
    chosen = next((a for a in attempts if a.get("passed")), attempts[-1] if attempts else {})
    sel_name = chosen.get("candidate") or report.get("selected_candidate")
    ptx = chosen.get("ptxas") or {}
    fai = chosen.get("faial") or {}
    fails = list(chosen.get("failures") or [])
    if not report.get("passed") and not fails:
        fails = [str(report.get("error") or f"codegen failed (rc={rc})")]
    return {
        "quant": quant,
        "passed": bool(report.get("passed")) and rc == 0,
        "cancelled": False,
        "exit_code": rc,
        "elapsed_ms": elapsed_ms,
        "kernel": report.get("kernel_name"),
        "out_path": report.get("out_path"),
        "selected_candidate": sel_name,
        "regs": ptx.get("regs"),
        "stack_bytes": ptx.get("stack_bytes"),
        "occ_pct": ptx.get("occupancy_pct"),
        "faial_drf": fai.get("drf"),
        "faial_bc": fai.get("bc_max"),
        "faial_ua": fai.get("ua_verdict"),
        "failures": fails[:4],
    }


def _build_worker_argv(
    gpu_diag_script: Path,
    *,
    quant: str,
    op: str,
    base_args: Any,
    out_cu: Path | None,
    bench_cu: Path | None,
    json_path: Path,
) -> list[str]:
    argv = [sys.executable, str(gpu_diag_script), "codegen", "--op", op, "--quant", quant, "--json-out", str(json_path)]
    if base_args.sm:
        argv.extend(["--sm", str(base_args.sm)])
    if base_args.rung:
        argv.extend(["--rung", str(base_args.rung)])
    if base_args.sm_count is not None:
        argv.extend(["--sm-count", str(base_args.sm_count)])
    if base_args.l2_mb is not None:
        argv.extend(["--l2-mb", str(base_args.l2_mb)])
    if base_args.vram_gb is not None:
        argv.extend(["--vram-gb", str(base_args.vram_gb)])
    if base_args.batch_size is not None:
        argv.extend(["--batch-size", str(base_args.batch_size)])
    if base_args.n_q_heads is not None:
        argv.extend(["--n-q-heads", str(base_args.n_q_heads)])
    if base_args.n_kv_heads is not None:
        argv.extend(["--n-kv-heads", str(base_args.n_kv_heads)])
    if base_args.split_kv is not None:
        argv.extend(["--split-kv", str(base_args.split_kv)])
    if base_args.split_size is not None:
        argv.extend(["--split-size", str(base_args.split_size)])
    if base_args.split_k is not None:
        argv.extend(["--split-k", str(base_args.split_k)])
    if base_args.batch_invariant:
        argv.append("--batch-invariant")
    if base_args.d_m_ptr:
        argv.append("--d-m-ptr")
    if base_args.epilogue:
        argv.extend(["--epilogue", str(base_args.epilogue)])
    if base_args.out_epilogue:
        argv.extend(["--out-epilogue", str(base_args.out_epilogue)])
    if base_args.io_dtype:
        argv.extend(["--io-dtype", str(base_args.io_dtype)])
    if base_args.kv_pack:
        argv.extend(["--kv-pack", str(base_args.kv_pack)])
    if base_args.page_tokens is not None:
        argv.extend(["--page-tokens", str(base_args.page_tokens)])
    if base_args.scale_fmt:
        argv.extend(["--scale-fmt", str(base_args.scale_fmt)])
    if base_args.fast_exp:
        argv.extend(["--fast-exp", str(base_args.fast_exp)])
    if base_args.anti_licm:
        argv.append("--anti-licm")
    if base_args.mma_throughput:
        argv.extend(["--mma-throughput", str(base_args.mma_throughput)])
    if base_args.group_m is not None:
        argv.extend(["--group-m", str(base_args.group_m)])
    if base_args.states is not None:
        argv.extend(["--states", str(base_args.states)])
    if base_args.steps is not None:
        argv.extend(["--steps", str(base_args.steps)])
    if base_args.m_dim is not None:
        argv.extend(["-M", str(base_args.m_dim)])
    if base_args.n_dim is not None:
        argv.extend(["-N", str(base_args.n_dim)])
    if base_args.k_dim is not None:
        argv.extend(["-K", str(base_args.k_dim)])
    if base_args.head_dim is not None:
        argv.extend(["--head-dim", str(base_args.head_dim)])
    if base_args.top_k is not None:
        argv.extend(["--top-k", str(base_args.top_k)])
    if base_args.max_regs is not None:
        argv.extend(["--max-regs", str(base_args.max_regs)])
    if base_args.threads is not None:
        argv.extend(["--threads", str(base_args.threads)])
    if base_args.max_smem_kb is not None:
        argv.extend(["--max-smem-kb", str(base_args.max_smem_kb)])
    if base_args.min_ctas is not None:
        argv.extend(["--min-ctas", str(base_args.min_ctas)])
    if base_args.experimental_capmerc_e0m3:
        argv.append("--experimental-capmerc-e0m3")
    if base_args.include_mode:
        argv.append("--include-mode")
    if base_args.no_verify:
        argv.append("--no-verify")
    if base_args.max_candidates is not None:
        argv.extend(["--max-candidates", str(base_args.max_candidates)])
    if out_cu is not None:
        argv.extend(["-o", str(out_cu)])
    if bench_cu is not None:
        argv.extend(["--emit-bench", str(bench_cu)])
    return argv


def run_codegen_batch(
    gpu_diag_script: Path,
    *,
    quants: list[str],
    base_args: Any,
    out_dir: Path | None = None,
    jobs: int | None = None,
    fail_fast: bool | None = None,
    timeout_secs: int = 300,
) -> dict[str, Any]:
    """Execute `gpu_diag.py codegen` across `quants` in parallel with balanced inner `GPU_TRIAGE_JOBS`."""
    clean_quants = [q.strip() for q in quants if q.strip()]
    if not clean_quants:
        raise ValueError("`--quants` requires at least one quant mode.")

    t_wall0 = time.monotonic()
    cpus = os.cpu_count() or 1
    default_outer = max(1, min(4, max(1, cpus // 2)))
    eff_jobs = min(len(clean_quants), resolve_jobs(jobs, default_cap=default_outer))
    inner_jobs = max(1, min(4, max(1, cpus // max(1, eff_jobs))))
    eff_fail_fast = resolve_fail_fast(fail_fast)
    cancel_event: threading.Event | None = threading.Event() if eff_fail_fast else None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-warm faial pool container once so parallel workers hit LOCK_SH without racing cold start.
    if not getattr(base_args, "no_verify", False):
        try:
            if docker_daemon_ready()[0]:
                mounts = [get_work_tmp_root()]
                if out_dir is not None:
                    mounts.append(out_dir.resolve())
                warm_docker_containers(["faial"], mounts=mounts, auto_build=True)
        except Exception:
            pass

    work_dir = Path(tempfile.mkdtemp(prefix="gd_cg_batch_", dir=str(get_work_tmp_root())))
    worker_env = dict(os.environ)
    worker_env["GPU_TRIAGE_JOBS"] = str(inner_jobs)
    if eff_fail_fast:
        worker_env["GPU_TRIAGE_FAIL_FAST"] = "1"

    def _run_one(quant: str) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {
                "quant": quant,
                "passed": False,
                "cancelled": True,
                "exit_code": 0,
                "elapsed_ms": 0,
                "kernel": None,
                "out_path": None,
                "selected_candidate": None,
                "regs": None,
                "stack_bytes": None,
                "occ_pct": None,
                "faial_drf": None,
                "faial_bc": None,
                "faial_ua": None,
                "failures": [],
            }
        safe_q = quant.replace("/", "_").replace(" ", "_")
        out_cu = (out_dir / f"{base_args.op}_{safe_q}.cu") if out_dir is not None else None
        bench_cu = (out_dir / f"bench_{base_args.op}_{safe_q}.cu") if (out_dir is not None and base_args.emit_bench is not None) else None
        json_path = work_dir / f"{safe_q}.json"
        argv = _build_worker_argv(
            gpu_diag_script,
            quant=quant,
            op=str(base_args.op),
            base_args=base_args,
            out_cu=out_cu,
            bench_cu=bench_cu,
            json_path=json_path,
        )
        t0 = time.monotonic()
        try:
            res = run_cmd(argv, timeout=timeout_secs, env=worker_env, cancel_event=cancel_event)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "quant": quant,
                    "passed": False,
                    "cancelled": True,
                    "exit_code": 0,
                    "elapsed_ms": elapsed_ms,
                    "kernel": None,
                    "out_path": None,
                    "selected_candidate": None,
                    "regs": None,
                    "stack_bytes": None,
                    "occ_pct": None,
                    "faial_drf": None,
                    "faial_bc": None,
                    "faial_ua": None,
                    "failures": [],
                }
            report: dict[str, Any] | None = None
            if json_path.is_file():
                try:
                    report = json.loads(json_path.read_text(encoding="utf-8"))
                except Exception:
                    report = None
            row = _extract_worker_summary(report, quant, res.returncode, elapsed_ms, res.stderr or res.stdout or "")
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if cancel_event is not None and cancel_event.is_set():
                return {
                    "quant": quant,
                    "passed": False,
                    "cancelled": True,
                    "exit_code": 0,
                    "elapsed_ms": elapsed_ms,
                    "kernel": None,
                    "out_path": None,
                    "selected_candidate": None,
                    "regs": None,
                    "stack_bytes": None,
                    "occ_pct": None,
                    "faial_drf": None,
                    "faial_bc": None,
                    "faial_ua": None,
                    "failures": [],
                }
            row = _extract_worker_summary(None, quant, 124, elapsed_ms, f"{type(exc).__name__}: {exc}")

        if eff_fail_fast and not row["passed"] and cancel_event is not None:
            cancel_event.set()
        return row

    try:
        rows_by_q: dict[str, dict[str, Any]] = {}
        if eff_jobs > 1 and len(clean_quants) > 1:
            with ThreadPoolExecutor(max_workers=eff_jobs) as pool:
                fut_to_q = {pool.submit(_run_one, q): q for q in clean_quants}
                for fut in as_completed(fut_to_q):
                    if fut.cancelled():
                        continue
                    q_key = fut_to_q[fut]
                    row = fut.result()
                    rows_by_q[q_key] = row
                    if eff_fail_fast and not row["passed"] and not row["cancelled"]:
                        if cancel_event is not None:
                            cancel_event.set()
                        for other_fut in fut_to_q:
                            if not other_fut.done():
                                other_fut.cancel()
        else:
            for q in clean_quants:
                row = _run_one(q)
                rows_by_q[q] = row
                if eff_fail_fast and not row["passed"] and not row["cancelled"] and cancel_event is not None:
                    cancel_event.set()

        ordered_rows: list[dict[str, Any]] = []
        for q in clean_quants:
            if q in rows_by_q:
                ordered_rows.append(rows_by_q[q])
            else:
                ordered_rows.append({
                    "quant": q,
                    "passed": False,
                    "cancelled": True,
                    "exit_code": 0,
                    "elapsed_ms": 0,
                    "kernel": None,
                    "out_path": None,
                    "selected_candidate": None,
                    "regs": None,
                    "stack_bytes": None,
                    "occ_pct": None,
                    "faial_drf": None,
                    "faial_bc": None,
                    "faial_ua": None,
                    "failures": [],
                })

        passed_cnt = sum(1 for r in ordered_rows if r["passed"])
        cancelled_quants = [r["quant"] for r in ordered_rows if r["cancelled"]]
        failed_quants = [r["quant"] for r in ordered_rows if not r["passed"] and not r["cancelled"]]
        return {
            "kind": "codegen_batch",
            "op": str(base_args.op),
            "sm": base_args.sm,
            "rung": base_args.rung,
            "out_dir": str(out_dir) if out_dir is not None else None,
            "jobs": eff_jobs,
            "inner_jobs": inner_jobs,
            "fail_fast": eff_fail_fast,
            "early_exit": bool(cancelled_quants),
            "total": len(ordered_rows),
            "passed_count": passed_cnt,
            "failed_count": len(failed_quants),
            "cancelled_count": len(cancelled_quants),
            "failed_quants": failed_quants,
            "cancelled_quants": cancelled_quants,
            "passed": len(failed_quants) == 0 and len(cancelled_quants) == 0,
            "wall_ms": int((time.monotonic() - t_wall0) * 1000),
            "rows": ordered_rows,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def print_codegen_batch(data: dict[str, Any], *, full: bool = False) -> None:
    tgt = data.get("sm") or data.get("rung") or "?"
    verdict = "PASS" if data.get("passed") else "FAIL"
    print(
        f"CUDA Codegen Batch ({data.get('op')} @ {tgt}, jobs={data.get('jobs')}x{data.get('inner_jobs')}, "
        f"fail_fast={data.get('fail_fast')}): {verdict} | "
        f"{data.get('passed_count')}/{data.get('total')} PASS, "
        f"failed={data.get('failed_count')}, cancelled={data.get('cancelled_count')} "
        f"({data.get('wall_ms')}ms)"
    )
    for r in (data.get("rows") or []):
        st = "CANCELLED" if r.get("cancelled") else ("PASS" if r.get("passed") else "FAIL")
        if r.get("cancelled"):
            print(f"  {data.get('op')}/{r['quant']:14s} -> CANCELLED ({r.get('elapsed_ms')}ms)")
            continue
        print(
            f"  {data.get('op')}/{r['quant']:14s} -> {st:4s} ({r.get('elapsed_ms')}ms) | "
            f"cand={r.get('selected_candidate')} reg={r.get('regs')} stk={r.get('stack_bytes')}B "
            f"occ={r.get('occ_pct')}% faial(drf={r.get('faial_drf')},bc={r.get('faial_bc')},ua={r.get('faial_ua')})"
        )
        if not r.get("passed") or full:
            for fl in (r.get("failures") or [])[: (4 if full else 2)]:
                print(f"    [FAIL] {fl}")
