"""Intel Xe clock-locked trace (`xe-trace`) and hardware hotspot (`xe-hotspots`) runners."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..common import atomic_write_json, robust_cv_and_bimodality, run_cmd
from ..config_loader import load_xe_profiler_rules_cfg
from .parsers import (
    _parse_unitrace_chrome_json,
    _parse_unitrace_kernel_props,
    _parse_unitrace_metric_query,
    _parse_vtune_csv,
    _to_float,
    _vtune_rows_to_kernels,
)
from .samplers import (
    _parse_intel_gpu_top_stream,
    _sample_proc_and_mem,
    _sample_xe_throttle,
    _sample_xpu_smi,
    _summarize_igt_samples,
)
from .sysfs_env import _detect_intel_card, _find_intel_bin, _intel_gpu_meta, locked_xe_clocks

_PROF_CFG = load_xe_profiler_rules_cfg()
_TRACE_TH = _PROF_CFG.get("trace_thresholds") or {}
_ONEAPI_LIB_DIR = Path(str((_PROF_CFG.get("sysfs") or {}).get("oneapi_lib_dir") or "/opt/intel/oneapi/compiler/latest/lib"))


def _with_oneapi_ld_path(base_env: dict[str, str]) -> dict[str, str]:
    env = dict(base_env)
    if _ONEAPI_LIB_DIR.is_dir():
        cur_ld = env.get("LD_LIBRARY_PATH") or ""
        if str(_ONEAPI_LIB_DIR) not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{cur_ld}:{_ONEAPI_LIB_DIR}" if cur_ld else str(_ONEAPI_LIB_DIR)
    return env


def _single_xe_trace_run(
    cmd_argv: list[str],
    out_root: Path,
    *,
    chosen: str,
    interval_ms: int,
    timeout_secs: int,
    rounds: int | None,
    clocks_mhz: int | None,
    vtune_bin: str | None,
    unitrace_bin: str | None,
    igt_bin: str | None,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    card = _detect_intel_card()
    drv_name = (card / "device/driver").resolve().name if (card is not None and (card / "device/driver").exists()) else None
    igt_proc: subprocess.Popen[str] | None = None
    igt_log = out_root / "intel_gpu_top.json"
    if igt_bin and drv_name != "xe":
        igt_f = igt_log.open("w", encoding="utf-8")
        igt_proc = subprocess.Popen(
            ["sudo", "-n", igt_bin, "-J", "-s", str(max(20, int(interval_ms)))],
            stdout=igt_f,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    run_argv = list(cmd_argv)
    ut_json: Path | None = None
    vt_dir: Path | None = None
    if chosen == "unitrace" and unitrace_bin:
        ut_json = out_root / "unitrace.json"
        run_argv = [
            unitrace_bin,
            "--opencl",
            "--chrome-device-logging",
            "--chrome-call-logging",
            "--device-timing",
            "--host-timing",
            "--output-format", "json",
            "--output-dir-path", str(out_root),
            *cmd_argv,
        ]
    elif chosen == "vtune" and vtune_bin:
        vt_dir = out_root / "vtune_offload"
        if vt_dir.exists():
            shutil.rmtree(vt_dir, ignore_errors=True)
        run_argv = [vtune_bin, "-collect", "gpu-offload", "-result-dir", str(vt_dir), "--", *cmd_argv]

    mem_stats: dict[str, Any] = {}
    xpu_live: dict[str, Any] = {}
    xe_throttle: dict[str, Any] = {}
    run_env = _with_oneapi_ld_path(os.environ)
    t0 = time.monotonic()
    proc = subprocess.Popen(run_argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=run_env)
    stop_ev = threading.Event()
    mon = threading.Thread(target=_sample_proc_and_mem, args=(proc.pid, stop_ev, mem_stats), daemon=True)
    mon.start()
    xmon = threading.Thread(target=_sample_xpu_smi, args=(_find_intel_bin("xpu-smi"), stop_ev, xpu_live), daemon=True)
    xmon.start()
    tmon = threading.Thread(target=_sample_xe_throttle, args=(card, stop_ev, xe_throttle), daemon=True)
    tmon.start()
    timed_out = False
    try:
        stdout_txt, _ = proc.communicate(timeout=timeout_secs)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout_txt, _ = proc.communicate()
        rc = 124
        timed_out = True
    finally:
        wall_ms = (time.monotonic() - t0) * 1000.0
        stop_ev.set()
        mon.join(timeout=2.0)
        tmon.join(timeout=2.0)
        xmon.join(timeout=2.0)
        if igt_proc is not None:
            run_cmd(["sudo", "-n", "kill", "-INT", str(igt_proc.pid)], timeout=5)
            try:
                igt_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                igt_proc.kill()

    (out_root / "stdout.log").write_text(stdout_txt or "", encoding="utf-8")
    igt_summary: dict[str, Any] = {}
    if igt_log.is_file():
        samples = _parse_intel_gpu_top_stream(igt_log.read_text(encoding="utf-8", errors="ignore"))
        igt_summary = _summarize_igt_samples(samples)
    if not igt_summary.get("samples") and (xpu_live.get("samples") or xe_throttle.get("samples")):
        igt_summary = {
            "samples": int(xpu_live.get("samples") or xe_throttle.get("samples") or 0),
            "source": "xpu_smi+sysfs" if xpu_live.get("samples") else "sysfs",
            "active_window_pct": 100.0 if ((xpu_live.get("gpu_util_pct") or {}).get("max") or 0.0) > 0.0 else 0.0,
            "active_compute_busy_pct": xpu_live.get("gpu_util_pct"),
            "active_blitter_busy_pct": xpu_live.get("copy_engine_pct"),
            "freq_actual_mhz": xe_throttle.get("sysfs_act_freq_mhz"),
            "active_freq_actual_mhz": xe_throttle.get("sysfs_act_freq_mhz"),
            "power_gpu_w": xpu_live.get("gpu_power_w"),
        }

    kernels: list[dict[str, Any]] = []
    memcpy_rows: list[dict[str, Any]] = []
    vtune_summary_text = ""
    gpu_busy_ms = 0.0
    gpu_idle_ms = 0.0
    gpu_idle_pct = 100.0
    exposed_dma_ms = 0.0
    dma_overlap_ms = 0.0
    dma_overlap_pct = 0.0
    event_reset_calls = 0
    event_reset_ms = 0.0
    event_pool_create_calls = 0
    event_pool_create_ms = 0.0
    hot_alloc_calls = 0
    hot_alloc_ms = 0.0
    host_sync_calls = 0
    host_sync_ms = 0.0
    window_ms = wall_ms

    if chosen == "unitrace" and ut_json:
        cands = [f for f in sorted(out_root.glob("*.json")) if f.name != "intel_gpu_top.json"]
        if cands:
            ut = _parse_unitrace_chrome_json(cands[0])
            kernels = ut["kernels"]
            memcpy_rows = ut["memcpy_summary"]
            exposed_dma_ms = float(ut.get("exposed_dma_ms") or 0.0)
            dma_overlap_ms = float(ut.get("dma_overlap_ms") or 0.0)
            dma_overlap_pct = float(ut.get("dma_overlap_pct") or 0.0)
            event_reset_calls = int(ut.get("event_reset_calls") or 0)
            event_reset_ms = float(ut.get("event_reset_ms") or 0.0)
            event_pool_create_calls = int(ut.get("event_pool_create_calls") or 0)
            event_pool_create_ms = float(ut.get("event_pool_create_ms") or 0.0)
            hot_alloc_calls = int(ut.get("hot_alloc_calls") or 0)
            hot_alloc_ms = float(ut.get("hot_alloc_ms") or 0.0)
            host_sync_calls = int(ut.get("host_sync_calls") or 0)
            host_sync_ms = float(ut.get("host_sync_ms") or 0.0)
            if ut["gpu_span_ms"] > 0:
                window_ms = ut["gpu_span_ms"]
                gpu_busy_ms = ut["gpu_busy_ms"]
                gpu_idle_ms = ut["gpu_idle_ms"]
                gpu_idle_pct = ut["gpu_idle_pct"]
        if not kernels:
            in_dev_tbl = False
            for ln in (stdout_txt or "").splitlines():
                if "Device Timing Results" in ln or ("Kernel," in ln and "Calls," in ln):
                    in_dev_tbl = True
                    continue
                if in_dev_tbl and "," in ln:
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) >= 4:
                        calls_f = _to_float(parts[1])
                        time_ns_f = _to_float(parts[2])
                        if calls_f and time_ns_f and calls_f >= 1:
                            ms = time_ns_f / 1e6
                            kernels.append({
                                "name": parts[0],
                                "short_name": parts[0][:90],
                                "calls": int(calls_f),
                                "total_ms": round(ms, 4),
                                "avg_ms": round(ms / int(calls_f), 4),
                                "avg_us": round((ms * 1000.0) / int(calls_f), 2),
                                "min_ms": 0.0,
                                "max_ms": 0.0,
                                "grid_max": None,
                                "block_threads": None,
                                "regs": None,
                                "pct_kernel_time": 0.0,
                                "flags": [],
                            })
            if kernels:
                tot_k = sum(k["total_ms"] for k in kernels)
                for k in kernels:
                    k["pct_kernel_time"] = round(100.0 * k["total_ms"] / tot_k, 2) if tot_k > 0 else 0.0
                kernels.sort(key=lambda x: -x["total_ms"])
                gpu_busy_ms = round(tot_k, 3)
                gpu_idle_ms = round(max(0.0, wall_ms - gpu_busy_ms), 3)
                gpu_idle_pct = round(100.0 * gpu_idle_ms / max(1e-6, wall_ms), 2)
    elif chosen == "vtune" and vt_dir and vt_dir.is_dir() and vtune_bin:
        r_sum = run_cmd([vtune_bin, "-report", "summary", "-r", str(vt_dir)], timeout=60)
        r_hot = run_cmd([vtune_bin, "-report", "hotspots", "-r", str(vt_dir), "-group-by=computing-task", "-format=csv"], timeout=60)
        vtune_summary_text = (r_sum.stdout or "")[:8000]
        if r_hot.returncode == 0:
            kernels = _vtune_rows_to_kernels(_parse_vtune_csv(r_hot.stdout or ""))
            gpu_busy_ms = sum(k["total_ms"] for k in kernels)
            gpu_idle_ms = max(0.0, wall_ms - gpu_busy_ms)
            gpu_idle_pct = round(100.0 * gpu_idle_ms / max(1e-6, wall_ms), 2)

    act_rcs = (igt_summary.get("active_compute_busy_pct") or {}).get("mean")
    act_bcs = (igt_summary.get("active_blitter_busy_pct") or {}).get("mean")
    act_win_pct = float(igt_summary.get("active_window_pct") or 0.0)
    if not kernels and act_rcs is not None:
        eff_busy_frac = (act_win_pct / 100.0) * (act_rcs / 100.0)
        gpu_busy_ms = round(wall_ms * eff_busy_frac, 3)
        gpu_idle_ms = round(max(0.0, wall_ms - gpu_busy_ms), 3)
        gpu_idle_pct = round(100.0 - act_rcs, 2)
        kernels = [{
            "name": f"xe_gpu_active_compute ({chosen})",
            "short_name": f"xe_gpu_active_compute ({chosen})",
            "calls": int(igt_summary.get("active_samples") or 1),
            "total_ms": gpu_busy_ms,
            "avg_ms": round(gpu_busy_ms / max(1, int(igt_summary.get("active_samples") or 1)), 4),
            "avg_us": round((gpu_busy_ms * 1000.0) / max(1, int(igt_summary.get("active_samples") or 1)), 2),
            "min_ms": 0.0,
            "max_ms": 0.0,
            "grid_max": None,
            "block_threads": None,
            "regs": None,
            "pct_kernel_time": 100.0,
            "flags": [],
        }]

    warnings: list[str] = []
    autonomy_violations: list[str] = []
    if timed_out:
        warnings.append(f"XE_TIMEOUT: command timed out after {timeout_secs}s")
    starved_pct = float(_TRACE_TH.get("gpu_starved_pct", 50.0))
    trace_busy_pct = (100.0 - gpu_idle_pct) if (kernels and gpu_busy_ms > 0.0) else None
    coarse_xpu_only = (igt_summary.get("source") in ("xpu_smi+sysfs", "sysfs")) and int(igt_summary.get("samples") or 0) <= int(_TRACE_TH.get("coarse_xpu_max_samples", 3))
    if act_rcs is not None and act_rcs < starved_pct and not (coarse_xpu_only and trace_busy_pct is not None and trace_busy_pct >= starved_pct):
        warnings.append(f"XE_GPU_STARVED: active GPU Render/Compute busy={act_rcs:.1f}% (<50%; host CPU/offload/sync bound)")
        autonomy_violations.append(f"XE_GPU_STARVED({act_rcs:.1f}%)")
    if gpu_idle_pct > float(_TRACE_TH.get("gpu_idle_autonomy_pct", 2.0)):
        autonomy_violations.append(f"GPU_IDLE_GT_2PCT({gpu_idle_pct:.2f}%)")
    if act_bcs is not None and act_bcs >= float(_TRACE_TH.get("bcs0_contention_pct", 25.0)):
        warnings.append(
            f"XE_SINGLE_BCS0_CONTENTION: Blitter/BCS0 DMA busy={act_bcs:.1f}% during compute (DG2 has only 1x BCS0; on xe KMD 26.44 BCS0 H2D/D2H chokes active CCS0 compute 2.05-7.03x — prefer by_cpu<=48KiB or intra-kernel fused_eu_h2d/d2h)"
        )
    if dma_overlap_ms >= float(_TRACE_TH.get("dma_overlap_ms", 2.0)):
        warnings.append(
            f"XE_BCS0_CCS0_OVERLAP_CHOKE: {dma_overlap_ms:.2f} ms of DMA overlaps active CCS0 compute ({dma_overlap_pct:.1f}% overlap; on xe KMD 7.0 + L0 26.44 BCS0 H2D/D2H chokes compute 2.05-7.03x — use 2-3T x 32-48KiB by_cpu=1 H2D and/or intra-kernel fused_eu_h2d/d2h)"
        )
    if event_reset_calls >= int(_TRACE_TH.get("event_reset_calls", 1000)):
        warnings.append(
            f"XE_EVENT_RESET_STORM: {event_reset_calls} zeCommandListAppendEventReset calls ({event_reset_ms:.2f} ms; inflates regular CL 3.36x — keep UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 or sparse batch events / ZEX_counter_based_event)"
        )
    if event_pool_create_calls >= int(_TRACE_TH.get("event_pool_create_calls", 10)):
        warnings.append(
            f"XE_EVENT_POOL_CHURN: {event_pool_create_calls} zeEventPoolCreate calls ({event_pool_create_ms:.2f} ms; ~228 us/launch vs 2.12 us counter-based / 2.07 us nullptr — pre-allocate pools or use zeEventCounterBasedCreate)"
        )
    if hot_alloc_calls >= int(_TRACE_TH.get("hot_alloc_calls", 10)):
        warnings.append(
            f"XE_HOT_ALLOC_CHURN: {hot_alloc_calls} hot-window device/host alloc calls ({hot_alloc_ms:.2f} ms; >2 MiB hits 10.9-13.1x xe KMD GEM_CREATE cliff ~330 us/call — pre-allocate reusable arenas)"
        )
    igt_act_freq = (igt_summary.get("active_freq_actual_mhz") or {}).get("mean")
    sys_act_freq = (xe_throttle.get("sysfs_act_freq_mhz") or {}).get("mean")
    act_freq = igt_act_freq if (igt_act_freq is not None and igt_act_freq > 0.0) else sys_act_freq
    th_hits = xe_throttle.get("throttle_hits") or {}
    gpu_was_active = (act_rcs is not None and act_rcs >= float(_TRACE_TH.get("gpu_active_rcs_pct", 15.0))) or (gpu_busy_ms > float(_TRACE_TH.get("gpu_active_busy_ms", 1.0)))
    if gpu_was_active and act_freq is not None and act_freq <= float(_TRACE_TH.get("slpc_stuck_mhz", 650.0)):
        warnings.append(
            f"XE_SLPC_600MHZ_STUCK: mean active clock {act_freq:.0f} MHz (GuC SLPC RP1 trap; enable slpc_ignore_eff_freq=1 via --clocks 2400)"
        )
    elif (th_hits.get("pl1") or th_hits.get("pl2") or th_hits.get("pl4")) or (
        gpu_was_active and clocks_mhz and act_freq is not None and act_freq < clocks_mhz * float(_TRACE_TH.get("pl1_freq_drop_ratio", 0.90))
    ):
        reasons = ",".join(f"{k}={v}" for k, v in sorted(th_hits.items()) if k != "status" and v > 0) or "freq_drop"
        clk_txt = f"{act_freq:.0f}" if act_freq is not None else "N/A"
        warnings.append(
            f"XE_PL1_XMX_THROTTLE: active clock={clk_txt} MHz (requested={clocks_mhz or 'auto'} MHz, throttle_hits={reasons}); compute roofline must scale to actual PL1 frequency (e.g. 2000 MHz XMX vs 2400 MHz RP0)"
        )
    if (mem_stats.get("proc_max_swap_mib") or 0.0) > float(_TRACE_TH.get("proc_swap_mib", 64.0)) or (mem_stats.get("sys_swap_delta_mib") or 0.0) > float(_TRACE_TH.get("sys_swap_delta_mib", 128.0)):
        warnings.append(f"XE_HOST_SWAP_THRASH: proc_swap={mem_stats.get('proc_max_swap_mib')} MiB, sys_delta={mem_stats.get('sys_swap_delta_mib')} MiB")

    sum_k_ms = round(sum(k["total_ms"] for k in kernels), 3)
    summary_obj: dict[str, Any] = {
        "window_ms": round(window_ms, 3),
        "window_wall_ms": round(wall_ms, 3),
        "gpu_busy_ms": round(gpu_busy_ms, 3),
        "gpu_idle_ms": round(gpu_idle_ms, 3),
        "gpu_idle_pct": round(gpu_idle_pct, 2),
        "effective_gpu_idle_ms": round(gpu_idle_ms, 3),
        "effective_gpu_idle_pct": round(gpu_idle_pct, 2),
        "steady_state_idle_pct": round(gpu_idle_pct, 2),
        "sum_kernel_ms": sum_k_ms,
        "kernel_concurrency_ratio": round(sum_k_ms / max(1e-6, gpu_busy_ms), 2) if gpu_busy_ms > 0 else 0.0,
        "pcie_dma_ms": round(sum(m.get("total_ms", 0.0) for m in memcpy_rows), 3),
        "exposed_dma_ms": round(exposed_dma_ms, 3),
        "bcs_ccs_overlap_ms": round(dma_overlap_ms, 3),
        "dma_overlap_pct": round(dma_overlap_pct, 2),
        "event_reset_calls": event_reset_calls,
        "event_reset_ms": round(event_reset_ms, 3),
        "host_sync_calls": host_sync_calls,
        "host_sync_ms": round(host_sync_ms, 3),
        "total_kernel_launches": sum(int(k.get("calls") or 0) for k in kernels),
        "distinct_kernels": len(kernels),
        "alloc_free_api_calls": hot_alloc_calls,
        "flagged_gaps_count": 0,
        "flagged_gaps_ms": 0.0,
        "h2d_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if not any(t in str(m.get("kind") or "").upper() for t in ("D2H", "M2H", "D2D"))
        ),
        "d2h_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if any(t in str(m.get("kind") or "").upper() for t in ("D2H", "M2H"))
        ),
        "d2d_calls": sum(
            int(m.get("calls") or 0)
            for m in memcpy_rows
            if "D2D" in str(m.get("kind") or "").upper()
        ),
        "pageable_memcpy_calls": 0,
    }
    if rounds and rounds > 0:
        summary_obj["rounds"] = rounds
        summary_obj["ms_per_round"] = round(window_ms / rounds, 3)
        summary_obj["busy_ms_per_round"] = round(gpu_busy_ms / rounds, 3)
        summary_obj["idle_ms_per_round"] = round(gpu_idle_ms / rounds, 3)

    if chosen == "unitrace" and kernels:
        ut_props = _parse_unitrace_kernel_props(stdout_txt or "")
        for k in kernels:
            base_n = re.sub(r"\[SIMD\d+[^\]]*\]$", "", k["name"]).strip()
            kp = ut_props.get(base_n) or ut_props.get(k["name"])
            if kp:
                if kp.get("grf") is not None:
                    k["regs"] = int(kp["grf"])
                if kp.get("simd") is not None:
                    k["simd"] = int(kp["simd"])
                if kp.get("slm_bytes") is not None:
                    k["slm_bytes"] = int(kp["slm_bytes"])
                sp_b = int(kp.get("spill_mem_bytes") or 0)
                k["spill_mem_bytes"] = sp_b
                if sp_b > 0 and "LOCAL_MEM_SPILL" not in k["flags"]:
                    k["flags"].append("LOCAL_MEM_SPILL")

    perf_lines = [
        ln.strip() for ln in (stdout_txt or "").splitlines()
        if re.search(r"tok/s|prefill|decode|ms/tok|cache|expert|accept|hit rate|eval", ln, re.IGNORECASE)
        and not re.match(r'^"[^"]+",\s*(?:AOT|JIT),', ln.strip())
    ][-30:]

    return {
        "kind": "xe_trace",
        "backend": "intel_xe",
        "profiler": chosen,
        "returncode": rc,
        "source": str(out_root),
        "gpu": _intel_gpu_meta(),
        "warnings": warnings,
        "gpu_autonomy": {"autonomous_pass": len(autonomy_violations) == 0, "violations": autonomy_violations},
        "summary": summary_obj,
        "kernels": kernels,
        "idle_gap_chains": [],
        "memcpy_summary": memcpy_rows,
        "runtime_sync_apis": [],
        "nsys_builtin_rules": [],
        "xe_telemetry": igt_summary,
        "xe_throttle": xe_throttle,
        "xpu_live": xpu_live,
        "memory": mem_stats,
        "vtune_summary_text": vtune_summary_text,
        "perf_lines": perf_lines,
        "stdout_log": str(out_root / "stdout.log"),
        "error_tail": (stdout_txt or "").strip()[-2000:] if rc != 0 else "",
        "command": cmd_argv,
    }


def xe_trace(
    cmd_argv: list[str],
    *,
    profiler: str = "auto",
    clocks_mhz: int | None = None,
    best_of: int = 1,
    max_cv_pct: float | None = None,
    rounds: int | None = None,
    interval_ms: int = 50,
    out_dir: Path | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 300,
) -> dict[str, Any]:
    """Capture 1..N clock-locked Intel Xe traces emitting canonical `kind=xe_trace` JSON for full `triage`/`diff`/`cost-fit` parity."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-trace`.")
    out_root = out_dir or Path(tempfile.mkdtemp(prefix="xe_trace_"))
    out_root.mkdir(parents=True, exist_ok=True)
    vtune_bin = _find_intel_bin("vtune")
    unitrace_bin = _find_intel_bin("unitrace")
    igt_bin = _find_intel_bin("intel_gpu_top")

    chosen = profiler
    if chosen == "auto":
        chosen = "unitrace" if unitrace_bin else ("vtune" if vtune_bin else "pmu")

    n_runs = max(1, int(best_of))
    runs: list[dict[str, Any]] = []
    with locked_xe_clocks(clocks_mhz) as clk_info:
        for i in range(1, n_runs + 1):
            rdir = out_root if n_runs == 1 else (out_root / f"run_{i}")
            runs.append(
                _single_xe_trace_run(
                    cmd_argv,
                    rdir,
                    chosen=chosen,
                    interval_ms=interval_ms,
                    timeout_secs=timeout_secs,
                    rounds=rounds,
                    clocks_mhz=clocks_mhz,
                    vtune_bin=vtune_bin,
                    unitrace_bin=unitrace_bin,
                    igt_bin=igt_bin,
                )
            )

    best = min(runs, key=lambda r: float(r["summary"]["window_wall_ms"]))
    best["clocks"] = clk_info
    if n_runs > 1:
        vals = [float(r["summary"]["window_wall_ms"]) for r in runs]
        stats = robust_cv_and_bimodality(vals)
        best["capture_runs"] = [{"run": i + 1, "wall_ms": v, "rc": runs[i]["returncode"]} for i, v in enumerate(vals)]
        best["robust_cv_pct"] = stats.get("robust_cv_pct")
        best["bimodal"] = stats.get("bimodal")
        if max_cv_pct is not None and stats.get("robust_cv_pct") is not None and stats["robust_cv_pct"] > max_cv_pct:
            best["warnings"].append(f"CV_GATE_FAILED: robust_cv={stats['robust_cv_pct']:.2f}% > max_cv={max_cv_pct:.2f}%")
        if stats.get("bimodal"):
            best["warnings"].append("BIMODAL_REGIME_DETECTED: bimodal wall-time distribution across runs")

    if json_out:
        atomic_write_json(json_out, best)
    return best


def xe_hotspots(
    cmd_argv: list[str],
    *,
    mode: str = "overview",
    profiler: str = "auto",
    metric_group: str = "ComputeBasic",
    clocks_mhz: int | None = None,
    out_dir: Path | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 360,
) -> dict[str, Any]:
    """Capture Intel Xe hardware EU/XMX/SLM/Send/Occupancy metrics per kernel via `unitrace --metric-query` or VTune."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-hotspots`.")
    unitrace_bin = _find_intel_bin("unitrace")
    vtune_bin = _find_intel_bin("vtune")
    chosen = profiler
    if chosen == "auto":
        chosen = "unitrace" if unitrace_bin else "vtune"

    out_root = out_dir or Path(tempfile.mkdtemp(prefix="xe_hotspots_"))
    out_root.mkdir(parents=True, exist_ok=True)
    if Path("/proc/sys/dev/xe/observation_paranoid").is_file():
        run_cmd(["sudo", "-n", "sysctl", "-w", "dev.xe.observation_paranoid=0"], timeout=5)
    if Path("/proc/sys/dev/i915/perf_stream_paranoid").is_file():
        run_cmd(["sudo", "-n", "sysctl", "-w", "dev.i915.perf_stream_paranoid=0"], timeout=5)
    meta = _intel_gpu_meta()

    if chosen == "unitrace":
        if not unitrace_bin:
            raise RuntimeError("`unitrace` not found.")
        run_env = _with_oneapi_ld_path(os.environ)
        run_env["ZET_ENABLE_METRICS"] = "1"
        with locked_xe_clocks(clocks_mhz) as clk_info:
            t0 = time.monotonic()
            res = subprocess.run(
                [unitrace_bin, "--opencl", "--metric-query", "-g", metric_group, "--device-timing", "--output-dir-path", str(out_root), *cmd_argv],
                env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False,
            )
            combined = res.stdout or ""
            if res.returncode != 0 and ("Failed to create metric query pool" in combined or "0x78000004" in combined):
                res = subprocess.run(
                    [unitrace_bin, "--opencl", "--metric-sampling", "-g", metric_group, "--device-timing", "--output-dir-path", str(out_root), *cmd_argv],
                    env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False,
                )
                combined = res.stdout or ""
            wall_ms = (time.monotonic() - t0) * 1000.0
        (out_root / "stdout.log").write_text(combined, encoding="utf-8")
        kernels = _parse_unitrace_metric_query(out_root, combined)
        report: dict[str, Any] = {
            "kind": "xe_hotspots",
            "backend": "intel_xe",
            "profiler": "unitrace",
            "mode": metric_group,
            "source": str(out_root),
            "returncode": res.returncode,
            "wall_ms": round(wall_ms, 1),
            "clocks": clk_info,
            "gpu": meta,
            "result_dir": str(out_root),
            "kernels": kernels[:60],
            "summary_text": combined[-4000:],
        }
        if json_out:
            atomic_write_json(json_out, report)
        return report

    if not vtune_bin:
        raise RuntimeError("`vtune` not found.")
    vt_dir = out_root / "vtune_hotspots"
    if vt_dir.exists():
        shutil.rmtree(vt_dir, ignore_errors=True)
    with locked_xe_clocks(clocks_mhz) as clk_info:
        t0 = time.monotonic()
        res = run_cmd([vtune_bin, "-collect", "gpu-hotspots", "-result-dir", str(vt_dir), "--", *cmd_argv], timeout=timeout_secs)
        wall_ms = (time.monotonic() - t0) * 1000.0
    r_sum = run_cmd([vtune_bin, "-report", "summary", "-r", str(vt_dir)], timeout=60)
    r_hot = run_cmd([vtune_bin, "-report", "hotspots", "-r", str(vt_dir), "-group-by=computing-task", "-format=csv"], timeout=60)
    rows = _parse_vtune_csv(r_hot.stdout or "") if r_hot.returncode == 0 else []
    report = {
        "kind": "xe_hotspots",
        "backend": "intel_xe",
        "profiler": "vtune",
        "mode": mode,
        "source": str(vt_dir),
        "returncode": res.returncode,
        "wall_ms": round(wall_ms, 1),
        "clocks": clk_info,
        "gpu": meta,
        "result_dir": str(vt_dir),
        "kernels": rows[:50],
        "summary_text": (r_sum.stdout or res.stderr or "")[:12000],
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report
