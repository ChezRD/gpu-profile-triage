"""Background telemetry samplers for Intel Xe (`intel_gpu_top`, `xpu-smi`, sysfs throttle, `/proc` memory)."""
from __future__ import annotations

import json
import statistics
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..common import run_cmd
from .sysfs_env import _get_card_clocks, _get_throttle_reasons


def _parse_intel_gpu_top_stream(raw: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    dec = json.JSONDecoder()
    idx = 0
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx] in " \t\r\n,[]":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(raw, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx += 1
    return objs


def _summarize_igt_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"samples": 0}
    eng_busy: dict[str, list[float]] = defaultdict(list)
    freqs_act: list[float] = []
    freqs_req: list[float] = []
    rc6_vals: list[float] = []
    power_gpu: list[float] = []
    power_pkg: list[float] = []
    for s in samples:
        fr = s.get("frequency") or {}
        if isinstance(fr.get("actual"), (int, float)):
            freqs_act.append(float(fr["actual"]))
        if isinstance(fr.get("requested"), (int, float)):
            freqs_req.append(float(fr["requested"]))
        rc6 = s.get("rc6") or {}
        if isinstance(rc6.get("value"), (int, float)):
            rc6_vals.append(float(rc6["value"]))
        pw = s.get("power") or {}
        if isinstance(pw.get("GPU"), (int, float)):
            power_gpu.append(float(pw["GPU"]))
        if isinstance(pw.get("Package"), (int, float)):
            power_pkg.append(float(pw["Package"]))
        for ename, evals in (s.get("engines") or {}).items():
            if isinstance(evals, dict) and isinstance(evals.get("busy"), (int, float)):
                eng_busy[ename].append(float(evals["busy"]))

    def _agg(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        sv = sorted(vals)
        p95_idx = min(len(sv) - 1, int(0.95 * len(sv)))
        return {
            "mean": round(statistics.mean(vals), 2),
            "p50": round(statistics.median(vals), 2),
            "p95": round(sv[p95_idx], 2),
            "max": round(max(vals), 2),
        }

    engines_out = {k: _agg(v) for k, v in sorted(eng_busy.items())}
    active_samples = [
        s for s in samples
        if any(
            isinstance(ev, dict) and float(ev.get("busy") or 0.0) >= 5.0
            for en, ev in (s.get("engines") or {}).items()
            if "Render" in en or "Compute" in en
        )
    ]
    active_rcs = [
        max(
            (float(ev.get("busy") or 0.0) for en, ev in (s.get("engines") or {}).items() if "Render" in en or "Compute" in en),
            default=0.0,
        )
        for s in active_samples
    ]
    active_bcs = [
        max(
            (float(ev.get("busy") or 0.0) for en, ev in (s.get("engines") or {}).items() if "Blitter" in en),
            default=0.0,
        )
        for s in active_samples
    ]
    active_freqs_act = [
        float((s.get("frequency") or {}).get("actual"))
        for s in active_samples
        if isinstance((s.get("frequency") or {}).get("actual"), (int, float))
        and float((s.get("frequency") or {}).get("actual")) > 0.0
    ]
    return {
        "samples": len(samples),
        "active_samples": len(active_samples),
        "active_window_pct": round(100.0 * len(active_samples) / max(1, len(samples)), 2),
        "engines": engines_out,
        "active_compute_busy_pct": _agg(active_rcs),
        "active_blitter_busy_pct": _agg(active_bcs),
        "active_freq_actual_mhz": _agg(active_freqs_act),
        "freq_actual_mhz": _agg(freqs_act),
        "freq_requested_mhz": _agg(freqs_req),
        "rc6_idle_pct": _agg(rc6_vals),
        "power_gpu_w": _agg(power_gpu),
        "power_pkg_w": _agg(power_pkg),
    }


def _sample_xpu_smi(xpu_bin: str | None, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    if not xpu_bin:
        return
    vram_used: list[float] = []
    mem_rd_gbs: list[float] = []
    mem_wr_gbs: list[float] = []
    gpu_pct: list[float] = []
    copy_pct: list[float] = []
    pwr_w: list[float] = []
    while not stop_ev.is_set():
        r = run_cmd([xpu_bin, "stats", "-d", "0", "-j"], timeout=4)
        if r.returncode == 0:
            try:
                d = json.loads(r.stdout)
                mem = d.get("memory") or {}
                ut = d.get("utilization") or {}
                pw = d.get("power") or {}
                u = ((mem.get("used_mib") or {}).get("tile_0") or {}).get("current")
                rd = ((mem.get("read_kbps") or {}).get("tile_0") or {}).get("current")
                wr = ((mem.get("write_kbps") or {}).get("tile_0") or {}).get("current")
                gp = (ut.get("gpu_percent") or {}).get("tile_0")
                cp = (ut.get("copy_percent") or {}).get("tile_0")
                gw = ((pw.get("gpu_power_w") or {}).get("tile_0") or {}).get("current")
                if isinstance(u, (int, float)):
                    vram_used.append(float(u))
                if isinstance(rd, (int, float)):
                    mem_rd_gbs.append(float(rd) / 1e6)
                if isinstance(wr, (int, float)):
                    mem_wr_gbs.append(float(wr) / 1e6)
                if isinstance(gp, (int, float)):
                    gpu_pct.append(float(gp))
                if isinstance(cp, (int, float)):
                    copy_pct.append(float(cp))
                if isinstance(gw, (int, float)):
                    pwr_w.append(float(gw))
            except (json.JSONDecodeError, TypeError):
                pass
        stop_ev.wait(0.35)

    def _s(xs: list[float]) -> dict[str, float] | None:
        if not xs:
            return None
        return {"mean": round(statistics.mean(xs), 2), "max": round(max(xs), 2), "p50": round(statistics.median(xs), 2)}

    out["samples"] = len(vram_used)
    out["vram_used_mib"] = _s(vram_used)
    out["vram_read_gb_s"] = _s(mem_rd_gbs)
    out["vram_write_gb_s"] = _s(mem_wr_gbs)
    out["gpu_util_pct"] = _s(gpu_pct)
    out["copy_engine_pct"] = _s(copy_pct)
    out["gpu_power_w"] = _s(pwr_w)


def _sample_xe_throttle(card: Path | None, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    if card is None:
        return
    act_freqs: list[int] = []
    hits: dict[str, int] = defaultdict(int)
    samples = 0
    while not stop_ev.is_set():
        clks = _get_card_clocks(card)
        if clks.get("act") is not None:
            act_freqs.append(int(clks["act"]))
        tr = _get_throttle_reasons(card)
        for k, v in tr.items():
            if v and v > 0:
                hits[k] += 1
        samples += 1
        stop_ev.wait(0.05)
    out["samples"] = samples
    out["throttle_hits"] = dict(hits)
    active_freqs = [f for f in act_freqs if f > 0]
    if active_freqs:
        out["sysfs_act_freq_mhz"] = {
            "min": min(active_freqs),
            "mean": round(statistics.mean(active_freqs), 1),
            "p50": round(statistics.median(active_freqs), 1),
            "max": max(active_freqs),
        }


def _sample_proc_and_mem(pid: int, stop_ev: threading.Event, out: dict[str, Any]) -> None:
    max_rss_kb = 0
    max_swap_kb = 0
    sys_swap_start = None
    sys_swap_max = 0
    while not stop_ev.is_set():
        st = Path(f"/proc/{pid}/status")
        if st.is_file():
            try:
                txt = st.read_text(errors="ignore")
            except OSError:
                txt = ""
            for ln in txt.splitlines():
                if ln.startswith("VmRSS:"):
                    try:
                        max_rss_kb = max(max_rss_kb, int(ln.split()[1]))
                    except ValueError:
                        pass
                elif ln.startswith("VmSwap:"):
                    try:
                        max_swap_kb = max(max_swap_kb, int(ln.split()[1]))
                    except ValueError:
                        pass
        mi = Path("/proc/meminfo")
        if mi.is_file():
            sw_tot = sw_free = 0
            for ln in mi.read_text(errors="ignore").splitlines():
                if ln.startswith("SwapTotal:"):
                    sw_tot = int(ln.split()[1])
                elif ln.startswith("SwapFree:"):
                    sw_free = int(ln.split()[1])
            sw_used = max(0, sw_tot - sw_free)
            if sys_swap_start is None:
                sys_swap_start = sw_used
            sys_swap_max = max(sys_swap_max, sw_used)
        stop_ev.wait(0.1)
    out["proc_max_rss_mib"] = round(max_rss_kb / 1024.0, 1)
    out["proc_max_swap_mib"] = round(max_swap_kb / 1024.0, 1)
    out["sys_swap_delta_mib"] = round(max(0, sys_swap_max - (sys_swap_start or 0)) / 1024.0, 1)
