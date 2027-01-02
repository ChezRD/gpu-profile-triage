"""Parsers for Intel VTune CSV and unitrace Chrome JSON / Kernel Properties / metric-query outputs."""
from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config_loader import load_xe_profiler_rules_cfg
from .sysfs_env import _intel_gpu_meta

_HOTSPOT_CFG = load_xe_profiler_rules_cfg().get("hotspot_diagnoses") or {}
_HOTSPOT_FIXES: dict[str, str] = {
    str(k): str(v) for k, v in (_HOTSPOT_CFG.get("fixes") or {}).items()
}
_GEMM_NAME_RE = re.compile(
    str(_HOTSPOT_CFG.get("gemm_name_regex") or r"gemm|matmul|mmq|proj|linear|dp4a|moe_gate|moe_up|moe_down"),
    re.IGNORECASE,
)


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = re.sub(r"[^0-9eE.+\-]", "", str(val))
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_vtune_csv(csv_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(csv_text.splitlines(), delimiter="\t")
    if not reader.fieldnames or len(reader.fieldnames) <= 1:
        reader = csv.DictReader(csv_text.splitlines(), delimiter=",")
    for r in reader:
        clean = {str(k).strip(): str(v).strip() for k, v in r.items() if k is not None}
        if any(clean.values()):
            rows.append(clean)
    return rows


def _vtune_rows_to_kernels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    tot_ms = 0.0
    for r in rows:
        name = r.get("Computing Task") or r.get("Computing Task (GPU)") or r.get("Function") or next(iter(r.values()), "")
        if not name or name.startswith("["):
            continue
        t_sec = None
        calls = 1
        for k, v in r.items():
            kl = k.lower()
            if "total time" in kl or "gpu time" in kl:
                fv = _to_float(v)
                if fv is not None:
                    t_sec = fv
            elif "instance count" in kl or "calls" in kl:
                fv = _to_float(v)
                if fv is not None and fv >= 1:
                    calls = int(fv)
        ms = (t_sec * 1000.0) if t_sec is not None else 0.0
        if ms <= 0.0:
            continue
        tot_ms += ms
        out.append({
            "name": name,
            "short_name": name[:90],
            "calls": calls,
            "total_ms": round(ms, 4),
            "avg_ms": round(ms / max(1, calls), 4),
            "avg_us": round((ms * 1000.0) / max(1, calls), 2),
            "min_ms": round(ms / max(1, calls), 4),
            "max_ms": round(ms / max(1, calls), 4),
            "grid_max": None,
            "block_threads": None,
            "regs": None,
            "pct_kernel_time": 0.0,
            "flags": [],
            "raw_vtune": r,
        })
    out.sort(key=lambda x: -x["total_ms"])
    for k in out:
        k["pct_kernel_time"] = round(100.0 * k["total_ms"] / tot_ms, 2) if tot_ms > 0 else 0.0
    return out


def _merge_ivs(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ivs:
        return []
    ivs.sort()
    out = [ivs[0]]
    for s, e in ivs[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _parse_unitrace_chrome_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    events = data.get("traceEvents") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    k_durs: dict[str, list[float]] = defaultdict(list)
    m_durs: dict[str, list[float]] = defaultdict(list)
    k_intervals: list[tuple[int, int]] = []
    m_intervals: list[tuple[int, int]] = []
    event_reset_calls = 0
    event_reset_ms = 0.0
    event_pool_create_calls = 0
    event_pool_create_ms = 0.0
    hot_alloc_calls = 0
    hot_alloc_ms = 0.0
    host_sync_calls = 0
    host_sync_ms = 0.0
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur_us = float(ev.get("dur") or 0.0)
        ts_us = float(ev.get("ts") or 0.0)
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        nl = name.lower()
        if "eventreset" in nl:
            event_reset_calls += 1
            event_reset_ms += dur_us / 1000.0
        elif "eventpoolcreate" in nl:
            event_pool_create_calls += 1
            event_pool_create_ms += dur_us / 1000.0
        elif any(tok in nl for tok in ("zememallocdevice", "zememallochost", "zememallocshared", "clcreatebuffer")):
            hot_alloc_calls += 1
            hot_alloc_ms += dur_us / 1000.0
        elif any(tok in nl for tok in ("hostsynchronize", "queuesynchronize", "clfinish", "clwaitforevents")):
            host_sync_calls += 1
            host_sync_ms += dur_us / 1000.0
        if "gpu" in cat or "kernel" in cat or "zecommandlistappendlaunchkernel" in nl:
            if any(tok in nl for tok in ("memcpy", "memorycopy", "readbuffer", "writebuffer", "copybuffer")):
                mkind = name
                if "readbuffer" in nl or "d2h" in nl or "m2h" in nl:
                    mkind = f"D2H:{name}" if not name.startswith("D2H:") else name
                elif "writebuffer" in nl or "h2d" in nl or "h2m" in nl:
                    mkind = f"H2D:{name}" if not name.startswith("H2D:") else name
                elif "copybuffer" in nl or "d2d" in nl:
                    mkind = f"D2D:{name}" if not name.startswith("D2D:") else name
                m_durs[mkind].append(dur_us / 1000.0)
                if dur_us > 0.0:
                    m_intervals.append((int(ts_us * 1000), int((ts_us + dur_us) * 1000)))
            else:
                k_durs[name].append(dur_us / 1000.0)
                if dur_us > 0.0:
                    k_intervals.append((int(ts_us * 1000), int((ts_us + dur_us) * 1000)))

    kernels = []
    total_k_ms = 0.0
    for name, durs in sorted(k_durs.items(), key=lambda kv: -sum(kv[1])):
        tot = sum(durs)
        total_k_ms += tot
        avg_ms = tot / len(durs)
        grid_max = None
        block_threads = None
        simd_v = None
        m_geo = re.search(r"\[SIMD(\d+)\s*\{(\d+);\s*(\d+);\s*(\d+)\}\s*\{(\d+);\s*(\d+);\s*(\d+)\}\]", name)
        if m_geo:
            simd_v = int(m_geo.group(1))
            grid_max = int(m_geo.group(2)) * int(m_geo.group(3)) * int(m_geo.group(4))
            block_threads = int(m_geo.group(5)) * int(m_geo.group(6)) * int(m_geo.group(7))
        kernels.append({
            "name": name,
            "short_name": name[:90],
            "calls": len(durs),
            "total_ms": round(tot, 4),
            "avg_ms": round(avg_ms, 4),
            "avg_us": round(avg_ms * 1000.0, 2),
            "min_ms": round(min(durs), 4),
            "min_us": round(min(durs) * 1000.0, 2),
            "max_ms": round(max(durs), 4),
            "max_us": round(max(durs) * 1000.0, 2),
            "grid_max": grid_max,
            "block_threads": block_threads,
            "regs": None,
            "simd": simd_v,
            "flags": [],
        })
    for k in kernels:
        k["pct_kernel_time"] = round(100.0 * k["total_ms"] / total_k_ms, 2) if total_k_ms > 0 else 0.0

    k_merged = _merge_ivs(k_intervals)
    m_merged = _merge_ivs(m_intervals)
    span_ms = busy_ms = 0.0
    if k_merged:
        span_ms = (k_merged[-1][1] - k_merged[0][0]) / 1e6
        busy_ms = sum(e - s for s, e in k_merged) / 1e6
    dma_union_ns = sum(e - s for s, e in m_merged)
    overlap_ns = 0
    ki = 0
    for ms_s, ms_e in m_merged:
        while ki < len(k_merged) and k_merged[ki][1] <= ms_s:
            ki += 1
        kj = ki
        while kj < len(k_merged) and k_merged[kj][0] < ms_e:
            ov_s = max(ms_s, k_merged[kj][0])
            ov_e = min(ms_e, k_merged[kj][1])
            if ov_e > ov_s:
                overlap_ns += ov_e - ov_s
            kj += 1
    dma_union_ms = dma_union_ns / 1e6
    dma_overlap_ms = overlap_ns / 1e6
    exposed_dma_ms = max(0.0, (dma_union_ns - overlap_ns) / 1e6)
    dma_overlap_pct = round(100.0 * overlap_ns / dma_union_ns, 2) if dma_union_ns > 0 else 0.0
    return {
        "kernels": kernels,
        "total_kernel_ms": round(total_k_ms, 3),
        "gpu_span_ms": round(span_ms, 3),
        "gpu_busy_ms": round(busy_ms, 3),
        "gpu_idle_ms": round(max(0.0, span_ms - busy_ms), 3),
        "gpu_idle_pct": round(100.0 * (1.0 - busy_ms / span_ms), 2) if span_ms > 0 else 100.0,
        "dma_union_ms": round(dma_union_ms, 3),
        "dma_overlap_ms": round(dma_overlap_ms, 3),
        "exposed_dma_ms": round(exposed_dma_ms, 3),
        "dma_overlap_pct": dma_overlap_pct,
        "event_reset_calls": event_reset_calls,
        "event_reset_ms": round(event_reset_ms, 3),
        "event_pool_create_calls": event_pool_create_calls,
        "event_pool_create_ms": round(event_pool_create_ms, 3),
        "hot_alloc_calls": hot_alloc_calls,
        "hot_alloc_ms": round(hot_alloc_ms, 3),
        "host_sync_calls": host_sync_calls,
        "host_sync_ms": round(host_sync_ms, 3),
        "memcpy_summary": [{"kind": k, "calls": len(v), "total_ms": round(sum(v), 3)} for k, v in m_durs.items()],
    }


def _parse_unitrace_kernel_props(stdout_txt: str) -> dict[str, dict[str, Any]]:
    props: dict[str, dict[str, Any]] = {}
    in_props = False
    for ln in (stdout_txt or "").splitlines():
        if "=== Kernel Properties ===" in ln:
            in_props = True
            continue
        if in_props:
            if not ln.strip():
                if props:
                    break
                continue
            if ln.startswith(("[INFO]", "===")):
                if props:
                    break
                continue
            if "SIMD" in ln and "Spill Memory" in ln:
                continue
            m = re.match(r'^\s*"([^"]+)"\s*,\s*(.+)$', ln)
            if not m:
                continue
            kname = m.group(1).strip()
            parts = [x.strip() for x in m.group(2).split(",")]
            if len(parts) >= 7 and parts[0].upper() in ("AOT", "JIT"):
                props[kname] = {
                    "compiled": parts[0],
                    "simd": _to_float(parts[1]),
                    "num_args": _to_float(parts[2]),
                    "slm_bytes": _to_float(parts[3]),
                    "private_mem_bytes": _to_float(parts[4]),
                    "spill_mem_bytes": _to_float(parts[5]),
                    "grf": _to_float(parts[6]),
                }
    return props


def _build_hotspot_diags(
    kname: str,
    kp: dict[str, Any],
    *,
    eu_act: float | None = None,
    eu_stall: float | None = None,
    eu_idle: float | None = None,
    xmx: float | None = None,
    send: float | None = None,
    occ: float | None = None,
) -> list[dict[str, Any]]:
    diags: list[dict[str, Any]] = []
    spill_b = int(kp.get("spill_mem_bytes") or 0)
    priv_b = int(kp.get("private_mem_bytes") or 0)
    if spill_b > 0:
        diags.append({"pattern": "LOCAL_MEM_SPILL", "severity": "HIGH", "evidence": f"Spill Memory Per Thread={spill_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": _HOTSPOT_FIXES["LOCAL_MEM_SPILL"]})
    if priv_b > 0:
        diags.append({"pattern": "XE_PRIVATE_MEM_HOTSPOT", "severity": "HIGH", "evidence": f"Private Memory Per Thread={priv_b} B (GRF={kp.get('grf')}, SIMD={kp.get('simd')})", "fix": _HOTSPOT_FIXES["XE_PRIVATE_MEM_HOTSPOT"]})
    if xmx is not None and xmx == 0.0 and _GEMM_NAME_RE.search(kname):
        diags.append({"pattern": "XE_XMX_ZERO_IN_GEMM", "severity": "HIGH", "evidence": f"XmxActive=0.0% in GEMM/projection kernel (XveActive={eu_act}%, SIMD={kp.get('simd')})", "fix": _HOTSPOT_FIXES["XE_XMX_ZERO_IN_GEMM"]})
    elif xmx is not None and 0.0 < xmx < float(_HOTSPOT_CFG.get("xmx_underutilized_max_pct", 35.0)):
        diags.append({"pattern": "XE_XMX_UNDERUTILIZED", "severity": "HIGH", "evidence": f"XmxActive={xmx}% (<35%; XveStall={eu_stall}%, SendActive={send}%, Occ={occ}%)", "fix": _HOTSPOT_FIXES["XE_XMX_UNDERUTILIZED"]})
    if xmx is not None and xmx > 0.0 and kp.get("grf") == int(_HOTSPOT_CFG.get("grf256_mode", 256)):
        diags.append({"pattern": "XE_XMX_GRF256_OCC_DROP", "severity": "MEDIUM", "evidence": f"XMX kernel uses 256-GRF mode (halving thread slots 8->4/XVE; XmxActive={xmx}%, Occ={occ}%)", "fix": _HOTSPOT_FIXES["XE_XMX_GRF256_OCC_DROP"]})
    if send is not None and send >= float(_HOTSPOT_CFG.get("send_bound_min_pct", 50.0)) and (xmx is None or xmx < float(_HOTSPOT_CFG.get("send_bound_max_xmx_pct", 40.0))):
        diags.append({"pattern": "XE_SEND_BOUND", "severity": "HIGH", "evidence": f"SendActive={send}% (XmxActive={xmx}%, XveStall={eu_stall}%)", "fix": _HOTSPOT_FIXES["XE_SEND_BOUND"]})
    if eu_stall is not None and eu_stall >= float(_HOTSPOT_CFG.get("eu_stalled_min_pct", 45.0)):
        diags.append({"pattern": "XE_EU_STALLED_BOUND", "severity": "HIGH", "evidence": f"XveStall={eu_stall}% (XveActive={eu_act}%, SendActive={send}%, Occ={occ}%)", "fix": _HOTSPOT_FIXES["XE_EU_STALLED_BOUND"]})
    if eu_idle is not None and eu_idle >= float(_HOTSPOT_CFG.get("eu_idle_min_pct", 35.0)):
        diags.append({"pattern": "SM_STARVED", "severity": "HIGH", "evidence": f"EU Idle={eu_idle}% (XveActive={eu_act}%, Occ={occ}%)", "fix": _HOTSPOT_FIXES["SM_STARVED"]})
    return diags


def _parse_unitrace_metric_query(out_root: Path, stdout_txt: str) -> list[dict[str, Any]]:
    """Parse unitrace --metric-query -g ComputeBasic output files or stdout into canonical xe_hotspots kernel dicts."""
    props = _parse_unitrace_kernel_props(stdout_txt)
    meta = _intel_gpu_meta()
    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    texts = [stdout_txt or ""]
    for fp in sorted(out_root.glob("*")):
        if fp.is_file() and fp.suffix.lower() in (".csv", ".txt", ".log") and fp.name != "stdout.log":
            texts.append(fp.read_text(encoding="utf-8", errors="ignore"))

    for txt in texts:
        hdr: list[str] | None = None
        for ln in txt.splitlines():
            if "XveActive" in ln or ("GpuTime" in ln and "," in ln):
                hdr = [h.strip() for h in ln.split(",")]
                continue
            if hdr is not None:
                if not ln.strip() or ln.startswith(("===", "[INFO]")):
                    hdr = None
                    continue
                try:
                    row_vals = next(csv.reader([ln]))
                except Exception:
                    continue
                if len(row_vals) < 3:
                    continue
                row = {hdr[i]: row_vals[i].strip() for i in range(min(len(hdr), len(row_vals)))}
                kname = (row.get("Kernel") or row.get("KernelName") or row_vals[0]).strip().strip('"')
                if not kname:
                    continue
                for col, val in row.items():
                    fv = _to_float(val)
                    if fv is not None:
                        agg[kname][col].append(fv)

    kernels: list[dict[str, Any]] = []
    sm_cnt = meta.get("xe_cores") or meta.get("sm_count") or 28
    for kname, cols in agg.items():
        def _mean_col(*substrs: str, _cols: dict[str, list[float]] = cols) -> float | None:
            for c, vals in _cols.items():
                cl = c.lower()
                if any(s in cl for s in substrs) and vals:
                    return round(statistics.mean(vals), 2)
            return None

        def _sum_col(*substrs: str, _cols: dict[str, list[float]] = cols) -> float | None:
            for c, vals in _cols.items():
                cl = c.lower()
                if any(s in cl for s in substrs) and vals:
                    return round(sum(vals), 2)
            return None

        dur_ns = _sum_col("gputime")
        calls = max((len(v) for v in cols.values()), default=1)
        dur_us = round((dur_ns / 1000.0) / max(1, calls), 2) if dur_ns else 0.0
        eu_act = _mean_col("xveactive", "euactive")
        eu_stall = _mean_col("xvestall", "eustall")
        xmx = _mean_col("xmxactive")
        send = _mean_col("sendactive")
        occ = _mean_col("xvethreadoccupancy", "occupancy")
        gpu_busy = _mean_col("gpubusy")
        eu_idle = round(max(0.0, 100.0 - (eu_act or 0.0) - (eu_stall or 0.0)), 2) if (eu_act is not None and eu_stall is not None) else None
        kp = props.get(kname) or {}
        spill_b = int(kp.get("spill_mem_bytes") or 0)
        diags = _build_hotspot_diags(kname, kp, eu_act=eu_act, eu_stall=eu_stall, eu_idle=eu_idle, xmx=xmx, send=send, occ=occ)
        kernels.append({
            "launch_id": len(kernels),
            "demangled_name": kname,
            "short_name": kname[:90],
            "calls": calls,
            "duration_us": dur_us,
            "total_ms": round((dur_ns or 0.0) / 1e6, 3),
            "headline": {
                "duration_us": dur_us,
                "sm_pct": eu_act,
                "dram_pct": gpu_busy,
                "tensor_pct": xmx,
                "achieved_occ_pct": occ,
                "eu_stalled_pct": eu_stall,
                "eu_idle_pct": eu_idle,
                "send_active_pct": send,
                "simd": kp.get("simd"),
                "grf": kp.get("grf"),
                "static_smem_bytes": int(kp.get("slm_bytes") or 0),
                "local_spill_insts": spill_b,
                "sm_count": sm_cnt,
            },
            "diagnoses": diags,
            "ncu_rules": [],
        })

    if not kernels:
        in_dev_tbl = False
        for ln in (stdout_txt or "").splitlines():
            if "Device Timing Summary" in ln or ("Kernel," in ln and "Calls," in ln and "Time (ns)" in ln):
                in_dev_tbl = True
                continue
            if in_dev_tbl:
                s = ln.strip()
                if s.startswith("===") and "Device Timing" not in s:
                    in_dev_tbl = False
                    continue
                if not s or s.startswith("==") or ("Kernel," in s and "Calls," in s):
                    continue
                m_row = re.match(r'^"([^"]+)"\s*,\s*(.+)$', s)
                if not m_row:
                    continue
                kname = m_row.group(1).strip()
                if any(tok in kname.lower() for tok in ("memorycopy", "memcpy", "readbuffer", "writebuffer")):
                    continue
                parts = [p.strip() for p in m_row.group(2).split(",")]
                if len(parts) < 4:
                    continue
                calls_f = _to_float(parts[0])
                time_ns_f = _to_float(parts[1])
                avg_ns_f = _to_float(parts[3])
                if not calls_f or not time_ns_f:
                    continue
                dur_us = round((avg_ns_f / 1000.0) if avg_ns_f else ((time_ns_f / 1000.0) / max(1.0, calls_f)), 2)
                kp = props.get(kname) or {}
                spill_b = int(kp.get("spill_mem_bytes") or 0)
                diags_fb = _build_hotspot_diags(kname, kp)
                kernels.append({
                    "launch_id": len(kernels),
                    "demangled_name": kname,
                    "short_name": kname[:90],
                    "calls": int(calls_f),
                    "duration_us": dur_us,
                    "total_ms": round(time_ns_f / 1e6, 3),
                    "headline": {
                        "duration_us": dur_us,
                        "sm_pct": None,
                        "dram_pct": None,
                        "tensor_pct": None,
                        "achieved_occ_pct": None,
                        "eu_stalled_pct": None,
                        "eu_idle_pct": None,
                        "send_active_pct": None,
                        "simd": kp.get("simd"),
                        "grf": kp.get("grf"),
                        "static_smem_bytes": int(kp.get("slm_bytes") or 0),
                        "local_spill_insts": spill_b,
                        "sm_count": sm_cnt,
                    },
                    "diagnoses": diags_fb,
                    "ncu_rules": [],
                })
    kernels.sort(key=lambda x: -(x.get("total_ms") or x.get("duration_us") or 0.0))
    return kernels
