"""NCU (.ncu-rep / .ncu-repz / .csv) ingestion, bottleneck classification, capture, and SASS stalls."""
from __future__ import annotations

import csv
import glob
import io
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import find_nvidia_bin, find_nvidia_bin_optional, format_timeout_tail, run_cmd
from .parsing import _bytes_to_raw, _parse_dim_xyz, parse_dim_tuple, parse_locale_float, short_kernel_name

# ---------------------------------------------------------------------------
# Subcommand 2: NCU (.ncu-rep / .ncu-repz / .csv) exhaustive kernel triage
# ---------------------------------------------------------------------------

def _read_ncu_csv_text(text: str) -> list[dict[str, str]]:
    text = text.lstrip("\ufeff")
    lines = text.splitlines()
    header_idx = None
    header_slice = 0
    for idx, ln in enumerate(lines):
        if ln.startswith(('"ID",', "ID,")):
            header_idx = idx
            break
        pos = ln.find('"ID","Process ID"')
        if pos != -1:
            header_idx = idx
            header_slice = pos
            break
        if "Kernel Name" in ln and "Metric Name" in ln:
            header_idx = idx
            break
    if header_idx is None:
        return []
    body_lines = lines[header_idx:]
    if header_slice > 0:
        body_lines = [body_lines[0][header_slice:], *body_lines[1:]]
    reader = csv.DictReader(io.StringIO("\n".join(body_lines)))
    return list(reader)


def _describe_empty_ncu_csv(path: Path, raw_text: str) -> str:
    stripped = raw_text.strip()
    if not stripped:
        return f"No valid NCU CSV rows parsed from {path}: file is empty (0 bytes — ncu may still be running or produced no output)."
    err_lines = [ln.strip() for ln in stripped.splitlines() if "==ERROR==" in ln or "No kernels were profiled" in ln]
    if err_lines:
        return f"No valid NCU CSV rows parsed from {path}: {' | '.join(err_lines[:3])}"
    preview = " / ".join(ln.strip()[:100] for ln in stripped.splitlines()[:3])
    return f"No valid NCU CSV rows parsed from {path} ({len(stripped.splitlines())} lines, missing '\"ID\",...' CSV header). First lines: {preview}"


def _run_ncu_import_csv(ncu_bin: str, rep_path: Path, page: str) -> str:
    # Note: --apply-rules is a capture-only option; Nsight Compute >= 2026 rejects it with --import.
    # Rules collected during capture are exported automatically on --page details --csv.
    cmd = [ncu_bin, "--import", str(rep_path), "--page", page, "--csv"]
    res = run_cmd(cmd, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"ncu --import --page {page} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout


def _import_ncu_rep_csvs(rep_path: Path) -> tuple[str, str]:
    ncu_bin = find_nvidia_bin_optional("ncu")
    if not ncu_bin:
        raise RuntimeError("`ncu` not found on CUDA_HOME/PATH; pass a `.csv` export or install Nsight Compute.")
    raw_csv = _run_ncu_import_csv(ncu_bin, rep_path, "raw")
    details_csv = _run_ncu_import_csv(ncu_bin, rep_path, "details")
    return raw_csv, details_csv


def _pick_metric(metrics: dict[str, float], *candidates: str) -> float | None:
    for c in candidates:
        if c in metrics:
            return metrics[c]
    # Also allow substring match for friendly "--page details" metric labels
    for c in candidates:
        cl = c.lower()
        for k, v in metrics.items():
            if k.lower() == cl:
                return v
    return None


_NCU_STALL_RATIO_RE = re.compile(
    r"^(?:[^:]+:)?smsp__average_warps_issue_stalled_([a-z0-9_]+)_per_issue_active\.ratio$"
)
_NCU_PCSAMP_STALL_RE = re.compile(
    r"^(?:(warpsampling):)?smsp__pcsamp_warps_issue_stalled_([a-z0-9_]+)$"
)


def _derive_ncu_warp_stalls(
    m: dict[str, float],
) -> tuple[dict[str, float], float | None, list[dict[str, Any]]]:
    """Derive active-warp stall percentages on NCU 2025/2026 reports.

    NCU `--set full` emits all 18 mutually exclusive
    `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio` metrics
    (including `selected` ~= 1.0) without legacy `*_per_warp_active.pct`.
    Guarded against partial `--metrics` subsets so a single collected ratio
    never falsely normalizes to 100%.
    """
    ratios: dict[str, float] = {}
    for k_name, val in m.items():
        if val is None or val < 0:
            continue
        rm = _NCU_STALL_RATIO_RE.match(k_name)
        if not rm:
            continue
        reason = rm.group(1)
        if reason.endswith("_not_issued"):
            continue
        # Prefer unprefixed canonical metric over section-prefixed duplicates.
        if reason not in ratios or ":" not in k_name:
            ratios[reason] = float(val)

    derived_pct: dict[str, float] = {}
    stall_top: list[dict[str, Any]] = []
    complete_ratios = ("selected" in ratios and len(ratios) >= 5) or len(ratios) >= 10
    total_ratio = sum(ratios.values())
    if complete_ratios and total_ratio > 0.0:
        for reason, val in ratios.items():
            derived_pct[reason] = round(100.0 * val / total_ratio, 2)
        ranked = sorted(
            ((r, p, ratios[r]) for r, p in derived_pct.items() if r != "selected" and p > 0.0),
            key=lambda x: (-x[1], x[0]),
        )
        stall_top = [
            {"reason": r, "pct": p, "ratio": round(v, 3)}
            for r, p, v in ranked[:6]
        ]

    # Cross-check PC-sampling stall share (prefer SourceCounters unprefixed, fallback warpsampling:)
    pcs_plain: dict[str, float] = {}
    pcs_ws: dict[str, float] = {}
    for k_name, val in m.items():
        if val is None or val < 0:
            continue
        pm = _NCU_PCSAMP_STALL_RE.match(k_name)
        if not pm:
            continue
        prefix, reason = pm.group(1), pm.group(2)
        if reason.endswith("_not_issued"):
            continue
        if prefix:
            pcs_ws[reason] = float(val)
        else:
            pcs_plain[reason] = float(val)

    mio_pcsamp_pct: float | None = None
    for pcs in (pcs_plain, pcs_ws):
        complete_pcs = ("selected" in pcs and len(pcs) >= 5) or len(pcs) >= 10
        tot_pcs = sum(pcs.values())
        if complete_pcs and tot_pcs > 0.0 and "mio_throttle" in pcs:
            mio_pcsamp_pct = round(100.0 * pcs["mio_throttle"] / tot_pcs, 2)
            break

    return derived_pct, mio_pcsamp_pct, stall_top


def _classify_ncu_kernel(k: dict[str, Any], *, theoretical_kv_bytes: float | None = None) -> list[dict[str, Any]]:
    m = k["metrics"]
    diags: list[dict[str, Any]] = []

    sm_pct = _pick_metric(m, "sm__throughput.avg.pct_of_peak_sustained_elapsed", "Compute (SM) Throughput")
    dram_pct = _pick_metric(m, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM Throughput")
    mem_pct = _pick_metric(m, "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "Memory [%]")
    tc_pct = _pick_metric(
        m,
        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    )
    fma_pct = _pick_metric(m, "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active")
    fp64_pct = _pick_metric(m, "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active", "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active")
    l2_hit = _pick_metric(m, "lts__t_sector_hit_rate.pct", "L2 Hit Rate")
    l1_hit = _pick_metric(m, "l1tex__t_sector_hit_rate.pct", "L1/TEX Hit Rate")
    waves = _pick_metric(m, "launch__waves_per_multiprocessor", "Waves Per SM")
    sm_cnt = _pick_metric(m, "device__attribute_multiprocessor_count")
    static_smem_b = _pick_metric(m, "launch__shared_mem_per_block_static")
    dyn_smem_b = _pick_metric(m, "launch__shared_mem_per_block_dynamic")
    theo_occ = _pick_metric(m, "sm__maximum_warps_per_active_cycle_pct", "Theoretical Occupancy")
    ach_occ = _pick_metric(m, "sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy")

    local_ld = _pick_metric(m, "smsp__sass_inst_executed_op_local_ld.sum") or 0.0
    local_st = _pick_metric(m, "smsp__sass_inst_executed_op_local_st.sum") or 0.0
    bc_ld = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") or 0.0
    bc_st = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum") or 0.0
    bc_atom = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum") or 0.0
    bc_ldgsts = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum") or 0.0
    bc_all = _pick_metric(m, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum") or 0.0
    bc_total = max(bc_ld + bc_st + bc_atom + bc_ldgsts, bc_all)
    wf_ld = _pick_metric(m, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum")
    wf_st = _pick_metric(m, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum")
    wf_all = _pick_metric(m, "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum")
    wf_total: float | None = None
    if wf_all is not None or wf_ld is not None or wf_st is not None:
        wf_cand = max(float(wf_all or 0.0), float(wf_ld or 0.0) + float(wf_st or 0.0))
        if wf_cand > 0.0:
            wf_total = wf_cand
    bc_pct_of_wf = round(100.0 * bc_total / wf_total, 2) if (wf_total is not None and wf_total > 0.0) else None
    bc_ld_pct = round(100.0 * bc_ld / float(wf_ld), 2) if (wf_ld is not None and float(wf_ld) > 0.0) else None
    ld_sec = _pick_metric(m, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
    ld_req = _pick_metric(m, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
    ld_bps = _pick_metric(m, "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio")
    st_bps = _pick_metric(m, "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio")
    gl_sec_tot = _pick_metric(m, "memory_l2_theoretical_sectors_global")
    gl_sec_ideal = _pick_metric(m, "memory_l2_theoretical_sectors_global_ideal")
    gl_sec_exc = (
        max(0.0, gl_sec_tot - gl_sec_ideal)
        if (gl_sec_tot is not None and gl_sec_ideal is not None)
        else _pick_metric(m, "derived__memory_l2_theoretical_sectors_global_excessive")
    )
    excessive_gl_sec_pct = (
        round(100.0 * gl_sec_exc / gl_sec_tot, 2)
        if (gl_sec_exc is not None and gl_sec_tot is not None and gl_sec_tot > 0.0)
        else None
    )
    l1_ld_bytes = round(float(ld_sec) * 32.0, 1) if ld_sec is not None else None

    derived_stall_pct, mio_pcsamp_pct, stall_top = _derive_ncu_warp_stalls(m)
    mio_pct = _pick_metric(m, "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct")
    if mio_pct is None:
        mio_pct = derived_stall_pct.get("mio_throttle")
    mio_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio")
    lsb_pct = _pick_metric(m, "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct")
    if lsb_pct is None:
        lsb_pct = derived_stall_pct.get("long_scoreboard")
    lsb_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
    ssb_pct = _pick_metric(m, "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct")
    if ssb_pct is None:
        ssb_pct = derived_stall_pct.get("short_scoreboard")
    ssb_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio")
    bar_pct = _pick_metric(m, "smsp__warp_issue_stalled_barrier_per_warp_active.pct")
    if bar_pct is None:
        bar_pct = derived_stall_pct.get("barrier")
    bar_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
    no_inst_pct = _pick_metric(m, "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct")
    if no_inst_pct is None:
        no_inst_pct = derived_stall_pct.get("no_instruction")
    no_inst_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio")
    wait_pct = _pick_metric(m, "smsp__warp_issue_stalled_wait_per_warp_active.pct")
    if wait_pct is None:
        wait_pct = derived_stall_pct.get("wait")
    wait_rat = _pick_metric(m, "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio")
    issue_active_pct = _pick_metric(
        m,
        "smsp__issue_active.avg.pct_of_peak_sustained_active",
        "sm__issue_active.avg.pct_of_peak_sustained_elapsed",
    )
    xu_pct = _pick_metric(
        m,
        "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
        "smsp__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
        "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
        "pmsampling:sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed",
    )
    regs_per_thr = _pick_metric(m, "launch__registers_per_thread", "Registers Per Thread")

    if local_ld > 0 or local_st > 0:
        diags.append({"pattern": "SPILL_BOUND", "severity": "HIGH", "evidence": f"local_ld={int(local_ld)}, local_st={int(local_st)}", "fix": "Eliminate runtime-indexed local arrays, use __launch_bounds__ / proper RegCapPolicy (only cap regs when active limiter), check nvdisasm --print-life-ranges. See KB recipe `zero-stack-local-spill-ban` and `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`."})
    if ((waves is not None and waves < 0.85) or (sm_cnt and k["grid_blocks"] and k["grid_blocks"] < sm_cnt)) and not (dram_pct is not None and dram_pct >= 80.0):
        diags.append({"pattern": "SM_STARVED", "severity": "HIGH", "evidence": f"grid={k['grid_blocks']}, waves/SM={waves}", "fix": "Batch independent rows, widen N by concatenating sibling weights (bit-exact K-order), or add Split-K / Split-KV strictly when grid < sm_count. See KB recipe `adaptive-split-k-kv-only-when-sm-starved`."})
    occ_ceiling_for_tq = 35.0 if (regs_per_thr is not None and regs_per_thr >= 128) else 25.0
    if (
        dram_pct is not None and dram_pct < 15.0
        and (sm_pct is None or sm_pct < 35.0)
        and ach_occ is not None and ach_occ <= occ_ceiling_for_tq
        and ((regs_per_thr is not None and regs_per_thr >= 128) or (waves is not None and waves < 1.0))
    ):
        diags.append({"pattern": "TILE_QUANTIZATION_SUSPECT", "severity": "HIGH", "evidence": f"dram={dram_pct}%, sm={sm_pct}%, occ={ach_occ}%, regs={regs_per_thr}, waves={waves}", "fix": "Likely tile quantization + reg-limited occupancy (NOT recoverable DRAM BW). Sweep seq/M (8->64): flat time proves oversized tile; pick BM32/BM64 by expected M (never blindly downshape small-M CTAs). See KB recipe `attention-tile-quantization-not-bandwidth`."})
    sass_split = k.get("sass_sh_exc_split") if isinstance(k.get("sass_sh_exc_split"), dict) else None
    mio_low = (
        (mio_pct is not None and mio_pct < 5.0)
        or (mio_pct is None and mio_rat is not None and mio_rat < 0.8)
    )
    sass_has_non_ldgsts = bool(
        sass_split is not None
        and (
            int(sass_split.get("non_ldgsts") or 0) > 0
            or int(sass_split.get("non_ldgsts_conflict_lines") or 0) > 0
        )
    )
    sass_ldgsts_only = bool(
        sass_split is not None
        and int(sass_split.get("ldgsts") or 0) > 0
        and not sass_has_non_ldgsts
    )
    if sass_ldgsts_only:
        mio_s = f"{mio_pct:.1f}%" if mio_pct is not None else (f"{mio_rat:.2f}x" if mio_rat is not None else "n/a")
        for r_obj in k.get("ncu_rules", []):
            if str(r_obj.get("rule") or "") == "UncoalescedSharedAccess":
                if mio_low:
                    r_obj["ldgsts_hidden"] = True
                    r_obj["note"] = (
                        f"100% of sh_exc ({int(sass_split['ldgsts'])}) is on LDGSTS.128 with 0 LDS/LDSM/STS "
                        f"conflicts and MIO={mio_s} (<5%); hidden behind compute "
                        "(see KB `ldgsts-128b-excessive-wavefronts-and-row-width-split`)."
                    )
                else:
                    r_obj["ldgsts_hidden"] = False
                    r_obj["note"] = (
                        f"100% of sh_exc ({int(sass_split['ldgsts'])}) is on LDGSTS.128 with MIO={mio_s} (>=5%): "
                        "do NOT tune SMEM XOR-swizzle; widen BK=128, align global rows, or use LDG.128+STS.128 "
                        "(see KB `ldgsts-128b-excessive-wavefronts-and-row-width-split`)."
                    )
    if bc_total > 10_000:
        bc_extra = f", atom={int(bc_atom)}, ldgsts={int(bc_ldgsts)}" if (bc_atom > 0 or bc_ldgsts > 0) else ""
        rate_s = f", bc_rate={bc_pct_of_wf:.2f}% of {int(wf_total)} SMEM wf" if (bc_pct_of_wf is not None and wf_total is not None) else ""
        sass_s = (
            f", sass_sh_exc=LDGSTS {sass_split['ldgsts_pct']}%/non-LDGSTS {int(sass_split.get('non_ldgsts') or 0)}"
            if sass_split is not None
            else ""
        )
        if (
            bc_pct_of_wf is not None
            and bc_pct_of_wf < 2.0
            and (bc_ld_pct is None or bc_ld_pct < 2.0)
            and mio_low
            and not sass_has_non_ldgsts
        ):
            diags.append({
                "pattern": "SMEM_BANK_CONFLICTS_LOW_IMPACT",
                "severity": "INFO",
                "evidence": f"shared_ld_bc={int(bc_ld)}, shared_st_bc={int(bc_st)}{bc_extra}{rate_s}, mio={mio_pct}%{sass_s}",
                "fix": "Sub-2% SMEM bank conflicts with MIO < 5% and 0 LDS/LDSM/STS excessive wavefronts (likely epilogue/async overlap noise); verify with `sass-conflicts` before rewriting K-loop swizzle. See KB recipe `ldgsts-128b-excessive-wavefronts-and-row-width-split`.",
            })
        elif (
            bc_pct_of_wf is not None
            and bc_pct_of_wf < 5.0
            and mio_low
            and not sass_has_non_ldgsts
        ):
            diags.append({
                "pattern": "SMEM_BANK_CONFLICTS",
                "severity": "MEDIUM",
                "evidence": f"shared_ld_bc={int(bc_ld)}, shared_st_bc={int(bc_st)}{bc_extra}{rate_s}, mio={mio_pct}%{sass_s}",
                "fix": "Moderate (2-5% of SMEM wf) bank conflicts with low MIO; inspect `sass-conflicts` (epilogue vs K-loop) and apply XOR swizzle or +4B padding where profitable. See KB recipe `cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook`.",
            })
        else:
            diags.append({
                "pattern": "SMEM_BANK_CONFLICTS",
                "severity": "HIGH",
                "evidence": f"shared_ld_bc={int(bc_ld)}, shared_st_bc={int(bc_st)}{bc_extra}{rate_s}{sass_s}",
                "fix": "Apply XOR swizzle or +4B row padding; prove 0-BC with z3-layout + faial-bc / faial-cost --metric bc. See KB recipe `cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook`.",
            })
    if (mio_pct is not None and mio_pct > 8.0) or (mio_pct is None and mio_rat is not None and mio_rat > 1.5):
        diags.append({"pattern": "MIO_THROTTLED", "severity": "HIGH", "evidence": f"mio_pct={mio_pct}, mio_ratio={mio_rat}", "fix": "Split cp.async bursts across sub-tiles, hoist preload, prefer LDSM.x4 over .x2, move LUTs out of __constant__ into regs/SMEM. See KB recipe `mio-throttle-split-cp-async-and-ldsm-x4`."})
    if (lsb_pct is not None and lsb_pct > 30.0) or (lsb_pct is None and lsb_rat is not None and lsb_rat > 3.0):
        if dram_pct is not None and dram_pct < 30.0:
            diags.append({"pattern": "MEMORY_LATENCY_BOUND", "severity": "HIGH", "evidence": f"long_scoreboard_pct={lsb_pct}, long_sb_ratio={lsb_rat}, dram_pct={dram_pct}%", "fix": "Use 8-warp row stride + next-block prefetch, multi-stage cp.async, cooperative uint4 SMEM unpack, and verify coalescing via faial-cost --metric ua (note: judge small <32MiB launches against single-launch memcpy floor, not datasheet peak). See KB recipe `8warp-prefetch-and-cooperative-uint4-unpack`."})
        elif dram_pct is not None:
            diags.append({"pattern": "MEMORY_BW_BOUND", "severity": "MEDIUM", "evidence": f"dram_pct={dram_pct}%, long_scoreboard_pct={lsb_pct}", "fix": "Near DRAM ceiling: reduce bytes moved via quantization, SMEM epilogue fusion, shared-CTA multi-row KV/tile-major MoE reuse, or certified Q8 screen for lm_head. See KB recipe `single-launch-bytes-set-the-bandwidth-roofline`."})
    if dram_pct is not None and dram_pct >= 75.0 and not any(d["pattern"] == "MEMORY_BW_BOUND" for d in diags):
        diags.append({"pattern": "MEMORY_BW_BOUND", "severity": "INFO", "evidence": f"dram_pct={dram_pct}%, l2_hit={l2_hit}%", "fix": "Near DRAM ceiling; pivot to work reduction (quantization, fusion, speculation, coarse BMMA KV pre-filter, certified Q8 argmax screen). See KB recipe `single-launch-bytes-set-the-bandwidth-roofline`."})
    if (dram_pct is not None and dram_pct > 100.0) or (mem_pct is not None and mem_pct >= 90.0 and l2_hit is not None and l2_hit >= 65.0):
        diags.append({"pattern": "L2_REUSE_DOMINANT", "severity": "INFO", "evidence": f"dram_pct={dram_pct}%, mem_pct={mem_pct}%, l2_hit={l2_hit}%", "fix": "L2/cache reuse dominant (do not cap >100% BW as hardware error); preserve L2 residency (forbid LDG.E.EF on reused tiles). See KB recipe `ldg-ef-streaming-only-forbid-batched-imma`."})
    if ld_sec and ld_req and (ld_sec / ld_req) > 18.0:
        diags.append({"pattern": "UNCOALESCED_GLOBAL_LD", "severity": "HIGH", "evidence": f"sectors/req={ld_sec/ld_req:.1f} (ideal 4/8/16)", "fix": "Flip thread-to-data mapping for contiguous lane access (SoA / SMEM transpose / explicit aligned LDG.128 or LDG.256 union loads); verify statically with faial-cost --metric ua. See KB recipe `planar-transposed-q8-act-and-sm61-cg-bypass`."})
    elif (excessive_gl_sec_pct is not None and excessive_gl_sec_pct >= 8.0) or (
        ld_bps is not None and ld_bps < 26.0 and excessive_gl_sec_pct is None
    ):
        ev_parts = []
        if ld_bps is not None:
            ev_parts.append(f"bytes/sector={ld_bps:.1f}/32")
        if excessive_gl_sec_pct is not None:
            ev_parts.append(f"excessive_sectors={excessive_gl_sec_pct:.1f}%")
        diags.append({
            "pattern": "PARTIAL_SECTOR_GLOBAL_LD",
            "severity": "MEDIUM",
            "evidence": ", ".join(ev_parts),
            "fix": "Non-128B-aligned per-token/row stride wastes global L1TEX/L2 sectors; align or pack sub-byte/planar tiles to 128B boundaries inside each page. See KB recipe `direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification` and `vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap`.",
        })
    if st_bps is not None and st_bps < 16.0:
        diags.append({"pattern": "SPARSE_GLOBAL_ST", "severity": "MEDIUM", "evidence": f"bytes/sector={st_bps:.1f}/32", "fix": "Stage stores in SMEM or warp-shuffle pack so contiguous lanes issue coalesced writes; verify with faial-cost --metric ua --only-writes. See KB recipe `dynamic-slice-alignment-elision-and-store-scalarization-anti`."})
    if (bar_pct is not None and bar_pct > 15.0) or (bar_pct is None and bar_rat is not None and bar_rat > 2.0):
        diags.append({"pattern": "BARRIER_BOUND", "severity": "MEDIUM", "evidence": f"barrier_stall_pct={bar_pct}, barrier_ratio={bar_rat}", "fix": "Replace CTA barriers with multi-key XOR butterfly warp shuffles (17 vs 40 shuffles for 8 keys), double-buffer SMEM to halve barriers, fix warp imbalance. See KB recipe `redux-sum-bar-red-split-bar-arv-and-vote-match-collectives`."})
    if (no_inst_pct is not None and no_inst_pct > 5.0) or (no_inst_pct is None and no_inst_rat is not None and no_inst_rat > 0.8):
        diags.append({
            "pattern": "ICACHE_FETCH_STALL",
            "severity": "HIGH" if (no_inst_pct is not None and no_inst_pct >= 12.0) else "MEDIUM",
            "evidence": f"no_instruction_pct={no_inst_pct}, no_instruction_ratio={no_inst_rat}",
            "fix": "Instruction cache miss / fetch starvation (commonly from aggressive `#pragma unroll` pushing `.text` > 64 KB / 4096 SASS insts): cap unroll to 4-8 or `#pragma unroll 1` on outer loops and inspect `ptxas-matrix` `text_kb`. See KB recipe `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`.",
        })
    ssb_high = (ssb_pct is not None and ssb_pct > 25.0) or (ssb_pct is None and ssb_rat is not None and ssb_rat > 2.5)
    if (xu_pct is not None and xu_pct >= 12.0) or (
        xu_pct is None
        and ssb_high
        and (dram_pct is None or dram_pct < 40.0)
        and (tc_pct is None or tc_pct < 20.0)
    ):
        diags.append({"pattern": "SFU_OR_EPILOGUE_BOUND", "severity": "MEDIUM", "evidence": f"xu_pipe={xu_pct}%, short_sb={ssb_pct}, short_sb_ratio={ssb_rat}, dram={dram_pct}%", "fix": "Check transcendental epilogues: replace IEEE SiLU x/(1+exp(-x)) (~60 SASS ops) with tanh.approx identity (~3 ops) and use __fdividef; keep recurrent state in registers. See KB recipe `magic-rcp-and-rsqrt-fma-nr-sfu-offload`."})
    elif ssb_high and (theo_occ is not None and theo_occ <= 35.0) and (
        (wait_pct is not None and wait_pct >= 15.0) or (regs_per_thr is not None and regs_per_thr >= 96)
    ):
        diags.append({
            "pattern": "REG_LIMITED_ISSUE_STALL",
            "severity": "MEDIUM",
            "evidence": f"short_sb={ssb_pct}%, wait={wait_pct}%, regs={int(regs_per_thr) if regs_per_thr is not None else 'n/a'}, theo_occ={theo_occ}%, xu_pipe={xu_pct}%",
            "fix": "Register-limited occupancy leaves too few warps/SMSP to hide fixed-latency ALU/SMEM chains (not SFU-bound). Cut register footprint to cross the next occupancy step, split into 2 CTAs/SM, or interleave independent chains. See KB recipe `smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering` and `ncu-multipipe-stall-to-lever-balance-matrix`.",
        })
    elif ssb_high:
        diags.append({"pattern": "SHORT_SCOREBOARD_DEP", "severity": "MEDIUM", "evidence": f"short_scoreboard_pct={ssb_pct}, short_sb_ratio={ssb_rat}", "fix": "Interleave independent accumulators/chains, keep recurrent state in registers, reduce SMEM round-trips. See KB recipe `sass-lsu-shfl-vs-lds-and-rf-parity-rules`."})
    if fp64_pct is not None and fp64_pct > 0.1:
        diags.append({"pattern": "FP_PIPELINE_VIOLATION", "severity": "HIGH", "evidence": f"fp64_pipe={fp64_pct}% (accidental double)", "fix": "ERROR [PURE-INT GATE]: Remove double literals/math; use integer arithmetic, bit-shifts, or explicit `f` register-only constants. See KB recipe `zero-fp16-int32-smem-epilogue-fusion`."})
    if tc_pct is not None and tc_pct < 10.0 and fma_pct is not None and fma_pct > 25.0:
        diags.append({"pattern": "FP_PIPELINE_VIOLATION", "severity": "HIGH", "evidence": f"fp32_fma_pct={fma_pct}%, tc_pct={tc_pct}%", "fix": "ERROR [PURE-INT GATE]: Non-INT FP32 FMA hot loop detected. Use IMMA.S8/S4, dp4a, or BMMA for matrix/dot loops; when full FP32 precision is required, use FP32 Ozaki-2 (3x IMMA.S8), Ozaki-3 (6x IMMA.S8), or CRT moduli on IMMA.16832.S8 (exponent (__float_as_uint(x)>>23)&0xFF + int8 mantissa slices). Keep FWHT as integer a+/-b, exp2 via Schraudolph (int32_t)(x*12102203.0f)+1064866805, SiLU via 3-op tanh.approx or 256-entry __shared__ int16 LUT, unpack via lop3.b32/prmt.b32/Magic-Float 0x4B000000. For 1D in-register scalar scaling, verify SASS cycle budget (`gpu_diag.py audit --binary`): NEVER replace FFMA (1.0 cyc/warp) with IMAD.WIDE/IMAD.HI (int64 Q31 / __mulhi = 4.0 cyc/warp) unless Δcycles < 0. See KB recipe `imad-wide-hi-vs-ffma-int-pipe-tradeoff`."})
    if theo_occ is not None and ach_occ is not None and theo_occ >= 50.0 and ach_occ < 0.5 * theo_occ:
        diags.append({"pattern": "OCCUPANCY_GAP_STALL_OR_TAIL", "severity": "MEDIUM", "evidence": f"theoretical_occ={theo_occ}%, achieved_occ={ach_occ}%", "fix": "Inspect tail effect / variable-length imbalance or dominant warp stall. See KB recipe `cp-async-stage-depth-vs-48kb-optin-and-smem-occupancy-cliff`."})

    # Architectural attention/split-KV detectors (KV_GQA_MULTI_READ & STAGE2_SPLITKV_MERGE_UNDERFILLED)
    kname_l = str(k.get("short_name") or k.get("demangled_name") or "").lower()
    gx, gy, gz = tuple(k.get("grid_xyz") or _parse_dim_xyz(str(k.get("grid_str") or "")))
    dram_bytes_read = k.get("dram_bytes_read")
    if dram_bytes_read is None:
        dram_bytes_read = _pick_metric(m, "dram__bytes_read.sum")
    eff_kv_bytes = theoretical_kv_bytes if (theoretical_kv_bytes is not None and theoretical_kv_bytes > 0) else k.get("theoretical_kv_bytes")
    is_attn_stage1 = bool(
        re.search(r"attn|attention|split_?kv|sdpa|flash_?attn|kv_?[a-z0-9_]*(?:decode|sparse|paged)", kname_l)
        and not re.search(r"reduce|merge|store|pack|prep|quant|score|select|topk|unpack|scatter", kname_l)
    )
    if is_attn_stage1 and gx > 1 and (dram_bytes_read is not None or l1_ld_bytes is not None):
        measured_rd = max(float(dram_bytes_read or 0.0), float(l1_ld_bytes or 0.0))
        if eff_kv_bytes and float(eff_kv_bytes) > 0 and measured_rd > 1.5 * float(eff_kv_bytes):
            ratio = measured_rd / float(eff_kv_bytes)
            src_tag_rd = "l1_global_ld_bytes" if (l1_ld_bytes is not None and float(l1_ld_bytes) >= float(dram_bytes_read or 0.0)) else "dram_bytes_read"
            diags.append({
                "pattern": "KV_GQA_MULTI_READ",
                "severity": "HIGH",
                "evidence": f"grid_x={gx} (>1 GQA head split), {src_tag_rd}={measured_rd/1e6:.2f}MB = {ratio:.2f}x theoretical_kv_bytes ({float(eff_kv_bytes)/1e6:.2f}MB > 1.5x)",
                "fix": "Share 1 KV read across all GQA Q-heads in one CTA (never split GQA groups along blockIdx.x when L_ctx > L2; check R_CAP vs rep). See KB recipe `multiquery-imma-single-kv-read` and `direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification`.",
            })
        elif not eff_kv_bytes and (
            (dram_bytes_read is not None and float(dram_bytes_read) >= 8_000_000.0 and (l2_hit is not None and l2_hit < 40.0) and (dram_pct is not None and dram_pct >= 45.0))
            or (l1_ld_bytes is not None and float(l1_ld_bytes) >= 32_000_000.0 and dram_bytes_read is not None and float(dram_bytes_read) >= 16_000_000.0)
        ):
            l1_s = f", l1_ld={float(l1_ld_bytes)/1e6:.2f}MB" if l1_ld_bytes is not None else ""
            diags.append({
                "pattern": "KV_GQA_MULTI_READ",
                "severity": "HIGH",
                "evidence": f"grid_x={gx} (>1 GQA head split), dram_bytes_read={float(dram_bytes_read)/1e6:.2f}MB{l1_s}, dram_pct={dram_pct}%, l2_hit={l2_hit}% (multi-CTA KV re-read; pass --kv-bytes for exact ratio)",
                "fix": "Share 1 KV read across all GQA Q-heads in one CTA (never split GQA groups along blockIdx.x when L_ctx > L2; check R_CAP vs rep). See KB recipe `multiquery-imma-single-kv-read` and `direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification`.",
            })

    if re.search(r"reduce|merge", kname_l) and (
        (sm_cnt and k.get("grid_blocks") and k["grid_blocks"] < sm_cnt)
        or (waves is not None and waves < 1.0)
    ):
        diags.append({
            "pattern": "STAGE2_SPLITKV_MERGE_UNDERFILLED",
            "severity": "MEDIUM",
            "evidence": f"grid={k.get('grid_blocks')}, sm_count={int(sm_cnt) if sm_cnt else 'n/a'}, waves/SM={waves}",
            "fix": "Use warp-parallel Stage-2 merge (grid >= sm_count, SoA partial [split][head] buffers, 1 warp per (head, d_slice)) and size n_splits via makespan heuristic from runtime sequence position. See KB recipe `split-kv-makespan-heuristic-and-warp-parallel-merge`.",
        })
    dur_us_k = float(k.get("duration_us") or 0.0)
    if (
        dur_us_k >= 30.0
        and (waves is not None and waves < 0.25)
        and (k.get("grid_blocks") is not None and 0 < int(k["grid_blocks"]) <= 8)
        and (dram_pct is None or dram_pct < 50.0)
        and (sm_pct is None or sm_pct < 50.0)
    ):
        diags.append({
            "pattern": "NCU_TINY_FIRST_LAUNCH_SUSPECT",
            "severity": "MEDIUM",
            "evidence": f"dur={dur_us_k:.1f}us (>=30us), grid={k.get('grid_blocks')} (<=8), waves/SM={waves} (<0.25), DRAM={dram_pct}%, SM={sm_pct}% — likely warmup or split=1 first launch captured by `ncu -c 1` without `--launch-skip`",
            "fix": "Confirm whether steady-state production launches with a larger grid/split count; re-capture the steady-state launch via `ncu-capture --launch-skip <N>` before tuning or closing tradeoffs. See KB recipe `measure-component-ceiling-before-optimizing`.",
        })

    # Attach headline SOL summary
    k["headline"] = {
        "duration_us": round(k["duration_us"], 2) if k["duration_us"] is not None else None,
        "sm_pct": sm_pct,
        "dram_pct": dram_pct,
        "dram_bytes_read": round(float(dram_bytes_read), 1) if dram_bytes_read is not None else None,
        "l1_global_ld_bytes": l1_ld_bytes,
        "global_ld_bytes_per_sector": round(float(ld_bps), 2) if ld_bps is not None else None,
        "excessive_global_sectors_pct": excessive_gl_sec_pct,
        "grid_xyz": [gx, gy, gz] if gx > 0 else None,
        "mem_pct": mem_pct,
        "tensor_pct": tc_pct,
        "xu_pipe_pct": round(float(xu_pct), 2) if xu_pct is not None else None,
        "issue_active_pct": round(float(issue_active_pct), 2) if issue_active_pct is not None else None,
        "l1_hit_pct": l1_hit,
        "l2_hit_pct": l2_hit,
        "mio_stall_pct": mio_pct,
        "mio_stall_ratio": mio_rat,
        "mio_pcsamp_pct": mio_pcsamp_pct,
        "long_sb_pct": lsb_pct,
        "long_sb_ratio": lsb_rat,
        "short_sb_pct": ssb_pct,
        "short_sb_ratio": ssb_rat,
        "wait_stall_pct": wait_pct,
        "wait_stall_ratio": wait_rat,
        "barrier_pct": bar_pct,
        "barrier_ratio": bar_rat,
        "stall_top": stall_top,
        "shared_bc_ld": int(bc_ld) if bc_ld else 0,
        "shared_bc_st": int(bc_st) if bc_st else 0,
        "shared_bc_atom": int(bc_atom) if bc_atom else 0,
        "shared_bc_ldgsts": int(bc_ldgsts) if bc_ldgsts else 0,
        "shared_bc_total": int(bc_total) if bc_total else 0,
        "shared_bc_pct_of_wf": bc_pct_of_wf,
        "sass_sh_exc_split": sass_split,
        "local_spill_insts": int(local_ld + local_st),
        "waves_per_sm": waves,
        "achieved_occ_pct": ach_occ,
        "theoretical_occ_pct": theo_occ,
        "regs_per_thread": int(regs_per_thr) if regs_per_thr is not None else None,
        "sm_count": int(sm_cnt) if sm_cnt is not None else None,
        "static_smem_bytes": int(static_smem_b) if static_smem_b is not None else None,
        "dynamic_smem_bytes": int(dyn_smem_b) if dyn_smem_b is not None else None,
    }
    return diags


_NCU_WIDE_META_COLS = frozenset({
    "ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
    "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
    "Section Name", "Body Item Label", "Metric Name", "Metric Unit",
    "Metric Value", "Rule Name", "Rule Type", "Rule Description",
    "Estimated Speedup Type", "Estimated Speedup",
})


def _scale_ncu_sector_metric(val: float, unit: str) -> float:
    """Undo NCU SI unit prefixes (`Ksector`/`Msector`/`Gsector` or `Mbyte` on derived sector counters)."""
    u = unit.strip().lower()
    if u.startswith(("msector", "mbyte", "megasec")):
        return val * 1e6
    if u.startswith(("ksector", "kbyte", "kilosec")):
        return val * 1e3
    if u.startswith(("gsector", "gbyte", "gigasec")):
        return val * 1e9
    return val


def _duration_to_us(val: float, unit: str) -> float:
    u = unit.strip().lower()
    if u == "ns" or u == "nsecond":
        return val / 1e3
    if u == "ms" or u == "msecond":
        return val * 1e3
    if u == "s" or u == "second":
        return val * 1e6
    return val


def _ingest_ncu_rows(
    rows: list[dict[str, str]],
    src_tag: str,
    multi_path: bool,
    kpat: re.Pattern[str] | None,
    grouped: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    if not rows:
        return
    sample_cols = set(rows[0].keys())
    is_long_format = "Metric Name" in sample_cols

    def _get_or_create_ent(r: dict[str, str], kid: str, kname: str) -> dict[str, Any]:
        key = (src_tag, kid, kname)
        ent = grouped.get(key)
        if ent is None:
            ent = {
                "source_file": src_tag,
                "launch_id": f"{src_tag}:{kid}" if multi_path else kid,
                "short_name": short_kernel_name(kname),
                "demangled_name": kname,
                "grid_str": r.get("Grid Size", ""),
                "block_str": r.get("Block Size", ""),
                "grid_blocks": parse_dim_tuple(r.get("Grid Size", "")),
                "grid_xyz": _parse_dim_xyz(r.get("Grid Size", "")),
                "block_threads": parse_dim_tuple(r.get("Block Size", "")),
                "dram_bytes_read": None,
                "cc": r.get("CC", ""),
                "duration_us": None,
                "metrics": {},
                "ncu_rules": [],
            }
            grouped[key] = ent
        return ent

    if not is_long_format:
        # Wide format (--page raw --csv): first row with empty ID carries metric units
        units_row: dict[str, str] = {}
        data_rows = rows
        if rows and not str(rows[0].get("ID", "") or "").strip() and not str(rows[0].get("Kernel Name", "") or "").strip():
            units_row = rows[0]
            data_rows = rows[1:]
        for r in data_rows:
            kid = str(r.get("ID", "0") or "0").strip()
            kname = str(r.get("Kernel Name", "") or "").strip()
            if not kname:
                continue
            if kpat and not kpat.search(kname):
                continue
            ent = _get_or_create_ent(r, kid, kname)
            for col, raw_val in r.items():
                if not col or col in _NCU_WIDE_META_COLS:
                    continue
                val = parse_locale_float(raw_val)
                if val is None:
                    continue
                unit_s = str(units_row.get(col, "") or "")
                if col in (
                    "memory_l2_theoretical_sectors_global",
                    "memory_l2_theoretical_sectors_global_ideal",
                    "derived__memory_l2_theoretical_sectors_global_excessive",
                ):
                    val = _scale_ncu_sector_metric(val, unit_s)
                ent["metrics"][col] = val
                if col == "gpu__time_duration.sum":
                    ent["duration_us"] = _duration_to_us(val, unit_s)
                elif col == "dram__bytes_read.sum":
                    ent["dram_bytes_read"] = _bytes_to_raw(val, unit_s)
        return

    # Long format (--page details --csv): metric rows + built-in NCU expert rules
    for r in rows:
        kid = str(r.get("ID", "0") or "0").strip()
        kname = str(r.get("Kernel Name", "") or "").strip()
        if not kname:
            continue
        if kpat and not kpat.search(kname):
            continue
        ent = _get_or_create_ent(r, kid, kname)

        mname = str(r.get("Metric Name", "") or "").strip()
        munit = str(r.get("Metric Unit", "") or "").strip()
        val = parse_locale_float(r.get("Metric Value", ""))
        if mname and val is not None:
            norm_val = (
                _scale_ncu_sector_metric(val, munit)
                if mname in (
                    "memory_l2_theoretical_sectors_global",
                    "memory_l2_theoretical_sectors_global_ideal",
                    "derived__memory_l2_theoretical_sectors_global_excessive",
                )
                else val
            )
            # Do not overwrite already-ingested raw counters, and avoid unit ambiguity on "Memory Throughput" (Gbyte/s vs %)
            if mname not in ent["metrics"] and not (mname == "Memory Throughput" and munit != "%"):
                ent["metrics"][mname] = norm_val
            if mname in ("gpu__time_duration.sum", "Duration") and ent["duration_us"] is None:
                ent["duration_us"] = _duration_to_us(val, munit)
            if mname == "dram__bytes_read.sum" and ent["dram_bytes_read"] is None:
                ent["dram_bytes_read"] = _bytes_to_raw(val, munit)

        rname = str(r.get("Rule Name", "") or "").strip()
        rdesc = str(r.get("Rule Description", "") or "").strip()
        if rname or rdesc:
            sp = parse_locale_float(r.get("Estimated Speedup", None))
            rule_obj = {
                "rule": rname,
                "type": str(r.get("Rule Type", "") or "").strip(),
                "est_speedup_pct": sp,
                "description": rdesc[:280],
            }
            if rule_obj not in ent["ncu_rules"]:
                ent["ncu_rules"].append(rule_obj)


def _expand_ncu_inputs(raw_paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for raw_input_path in raw_paths:
        s = str(raw_input_path)
        if any(ch in s for ch in "*?["):
            hits = sorted(glob.glob(s))
            if not hits and s.endswith(".ncu-rep"):
                hits = sorted(glob.glob(s + "z"))
            if not hits:
                # Single-kernel `ncu-capture -o /tmp/foo` writes `/tmp/foo.ncu-repz` rather than `/tmp/foo/*.ncu-repz`.
                parent = raw_input_path.parent
                if not parent.exists() and raw_input_path.name.startswith("*"):
                    for ext in (".ncu-repz", ".ncu-rep"):
                        cand = Path(str(parent) + ext)
                        if cand.is_file():
                            print(f"[gpu_diag] Resolved single-file NCU capture `{s}` -> `{cand}`", file=sys.stderr)
                            hits = [str(cand)]
                            break
            if not hits:
                raise RuntimeError(
                    f"NCU input pattern matched 0 files: `{s}` "
                    "(checked both `.ncu-rep` and `.ncu-repz`; Nsight Compute >= 2026 writes `.ncu-repz` by default. "
                    "If `ncu` ran with `>/dev/null` and exited 0, it likely logged `No kernels were profiled` because "
                    "`ncu --kernel-name-base demangled` formats template args as `(int)N` and `(bool)1` instead of `N`/`true`; "
                    "use `gpu_diag.py ncu-capture` to auto-translate template filters and fail fast on 0 profiled kernels)."
                )
            expanded.extend(Path(h) for h in hits)
            continue
        p = raw_input_path
        if p.is_dir():
            dir_hits = sorted(p.glob("*.ncu-rep*")) or sorted(p.glob("*.csv"))
            if not dir_hits:
                raise RuntimeError(f"NCU directory `{p}` contains no `.ncu-rep`, `.ncu-repz`, or `.csv` files.")
            expanded.extend(dir_hits)
            continue
        if not p.exists() and p.suffix == ".ncu-rep":
            repz = p.with_suffix(".ncu-repz")
            if repz.exists():
                p = repz
        elif not p.exists() and not p.suffix:
            for ext in (".ncu-repz", ".ncu-rep"):
                cand = Path(str(p) + ext)
                if cand.is_file():
                    p = cand
                    break
        if not p.exists():
            raise RuntimeError(f"NCU input file not found: `{raw_input_path}` (also checked `.ncu-repz`).")
        expanded.append(p)
    return expanded


def _build_ncu_kernel_regex(spec: str, raw_regex: bool = False) -> str:
    """Recursively translate C++/NSYS/NCU-CSV template filter (including nested templates & short namespaces)
    into an NCU `--kernel-name-base demangled` regex.

    Examples:
      `k_df_q6k_imma<64, 2, 4, true>` -> matches `k_df_q6k_imma<(int)64, (int)2, (int)4, (bool)1>`
      `k_wy<MmaTile<32>, GdpWyDefaultPolicy>` -> matches `app::skeleton::k_wy<arch_rung::r2b_ada::MmaTile<(int)32>, app::skeleton::GdpWyDefaultPolicy>`
      `k_wy<r2b_ada::MmaTile<32>, GdpWyDefaultPolicy>` -> matches ONLY `r2b_ada`, NOT `r1_turing`
    """
    s = spec.strip()
    s = s.removeprefix("regex:")
    if raw_regex:
        return s
    # Leave hand-written regexes untouched
    if any(tok in s for tok in (".*", "\\", "[", "|", "(?:", "^", "$", "+", "?")):
        return s

    cast_pat = r"(?:\([A-Za-z0-9_ :*]+\)\s*)?"
    ns_pat = r"(?:[A-Za-z_][A-Za-z0-9_]*::)*"

    def _split_top_args(inner: str) -> list[str]:
        parts: list[str] = []
        depth = 0
        cur: list[str] = []
        for ch in inner:
            if ch in "<(":
                depth += 1
            elif ch in ">)":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        return parts

    def _translate_expr(expr: str, allow_ns_prefix: bool) -> str:
        e = re.sub(r"^\([A-Za-z0-9_ :*]+\)\s*", "", expr).strip()
        if e == "true":
            return r"(?:\(bool\)\s*)?(?:1|true)"
        if e == "false":
            return r"(?:\(bool\)\s*)?(?:0|false)"
        if e == "1":
            return cast_pat + r"(?:1|true)"
        if e == "0":
            return cast_pat + r"(?:0|false)"
        if re.fullmatch(r"-?\d+[uUlL]*", e):
            return cast_pat + re.escape(e.rstrip("uUlL")) + r"[uUlL]*"
        lt = e.find("<")
        gt = e.rfind(">")
        if lt != -1 and gt > lt:
            pfx = e[:lt].strip()
            inner = e[lt + 1 : gt]
            sfx = e[gt + 1 :].strip()
            args_re = r",\s*".join(_translate_expr(a, allow_ns_prefix=True) for a in _split_top_args(inner))
            head = (ns_pat if allow_ns_prefix else "") + re.escape(pfx)
            return f"{head}<{args_re}>{re.escape(sfx)}"
        return (ns_pat if allow_ns_prefix else "") + re.escape(e)

    if "<" not in s or ">" not in s:
        return s
    return _translate_expr(s, allow_ns_prefix=False)


def capture_ncu(
    out_path: Path,
    kernel_spec: str,
    cmd: list[str],
    *,
    raw_regex: bool = False,
    launch_count: int = 1,
    launch_skip: int | None = None,
    launch_skip_before_match: int | None = None,
    target_processes: str | None = None,
    extra_ncu_args: list[str] | None = None,
    ncu_set: str = "full",
    metrics: str | None = None,
    clock_control: str = "none",
    no_sudo: bool = False,
    timeout_secs: int = 300,
    kill_target: bool = True,
) -> dict[str, Any]:
    """Run Nsight Compute with automatic template-regex translation and fail-closed verification."""
    if not cmd:
        raise RuntimeError("`ncu-capture` requires a target command after `--`.")
    ncu_bin = find_nvidia_bin("ncu")

    out_str = str(out_path)
    for ext in (".ncu-repz", ".ncu-rep"):
        if out_str.endswith(ext):
            out_str = out_str[: -len(ext)]
            break
    out_base = Path(out_str)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    cand_files = [Path(out_str + ".ncu-repz"), Path(out_str + ".ncu-rep")]
    pre_stats: dict[Path, tuple[int, int] | None] = {}
    for cf in cand_files:
        if cf.exists():
            try:
                cf.unlink()
                pre_stats[cf] = None
            except OSError:
                st = cf.stat()
                pre_stats[cf] = (st.st_mtime_ns, st.st_size)
        else:
            pre_stats[cf] = None

    pat = _build_ncu_kernel_regex(kernel_spec, raw_regex=raw_regex)
    argv: list[str] = []
    if not no_sudo and hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo"):
        argv.extend(["sudo", "-n"])
    argv.extend([ncu_bin, "--clock-control", clock_control])
    if metrics:
        argv.extend(["--metrics", metrics])
    else:
        argv.extend(["--set", ncu_set, "--import-source", "yes", "--apply-rules", "yes"])
    argv.extend([
        "--graph-profiling", "node",
        "--kernel-name-base", "demangled",
        "-k", f"regex:{pat}",
    ])
    if launch_skip is not None:
        argv.extend(["-s", str(launch_skip)])
    if launch_skip_before_match is not None:
        argv.extend(["--launch-skip-before-match", str(launch_skip_before_match)])
    if target_processes:
        argv.extend(["--target-processes", str(target_processes)])
    for raw_arg in (extra_ncu_args or []):
        s_arg = str(raw_arg).strip()
        if s_arg:
            argv.append(s_arg)
    argv.extend(["-c", str(launch_count)])
    if kill_target:
        # Stop the target cleanly right after capturing `launch_count` launches so long benchmarks don't hang under NCU.
        argv.extend(["--kill", "yes"])
    argv.extend(["--force-overwrite", "-o", out_str])
    argv.extend(cmd)

    try:
        res = run_cmd(argv, timeout=timeout_secs)
    except subprocess.TimeoutExpired as exc:
        tail = format_timeout_tail(exc)
        raise RuntimeError(
            f"ncu-capture timed out after {timeout_secs}s for `-k regex:{pat}` "
            f"(process group terminated, GPU clocks unlocked). "
            f"Hint: check if target hung, pass `--timeout <secs>`, or use `--metrics` instead of `--set full`.\n"
            f"Last target output:\n{tail}"
        ) from None
    combined = (res.stdout or "") + "\n" + (res.stderr or "")

    if res.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-25:])
        raise RuntimeError(f"ncu-capture failed (exit {res.returncode}) for `-k regex:{pat}`:\n{tail}")

    if "No kernels were profiled" in combined:
        seen = re.findall(r"^\s*\d+\.\s+(.+)$", combined, re.MULTILINE)
        base = kernel_spec.split("<", 1)[0].replace("regex:", "").strip()
        close = [k for k in seen if base and base in k][:10]
        hint_list = close or seen[:10]
        hint_txt = ("\nClosest launched demangled kernels:\n  - " + "\n  - ".join(hint_list)) if hint_list else ""
        raise RuntimeError(
            f"ncu-capture matched 0 kernels (`No kernels were profiled`) for spec `{kernel_spec}` "
            f"(translated regex: `{pat}`).{hint_txt}"
        )

    rep_m = re.search(r"==PROF==\s+Report:\s*(.+)", combined)
    report_path: Path | None = None
    if rep_m:
        rp = Path(rep_m.group(1).strip())
        if rp.exists():
            report_path = rp
    if report_path is None:
        for cf in cand_files:
            if cf.exists():
                st = cf.stat()
                if pre_stats.get(cf) != (st.st_mtime_ns, st.st_size):
                    report_path = cf
                    break
    if report_path is None:
        tail = "\n".join(combined.strip().splitlines()[-20:])
        raise RuntimeError(
            f"ncu-capture exited 0 but did not write `{out_str}.ncu-repz` or `.ncu-rep` "
            f"for regex `{pat}`.\n{tail}"
        )

    return {
        "kind": "ncu_capture",
        "report_path": str(report_path),
        "kernel_spec": kernel_spec,
        "kernel_regex": pat,
        "size_bytes": report_path.stat().st_size,
    }


_LDGSTS_OP_RE = re.compile(r"\bLDGSTS\b")


def _parse_sass_sh_exc_split_csv(csv_text: str) -> dict[str, dict[str, Any]]:
    """Attribute `L1 Wavefronts Shared Excessive` and real `N-Way > base_wf` conflicts by `LDGSTS` vs non-`LDGSTS`."""
    out: dict[str, dict[str, Any]] = {}
    cur_kname: str | None = None
    cur_lines: list[str] = []

    def _flush(kname: str | None, blines: list[str]) -> None:
        if not kname or not blines:
            return
        rows = list(csv.DictReader(io.StringIO("\n".join(blines))))
        if not rows:
            return
        ldgsts_exc = 0
        non_ldgsts_exc = 0
        non_ldgsts_lines = 0
        ldgsts_samples = 0.0
        tot_samples = 0.0
        for r in rows:
            all_s = parse_locale_float(r.get("Warp Stall Sampling (All Samples)", "")) or 0.0
            tot_samples += all_s
            sh_exc = int(parse_locale_float(r.get("L1 Wavefronts Shared Excessive", "")) or 0.0)
            sh_nway_num = parse_locale_float(r.get("L1 Conflicts Shared N-Way", "")) or 0.0
            access_bits = int(parse_locale_float(r.get("Access Size", "")) or 0.0)
            base_sh_wf = max(1, access_bits // 32) if access_bits >= 32 else 1
            sh_cf = (sh_nway_num / float(base_sh_wf)) if sh_nway_num > 0 else 0.0
            sh_real = (sh_exc > 0) or (sh_cf > 1.05)
            if not sh_real:
                continue
            sass_txt = " ".join((r.get("Source") or "").split())
            if _LDGSTS_OP_RE.search(sass_txt):
                ldgsts_exc += sh_exc
                ldgsts_samples += all_s
            else:
                non_ldgsts_exc += sh_exc
                non_ldgsts_lines += 1
        tot_exc = ldgsts_exc + non_ldgsts_exc
        if tot_exc > 0 or non_ldgsts_lines > 0:
            out[kname] = {
                "ldgsts": ldgsts_exc,
                "non_ldgsts": non_ldgsts_exc,
                "non_ldgsts_conflict_lines": non_ldgsts_lines,
                "ldgsts_pct": round(100.0 * ldgsts_exc / max(1, tot_exc), 1) if tot_exc > 0 else 0.0,
                "ldgsts_stall_pct": round(100.0 * ldgsts_samples / max(1.0, tot_samples), 2),
            }

    for ln in csv_text.splitlines():
        if ln.startswith('"Kernel Name",'):
            _flush(cur_kname, cur_lines)
            parsed = next(csv.reader([ln]))
            cur_kname = parsed[1].strip() if len(parsed) > 1 else ""
            cur_lines = []
        elif cur_kname is not None and ln.strip():
            cur_lines.append(ln)
    _flush(cur_kname, cur_lines)
    return out


def analyze_sass_stalls(
    input_paths: Path | list[Path],
    kernel_regex: str | None = None,
    top: int = 20,
    sort_by: str = "stalls",
    min_nway: int = 0,
) -> dict[str, Any]:
    """Extract per-line SASS stall, SMEM bank-conflict, global coalescing, and divergence hotspots from `.ncu-rep*`."""
    ncu_bin = find_nvidia_bin("ncu")
    raw_paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    paths = _expand_ncu_inputs(raw_paths)
    kpat = re.compile(kernel_regex) if kernel_regex else None

    kernels_out: list[dict[str, Any]] = []
    for rep in paths:
        if rep.suffix not in (".ncu-rep", ".ncu-repz"):
            raise RuntimeError(f"`sass-stalls` requires `.ncu-rep` or `.ncu-repz`, got `{rep}`.")
        res = run_cmd(
            [ncu_bin, "--import", str(rep), "--page", "source", "--print-source", "sass", "--csv"],
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ncu --page source --print-source sass failed: {(res.stderr or res.stdout).strip()}")

        cur_kname: str | None = None
        cur_lines: list[str] = []

        def _flush_block(kname: str | None, blines: list[str], rep_name: str) -> None:
            if not kname or not blines:
                return
            if kpat and not kpat.search(kname):
                return
            rows = list(csv.DictReader(io.StringIO("\n".join(blines))))
            if not rows:
                return
            stall_cols = [
                c for c in rows[0]
                if c and c.startswith("stall_") and "(Not Issued)" not in c and c not in ("stall_selected", "stall_not_selected")
            ]
            has_div_branch_col = "Divergent Branches" in rows[0]
            hot: list[dict[str, Any]] = []
            tot_samples = 0.0
            tot_sh_exc = 0
            tot_gl_exc = 0
            ldgsts_sh_exc = 0
            non_ldgsts_sh_exc = 0
            non_ldgsts_conflict_lines = 0
            for r in rows:
                all_s = parse_locale_float(r.get("Warp Stall Sampling (All Samples)", "")) or 0.0
                not_iss = parse_locale_float(r.get("Warp Stall Sampling (Not-issued Samples)", "")) or 0.0
                sh_exc = int(parse_locale_float(r.get("L1 Wavefronts Shared Excessive", "")) or 0.0)
                sh_wf = int(parse_locale_float(r.get("L1 Wavefronts Shared", "")) or 0.0)
                sh_ideal = int(parse_locale_float(r.get("L1 Wavefronts Shared Ideal", "")) or 0.0)
                sh_nway_num = parse_locale_float(r.get("L1 Conflicts Shared N-Way", "")) or 0.0
                # NCU `--page source` `Access Size` is reported in bits (32/64/128).
                # Conflict-free 64-bit (LDS.64/STS.64) and 128-bit (LDS.128/STS.128) SMEM ops
                # naturally require 2 and 4 sub-wavefronts per warp (`Excessive == 0`, `N-Way == 2/4`).
                access_bits = int(parse_locale_float(r.get("Access Size", "")) or 0.0)
                access_bytes = access_bits // 8 if access_bits >= 8 else access_bits
                base_sh_wf = max(1, access_bits // 32) if access_bits >= 32 else 1
                sh_conflict_factor = round(sh_nway_num / float(base_sh_wf), 2) if sh_nway_num > 0 else 0.0
                sh_has_real_conflict = (sh_exc > 0) or (sh_conflict_factor > 1.05)
                if sh_has_real_conflict:
                    sass_check = " ".join((r.get("Source") or "").split())
                    if _LDGSTS_OP_RE.search(sass_check):
                        ldgsts_sh_exc += sh_exc
                    else:
                        non_ldgsts_sh_exc += sh_exc
                        non_ldgsts_conflict_lines += 1
                gl_exc = int(parse_locale_float(r.get("L2 Theoretical Sectors Global Excessive", "")) or 0.0)
                gl_sec = int(parse_locale_float(r.get("L2 Theoretical Sectors Global", "")) or 0.0)
                gl_ideal = int(parse_locale_float(r.get("L2 Theoretical Sectors Global Ideal", "")) or 0.0)
                th_exec = parse_locale_float(r.get("Thread Instructions Executed", "")) or 0.0
                th_pred = parse_locale_float(r.get("Predicated-On Thread Instructions Executed", "")) or 0.0
                active_ratio = round(th_pred / th_exec, 3) if th_exec > 0 else 1.0

                tot_samples += all_s
                tot_sh_exc += sh_exc
                tot_gl_exc += gl_exc

                if sort_by == "conflicts":
                    if not sh_has_real_conflict and gl_exc <= 0:
                        continue
                    if min_nway > 0 and (not sh_has_real_conflict or sh_conflict_factor < float(min_nway)) and gl_exc <= 0:
                        continue
                elif sort_by == "global":
                    if gl_exc <= 0:
                        continue
                elif sort_by == "divergence":
                    div_br = parse_locale_float(r.get("Divergent Branches", "")) if has_div_branch_col else None
                    sass_txt = " ".join((r.get("Source") or "").split())
                    # Predicated epilogue EXIT/RET/BRA with 0 divergent branches is normal tail guard, not divergence.
                    if has_div_branch_col and (div_br is None or div_br <= 0.0) and re.search(r"\b(?:EXIT|RET|BRA)\b", sass_txt):
                        continue
                    if th_exec <= 0 or active_ratio >= 0.95:
                        continue
                else:
                    if all_s <= 0 and not sh_has_real_conflict and gl_exc <= 0:
                        continue

                top_reason = ""
                top_reason_val = 0.0
                for sc in stall_cols:
                    sv = parse_locale_float(r.get(sc, "")) or 0.0
                    if sv > top_reason_val:
                        top_reason_val = sv
                        top_reason = sc
                hot.append({
                    "address": (r.get("Address") or "").strip(),
                    "sass": " ".join((r.get("Source") or "").split()),
                    "addr_space": (r.get("Address Space") or "").strip(),
                    "access_op": (r.get("Access Operation") or "").strip(),
                    "access_bits": access_bits,
                    "access_bytes": access_bytes,
                    "samples": int(all_s),
                    "not_issued": int(not_iss),
                    "top_stall": top_reason,
                    "top_stall_samples": int(top_reason_val),
                    "shared_wf": sh_wf,
                    "shared_wf_ideal": sh_ideal,
                    "shared_wf_excessive": sh_exc,
                    "shared_base_wf": base_sh_wf,
                    "shared_nway": round(sh_nway_num, 2) if sh_nway_num > 0 else 0,
                    "shared_conflict_factor": sh_conflict_factor,
                    "global_sec": gl_sec,
                    "global_sec_ideal": gl_ideal,
                    "global_sec_excessive": gl_exc,
                    "active_thread_ratio": active_ratio,
                })

            if sort_by == "conflicts":
                hot.sort(key=lambda x: (-x["shared_wf_excessive"], -x["shared_nway"], -x["global_sec_excessive"], -x["samples"]))
            elif sort_by == "global":
                hot.sort(key=lambda x: (-x["global_sec_excessive"], -x["samples"]))
            elif sort_by == "divergence":
                hot.sort(key=lambda x: (x["active_thread_ratio"], -x["samples"]))
            elif sort_by == "all":
                hot.sort(key=lambda x: (-(x["shared_wf_excessive"] + x["global_sec_excessive"]), -x["samples"]))
            else:
                # Never bury severe conflict/excess lines behind 0-conflict 1-sample noise when tot_samples is tiny
                hot.sort(key=lambda x: (-(x["samples"] if tot_samples >= 20 else 0), -(x["shared_wf_excessive"] + x["global_sec_excessive"]), -x["samples"]))

            for h in hot[:top]:
                h["sample_pct"] = round(100.0 * h["samples"] / max(1.0, tot_samples), 1)
            kernels_out.append({
                "source_file": rep_name,
                "short_name": short_kernel_name(kname),
                "demangled_name": kname,
                "total_samples": int(tot_samples),
                "total_shared_wf_excessive": tot_sh_exc,
                "total_global_sec_excessive": tot_gl_exc,
                "sh_exc_by_op": {
                    "ldgsts": ldgsts_sh_exc,
                    "non_ldgsts": non_ldgsts_sh_exc,
                    "non_ldgsts_conflict_lines": non_ldgsts_conflict_lines,
                    "ldgsts_pct": round(100.0 * ldgsts_sh_exc / max(1, ldgsts_sh_exc + non_ldgsts_sh_exc), 1)
                    if (ldgsts_sh_exc + non_ldgsts_sh_exc) > 0
                    else 0.0,
                },
                "hot_instructions": hot[:top],
            })

        for ln in res.stdout.splitlines():
            if ln.startswith('"Kernel Name",'):
                _flush_block(cur_kname, cur_lines, rep.name)
                parsed = next(csv.reader([ln]))
                cur_kname = parsed[1].strip() if len(parsed) > 1 else ""
                cur_lines = []
            elif cur_kname is not None and ln.strip():
                cur_lines.append(ln)
        _flush_block(cur_kname, cur_lines, rep.name)

    if not kernels_out:
        raise RuntimeError(f"No SASS source rows found in {[str(p) for p in paths]} (ensure kernels were compiled with `-lineinfo`).")
    kind = "sass_conflicts" if sort_by == "conflicts" else "sass_stalls"
    return {"kind": kind, "sort": sort_by, "source": ", ".join(p.name for p in paths), "kernel_count": len(kernels_out), "kernels": kernels_out}


def analyze_ncu(
    input_paths: Path | list[Path],
    kernel_regex: str | None = None,
    per_launch: bool = False,
    kv_bytes: float | None = None,
    raw_metrics: list[str] | None = None,
) -> dict[str, Any]:
    raw_paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    if not raw_paths:
        raise RuntimeError("No NCU input files provided.")
    paths = _expand_ncu_inputs(raw_paths)

    kpat = re.compile(kernel_regex) if kernel_regex else None
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}

    for input_path in paths:
        src_tag = input_path.name
        if input_path.suffix in (".ncu-rep", ".ncu-repz"):
            raw_csv, details_csv = _import_ncu_rep_csvs(input_path)
            raw_rows = _read_ncu_csv_text(raw_csv)
            det_rows = _read_ncu_csv_text(details_csv)
            if not raw_rows and not det_rows:
                raise RuntimeError(f"No valid NCU CSV rows parsed from {input_path}")
            _ingest_ncu_rows(raw_rows, src_tag, len(paths) > 1, kpat, grouped)
            _ingest_ncu_rows(det_rows, src_tag, len(paths) > 1, kpat, grouped)
        else:
            csv_text = input_path.read_text(encoding="utf-8", errors="replace")
            rows = _read_ncu_csv_text(csv_text)
            if not rows:
                raise RuntimeError(_describe_empty_ncu_csv(input_path, csv_text))
            _ingest_ncu_rows(rows, src_tag, len(paths) > 1, kpat, grouped)

    # Optionally aggregate repeated launches of the same demangled kernel (median per metric)
    if not per_launch:
        by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ent in grouped.values():
            by_name[ent["demangled_name"]].append(ent)
        merged_ents: list[dict[str, Any]] = []
        for ents in by_name.values():
            if len(ents) == 1:
                ents[0]["launches"] = 1
                merged_ents.append(ents[0])
                continue
            base = dict(ents[0])
            base["launch_id"] = f"{ents[0]['launch_id']}..({len(ents)}x)"
            base["launches"] = len(ents)
            base["source_file"] = ",".join(sorted({e["source_file"] for e in ents}))
            durs = sorted(e["duration_us"] for e in ents if e["duration_us"] is not None)
            base["duration_us"] = durs[len(durs) // 2] if durs else None
            all_mkeys = {mk for e in ents for mk in e["metrics"]}
            med_metrics: dict[str, float] = {}
            for mk in all_mkeys:
                vals = sorted(e["metrics"][mk] for e in ents if mk in e["metrics"])
                if vals:
                    med_metrics[mk] = vals[len(vals) // 2]
            base["metrics"] = med_metrics
            rules_by_name: dict[str, dict[str, Any]] = {}
            unnamed_rules: list[dict[str, Any]] = []
            for e in ents:
                for ro in e["ncu_rules"]:
                    rkey = ro.get("rule") or ""
                    if not rkey:
                        if ro not in unnamed_rules:
                            unnamed_rules.append(ro)
                    else:
                        prev = rules_by_name.get(rkey)
                        if prev is None or (ro.get("est_speedup_pct") or 0.0) > (prev.get("est_speedup_pct") or 0.0):
                            rules_by_name[rkey] = ro
            base["ncu_rules"] = list(rules_by_name.values()) + unnamed_rules
            merged_ents.append(base)
        final_ents = merged_ents
    else:
        final_ents = [{**e, "launches": 1} for e in grouped.values()]

    # For `.ncu-rep*` inputs where any kernel triggers `UncoalescedSharedAccess` or `bc_total > 10_000`,
    # run a single lightweight `--page source --print-source sass --csv` attribution so LDGSTS.128 row-split
    # wavefronts with 0 LDS/LDSM/STS conflicts are distinguished from true SMEM bank conflicts.
    rep_paths_by_name = {p.name: p for p in paths if p.suffix in (".ncu-rep", ".ncu-repz")}
    if rep_paths_by_name:
        reps_needing_sass: set[Path] = set()
        for ent in final_ents:
            m_ent = ent.get("metrics") or {}
            bc_cand = max(
                (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum") or 0.0)
                + (_pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum") or 0.0),
                _pick_metric(m_ent, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum") or 0.0,
            )
            has_uncoal_sh = any(str(r.get("rule") or "") == "UncoalescedSharedAccess" for r in (ent.get("ncu_rules") or []))
            if bc_cand > 10_000 or has_uncoal_sh:
                for sname in str(ent.get("source_file") or "").split(","):
                    rp = rep_paths_by_name.get(sname.strip())
                    if rp is not None:
                        reps_needing_sass.add(rp)
        if reps_needing_sass:
            ncu_bin_opt = find_nvidia_bin_optional("ncu")
            if ncu_bin_opt:
                split_by_kernel: dict[str, dict[str, Any]] = {}
                for rp in sorted(reps_needing_sass):
                    try:
                        sres = run_cmd(
                            [ncu_bin_opt, "--import", str(rp), "--page", "source", "--print-source", "sass", "--csv"],
                            timeout=60,
                        )
                        if sres.returncode == 0 and sres.stdout:
                            split_by_kernel.update(_parse_sass_sh_exc_split_csv(sres.stdout))
                    except Exception:
                        continue
                for ent in final_ents:
                    sp = split_by_kernel.get(ent["demangled_name"])
                    if sp is not None:
                        ent["sass_sh_exc_split"] = sp

    rm_pats = [re.compile(p, re.IGNORECASE) for p in (raw_metrics or []) if str(p).strip()]
    kernels_out: list[dict[str, Any]] = []
    for ent in final_ents:
        ent["ncu_rules"].sort(key=lambda x: -(x["est_speedup_pct"] or 0.0))
        ent["diagnoses"] = _classify_ncu_kernel(ent, theoretical_kv_bytes=kv_bytes)
        k_obj: dict[str, Any] = {
            "launch_id": ent["launch_id"],
            "launches": ent["launches"],
            "source_file": ent["source_file"],
            "name": ent["short_name"],
            "short_name": ent["short_name"],
            "demangled_name": ent["demangled_name"],
            "duration_us": ent["headline"]["duration_us"],
            "grid_blocks": ent["grid_blocks"],
            "grid_xyz": list(ent.get("grid_xyz") or (0, 0, 0)),
            "block_threads": ent["block_threads"],
            "cc": ent["cc"],
            "headline": ent["headline"],
            "diagnoses": ent["diagnoses"],
            "ncu_rules": ent["ncu_rules"][:8],
        }
        if rm_pats:
            k_obj["raw_metrics"] = {
                mk: mv
                for mk, mv in sorted(ent["metrics"].items())
                if any(rp.search(mk) for rp in rm_pats)
            }
        kernels_out.append(k_obj)

    kernels_out.sort(key=lambda x: -(x["headline"]["duration_us"] or 0.0))
    return {
        "kind": "ncu",
        "source": str(paths[0]) if len(paths) == 1 else ", ".join(p.name for p in paths),
        "sources": [str(p) for p in paths],
        "kernel_count": len(kernels_out),
        "kernels": kernels_out,
    }


