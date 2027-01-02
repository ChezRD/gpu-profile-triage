"""NCU warp stall derivation and hardware bottleneck classifier."""
from __future__ import annotations

import re
from typing import Any

from ..parsing import _parse_dim_xyz
from .csv_ingest import _pick_metric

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

