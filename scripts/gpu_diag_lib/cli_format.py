"""Compact default CLI formatters and `show` JSON renderer."""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .ncu_analyzer import _pick_metric
from .parsing import _compact_kname, _load_json_report
from .ptxas_tool import _demangle_inline_text, _demangle_symbols

_MUFU_OFFLOAD_FIXES: tuple[tuple[str, str], ...] = (
    ("EX2+RCP->tanh", "EX2+RCP: tanh.approx (+86.8%)"),
    ("EX2", "EX2: Cody-Waite 0x4B400000 (+46.3%, 0 F2I)"),
    ("RCP", "RCP: 0x7EF311C2u+2NR (+46.7%)"),
    ("RSQ", "RSQ: 0x5F375A86u+2NR (+23.1%)"),
    ("VQ_MUFU", "VQ_MUFU: F2IP/I2FP or +12582912.0f"),
)


def _fmt_pct(v: Any) -> str:
    return f"{float(v):.1f}%" if v is not None else "n/a"


def _kname(name: str, full: bool, width: int) -> str:
    return name if full else _compact_kname(name, width)


def _print_more(total: int, shown: int, full: bool, label: str = "more; pass --full", indent: str = "  ") -> None:
    if not full and total > shown:
        print(f"{indent}... (+{total - shown} {label})")


def _print_kb_guidance(data: dict[str, Any], full: bool = False) -> None:
    pairs = data.get("kb_guidance") or []
    if not pairs:
        return
    lim = len(pairs) if full else 3
    print("KB Guidance (ANTI+WIN pairs for triggered signals; read via `gpu_diag.py recipes --read <id>`):")
    for p in pairs[:lim]:
        sig = p.get("signal") or "?"
        anti = p.get("anti")
        win = p.get("win")
        if anti:
            print(f"  [KB ANTI] ({sig}) {anti['id']} — {anti['hook'][: (180 if full else 105)]}")
        if win:
            print(f"  [KB WIN ] ({sig}) {win['id']} — {win['hook'][: (180 if full else 105)]}")
    _print_more(len(pairs), lim, full, "more KB guidance pair(s); pass --full")


def _print_nsys_summary(data: dict[str, Any], top: int = 12, full: bool = False) -> None:
    g, s = data["gpu"], data["summary"]
    eff_top = 10_000 if full else top
    sm_lbl = f"SMs={g['sm_count']}" if g.get("sm_count") is not None else f"XeCores={g.get('xe_cores', '?')}"
    bw_val = g.get("bw_gb_s") if g.get("bw_gb_s") is not None else g.get("memory_bandwidth_gb_s", "?")
    print(f"GPU: {g.get('name', '?')} | {sm_lbl} | BW={bw_val} GB/s | VRAM={g.get('vram_gb', '?')} GB")
    cap = data.get("capture") or {}
    if cap:
        clk = f"{cap['clocks_mhz']}MHz" if cap.get("clocks_mhz") else "unlocked"
        scores = cap.get("run_scores_ms") or []
        sc_s = f" scores={[round(float(x), 2) for x in scores]}" if scores else ""
        bim = " [BIMODAL]" if (cap.get("bimodal") or cap.get("bimodal_detected")) else ""
        print(
            f"Capture: clocks={clk} | best_of={cap.get('best_of', 1)} | selected=r{cap.get('selected_run', 1)} | "
            f"median={cap.get('median_ms')}ms | cv={cap.get('robust_cv_pct')}%{sc_s}{bim}"
        )
    rnd_info = f" | Rounds={s['rounds']} ({s['ms_per_round']} ms/rnd, busy={s['busy_ms_per_round']} ms/rnd)" if s.get("rounds") else ""
    slice_info = f" | SlicedAfter={s['window_sliced_after']}" if s.get("window_sliced_after") else ""
    gmode_info = f" | GraphTrace={s['graph_trace_mode']}" if s.get("graph_trace_mode") == "graph" else ""
    print(f"Window: {s['window_ms']} ms | Busy: {s['gpu_busy_ms']} ms | Idle: {s['gpu_idle_ms']} ms ({s['gpu_idle_pct']}%){rnd_info}{slice_info}{gmode_info}")
    ov_parts: list[str] = []
    if s.get("kernel_concurrency_ratio") is not None and float(s["kernel_concurrency_ratio"]) > 1.005:
        ov_parts.append(f"kernel_conc={s['kernel_concurrency_ratio']}x (sum={s.get('sum_kernel_ms')}ms)")
    if s.get("dma_overlap_pct") is not None:
        ov_parts.append(f"DMA={s['dma_overlap_pct']}% hidden (exposed={s.get('exposed_dma_ms')}ms)")
    if s.get("startup_gap_ms") and float(s["startup_gap_ms"]) > 0.0:
        ov_parts.append(f"steady_idle={s.get('steady_state_idle_pct')}% (startup_gap={s['startup_gap_ms']}ms)")
    if s.get("cupti_graph_while_overhead_ms") and float(s["cupti_graph_while_overhead_ms"]) > 0.0:
        ov_parts.append(
            f"CUPTI_WHILE_overhead={s['cupti_graph_while_overhead_ms']}ms ({s.get('cupti_graph_while_backedges', 0)}x back-edges; "
            f"eff_idle={s.get('effective_gpu_idle_pct')}%; use --cuda-graph-trace=graph for exact wall-time)"
        )
    if ov_parts:
        print(f"Overlap: {' | '.join(ov_parts)}")
    print(f"Launches: {s['total_kernel_launches']} ({s['distinct_kernels']} distinct) | H2D={s['h2d_calls']} D2H={s['d2h_calls']} D2D={s['d2d_calls']} Pageable={s['pageable_memcpy_calls']}")
    mc_rows = [m for m in (data.get("memcpy_summary") or []) if m.get("kind") in ("H2D", "D2H")]
    if mc_rows:
        mc_s = ", ".join(
            f"{m['kind']}({m['src']}->{m['dst']} {m['calls']}x {m['total_mb']}MB avg={m.get('avg_bytes_per_call', '?')}B {m.get('gb_s', '?')}GB/s)"
            for m in mc_rows[:4]
        )
        print(f"PCIe Memcpy: {mc_s}")
    aut = data.get("gpu_autonomy") or {}
    if aut:
        print(f"GPU Autonomy: {'PASS' if aut.get('autonomous_pass') else 'FAIL (' + ', '.join(aut.get('violations', [])) + ')'}")
    for w in data.get("warnings", []):
        print(f"  [WARN] {w}")
    af_apis = data.get("alloc_free_apis") or {}
    if af_apis:
        parts = [f"{api}({v.get('calls')}x,{v.get('total_ms')}ms)" for api, v in sorted(af_apis.items(), key=lambda kv: -float(kv[1].get("total_ms") or 0.0))]
        print(f"  Alloc/Free APIs in Window: {', '.join(parts)}")
    tg = data.get("tiny_grid_glue_storm") or {}
    if tg.get("top_kernels"):
        print(f"  Tiny-Grid Glue Storm Top Kernels ({tg.get('launch_count')} launches, {tg.get('total_ms')} ms):")
        for tk in tg["top_kernels"][: (100 if full else 6)]:
            g_str = str(tk.get("grid_max")) if tk.get("grid_max") is not None else "-"
            print(f"    {tk['total_ms']:6.3f}ms | {tk['calls']:4d}x avg={tk['avg_us']:5.2f}us g={g_str:<4s} {_kname(tk['short_name'], full, 54)}")
    k_list = data["kernels"][:eff_top]
    more_k = f" (showing {len(k_list)}/{len(data['kernels'])}; pass --full for all)" if (not full and len(data["kernels"]) > len(k_list)) else ""
    print(f"\nTop Kernels{more_k}:")
    for k in k_list:
        fl = f" [{','.join(k['flags'])}]" if k.get("flags") else ""
        mpr = f" ({k['ms_per_round']}ms/r)" if "ms_per_round" in k else ""
        g_str = str(k.get("grid_max")) if k.get("grid_max") is not None else "-"
        r_str = str(k.get("regs")) if k.get("regs") is not None else "-"
        print(f"  {k['total_ms']:8.2f}ms{mpr} ({k['pct_kernel_time']:5.1f}%) {k['calls']:5d}x avg={k['avg_us']:6.1f}us g={g_str:<4s} r={r_str:<3s} {_kname(k['short_name'], full, 60)}{fl}")
    if data["idle_gap_chains"]:
        print("\nTop GPU Idle Gap Chains:")
        for gc in data["idle_gap_chains"][: (eff_top if full else min(top, 8))]:
            print(f"  {gc['total_ms']:8.2f}ms ({gc['count']:4d}x, avg={gc['avg_us']:5.1f}us, max={gc['max_us']:6.1f}us) -> {_kname(gc['next_kernel'], full, 48)} <- {gc['cause_api']}")
    rules_map = data.get("nsys_builtin_rules") or {}
    if rules_map:
        print("\nNSYS Built-in Rules: " + ", ".join(f"{rn}={rv.get('count', 0)}" for rn, rv in sorted(rules_map.items())))


def _print_sass_stalls(data: dict[str, Any], top: int = 5, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = max(top, 20) if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    print(f"SASS Stall Attribution: {data['source']} ({data['kernel_count']} kernels, top={eff_top})")
    for k in data["kernels"]:
        if kpat and not kpat.search(k["short_name"]):
            continue
        op_sp = k.get("sh_exc_by_op")
        op_s = ""
        if isinstance(op_sp, dict) and (int(op_sp.get("ldgsts") or 0) + int(op_sp.get("non_ldgsts") or 0)) > 0:
            op_s = (
                f", sh_exc: LDGSTS={op_sp['ldgsts_pct']:.1f}%"
                f"/non-LDGSTS={int(op_sp.get('non_ldgsts') or 0)}"
            )
        print(f"  {_kname(k['short_name'], full, 64)} ({k['source_file']}, smp={k['total_samples']}{op_s}):")
        for ins in k["hot_instructions"][:eff_top]:
            extras = []
            if ins["shared_wf_excessive"]:
                extras.append(f"sh_exc={ins['shared_wf_excessive']}({ins['shared_nway']}w)")
            elif ins.get("shared_nway") and float(ins.get("shared_conflict_factor") or ins["shared_nway"]) > 1.05:
                extras.append(f"nway={ins['shared_nway']}w")
            if ins["global_sec_excessive"]:
                extras.append(f"gl_exc={ins['global_sec_excessive']}")
            ex_s = f" | {' '.join(extras)}" if extras else ""
            sass_s = ins["sass"] if full else ins["sass"][:64]
            print(f"    {ins['sample_pct']:5.1f}% ({ins['samples']:4d}s,{ins['top_stall']}={ins['top_stall_samples']}){ex_s} | {ins['address']} {sass_s}")


def _print_ncu_summary(data: dict[str, Any], top: int = 25, show_all: bool = False, kernel_regex: str | None = None) -> None:
    kpat = re.compile(kernel_regex) if kernel_regex else None
    kernels = [k for k in data["kernels"] if (not kpat or kpat.search(k["short_name"]))]
    mode_tag = "full" if show_all else "compact; pass --full for rule text/fixes"
    src_lbl = data.get("source") or data.get("result_dir") or "?"
    hdr_tag = "Xe Hotspots" if data.get("kind") == "xe_hotspots" else "NCU Report"
    print(f"{hdr_tag}: {src_lbl} ({len(kernels)} kernels, {mode_tag})")
    rule_limit = 999 if show_all else 2
    for k in kernels[: (None if show_all else top)]:
        h, m = k["headline"], (k.get("metrics") or {})
        ach = h.get("achieved_occ_pct")
        if ach is None:
            ach = _pick_metric(m, "sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy")
        theo = h.get("theoretical_occ_pct")
        if theo is None:
            theo = _pick_metric(m, "sm__maximum_warps_per_active_cycle_pct", "Theoretical Occupancy")
        regs = h.get("regs_per_thread")
        if regs is None:
            rv = _pick_metric(m, "launch__registers_per_thread", "Registers Per Thread")
            regs = int(rv) if rv is not None else None
        occ_s = f"{float(ach):.1f}/{float(theo):.1f}%" if (ach is not None and theo is not None) else "n/a"
        waves_s = f"{float(h['waves_per_sm']):.2f}" if h.get("waves_per_sm") is not None else "n/a"
        mpct, mrat = h.get("mio_stall_pct"), h.get("mio_stall_ratio")
        if mpct is not None and mrat is not None:
            mio_s = f"{float(mpct):.1f}%({float(mrat):.2f}x)"
        elif mpct is not None:
            mio_s = _fmt_pct(mpct)
        elif mrat is not None:
            mio_s = f"{float(mrat):.2f}x"
        else:
            mio_s = "n/a"
        bc_ld = h.get("shared_bc_ld", 0)
        bc_st = h.get("shared_bc_st")
        bc_s = f"{bc_ld}/{bc_st}" if bc_st is not None else str(bc_ld)
        bc_atom = int(h.get("shared_bc_atom") or 0)
        bc_ldgsts = int(h.get("shared_bc_ldgsts") or 0)
        bc_tot = int(h.get("shared_bc_total") or 0)
        if bc_atom > 0 or bc_ldgsts > 0:
            extra_bc = []
            if bc_atom > 0:
                extra_bc.append(f"atom={bc_atom}")
            if bc_ldgsts > 0:
                extra_bc.append(f"ldgsts={bc_ldgsts}")
            bc_s = f"{bc_s}({','.join(extra_bc)})"
        elif bc_tot > int(bc_ld or 0) + int(bc_st or 0):
            bc_s = f"{bc_s}(tot={bc_tot})"
        print(
            f"  [{k['launch_id']}] {_kname(k['short_name'], show_all, 64)} | {h['duration_us']}us"
            f" SM={_fmt_pct(h.get('sm_pct'))} DRAM={_fmt_pct(h.get('dram_pct'))}"
            f" TC={_fmt_pct(h.get('tensor_pct'))} L2={_fmt_pct(h.get('l2_hit_pct'))}"
            f" occ={occ_s} regs={regs if regs is not None else 'n/a'} waves={waves_s} MIO={mio_s} BC={bc_s}"
        )
        if show_all and h.get("stall_top"):
            st_items = " ".join(f"{s['reason']}={float(s['pct']):.1f}%" for s in h["stall_top"])
            pcs_s = f" | mio_pcsamp={float(h['mio_pcsamp_pct']):.2f}%" if h.get("mio_pcsamp_pct") is not None else ""
            extra_spec = (
                ("issue_active_pct", "issue={:.1f}%"),
                ("xu_pipe_pct", "xu={:.1f}%"),
                ("global_ld_bytes_per_sector", "ld_B/sec={:.1f}/32"),
                ("excessive_global_sectors_pct", "gl_exc={:.1f}%"),
            )
            extra_m = [fmt.format(float(h[key])) for key, fmt in extra_spec if h.get(key) is not None]
            ex_s = f" | {' '.join(extra_m)}" if extra_m else ""
            print(f"      Stalls: {st_items}{pcs_s}{ex_s}")
        rules_sorted = sorted(k.get("ncu_rules") or [], key=lambda r: -(r.get("est_speedup_pct") or 0.0))
        if show_all:
            for d in k["diagnoses"]:
                print(f"      - [{d['severity']}] {d['pattern']}: {d['evidence']} -> {d['fix']}")
            shown_rules = 0
            for r in rules_sorted:
                if shown_rules >= rule_limit:
                    break
                if r.get("est_speedup_pct") is not None:
                    tag = " [LDGSTS-hidden]" if r.get("ldgsts_hidden") else ""
                    note_s = f" | Note: {r['note']}" if r.get("note") else ""
                    print(f"      - [NCU RULE Est.{r['est_speedup_pct']:.1f}%{tag}] {r['rule']}: {r['description']}{note_s}")
                    shown_rules += 1
                elif r.get("description"):
                    print(f"      - [NCU RULE {r.get('type') or 'INF'}] {r['rule']}: {r['description']}")
                    shown_rules += 1
        else:
            d_tags = [f"[{d['severity'][:4]}]{d['pattern']}({str(d.get('evidence') or '')[:42]})" for d in k["diagnoses"]]
            r_tags: list[str] = []
            for r in rules_sorted:
                if len(r_tags) >= rule_limit:
                    break
                if r.get("est_speedup_pct") is not None:
                    tag = "[LDGSTS-hidden]" if r.get("ldgsts_hidden") else ""
                    r_tags.append(f"{r['rule']}({r['est_speedup_pct']:.1f}%{tag})")
                elif r.get("type") in ("OPT", "WRN") and r.get("rule"):
                    r_tags.append(r["rule"])
            parts = ([f"diag: {', '.join(d_tags)}"] if d_tags else []) + ([f"rules: {', '.join(r_tags)}"] if r_tags else [])
            if parts:
                print("      " + " | ".join(parts))
        if k.get("raw_metrics"):
            rm_items = ", ".join(f"{rk}={rv}" for rk, rv in list(k["raw_metrics"].items())[: (50 if show_all else 8)])
            print(f"      raw_metrics: {rm_items}")


def _print_audit_summary(data: dict[str, Any], top: int = 15, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = 10_000 if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    raw_syms = [
        str(w.get("symbol") or "")
        for sec in (
            "binary_spills", "sass_pipe_audit", "imad_wide_hi_warnings",
            "mufu_offload_warnings", "smem_byte_wide_warnings",
            "divergent_ldc_warnings", "half_zero_imma_k32_warnings",
            "atom_discard_warnings", "accidental_fp64_warnings",
            "scalar_ldg_stg_warnings", "scalar_f2i_i2f_warnings",
            "xe_private_mem_warnings", "xe_slm_d16_warnings",
            "xe_xmx_d32x8t_slm_warnings", "xe_store_ugm_wt_uc_warnings",
            "xe_fence_ugm_evict_warnings", "xe_ieee_div_slowpath_warnings",
            "xe_indirect_grf_warnings", "xe_low_rcount_dpas_warnings", "xe_xmx_scalar_slm_warnings",
            "xe_dpas_spill_try_dpasw_warnings",
            "xe_dummy_dpas_bloat_warnings", "xe_asymmetric_wide_a_dpas_warnings",
            "xe_xmx_sfu_clash_warnings",
            "xe_dpas_int_scale_mach_warnings",
            "xe_atomic_cas_warnings", "xe_scalar_ugm_warnings",
            "xe_slm_pow2_cliff_warnings",
            "xe_int32_mul_emul_warnings", "xe_dp4a_without_dpas_warnings",
            "xe_swsb_stall_warnings", "xe_coissue_opportunities",
        )
        for w in (data.get(sec) or [])
        if (not w.get("display_name") or str(w.get("display_name")).startswith("_Z")) and str(w.get("symbol") or "").startswith("_Z")
    ]
    dmap = _demangle_symbols(raw_syms) if raw_syms else {}

    def _w_name(w: dict[str, Any]) -> str:
        dn = str(w.get("display_name") or "").strip()
        if dn and not dn.startswith("_Z"):
            return dn
        sym = str(w.get("symbol") or dn)
        return dmap.get(sym, sym)

    def _filter_w(key: str) -> list[dict[str, Any]]:
        rows = data.get(key) or []
        return [w for w in rows if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]

    if full:
        print(json.dumps(data.get("summary", {}), indent=2, allow_nan=False))
    else:
        print("AUDIT:", json.dumps(data.get("summary", {}), separators=(",", ":"), allow_nan=False))

    spills_f = _filter_w("binary_spills")
    if spills_f:
        print(f"ERROR [SPILL_GATE_FAIL] ({len(spills_f)}):")
        for sp in spills_f[:eff_top]:
            print(f"  {_kname(_w_name(sp), full, 64)} | REG={sp['reg']} STACK={sp['stack']}B LOCAL={sp['local']}B")
    if data.get("source_ban_hits"):
        print(f"ERROR [BANNED_PATTERN_GATE_FAIL] ({len(data['source_ban_hits'])}):")
        for bh in data["source_ban_hits"][: min(eff_top, 15)]:
            print(f"  {bh['file']}:{bh['line']} | {bh['snippet'][:90]}")
    if data.get("sync_findings"):
        sfs = data["sync_findings"]
        print(f"SYNC CHECK FINDINGS ({len(sfs)}):")
        for sf in sfs[: min(eff_top, 15)]:
            print(f"  [{sf.get('severity', '?'):6s}] {sf.get('rule')} {sf.get('function')} | {str(sf.get('message') or '')[:140]}")
    if data.get("faial_cost_findings"):
        fcfs = data["faial_cost_findings"]
        print(f"FAIAL COST FINDINGS ({len(fcfs)}):")
        for fcf in fcfs[: min(eff_top, 15)]:
            print(f"  [{fcf.get('severity', 'HIGH'):6s}] {fcf.get('source_file', '')} | {str(fcf.get('message') or '')[:140]}")
    if data.get("fp_materialization_errors"):
        errs = data["fp_materialization_errors"]
        print(f"ERROR [FP_MATERIALIZATION_GATE_FAIL] ({len(errs)} mutable FP16/FP32 intermediate(s)):")
        seen_fixes: dict[str, str] = {}
        for e in errs[:eff_top]:
            decl_s = f"__shared__ {e['dtype']} {e['buffer']}" if e.get("storage") == "shared" else f"{e['dtype']}* {e['buffer']}"
            print(f"  [{e['error_code']}] {e['file']}:{e['line']} {decl_s}")
            if full:
                print(f"      MATH/BIT FIX -> {e['math_int_fix']}")
            else:
                seen_fixes.setdefault(e["error_code"], e["math_int_fix"])
        for code, fix in seen_fixes.items():
            print(f"  MATH/BIT FIX [{code}] -> {fix}")

    verified_specs: tuple[tuple[str, str, Callable[[dict[str, Any]], str]], ...] = (
        ("verified_ozaki_fp32_boundaries", "Verified OZAKI_FP32_BOUNDARY SMEM tiles",
         lambda b: f"{b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}"),
        ("verified_fp32_boundaries", "Verified FP32_BOUNDARY global buffers",
         lambda b: f"{b['file']}:{b['line']} {b['dtype']}* {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}"),
        ("verified_smem_byte_wide", "Verified SMEM_BYTE_WIDE_OK kernels",
         lambda b: f"{b['file']}:{b['line']} {_w_name(b)} (LDS.8={b['lds_byte_ops']} STS.8={b['sts_byte_ops']}) [reason={b['reason']}] proof={b['proof'][:90]}"),
        ("verified_fp64_math", "Verified FP64_MATH_OK kernels",
         lambda b: f"{b['file']}:{b['line']} {_w_name(b)} (FP64={b['fp64_ops']}) [reason={b['reason']}] proof={b['proof'][:90]}"),
        ("verified_byte_ldg", "Verified BYTE_LDG_OK kernels",
         lambda b: f"{b['file']}:{b['line']} {_w_name(b)} (LDG.8/16={b['ldg_u8_ops']}/{b['ldg_u16_ops']}) [reason={b['reason']}] proof={b['proof'][:90]}"),
    )
    for key, label, fmt_item in verified_specs:
        items = data.get(key) or []
        if not items:
            continue
        if full:
            print(f"{label} ({len(items)}):")
            for b in items[:eff_top]:
                print(f"  {fmt_item(b)}")
        else:
            print(f"{label}: {len(items)} (inspect via --full)")

    if full and data.get("source_smem_fp_scratch"):
        print(f"Small 1D __shared__ float scalar/scale scratch ({len(data['source_smem_fp_scratch'])}):")
        for b in data["source_smem_fp_scratch"][:eff_top]:
            print(f"  {b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']}")
    if full and data.get("source_fp_buffers"):
        print(f"Read-only/Scale FP Buffers ({len(data['source_fp_buffers'])}):")
        for b in data["source_fp_buffers"][:eff_top]:
            print(f"  {b['file']}:{b['line']} {b['buffer']} -> {b['snippet'][:80]}")
    if data.get("dead_global_kernels"):
        dks = data["dead_global_kernels"]
        if full:
            print(f"Dead __global__ Kernels ({len(dks)}):")
            for dk in dks[:eff_top]:
                print(f"  {dk['file']}:{dk['line']} {dk['kernel']}")
        else:
            sample = ", ".join(f"{dk['kernel']}({dk['file']}:{dk['line']})" for dk in dks[:8])
            print(f"Dead __global__ Kernels ({len(dks)}): {sample}{f' +{len(dks) - 8}' if len(dks) > 8 else ''}")
    if data.get("host_polling_loops"):
        hps = data["host_polling_loops"]
        sample = ", ".join(f"{hp['file']}:{hp['line']}" for hp in hps[:8])
        print(f"Host Polling / Sleep Loops ({len(hps)}): {sample}")

    lim = eff_top if full else 5
    iwarns = _filter_w("imad_wide_hi_warnings")
    if iwarns:
        print(f"WARN [IMAD_WIDE_HI_CYCLE_TRADEOFF] ({len(iwarns)} kernel(s); 4.0c vs 1.0c FFMA; wired into manifest):")
        for w in iwarns[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | IMAD.W/H={w['imad_wide_hi_ops']} ({w['imad_wide_hi_cycles']:.0f}c, {w['imad_wide_hi_share_pct']}%) vs FFMA={w['ffma_ops']}")
        _print_more(len(iwarns), lim, full)
        print("  TRADEOFF -> 4.0c IMAD.W/H vs 1.0c FFMA: keep 1D scalar scaling in FFMA unless Δcyc < 0; replace `/3` with `(x*171)>>9`.")

    mwarns = _filter_w("mufu_offload_warnings")
    if mwarns:
        n_high_m = sum(1 for w in mwarns if w.get("severity") == "HIGH")
        sev_hdr = f"HIGH={n_high_m}/{len(mwarns)}" if any("severity" in w for w in mwarns) else f"{len(mwarns)} kernel(s)"
        print(f"WARN [SASS_SFU_MUFU_OFFLOAD] SASS SFU/MUFU Offload Candidates ({sev_hdr}; pass --full for per-kernel advice; wired into manifest):")
        seen_tags: set[str] = set()
        for w in mwarns[:lim]:
            w_sev = "HIGH" if w.get("severity") == "HIGH" else ("MED " if w.get("severity") == "MEDIUM" else "")
            sev_pref = f"[{w_sev}] " if w_sev else ""
            bd_d = w.get("mufu_breakdown") or {}
            f2i = int(w.get("scalar_f2i_i2f_ops") or 0)
            tags = [t for t, ok in (
                ("EX2+RCP->tanh", bd_d.get("EX2", 0) > 0 and bd_d.get("RCP", 0) > 0),
                ("EX2", bd_d.get("EX2", 0) > 0),
                ("RCP", bd_d.get("RCP", 0) > 0),
                ("RSQ", bd_d.get("RSQ", 0) > 0),
                ("VQ_MUFU", f2i > 0),
            ) if ok]
            seen_tags.update(tags)
            bd = ",".join(f"{k}={v}" for k, v in bd_d.items())
            print(f"  {sev_pref}{_kname(_w_name(w), full, 56)} | MUFU={w.get('mufu_ops', 0)}({bd}) {w.get('mufu_share_pct', 0.0)}% | F2I/I2F={f2i}{f' [{chr(44).join(tags)}]' if tags else ''}")
            if full:
                print(f"    -> {w['advice']}")
        if not full:
            _print_more(len(mwarns), lim, full)
            short_fixes = [msg for tag, msg in _MUFU_OFFLOAD_FIXES if tag in seen_tags]
            if short_fixes:
                print("  OFFLOAD -> " + " | ".join(short_fixes))

    bwarns = _filter_w("smem_byte_wide_warnings")
    if bwarns:
        if data.get("kind") == "xe_audit":
            print(f"WARN [XE_SLM_BYTE_WIDE] Byte-wide Xe SLM load.slm.d8/store.slm.d8 ({len(bwarns)} kernel(s); 536 vs 2,530 GB/s uint4 = 4.72x slower):")
            for w in bwarns[:lim]:
                print(f"  {_kname(_w_name(w), full, 56)} | SLM.d8={w['lds_byte_ops']}")
            _print_more(len(bwarns), lim, full)
            print("  FIX -> Pack uchar/int8 SLM accesses into uint/uint4 (16B) vector SLM loads/stores (2,530 GB/s on Xe1).")
        else:
            print(f"WARN [SMEM_BYTE_WIDE_ACCESS] Byte-wide SMEM LDS.S8/U8/STS.U8 ({len(bwarns)} kernel(s); 4x lower BW + bank conflicts; BAN-11):")
            for w in bwarns[:lim]:
                err_s = f" [ANNOTATION REJECTED: {w['annotation_error']}]" if w.get("annotation_error") else ""
                print(f"  {_kname(_w_name(w), full, 56)} | LDS.8={w['lds_byte_ops']} STS.8={w['sts_byte_ops']}{err_s}")
            _print_more(len(bwarns), lim, full)
            print("  FIX -> Pack 4x int8 into uint32_t (LDS.32 + PRMT/dp4a) or 16x int8 into uint4/LDSM.x4 (LDS.128) with XOR swizzle or +4B/+16B pad (or annotate proven regressions/cold repacks with `// SMEM_BYTE_WIDE_OK(reason=..., proof=<numeric >=20 chars>)`).")

    lwarns = _filter_w("divergent_ldc_warnings")
    if lwarns:
        print(f"WARN [DIVERGENT_LDC] Divergent constant-cache LDC c[bank][R*] ({len(lwarns)} kernel(s); 5.7x-11.0x slower on sm_89):")
        for w in lwarns[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | LDC[R*]={w['divergent_ldc_ops']}")
        _print_more(len(lwarns), lim, full)
        print("  FIX -> Replace <=16-entry __constant__ LUT with 4-word `table16` __byte_perm register LUT (0 LDC/SMEM) or 64..256-entry LUT with __shared__ int32_t lut[256].")

    hzwarns = _filter_w("half_zero_imma_k32_warnings")
    if hzwarns:
        print(f"WARN [HALF_ZERO_IMMA_K32] Half-zeroed IMMA.16832 ({len(hzwarns)} kernel(s); wastes 2.30x TC cycles vs m16n8k16):")
        for w in hzwarns[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | half_zero_K32={w['half_zero_imma_k32_ops']}")
        _print_more(len(hzwarns), lim, full)
        print("  FIX -> Replace half-zeroed mma.m16n8k32 with native mma.sync.aligned.m16n8k16 (2.30x faster, -8 regs).")

    adwarns = _filter_w("atom_discard_warnings")
    if adwarns:
        print(f"WARN [ATOM_DISCARD_RED] Global atomic with discarded dst ({len(adwarns)} kernel(s); use RED.E.*):")
        for w in adwarns[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | ATOMG_discard={w['atom_discard_ops']}")
        _print_more(len(adwarns), lim, full)
        print("  FIX -> Emit fire-and-forget `RED.E.*` (or drop unused return value).")

    f64warns = _filter_w("accidental_fp64_warnings")
    if f64warns:
        print(f"WARN [ACCIDENTAL_FP64] FP64 instructions in kernel ({len(f64warns)} kernel(s); 1:64 rate on consumer GPUs):")
        for w in f64warns[:lim]:
            err_s = f" [ANNOTATION REJECTED: {w['annotation_error']}]" if w.get("annotation_error") else ""
            print(f"  {_kname(_w_name(w), full, 56)} | FP64={w['fp64_ops']}{err_s}")
        _print_more(len(f64warns), lim, full)
        print("  FIX -> Suffix float literals with `f` (or annotate intentional Horner RoPE with `// FP64_MATH_OK(reason=..., proof=<numeric >=20 chars>)`).")

    slwarns = _filter_w("scalar_ldg_stg_warnings")
    if slwarns:
        print(f"WARN [SCALAR_LDG_STG_BYTE] Global byte/half load/store storm ({len(slwarns)} kernel(s); BAN-03):")
        for w in slwarns[:lim]:
            err_s = f" [ANNOTATION REJECTED: {w['annotation_error']}]" if w.get("annotation_error") else ""
            print(f"  {_kname(_w_name(w), full, 56)} | LDG.8/16={w['ldg_u8_ops']}/{w['ldg_u16_ops']} STG.8/16={w['stg_u8_ops']}/{w['stg_u16_ops']}{err_s}")
        _print_more(len(slwarns), lim, full)
        print("  FIX -> Align strides to 16B (`LDG/STG.128`) or load `uint32_t` + `__funnelshift_r`/`__byte_perm` (or `// BYTE_LDG_OK(...)`).")

    f2iwarns = _filter_w("scalar_f2i_i2f_warnings")
    if f2iwarns:
        print(f"WARN [SCALAR_F2I_I2F] Standalone scalar F2I/I2F/F2F density ({len(f2iwarns)} kernel(s); 8.0c on VQ_MUFU):")
        for w in f2iwarns[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | F2I/I2F={w['scalar_f2i_i2f_ops']} ({w['scalar_f2i_i2f_share_pct']}% arith)")
        _print_more(len(f2iwarns), lim, full)
        print("  FIX -> Use `cvt.pack.sat.s8.s32.b32` (2x F2IP.S8), `I2FP`, or magic-bias `0x4B400000` (12582912.0f).")

    nhits = _filter_w("compiler_name_heuristic_hits")
    if nhits:
        print(f"WARN [COMPILER_NAME_HEURISTIC] Kernel name triggers undocumented compiler heuristic ({len(nhits)} kernel(s)):")
        for w in nhits[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | heuristic={w['heuristic']} mma_ops={w.get('mma_ops', 0)}")
        _print_more(len(nhits), lim, full)
        print("  FIX -> Replace symbol-name hack with guarded `#pragma nv_mma_throughput` (CUDA 13.x+) + clock-locked `ablate`.")

    mtopps = _filter_w("mma_throughput_opportunities")
    if mtopps:
        print(f"INFO [MMA_THROUGHPUT_PRAGMA] Tensor Core kernels without `#pragma nv_mma_throughput` ({len(mtopps)} kernel(s); advisory):")
        for w in mtopps[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | mma_ops={w['mma_ops']} imad_ptr={w.get('imad_ptr_ops', 0)}")
        _print_more(len(mtopps), lim, full)
        print("  TRY -> A/B-test guarded `#pragma nv_mma_throughput` (CUDA 13.x+) with `ptxas-matrix` (0B spill, same occ) + `ablate`, or tag `// MMA_THROUGHPUT_CHECKED(...)`.")

    occwarns = _filter_w("occupancy_warnings")
    if occwarns:
        print(f"INFO [OCCUPANCY] Static 4-SMSP occupancy diagnostics ({len(occwarns)} kernel(s); advisory — class-dependent, verify via ncu+ablate):")
        for w in occwarns[:lim]:
            print(
                f"  {_kname(_w_name(w), full, 52)} | {w.get('kind')} {w.get('arch')} "
                f"reg={w.get('reg')} smem={w.get('shared')}B {w.get('block_threads')}t({w.get('threads_source')}) "
                f"cta={w.get('ctas_per_sm')} (reg={w.get('ctas_by_regs')}/smem={w.get('ctas_by_smem')}) occ={w.get('occupancy_pct')}%"
            )
        _print_more(len(occwarns), lim, full)
        print("  GUIDE -> Read KB `occupancy-targets-by-kernel-class-same-tile-reg-cap-vs-tile-shrink`: 33.3% (2 CTA/SM) is normal on large-M TC GEMM; tighten regs at SAME tile only, never halve BN or add `unroll 1` without `ablate`.")

    xe_b2d = _filter_w("xe_dg2_block2d_errors")
    if xe_b2d:
        print(f"FAIL [XE_DG2_BLOCK2D_HANG] Unsupported load_block2d/store_block2d.ugm on Alchemist DG2 ({len(xe_b2d)} kernel(s); hangs CCS0!):")
        for w in xe_b2d[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | block2d_ops={w['block2d_ops']} SIMD={w.get('simd')}")
        _print_more(len(xe_b2d), lim, full)
        print("  FIX -> Replace ESIMD lsc_load_2d with 1D lsc_block_load on DG2, or pass --no-alchemist when auditing Xe2/Xe3 (bmg-g21/lnl-m/ptl-h) binaries.")

    xe_priv = _filter_w("xe_private_mem_warnings")
    if xe_priv:
        print(f"WARN [XE_PRIVATE_MEM] Per-thread scratch/private memory (.ze_info private_size > 0; {len(xe_priv)} kernel(s)):")
        for w in xe_priv[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | PRIV={w['private_mem_bytes']}B/thr SPILL={w.get('spill_mem_bytes', 0)}B GRF={w.get('grf')} SIMD={w.get('simd')}")
        _print_more(len(xe_priv), lim, full)
        print("  FIX -> Eliminate indexed private/stack arrays; move to SLM (uint/uint4) or subgroup registers.")

    xe_d16 = _filter_w("xe_slm_d16_warnings")
    if xe_d16:
        print(f"WARN [XE_SLM_NARROW_D16] Narrow 16-bit SLM load/store.d16 ({len(xe_d16)} kernel(s)):")
        for w in xe_d16[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | SLM.d16={w['slm_d16_ops']}")
        _print_more(len(xe_d16), lim, full)
        print("  FIX -> Pack local_accessor<half,1> into uint/uint4 vector SLM loads/stores (2,530 GB/s on Xe1).")

    xe_d32x8t = _filter_w("xe_xmx_d32x8t_slm_warnings")
    if xe_d32x8t:
        print(f"WARN [XE_XMX_D32X8T_SLM] Narrow XMX load.slm.d32x8t ({len(xe_d32x8t)} kernel(s); non-VNNI B-tile):")
        for w in xe_d32x8t[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | load.slm.d32x8t={w['xmx_slm_d32x8t_ops']}")
        _print_more(len(xe_d32x8t), lim, full)
        print("  FIX -> Replace BN_LD=65 stride padding with VNNI-tile [sub][n_blk][p][n_loc] (load.slm.d32x32t, +14.3%).")

    xe_wt_uc = _filter_w("xe_store_ugm_wt_uc_warnings")
    if xe_wt_uc:
        print(f"WARN [XE_STORE_UGM_WT_UC] Uncached/write-through LSC store ({len(xe_wt_uc)} kernel(s); 3.3x slower):")
        for w in xe_wt_uc[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | store.ugm.{{wt,uc}}.uc={w['store_ugm_wt_uc_ops']}")
        _print_more(len(xe_wt_uc), lim, full)
        print("  FIX -> Switch streaming stores to wb.wb (236 GB/s), st.wb (232 GB/s), or st.uc (192 GB/s).")

    xe_fevict = _filter_w("xe_fence_ugm_evict_warnings")
    if xe_fevict:
        print(f"WARN [XE_FENCE_UGM_EVICT] Global cache flush fence.ugm.{{evict,invalidate}} ({len(xe_fevict)} kernel(s)):")
        for w in xe_fevict[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | fence.ugm.{{evict,inv}}={w['fence_ugm_evict_ops']}")
        _print_more(len(xe_fevict), lim, full)
        print("  FIX -> Remove global cache evict/invalidate fences from hot loops (~45 us/launch on Xe1).")

    xe_idiv = _filter_w("xe_ieee_div_slowpath_warnings")
    if xe_idiv:
        print(f"WARN [XE_IEEE_DIV_SLOWPATH] IGC 24-op IEEE FP32 division slowpath (0x64000000:ud + math.inv; {len(xe_idiv)} kernel(s), 2.48x slower):")
        for w in xe_idiv[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | ieee_div={w['ieee_div_slowpath_ops']}")
        _print_more(len(xe_idiv), lim, full)
        print("  FIX -> Replace hot `/` with native_divide(a, b) or -cl-fast-relaxed-math (note: -cl-denorms-are-zero gives 1.000x).")

    xe_igrf = _filter_w("xe_indirect_grf_warnings")
    if xe_igrf:
        print(f"WARN [XE_INDIRECT_GRF_ARRAY] IGC indirect GRF array indexing r[a0.*] ({len(xe_igrf)} kernel(s); 5.9-7.2x slower with 0 B spill):")
        for w in xe_igrf[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | r[a0.*]={w['indirect_grf_ops']}")
        _print_more(len(xe_igrf), lim, full)
        print("  FIX -> Apply full #pragma unroll (not partial unroll(4)) so IGC scalar-replaces private acc[] arrays into direct GRFs.")

    xe_lrd = _filter_w("xe_low_rcount_dpas_warnings")
    if xe_lrd:
        print(f"WARN [XE_LOW_RCOUNT_DPAS] Low repeat-count XMX dpas.8x1/8x2 ({len(xe_lrd)} kernel(s)):")
        for w in xe_lrd[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | dpas.8x1/2={w['dpas_low_rcount_ops']}")
        _print_more(len(xe_lrd), lim, full)
        print("  FIX -> Pack 8 rows into dpas.8x8 / dpasw.8x8 (avoids systolic startup waste and IGC 26.44 Atomic-chain hangs).")

    xe_xslm = _filter_w("xe_xmx_scalar_slm_warnings")
    if xe_xslm:
        print(f"WARN [XE_XMX_SCALAR_SLM] XMX kernel with >=8 scalar load.slm.d32 ({len(xe_xslm)} kernel(s)):")
        for w in xe_xslm[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | load.slm.d32={w['xmx_scalar_slm_d32_ops']}")
        _print_more(len(xe_xslm), lim, full)
        print("  FIX -> Use cl_intel_subgroup_local_block_io (intel_sub_group_block_read4/8 -> load.slm.d32x32t) for 4-5.3x fewer SLM sends.")

    xe_dpw = _filter_w("xe_dpas_spill_try_dpasw_warnings")
    if xe_dpw:
        print(f"WARN [XE_DPAS_SPILL_TRY_DPASW] 128-GRF XMX dpas kernel spills without dpasw ({len(xe_dpw)} kernel(s)):")
        for w in xe_dpw[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | spill={w['spill_bytes']}B dpas={w['dpas_ops']} GRF={w['grf']}")
        _print_more(len(xe_dpw), lim, full)
        print("  FIX -> Switch A-tile loads to split_matrix_mad (dpasw) to halve A-tile GRFs (0 B spill, +10.8% on 4x2 tiles) and keep 8 threads/EU + free <=8-FMA co-issue instead of 256-GRF.")

    xe_dum = _filter_w("xe_dummy_dpas_bloat_warnings")
    if xe_dum:
        print(f"WARN [XE_DUMMY_DPAS_BLOAT] Xe1 IGC phantom `dpas.8x8 rX null rX rX` bloat ({len(xe_dum)} kernel(s); -17..21% XMX throughput):")
        for w in xe_dum[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | dummy_null={w['dpas_dummy_null_src_ops']}/{w['dpas_ops']}")
        _print_more(len(xe_dum), lim, full)
        print("  FIX -> Transpose asymmetric ops to narrow-A (i4_i8/i2_i8/i2_i4) or use 2x2 distinct-(A,B) tiles instead of 1x4 chains.")

    xe_asym = _filter_w("xe_asymmetric_wide_a_dpas_warnings")
    if xe_asym:
        print(f"WARN [XE_ASYMMETRIC_WIDE_A_DPAS] Xe1 SIMD8 asymmetric dpas with bits(A) > bits(B) ({len(xe_asym)} kernel(s)):")
        for w in xe_asym[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | wide_a_ops={w['dpas_asymmetric_wide_a_ops']} SIMD={w.get('simd')}")
        _print_more(len(xe_asym), lim, full)
        print("  FIX -> Compute C^T = B^T x A^T with narrower quantized weights in A (i4_i8/i2_i8/i2_i4 -> +15..26% and 0 B spill on 4x2 tiles).")

    xe_xsfu = _filter_w("xe_xmx_sfu_clash_warnings")
    if xe_xsfu:
        print(f"WARN [XE_XMX_SFU_COISSUE_CLASH] Xe1 XMX kernel interleaves >=4 math.* SFU ops with >=8 dpas ({len(xe_xsfu)} kernel(s); +32..45% slowdown):")
        for w in xe_xsfu[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | math_sfu={w['math_sfu_ops']} dpas={w['dpas_ops']}")
        _print_more(len(xe_xsfu), lim, full)
        print("  FIX -> Replace in-loop math.* transcendentals with FP32 mad polynomials (<=8 FMA/dpasw = 1.001x free in 128-GRF) or native bfe/TMU.")

    xe_dmach = _filter_w("xe_dpas_int_scale_mach_warnings")
    if xe_dmach:
        print(f"WARN [XE_DPAS_INT_SCALE_MACH] Xe1 XMX kernel emits >=8 emulated 32x32 mach ops alongside dpas ({len(xe_dmach)} kernel(s); 5.35-10.64x slowdown):")
        for w in xe_dmach[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | mach={w['mach_ops']} dpas={w['dpas_ops']}")
        _print_more(len(xe_dmach), lim, full)
        print("  FIX -> Never fold int16 scales via c*(int)sc or mad24() inside Xe1 dpas/dpasw loops; accumulate in FP32 via convert_float8(c) * sc (254.6 TOPS).")

    xe_icas = _filter_w("xe_atomic_cas_warnings")
    if xe_icas:
        print(f"WARN [XE_ATOMIC_CAS_LOOP] Software CAS atomic loop atomic_icas.{{ugm,slm}} ({len(xe_icas)} kernel(s); 4.1-297x slower):")
        for w in xe_icas[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | icas.ugm={w.get('atomic_icas_ugm_ops', 0)} icas.slm={w.get('atomic_icas_slm_ops', 0)}")
        _print_more(len(xe_icas), lim, full)
        print("  FIX -> Use hardware non-FTZ atomic_fetch_add(float) on global, and replace SLM FP32 atomics with sub_group_reduce_add.")

    xe_sugm = _filter_w("xe_scalar_ugm_warnings")
    if xe_sugm:
        print(f"WARN [XE_SCALAR_UGM_BYTE_D16] Byte/16-bit global LSC load/store ({len(xe_sugm)} kernel(s); 3.1-11.3x slower):")
        for w in xe_sugm[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | ugm.d8/d16={w['scalar_ugm_byte_d16_ops']}")
        _print_more(len(xe_sugm), lim, full)
        print("  FIX -> Pack global reads/writes into 16 B-aligned uint4/uint2 (load/store.ugm.d32x4).")

    xe_scliff = _filter_w("xe_slm_pow2_cliff_warnings")
    if xe_scliff:
        print(f"WARN [XE_SLM_POW2_CLIFF] DG2 power-of-2 SLM rounding cliff ({len(xe_scliff)} kernel(s); 1.56-1.93x occupancy drop):")
        for w in xe_scliff[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | slm={w['slm_bytes']}B -> hw_tier={w['slm_pow2_rounded']}B")
        _print_more(len(xe_scliff), lim, full)
        print("  FIX -> Trim SLM <= 8/16/32 KiB (even +4 B doubles HW allocation) or widen WGS to 256-512.")

    xe_dp4a = _filter_w("xe_dp4a_without_dpas_warnings")
    if xe_dp4a:
        print(f"WARN [XE_DP4A_TRAP] XVE dp4a without XMX dpas ({len(xe_dp4a)} kernel(s); 5.7-17.5 vs 174-349 TOPS XMX):")
        for w in xe_dp4a[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | dp4a={w['dp4a_ops']} SIMD={w.get('simd')}")
        _print_more(len(xe_dp4a), lim, full)
        print("  FIX -> Route M>=8 GEMM through XMX dpas/dpasw (sycl/ext/intel/esimd/xmx/dpas.hpp); use half2/short2 for M=1 GEMV.")

    xe_mach = _filter_w("xe_int32_mul_emul_warnings")
    if xe_mach:
        print(f"WARN [XE_INT32_MUL_EMUL] Emulated 32x32 INT32 mul via mach ({len(xe_mach)} kernel(s); 4.88 vs 23.51 TOPS INT16):")
        for w in xe_mach[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | mach={w['mach_ops']}")
        _print_more(len(xe_mach), lim, full)
        print("  FIX -> Use 16-bit indices, shifts, or FP32 FMA magic-bias instead of 32x32 int32 multiply/mod.")

    xe_swsb = _filter_w("xe_swsb_stall_warnings")
    if xe_swsb:
        print(f"WARN [XE_SWSB_STALL] High SWSB sync.nop / sync.allrd|allwr density ({len(xe_swsb)} kernel(s)):")
        for w in xe_swsb[:lim]:
            print(f"  {_kname(_w_name(w), full, 56)} | sync.nop={w['swsb_sync_nops']} ({round(100.0 * w.get('swsb_sync_ratio', 0.0), 1)}%) sync.all={w.get('swsb_sync_all', 0)}")
        _print_more(len(xe_swsb), lim, full)
        print("  FIX -> Interleave independent accumulators, reduce fence/barrier drains, or co-issue FPU mad with XMX dpas.")

    xe_traps = data.get("xe_source_traps") or []
    if xe_traps:
        print(f"WARN [XE_SOURCE_TRAP] Intel Xe driver/compiler source trap ({len(xe_traps)} site(s)):")
        for w in xe_traps[:lim]:
            print(f"  [{w.get('code')}] {w.get('file')}:{w.get('line')} | {str(w.get('snippet') or '')[:90]}")
        _print_more(len(xe_traps), lim, full)

    xe_usm = data.get("xe_usm_shared_warnings") or []
    if xe_usm:
        print(f"WARN [XE_USM_SHARED] USM malloc_shared page-fault migration risk ({len(xe_usm)} site(s)):")
        for w in xe_usm[:lim]:
            print(f"  {w.get('file')}:{w.get('line')} | {str(w.get('snippet') or '')[:90]}")
        _print_more(len(xe_usm), lim, full)

    _print_kb_guidance(data, full=full)

    if full:
        pipe_rows = _filter_w("sass_pipe_audit")
        if pipe_rows:
            print(f"\nSASS Pipe-Cycle Breakdown (top {eff_top}):")
            for r in pipe_rows[:eff_top]:
                print(
                    f"  {_w_name(r)} | est_cyc={r['est_pipe_cycles']:.0f} "
                    f"FFMA={r['ffma_ops']} INT32={r['int32_ops']} IMAD.W/H={r['imad_wide_hi_ops']}({r['imad_wide_hi_share_pct']}%) "
                    f"I2F/F2I={r['conv_ops']} MUFU={r['mufu_ops']} TC_INT={r['tc_int_ops']} BAR={r['bar_sync_ops']}"
                )


def _print_manifest(m: dict[str, Any], top: int | None = None, severities: set[str] | None = None, category_substr: str | None = None, full: bool = False) -> None:
    print(f"Manifest SHA-256: {m['manifest_sha256']} | Findings: {m['finding_count']} (grouped={m.get('grouped', False)})")
    rows = m["findings"]
    if severities:
        rows = [f for f in rows if f["severity"] in severities]
    if category_substr:
        cl = category_substr.lower()
        rows = [f for f in rows if cl in f["category"].lower() or cl in f["title"].lower()]
    if top is not None and not full:
        rows = rows[:top]
    for f in rows:
        imp = f"{f['impact_ms']:7.2f}ms" if f["impact_ms"] > 0 else "  static "
        rec = f.get("recommended_recipes") or {}
        if full:
            rec_tag = (f" | TRY: {', '.join(rec['try'][:2])}" if rec.get("try") else "") + (f" | AVOID: {rec['avoid'][0]}" if rec.get("avoid") else "")
            title = f["title"]
        else:
            rec_tag = (f" | TRY:{rec['try'][0]}" if rec.get("try") else "") + (f" | AVOID:{rec['avoid'][0]}" if rec.get("avoid") else "")
            title = str(f["title"])
            if len(title) > 95:
                title = title[:92] + "..."
        print(f"  {f['id']} [{f['severity']:4s}] {imp} | {f['category']:20s} | {title}{rec_tag}")


def _print_recipes(rows: list[dict[str, Any]], total: int, full: bool = False) -> None:
    print(f"Matched {len(rows)} recipe(s) (corpus={total}):")
    for r in rows:
        sc = f" score={r['bm25_score']}" if "bm25_score" in r else ""
        dom = f" [{r['domain']}]" if r.get("domain") else ""
        print(f"  [{r['verdict']:11s}] [{r['backend']:10s}]{dom} {r['op']:26s} | {r['bottleneck']:24s} | {r['id']}{sc}")
        desc = str(r.get("snippet") or r["hook"])
        print(f"      -> {desc if full else desc[:165]}")


def _print_headroom(h: dict[str, Any], full: bool = False) -> None:
    if h.get("mode") == "ncu_only":
        lo = h.get("local_optimum_kernels") or []
        print(f"Per-Kernel Roofline Headroom (ncu-only, no --nsys timeline) | Verdict: {h.get('verdict', 'n/a')}")
        print(
            f"  Attainable={h.get('attainable_pct')}% | NCU-Cov={h.get('ncu_coverage_pct')}% | "
            f"LowCeilingAlert={h.get('false_saturation_alert')} | Kernels={len(h.get('per_kernel_roofline') or [])}"
        )
        if lo:
            print(f"  Below-50% Ceiling: {', '.join(str(x) for x in (lo if full else lo[:6]))}")
        if h.get("note"):
            print(f"  Note: {h['note']}")
    else:
        print(f"4-Bucket Headroom Ledger ({h.get('unit', 'ms')}, rounds={h.get('rounds')}) | Verdict: {h.get('verdict', 'n/a')}")
        unattr_ms = float(h.get("unattributed_ms") or 0.0)
        print(
            f"  Ref={h.get('reference_ms')} ms = PhysicalFloor({h.get('physical_floor_ms')} ms) + "
            f"KernelExcess({h.get('kernel_excess_ms')} ms) + Idle({h.get('idle_overhead_ms')} ms) + "
            f"Unattributed({unattr_ms:+.3f} ms / {h.get('unattributed_pct')}%)"
        )
        print(
            f"  GPU-Busy={h.get('gpu_busy_pct')}% | Attainable={h.get('attainable_pct')}% | "
            f"NCU-DRAM={h.get('weighted_ncu_dram_pct')}% | NCU-TC={h.get('weighted_ncu_tc_pct')}% | "
            f"NCU-Cov={h.get('ncu_coverage_pct')}% | FalseSaturation={h.get('false_saturation_alert')} | FloorSource={h.get('floor_source')}"
        )
    if full and h.get("per_kernel_roofline"):
        print("  Per-Kernel Roofline:")
        for rk in h["per_kernel_roofline"]:
            print(
                f"    {rk.get('kernel')} | {rk.get('duration_us')}us "
                f"DRAM={_fmt_pct(rk.get('dram_pct'))} TC={_fmt_pct(rk.get('tensor_pct'))} "
                f"SM={_fmt_pct(rk.get('sm_pct'))} peak={_fmt_pct(rk.get('attainable_pct') if rk.get('attainable_pct') is not None else rk.get('peak_util_pct'))}"
            )
    for w in h.get("warnings", []):
        print(f"  [WARN] {w}")


def _print_advice(rep: dict[str, Any], full: bool = False) -> None:
    mode_tag = "full" if full else "compact; pass --full for per-finding breakdown"
    print(
        f"Advisory Decision: {rep['decision']} | Backend: {rep['backend']} | "
        f"Framework: {rep.get('framework', 'auto')} | Findings: {rep['finding_count']} ({mode_tag})"
    )
    print(f"Reason: {rep['decision_reason']}")
    if rep.get("headroom"):
        _print_headroom(rep["headroom"], full=full)
    if rep.get("top_action_plan"):
        print("\nTop Action Plan:")
        for idx, act in enumerate(rep["top_action_plan"][: (8 if full else 5)], 1):
            imp = f"{act['combined_impact_ms']:6.2f}ms" if act["combined_impact_ms"] > 0 else " static "
            lw = f" [{act['ledger_warning']}]" if act.get("ledger_warning") else ""
            print(f"  {idx}. [T{act['best_tier']} {act['verdict']:4s}] {imp} ({','.join(act['findings'][:4])}) {act['id']} — {act['hook'][: (165 if full else 95)]}{lw}")
    if rep.get("ledger_warnings"):
        print("\nPrior Hypothesis Ledger Warnings (do NOT repeat without meeting revisit_when):")
        for lw in rep["ledger_warnings"][: (20 if full else 5)]:
            print(f"  [!] {lw['code']} {lw['hypothesis_id']}: {lw['summary']} | revisit_when: {lw['revisit_when']}")
    if rep.get("top_anti_traps"):
        print("\nTop ANTI Traps:")
        for a in rep["top_anti_traps"][: (8 if full else 5)]:
            print(f"  ! ({','.join(a['findings'][:4])}) {a['id']} — {a['hook'][: (155 if full else 95)]}")
    if rep.get("hot_op_checklists"):
        print("\nHot-Op Architectural KB Checklists (mandatory WIN + ANTI per hot op):")
        for chk in rep["hot_op_checklists"]:
            w_ids = ", ".join(r["id"] for r in chk.get("win_recipes", []))
            a_ids = ", ".join(r["id"] for r in chk.get("anti_recipes", []))
            print(f"  [{chk['op']:16s}] {chk['total_impact_ms']:7.2f}ms ({','.join(chk.get('findings', [])[:3])}) | WIN: {w_ids} | ANTI: {a_ids}")
    if full:
        print(f"\nPer-Finding Breakdown ({len(rep['recommendations'])}/{rep['finding_count']}):")
        for item in rep["recommendations"]:
            imp = f"{item['impact_ms']:7.2f} ms" if item["impact_ms"] > 0 else "  static  "
            t_ids = ", ".join(r["id"] for r in item["try_recipes"]) or "-"
            a_ids = ", ".join(a["id"] for a in item["anti_warnings"]) or "-"
            print(f"  [T{item['tier']} {item['severity']:6s}] {item['id']} {imp} | {item['category']} | {item['title']}")
            print(f"      TRY: {t_ids} | AVOID: {a_ids}")
        if rep.get("method_guardrails"):
            print("\nMandatory Method Guardrails:")
            for g in rep["method_guardrails"]:
                print(f"  * [{g['verdict']:4s}] {g['id']}: {g['hook'][:150]}")
    if rep.get("top_action_plan"):
        print(f"\nRead full recipes: python3 gpu_diag.py recipes --read {' '.join(a['id'] for a in rep['top_action_plan'][:3])}")


def _print_ptxas_matrix(data: dict[str, Any], full: bool = False, kernel_regex: str | None = None) -> None:
    kpat = re.compile(kernel_regex) if kernel_regex else None
    rows = [r for r in (data.get("rows") or []) if (not kpat or kpat.search(str(r.get("kernel", ""))) or kpat.search(str(r.get("kernel_mangled", ""))))]
    failures = [_demangle_inline_text(str(f)) for f in (data.get("failures") or [])]
    if kpat:
        failures = [f for f in failures if kpat.search(f)]
    status = "PASS" if data.get("passed") else f"FAIL ({len(failures)} failure(s))"

    def _fmt_row(r: dict[str, Any]) -> str:
        kn = _kname(_demangle_inline_text(str(r["kernel"])), full, 48)
        viol = f" [FAIL: {','.join(r['violations'])}]" if r.get("violations") else ""
        adv_warns = list(r.get("sync_warnings") or []) + list(r.get("occ_warnings") or []) + list(r.get("icache_warnings") or [])
        swarn = f" [WARN: {','.join(adv_warns)}]" if (adv_warns and not r.get("violations")) else ""
        bar_s = f" bar={r['barriers']}" if r.get("barriers") is not None else ""
        ni_n = int(r.get("noinline_allowed_calls") or 0)
        ni_s = f" noinline={ni_n}" if ni_n > 0 else ""
        return (
            f"  {r['arch']:7s} | reg={r['regs']:3d} stk={r['stack_bytes']:3d}B spl={r['spill_stores']}/{r['spill_loads']} "
            f"stl/ldl={r['stl']}/{r['ldl']} smem={r['static_smem_bytes']:6d}B{bar_s}{ni_s} "
            f"cta={r.get('ctas_per_sm', 0):2d} ({r.get('occupancy_pct', 0):4.1f}%) | {kn}{viol}{swarn}"
        )

    if full or len(rows) <= 8:
        print(f"PTXAS Cross-Rung Matrix: {data.get('source')} | {status} | {data.get('row_count', len(rows))} row(s)")
        for r in rows:
            print(_fmt_row(r))
        for fl in failures[: (200 if full else 10)]:
            print(f"  [FAIL] {fl}")
        _print_kb_guidance(data, full=full)
        return

    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arch.setdefault(str(r.get("arch", "?")), []).append(r)
    print(
        f"PTXAS Cross-Rung Matrix: {data.get('source')} | {status} | "
        f"{data.get('row_count', len(rows))} row(s) across {len(by_arch)} arch(s) (compact; pass --full for all rows)"
    )
    for arch, arows in by_arch.items():
        print(
            f"  {arch:7s} | kernels={len(arows):3d} | max_reg={max(int(r.get('regs', 0)) for r in arows):3d} | "
            f"max_stk={max(int(r.get('stack_bytes', 0)) for r in arows):3d}B | "
            f"spl={sum(int(r.get('spill_stores', 0)) for r in arows)}/{sum(int(r.get('spill_loads', 0)) for r in arows)} | "
            f"max_smem={max(int(r.get('static_smem_bytes', 0)) for r in arows):6d}B | "
            f"min_occ={min(float(r.get('occupancy_pct', 0.0)) for r in arows):4.1f}% | "
            f"fails={sum(1 for r in arows if r.get('violations'))}"
        )
    failing_rows = [r for r in rows if r.get("violations")]
    if failing_rows:
        def _viol_prio(r: dict[str, Any]) -> int:
            vs = ",".join(str(v) for v in (r.get("violations") or []))
            if "COMPILE_FAILED" in vs:
                return 0
            return 1 if any(k in vs for k in ("STACK(", "SPILL(", "SASS_SPILL", "SHFL_TRAMPOLINE_SPILL")) else 2

        ordered = sorted(failing_rows, key=lambda r: (_viol_prio(r), str(r.get("arch", ""))))
        picked: list[dict[str, Any]] = []
        picked_ids: set[int] = set()
        seen_archs: set[str] = set()

        def _take(pred: Callable[[dict[str, Any]], bool]) -> None:
            for r in ordered:
                if len(picked) >= 12:
                    break
                if id(r) not in picked_ids and pred(r):
                    picked.append(r)
                    picked_ids.add(id(r))
                    seen_archs.add(str(r.get("arch", "")))

        _take(lambda r: _viol_prio(r) <= 1)
        _take(lambda r: str(r.get("arch", "")) not in seen_archs)
        _take(lambda _r: True)
        for r in picked:
            print(_fmt_row(r))
        _print_more(len(failing_rows), len(picked), False, "more failing row(s); pass --full or inspect JSON")
        for fl in [fl for fl in failures if "COMPILE_FAILED" in str(fl)][:6]:
            print(f"  [FAIL] {fl}")
    else:
        for fl in failures[:10]:
            print(f"  [FAIL] {fl}")
    _print_kb_guidance(data, full=full)


def _print_faial(data: dict[str, Any], full: bool = False) -> None:
    cw_list = data.get("cost_warnings") or []
    status = f"FAIL ({len(data.get('failures') or [])} failure(s))" if not data.get("passed") else (f"WARN ({len(cw_list)} cost warning(s))" if cw_list else "PASS")
    meta, dk = (data.get("ast_meta") or {}), (data.get("docker") or {})
    fold_s = f" | folded={meta.get('folded_constants', 0)}" if data.get("fold_constexpr") else ""
    dk_s = f" | docker={dk.get('reuse_mode')}{'(reused)' if dk.get('container_reused') else ''}" if dk else ""
    print(f"Faial ({data.get('mode')}): {data.get('source')} | {status} | kernels={len(data.get('kernels_analyzed') or [])}{fold_s}{dk_s}")
    drf = data.get("drf")
    if drf:
        print(f"  DRF: {drf['verdict']} ({drf['elapsed_ms']}ms, rc={drf['exit_code']}, kernels={len(drf.get('kernels') or [])})")
    sync_d = data.get("sync")
    if sync_d:
        print(f"  SYNC: {sync_d['verdict']} ({sync_d['elapsed_ms']}ms, rc={sync_d['exit_code']}, kernels={len(sync_d.get('kernels') or [])})")
    for m, cr in (data.get("cost") or {}).items():
        sym_n, max_v = int(cr.get("symbolic_nonzero_count") or 0), cr.get("max_numeric_cost")
        cost_disp = f"max={max_v}+symbolic({sym_n})" if (sym_n > 0 and max_v is not None) else (f"symbolic({sym_n})" if sym_n > 0 else f"max={max_v}")
        print(f"  COST[{m}]: {cr['verdict']} ({cost_disp}, {cr['elapsed_ms']}ms, kernels={len(cr.get('kernels') or [])})")
        if full:
            for kc in cr.get("kernels") or []:
                extra = f" [hw_ws={kc['hardware_warp_size']}, raw_ws32={kc.get('raw_ws32_cost')}]" if kc.get("hardware_warp_size") else ""
                if kc.get("overfetch_ratio") is not None:
                    extra += f" [{kc['sectors_per_access']}/{kc['ideal_sectors_per_access']}={kc['overfetch_ratio']}x]"
                print(f"    {kc.get('kernel')}: {kc.get('total_cost') or kc.get('error')}{extra}")
    if full or not data.get("passed") or cw_list:
        for n in (data.get("notes") or [])[:5]:
            print(f"  [NOTE] {n}")
    for cw in cw_list[:10]:
        print(f"  [WARN] {cw}")
    for fl in (data.get("failures") or [])[:10]:
        print(f"  [FAIL] {fl}")
    _print_kb_guidance(data, full=full)


def _print_docker_report(data: dict[str, Any], full: bool = False) -> None:
    if data.get("kind") != "docker_status":
        print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
        return
    print(
        f"Docker Status: daemon_ready={data.get('daemon_ready')} | reuse={data.get('reuse_default')} "
        f"(ttl={data.get('ttl_default_secs')}s, auto_build={data.get('auto_build_default')})"
    )
    if data.get("daemon_error"):
        print(f"  [ERR] {data['daemon_error']}")
    for im in data.get("images") or []:
        print(
            f"  image {im['target']:12s}: {im['state']:7s} | {im['image']} "
            f"({im['size_mb']:.1f} MB, sha={im.get('context_sha256') or 'none'}/{im.get('expected_sha256')})"
        )
    wcs = data.get("warm_containers") or []
    print(f"  warm containers: {len(wcs)}")
    for c in wcs:
        print(f"    - {c.get('name') or c.get('id')} [{c.get('status')}] target={c.get('target')} role={c.get('role')} img={c.get('image')}")
        if full and c.get("mounts"):
            print(f"      mounts: {', '.join(c['mounts'][:6])}")
    if data.get("reaped_dead"):
        print(f"  reaped dead: {', '.join(data['reaped_dead'])}")


def _print_sanitize(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL (total_errors={data.get('total_errors')})"
    print(f"Compute-Sanitizer (4-tool): {status} | cmd={' '.join(data.get('command') or [])[:80]}")
    for tname, tr in (data.get("tools") or {}).items():
        st = "PASS" if tr.get("passed") else f"FAIL(err={tr.get('errors')},rc={tr.get('exit_code')})"
        print(f"  {tname:10s}: {st} ({tr.get('elapsed_ms')}ms)")
        if full or not tr.get("passed"):
            for s in tr.get("sample_errors") or []:
                print(f"    {s[:140]}")
    caveats = data.get("caveats") or []
    if caveats:
        if full:
            for c in caveats:
                print(f"  [NOTE] {c}")
        else:
            print(f"  [NOTE] {len(caveats)} sm_89/CUDA-13.5 sanitizer blind-spot caveat(s) (pass --full; pair with faial/sync-check)")


def _print_hygiene(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({len(data.get('violations') or [])} violation(s))"
    print(f"CUDA Hygiene ({data.get('files_checked')} files): {status} | {json.dumps(data.get('summary') or {}, separators=(',', ':'), allow_nan=False)}")
    if full:
        for fs in data.get("file_stats") or []:
            print(f"  {fs['file']:32s} LOC={fs['loc']:4d}/{fs['limit']:4d} non_ascii={fs['non_ascii_lines']} arch_if={fs['arch_ifdef_lines']} bans={fs['ban_hits']}")
    for v in (data.get("violations") or [])[: (100 if full else 12)]:
        print(f"  [{v['severity']:6s}] {v['rule']} {v['file']}:{v['line']} | {v['snippet'][:110]}")
    _print_kb_guidance(data, full=full)
    nrec = data.get("naming_recommendations") or {}
    n_items = nrec.get("items") or []
    if n_items:
        lim_n = 50 if full else 6
        print(f"Naming Recommendations (ADVISORY ONLY, non-blocking; ask user before renaming; {len(n_items)} item(s)):")
        scheme = nrec.get("recommended_scheme") or {}
        if scheme.get("kernels"):
            print(
                f"  Scheme: {scheme['kernels']} | dirs: arch/, rungs/r<N>_<arch>.cu, attn/, gemm/, ssm/, epilogue/, gather/, core/ "
                "| op tokens: attn/kv/gemm/gemv/syrk/imma/dp4a/moe/gdn/ssm/epi/rmsnorm/argmax/ldlq/fisher/adamw/quant/gather/graph"
            )
        for it in n_items[:lim_n]:
            print(f"  [ADV   ] {it['rule']} {it['file']}:{it['line']} | {it['snippet'] if full else it['snippet'][:180]}")
        _print_more(len(n_items), lim_n, full, "more advisory naming item(s); pass --full")


def _print_sync_check(data: dict[str, Any], full: bool = False) -> None:
    high_cnt = sum(1 for f in (data.get("findings") or []) if f.get("severity") == "HIGH")
    status = (
        "PASS"
        if data.get("passed")
        else f"FAIL ({data.get('cta_barrier_divergence_count', 0)} CTA div, {data.get('warp_collective_warning_count', 0)} warp warn, {high_cnt} HIGH)"
    )
    print(f"Sync Check (LLVM UniformityAnalysis, {data.get('arch', '?')}): {data.get('source')} | {status} | funcs={data.get('functions_analyzed', 0)} ({data.get('elapsed_ms', 0)}ms)")
    if data.get("error"):
        print(f"  [ERR] {data['error']}")
    if data.get("compile_error"):
        print(f"  [ERR] COMPILE_FAILED: {data['compile_error']}")
    for f in (data.get("findings") or [])[: (100 if full else 12)]:
        loc = f" ({Path(f['file']).name}:{f['line']})" if f.get("file") and f.get("line") else ""
        print(f"  [{f['severity']:6s}] {f['rule']} {f['function']}{loc} | {f['message']}")
        if full and f.get("ir"):
            print(f"           IR: {f['ir']}")
    if full:
        for fn in data.get("functions") or []:
            print(
                f"  fn {fn['function']}: cta_div={fn['cta_barrier_divergences']} "
                f"warp_warn={fn['warp_collective_warnings']} named_bar_div={fn['named_barriers_in_divergent_cfg']} "
                f"div_branches={fn.get('divergent_branch_count', 0)}"
            )


def _print_sass_verify(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('failure_count', 0)} failure(s))"
    print(f"SASS Verify: {data.get('binary')} | {status} | funcs={data.get('matched_function_count', 0)} insns={data.get('total_insns_scanned', 0)}")
    for c in data.get("checks") or []:
        req_hits = {k: v for k, v in {**(c.get("require_any_hits") or {}), **(c.get("require_all_hits") or {})}.items() if v > 0}
        forb_hits = {k: v for k, v in (c.get("forbid_any_hits") or {}).items() if v > 0}
        extra = (f" req={req_hits}" if req_hits else "") + (f" FORBID={forb_hits}" if forb_hits else "")
        print(f"  [{'PASS' if c.get('passed') else 'FAIL':4s}] {c['method']}{extra}")
        if not c.get("passed") or full:
            for r in c.get("reasons") or []:
                print(f"         reason: {r}")
            if full and c.get("note"):
                print(f"         note:   {c['note']}")


def _print_kb_lint(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('error_count', 0)} error(s))"
    st = data.get("stats") or {}
    print(
        f"KB Lint: {status} | indexed={st.get('indexed_recipes', 0)} files={st.get('recipe_files', 0)} "
        f"leaks={st.get('banned_leak_hits', 0)} broken_links={st.get('broken_cross_links', 0)} "
        f"doc_mismatch={st.get('doc_count_mismatches', 0)} portability={st.get('portability_violations', 0)} "
        f"dupes={st.get('hard_duplicates', 0)} (near={st.get('near_duplicates', 0)})"
    )
    for e in (data.get("errors") or [])[: (200 if full else 15)]:
        print(f"  [ERR] {e}")
    for w in (data.get("warnings") or [])[: (50 if full else 5)]:
        print(f"  [WARN] {w}")
    cmatches = (data.get("duplicate_audit") or {}).get("candidate_matches") or []
    if cmatches:
        print("  Top nearest existing KB cards for candidate:")
        for m in cmatches:
            print(
                f"    cos={m['cosine']:.3f} 5gram={m['shingle_containment']:.3f} "
                f"numhex={m['shared_numhex_count']} same_op={m['same_op']} -> {m['b']}"
            )


def _print_kb_reindex(data: dict[str, Any], full: bool = False) -> None:
    mode = "check" if data.get("check_only") else ("migrate+reindex" if data.get("move_files") else "reindex")
    status = "PASS" if data.get("passed") else f"DRIFT ({data.get('drift_count', 0)})"
    print(
        f"KB Reindex ({mode}): {status} | total={data.get('total_recipes', 0)} "
        f"domains={data.get('domain_count', 0)} moved={data.get('files_moved', 0)} "
        f"links_rewritten={data.get('links_rewritten', 0)}"
    )
    for dname, cnt in (data.get("domains") or {}).items():
        print(f"  {dname:20s}: {cnt:3d}")
    for err in (data.get("drift") or [])[: (200 if full else 20)]:
        print(f"  [DRIFT] {err}")


def _print_codegen_lint(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('error_count', 0)} error(s))"
    st = data.get("stats") or {}
    print(
        f"Codegen Lint: {status} | plan_ids={st.get('plan_id_leaks', 0)} "
        f"contract_violations={st.get('anti_stub_violations', 0)}"
    )
    for e in (data.get("errors") or [])[: (200 if full else 25)]:
        print(f"  [ERR] {e}")


def _print_codegen_perf_gate(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('error_count', 0)} error(s))"
    print(f"Codegen Perf Gate ({data.get('mode')}): {status}")
    ceil = data.get("ceilings") or {}
    if ceil:
        dram_s = f"DRAM={ceil.get('peak_dram_gbs')} GB/s"
        if ceil.get("peak_dram_read_gbs") and ceil.get("peak_dram_copy_gbs"):
            dram_s = f"DRAM_RO={ceil.get('peak_dram_read_gbs')}/RW={ceil.get('peak_dram_copy_gbs')} GB/s"
        print(
            f"  Ceilings ({ceil.get('device_name')}, sm_{ceil.get('sm_num')}, {ceil.get('clock_mhz')}MHz): "
            f"{dram_s} | S8={ceil.get('peak_imma_s8_tops')} T | "
            f"S4={ceil.get('peak_imma_s4_tops')} T | FP8={ceil.get('peak_fp8_tops')} T | FP32={ceil.get('peak_fp32_tflops')} T"
        )
    off = data.get("offline") or []
    if off:
        print(f"  Offline ({len(off)} checks):")
        for r in off[: (200 if full else 20)]:
            tag = "OK" if r.get("floor_ok") else "FAIL"
            lim_s = f" lim={r['limiting_pipe']}" if r.get("limiting_pipe") else ""
            print(
                f"    [{tag}] {r['rung']:<12} {r['role']:<12} ({r['op']}/{r['quant']}) "
                f"reg={r['regs']:<3} stk={r['stack_bytes']} tc={r['tc_ops_share']:.3f} mv={r['mem_vec_share']:.3f} "
                f"ic={r['icache_insts']:<4} async={int(bool(r['uses_async_load']))} est_sol={r['est_sol_pct']:5.1f}%{lim_s} [{r['confidence']}]"
            )
    live = data.get("live") or []
    if live:
        print(f"  Live ({len(live)} checks):")
        for r in live[: (200 if full else 20)]:
            nc = r.get("ncu") or {}
            if nc:
                ld_s = f",ld={nc.get('global_ld_bytes_per_sector')}" if nc.get("global_ld_bytes_per_sector") is not None else ""
                bc_s = f"ncu={'ok' if r.get('ncu_ok') else 'FAIL'}(bc={nc.get('shared_bc_total')}{ld_s})"
            else:
                bc_s = "ncu=off"
            smoke_s = " [SMOKE]" if r.get("smoke_shape_only") else ""
            est_s = f" est={r['est_sol_pct']:.1f}%" if r.get("est_sol_pct") is not None else ""
            print(
                f"    {r['profile']:<15} {r['role']:<20} med={r['median_ms']}ms "
                f"gbs={r['achieved_gbs']} tops={r['achieved_tops']} sol={r['sol_pct']:.2f}% (floor={r['floor_pct']:.1f}%){est_s} {bc_s}{smoke_s}"
            )
    pv = data.get("predictor_validation")
    if pv:
        print(f"  Predictor: {'PASS' if pv.get('passed') else 'FAIL'} med_abs_err={pv.get('median_abs_err_pct')}% top1_regret={pv.get('max_top1_regret_pct')}%")
    bcmp = data.get("baseline_comparison")
    if bcmp:
        print(f"  Baseline: {'PASS' if bcmp.get('passed') else 'FAIL'} checked_off={bcmp.get('checked_offline')} checked_live={bcmp.get('checked_live')} max_regress={bcmp.get('max_regress_pct')}%")
    for e in (data.get("errors") or [])[: (200 if full else 25)]:
        print(f"  [ERR] {e}")


def _print_route_sim(data: dict[str, Any], full: bool = False) -> None:
    policies = ("random", "static", "oracle", "lru", "heat", "belady")
    print(
        f"MoE Route Simulator: {data.get('source')} | layers={data.get('layer_count')} | "
        f"avg_eff={data.get('avg_effective_experts')} (skew={data.get('avg_skew_ratio')}) | Verdict: {data.get('verdict')}"
    )
    print(f"{'layer':>5} {'N':>5} {'S':>5} {'eff':>7} " + " ".join(f"{k:>7}" for k in policies))
    rows = list((data.get("layers") or {}).values())
    if full or len(rows) <= 12:
        for r in rows:
            print(f"{r['layer']:>5} {r['experts']:>5} {r['slots']:>5} {r['effective_experts']:>7.1f} " + " ".join(f"{r[k] * 100:>6.1f}%" for k in policies))
    agg = data.get("all") or {}
    print(f"{'ALL':>5} {'':>5} {'':>5} {'':>7} " + " ".join(f"{agg.get(k, 0.0) * 100:>6.1f}%" for k in policies))
    print(f"  moves/tok (all layers): lru={agg.get('lru_moves_per_token')}, heat={agg.get('heat_moves_per_token')}, belady={agg.get('belady_moves_per_token')}")
    print(f"  static - random = {data.get('static_minus_random_pts'):+.2f} pts | live headroom (belady - heat) = {data.get('live_cache_headroom_pts'):+.2f} pts")
    print(f"  Hint: {data.get('hint')}")


def _print_ablate(data: dict[str, Any], full: bool = False) -> None:
    ch, st = (data.get("champion") or {}), ((data.get("champion") or {}).get("stats") or {})
    status = "ALL_HELPED" if data.get("all_helped") else f"REVIEW_NEEDED (harmful/noop={len(data.get('harmful_or_noop') or [])}, failed={len(data.get('failed_variants') or [])})"
    print(f"Single-Method Ablation: {status} | champion={ch.get('median_ms')} ms (cv={st.get('robust_cv_pct')}%, iters={data.get('iters')}, noise={data.get('noise_threshold_pct')}%)")
    for a in data.get("attributions") or []:
        if a.get("status") == "FAILED":
            print(f"  [FAILED    ] {a['method']:28s} | {a.get('error', '')[:100]}")
            continue
        fl = f" [{a['flag']}]" if a.get("flag") else ""
        print(f"  [{a['status']:10s}] {a['method']:28s} | ablated={a['ablated_ms']:8.3f} ms | attr={a['attribution_ms']:+8.3f} ms ({a['attribution_pct']:+6.2f}%){fl}")
        if full and a.get("stats"):
            ast = a["stats"]
            print(f"               cv={ast.get('robust_cv_pct')}% spread={ast.get('spread_pct')}% bimodal={ast.get('bimodal')}")


def _print_proof_packet(data: dict[str, Any], full: bool = False) -> None:
    git = data.get("git") or {}
    print(f"Proof Packet ({data.get('schema_version')}): status={str(data.get('status')).upper()} | workload={data.get('workload')} | git={str(git.get('commit_sha', '?'))[:12]} dirty={git.get('dirty')}")
    print(f"  Claim: {data.get('claim')}")
    for g in data.get("gates") or []:
        print(f"  [{'PASS' if g.get('passed') else 'FAIL':4s}]{'*' if g.get('required_for_verdict') else ' '} {g['name']:28s} | {g.get('detail', '')}")
    if data.get("not_proven"):
        print(f"  Not Proven ({len(data['not_proven'])}):")
        for np_item in data["not_proven"][: (50 if full else 10)]:
            print(f"    - {np_item}")


def _print_triage(data: dict[str, Any], full: bool = False) -> None:
    print(
        f"Triage Pipeline ({data.get('out_dir')}): Decision={data.get('decision')} | "
        f"Findings={data.get('finding_count')} | Headroom={data.get('headroom_verdict')} "
        f"(Att={data.get('attainable_pct')}%, NCU-Cov={data.get('ncu_coverage_pct')}%)"
    )
    print(f"  Reason: {data.get('decision_reason')}")
    if data.get("ledger_warnings"):
        print(f"  Ledger warnings:  {len(data['ledger_warnings'])} prior LOSE/NOISE match(es) — check diag_advice.json!")
    if data.get("top_try_recipes"):
        print(f"  Top TRY recipes:  {', '.join(data['top_try_recipes'])}")
    if data.get("top_anti_recipes"):
        print(f"  Top ANTI traps:   {', '.join(data['top_anti_recipes'])}")
    print(f"  Next gate:        {data.get('next_cmd')}")
    cards = data.get("recipe_cards") or []
    if full and cards:
        for rc in cards:
            print(f"\n=== RECIPE: {rc['id']} ===\n{rc['content']}")
    elif data.get("top_try_recipes"):
        print(f"  Read recipes:     python3 gpu_diag.py recipes --read {' '.join(data['top_try_recipes'][:3])}")


def _print_sass_inspect(data: dict[str, Any], top: int = 25, full: bool = False) -> None:
    funcs = data.get("functions") or []
    eff_top = 10_000 if full else top
    print(
        f"SASS Inspect: {data.get('binary')} | matched={data.get('matched_function_count', len(funcs))} function(s)"
        + (f" | kernel={data['kernel_regex']}" if data.get("kernel_regex") else "")
        + (f" | grep={data['grep_regex']}" if data.get("grep_regex") else "")
    )
    for fn in funcs[:eff_top]:
        regs = fn["regs"] if fn.get("regs") is not None else "?"
        stk = fn["stack_bytes"] if fn.get("stack_bytes") is not None else "?"
        smem = fn["smem_bytes"] if fn.get("smem_bytes") is not None else "?"
        bar = fn["barriers"] if fn.get("barriers") is not None else "?"
        insns = fn.get("insn_count")
        print(
            f"  {_kname(fn['demangled'], full, 72)} | reg={regs} stk={stk}B "
            f"smem={smem}B bar={bar}{f' insns={insns}' if insns is not None else ''}"
        )
        ops = {k: v for k, v in (fn.get("opcodes") or {}).items() if v}
        if ops:
            print("    opcodes: " + " ".join(f"{k}={v}" for k, v in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0]))[: (30 if full else 12)]))
        gmatches = fn.get("grep_matches") or []
        if gmatches:
            lim = 200 if full else 30
            for gm in gmatches[:lim]:
                print(f"    {'>' if gm.get('is_match') else ' '} [{gm['index']:4d}] {gm['address']} {gm['line']}")
            _print_more(len(gmatches), lim, full, "more matched/context lines; pass --full", indent="    ")
    _print_more(len(funcs), eff_top, full, "more functions; pass --full or --top N")


def _project_dot_fields(data: dict[str, Any], fields_csv: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_f in fields_csv.split(","):
        f = raw_f.strip()
        if not f:
            continue
        cur: Any = data
        ok = True
        for part in f.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                ok = False
                break
        out[f] = cur if ok else None
    return out


def _print_codegen_catalog(data: dict[str, Any], full: bool = False) -> None:
    ops = data.get("ops") or {}
    print(f"CUDA Codegen Universal Constructor Catalog ({len(ops)} op family(s)):")
    for op_name, info in ops.items():
        print(f"\n  [{op_name}] {info.get('description', '')}")
        if "quants" in info:
            print(f"    quants: {', '.join(info['quants'])}")
        if "epilogues" in info:
            print(f"    epilogues: {', '.join(info['epilogues'])}")
        if "s4_codecs" in info:
            print("    IMMA.16864.S4.S4 codecs (sm_80..sm_89):")
            for sc in info["s4_codecs"]:
                print(f"      - {sc['quant']:13s} ({sc['tile']}, s={sc['stages']}): {sc['note']}")
        if "kv_codecs" in info:
            print("    KV codec ladder (accuracy <-> VRAM):")
            for c in info["kv_codecs"]:
                print(f"      - {c['quant']:15s} ({c['bits_per_el']:4.2f} b/el, K={c['k_bits']:6s} V={c['v_bits']:6s}): {c['note']}")
        if "io_dtypes" in info:
            iod = info["io_dtypes"]
            if isinstance(iod, dict):
                print("    io-dtypes:")
                for k, v in iod.items():
                    desc = v["note"] if isinstance(v, dict) else v
                    print(f"      - {k:10s}: {desc}")
            else:
                print(f"    io-dtypes: {', '.join(iod)}")
        if full:
            for extra_k in ("kv_packs", "scale_fmts", "fast_exps"):
                if extra_k in info:
                    print(f"    {extra_k}:")
                    for ek, ev in info[extra_k].items():
                        print(f"      - {ek:12s}: {ev}")
        if info.get("knobs"):
            print(f"    knobs: {' | '.join(info['knobs'])}")
    if data.get("rungs"):
        print("\nRung Capability Ladder (NVIDIA CUDA headers):")
        for rname, rinfo in data["rungs"].items():
            print(
                f"  - {rname:10s} ({rinfo['anchor_sm']:7s}): {rinfo['max_warps_per_sm']}w/SM "
                f"{rinfo['max_ctas_per_sm']}CTA {rinfo['max_smem_per_sm'] // 1024}KiB(+{rinfo['reserved_smem_bytes']}B) "
                f"bar={rinfo['max_barriers_per_sm']} sk_div={rinfo['streamk_merge_divisor']}"
            )
    if data.get("wave_balancing_knobs"):
        print("\nWave-Balancing Knobs:")
        for wk in data["wave_balancing_knobs"]:
            print(f"  * {wk}")
    if data.get("kb_optimizations_built_in"):
        print("\nBuilt-in KB Optimizations:")
        for b in data["kb_optimizations_built_in"]:
            print(f"  * {b}")


def _print_codegen(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else "FAIL"
    mode = data.get("quant") or data.get("epilogue") or "-"
    oe = data.get("out_epilogue")
    if oe and oe != "plain":
        mode = f"{mode}+{oe}"
    iod = data.get("io_dtype")
    if iod and iod != "fp32":
        mode = f"{mode}:{iod}"
    pk = data.get("kv_pack")
    if pk and pk != "planar":
        mode = f"{mode}[{pk}]"
    vtag = "verified" if data.get("verified") else "no-verify"
    out_s = f" -> {data['out_path']}" if data.get("out_path") else ""
    hdr_s = f" (shared: {data['shared_header_path']})" if data.get("shared_header_path") else ""
    bench_s = f" (bench: {data['bench_path']})" if data.get("bench_path") else ""
    print(
        f"CUDA Codegen ({data.get('op')}/{mode} @ {data.get('sm')} [{data.get('rung')}], {vtag}): "
        f"{status} | kernel={data.get('kernel_name')} ({data.get('source_lines', 0)}L, {data.get('elapsed_ms', 0)}ms){out_s}{hdr_s}{bench_s}"
    )
    pol = data.get("selected_policy")
    if isinstance(pol, dict):
        tile_s = f" tile={pol['bm']}x{pol['bn']}x{pol['bk']} s={pol['stages']}" if "bm" in pol else ""
        rpw_s = f" rows/warp={pol['rows_per_warp']}" if "rows_per_warp" in pol else ""
        print(
            f"  Policy[{pol.get('name')}]: threads={pol.get('threads')} max_regs={pol.get('max_regs')} "
            f"min_ctas={pol.get('min_ctas')} smem={pol.get('static_smem_bytes', 0)}B(+{pol.get('reserved_smem_bytes', 0)}B){tile_s}{rpw_s} "
            f"est_occ={pol.get('est_occupancy_pct')}% ({pol.get('est_ctas_per_sm')} CTA/SM) | caps={data.get('caps_source')}"
        )
    wp = data.get("wave_plan")
    if isinstance(wp, dict):
        gm_s = f" group_m={wp['group_m']}" if "group_m" in wp else ""
        sk_s = f" streamk_tail={wp['streamk_tail_merge']}(div={wp.get('streamk_merge_divisor')})" if "streamk_tail_merge" in wp else ""
        print(f"  WavePlan[{wp.get('mode')}]: n_splits={wp.get('n_splits')}{gm_s}{sk_s} | {wp.get('reason')}")
    mtp = data.get("mma_throughput_probe")
    if isinstance(mtp, dict) and mtp.get("status") not in (None, "OFF"):
        print(
            f"  MmaThroughput[{mtp.get('mode')}->{mtp.get('status')}]: "
            f"reg={mtp.get('base_regs')}->{mtp.get('prag_regs')} "
            f"occ={mtp.get('base_occ_pct')}%->{mtp.get('prag_occ_pct')}% "
            f"ops={mtp.get('base_ops')}->{mtp.get('prag_ops')} "
            f"imad={mtp.get('base_imad_total')}->{mtp.get('prag_imad_total')} | {mtp.get('reason')}"
        )
    for w in data.get("warnings") or []:
        print(f"  [WARN] {w}")
    for att in data.get("attempts") or []:
        st = "PASS" if att.get("passed") else "FAIL"
        ptx = att.get("ptxas") or {}
        fai = att.get("faial") or {}
        hyg = att.get("hygiene") or {}
        aud = att.get("audit") or {}
        print(
            f"  Attempt[{att.get('candidate')}]: {st} ({att.get('elapsed_ms')}ms) | "
            f"ptxas(reg={ptx.get('regs')},stk={ptx.get('stack_bytes')}B,occ={ptx.get('occupancy_pct')}%) | "
            f"faial(drf={fai.get('drf')},bc={fai.get('bc_max')},ua={fai.get('ua_verdict')}) | "
            f"audit(pure_int={aud.get('pure_int_gate_passed')},mufu={aud.get('mufu_offload')}) | "
            f"hygiene(pass={hyg.get('passed')},dead={hyg.get('dead_helpers')},clones={hyg.get('clones')})"
        )
        if full or not att.get("passed"):
            for n in att.get("notes") or []:
                print(f"    [NOTE] {n}")
            for fl in att.get("failures") or []:
                print(f"    [FAIL] {fl}")
    if full and data.get("source_preview"):
        print("\n--- Generated Kernel ---")
        print(data["source_preview"])


_SIMPLE_SHOW_PRINTERS: dict[str, Callable[[dict[str, Any], bool], None]] = {
    "advice": _print_advice,
    "codegen": _print_codegen,
    "codegen_catalog": _print_codegen_catalog,
    "headroom": _print_headroom,
    "faial": _print_faial,
    "sanitize": _print_sanitize,
    "hygiene": _print_hygiene,
    "sync_check": _print_sync_check,
    "triage": _print_triage,
    "sass_verify": _print_sass_verify,
    "kb_lint": _print_kb_lint,
    "codegen_lint": _print_codegen_lint,
    "codegen_perf_gate": _print_codegen_perf_gate,
    "route_sim": _print_route_sim,
    "ablate": _print_ablate,
    "proof_packet": _print_proof_packet,
    **{f"docker_{k}": _print_docker_report for k in ("status", "build", "ensure", "warm", "down", "prune")},
}


def _show_json_report(
    path: Path,
    top: int = 25,
    severity: str | None = None,
    category: str | None = None,
    section: str | None = None,
    show_all: bool = False,
    kernel_regex: str | None = None,
    as_json: bool = False,
    fields: str | None = None,
) -> None:
    data = _load_json_report(path)
    if as_json or fields:
        print(json.dumps(_project_dot_fields(data, fields) if fields else data, indent=2, ensure_ascii=False, allow_nan=False))
        return
    kind = data.get("kind") or ("manifest" if ("findings" in data and "manifest_sha256" in data) else None)
    expand_all = show_all or (section is not None and section.strip().lower() == "all")
    eff_top = 10_000 if expand_all else top
    if kind in ("nsys", "xe_trace"):
        _print_nsys_summary(data, top=eff_top, full=expand_all)
        if expand_all:
            for key, hdr in (("memcpy_summary", "Memcpy Summary"), ("runtime_sync_apis", "Runtime Sync/API Summary")):
                if data.get(key):
                    print(f"\n{hdr}:")
                    for row in data[key]:
                        print(f"  {row}")
    elif kind in ("ncu", "xe_hotspots"):
        _print_ncu_summary(data, top=eff_top, show_all=expand_all, kernel_regex=kernel_regex)
    elif kind in ("sass_stalls", "sass_conflicts"):
        _print_sass_stalls(data, top=(20 if expand_all else min(top, 10)), full=expand_all, kernel_regex=kernel_regex)
    elif kind == "manifest":
        sevs = {s.strip().upper() for s in severity.split(",") if s.strip()} if severity else None
        _print_manifest(data, top=(None if expand_all else top), severities=sevs, category_substr=category, full=expand_all)
    elif kind in ("audit", "xe_audit"):
        _print_audit_summary(data, top=eff_top, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "ptxas_matrix":
        _print_ptxas_matrix(data, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "sass_inspect":
        _print_sass_inspect(data, top=eff_top, full=expand_all)
    elif kind == "xe_env_check":
        g = data.get("gpu") or {}
        clk = g.get("clocks_mhz") or {}
        up = (g.get("pcie") or {}).get("upstream") or {}
        print(
            f"Intel Xe Env: {g.get('name', '?')} ({g.get('device_id', '?')}) | drv={g.get('driver', '?')} | "
            f"XC={g.get('xe_cores', '?')} | BAR2={g.get('bar2_gib', '?')} GiB | "
            f"PCIe={up.get('current_speed', '?')} x{up.get('current_width', '?')} | "
            f"clocks={clk.get('cur', '?')}/{clk.get('max', '?')} MHz (RP0={clk.get('RP0', '?')})"
        )
        if g.get("throttle_reasons"):
            print(f"  Throttle: {g['throttle_reasons']}")
        if g.get("engine_watchdog"):
            print(f"  Watchdog: {g['engine_watchdog']}")
        for w in (data.get("warnings") or []):
            print(f"  [WARN] {w}")
        if expand_all:
            print(f"  Toolchain: {data.get('toolchain')}")
    elif kind == "xe_ocloc_matrix":
        st = "PASS" if data.get("passed") else "FAIL"
        sm = data.get("summary") or {}
        print(
            f"Intel Xe OCLOC Matrix: {st} | target={data.get('target')} | "
            f"rungs={sm.get('passed_rungs', 0)}/{sm.get('rungs', len(data.get('archs') or []))} | "
            f"max_grf={sm.get('max_grf_seen', 0)} | worst_occ={sm.get('worst_occ_pct', 0.0):.1f}%"
        )
        for a in (data.get("archs") or []):
            reasons = f" [{','.join(a['fail_reasons'])}]" if a.get("fail_reasons") else ""
            sp_list = f" spill={a['spilled_kernels']}" if a.get("spilled_kernels") else ""
            print(
                f"  {a['arch']:8s} ({a.get('grf_bytes', 32)}B,xmx={a.get('xmx_lanes', 0):2d}) | "
                f"{'OK' if a['ok'] else 'FAIL':4s} | rc={a['returncode']} | {a['elapsed_ms']:6.1f} ms | "
                f"k={a.get('kernel_count', 0)} grf<={a.get('max_grf', 0):3d} occ>={a.get('min_occ_pct', 0.0):5.1f}% | "
                f"sp={a.get('ze_spill_bytes', 0)}B/{a.get('asm_spill_ops', 0)}op priv={a.get('ze_private_bytes', 0)}B "
                f"ind={a.get('indirect_grf_ops', 0)} b2d={a.get('dg2_block2d_ops', 0)} "
                f"dpas={a.get('dpas_ops', 0)} dp4a={a.get('dp4a_ops', 0)}{reasons}{sp_list}"
            )
            if expand_all:
                for k in (a.get("kernels") or []):
                    print(
                        f"    - {k['display_name']}: SIMD{k['simd']} GRF={k['grf']} ({k['eu_thread_count']}/{k['max_threads_per_xve']}t/XVE, "
                        f"occ={k['occ_pct']:.1f}% [{k['limiting_factor']}]) SLM={k['slm_bytes']}B "
                        f"spill={k['spill_mem_bytes']}B/{k['asm_spill_ops']}op priv={k['private_mem_bytes']}B "
                        f"ind={k['indirect_grf_ops']} dpas={k['dpas']} dp4a={k['dp4a']}"
                    )
        for dv in (sm.get("divergence") or []):
            print(f"  [DIVERGENCE] {dv}")
    elif kind == "xe_predict":
        st = "PASS" if data.get("passed") else "WARN/FAIL"
        inp = data.get("inputs") or {}
        print(
            f"Intel Xe Codegen Predictor: {st} | live={inp.get('live_bytes_per_lane')}B/lane SIMD{inp.get('simd_size')} "
            f"SLM={inp.get('slm_bytes')}B WG={inp.get('wg_threads')} large_grf={inp.get('allow_large_grf')}"
        )
        for a in (data.get("archs") or []):
            blk = f" [{','.join(a['blockers'])}]" if a.get("blockers") else ""
            print(
                f"  {a['arch']:8s} ({a['family']:12s} {a['grf_bytes']}B xmx={a['xmx_lanes']:2d} vrt={int(a['has_vrt'])}) | "
                f"{a['verdict']:15s} | need={a['needed_grfs']:3d}g -> tier={a['selected_grf_tier']:3d}g "
                f"({a['threads_per_xve']:2d}/{a['max_threads_per_xve']:2d}t/XVE, occ={a['occ_pct']:5.1f}% [{a['limiting_factor']}]) | "
                f"pred_spill={a['predicted_spill_bytes']}B{blk}"
            )
        for h in (data.get("hints") or []):
            print(f"  [HINT] {h}")
    elif kind in _SIMPLE_SHOW_PRINTERS:
        _SIMPLE_SHOW_PRINTERS[kind](data, expand_all)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def _write_json_with_hint(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    kind = data.get("kind", "json")
    print(f"[gpu_diag] Wrote {out_path} (kind={kind}). Inspect via: python3 gpu_diag.py show {out_path}", file=sys.stderr)
