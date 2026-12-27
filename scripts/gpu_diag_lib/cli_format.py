"""Compact default CLI formatters and `show` JSON renderer."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from .ncu_analyzer import _pick_metric
from .parsing import _compact_kname, _load_json_report
from .ptxas_tool import _demangle_symbols



def _print_nsys_summary(data: dict[str, Any], top: int = 12, full: bool = False) -> None:
    g, s = data["gpu"], data["summary"]
    eff_top = 10_000 if full else top
    print(f"GPU: {g['name']} | SMs={g['sm_count']} | BW={g['bw_gb_s']} GB/s | VRAM={g['vram_gb']} GB")
    cap = data.get("capture") or {}
    if cap:
        clk = f"{cap['clocks_mhz']}MHz" if cap.get("clocks_mhz") else "unlocked"
        scores = cap.get("run_scores_ms") or []
        sc_s = f" scores={[round(float(x), 2) for x in scores]}" if scores else ""
        bim = " [BIMODAL]" if cap.get("bimodal_detected") else ""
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
        status = "PASS" if aut.get("autonomous_pass") else f"FAIL ({', '.join(aut.get('violations', []))})"
        print(f"GPU Autonomy: {status}")
    for w in data.get("warnings", []):
        print(f"  [WARN] {w}")
    af_apis = data.get("alloc_free_apis") or {}
    if af_apis:
        parts = [f"{api}({v.get('calls')}x,{v.get('total_ms')}ms)" for api, v in sorted(af_apis.items(), key=lambda kv: -float(kv[1].get("total_ms") or 0.0))]
        print(f"  Alloc/Free APIs in Window: {', '.join(parts)}")
    tg = data.get("tiny_grid_glue_storm") or {}
    if tg.get("top_kernels"):
        lim_tg = 100 if full else 6
        print(f"  Tiny-Grid Glue Storm Top Kernels ({tg.get('launch_count')} launches, {tg.get('total_ms')} ms):")
        for tk in tg["top_kernels"][:lim_tg]:
            kn = tk["short_name"] if full else _compact_kname(tk["short_name"], 54)
            print(f"    {tk['total_ms']:6.3f}ms | {tk['calls']:4d}x avg={tk['avg_us']:5.2f}us g={tk['grid_max']:<4d} {kn}")
    k_list = data["kernels"][:eff_top]
    more_k = f" (showing {len(k_list)}/{len(data['kernels'])}; pass --full for all)" if (not full and len(data["kernels"]) > len(k_list)) else ""
    print(f"\nTop Kernels{more_k}:")
    for k in k_list:
        fl = f" [{','.join(k['flags'])}]" if k["flags"] else ""
        mpr = f" ({k['ms_per_round']}ms/r)" if "ms_per_round" in k else ""
        kn = k["short_name"] if full else _compact_kname(k["short_name"], 60)
        print(f"  {k['total_ms']:8.2f}ms{mpr} ({k['pct_kernel_time']:5.1f}%) {k['calls']:5d}x avg={k['avg_us']:6.1f}us g={k['grid_max']:<4d} r={k['regs']:<3d} {kn}{fl}")
    if data["idle_gap_chains"]:
        gap_lim = eff_top if full else min(top, 8)
        print("\nTop GPU Idle Gap Chains:")
        for gc in data["idle_gap_chains"][:gap_lim]:
            nk = gc["next_kernel"] if full else _compact_kname(gc["next_kernel"], 48)
            print(f"  {gc['total_ms']:8.2f}ms ({gc['count']:4d}x, avg={gc['avg_us']:5.1f}us, max={gc['max_us']:6.1f}us) -> {nk} <- {gc['cause_api']}")
    rules_map = data.get("nsys_builtin_rules") or {}
    if rules_map:
        parts = [f"{rn}={rv.get('count', 0)}" for rn, rv in sorted(rules_map.items())]
        print(f"\nNSYS Built-in Rules: {', '.join(parts)}")


def _print_sass_stalls(data: dict[str, Any], top: int = 5, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = max(top, 20) if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    print(f"SASS Stall Attribution: {data['source']} ({data['kernel_count']} kernels, top={eff_top})")
    for k in data["kernels"]:
        if kpat and not kpat.search(k["short_name"]):
            continue
        kn = k["short_name"] if full else _compact_kname(k["short_name"], 64)
        print(f"  {kn} ({k['source_file']}, smp={k['total_samples']}):")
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


def _fmt_pct(v: Any) -> str:
    return f"{float(v):.1f}%" if v is not None else "n/a"


def _print_ncu_summary(data: dict[str, Any], top: int = 25, show_all: bool = False, kernel_regex: str | None = None) -> None:
    kpat = re.compile(kernel_regex) if kernel_regex else None
    kernels = [k for k in data["kernels"] if (not kpat or kpat.search(k["short_name"]))]
    mode_tag = "full" if show_all else "compact; pass --full for rule text/fixes"
    print(f"NCU Report: {data['source']} ({len(kernels)} kernels, {mode_tag})")
    rule_limit = 999 if show_all else 2
    for k in kernels[:(None if show_all else top)]:
        h = k["headline"]
        m = k.get("metrics") or {}
        ach_occ = h.get("achieved_occ_pct")
        if ach_occ is None:
            ach_occ = _pick_metric(m, "sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy")
        theo_occ = h.get("theoretical_occ_pct")
        if theo_occ is None:
            theo_occ = _pick_metric(m, "sm__maximum_warps_per_active_cycle_pct", "Theoretical Occupancy")
        regs = h.get("regs_per_thread")
        if regs is None:
            rv = _pick_metric(m, "launch__registers_per_thread", "Registers Per Thread")
            regs = int(rv) if rv is not None else None
        occ_s = f"{float(ach_occ):.1f}/{float(theo_occ):.1f}%" if (ach_occ is not None and theo_occ is not None) else "n/a"
        regs_s = str(regs) if regs is not None else "n/a"
        waves_s = f"{float(h['waves_per_sm']):.2f}" if h.get("waves_per_sm") is not None else "n/a"
        if h.get("mio_stall_pct") is not None and h.get("mio_stall_ratio") is not None:
            mio_s = f"{float(h['mio_stall_pct']):.1f}%({float(h['mio_stall_ratio']):.2f}x)"
        elif h.get("mio_stall_pct") is not None:
            mio_s = _fmt_pct(h.get("mio_stall_pct"))
        elif h.get("mio_stall_ratio") is not None:
            mio_s = f"{float(h['mio_stall_ratio']):.2f}x"
        else:
            mio_s = "n/a"
        kn = k["short_name"] if show_all else _compact_kname(k["short_name"], 64)
        bc_s = (
            f"{h['shared_bc_ld']}/{h['shared_bc_st']}"
            if h.get("shared_bc_st") is not None
            else str(h["shared_bc_ld"])
        )
        print(
            f"  [{k['launch_id']}] {kn} | {h['duration_us']}us"
            f" SM={_fmt_pct(h.get('sm_pct'))} DRAM={_fmt_pct(h.get('dram_pct'))}"
            f" TC={_fmt_pct(h.get('tensor_pct'))} L2={_fmt_pct(h.get('l2_hit_pct'))}"
            f" occ={occ_s} regs={regs_s} waves={waves_s} MIO={mio_s} BC={bc_s}"
        )
        if show_all and h.get("stall_top"):
            st_items = " ".join(f"{s['reason']}={float(s['pct']):.1f}%" for s in h["stall_top"])
            pcs_s = f" | mio_pcsamp={float(h['mio_pcsamp_pct']):.2f}%" if h.get("mio_pcsamp_pct") is not None else ""
            extra_m: list[str] = []
            if h.get("issue_active_pct") is not None:
                extra_m.append(f"issue={float(h['issue_active_pct']):.1f}%")
            if h.get("xu_pipe_pct") is not None:
                extra_m.append(f"xu={float(h['xu_pipe_pct']):.1f}%")
            if h.get("global_ld_bytes_per_sector") is not None:
                extra_m.append(f"ld_B/sec={float(h['global_ld_bytes_per_sector']):.1f}/32")
            if h.get("excessive_global_sectors_pct") is not None:
                extra_m.append(f"gl_exc={float(h['excessive_global_sectors_pct']):.1f}%")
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
                    print(f"      - [NCU RULE Est.{r['est_speedup_pct']:.1f}%] {r['rule']}: {r['description']}")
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
                    r_tags.append(f"{r['rule']}({r['est_speedup_pct']:.1f}%)")
                elif r.get("type") in ("OPT", "WRN") and r.get("rule"):
                    r_tags.append(r["rule"])
            parts: list[str] = []
            if d_tags:
                parts.append("diag: " + ", ".join(d_tags))
            if r_tags:
                parts.append("rules: " + ", ".join(r_tags))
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
        for w in (
            *(data.get("binary_spills") or []),
            *(data.get("sass_pipe_audit") or []),
            *(data.get("imad_wide_hi_warnings") or []),
            *(data.get("mufu_offload_warnings") or []),
            *(data.get("smem_byte_wide_warnings") or []),
        )
        if not w.get("display_name") and str(w.get("symbol") or "").startswith("_Z")
    ]
    dmap = _demangle_symbols(raw_syms) if raw_syms else {}

    def _w_name(w: dict[str, Any]) -> str:
        dn = str(w.get("display_name") or "").strip()
        if dn and not dn.startswith("_Z"):
            return dn
        sym = str(w.get("symbol") or dn)
        return dmap.get(sym, sym)

    if full:
        print(json.dumps(data.get("summary", {}), indent=2))
    else:
        print("AUDIT:", json.dumps(data.get("summary", {}), separators=(",", ":")))
    if data.get("binary_spills"):
        spills_f = [sp for sp in data["binary_spills"] if (not kpat or kpat.search(_w_name(sp)) or kpat.search(str(sp.get("symbol", ""))))]
        if spills_f:
            print(f"ERROR [SPILL_GATE_FAIL] ({len(spills_f)}):")
            for sp in spills_f[:eff_top]:
                raw_nm = _w_name(sp)
                sym = raw_nm if full else _compact_kname(raw_nm, 64)
                print(f"  {sym} | REG={sp['reg']} STACK={sp['stack']}B LOCAL={sp['local']}B")
    if data.get("source_ban_hits"):
        print(f"ERROR [BANNED_PATTERN_GATE_FAIL] ({len(data['source_ban_hits'])}):")
        for bh in data["source_ban_hits"][:min(eff_top, 15)]:
            print(f"  {bh['file']}:{bh['line']} | {bh['snippet'][:90]}")
    if data.get("fp_materialization_errors"):
        print(f"ERROR [FP_MATERIALIZATION_GATE_FAIL] ({len(data['fp_materialization_errors'])} mutable FP16/FP32 intermediate(s)):")
        seen_fixes: dict[str, str] = {}
        for e in data["fp_materialization_errors"][:eff_top]:
            decl_s = f"__shared__ {e['dtype']} {e['buffer']}" if e.get("storage") == "shared" else f"{e['dtype']}* {e['buffer']}"
            print(f"  [{e['error_code']}] {e['file']}:{e['line']} {decl_s}")
            if full:
                print(f"      MATH/BIT FIX -> {e['math_int_fix']}")
            else:
                seen_fixes.setdefault(e["error_code"], e["math_int_fix"])
        if not full:
            for code, fix in seen_fixes.items():
                print(f"  MATH/BIT FIX [{code}] -> {fix}")
    if data.get("verified_ozaki_fp32_boundaries"):
        ozs = data["verified_ozaki_fp32_boundaries"]
        if full:
            print(f"Verified OZAKI_FP32_BOUNDARY SMEM tiles ({len(ozs)}):")
            for b in ozs[:eff_top]:
                print(f"  {b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}")
        else:
            print(f"Verified OZAKI_FP32_BOUNDARY SMEM tiles: {len(ozs)} (inspect via --full)")
    if data.get("verified_fp32_boundaries"):
        fbnds = data["verified_fp32_boundaries"]
        if full:
            print(f"Verified FP32_BOUNDARY global buffers ({len(fbnds)}):")
            for b in fbnds[:eff_top]:
                print(f"  {b['file']}:{b['line']} {b['dtype']}* {b['buffer']} [reason={b['reason']}] proof={b['proof'][:90]}")
        else:
            print(f"Verified FP32_BOUNDARY global buffers: {len(fbnds)} (inspect via --full)")
    if data.get("verified_smem_byte_wide"):
        sbws = data["verified_smem_byte_wide"]
        if full:
            print(f"Verified SMEM_BYTE_WIDE_OK kernels ({len(sbws)}):")
            for b in sbws[:eff_top]:
                print(f"  {b['file']}:{b['line']} {_w_name(b)} (LDS.8={b['lds_byte_ops']} STS.8={b['sts_byte_ops']}) [reason={b['reason']}] proof={b['proof'][:90]}")
        else:
            print(f"Verified SMEM_BYTE_WIDE_OK kernels: {len(sbws)} (inspect via --full)")
    if full and data.get("source_smem_fp_scratch"):
        print(f"Small 1D __shared__ float scalar/scale scratch ({len(data['source_smem_fp_scratch'])}):")
        for b in data["source_smem_fp_scratch"][:eff_top]:
            print(f"  {b['file']}:{b['line']} __shared__ {b['dtype']} {b['buffer']}")
    elif full and data.get("source_fp_buffers"):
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
            more = f" +{len(dks)-8}" if len(dks) > 8 else ""
            print(f"Dead __global__ Kernels ({len(dks)}): {sample}{more}")
    if data.get("host_polling_loops"):
        hps = data["host_polling_loops"]
        sample = ", ".join(f"{hp['file']}:{hp['line']}" for hp in hps[:8])
        print(f"Host Polling / Sleep Loops ({len(hps)}): {sample}")
    if data.get("imad_wide_hi_warnings"):
        warns = [w for w in data["imad_wide_hi_warnings"] if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
        if warns:
            lim = eff_top if full else 5
            print(f"WARN [IMAD_WIDE_HI_CYCLE_TRADEOFF] ({len(warns)} kernel(s); 4.0c vs 1.0c FFMA; wired into manifest):")
            for w in warns[:lim]:
                raw_nm = _w_name(w)
                sym = raw_nm if full else _compact_kname(raw_nm, 56)
                print(f"  {sym} | IMAD.W/H={w['imad_wide_hi_ops']} ({w['imad_wide_hi_cycles']:.0f}c, {w['imad_wide_hi_share_pct']}%) vs FFMA={w['ffma_ops']}")
            if not full and len(warns) > lim:
                print(f"  ... (+{len(warns) - lim} more; pass --full)")
            print("  TRADEOFF -> 4.0c IMAD.W/H vs 1.0c FFMA: keep 1D scalar scaling in FFMA unless Δcyc < 0; replace `/3` with `(x*171)>>9`.")
    mwarns = [w for w in (data.get("mufu_offload_warnings") or []) if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
    if mwarns:
        lim = eff_top if full else 5
        n_high_m = sum(1 for w in mwarns if w.get("severity") == "HIGH")
        sev_hdr = f"HIGH={n_high_m}/{len(mwarns)}" if any("severity" in w for w in mwarns) else f"{len(mwarns)} kernel(s)"
        print(f"WARN [SASS_SFU_MUFU_OFFLOAD] SASS SFU/MUFU Offload Candidates ({sev_hdr}; pass --full for per-kernel advice; wired into manifest):")
        seen_tags: set[str] = set()
        for w in mwarns[:lim]:
            raw_nm = _w_name(w)
            sym = raw_nm if full else _compact_kname(raw_nm, 56)
            w_sev = "HIGH" if w.get("severity") == "HIGH" else ("MED " if w.get("severity") == "MEDIUM" else "")
            sev_pref = f"[{w_sev}] " if w_sev else ""
            bd_d = w.get("mufu_breakdown") or {}
            bd = ",".join(f"{k}={v}" for k, v in bd_d.items())
            f2i = int(w.get("scalar_f2i_i2f_ops") or 0)
            tags: list[str] = []
            if bd_d.get("EX2", 0) > 0 and bd_d.get("RCP", 0) > 0:
                tags.append("EX2+RCP->tanh")
            if bd_d.get("EX2", 0) > 0:
                tags.append("EX2")
            if bd_d.get("RCP", 0) > 0:
                tags.append("RCP")
            if bd_d.get("RSQ", 0) > 0:
                tags.append("RSQ")
            if f2i > 0:
                tags.append("VQ_MUFU")
            seen_tags.update(tags)
            tag_s = f" [{','.join(tags)}]" if tags else ""
            print(f"  {sev_pref}{sym} | MUFU={w['mufu_ops']}({bd}) {w['mufu_share_pct']}% | F2I/I2F={f2i}{tag_s}")
            if full:
                print(f"    -> {w['advice']}")
        if not full:
            if len(mwarns) > lim:
                print(f"  ... (+{len(mwarns) - lim} more; pass --full)")
            short_fixes: list[str] = []
            if "EX2+RCP->tanh" in seen_tags:
                short_fixes.append("EX2+RCP: tanh.approx (+86.8%)")
            if "EX2" in seen_tags:
                short_fixes.append("EX2: Cody-Waite 0x4B400000 (+46.3%, 0 F2I)")
            if "RCP" in seen_tags:
                short_fixes.append("RCP: 0x7EF311C2u+2NR (+46.7%)")
            if "RSQ" in seen_tags:
                short_fixes.append("RSQ: 0x5F375A86u+2NR (+23.1%)")
            if "VQ_MUFU" in seen_tags:
                short_fixes.append("VQ_MUFU: F2IP/I2FP or +12582912.0f")
            if short_fixes:
                print("  OFFLOAD -> " + " | ".join(short_fixes))
    bwarns = [w for w in (data.get("smem_byte_wide_warnings") or []) if (not kpat or kpat.search(_w_name(w)) or kpat.search(str(w.get("symbol", ""))))]
    if bwarns:
        lim = eff_top if full else 5
        print(f"WARN [SMEM_BYTE_WIDE_ACCESS] Byte-wide SMEM LDS.S8/U8/STS.U8 ({len(bwarns)} kernel(s); 4x lower BW + bank conflicts; BAN-11):")
        for w in bwarns[:lim]:
            raw_nm = _w_name(w)
            sym = raw_nm if full else _compact_kname(raw_nm, 56)
            err_s = f" [ANNOTATION REJECTED: {w['annotation_error']}]" if w.get("annotation_error") else ""
            print(f"  {sym} | LDS.8={w['lds_byte_ops']} STS.8={w['sts_byte_ops']}{err_s}")
        if not full and len(bwarns) > lim:
            print(f"  ... (+{len(bwarns) - lim} more; pass --full)")
        print("  FIX -> Pack 4x int8 into uint32_t (LDS.32 + PRMT/dp4a) or 16x int8 into uint4/LDSM.x4 (LDS.128) with XOR swizzle or +4B/+16B pad (or annotate proven regressions/cold repacks with `// SMEM_BYTE_WIDE_OK(reason=..., proof=<numeric >=20 chars>)`).")
    if full and data.get("sass_pipe_audit"):
        pipe_rows = [r for r in data["sass_pipe_audit"] if (not kpat or kpat.search(_w_name(r)) or kpat.search(str(r.get("symbol", ""))))]
        if pipe_rows:
            print(f"\nSASS Pipe-Cycle Breakdown (top {eff_top}):")
            for r in pipe_rows[:eff_top]:
                sym = _w_name(r)
                print(
                    f"  {sym} | est_cyc={r['est_pipe_cycles']:.0f} "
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
        rec_tag = ""
        if full:
            if rec.get("try"):
                rec_tag += f" | TRY: {', '.join(rec['try'][:2])}"
            if rec.get("avoid"):
                rec_tag += f" | AVOID: {rec['avoid'][0]}"
            title = f["title"]
        else:
            if rec.get("try"):
                rec_tag += f" | TRY:{rec['try'][0]}"
            title = str(f["title"])
            if len(title) > 95:
                title = title[:92] + "..."
        print(f"  {f['id']} [{f['severity']:4s}] {imp} | {f['category']:20s} | {title}{rec_tag}")


def _print_recipes(rows: list[dict[str, Any]], total: int) -> None:
    print(f"Matched {len(rows)} recipe(s) (corpus={total}):")
    for r in rows:
        sc = f" score={r['bm25_score']}" if "bm25_score" in r else ""
        print(f"  [{r['verdict']:11s}] [{r['backend']:10s}] {r['op']:26s} | {r['bottleneck']:24s} | {r['id']}{sc}")
        desc = r.get("snippet") or r["hook"]
        print(f"      -> {desc[:165]}")


def _print_headroom(h: dict[str, Any]) -> None:
    if h.get("mode") == "ncu_only":
        lo = h.get("local_optimum_kernels") or []
        print(f"Per-Kernel Roofline Headroom (ncu-only, no --nsys timeline) | Verdict: {h.get('verdict', 'n/a')}")
        print(
            f"  Attainable={h.get('attainable_pct')}% | NCU-Cov={h.get('ncu_coverage_pct')}% | "
            f"LowCeilingAlert={h.get('false_saturation_alert')} | Kernels={len(h.get('per_kernel_roofline') or [])}"
        )
        if lo:
            print(f"  Below-50% Ceiling: {', '.join(str(x) for x in lo[:6])}")
        if h.get("note"):
            print(f"  Note: {h['note']}")
        for w in h.get("warnings", []):
            print(f"  [WARN] {w}")
        return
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
        _print_headroom(rep["headroom"])
    plan_lim = 8 if full else 5
    anti_lim = 6 if full else 3
    if rep.get("top_action_plan"):
        print("\nTop Action Plan:")
        for idx, act in enumerate(rep["top_action_plan"][:plan_lim], 1):
            imp = f"{act['combined_impact_ms']:6.2f}ms" if act["combined_impact_ms"] > 0 else " static "
            hook_s = act["hook"][:165] if full else act["hook"][:95]
            lw = f" [{act['ledger_warning']}]" if act.get("ledger_warning") else ""
            print(f"  {idx}. [T{act['best_tier']} {act['verdict']:4s}] {imp} ({','.join(act['findings'][:4])}) {act['id']} — {hook_s}{lw}")
    if rep.get("ledger_warnings"):
        print("\nPrior Hypothesis Ledger Warnings (do NOT repeat without meeting revisit_when):")
        for lw in rep["ledger_warnings"][: (20 if full else 5)]:
            print(f"  [!] {lw['code']} {lw['hypothesis_id']}: {lw['summary']} | revisit_when: {lw['revisit_when']}")
    if rep.get("top_anti_traps"):
        print("\nTop ANTI Traps:")
        for a in rep["top_anti_traps"][:anti_lim]:
            hook_s = a["hook"][:155] if full else a["hook"][:90]
            print(f"  ! ({','.join(a['findings'][:4])}) {a['id']} — {hook_s}")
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
        top_ids = " ".join(a["id"] for a in rep["top_action_plan"][:3])
        print(f"\nRead full recipes: python3 gpu_diag.py recipes --read {top_ids}")


def _print_ptxas_matrix(data: dict[str, Any], full: bool = False, kernel_regex: str | None = None) -> None:
    from gpu_diag_lib.ptxas_tool import _demangle_inline_text
    kpat = re.compile(kernel_regex) if kernel_regex else None
    all_rows = data.get("rows") or []
    rows = [r for r in all_rows if (not kpat or kpat.search(str(r.get("kernel", ""))) or kpat.search(str(r.get("kernel_mangled", ""))))]
    failures = [_demangle_inline_text(str(f)) for f in (data.get("failures") or [])]
    if kpat:
        failures = [f for f in failures if kpat.search(f)]
    status = "PASS" if data.get("passed") else f"FAIL ({len(failures)} failure(s))"

    def _fmt_row(r: dict[str, Any]) -> str:
        raw_k = _demangle_inline_text(str(r["kernel"]))
        kn = raw_k if full else _compact_kname(raw_k, 48)
        viol = f" [FAIL: {','.join(r['violations'])}]" if r.get("violations") else ""
        adv_warns = list(r.get("sync_warnings") or []) + list(r.get("icache_warnings") or [])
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
        return

    # Compact per-arch rollup (prevents 200..1200-row token floods on multi-kernel TUs)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arch.setdefault(str(r.get("arch", "?")), []).append(r)
    print(
        f"PTXAS Cross-Rung Matrix: {data.get('source')} | {status} | "
        f"{data.get('row_count', len(rows))} row(s) across {len(by_arch)} arch(s) (compact; pass --full for all rows)"
    )
    for arch, arows in by_arch.items():
        max_reg = max((int(r.get("regs", 0)) for r in arows), default=0)
        max_stk = max((int(r.get("stack_bytes", 0)) for r in arows), default=0)
        tot_spl_st = sum(int(r.get("spill_stores", 0)) for r in arows)
        tot_spl_ld = sum(int(r.get("spill_loads", 0)) for r in arows)
        max_smem = max((int(r.get("static_smem_bytes", 0)) for r in arows), default=0)
        min_occ = min((float(r.get("occupancy_pct", 0.0)) for r in arows), default=0.0)
        n_fail = sum(1 for r in arows if r.get("violations"))
        print(
            f"  {arch:7s} | kernels={len(arows):3d} | max_reg={max_reg:3d} | max_stk={max_stk:3d}B | "
            f"spl={tot_spl_st}/{tot_spl_ld} | max_smem={max_smem:6d}B | min_occ={min_occ:4.1f}% | fails={n_fail}"
        )
    failing_rows = [r for r in rows if r.get("violations")]
    if failing_rows:
        def _viol_prio(r: dict[str, Any]) -> int:
            vs = ",".join(str(v) for v in (r.get("violations") or []))
            if "COMPILE_FAILED" in vs:
                return 0
            if any(k in vs for k in ("STACK(", "SPILL(", "SASS_SPILL", "SHFL_TRAMPOLINE_SPILL")):
                return 1
            return 2

        ordered = sorted(failing_rows, key=lambda r: (_viol_prio(r), str(r.get("arch", ""))))
        picked: list[dict[str, Any]] = []
        picked_ids: set[int] = set()
        # Pass 1: always include high-priority failures (COMPILE_FAILED / STACK / SPILL) first
        for r in ordered:
            if _viol_prio(r) <= 1 and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
        # Pass 2: guarantee >=1 failing row per distinct failing arch
        seen_archs = {str(r.get("arch", "")) for r in picked}
        for r in ordered:
            if id(r) in picked_ids:
                continue
            ar = str(r.get("arch", ""))
            if ar not in seen_archs and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
                seen_archs.add(ar)
        # Pass 3: fill remaining slots up to 12 in original priority order
        for r in ordered:
            if id(r) not in picked_ids and len(picked) < 12:
                picked.append(r)
                picked_ids.add(id(r))
        for r in picked:
            print(_fmt_row(r))
        if len(failing_rows) > len(picked):
            print(f"  ... (+{len(failing_rows) - len(picked)} more failing row(s); pass --full or inspect JSON)")
        compile_fails = [fl for fl in failures if "COMPILE_FAILED" in str(fl)]
        for fl in compile_fails[:6]:
            print(f"  [FAIL] {fl}")
    elif failures:
        for fl in failures[:10]:
            print(f"  [FAIL] {fl}")


def _print_faial(data: dict[str, Any], full: bool = False) -> None:
    cw_list = data.get("cost_warnings") or []
    if not data.get("passed"):
        status = f"FAIL ({len(data.get('failures') or [])} failure(s))"
    elif cw_list:
        status = f"WARN ({len(cw_list)} cost warning(s))"
    else:
        status = "PASS"
    meta = data.get("ast_meta") or {}
    dk = data.get("docker") or {}
    fold_s = f" | folded={meta.get('folded_constants', 0)}" if data.get("fold_constexpr") else ""
    dk_s = f" | docker={dk.get('reuse_mode')}{'(reused)' if dk.get('container_reused') else ''}" if dk else ""
    print(f"Faial ({data.get('mode')}): {data.get('source')} | {status} | kernels={len(data.get('kernels_analyzed') or [])}{fold_s}{dk_s}")
    drf = data.get("drf")
    if drf:
        print(f"  DRF: {drf['verdict']} ({drf['elapsed_ms']}ms, rc={drf['exit_code']}, kernels={len(drf.get('kernels') or [])})")
    for m, cr in (data.get("cost") or {}).items():
        sym_n = int(cr.get("symbolic_nonzero_count") or 0)
        max_v = cr.get("max_numeric_cost")
        cost_disp = f"max={max_v}+symbolic({sym_n})" if (sym_n > 0 and max_v is not None) else (f"symbolic({sym_n})" if sym_n > 0 else f"max={max_v}")
        print(f"  COST[{m}]: {cr['verdict']} ({cost_disp}, {cr['elapsed_ms']}ms, kernels={len(cr.get('kernels') or [])})")
        if full:
            for kc in cr.get("kernels") or []:
                extra = ""
                if kc.get("hardware_warp_size"):
                    extra += f" [hw_ws={kc['hardware_warp_size']}, raw_ws32={kc.get('raw_ws32_cost')}]"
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


def _print_docker_report(data: dict[str, Any], full: bool = False) -> None:
    kind = data.get("kind")
    if kind == "docker_status":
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
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _print_sanitize(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL (total_errors={data.get('total_errors')})"
    print(f"Compute-Sanitizer (4-tool): {status} | cmd={' '.join(data.get('command') or [])[:80]}")
    for tname, tr in (data.get("tools") or {}).items():
        st = "PASS" if tr.get("passed") else f"FAIL(err={tr.get('errors')},rc={tr.get('exit_code')})"
        print(f"  {tname:10s}: {st} ({tr.get('elapsed_ms')}ms)")
        if full or not tr.get("passed"):
            for s in tr.get("sample_errors") or []:
                print(f"    {s[:140]}")


def _print_hygiene(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({len(data.get('violations') or [])} violation(s))"
    print(f"CUDA Hygiene ({data.get('files_checked')} files): {status} | {json.dumps(data.get('summary') or {}, separators=(',', ':'))}")
    if full:
        for fs in data.get("file_stats") or []:
            print(f"  {fs['file']:32s} LOC={fs['loc']:4d}/{fs['limit']:4d} non_ascii={fs['non_ascii_lines']} arch_if={fs['arch_ifdef_lines']} bans={fs['ban_hits']}")
    for v in (data.get("violations") or [])[: (100 if full else 12)]:
        print(f"  [{v['severity']:6s}] {v['rule']} {v['file']}:{v['line']} | {v['snippet'][:110]}")
    nrec = data.get("naming_recommendations") or {}
    n_items = nrec.get("items") or []
    if n_items:
        lim_n = 50 if full else 6
        print(
            f"Naming Recommendations (ADVISORY ONLY, non-blocking; ask user before renaming; {len(n_items)} item(s)):"
        )
        scheme = nrec.get("recommended_scheme") or {}
        if scheme.get("kernels"):
            print(
                f"  Scheme: {scheme['kernels']} | dirs: arch/, rungs/r<N>_<arch>.cu, attn/, gemm/, ssm/, epilogue/, gather/, core/ "
                "| op tokens: attn/kv/gemm/gemv/syrk/imma/dp4a/moe/gdn/ssm/epi/rmsnorm/argmax/ldlq/fisher/adamw/quant/gather/graph"
            )
        for it in n_items[:lim_n]:
            snip = it["snippet"] if full else it["snippet"][:180]
            print(f"  [ADV   ] {it['rule']} {it['file']}:{it['line']} | {snip}")
        if not full and len(n_items) > lim_n:
            print(f"  ... (+{len(n_items) - lim_n} more advisory naming item(s); pass --full)")


def _print_sync_check(data: dict[str, Any], full: bool = False) -> None:
    status = "PASS" if data.get("passed") else f"FAIL ({data.get('cta_barrier_divergence_count', 0)} CTA div, {data.get('warp_collective_warning_count', 0)} warp warn)"
    print(
        f"Sync Check (LLVM UniformityAnalysis, {data.get('arch', '?')}): {data.get('source')} | {status} | "
        f"funcs={data.get('functions_analyzed', 0)} ({data.get('elapsed_ms', 0)}ms)"
    )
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
    print(
        f"SASS Verify: {data.get('binary')} | {status} | funcs={data.get('matched_function_count', 0)} "
        f"insns={data.get('total_insns_scanned', 0)}"
    )
    for c in data.get("checks") or []:
        st = "PASS" if c.get("passed") else "FAIL"
        req_hits = {k: v for k, v in {**(c.get("require_any_hits") or {}), **(c.get("require_all_hits") or {})}.items() if v > 0}
        forb_hits = {k: v for k, v in (c.get("forbid_any_hits") or {}).items() if v > 0}
        extra = f" req={req_hits}" if req_hits else ""
        if forb_hits:
            extra += f" FORBID={forb_hits}"
        print(f"  [{st:4s}] {c['method']}{extra}")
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
        f"doc_mismatch={st.get('doc_count_mismatches', 0)} portability={st.get('portability_violations', 0)}"
    )
    for e in (data.get("errors") or [])[: (200 if full else 15)]:
        print(f"  [ERR] {e}")
    for w in (data.get("warnings") or [])[: (50 if full else 5)]:
        print(f"  [WARN] {w}")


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
            print(
                f"{r['layer']:>5} {r['experts']:>5} {r['slots']:>5} {r['effective_experts']:>7.1f} "
                + " ".join(f"{r[k] * 100:>6.1f}%" for k in policies)
            )
    agg = data.get("all") or {}
    print(f"{'ALL':>5} {'':>5} {'':>5} {'':>7} " + " ".join(f"{agg.get(k, 0.0) * 100:>6.1f}%" for k in policies))
    print(
        f"  moves/tok (all layers): lru={agg.get('lru_moves_per_token')}, "
        f"heat={agg.get('heat_moves_per_token')}, belady={agg.get('belady_moves_per_token')}"
    )
    print(
        f"  static - random = {data.get('static_minus_random_pts'):+.2f} pts | "
        f"live headroom (belady - heat) = {data.get('live_cache_headroom_pts'):+.2f} pts"
    )
    print(f"  Hint: {data.get('hint')}")


def _print_ablate(data: dict[str, Any], full: bool = False) -> None:
    ch = data.get("champion") or {}
    st = ch.get("stats") or {}
    status = "ALL_HELPED" if data.get("all_helped") else f"REVIEW_NEEDED (harmful/noop={len(data.get('harmful_or_noop') or [])}, failed={len(data.get('failed_variants') or [])})"
    print(
        f"Single-Method Ablation: {status} | champion={ch.get('median_ms')} ms "
        f"(cv={st.get('robust_cv_pct')}%, iters={data.get('iters')}, noise={data.get('noise_threshold_pct')}%)"
    )
    for a in data.get("attributions") or []:
        if a.get("status") == "FAILED":
            print(f"  [FAILED    ] {a['method']:28s} | {a.get('error', '')[:100]}")
            continue
        fl = f" [{a['flag']}]" if a.get("flag") else ""
        print(
            f"  [{a['status']:10s}] {a['method']:28s} | ablated={a['ablated_ms']:8.3f} ms | "
            f"attr={a['attribution_ms']:+8.3f} ms ({a['attribution_pct']:+6.2f}%){fl}"
        )
        if full and a.get("stats"):
            ast = a["stats"]
            print(f"               cv={ast.get('robust_cv_pct')}% spread={ast.get('spread_pct')}% bimodal={ast.get('bimodal')}")


def _print_proof_packet(data: dict[str, Any], full: bool = False) -> None:
    git = data.get("git") or {}
    print(
        f"Proof Packet ({data.get('schema_version')}): status={str(data.get('status')).upper()} | "
        f"workload={data.get('workload')} | git={str(git.get('commit_sha', '?'))[:12]} dirty={git.get('dirty')}"
    )
    print(f"  Claim: {data.get('claim')}")
    for g in data.get("gates") or []:
        st = "PASS" if g.get("passed") else "FAIL"
        req = "*" if g.get("required_for_verdict") else " "
        print(f"  [{st:4s}]{req} {g['name']:28s} | {g.get('detail', '')}")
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
            print(f"\n=== RECIPE: {rc['id']} ===\n{rc['content'][:2000]}")
    elif data.get("top_try_recipes"):
        top_ids = " ".join(data["top_try_recipes"][:3])
        print(f"  Read recipes:     python3 gpu_diag.py recipes --read {top_ids}")


def _print_sass_inspect(data: dict[str, Any], top: int = 25, full: bool = False) -> None:
    funcs = data.get("functions") or []
    eff_top = 10_000 if full else top
    print(
        f"SASS Inspect: {data.get('binary')} | matched={data.get('matched_function_count', len(funcs))} function(s)"
        + (f" | kernel={data['kernel_regex']}" if data.get("kernel_regex") else "")
        + (f" | grep={data['grep_regex']}" if data.get("grep_regex") else "")
    )
    for fn in funcs[:eff_top]:
        kn = fn["demangled"] if full else _compact_kname(fn["demangled"], 72)
        regs = fn.get("regs")
        stk = fn.get("stack_bytes")
        smem = fn.get("smem_bytes")
        bar = fn.get("barriers")
        insns = fn.get("insn_count")
        res_s = (
            f"reg={regs if regs is not None else '?'} stk={stk if stk is not None else '?'}B "
            f"smem={smem if smem is not None else '?'}B bar={bar if bar is not None else '?'}"
            + (f" insns={insns}" if insns is not None else "")
        )
        print(f"  {kn} | {res_s}")
        ops = {k: v for k, v in (fn.get("opcodes") or {}).items() if v}
        if ops:
            op_s = " ".join(f"{k}={v}" for k, v in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0]))[: (30 if full else 12)])
            print(f"    opcodes: {op_s}")
        gmatches = fn.get("grep_matches") or []
        if gmatches:
            lim = 200 if full else 30
            for gm in gmatches[:lim]:
                mark = ">" if gm.get("is_match") else " "
                print(f"    {mark} [{gm['index']:4d}] {gm['address']} {gm['line']}")
            if len(gmatches) > lim:
                print(f"    ... (+{len(gmatches) - lim} more matched/context lines; pass --full)")
    if not full and len(funcs) > eff_top:
        print(f"  ... (+{len(funcs) - eff_top} more functions; pass --full or --top N)")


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
        payload = _project_dot_fields(data, fields) if fields else data
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    kind = data.get("kind")
    if not kind and "findings" in data and "manifest_sha256" in data:
        kind = "manifest"
    expand_all = show_all or (section is not None and section.strip().lower() == "all")
    eff_top = 10_000 if expand_all else top
    if kind == "nsys":
        _print_nsys_summary(data, top=eff_top, full=expand_all)
        if expand_all:
            if data.get("memcpy_summary"):
                print("\nMemcpy Summary:")
                for mc in data["memcpy_summary"]:
                    print(f"  {mc}")
            if data.get("runtime_sync_apis"):
                print("\nRuntime Sync/API Summary:")
                for api in data["runtime_sync_apis"]:
                    print(f"  {api}")
    elif kind == "ncu":
        _print_ncu_summary(data, top=eff_top, show_all=expand_all, kernel_regex=kernel_regex)
    elif kind in ("sass_stalls", "sass_conflicts"):
        _print_sass_stalls(data, top=(20 if expand_all else min(top, 10)), full=expand_all, kernel_regex=kernel_regex)
    elif kind == "manifest":
        sevs = {s.strip().upper() for s in severity.split(",") if s.strip()} if severity else None
        _print_manifest(data, top=(None if expand_all else top), severities=sevs, category_substr=category, full=expand_all)
    elif kind == "advice":
        _print_advice(data, full=expand_all)
    elif kind == "headroom":
        _print_headroom(data)
    elif kind == "audit":
        _print_audit_summary(data, top=eff_top, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "ptxas_matrix":
        _print_ptxas_matrix(data, full=expand_all, kernel_regex=kernel_regex)
    elif kind == "faial":
        _print_faial(data, full=expand_all)
    elif kind == "sanitize":
        _print_sanitize(data, full=expand_all)
    elif kind == "hygiene":
        _print_hygiene(data, full=expand_all)
    elif kind == "sync_check":
        _print_sync_check(data, full=expand_all)
    elif kind == "triage":
        _print_triage(data, full=expand_all)
    elif kind == "sass_verify":
        _print_sass_verify(data, full=expand_all)
    elif kind == "sass_inspect":
        _print_sass_inspect(data, top=eff_top, full=expand_all)
    elif kind == "kb_lint":
        _print_kb_lint(data, full=expand_all)
    elif kind == "route_sim":
        _print_route_sim(data, full=expand_all)
    elif kind == "ablate":
        _print_ablate(data, full=expand_all)
    elif kind == "proof_packet":
        _print_proof_packet(data, full=expand_all)
    elif kind in ("docker_status", "docker_build", "docker_ensure", "docker_warm", "docker_down", "docker_prune"):
        _print_docker_report(data, full=expand_all)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _write_json_with_hint(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    kind = data.get("kind", "json")
    print(f"[gpu_diag] Wrote {out_path} (kind={kind}). Inspect via: python3 gpu_diag.py show {out_path}", file=sys.stderr)


