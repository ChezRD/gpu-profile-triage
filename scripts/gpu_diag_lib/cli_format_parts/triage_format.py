"""CLI formatters for profiling traces, hotspots, triage, headroom, advice, ablation, and proof packets."""
from __future__ import annotations

import re
from typing import Any

from ..ncu_analyzer import _pick_metric
from .common import _fmt_pct, _kname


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
            op_s = f", sh_exc: LDGSTS={op_sp['ldgsts_pct']:.1f}%/non-LDGSTS={int(op_sp.get('non_ldgsts') or 0)}"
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
