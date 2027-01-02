"""CLI formatters for formal verification (ptxas, faial, sanitize, hygiene, sync, sass), KB lint, and codegen."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..ptxas_tool import _demangle_inline_text
from .common import _kname, _print_kb_guidance, _print_more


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
