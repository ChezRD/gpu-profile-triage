"""CLI formatter for CUDA `audit` and Intel Xe `xe-audit` (with TOML-driven Xe section renderer)."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from ..config_loader import load_xe_audit_checks_cfg
from ..ptxas_tool import _demangle_symbols
from .common import _MUFU_OFFLOAD_FIXES, _kname, _print_kb_guidance, _print_more

_XE_ISA_CLI_SPECS: tuple[dict[str, Any], ...] = tuple(
    dict(c) for c in (load_xe_audit_checks_cfg().get("isa_checks") or ()) if not c.get("cli_skip")
)
_DEMANGLE_SECTIONS: tuple[str, ...] = (
    "binary_spills",
    "sass_pipe_audit",
    "imad_wide_hi_warnings",
    "mufu_offload_warnings",
    "smem_byte_wide_warnings",
    "divergent_ldc_warnings",
    "half_zero_imma_k32_warnings",
    "atom_discard_warnings",
    "accidental_fp64_warnings",
    "scalar_ldg_stg_warnings",
    "scalar_f2i_i2f_warnings",
    *(str(c["result_key"]) for c in _XE_ISA_CLI_SPECS),
    "xe_coissue_opportunities",
)


def _print_audit_summary(data: dict[str, Any], top: int = 15, full: bool = False, kernel_regex: str | None = None) -> None:
    eff_top = 10_000 if full else top
    kpat = re.compile(kernel_regex) if kernel_regex else None
    raw_syms = [
        str(w.get("symbol") or "")
        for sec in _DEMANGLE_SECTIONS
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

    for spec in _XE_ISA_CLI_SPECS:
        rows = _filter_w(str(spec["result_key"]))
        if not rows:
            continue
        lvl = str(spec.get("cli_level") or "WARN")
        tag = str(spec["cli_tag"])
        title = str(spec["cli_title"]).format(n=len(rows))
        print(f"{lvl} [{tag}] {title}")
        row_fmt = str(spec["cli_row_fmt"])
        for w in rows[:lim]:
            ctx = {
                "spill_mem_bytes": 0,
                "atomic_icas_ugm_ops": 0,
                "atomic_icas_slm_ops": 0,
                "swsb_sync_all": 0,
                **w,
                "swsb_sync_pct": round(100.0 * float(w.get("swsb_sync_ratio") or 0.0), 1),
            }
            print(f"  {_kname(_w_name(w), full, 56)} | {row_fmt.format(**ctx)}")
        _print_more(len(rows), lim, full)
        if spec.get("cli_fix"):
            print(f"  FIX -> {spec['cli_fix']}")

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
