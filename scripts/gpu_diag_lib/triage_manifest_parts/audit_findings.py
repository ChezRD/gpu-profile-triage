"""CUDA & Intel Xe audit finding extraction for triage manifests (Xe rules from `config/triage_xe_rules.toml`)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config_loader import load_triage_xe_rules_cfg
from ..parsing import _compact_kname
from ..ptxas_tool import _demangle_symbols

_XE_RULES_CFG = load_triage_xe_rules_cfg()
_XE_ISA_FINDING_SPECS: tuple[dict[str, Any], ...] = tuple(dict(x) for x in (_XE_RULES_CFG.get("xe_isa_findings") or ()))
_XE_SRC_TRAP_SPECS: tuple[dict[str, Any], ...] = tuple(dict(x) for x in (_XE_RULES_CFG.get("xe_source_trap_findings") or ()))
_XE_SRC_TRAP_CODES: frozenset[str] = frozenset(str(x["code"]) for x in _XE_SRC_TRAP_SPECS)


def _collect_xe_audit_findings(
    audit_data: dict[str, Any],
    add: Callable[[str, str, float, str, dict[str, Any]], None],
) -> None:
    if audit_data.get("xe_private_mem_warnings"):
        xs = audit_data["xe_private_mem_warnings"]
        max_priv = max(int(x.get("private_mem_bytes") or 0) for x in xs)
        add(
            "AUDIT_XE_PRIVATE_MEM",
            "HIGH" if max_priv >= 256 else "MEDIUM",
            0.0,
            f"Intel Xe per-thread private/scratch memory (.ze_info private_size > 0, max={max_priv}B/thr) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
            {"kernels": xs[:15]},
        )
    for spec in _XE_ISA_FINDING_SPECS:
        xs = audit_data.get(str(spec["audit_key"]))
        if not xs:
            continue
        ev_key = str(spec["evidence_key"])
        sample = ", ".join(str(x.get("display_name") or "") for x in xs[:4]) if ev_key == "kernels" else ""
        title = str(spec["title_template"]).format(n=len(xs), sample=sample)
        add(str(spec["category"]), str(spec["severity"]), 0.0, title, {ev_key: xs[:15]})
    if audit_data.get("xe_source_traps"):
        xs = audit_data["xe_source_traps"]
        by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
        other_hits: list[dict[str, Any]] = []
        for x in xs:
            c = str(x.get("code") or "")
            if c in _XE_SRC_TRAP_CODES:
                by_code[c].append(x)
            else:
                other_hits.append(x)
        for spec in _XE_SRC_TRAP_SPECS:
            hits = by_code.get(str(spec["code"]))
            if not hits:
                continue
            loc = f"{hits[0]['file']}:{hits[0]['line']}"
            title = str(spec["title_template"]).format(n=len(hits), loc=loc)
            add(str(spec["category"]), str(spec["severity"]), 0.0, title, {"hits": hits[:15]})
        if other_hits:
            add(
                "AUDIT_XE_SOURCE_TRAP",
                "MEDIUM",
                0.0,
                f"Intel Xe driver/compiler source trap ({len(other_hits)} site(s)): {other_hits[0]['code']} at {other_hits[0]['file']}:{other_hits[0]['line']}",
                {"hits": other_hits[:15]},
            )


def _collect_audit_findings(
    audit_data: dict[str, Any],
    _match_nsys_name: Callable[[str], tuple[str, float, float]],
    add: Callable[[str, str, float, str, dict[str, Any]], None],
    *,
    group_similar: bool,
) -> None:
    if audit_data and audit_data.get("kind") == "intel_cpu_audit":
        if audit_data.get("spills"):
            xs = audit_data["spills"]
            add(
                "AUDIT_INTEL_CPU_STACK_SPILL",
                "HIGH",
                0.0,
                f"Intel OpenCL CPU x86 stack spills in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("scalar_fallback_warnings"):
            xs = audit_data["scalar_fallback_warnings"]
            add(
                "AUDIT_INTEL_CPU_SCALAR_FALLBACK",
                "HIGH",
                0.0,
                f"Intel OpenCL CPU scalar FP fallback (auto-vectorization collapse) in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("gather_warnings"):
            xs = audit_data["gather_warnings"]
            add(
                "AUDIT_INTEL_CPU_VPGATHER",
                "MEDIUM",
                0.0,
                f"Intel OpenCL CPU x86 vpgather/vgather in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("div_storm_warnings"):
            xs = audit_data["div_storm_warnings"]
            add(
                "AUDIT_INTEL_CPU_DIV_STORM",
                "MEDIUM",
                0.0,
                f"Intel OpenCL CPU x86 div/sqrt storm in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("double_pumped_avx512_warnings"):
            xs = audit_data["double_pumped_avx512_warnings"]
            add(
                "AUDIT_AMD_DOUBLE_PUMPED_AVX512_OVERHEAD",
                "MEDIUM",
                0.0,
                f"AMD double-pumped 2x256b AVX-512 cross-lane zmm overhead (without zmm16..31/VNNI win) in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("bmi2_microcode_warnings"):
            xs = audit_data["bmi2_microcode_warnings"]
            add(
                "AUDIT_AMD_ZEN_BMI2_MICROCODE_TRAP",
                "HIGH",
                0.0,
                f"AMD Zen 1/2 BMI2 pdep/pext microcode trap (66x-125x slower than SWAR) in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("scalar_libm_warnings"):
            xs = audit_data["scalar_libm_warnings"]
            add(
                "AUDIT_CPU_SCALAR_LIBM_CLIFF",
                "HIGH",
                0.0,
                f"Scalar libm call (expf/logf/tanhf@plt; 19x slower on Zen 4) inside vector kernel in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("vnni_missed_warnings"):
            xs = audit_data["vnni_missed_warnings"]
            add(
                "AUDIT_CPU_VNNI_AUTO_VEC_MISS",
                "MEDIUM",
                0.0,
                f"VNNI-capable CPU fell back to byte-widening (vpmov[sz]xb[wd]) without vpdpbusd (up to 4.1x slower) in {len(xs)} kernel(s): {', '.join(x['kernel'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        return
    if audit_data:
        # Batch-demangle all audit kernel symbols lacking `display_name` (spills, MUFU, IMAD, SMEM byte-wide)
        spills = audit_data.get("binary_spills", [])
        mufu_warns_raw = audit_data.get("mufu_offload_warnings") or []
        imad_warns_raw = audit_data.get("imad_wide_hi_warnings") or []
        smem_bw_warns_raw = audit_data.get("smem_byte_wide_warnings") or []
        raw_mangled = [
            str(x.get("symbol") or "")
            for x in (*spills, *mufu_warns_raw, *imad_warns_raw, *smem_bw_warns_raw)
            if not x.get("display_name") and str(x.get("symbol") or "").startswith("_Z")
        ]
        fallback_dmap = _demangle_symbols(raw_mangled) if raw_mangled else {}

        def _audit_display_name(item: dict[str, Any]) -> str:
            dn = str(item.get("display_name") or "").strip()
            if dn and not dn.startswith("_Z"):
                return dn
            sym = str(item.get("symbol") or dn).strip()
            return fallback_dmap.get(sym, sym)

        if group_similar and len(spills) > 5:
            sample = ", ".join(f"{_audit_display_name(sp)}(S={sp['stack']}B)" for sp in spills[:5])
            add("AUDIT_SPILL", "HIGH", 0.0, f"Binary register spills ({len(spills)} kernels): {sample} +{len(spills)-5} more", {"spills": spills})
        else:
            for sp in spills:
                add("AUDIT_SPILL", "HIGH", 0.0, f"Binary register spill: {_audit_display_name(sp)} (STACK={sp['stack']}B, LOCAL={sp['local']}B, REG={sp['reg']})", sp)
        if audit_data.get("source_ban_hits"):
            add("AUDIT_BANNED", "HIGH", 0.0, f"ERROR [PURE-INT GATE]: Banned source pattern hits: {len(audit_data['source_ban_hits'])}", {"hits": audit_data["source_ban_hits"][:15]})
        fp_errs = audit_data.get("fp_materialization_errors") or []
        if fp_errs:
            by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for e in fp_errs:
                by_code[e["error_code"]].append(e)
            for code, rows in sorted(by_code.items()):
                bufs = sorted({r["buffer"] for r in rows})
                locs = [f"{r['file']}:{r['line']}({r['buffer']})" for r in rows[:8]]
                add(
                    f"AUDIT_{code}",
                    "HIGH",
                    0.0,
                    f"ERROR [PURE-INT GATE / {code}]: {len(rows)} mutable FP16/FP32 materialization(s) ({', '.join(bufs[:6])}) -> {rows[0]['math_int_fix'][:170]}",
                    {
                        "error_code": code,
                        "count": len(rows),
                        "locations": locs,
                        "math_int_fix": rows[0]["math_int_fix"],
                        "entries": rows[:20],
                    },
                )
        elif audit_data.get("source_fp_buffers"):
            bufs = sorted({b["buffer"] for b in audit_data["source_fp_buffers"]})
            n_decls = len(audit_data["source_fp_buffers"])
            add(
                "AUDIT_FP_BUFFERS",
                "MEDIUM",
                0.0,
                f"Read-only/scale FP device buffers declared ({n_decls} decls / {len(bufs)} unique): {', '.join(bufs[:12])}",
                {"buffers": audit_data["source_fp_buffers"][:25]},
            )
        if audit_data.get("dead_global_kernels"):
            add("AUDIT_DEAD_CODE", "MEDIUM", 0.0, f"Unused __global__ kernels ({len(audit_data['dead_global_kernels'])})", {"dead": audit_data["dead_global_kernels"]})
        if audit_data.get("host_polling_loops"):
            locs = [f"{p['file']}:{p['line']}" for p in audit_data["host_polling_loops"][:8]]
            add(
                "AUDIT_HOST_POLLING_LOOP",
                "MEDIUM",
                0.0,
                f"CPU host-polling/sleep calls in CUDA runtime ({len(audit_data['host_polling_loops'])}: {', '.join(locs)}) — replace mapped-memory polling/usleep with CUDA event/stream callback or GPU-side graph completion",
                {"polling": audit_data["host_polling_loops"][:20]},
            )
        cross_ctx_all = audit_data.get("cross_ctx_hazards") or []
        cross_ctx_high = [h for h in cross_ctx_all if str(h.get("severity") or "").upper() == "HIGH"]
        cross_ctx_med = [h for h in cross_ctx_all if str(h.get("severity") or "").upper() != "HIGH"]
        if cross_ctx_high:
            rules = sorted({str(h.get("rule") or "") for h in cross_ctx_high})
            locs = [f"{Path(str(h.get('file') or '')).name}:{h.get('line')}" for h in cross_ctx_high[:8]]
            add(
                "AUDIT_CROSS_CTX_SHARED_STATE",
                "HIGH",
                0.0,
                f"Cross-context/cross-stream shared mutable state hazards ({len(cross_ctx_high)}; {', '.join(rules[:4])} at {', '.join(locs)}) — replace static GPU/pinned handles, unguarded global caches, leased graph pointers, and .gpu-scope mapped atomics",
                {"count": len(cross_ctx_high), "rules": rules, "hazards": cross_ctx_high[:25]},
            )
        if cross_ctx_med:
            locs = [f"{Path(str(h.get('file') or '')).name}:{h.get('line')}" for h in cross_ctx_med[:8]]
            add(
                "AUDIT_DEFAULT_STREAM_CROSS_CTX",
                "MEDIUM",
                0.0,
                f"Default-stream/blocking CUDA calls inside stream-aware runtime ({len(cross_ctx_med)} at {', '.join(locs)}) — route through per-context non-blocking auxiliary stream to prevent stream-0 serialization and capture invalidation",
                {"count": len(cross_ctx_med), "hazards": cross_ctx_med[:25]},
            )
        # Cross-reference SASS SFU/MUFU offload & IMAD.WIDE/HI hotspots with nsys hot kernels
        # so they enter the sealed manifest + check-coverage + advise (never silently ignored in stdout).
        def _match_nsys_hot(item: dict[str, Any]) -> tuple[str, float, float]:
            return _match_nsys_name(_audit_display_name(item))

        def _dedup_hot_ms(items: list[tuple[str, float, float, dict[str, Any]]]) -> float:
            seen: dict[str, float] = {}
            for mkey, tms, _pct, _obj in items:
                if tms > 0.0 and mkey:
                    seen[mkey] = max(seen.get(mkey, 0.0), tms)
            return round(sum(seen.values()), 3)

        mufu_warns = mufu_warns_raw
        if mufu_warns:
            ranked_mufu: list[tuple[str, float, float, dict[str, Any]]] = []
            for mw in mufu_warns:
                mkey, tms, pct = _match_nsys_hot(mw)
                ranked_mufu.append((mkey, tms, pct, mw))
            ranked_mufu.sort(key=lambda x: (-x[1], -float(x[3].get("mufu_cycles") or 0.0), -int(x[3].get("scalar_f2i_i2f_ops") or 0)))
            hot_mufu = [x for x in ranked_mufu if x[1] > 0.0]
            top_mufu = (hot_mufu or ranked_mufu)[:6]
            imp_ms = _dedup_hot_ms(hot_mufu)
            top0 = top_mufu[0][3]
            is_high = bool(
                any(
                    (x[2] >= 2.0 or x[1] >= 0.5)
                    and (
                        str(x[3].get("severity") or "").upper() == "HIGH"
                        or int(x[3].get("mufu_ops", 0)) >= 8
                        or int(x[3].get("scalar_f2i_i2f_ops", 0)) >= 16
                    )
                    for x in hot_mufu
                )
                or int(top0.get("mufu_ops", 0)) >= 32
                or int(top0.get("scalar_f2i_i2f_ops", 0)) >= 64
            )
            ops_seen: set[str] = set()
            has_f2i = False
            sample_parts: list[str] = []
            for _mkey, tms, _pct, mw in top_mufu[:4]:
                dn = _compact_kname(_audit_display_name(mw), 44)
                bd = mw.get("mufu_breakdown") or {}
                for opk, cnt in bd.items():
                    if cnt > 0:
                        ops_seen.add(f"MUFU.{opk}")
                f2i = int(mw.get("scalar_f2i_i2f_ops") or 0)
                if f2i > 0:
                    has_f2i = True
                ms_s = f",{tms:.2f}ms" if tms > 0 else ""
                sample_parts.append(f"{dn}(MUFU={mw['mufu_ops']},F2I={f2i}{ms_s})")
            ops_tag = ",".join(sorted(ops_seen)) + (",VQ_MUFU_F2I" if has_f2i else "")
            add(
                "AUDIT_SFU_MUFU_OFFLOAD",
                "HIGH" if is_high else "MEDIUM",
                imp_ms,
                f"SASS SFU/MUFU offload candidates ({len(mufu_warns)} kernels; {ops_tag}): {'; '.join(sample_parts)}",
                {
                    "kernel_count": len(mufu_warns),
                    "hot_match_count": len(hot_mufu),
                    "ops": sorted(ops_seen),
                    "candidates": [
                        {
                            "kernel": _audit_display_name(mw),
                            "nsys_ms": round(tms, 3),
                            "mufu_ops": mw.get("mufu_ops"),
                            "mufu_breakdown": mw.get("mufu_breakdown"),
                            "mufu_share_pct": mw.get("mufu_share_pct"),
                            "scalar_f2i_i2f_ops": mw.get("scalar_f2i_i2f_ops"),
                            "advice": mw.get("advice"),
                        }
                        for _mkey, tms, _pct, mw in top_mufu
                    ],
                },
            )
        div_ldc_warns = audit_data.get("divergent_ldc_warnings") or []
        if div_ldc_warns:
            ranked_ldc = [(*_match_nsys_hot(w), w) for w in div_ldc_warns]
            ranked_ldc.sort(key=lambda x: (-x[1], -int(x[3].get("divergent_ldc_ops") or 0)))
            hot_ldc = [x for x in ranked_ldc if x[1] > 0.0]
            ldc_imp_ms = _dedup_hot_ms(hot_ldc)
            sample_ldc = ", ".join(
                f"{_compact_kname(_audit_display_name(w), 44)}(LDC[R*]={w['divergent_ldc_ops']})"
                for _mk, _tms, _pct, w in (hot_ldc or ranked_ldc)[:5]
            )
            add(
                "AUDIT_DIVERGENT_LDC",
                "HIGH",
                ldc_imp_ms,
                f"Divergent constant-cache LDC c[bank][R*] ({len(div_ldc_warns)} kernel(s); 5.7x-11.0x slower on sm_89): {sample_ldc}",
                {"kernels": [w for _mk, _tms, _pct, w in ranked_ldc[:15]], "hot_match_count": len(hot_ldc)},
            )
        hz_imma_warns = audit_data.get("half_zero_imma_k32_warnings") or []
        if hz_imma_warns:
            ranked_hz = [(*_match_nsys_hot(w), w) for w in hz_imma_warns]
            ranked_hz.sort(key=lambda x: (-x[1], -int(x[3].get("half_zero_imma_k32_ops") or 0)))
            hot_hz = [x for x in ranked_hz if x[1] > 0.0]
            hz_imp_ms = _dedup_hot_ms(hot_hz)
            sample_hz = ", ".join(
                f"{_compact_kname(_audit_display_name(w), 44)}(hzK32={w['half_zero_imma_k32_ops']})"
                for _mk, _tms, _pct, w in (hot_hz or ranked_hz)[:5]
            )
            add(
                "AUDIT_HALF_ZERO_IMMA_K32",
                "HIGH" if hot_hz else "MEDIUM",
                hz_imp_ms,
                f"Half-zeroed IMMA.16832 ({len(hz_imma_warns)} kernel(s); 2.30x slower vs native m16n8k16): {sample_hz}",
                {"kernels": [w for _mk, _tms, _pct, w in ranked_hz[:15]], "hot_match_count": len(hot_hz)},
            )
        smem_bw_warns = audit_data.get("smem_byte_wide_warnings") or []
        if smem_bw_warns:
            ranked_bw: list[tuple[str, float, float, dict[str, Any]]] = []
            for bw in smem_bw_warns:
                mkey, tms, pct = _match_nsys_hot(bw)
                ranked_bw.append((mkey, tms, pct, bw))
            ranked_bw.sort(key=lambda x: (-x[1], -(int(x[3].get("lds_byte_ops") or 0) + int(x[3].get("sts_byte_ops") or 0))))
            hot_bw = [x for x in ranked_bw if x[1] > 0.0]
            bw_imp_ms = _dedup_hot_ms(hot_bw)
            sample_bw = ", ".join(
                f"{_compact_kname(_audit_display_name(w), 44)}(LDS8={w['lds_byte_ops']},STS8={w['sts_byte_ops']})"
                for _mk, _tms, _pct, w in (hot_bw or ranked_bw)[:5]
            )
            add(
                "AUDIT_SMEM_BYTE_WIDE_ACCESS",
                "HIGH",
                bw_imp_ms,
                f"Byte-wide SMEM LDS.S8/U8/STS.U8 accesses ({len(smem_bw_warns)} kernel(s); 4x lower SMEM BW + sub-word bank conflicts): {sample_bw}",
                {"kernels": [w for _mk, _tms, _pct, w in ranked_bw[:15]], "hot_match_count": len(hot_bw)},
            )

        imad_warns = imad_warns_raw
        if imad_warns:
            ranked_imad: list[tuple[str, float, float, dict[str, Any]]] = []
            for iw in imad_warns:
                mkey, tms, pct = _match_nsys_hot(iw)
                ranked_imad.append((mkey, tms, pct, iw))
            ranked_imad.sort(key=lambda x: (-x[1], -float(x[3].get("imad_wide_hi_cycles") or 0.0)))
            hot_imad = [x for x in ranked_imad if x[1] > 0.0]
            top_imad = (hot_imad or ranked_imad)[:6]
            imp_ms = _dedup_hot_ms(hot_imad)
            is_high = any((x[2] >= 2.0 or x[1] >= 0.5) and int(x[3].get("imad_wide_hi_ops", 0)) >= 32 for x in hot_imad)
            sample_parts = [
                f"{_compact_kname(_audit_display_name(iw), 44)}(IMAD.W/H={iw['imad_wide_hi_ops']},{iw['imad_wide_hi_share_pct']}%)"
                for _mkey, _tms, _pct, iw in top_imad[:4]
            ]
            add(
                "AUDIT_IMAD_WIDE_HI",
                "HIGH" if is_high else "MEDIUM",
                imp_ms,
                f"SASS IMAD.WIDE/IMAD.HI cycle tradeoff ({len(imad_warns)} kernels; 4.0c vs 1.0c FFMA): {'; '.join(sample_parts)}",
                {
                    "kernel_count": len(imad_warns),
                    "hot_match_count": len(hot_imad),
                    "candidates": [
                        {
                            "kernel": _audit_display_name(iw),
                            "nsys_ms": round(tms, 3),
                            "imad_wide_hi_ops": iw.get("imad_wide_hi_ops"),
                            "imad_wide_hi_cycles": iw.get("imad_wide_hi_cycles"),
                            "imad_wide_hi_share_pct": iw.get("imad_wide_hi_share_pct"),
                            "ffma_ops": iw.get("ffma_ops"),
                        }
                        for _mkey, tms, _pct, iw in top_imad
                    ],
                },
            )

        _collect_xe_audit_findings(audit_data, add)
