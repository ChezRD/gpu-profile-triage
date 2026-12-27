"""Exhaustive finding manifest (F001..F0NN) builder and response scaffolder."""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .coverage_gate import compute_manifest_sha256
from .kb_routing import build_hot_op_checklists, classify_kernel_op, recommend_for_finding
from .parsing import _compact_kname, build_kernel_lookup, match_kernel_lookup
from .ptxas_tool import _demangle_symbols
from .recipes_io import load_recipe_index

# ---------------------------------------------------------------------------
# Subcommand 4 & 5: Exhaustive Finding Manifest (F001..F0NN) + 100% Coverage Gate
# ---------------------------------------------------------------------------

def _strip_outer_ns(name: str) -> str:
    s = name.strip()
    lt = s.find("<")
    if lt >= 0:
        return s[:lt].split("::")[-1].strip() + s[lt:]
    return s.split("::")[-1].strip()


def _base_kname_only(name: str) -> str:
    return name.split("<", 1)[0].split("::")[-1].strip()


def _norm_tpl_name(name: str) -> str:
    s = _strip_outer_ns(name)
    s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?|bool)\)\s*", "", s)
    s = re.sub(r"(?<=\d)[uUlL]+(?=\s*[,>\)])", "", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    return re.sub(r"\s+", "", s)


def build_manifest(
    nsys_data: dict[str, Any] | None = None,
    ncu_data: dict[str, Any] | None = None,
    audit_data: dict[str, Any] | None = None,
    min_kernel_pct: float = 1.5,
    min_gap_ms: float = 1.0,
    group_similar: bool = True,
    source_report_paths: dict[str, Path | None] | None = None,
    prior_open_high_ncu_count: int = 0,
    backend: str = "cuda",
    framework: str = "native",
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []

    nsys_hot_entries: list[tuple[str, float, float]] = []
    nsys_hot_base: dict[str, tuple[str, float, float]] = {}
    nsys_hot_base_cnt: dict[str, int] = {}
    if nsys_data:
        by_sn_max: dict[str, tuple[str, float, float]] = {}
        for nk in nsys_data.get("kernels") or []:
            sn = str(nk.get("short_name") or "").strip()
            tms = float(nk.get("total_ms") or 0.0)
            pct = float(nk.get("pct_kernel_time") or 0.0)
            if not sn or tms <= 0.0:
                continue
            if sn not in by_sn_max or tms > by_sn_max[sn][1]:
                by_sn_max[sn] = (sn, tms, pct)
            base_n = _base_kname_only(sn)
            if base_n:
                nsys_hot_base_cnt[base_n] = nsys_hot_base_cnt.get(base_n, 0) + 1
                if base_n not in nsys_hot_base or tms > nsys_hot_base[base_n][1]:
                    nsys_hot_base[base_n] = (sn, tms, pct)
        nsys_hot_entries = list(by_sn_max.values())
    nsys_lookup = build_kernel_lookup(nsys_hot_entries, lambda e: e[0])

    def _match_nsys_name(dn: str) -> tuple[str, float, float]:
        hit = match_kernel_lookup(dn, nsys_lookup)
        if hit is not None:
            return hit
        base_dn = _base_kname_only(dn)
        if nsys_hot_base_cnt.get(base_dn) == 1:
            cand = nsys_hot_base[base_dn]
            # Never cross-match two different explicit namespaces (e.g. r1_turing::k vs r2b_ada::k)
            q_head = dn.split("<", 1)[0].strip()
            c_head = cand[0].split("<", 1)[0].strip()
            if "::" not in q_head or "::" not in c_head or q_head == c_head or q_head.endswith("::" + c_head) or c_head.endswith("::" + q_head):
                return cand
        return ("", 0.0, 0.0)

    def add(category: str, severity: str, impact_ms: float, title: str, evidence: dict[str, Any]) -> None:
        findings.append({
            "id": "",
            "category": category,
            "severity": severity,
            "impact_ms": round(impact_ms, 3),
            "title": title,
            "evidence": evidence,
        })

    if nsys_data:
        s = nsys_data["summary"]
        aut = nsys_data.get("gpu_autonomy") or {}
        if aut and not aut.get("autonomous_pass", True):
            add(
                "NSYS_GPU_AUTONOMY",
                "HIGH",
                s["gpu_idle_ms"],
                f"GPU autonomy violated ({len(aut['violations'])}): {', '.join(aut['violations'])}",
                aut,
            )
        for w in nsys_data.get("warnings", []):
            code = w.split(":", 1)[0]
            w_imp = 0.0
            w_ev: dict[str, Any] = {"warning": w}
            if code == "TINY_GRID_GLUE_STORM":
                tg = nsys_data.get("tiny_grid_glue_storm") or {}
                if tg.get("total_ms") is not None:
                    w_imp = float(tg["total_ms"])
                else:
                    m_ms = re.search(r"total\s+([0-9]+(?:\.[0-9]+)?)\s*ms", w)
                    if m_ms:
                        w_imp = float(m_ms.group(1))
                if tg.get("top_kernels"):
                    w_ev["top_kernels"] = tg["top_kernels"][:10]
                if tg.get("launch_count") is not None:
                    w_ev["launch_count"] = tg["launch_count"]
            elif code == "ALLOC_IN_HOT_WINDOW" and nsys_data.get("alloc_free_apis"):
                w_ev["alloc_free_apis"] = nsys_data["alloc_free_apis"]
                w_imp = round(sum(float(v.get("total_ms") or 0.0) for v in nsys_data["alloc_free_apis"].values()), 3)
            add(f"NSYS_{code}", "HIGH", w_imp, w, w_ev)
        if s.get("h2d_calls", 0) > 0 or s.get("d2h_calls", 0) > 0 or s.get("pageable_memcpy_calls", 0) > 0:
            add(
                "NSYS_PCIE_MEMCPY",
                "HIGH",
                sum(m["total_ms"] for m in nsys_data.get("memcpy_summary", []) if m["kind"] in ("H2D", "D2H")),
                f"PCIe traffic in window: H2D={s.get('h2d_calls', 0)}, D2H={s.get('d2h_calls', 0)}, pageable={s.get('pageable_memcpy_calls', 0)}",
                {"memcpy_summary": nsys_data.get("memcpy_summary", [])[:8]},
            )
        raw_gaps = [
            g for g in nsys_data.get("idle_gap_chains", [])
            if g["total_ms"] >= min_gap_ms and not g.get("cupti_overhead")
        ]
        if group_similar and raw_gaps:
            by_cause: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for g in raw_gaps:
                by_cause[g["cause_api"]].append(g)
            for cause, chains in by_cause.items():
                chains.sort(key=lambda x: -x["total_ms"])
                tot_ms = round(sum(c["total_ms"] for c in chains), 3)
                tot_cnt = sum(c["count"] for c in chains)
                avg_us = round((tot_ms * 1000.0) / max(1, tot_cnt), 1)
                top_next = ", ".join(f"{c['next_kernel']}({c['total_ms']}ms)" for c in chains[:3])
                more = f" +{len(chains)-3} more" if len(chains) > 3 else ""
                add(
                    "NSYS_GPU_IDLE",
                    "HIGH" if tot_ms >= 5.0 else "MEDIUM",
                    tot_ms,
                    f"GPU idle {tot_ms} ms ({tot_cnt}x, avg {avg_us} us) via {cause} before {top_next}{more}",
                    {"cause_api": cause, "total_ms": tot_ms, "count": tot_cnt, "chains": chains[:15]},
                )
        else:
            for g in raw_gaps:
                add(
                    "NSYS_GPU_IDLE",
                    "HIGH" if g["total_ms"] >= 5.0 else "MEDIUM",
                    g["total_ms"],
                    f"GPU idle {g['total_ms']} ms ({g['count']}x, avg {g['avg_us']} us) before {g['next_kernel']} via {g['cause_api']}",
                    g,
                )

        long_tail: list[dict[str, Any]] = []
        for k in nsys_data.get("kernels", []):
            if k["pct_kernel_time"] >= min_kernel_pct or k["flags"]:
                has_high_flag = any(f.startswith(("LOCAL_MEM", "BANNED", "MUTABLE_HALF", "MUTABLE_FLOAT")) for f in k["flags"])
                sev = "HIGH" if (k["pct_kernel_time"] >= 8.0 or has_high_flag) else "MEDIUM"
                if group_similar and sev == "MEDIUM" and k["pct_kernel_time"] < 3.0:
                    long_tail.append(k)
                    continue
                add(
                    "NSYS_KERNEL",
                    sev,
                    k["total_ms"],
                    f"{k['short_name']}: {k['total_ms']} ms ({k['pct_kernel_time']}%, {k['calls']}x, avg {k['avg_us']} us)"
                    + (f" [{', '.join(k['flags'])}]" if k["flags"] else ""),
                    {
                        "short_name": k["short_name"],
                        "calls": k["calls"],
                        "total_ms": k["total_ms"],
                        "pct_kernel_time": k["pct_kernel_time"],
                        "avg_us": k["avg_us"],
                        "grid_max": k["grid_max"],
                        "block_threads": k["block_threads"],
                        "regs": k["regs"],
                        "flags": k["flags"],
                    },
                )
        if long_tail:
            if len(long_tail) >= 4:
                tot_ms = round(sum(k["total_ms"] for k in long_tail), 3)
                tot_pct = round(sum(k["pct_kernel_time"] for k in long_tail), 2)
                sample = ", ".join(f"{k['short_name']}({k['total_ms']}ms)" for k in long_tail[:5])
                more = f" +{len(long_tail)-5} more" if len(long_tail) > 5 else ""
                add(
                    "NSYS_LONG_TAIL_KERNELS",
                    "MEDIUM",
                    tot_ms,
                    f"Long-tail kernels ({len(long_tail)}x <3% each): {tot_ms} ms ({tot_pct}%) — {sample}{more}",
                    {
                        "kernel_count": len(long_tail),
                        "total_ms": tot_ms,
                        "total_pct": tot_pct,
                        "kernels": [
                            {"short_name": k["short_name"], "total_ms": k["total_ms"], "pct": k["pct_kernel_time"], "calls": k["calls"], "flags": k["flags"]}
                            for k in long_tail
                        ],
                    },
                )
            else:
                for k in long_tail:
                    add(
                        "NSYS_KERNEL",
                        "MEDIUM",
                        k["total_ms"],
                        f"{k['short_name']}: {k['total_ms']} ms ({k['pct_kernel_time']}%, {k['calls']}x, avg {k['avg_us']} us)"
                        + (f" [{', '.join(k['flags'])}]" if k["flags"] else ""),
                        {
                            "short_name": k["short_name"],
                            "calls": k["calls"],
                            "total_ms": k["total_ms"],
                            "pct_kernel_time": k["pct_kernel_time"],
                            "avg_us": k["avg_us"],
                            "grid_max": k["grid_max"],
                            "block_threads": k["block_threads"],
                            "regs": k["regs"],
                            "flags": k["flags"],
                        },
                    )

    if ncu_data:
        _HARD_MICRO_DEFECTS = {
            "SPILL_BOUND", "FP_PIPELINE_VIOLATION", "SMEM_BANK_CONFLICTS",
            "UNCOALESCED_GLOBAL_LD", "ICACHE_FETCH_STALL",
            "MIO_THROTTLED", "BARRIER_BOUND", "SPARSE_GLOBAL_ST",
        }
        nsys_bw_gb_s = float(((nsys_data or {}).get("gpu") or {}).get("bw_gb_s") or 0.0)
        eff_bw_bps = (nsys_bw_gb_s * 1e9) if nsys_bw_gb_s > 0.0 else 250e9
        for k in ncu_data.get("kernels", []):
            dur_us = float(k["headline"]["duration_us"] or 0.0)
            dur_ms = dur_us / 1000.0
            _nk_mkey, nk_nsys_ms, _nk_nsys_pct = _match_nsys_name(str(k.get("short_name") or ""))
            eff_ms = nk_nsys_ms if nk_nsys_ms > 0.0 else dur_ms
            diags = [d for d in k.get("diagnoses", []) if d["severity"] in ("HIGH", "MEDIUM")]
            rules = [r for r in k.get("ncu_rules", []) if (r.get("est_speedup_pct") or 0.0) >= 15.0]
            if group_similar:
                if not diags and not rules:
                    continue
                pats = [d["pattern"] for d in diags]
                h = k["headline"]
                dram_b = float(h.get("dram_bytes_read") or 0.0)
                has_hard_defect = any(p in _HARD_MICRO_DEFECTS for p in pats)
                is_micro_kernel = (0.0 < dur_us < 30.0) and not has_hard_defect
                launch_floor_us = round(max(4.0, (dram_b / eff_bw_bps) * 1e6), 2) if dram_b > 0 else 8.0
                if is_micro_kernel:
                    sev = "MEDIUM"
                else:
                    sev = "HIGH" if (any(d["severity"] == "HIGH" for d in diags) or bool(rules)) else "MEDIUM"
                top_rule = f"; top rule {rules[0]['rule']} (Est.{rules[0]['est_speedup_pct']}%)" if rules else ""
                max_rule_sp = max((float(r.get("est_speedup_pct") or 0.0) for r in rules), default=0.0)
                att_vals = [float(h[pk]) for pk in ("dram_pct", "tensor_pct", "sm_pct") if h.get(pk) is not None]
                att_pct = min(100.0, max(att_vals)) if att_vals else None
                if max_rule_sp > 0.0:
                    est_sav_ms = round(eff_ms * min(1.0, max_rule_sp / 100.0), 3)
                elif att_pct is not None:
                    est_sav_ms = round(eff_ms * max(0.0, 1.0 - att_pct / 100.0), 3)
                else:
                    est_sav_ms = round(eff_ms, 3)
                ev_payload: dict[str, Any] = {
                    "kernel": k["short_name"],
                    "headline": {hk: hv for hk, hv in h.items() if hv is not None},
                    "diagnoses": [
                        {"pattern": d["pattern"], "severity": d["severity"], "evidence": str(d.get("evidence") or "")[:120]}
                        for d in diags
                    ],
                    "ncu_rules": [
                        {"rule": r["rule"], "est_speedup_pct": r.get("est_speedup_pct")}
                        for r in rules[:3]
                    ],
                    "est_savings_ms": est_sav_ms,
                }
                if nk_nsys_ms > 0.0:
                    ev_payload["nsys_total_ms"] = round(nk_nsys_ms, 3)
                    ev_payload["nsys_pct_kernel_time"] = round(_nk_nsys_pct, 2)
                if is_micro_kernel:
                    ev_payload["micro_kernel_floor"] = {
                        "duration_us": round(dur_us, 2),
                        "launch_floor_us": launch_floor_us,
                        "within_2_5x_floor": dur_us <= 2.5 * launch_floor_us,
                    }
                add(
                    "NCU_KERNEL_TRIAGE",
                    sev,
                    eff_ms,
                    f"[NCU] {_compact_kname(k['short_name'], 72)} ({h['duration_us']} us, SM={h['sm_pct']}% DRAM={h['dram_pct']}%): {', '.join(pats) or 'RULE_HIT'}{top_rule}",
                    ev_payload,
                )
            else:
                for d in diags:
                    raw_ev: dict[str, Any] = {"kernel": k["short_name"], "headline": k["headline"], "fix_hint": d["fix"]}
                    if nk_nsys_ms > 0.0:
                        raw_ev["nsys_total_ms"] = round(nk_nsys_ms, 3)
                        raw_ev["nsys_pct_kernel_time"] = round(_nk_nsys_pct, 2)
                    add(
                        f"NCU_{d['pattern']}",
                        d["severity"],
                        eff_ms,
                        f"[NCU] {k['short_name']}: {d['pattern']} ({d['evidence']})",
                        raw_ev,
                    )
                for r in rules:
                    add(
                        "NCU_RULE",
                        "HIGH",
                        eff_ms * (r["est_speedup_pct"] / 100.0),
                        f"[NCU Rule] {k['short_name']}: {r['rule']} (Est. Speedup {r['est_speedup_pct']}%)",
                        r,
                    )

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

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "INFO": 2}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), -f["impact_ms"], f["category"], f["title"]))
    eff_fw = framework
    if eff_fw == "auto":
        blob_fw = json.dumps(findings, ensure_ascii=False).lower()
        eff_fw = "pytorch" if any(tok in blob_fw for tok in ("aten::", "triton_", "torch", "inductor", "cutlass_gemm_triton")) else "native"
    recipe_db = load_recipe_index()
    for idx, f in enumerate(findings, 1):
        f["id"] = f"F{idx:03d}"
        if f["category"].startswith(("NSYS_KERNEL", "NCU_")):
            ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            op_c = classify_kernel_op(str(ev_f.get("short_name") or ev_f.get("kernel") or f.get("title") or ""))
            if op_c:
                f["op_class"] = op_c
        if recipe_db:
            rec = recommend_for_finding(f, recipe_db, backend=backend, framework=eff_fw, max_try=3, max_anti=2)
            if rec["try_recipes"] or rec["anti_warnings"]:
                f["recommended_recipes"] = {
                    "try": [r["id"] for r in rec["try_recipes"]],
                    "avoid": [r["id"] for r in rec["anti_warnings"]],
                }
    hot_op_checklists = build_hot_op_checklists(findings, recipe_db, backend=backend, framework=eff_fw, top_k=8) if recipe_db else []

    report_mtimes: dict[str, float] = {}
    if source_report_paths:
        for rk, rp in source_report_paths.items():
            if rp is not None and rp.exists():
                try:
                    report_mtimes[rk] = rp.stat().st_mtime
                except OSError:
                    pass
    now_ts = time.time()
    min_rep_mtime = min(report_mtimes.values()) if report_mtimes else now_ts

    payload = {
        "kind": "manifest",
        "schema_version": 3,
        "generated_at": now_ts,
        "min_report_mtime": min_rep_mtime,
        "grouped": group_similar,
        "finding_count": len(findings),
        "ncu_omitted": ncu_data is None,
        "prior_open_high_ncu_count": int(prior_open_high_ncu_count),
        "sources": {
            "nsys": nsys_data.get("source") if nsys_data else None,
            "ncu": ncu_data.get("source") if ncu_data else None,
            "ncu_omitted": ncu_data is None,
            "audit_binary": audit_data.get("binary") if audit_data else None,
            "audit_src_dir": audit_data.get("src_dir") if audit_data else None,
            "audit_src_paths": (audit_data.get("src_paths") or []) if audit_data else [],
            "report_mtimes": report_mtimes,
        },
        "hot_op_checklists": hot_op_checklists,
        "findings": findings,
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    return payload


def scaffold_response(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dispositions: list[dict[str, Any]] = []
    for f in manifest.get("findings", []):
        rec = f.get("recommended_recipes") or {}
        ev_txt = f"[{f['category']}] {f['title']}"
        if len(ev_txt) > 120:
            ev_txt = ev_txt[:117] + "..."
        row: dict[str, Any] = {
            "id": f["id"],
            "actual_ms": f.get("impact_ms", 0.0),
            "loss_ms": f.get("impact_ms", 0.0),
            "verdict": "TODO_FILL",
            "root_cause": "TODO_FILL",
            "evidence": ev_txt,
        }
        if rec.get("try"):
            row["suggested_try"] = rec["try"][:2]
        if rec.get("avoid"):
            row["avoid_anti"] = rec["avoid"][:1]
        dispositions.append(row)
    return {
        "kind": "triage_response",
        "manifest_sha256": manifest.get("manifest_sha256", ""),
        "_schema": {
            "valid_verdicts": ["FIX_NOW", "PROVEN_FLOOR", "MERGED_WITH", "ACCEPT_TRADEOFF", "DEFER_NON_HOT"],
            "required_fields": ["id", "actual_ms", "loss_ms", "verdict", "root_cause", "evidence"],
            "conditional_fields": {
                "FIX_NOW": ["plan_item"],
                "PROVEN_FLOOR": ["floor_formula"],
                "MERGED_WITH": ["merged_into"],
                "DEFER_NON_HOT": ["replaced_by", "e2e_share_pct"],
            },
        },
        "dispositions": dispositions,
    }

