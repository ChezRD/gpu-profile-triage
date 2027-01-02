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
    if backend == "cuda":
        for _rep in (nsys_data, ncu_data, audit_data):
            if isinstance(_rep, dict) and (
                _rep.get("backend") == "intel_xe"
                or _rep.get("kind") in ("xe_trace", "xe_hotspots", "xe_audit")
            ):
                backend = "sycl"
                break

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
                sum(
                    float(m.get("total_ms") or 0.0)
                    for m in nsys_data.get("memcpy_summary", [])
                    if any(t in str(m.get("kind") or "").upper() for t in ("H2D", "D2H", "M2H", "H2M"))
                    or "memorycopy" in str(m.get("kind") or "").lower()
                ),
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
                avg_us = k.get("avg_us")
                if avg_us is None:
                    avg_us = round(float(k.get("avg_ms") or 0.0) * 1000.0, 2)
                add(
                    "NSYS_KERNEL",
                    sev,
                    k["total_ms"],
                    f"{k['short_name']}: {k['total_ms']} ms ({k['pct_kernel_time']}%, {k['calls']}x, avg {avg_us} us)"
                    + (f" [{', '.join(k['flags'])}]" if k.get("flags") else ""),
                    {
                        "short_name": k["short_name"],
                        "calls": k["calls"],
                        "total_ms": k["total_ms"],
                        "pct_kernel_time": k["pct_kernel_time"],
                        "avg_us": avg_us,
                        "grid_max": k.get("grid_max"),
                        "block_threads": k.get("block_threads"),
                        "regs": k.get("regs"),
                        "flags": k.get("flags") or [],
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
            "SPILL_BOUND", "LOCAL_MEM_SPILL", "FP_PIPELINE_VIOLATION", "SMEM_BANK_CONFLICTS",
            "UNCOALESCED_GLOBAL_LD", "ICACHE_FETCH_STALL",
            "MIO_THROTTLED", "BARRIER_BOUND", "SPARSE_GLOBAL_ST",
            "XE_EU_STALLED_BOUND", "XE_XMX_UNDERUTILIZED", "XE_XMX_ZERO_IN_GEMM", "XE_SEND_BOUND",
        }
        nsys_bw_gb_s = float(((nsys_data or {}).get("gpu") or {}).get("bw_gb_s") or ((nsys_data or {}).get("gpu") or {}).get("memory_bandwidth_gb_s") or 0.0)
        eff_bw_bps = (nsys_bw_gb_s * 1e9) if nsys_bw_gb_s > 0.0 else 250e9
        for k in ncu_data.get("kernels", []):
            dur_us = float(k["headline"]["duration_us"] or 0.0)
            dur_ms = dur_us / 1000.0
            _nk_mkey, nk_nsys_ms, _nk_nsys_pct = _match_nsys_name(str(k.get("short_name") or ""))
            eff_ms = nk_nsys_ms if nk_nsys_ms > 0.0 else dur_ms
            diags = [d for d in k.get("diagnoses", []) if d["severity"] in ("HIGH", "MEDIUM")]
            rules = [
                r for r in k.get("ncu_rules", [])
                if (r.get("est_speedup_pct") or 0.0) >= 15.0 and not r.get("ldgsts_hidden")
            ]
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

        if audit_data.get("xe_dg2_block2d_errors"):
            xs = audit_data["xe_dg2_block2d_errors"]
            add(
                "AUDIT_XE_DG2_BLOCK2D_HANG",
                "HIGH",
                0.0,
                f"Alchemist DG2 unsupported load_block2d/store_block2d.ugm (IGC 26.44 compiles ESIMD lsc_load_2d silently and hangs DG2 CCS0 Engine reset!) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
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
        if audit_data.get("xe_slm_d16_warnings"):
            xs = audit_data["xe_slm_d16_warnings"]
            add(
                "AUDIT_XE_SLM_NARROW_D16",
                "MEDIUM",
                0.0,
                f"Intel Xe narrow 16-bit SLM ops (load.slm.d16/store.slm.d16; pack uint/uint4) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_xmx_d32x8t_slm_warnings"):
            xs = audit_data["xe_xmx_d32x8t_slm_warnings"]
            add(
                "AUDIT_XE_XMX_D32X8T_SLM",
                "MEDIUM",
                0.0,
                f"Intel Xe1 XMX narrow load.slm.d32x8t (non-VNNI B-tile stride padding; pack VNNI-tile for d32x32t +14.3%) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_store_ugm_wt_uc_warnings"):
            xs = audit_data["xe_store_ugm_wt_uc_warnings"]
            add(
                "AUDIT_XE_STORE_UGM_WT_UC",
                "HIGH",
                0.0,
                f"Intel Xe1 store.ugm.{{wt,uc}}.uc breaks write-combining (71-72 vs 236 GB/s wb.wb, 3.3x slower) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_fence_ugm_evict_warnings"):
            xs = audit_data["xe_fence_ugm_evict_warnings"]
            add(
                "AUDIT_XE_FENCE_UGM_EVICT",
                "MEDIUM",
                0.0,
                f"Intel Xe1 global cache flush fence.ugm.{{evict,invalidate}} (+45 us/launch) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_ieee_div_slowpath_warnings"):
            xs = audit_data["xe_ieee_div_slowpath_warnings"]
            add(
                "AUDIT_XE_IEEE_DIV_SLOWPATH",
                "MEDIUM",
                0.0,
                f"Intel Xe1 IEEE FP32 division slowpath (0x64000000:ud + math.inv, 2.48x slower than native_divide) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_indirect_grf_warnings"):
            xs = audit_data["xe_indirect_grf_warnings"]
            add(
                "AUDIT_XE_INDIRECT_GRF_ARRAY",
                "HIGH",
                0.0,
                f"Intel Xe1 IGC indirect GRF array indexing (r[a0.*], 5.9-7.2x slower even with spill_size=0; use full #pragma unroll) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_low_rcount_dpas_warnings"):
            xs = audit_data["xe_low_rcount_dpas_warnings"]
            add(
                "AUDIT_XE_LOW_RCOUNT_DPAS",
                "HIGH",
                0.0,
                f"Intel Xe low repeat-count dpas.8x1/8x2 (wastes systolic depth & risks IGC 26.44 Atomic-chain hangs; use dpas.8x8/dpasw.8x8) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_xmx_scalar_slm_warnings"):
            xs = audit_data["xe_xmx_scalar_slm_warnings"]
            add(
                "AUDIT_XE_XMX_SCALAR_SLM",
                "MEDIUM",
                0.0,
                f"Intel Xe XMX kernel emits >=8 scalar load.slm.d32 reads (replace with intel_sub_group_block_read4/8 -> load.slm.d32x32t for 4-5.3x fewer SLM sends) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_dpas_spill_try_dpasw_warnings"):
            xs = audit_data["xe_dpas_spill_try_dpasw_warnings"]
            add(
                "AUDIT_XE_DPAS_SPILL_TRY_DPASW",
                "HIGH",
                0.0,
                f"128-GRF XMX dpas kernel spills to scratch without using dpasw (switch to split_matrix_mad -> 0 B spill, +10.8% on 4x2 tiles while keeping 8 thr/EU & free <=8-FMA co-issue) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_dummy_dpas_bloat_warnings"):
            xs = audit_data["xe_dummy_dpas_bloat_warnings"]
            add(
                "AUDIT_XE_DUMMY_DPAS_BLOAT",
                "HIGH",
                0.0,
                f"Xe1 IGC 26.44 phantom self-referencing `dpas.8x8 rX null rX rX` bloat (>=2 dummy ops = -17..21% XMX throughput; transpose to narrow-A or use 2x2 tiles) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_asymmetric_wide_a_dpas_warnings"):
            xs = audit_data["xe_asymmetric_wide_a_dpas_warnings"]
            add(
                "AUDIT_XE_ASYMMETRIC_WIDE_A_DPAS",
                "MEDIUM",
                0.0,
                f"Xe1 SIMD8 asymmetric dpas places wider operand in A (i8_i4/i8_i2/i4_i2 -> 20% phantom bloat & 4x2 spills; transpose C^T = B^T x A^T to i4_i8/i2_i8/i2_i4 for +15..26%) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_xmx_sfu_clash_warnings"):
            xs = audit_data["xe_xmx_sfu_clash_warnings"]
            add(
                "AUDIT_XE_XMX_SFU_COISSUE_CLASH",
                "HIGH",
                0.0,
                f"Xe1 XMX kernel interleaves >=4 math.* SFU ops with >=8 dpas (+32..45% slowdown even at 1x SFU/dpasw; use FP32 mad polynomials or bfe/TMU) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_dpas_int_scale_mach_warnings"):
            xs = audit_data["xe_dpas_int_scale_mach_warnings"]
            add(
                "AUDIT_XE_DPAS_INT_SCALE_MACH",
                "HIGH",
                0.0,
                f"Xe1 XMX kernel emits >=8 emulated 32x32 mach ops alongside dpas (CUDA int16 scale fold / mad24 crashes 5.35-10.64x on IGC 26.44; use convert_float8(c) * sc) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_atomic_cas_warnings"):
            xs = audit_data["xe_atomic_cas_warnings"]
            add(
                "AUDIT_XE_ATOMIC_CAS_LOOP",
                "HIGH",
                0.0,
                f"Intel Xe1 software CAS atomic loop (atomic_icas.ugm/slm, 4.1-297x slower than hardware non-FTZ atomic_fadd.ugm) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_scalar_ugm_warnings"):
            xs = audit_data["xe_scalar_ugm_warnings"]
            add(
                "AUDIT_XE_SCALAR_UGM_BYTE_D16",
                "MEDIUM",
                0.0,
                f"Intel Xe1 byte/16-bit global LSC loads/stores (load/store.ugm.d8u32/d16u32, 3.1-11.3x slower than uint4) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_slm_pow2_cliff_warnings"):
            xs = audit_data["xe_slm_pow2_cliff_warnings"]
            add(
                "AUDIT_XE_SLM_POW2_CLIFF",
                "MEDIUM",
                0.0,
                f"Intel Xe1 DG2 power-of-2 SLM rounding cliff (8/16/32 KiB overhang halves WGs/Xe-core; >32 KiB drops to 1 WG/XC) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_int32_mul_emul_warnings"):
            xs = audit_data["xe_int32_mul_emul_warnings"]
            add(
                "AUDIT_XE_INT32_MUL_EMUL",
                "MEDIUM",
                0.0,
                f"Intel Xe1 emulated 32x32 INT32 multiply (`mach` via acc0, 4.9 vs 23.5 TOPS INT16) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_dp4a_without_dpas_warnings"):
            xs = audit_data["xe_dp4a_without_dpas_warnings"]
            add(
                "AUDIT_XE_DP4A_TRAP",
                "HIGH",
                0.0,
                f"Intel Xe1 XVE dp4a without XMX dpas (5.7-17.5 TOPS vs 174-349 TOPS XMX) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_swsb_stall_warnings"):
            xs = audit_data["xe_swsb_stall_warnings"]
            add(
                "AUDIT_XE_SWSB_STALL",
                "MEDIUM",
                0.0,
                f"High Intel Xe SWSB stall/drain density (sync.nop >=18% or sync.allrd/allwr >=16) in {len(xs)} kernel(s): {', '.join(x['display_name'] for x in xs[:4])}",
                {"kernels": xs[:15]},
            )
        if audit_data.get("xe_usm_shared_warnings"):
            xs = audit_data["xe_usm_shared_warnings"]
            add(
                "AUDIT_XE_USM_SHARED",
                "MEDIUM",
                0.0,
                f"USM malloc_shared detected ({len(xs)} site(s); triggers page-fault migration stalls — prefer malloc_device + zexDriverImportExternalPointer)",
                {"hits": xs[:15]},
            )
        if audit_data.get("xe_source_traps"):
            xs = audit_data["xe_source_traps"]
            rmw_hits = [x for x in xs if x.get("code") == "HOST_SYSTEM_ATOMIC_RMW"]
            u2_hits = [x for x in xs if x.get("code") == "HOST_USM_2U_BIAS_UNCACHED"]
            sb_hits = [x for x in xs if x.get("code") == "SPLIT_BARRIER_EARLY_RETURN"]
            imm_hits = [x for x in xs if x.get("code") == "UR_L0_IMM_CL_DISABLED"]
            uord_hits = [x for x in xs if x.get("code") == "UNORDERED_CL_HAZARD"]
            susm_hits = [x for x in xs if x.get("code") == "STATIC_SHARED_USM_HANDLE"]
            rope_hits = [x for x in xs if x.get("code") == "ROPE_UNREDUCED_NATIVE_TRIG"]
            xsg_hits = [x for x in xs if x.get("code") == "OPENCL_XMX_MISSING_REQD_SG"]
            xat_hits = [x for x in xs if x.get("code") == "OPENCL_XMX_A_TYPE_MISMATCH"]
            ucm_hits = [x for x in xs if x.get("code") == "OPENCL_BLOCK_READ_UC_MISALIGN"]
            epl_hits = [x for x in xs if x.get("code") == "L0_EVENT_POOL_IN_LOOP"]
            xarch_hits = [x for x in xs if x.get("code") == "OPENCL_XMX_UNSUPPORTED_ARCH_OP"]
            ad_hits = [x for x in xs if x.get("code") == "OPENCL_ABS_DIFF_UCHAR4_SCALARIZED"]
            cc_hits = [x for x in xs if x.get("code") == "L0_CACHE_CONFIG_NOOP_DG2"]
            ccs_hits = [x for x in xs if x.get("code") == "CCS_NOOP_I915"]
            gr_hits = [x for x in xs if x.get("code") == "L0_GRAPH_CREATE_UNSUPPORTED_DG2"]
            kts_hits = [x for x in xs if x.get("code") == "L0_EVENT_POOL_KERNEL_TIMESTAMP"]
            zhs_hits = [x for x in xs if x.get("code") == "L0_ZEX_WAIT_MEM_MISSING_HOST_SCOPE"]
            uacc_hits = [x for x in xs if x.get("code") == "OPENCL_XMX_UNSIGNED_ACC_TYPE"]
            tanh_hits = [x for x in xs if x.get("code") == "OPENCL_TANH_SILU_SLOWPATH"]
            gslm_hits = [x for x in xs if x.get("code") == "OPENCL_GENERIC_PTR_SLM_STRIP"]
            slut_hits = [x for x in xs if x.get("code") == "OPENCL_SHFL_LUT_INDIRECT_GRF"]
            madv_hits = [x for x in xs if x.get("code") == "L0_MEM_ADVISE_NOOP_DG2"]
            zimp_hits = [x for x in xs if x.get("code") == "L0_ZEX_IMPORT_EU_ZERO_HAZARD"]
            odir_hits = [x for x in xs if x.get("code") == "L0_ODIRECT_HOST_USM_EFAULT"]
            msro_hits = [x for x in xs if x.get("code") == "L0_ZEX_IMPORT_MAP_SHARED_RO"]
            mamp_hits = [x for x in xs if x.get("code") == "PLE_MMAP_MADV_NORMAL_AMP"]
            vpin_hits = [x for x in xs if x.get("code") == "L0_VRAM_OVERCOMMIT_UNPINNED"]
            el3u_hits = [x for x in xs if x.get("code") == "ESIMD_L3UC_ON_LARGE_M_REUSE"]
            lmd2_hits = [x for x in xs if x.get("code") == "OPENCL_LMHEAD_FULL_LOGITS_D2H"]
            pkv_hits = [x for x in xs if x.get("code") == "L0_PAGED_KV_PER_PAGE_ALLOC"]
            tk_hits = [x for x in xs if x.get("code") == "OPENCL_TOPK_D2H_CPU_SORT"]
            other_hits = [
                x for x in xs
                if x.get("code") not in (
                    "HOST_SYSTEM_ATOMIC_RMW", "HOST_USM_2U_BIAS_UNCACHED",
                    "SPLIT_BARRIER_EARLY_RETURN", "UR_L0_IMM_CL_DISABLED",
                    "UNORDERED_CL_HAZARD", "STATIC_SHARED_USM_HANDLE",
                    "ROPE_UNREDUCED_NATIVE_TRIG", "OPENCL_XMX_MISSING_REQD_SG",
                    "OPENCL_XMX_A_TYPE_MISMATCH", "OPENCL_BLOCK_READ_UC_MISALIGN",
                    "L0_EVENT_POOL_IN_LOOP", "OPENCL_XMX_UNSUPPORTED_ARCH_OP",
                    "OPENCL_ABS_DIFF_UCHAR4_SCALARIZED", "L0_CACHE_CONFIG_NOOP_DG2",
                    "CCS_NOOP_I915", "L0_GRAPH_CREATE_UNSUPPORTED_DG2",
                    "L0_EVENT_POOL_KERNEL_TIMESTAMP", "L0_ZEX_WAIT_MEM_MISSING_HOST_SCOPE",
                    "OPENCL_XMX_UNSIGNED_ACC_TYPE", "OPENCL_TANH_SILU_SLOWPATH",
                    "OPENCL_GENERIC_PTR_SLM_STRIP", "OPENCL_SHFL_LUT_INDIRECT_GRF",
                    "L0_MEM_ADVISE_NOOP_DG2", "L0_ZEX_IMPORT_EU_ZERO_HAZARD",
                    "L0_ODIRECT_HOST_USM_EFAULT", "L0_ZEX_IMPORT_MAP_SHARED_RO",
                    "PLE_MMAP_MADV_NORMAL_AMP", "L0_VRAM_OVERCOMMIT_UNPINNED",
                    "ESIMD_L3UC_ON_LARGE_M_REUSE", "OPENCL_LMHEAD_FULL_LOGITS_D2H",
                    "L0_PAGED_KV_PER_PAGE_ALLOC", "OPENCL_TOPK_D2H_CPU_SORT",
                )
            ]
            if rmw_hits:
                add(
                    "AUDIT_XE_HOST_ATOMIC_RMW",
                    "HIGH",
                    0.0,
                    f"Intel Xe1 host system-scope atomic RMW trap ({len(rmw_hits)} site(s); IGC emits atomic_or.ugm -> GPU HANG without PCIe AtomicOps): {rmw_hits[0]['file']}:{rmw_hits[0]['line']}",
                    {"hits": rmw_hits[:15]},
                )
            if u2_hits:
                add(
                    "AUDIT_XE_HOST_USM_2U_POISON",
                    "HIGH",
                    0.0,
                    f"Intel Xe1 xe KMD host USM flags=2u (BIAS_UNCACHED) sticky CCS0 poison ({len(u2_hits)} site(s); 11-32x slowdown even read-only -> use flags=0u + ev_both): {u2_hits[0]['file']}:{u2_hits[0]['line']}",
                    {"hits": u2_hits[:15]},
                )
            if sb_hits:
                add(
                    "AUDIT_XE_SPLIT_BARRIER_RETURN",
                    "HIGH",
                    0.0,
                    f"Intel Xe1 IGC 26.44 early return/continue before split_work_group_barrier ({len(sb_hits)} site(s); silent corruption or GPU hang RC=124): {sb_hits[0]['file']}:{sb_hits[0]['line']}",
                    {"hits": sb_hits[:15]},
                )
            if imm_hits:
                add(
                    "AUDIT_XE_IMM_CL_DISABLED",
                    "HIGH",
                    0.0,
                    f"UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 disables L0 immediate command lists ({len(imm_hits)} site(s); causes 80K+ EventReset / >500 ms host overhead): {imm_hits[0]['file']}:{imm_hits[0]['line']}",
                    {"hits": imm_hits[:15]},
                )
            if uord_hits:
                add(
                    "AUDIT_XE_UNORDERED_CL",
                    "MEDIUM",
                    0.0,
                    f"Intel Xe unordered/relaxed-ordering command list ({len(uord_hits)} site(s); 0% inter-launch CCS0 overlap and breaks speculative drafter acceptance): {uord_hits[0]['file']}:{uord_hits[0]['line']}",
                    {"hits": uord_hits[:15]},
                )
            if susm_hits:
                add(
                    "AUDIT_XE_STATIC_SHARED_USM",
                    "HIGH",
                    0.0,
                    f"Intel Xe mutable static USM/CL handle shared across concurrent queues ({len(susm_hits)} site(s); up to 99% async clobber rate -> use per-stream owned slots): {susm_hits[0]['file']}:{susm_hits[0]['line']}",
                    {"hits": susm_hits[:15]},
                )
            if rope_hits:
                add(
                    "AUDIT_XE_ROPE_NATIVE_TRIG",
                    "HIGH",
                    0.0,
                    f"Intel Xe unreduced native_sin/cos on RoPE angle ({len(rope_hits)} site(s); 0.350 error at 1e6 rad + compile-fold divergence -> use 3-limb FP32 Cody-Waite 2*pi): {rope_hits[0]['file']}:{rope_hits[0]['line']}",
                    {"hits": rope_hits[:15]},
                )
            if xsg_hits:
                add(
                    "AUDIT_XE_OPENCL_XMX_REQD_SG",
                    "HIGH",
                    0.0,
                    f"OpenCL XMX kernel omits intel_reqd_sub_group_size(8|16) ({len(xsg_hits)} site(s); IGC picks SIMD16/32 and breaks subgroup lane layout): {xsg_hits[0]['file']}:{xsg_hits[0]['line']}",
                    {"hits": xsg_hits[:15]},
                )
            if xat_hits:
                add(
                    "AUDIT_XE_OPENCL_XMX_A_TYPE",
                    "HIGH",
                    0.0,
                    f"OpenCL XMX A-operand type mismatches subgroup width ({len(xat_hits)} site(s); compiles cleanly yet silently emits dpas=0 -> int* for Xe1 SIMD8, short* for Xe2 SIMD16): {xat_hits[0]['file']}:{xat_hits[0]['line']}",
                    {"hits": xat_hits[:15]},
                )
            if ucm_hits:
                add(
                    "AUDIT_XE_OPENCL_BLOCK_READ_UC_MISALIGN",
                    "HIGH",
                    0.0,
                    f"OpenCL intel_sub_group_block_read_uc* with unverified byte offset ({len(ucm_hits)} site(s); Xe1 load.ugm.d32x32t silently truncates ptr & ~3 on off_b=1,2,3): {ucm_hits[0]['file']}:{ucm_hits[0]['line']}",
                    {"hits": ucm_hits[:15]},
                )
            if epl_hits:
                add(
                    "AUDIT_XE_EVENT_POOL_IN_LOOP",
                    "HIGH",
                    0.0,
                    f"Level Zero zeEventPoolCreate inside hot loop ({len(epl_hits)} site(s); ~228 us/launch = 110x slower than nullptr/counter-based events): {epl_hits[0]['file']}:{epl_hits[0]['line']}",
                    {"hits": epl_hits[:15]},
                )
            if xarch_hits:
                add(
                    "AUDIT_XE_OPENCL_XMX_ARCH_OP",
                    "HIGH",
                    0.0,
                    f"OpenCL XMX op unsupported on target subgroup arch ({len(xarch_hits)} site(s); tf32/fp8/fp4 require Xe2 SIMD16, split_matrix_mad/dpasw is Xe1 SIMD8 only): {xarch_hits[0]['file']}:{xarch_hits[0]['line']}",
                    {"hits": xarch_hits[:15]},
                )
            if ad_hits:
                add(
                    "AUDIT_XE_ABS_DIFF_UCHAR4",
                    "MEDIUM",
                    0.0,
                    f"OpenCL abs_diff(uchar4) scalarized by IGC 26.44 to ~40 ops ({len(ad_hits)} site(s); 53.15 cyc/SIMD16 = 11.7x slower than native bfe/dp4a): {ad_hits[0]['file']}:{ad_hits[0]['line']}",
                    {"hits": ad_hits[:15]},
                )
            if cc_hits:
                add(
                    "AUDIT_XE_CACHE_CONFIG_NOOP",
                    "MEDIUM",
                    0.0,
                    f"zeKernelSetCacheConfig is a silent 1.000x no-op on DG2 ({len(cc_hits)} site(s); L1/SLM split is fixed from static slm_size): {cc_hits[0]['file']}:{cc_hits[0]['line']}",
                    {"hits": cc_hits[:15]},
                )
            if ccs_hits:
                add(
                    "AUDIT_XE_CCS_NOOP_DG2",
                    "MEDIUM",
                    0.0,
                    f"ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED is a silent 0.996-1.000x no-op on DG2 i915 & xe KMD 7.0 ({len(ccs_hits)} site(s)): {ccs_hits[0]['file']}:{ccs_hits[0]['line']}",
                    {"hits": ccs_hits[:15]},
                )
            if gr_hits:
                add(
                    "AUDIT_XE_GRAPH_CREATE_UNSUPPORTED",
                    "HIGH",
                    0.0,
                    f"zeGraphCreateExt fails with 0x78000004 on DG2 L0 26.44 ({len(gr_hits)} site(s); use CLOSED_REPLAY_CL 1.13 us/launch or MUTABLE_CL 1.45 us/launch): {gr_hits[0]['file']}:{gr_hits[0]['line']}",
                    {"hits": gr_hits[:15]},
                )
            if kts_hits:
                add(
                    "AUDIT_XE_EVENT_POOL_KERNEL_TIMESTAMP",
                    "MEDIUM",
                    0.0,
                    f"ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP adds +45% host launch tax ({len(kts_hits)} site(s); 5.85 vs 4.03 us -> use counter-based events or CS WaitOnMemory): {kts_hits[0]['file']}:{kts_hits[0]['line']}",
                    {"hits": kts_hits[:15]},
                )
            if zhs_hits:
                add(
                    "AUDIT_XE_ZEX_MEM_MISSING_HOST_SCOPE",
                    "HIGH",
                    0.0,
                    f"zexCommandListAppendWaitOnMemory/WriteToMemory missing ZEX_MEM_ACTION_SCOPE_FLAG_HOST (1<<2) ({len(zhs_hits)} site(s); skips GPU L3 invalidation on flags=0u host USM): {zhs_hits[0]['file']}:{zhs_hits[0]['line']}",
                    {"hits": zhs_hits[:15]},
                )
            if uacc_hits:
                add(
                    "AUDIT_XE_OPENCL_XMX_UNSIGNED_ACC",
                    "HIGH",
                    0.0,
                    f"OpenCL XMX integer matrix_mad passed unsigned uint* accumulator ({len(uacc_hits)} site(s); OpenCL requires signed int* accumulator even for u8/u4/u2): {uacc_hits[0]['file']}:{uacc_hits[0]['line']}",
                    {"hits": uacc_hits[:15]},
                )
            if tanh_hits:
                add(
                    "AUDIT_XE_TANH_SILU_SLOWPATH",
                    "HIGH",
                    0.0,
                    f"OpenCL tanh() in hot kernel on Xe1 ({len(tanh_hits)} site(s); 890 insts / 56 math.* = 7.01x slower than native_exp2 + native_recip): {tanh_hits[0]['file']}:{tanh_hits[0]['line']}",
                    {"hits": tanh_hits[:15]},
                )
            if gslm_hits:
                add(
                    "AUDIT_XE_GENERIC_PTR_SLM",
                    "MEDIUM",
                    0.0,
                    f"OpenCL __local SLM buffer assigned to generic pointer ({len(gslm_hits)} site(s); emits runtime SLM/UGM tag branch = 1.92x slower): {gslm_hits[0]['file']}:{gslm_hits[0]['line']}",
                    {"hits": gslm_hits[:15]},
                )
            if slut_hits:
                add(
                    "AUDIT_XE_SHFL_LUT_INDIRECT",
                    "MEDIUM",
                    0.0,
                    f"Dynamic 16-entry LUT via sub_group_shuffle(val, idx & 15) ({len(slut_hits)} site(s); emits r[a0.*] = 2.26x slower than __constant/SLM LUT): {slut_hits[0]['file']}:{slut_hits[0]['line']}",
                    {"hits": slut_hits[:15]},
                )
            if madv_hits:
                add(
                    "AUDIT_XE_MEM_ADVISE_NOOP",
                    "MEDIUM",
                    0.0,
                    f"zeCommandListAppendMemAdvise is a silent no-op on DG2 xe KMD 7.0 ({len(madv_hits)} site(s); Shared USM stays capped at ~200 GB/s -> use zeMemAllocDevice): {madv_hits[0]['file']}:{madv_hits[0]['line']}",
                    {"hits": madv_hits[:15]},
                )
            if zimp_hits:
                add(
                    "AUDIT_XE_ZEX_IMPORT_EU_HAZARD",
                    "HIGH",
                    0.0,
                    f"zexDriverImportExternalPointer on DG2 xe KMD 7.0 ({len(zimp_hits)} site(s); DMA-only — GPU EU kernels silently read 0x00000000! Use MADV_HUGEPAGE + DMA or zeMemAllocHost(0u) for EU): {zimp_hits[0]['file']}:{zimp_hits[0]['line']}",
                    {"hits": zimp_hits[:15]},
                )
            if odir_hits:
                add(
                    "AUDIT_XE_ODIRECT_HOST_USM_EFAULT",
                    "HIGH",
                    0.0,
                    f"O_DIRECT combined with zeMemAllocHost on DG2 xe KMD 7.0 ({len(odir_hits)} site(s); fails with errno=14 EFAULT, 0 B read -> use mmap(ANON)+MADV_HUGEPAGE+zexImport zero-copy BCS0 or 4 KiB bounce): {odir_hits[0]['file']}:{odir_hits[0]['line']}",
                    {"hits": odir_hits[:15]},
                )
            if msro_hits:
                add(
                    "AUDIT_XE_ZEX_IMPORT_MAP_SHARED_RO",
                    "HIGH",
                    0.0,
                    f"zexDriverImportExternalPointer on MAP_SHARED PROT_READ file mmap ({len(msro_hits)} site(s); returns 0x70000002 INVALID_ARGUMENT -> use MAP_PRIVATE PROT_READ|PROT_WRITE or anon MADV_HUGEPAGE): {msro_hits[0]['file']}:{msro_hits[0]['line']}",
                    {"hits": msro_hits[:15]},
                )
            if mamp_hits:
                add(
                    "AUDIT_XE_MMAP_MADV_NORMAL_AMP",
                    "MEDIUM",
                    0.0,
                    f"File-backed mmap without MADV_RANDOM/MADV_WILLNEED/O_DIRECT ({len(mamp_hits)} site(s); 27.8x read amplification on 4 KiB indexed loads -> use io_uring O_DIRECT + mlock T1): {mamp_hits[0]['file']}:{mamp_hits[0]['line']}",
                    {"hits": mamp_hits[:15]},
                )
            if vpin_hits:
                add(
                    "AUDIT_XE_VRAM_OVERCOMMIT_UNPINNED",
                    "MEDIUM",
                    0.0,
                    f"DG2 8 GiB VRAM overcommit/eviction path lacks zeContextMakeMemoryResident ({len(vpin_hits)} site(s); silent 69.4x TTM eviction cliff 378->5.5 GB/s above 7,965 MiB): {vpin_hits[0]['file']}:{vpin_hits[0]['line']}",
                    {"hits": vpin_hits[:15]},
                )
            if el3u_hits:
                add(
                    "AUDIT_XE_ESIMD_L3UC_REUSE_CLIFF",
                    "MEDIUM",
                    0.0,
                    f"ESIMD cache_hint::uncached (L3UC) with xmx::dpas ({len(el3u_hits)} site(s); 0% tax at M<=16 yet 2.13-2.81x slowdown at M>=64 -> gate L3UC strictly to M<=16): {el3u_hits[0]['file']}:{el3u_hits[0]['line']}",
                    {"hits": el3u_hits[:15]},
                )
            if lmd2_hits:
                add(
                    "AUDIT_XE_LMHEAD_LOGITS_D2H",
                    "HIGH",
                    0.0,
                    f"Full LM Head logits copied D2H ({len(lmd2_hits)} site(s); 1.81-2.64x slower at V=245K M=8 -> fuse register/SLM argmax or two-stage W4->W8 on GPU): {lmd2_hits[0]['file']}:{lmd2_hits[0]['line']}",
                    {"hits": lmd2_hits[:15]},
                )
            if pkv_hits:
                add(
                    "AUDIT_XE_PAGED_KV_PER_PAGE_ALLOC",
                    "HIGH",
                    0.0,
                    f"Per-page zeMemAllocDevice inside KV pool loop ({len(pkv_hits)} site(s); 4.22-4.89x PPGTT/TLB collapse + 4.8-33.7 ms alloc tax -> use one 2 MiB-aligned slab + page_table): {pkv_hits[0]['file']}:{pkv_hits[0]['line']}",
                    {"hits": pkv_hits[:15]},
                )
            if tk_hits:
                add(
                    "AUDIT_XE_TOPK_D2H_CPU_SORT",
                    "HIGH",
                    0.0,
                    f"D2H logits + CPU nth_element/partial_sort ({len(tk_hits)} site(s); 16.8-97.2x slower than on-GPU Radix1024+Bitonic512 at V=245K K=64, 0 D2H): {tk_hits[0]['file']}:{tk_hits[0]['line']}",
                    {"hits": tk_hits[:15]},
                )
            if other_hits:
                add(
                    "AUDIT_XE_SOURCE_TRAP",
                    "MEDIUM",
                    0.0,
                    f"Intel Xe driver/compiler source trap ({len(other_hits)} site(s)): {other_hits[0]['code']} at {other_hits[0]['file']}:{other_hits[0]['line']}",
                    {"hits": other_hits[:15]},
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
        "backend": backend,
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

