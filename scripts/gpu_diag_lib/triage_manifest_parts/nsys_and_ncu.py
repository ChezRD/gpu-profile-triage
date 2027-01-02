"""NSYS and NCU finding extraction and kernel-name matching for triage manifests."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from ..parsing import _compact_kname, build_kernel_lookup, match_kernel_lookup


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



def _build_nsys_matcher(nsys_data: dict[str, Any] | None) -> Callable[[str], tuple[str, float, float]]:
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

    return _match_nsys_name


def _collect_nsys_findings(
    nsys_data: dict[str, Any],
    add: Callable[[str, str, float, str, dict[str, Any]], None],
    *,
    min_kernel_pct: float,
    min_gap_ms: float,
    group_similar: bool,
) -> None:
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



def _collect_ncu_findings(
    ncu_data: dict[str, Any],
    nsys_data: dict[str, Any] | None,
    _match_nsys_name: Callable[[str], tuple[str, float, float]],
    add: Callable[[str, str, float, str, dict[str, Any]], None],
    *,
    group_similar: bool,
) -> None:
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

