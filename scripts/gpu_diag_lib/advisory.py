"""Roofline headroom estimator and deterministic KB advisory report engine."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .kb_routing import build_hot_op_checklists, recommend_for_finding
from .ledger import annotate_advice_with_ledger
from .parsing import _load_json_report
from .recipes_io import load_recipe_index
from .triage_manifest import build_manifest


def _detect_framework(manifest: dict[str, Any]) -> str:
    blob = json.dumps(manifest.get("findings", []), ensure_ascii=False).lower()
    if any(tok in blob for tok in ("aten::", "triton_", "torch", "inductor", "cutlass_gemm_triton")):
        return "pytorch"
    return "native"


def compute_headroom(
    nsys_path: Path,
    *,
    ncu_path: Path | None = None,
    reference_ms: float | None = None,
    bytes_per_round_gb: float | None = None,
    bw_gb_s: float | None = None,
    t0_us: float = 1.5,
    rounds: int | None = None,
    constraint_tax_pct: float = 0.0,
) -> dict[str, Any]:
    """Build conserved 4-bucket headroom ledger: physical_floor + kernel_excess + idle_overhead + unattributed == reference."""
    ns = json.loads(nsys_path.read_text(encoding="utf-8"))
    if ns.get("kind") != "nsys":
        raise RuntimeError(f"Expected kind=nsys in {nsys_path}, got {ns.get('kind')!r}")
    s = ns["summary"]
    g = ns.get("gpu") or {}
    eff_rounds = rounds or s.get("rounds") or 1
    unit = "round" if (rounds or s.get("rounds")) else "window"

    win_ms = float(s["window_ms"]) / eff_rounds
    busy_ms = float(s["gpu_busy_ms"]) / eff_rounds
    idle_ms = float(s["gpu_idle_ms"]) / eff_rounds
    launches = float(s["total_kernel_launches"]) / eff_rounds
    ref_ms = float(reference_ms) if reference_ms is not None else win_ms

    eff_bw = float(bw_gb_s) if bw_gb_s else float(g.get("bw_gb_s") or 0.0)
    bw_source = "user_measured" if bw_gb_s else "trace_hardware_attr"
    warnings: list[str] = []
    if not bw_gb_s:
        warnings.append("Using trace hardware attribute BW; pass `--bw-gb-s` from a cold-L2 keep-warm probe for exact attainable roofline.")

    ncu_data = _load_json_report(ncu_path, ("ncu",)) if ncu_path else None
    weighted_dram_pct: float | None = None
    weighted_tc_pct: float | None = None
    ncu_coverage_pct: float | None = None
    ncu_coverage_sufficient = True
    missing_top_kernels: list[str] = []
    if ncu_data and ncu_data.get("kernels"):
        def _norm_kname(name: str) -> str:
            s = re.sub(r"^\s*(?:void|__global__)\s+", "", name).strip()
            # Strip trailing function parameter list `(...)` if raw signature slipped in
            if s.endswith(")"):
                depth = 0
                cut = -1
                for i in range(len(s) - 1, -1, -1):
                    if s[i] == ")":
                        depth += 1
                    elif s[i] == "(":
                        depth -= 1
                        if depth == 0:
                            cut = i
                            break
                if cut > 0:
                    s = s[:cut].strip()
            s = s.replace("(bool)1", "true").replace("(bool)0", "false")
            s = re.sub(r"\((?:unsigned\s+)?(?:char|short|int|long(?:\s+long)?)\)", "", s)
            s = re.sub(r"(?:[A-Za-z_][A-Za-z0-9_]*::)+", "", s)
            return s.replace(" ", "").strip()

        nsys_kernels = ns.get("kernels") or []
        nsys_tot_ms = sum(float(k.get("total_ms") or 0.0) for k in nsys_kernels)
        ncu_by_exact: dict[str, dict[str, Any]] = {}
        # NCU CSV can print a bool argument as bare 0/1. Derive candidate
        # spellings only from typed NSYS signatures, never from a base name.
        numeric_aliases: dict[str, set[str]] = {}
        for sk in nsys_kernels:
            signature = _norm_kname(str(sk.get("short_name") or ""))
            numeric = re.sub(
                r"(?<=[<,])(true|false)(?=[,>])",
                lambda m: "1" if m[1] == "true" else "0",
                signature,
            )
            numeric_aliases.setdefault(numeric, set()).add(signature)
        for nk in ncu_data["kernels"]:
            raw = str(nk.get("short_name") or "")
            key = _norm_kname(raw)
            if not key or (nk.get("headline") or {}).get("dram_pct") is None:
                continue
            candidates = numeric_aliases.get(key, set())
            if candidates and re.search(r"(?<=[<,])[01](?=[,>])", raw.replace(" ", "")):
                if len(candidates) != 1:
                    warnings.append(f"AMBIGUOUS_NCU_SPECIALIZATION: skipping {raw}")
                    continue
                key = next(iter(candidates))
            ncu_by_exact[key] = nk

        tot_w = 0.0
        sum_dr = 0.0
        sum_tc = 0.0
        has_tc = False
        matched_nsys_ms = 0.0
        if nsys_kernels and nsys_tot_ms > 0:
            for sk in nsys_kernels:
                sn = str(sk.get("short_name") or "")
                kms = float(sk.get("total_ms") or 0.0)
                nk = ncu_by_exact.get(_norm_kname(sn))
                if nk is not None:
                    matched_nsys_ms += kms
                    h = nk.get("headline") or {}
                    dr = h.get("dram_pct")
                    tc = h.get("tensor_pct")
                    if dr is not None and kms > 0:
                        tot_w += kms
                        sum_dr += kms * float(dr)
                    if tc is not None and kms > 0:
                        has_tc = True
                        sum_tc += kms * float(tc)
                elif float(sk.get("pct_kernel_time") or 0.0) >= 5.0:
                    missing_top_kernels.append(f"{sn} ({sk.get('pct_kernel_time')}%)")
            ncu_coverage_pct = round(100.0 * matched_nsys_ms / nsys_tot_ms, 4)
            ncu_coverage_sufficient = matched_nsys_ms >= 0.6 * nsys_tot_ms
            if not ncu_coverage_sufficient:
                miss_s = ", ".join(missing_top_kernels[:5]) or "major trace kernels"
                warnings.append(
                    f"PARTIAL_NCU_COVERAGE: NCU covers only {ncu_coverage_pct:g}% of nsys kernel time "
                    f"(missing top kernels: {miss_s}); refusing to extrapolate partial NCU to whole-model floor!"
                )
        else:
            # Fallback if nsys had no kernel list: weight by NCU duration_us
            for nk in ncu_data["kernels"]:
                h = nk.get("headline") or {}
                dur = float(h.get("duration_us") or 0.0)
                if dur <= 0:
                    continue
                dr = h.get("dram_pct")
                tc = h.get("tensor_pct")
                if dr is not None:
                    tot_w += dur
                    sum_dr += dur * float(dr)
                if tc is not None:
                    has_tc = True
                    sum_tc += dur * float(tc)

        if tot_w > 0:
            weighted_dram_pct = round(sum_dr / tot_w, 1)
            if has_tc:
                weighted_tc_pct = round(sum_tc / tot_w, 1)

    floor_source = "none"
    rounds_unit_mismatch = False
    if bytes_per_round_gb is not None and eff_bw > 0:
        byte_floor_ms = (bytes_per_round_gb / eff_bw) * 1000.0
        if unit == "window" and reference_ms is None and int(s.get("total_kernel_launches") or 0) >= 200 and win_ms > 5.0 * max(1e-6, byte_floor_ms):
            rounds_unit_mismatch = True
            warnings.append(
                f"ROUNDS_UNIT_MISMATCH: `--bytes-per-round {bytes_per_round_gb}` is per-round ({byte_floor_ms:.2f} ms floor), "
                f"but nsys trace has no `rounds` (unit=window, window_ms={win_ms:.2f}, launches={int(launches)}). "
                "Pass `--rounds <N>` (or re-run `nsys --rounds <N>`) so floor and reference use the same unit."
            )
        launch_floor_ms = (launches * t0_us) / 1000.0
        physical_floor_ms = min(busy_ms, byte_floor_ms + launch_floor_ms)
        floor_source = f"bytes({bytes_per_round_gb}GB)/bw({eff_bw}GB/s)+launches({launches:.0f})*{t0_us}us"
    elif weighted_dram_pct is not None and ncu_coverage_sufficient:
        physical_floor_ms = busy_ms * min(1.0, weighted_dram_pct / 100.0)
        floor_source = f"ncu_weighted_dram_pct({weighted_dram_pct}%, cov={ncu_coverage_pct}%)"
    elif not ncu_coverage_sufficient:
        physical_floor_ms = 0.0
        floor_source = f"insufficient_ncu_coverage({ncu_coverage_pct}%<60%)"
    else:
        physical_floor_ms = 0.0
        warnings.append("No `--bytes-per-round` or `--ncu` provided -> physical_floor_ms=0 (pass one to split physical_floor vs kernel_excess).")

    kernel_excess_ms = max(0.0, busy_ms - physical_floor_ms)
    unattributed_ms = ref_ms - (physical_floor_ms + kernel_excess_ms + idle_ms)
    unattr_pct = round(100.0 * abs(unattributed_ms) / max(1e-6, ref_ms), 2)
    attainable_pct = round(100.0 * physical_floor_ms / max(1e-6, ref_ms), 2) if physical_floor_ms > 0 else None
    gpu_busy_pct = round(100.0 * busy_ms / max(1e-6, win_ms), 2)

    false_sat = bool(
        ncu_coverage_sufficient
        and gpu_busy_pct >= 97.0
        and weighted_dram_pct is not None
        and weighted_dram_pct < 40.0
        and (weighted_tc_pct is None or weighted_tc_pct < 40.0)
    )
    if false_sat:
        warnings.append(
            f"FALSE_SATURATION_GPU_BUSY_99: GPU-busy={gpu_busy_pct}% looks saturated, but NCU weighted DRAM={weighted_dram_pct}% / TC={weighted_tc_pct}% -> large kernel_excess_ms!"
        )
    if unattr_pct > 25.0:
        warnings.append(
            f"UNATTRIBUTED_GT_25PCT: |unattributed|={unattr_pct}% ({unattributed_ms:+.3f} ms vs ref {ref_ms:.3f} ms) -> fix profiling/observer overhead before tuning."
        )

    if (
        unattr_pct > 25.0
        or rounds_unit_mismatch
        or (ncu_data is not None and not ncu_coverage_sufficient and (bytes_per_round_gb is None or (ncu_coverage_pct or 0.0) == 0.0))
        or any("GRAPH_KERNELS_HIDDEN" in w for w in ns.get("warnings", []))
    ):
        verdict = "DIAGNOSE"
    elif idle_ms / max(1e-6, ref_ms) > 0.05 or false_sat or (attainable_pct is not None and attainable_pct < 75.0) or (ncu_data is not None and not ncu_coverage_sufficient):
        verdict = "CONTINUE"
    elif attainable_pct is not None and attainable_pct >= 80.0:
        verdict = "PIVOT"
    else:
        verdict = "CONTINUE"

    return {
        "kind": "headroom",
        "unit": unit,
        "rounds": eff_rounds,
        "verdict": verdict,
        "reference_ms": round(ref_ms, 3),
        "physical_floor_ms": round(physical_floor_ms, 3),
        "kernel_excess_ms": round(kernel_excess_ms, 3),
        "idle_overhead_ms": round(idle_ms, 3),
        "unattributed_ms": round(unattributed_ms, 3),
        "unattributed_pct": unattr_pct,
        "gpu_busy_pct": gpu_busy_pct,
        "attainable_pct": attainable_pct,
        "constraint_tax_pct": constraint_tax_pct,
        "weighted_ncu_dram_pct": weighted_dram_pct,
        "weighted_ncu_tc_pct": weighted_tc_pct,
        "ncu_coverage_pct": ncu_coverage_pct,
        "ncu_coverage_sufficient": ncu_coverage_sufficient,
        "missing_top_kernels": missing_top_kernels[:8],
        "false_saturation_alert": false_sat,
        "floor_source": floor_source,
        "bw_source": bw_source,
        "warnings": warnings,
    }


def _priority_tier(cat: str) -> int:
    if cat.startswith(("NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE", "NSYS_ALLOC", "NSYS_STAGING", "NSYS_GRAPH", "NSYS_TINY_GRID", "AUDIT_HOST_POLLING")):
        return 1
    if cat in ("AUDIT_FP_BUFFERS", "AUDIT_BANNED", "NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION") or cat.startswith("AUDIT_FP_MAT_"):
        return 2
    if cat in ("NSYS_KERNEL", "NSYS_LONG_TAIL_KERNELS", "AUDIT_DEAD_CODE"):
        return 3
    return 4


def advise_report(
    input_path: Path,
    *,
    backend: str = "cuda",
    framework: str = "auto",
    top: int = 12,
    headroom_path: Path | None = None,
    index_path: Path | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    kind = raw.get("kind")
    if not kind and "findings" in raw and "manifest_sha256" in raw:
        kind = "manifest"
    if kind == "nsys":
        manifest = build_manifest(nsys_data=raw)
    elif kind == "ncu":
        manifest = build_manifest(ncu_data=raw)
    elif kind == "audit":
        manifest = build_manifest(audit_data=raw)
    elif kind == "manifest":
        manifest = raw
    else:
        raise RuntimeError(f"Unsupported input kind for advise: {kind!r} (expected manifest/nsys/ncu/audit)")

    eff_fw = _detect_framework(manifest) if framework == "auto" else framework
    headroom = json.loads(headroom_path.read_text(encoding="utf-8")) if headroom_path else None
    recipes = load_recipe_index(index_path)
    findings = list(manifest.get("findings", []))

    # Determine strategic decision (CONTINUE / DIAGNOSE / PIVOT / STOP)
    cats = [f["category"] for f in findings]
    high_findings = [f for f in findings if f.get("severity") == "HIGH"]
    has_blind_spot = any(c in ("NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS",) for c in cats)
    has_autonomy_fail = any(c in ("NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE_MEMCPY", "AUDIT_HOST_POLLING_LOOP") for c in cats)
    has_spills_or_bans = any(
        c in ("AUDIT_SPILL", "AUDIT_BANNED", "NCU_FP_PIPELINE_VIOLATION", "NSYS_FP_MATERIALIZATION_IN_TRACE")
        or c.startswith("AUDIT_FP_MAT_")
        for c in cats
    )
    hr_unattr = float((headroom or {}).get("unattributed_pct") or 0.0)
    hr_att = (headroom or {}).get("attainable_pct")
    hr_false_sat = bool((headroom or {}).get("false_saturation_alert"))
    bw_only = bool(findings) and not has_autonomy_fail and not has_spills_or_bans and not hr_false_sat and all(
        "MEMORY_BW_BOUND" in json.dumps(f) or f["category"] == "NSYS_KERNEL"
        for f in high_findings
    ) and bool(high_findings) and (kind == "ncu" or manifest.get("sources", {}).get("ncu") is not None)

    if has_blind_spot or hr_unattr > 25.0:
        decision = "DIAGNOSE"
        reason = (
            f"Unattributed headroom residual is {hr_unattr}% (>25%). Fix trace attribution / observer overhead before tuning."
            if hr_unattr > 25.0
            else "Profiler blind spot detected (e.g. CUDA Graph kernels hidden in nsys). Re-capture with `--cuda-graph-trace=node` / `--graph-profiling node` before editing."
        )
    elif not findings:
        decision = "STOP"
        reason = "0 open findings in manifest; verify 2-turn parity & multi-context matrix diff or re-profile from Step 0."
    elif hr_false_sat:
        decision = "CONTINUE"
        if (headroom or {}).get("mode") == "ncu_only":
            lo = (headroom or {}).get("local_optimum_kernels") or []
            lo_s = ", ".join(str(x) for x in lo[:4])
            reason = (
                f"NCU-ONLY LOW ROOF-CEILING (FALSE SATURATION): {len(lo)} hot kernel(s) below 50% DRAM/TC/SM ceiling"
                + (f" ({lo_s})" if lo_s else "")
                + " — pass `--nsys` for timeline GPU-busy & 4-bucket ms attribution."
            )
        else:
            reason = "FALSE SATURATION: GPU-busy >= 97% but NCU DRAM/TC utilization is < 40% -> large kernel_excess_ms remains."
    elif has_autonomy_fail or has_spills_or_bans:
        decision = "CONTINUE"
        reason = "High-leverage system autonomy, idle-gap, PCIe, spill, or materialization defects remain; attack Tier-1/Tier-2 items in descending loss_ms."
    elif bw_only or (hr_att is not None and float(hr_att) >= 80.0):
        decision = "PIVOT"
        reason = "Active kernels are near attainable bandwidth floor (>=80%) with clean autonomy/spills; pivot from micro-tuning to work reduction (speculation, quantization, coarse BMMA KV pre-filter, certified Q8 head screen, epilogue fusion)."
    else:
        decision = "CONTINUE"
        reason = f"{len(high_findings)} HIGH and {len(findings) - len(high_findings)} MEDIUM findings with concrete optimization levers."

    ordered = sorted(
        findings,
        key=lambda f: (_priority_tier(f["category"]), 0 if f["severity"] == "HIGH" else 1, -float(f.get("impact_ms") or 0.0), f["id"]),
    )
    recs_out: list[dict[str, Any]] = []
    plan_agg: dict[str, dict[str, Any]] = {}
    anti_agg: dict[str, dict[str, Any]] = {}
    for f in ordered[:top]:
        m = recommend_for_finding(f, recipes, backend=backend, framework=eff_fw, max_try=3, max_anti=2)
        recs_out.append({
            "id": f["id"],
            "tier": _priority_tier(f["category"]),
            "severity": f["severity"],
            "impact_ms": f.get("impact_ms", 0.0),
            "category": f["category"],
            "title": str(f["title"])[:140],
            "try_recipes": [{"id": r["id"], "verdict": r["verdict"]} for r in m["try_recipes"]],
            "anti_warnings": [{"id": a["id"]} for a in m["anti_warnings"]],
        })
        imp = float(f.get("impact_ms") or 0.0)
        for r in m["try_recipes"]:
            ent = plan_agg.setdefault(r["id"], {"id": r["id"], "verdict": r["verdict"], "hook": r["hook"], "best_tier": 9, "combined_impact_ms": 0.0, "findings": []})
            ent["best_tier"] = min(ent["best_tier"], _priority_tier(f["category"]))
            ent["combined_impact_ms"] = round(ent["combined_impact_ms"] + imp, 3)
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])
        for a in m["anti_warnings"]:
            ent = anti_agg.setdefault(a["id"], {"id": a["id"], "hook": a["hook"], "findings": []})
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])

    hot_op_checklists = build_hot_op_checklists(findings, recipes, backend=backend, framework=eff_fw, top_k=8)
    for chk in hot_op_checklists:
        imp_op = float(chk.get("total_impact_ms") or 0.0)
        fids = chk.get("findings") or []
        for wr in (chk.get("win_recipes") or [])[:2]:
            ent = plan_agg.setdefault(
                wr["id"],
                {"id": wr["id"], "verdict": wr["verdict"], "hook": wr["hook"], "best_tier": 3, "combined_impact_ms": 0.0, "findings": []},
            )
            ent["best_tier"] = min(ent["best_tier"], 3)
            ent["combined_impact_ms"] = max(ent["combined_impact_ms"], round(imp_op, 3))
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)
        for ar in (chk.get("anti_recipes") or [])[:1]:
            ent = anti_agg.setdefault(ar["id"], {"id": ar["id"], "hook": ar["hook"], "findings": []})
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)

    top_action_plan = sorted(plan_agg.values(), key=lambda x: (x["best_tier"], -x["combined_impact_ms"], x["id"]))[:10]
    top_anti_traps = sorted(anti_agg.values(), key=lambda x: (-len(x["findings"]), x["id"]))[:8]

    guardrail_ids = [
        "single-launch-bytes-set-the-bandwidth-roofline",
        "ceiling-estimates-expire-when-the-tip-moves",
        "two-turn-replay-parity-and-multi-context-gate",
        "feedback-rollout-gate-length-must-match-production",
    ]
    by_id = {r["id"]: r for r in recipes}
    guardrails = [
        {"id": gid, "verdict": by_id[gid]["verdict"], "hook": by_id[gid]["hook"][:220]}
        for gid in guardrail_ids
        if gid in by_id
    ]

    rep = {
        "kind": "advice",
        "source": str(input_path),
        "backend": backend,
        "framework": eff_fw,
        "recipe_corpus_size": len(recipes),
        "decision": decision,
        "decision_reason": reason,
        "headroom": headroom,
        "finding_count": len(findings),
        "top_action_plan": top_action_plan,
        "top_anti_traps": top_anti_traps,
        "hot_op_checklists": hot_op_checklists,
        "recommendations": recs_out,
        "method_guardrails": guardrails,
    }
    return annotate_advice_with_ledger(rep, ledger_path)


