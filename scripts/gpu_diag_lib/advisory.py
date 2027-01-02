"""Roofline headroom estimator and deterministic KB advisory report engine."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .kb_routing import build_hot_op_checklists, recommend_for_finding
from .ledger import annotate_advice_with_ledger
from .parsing import _load_json_report, normalize_kernel_sig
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
    if ns.get("kind") not in ("nsys", "xe_trace"):
        raise RuntimeError(f"Expected kind=nsys|xe_trace in {nsys_path}, got {ns.get('kind')!r}")
    s = ns["summary"]
    g = ns.get("gpu") or {}
    eff_rounds = rounds or s.get("rounds") or 1
    unit = "round" if (rounds or s.get("rounds")) else "window"

    win_ms = float(s["window_ms"]) / eff_rounds
    busy_ms = float(s["gpu_busy_ms"]) / eff_rounds
    idle_ms = float(s["gpu_idle_ms"]) / eff_rounds
    launches = float(s["total_kernel_launches"]) / eff_rounds
    ref_ms = float(reference_ms) if reference_ms is not None else win_ms

    eff_bw = float(bw_gb_s) if bw_gb_s else float(g.get("bw_gb_s") or g.get("memory_bandwidth_gb_s") or 0.0)
    bw_source = "user_measured" if bw_gb_s else "trace_hardware_attr"
    warnings: list[str] = []
    if not bw_gb_s:
        warnings.append("Using trace hardware attribute BW; pass `--bw-gb-s` from a cold-L2 keep-warm probe for exact attainable roofline.")

    ncu_data = _load_json_report(ncu_path, ("ncu",)) if ncu_path else None
    weighted_dram_pct: float | None = None
    weighted_tc_pct: float | None = None
    weighted_sm_pct: float | None = None
    weighted_peak_pct: float | None = None
    weighted_roof_pct: float | None = None
    ncu_coverage_pct: float | None = None
    ncu_coverage_sufficient = True
    missing_top_kernels: list[str] = []
    if ncu_data and ncu_data.get("kernels"):
        nsys_kernels = ns.get("kernels") or []
        nsys_tot_ms = sum(float(k.get("total_ms") or 0.0) for k in nsys_kernels)
        ncu_by_exact: dict[str, dict[str, Any]] = {}
        # Build full-namespace primary map + unambiguous numeric-bool & outer/inner-ns fallback maps from NSYS signatures.
        nsys_full_sigs: set[str] = set()
        numeric_aliases: dict[str, set[str]] = {}
        outer_aliases: dict[str, set[str]] = {}
        bare_aliases: dict[str, set[str]] = {}
        relaxed_aliases: dict[str, set[str]] = {}
        for sk in nsys_kernels:
            sn_raw = str(sk.get("short_name") or "")
            sig_full = normalize_kernel_sig(sn_raw, strip_ns="none")
            if not sig_full:
                continue
            nsys_full_sigs.add(sig_full)
            numeric_aliases.setdefault(normalize_kernel_sig(sn_raw, strip_ns="none", bool_to_num=True), set()).add(sig_full)
            outer_aliases.setdefault(normalize_kernel_sig(sn_raw, strip_ns="outer"), set()).add(sig_full)
            bare_aliases.setdefault(normalize_kernel_sig(sn_raw, strip_ns="all"), set()).add(sig_full)
            relaxed_aliases.setdefault(
                normalize_kernel_sig(sn_raw, strip_ns="all", strip_inner_ns=True, bool_to_num=True), set()
            ).add(sig_full)

        def _ns_compat(q_s: str, c_s: str) -> bool:
            q_h = q_s.split("<", 1)[0]
            c_h = c_s.split("<", 1)[0]
            return ("::" not in q_h) or ("::" not in c_h) or q_h == c_h or q_h.endswith("::" + c_h) or c_h.endswith("::" + q_h)

        for nk in ncu_data["kernels"]:
            raw = str(nk.get("short_name") or "")
            sig_full = normalize_kernel_sig(raw, strip_ns="none")
            h_nk = nk.get("headline") or {}
            if not sig_full or not any(h_nk.get(m) is not None for m in ("dram_pct", "tensor_pct", "sm_pct")):
                continue
            has_bare_01 = bool(re.search(r"(?<=[<,])[01](?=[,>])", raw.replace(" ", "")))
            num_key = normalize_kernel_sig(raw, strip_ns="none", bool_to_num=True)
            num_cands = numeric_aliases.get(num_key, set())
            matched_key: str | None = None
            if has_bare_01 and len(num_cands) > 1:
                warnings.append(f"AMBIGUOUS_NCU_SPECIALIZATION: skipping {raw}")
                continue
            if sig_full in nsys_full_sigs:
                matched_key = sig_full
            elif len(num_cands) == 1:
                matched_key = next(iter(num_cands))
            else:
                for alias_map, alias_key in (
                    (outer_aliases, normalize_kernel_sig(raw, strip_ns="outer")),
                    (bare_aliases, normalize_kernel_sig(raw, strip_ns="all")),
                    (relaxed_aliases, normalize_kernel_sig(raw, strip_ns="all", strip_inner_ns=True, bool_to_num=True)),
                ):
                    cands = alias_map.get(alias_key, set())
                    if len(cands) == 1:
                        cand = next(iter(cands))
                        if _ns_compat(sig_full, cand):
                            matched_key = cand
                            break
                    elif len(cands) > 1:
                        warnings.append(f"AMBIGUOUS_NCU_SPECIALIZATION: skipping {raw}")
                        matched_key = None
                        break
            if matched_key is not None:
                ncu_by_exact[matched_key] = nk

        tot_w_dr = 0.0
        tot_w_tc = 0.0
        tot_w_sm = 0.0
        tot_w_peak = 0.0
        tot_w_roof = 0.0
        sum_dr = 0.0
        sum_tc = 0.0
        sum_sm = 0.0
        sum_peak = 0.0
        sum_roof = 0.0
        matched_nsys_ms = 0.0

        def _accum_kernel_util(w: float, h: dict[str, Any]) -> None:
            nonlocal tot_w_dr, tot_w_tc, tot_w_sm, tot_w_peak, tot_w_roof
            nonlocal sum_dr, sum_tc, sum_sm, sum_peak, sum_roof
            if w <= 0.0:
                return
            dr = h.get("dram_pct")
            tc = h.get("tensor_pct")
            sm = h.get("sm_pct")
            if dr is not None:
                tot_w_dr += w
                sum_dr += w * float(dr)
            if tc is not None:
                tot_w_tc += w
                sum_tc += w * float(tc)
            if sm is not None:
                tot_w_sm += w
                sum_sm += w * float(sm)
            k_pcts = [float(p) for p in (dr, tc, sm) if p is not None]
            if k_pcts:
                tot_w_peak += w
                sum_peak += w * min(100.0, max(k_pcts))
            roof_pcts = [float(p) for p in (dr, tc) if p is not None]
            if roof_pcts:
                tot_w_roof += w
                sum_roof += w * min(100.0, max(roof_pcts))

        if nsys_kernels and nsys_tot_ms > 0:
            for sk in nsys_kernels:
                sn = str(sk.get("short_name") or "")
                kms = float(sk.get("total_ms") or 0.0)
                nk = ncu_by_exact.get(normalize_kernel_sig(sn, strip_ns="none"))
                if nk is not None:
                    matched_nsys_ms += kms
                    _accum_kernel_util(kms, nk.get("headline") or {})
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
                _accum_kernel_util(float(h.get("duration_us") or 0.0), h)

        if tot_w_dr > 0:
            weighted_dram_pct = round(sum_dr / tot_w_dr, 1)
        if tot_w_tc > 0:
            weighted_tc_pct = round(sum_tc / tot_w_tc, 1)
        if tot_w_sm > 0:
            weighted_sm_pct = round(sum_sm / tot_w_sm, 1)
        if tot_w_peak > 0:
            weighted_peak_pct = round(sum_peak / tot_w_peak, 1)
        if tot_w_roof > 0:
            weighted_roof_pct = round(sum_roof / tot_w_roof, 1)
    elif ncu_data is not None:
        ncu_coverage_pct = 0.0
        ncu_coverage_sufficient = False
        warnings.append("PARTIAL_NCU_COVERAGE: NCU report contains 0 kernels (0.0% coverage); re-capture NCU before tuning.")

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
    elif weighted_peak_pct is not None and ncu_coverage_sufficient:
        physical_floor_ms = busy_ms * min(1.0, weighted_peak_pct / 100.0)
        floor_source = f"ncu_weighted_peak_pct(peak={weighted_peak_pct}%,dram={weighted_dram_pct}%,tc={weighted_tc_pct}%,sm={weighted_sm_pct}%,cov={ncu_coverage_pct}%)"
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
        and weighted_peak_pct is not None
        and weighted_peak_pct < 60.0
        and (weighted_roof_pct is None or weighted_roof_pct < 40.0)
    )
    if false_sat:
        warnings.append(
            f"FALSE_SATURATION_GPU_BUSY_99: GPU-busy={gpu_busy_pct}% looks saturated, but NCU weighted peak={weighted_peak_pct}% (DRAM={weighted_dram_pct}% / TC={weighted_tc_pct}%) -> large kernel_excess_ms!"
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
        "weighted_ncu_sm_pct": weighted_sm_pct,
        "weighted_ncu_peak_pct": weighted_peak_pct,
        "ncu_coverage_pct": ncu_coverage_pct,
        "ncu_coverage_sufficient": ncu_coverage_sufficient,
        "missing_top_kernels": missing_top_kernels[:8],
        "false_saturation_alert": false_sat,
        "floor_source": floor_source,
        "bw_source": bw_source,
        "warnings": warnings,
    }


def _priority_tier(f_or_cat: str | dict[str, Any]) -> int:
    if isinstance(f_or_cat, dict):
        cat = str(f_or_cat.get("category") or "")
        sev = str(f_or_cat.get("severity") or "").upper()
        ev = f_or_cat.get("evidence") if isinstance(f_or_cat.get("evidence"), dict) else {}
    else:
        cat = str(f_or_cat or "")
        sev = ""
        ev = {}
    if cat.startswith((
        "NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE", "NSYS_ALLOC", "NSYS_STAGING",
        "NSYS_GRAPH", "NSYS_TINY_GRID", "NSYS_BIMODAL", "NSYS_CV_GATE", "NSYS_HIGH_RUN_VARIANCE",
        "AUDIT_HOST_POLLING", "AUDIT_SPILL", "NCU_SPILL_BOUND",
    )):
        return 1
    if cat == "NCU_KERNEL_TRIAGE":
        dgs = ev.get("diagnoses") if isinstance(ev.get("diagnoses"), list) else []
        pats = {str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper() for dg in dgs}
        if "SPILL_BOUND" in pats or "FP_PIPELINE_VIOLATION" in pats or sev == "HIGH":
            return 2
        return 3
    if (
        cat in (
            "AUDIT_FP_BUFFERS", "AUDIT_BANNED", "AUDIT_SMEM_BYTE_WIDE_ACCESS",
            "AUDIT_SFU_MUFU_OFFLOAD", "AUDIT_IMAD_WIDE_HI",
            "NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION",
        )
        or cat.startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_"))
    ):
        return 2
    if cat.startswith("NCU_") and sev == "HIGH":
        return 2
    if cat in ("NSYS_KERNEL", "NSYS_LONG_TAIL_KERNELS") or cat.startswith("NCU_"):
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
    if backend == "cuda" and (raw.get("backend") in ("intel_xe", "sycl") or kind in ("xe_trace", "xe_hotspots", "xe_audit")):
        backend = "sycl"
    if kind in ("nsys", "xe_trace"):
        manifest = build_manifest(nsys_data=raw, backend=backend)
    elif kind in ("ncu", "xe_hotspots"):
        manifest = build_manifest(ncu_data=raw, backend=backend)
    elif kind in ("audit", "xe_audit"):
        manifest = build_manifest(audit_data=raw, backend=backend)
    elif kind == "manifest":
        manifest = raw
    else:
        raise RuntimeError(f"Unsupported input kind for advise: {kind!r} (expected manifest/nsys/ncu/audit/xe_trace/xe_hotspots/xe_audit)")

    eff_fw = _detect_framework(manifest) if framework == "auto" else framework
    headroom = _load_json_report(headroom_path, ("headroom",)) if headroom_path else None
    recipes = load_recipe_index(index_path)
    findings = list(manifest.get("findings", []))

    # Determine strategic decision (CONTINUE / DIAGNOSE / PIVOT / STOP)
    cats = [f["category"] for f in findings]
    high_findings = [f for f in findings if f.get("severity") == "HIGH"]
    has_blind_spot = any(
        c in (
            "NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS",
            "NSYS_BIMODAL_REGIME_DETECTED",
            "NSYS_BIMODAL_CAPTURE",
            "NSYS_CV_GATE_FAILED",
            "NSYS_HIGH_RUN_VARIANCE",
        )
        for c in cats
    )
    has_autonomy_fail = any(
        c in (
            "NSYS_GPU_AUTONOMY",
            "NSYS_GPU_IDLE",
            "NSYS_PCIE_MEMCPY",
            "NSYS_ALLOC_IN_HOT_WINDOW",
            "NSYS_STAGING_PAGEABLE_MEMCPY",
            "NSYS_TINY_GRID_GLUE_STORM",
            "AUDIT_HOST_POLLING_LOOP",
        )
        for c in cats
    )

    def _has_ncu_hard_defect(f: dict[str, Any]) -> bool:
        ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        dgs = ev_f.get("diagnoses")
        if isinstance(dgs, list):
            for dg in dgs:
                pat = str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper()
                if pat in ("SPILL_BOUND", "FP_PIPELINE_VIOLATION"):
                    return True
        return False

    has_spills_or_bans = any(
        f["category"] in (
            "AUDIT_SPILL",
            "AUDIT_BANNED",
            "AUDIT_SMEM_BYTE_WIDE_ACCESS",
            "NCU_FP_PIPELINE_VIOLATION",
            "NCU_SPILL_BOUND",
            "NSYS_FP_MATERIALIZATION_IN_TRACE",
        )
        or f["category"].startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_"))
        or (f["category"] == "NCU_KERNEL_TRIAGE" and _has_ncu_hard_defect(f))
        for f in findings
    )
    hr_unattr = float((headroom or {}).get("unattributed_pct") or 0.0)
    hr_att = (headroom or {}).get("attainable_pct")
    hr_false_sat = bool((headroom or {}).get("false_saturation_alert"))
    hr_verdict = str((headroom or {}).get("verdict") or "").upper()
    hr_cov_ok = (headroom or {}).get("ncu_coverage_sufficient")

    def _is_bw_only_finding(f: dict[str, Any]) -> bool:
        ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        if f.get("category") == "NSYS_KERNEL":
            return not bool(ev_f.get("flags"))
        if f.get("category") == "NCU_MEMORY_BW_BOUND":
            return True
        dgs = ev_f.get("diagnoses")
        if isinstance(dgs, list) and dgs:
            pats = {str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper() for dg in dgs}
            return pats.issubset({"MEMORY_BW_BOUND", "L2_REUSE_DOMINANT"})
        return False

    def _has_open_micro_defect(f: dict[str, Any]) -> bool:
        cat_u = str(f.get("category") or "").upper()
        if cat_u.startswith("NCU_") and cat_u not in ("NCU_MEMORY_BW_BOUND", "NCU_L2_REUSE_DOMINANT", "NCU_KERNEL_TRIAGE"):
            return True
        ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        dgs = ev_f.get("diagnoses")
        if isinstance(dgs, list):
            pats = {str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper() for dg in dgs}
            if pats - {"MEMORY_BW_BOUND", "L2_REUSE_DOMINANT"}:
                return True
        return False

    ncu_bw_high_util = any(
        (
            f.get("category") in ("NCU_MEMORY_BW_BOUND", "NCU_KERNEL_TRIAGE")
            and isinstance(f.get("evidence"), dict)
            and isinstance(f["evidence"].get("headline"), dict)
            and max(
                (float(f["evidence"]["headline"][k_u]) for k_u in ("dram_pct", "tensor_pct", "sm_pct") if f["evidence"]["headline"].get(k_u) is not None),
                default=0.0,
            ) >= 75.0
        )
        for f in high_findings
    )
    util_supports_pivot = (
        (hr_att is not None and float(hr_att) >= 80.0)
        or (hr_att is None and ncu_bw_high_util)
    )
    bw_only = (
        bool(findings)
        and not has_autonomy_fail
        and not has_spills_or_bans
        and not hr_false_sat
        and not any(_has_open_micro_defect(f) for f in findings)
        and all(_is_bw_only_finding(f) for f in high_findings)
        and bool(high_findings)
        and util_supports_pivot
        and (kind == "ncu" or manifest.get("sources", {}).get("ncu") is not None)
    )

    if has_blind_spot or hr_unattr > 25.0 or hr_verdict == "DIAGNOSE" or hr_cov_ok is False:
        decision = "DIAGNOSE"
        if hr_unattr > 25.0:
            reason = f"Unattributed headroom residual is {hr_unattr}% (>25%). Fix trace attribution / observer overhead before tuning."
        elif hr_cov_ok is False:
            reason = f"Partial NCU coverage ({(headroom or {}).get('ncu_coverage_pct')}% < 60%). Re-capture NCU across top NSYS kernels before tuning."
        elif hr_verdict == "DIAGNOSE":
            hr_warns = "; ".join(str(w) for w in ((headroom or {}).get("warnings") or [])[:2])
            reason = f"Headroom verdict is DIAGNOSE ({hr_warns or 'trace/unit mismatch'}). Fix measurement integrity before tuning."
        else:
            reason = "Profiler blind spot or bimodal/high-variance trace detected. Fix capture stability / `--cuda-graph-trace=node` before editing."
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
        key=lambda f: (_priority_tier(f), 0 if f["severity"] == "HIGH" else 1, -float(f.get("impact_ms") or 0.0), f["id"]),
    )
    recs_out: list[dict[str, Any]] = []
    plan_agg: dict[str, dict[str, Any]] = {}
    anti_agg: dict[str, dict[str, Any]] = {}
    for idx_ord, f in enumerate(ordered):
        m = recommend_for_finding(f, recipes, backend=backend, framework=eff_fw, max_try=3, max_anti=2)
        f_tier = _priority_tier(f)
        if idx_ord < top:
            recs_out.append({
                "id": f["id"],
                "tier": f_tier,
                "severity": f["severity"],
                "impact_ms": f.get("impact_ms", 0.0),
                "category": f["category"],
                "title": str(f["title"])[:140],
                "try_recipes": [{"id": r["id"], "verdict": r["verdict"]} for r in m["try_recipes"]],
                "anti_warnings": [{"id": a["id"]} for a in m["anti_warnings"]],
            })
        ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        imp = float(ev_f.get("est_savings_ms") if ev_f.get("est_savings_ms") is not None else (f.get("impact_ms") or 0.0))
        k_raw = str(ev_f.get("short_name") or ev_f.get("kernel") or "").strip()
        k_key = normalize_kernel_sig(k_raw) if k_raw else ""
        dedup_k = f"k:{k_key}" if k_key else f"f:{f['id']}"
        for r in m["try_recipes"]:
            ent = plan_agg.setdefault(
                r["id"],
                {"id": r["id"], "verdict": r["verdict"], "hook": r["hook"], "best_tier": 9, "combined_impact_ms": 0.0, "findings": [], "_by_key": {}},
            )
            ent["best_tier"] = min(ent["best_tier"], f_tier)
            prev_k = ent["_by_key"].get(dedup_k, 0.0)
            if imp > prev_k:
                ent["_by_key"][dedup_k] = imp
            ent["combined_impact_ms"] = round(sum(ent["_by_key"].values()), 3)
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])
        for a in m["anti_warnings"]:
            ent = anti_agg.setdefault(a["id"], {"id": a["id"], "hook": a["hook"], "findings": []})
            if f["id"] not in ent["findings"]:
                ent["findings"].append(f["id"])

    tier_by_id = {f["id"]: _priority_tier(f) for f in ordered}
    hot_op_checklists = build_hot_op_checklists(findings, recipes, backend=backend, framework=eff_fw, top_k=8)
    for chk in hot_op_checklists:
        imp_op = float(chk.get("total_impact_ms") or 0.0)
        fids = chk.get("findings") or []
        chk_tier = min((tier_by_id[fid] for fid in fids if fid in tier_by_id), default=3)
        for wr in (chk.get("win_recipes") or [])[:2]:
            ent = plan_agg.setdefault(
                wr["id"],
                {"id": wr["id"], "verdict": wr["verdict"], "hook": wr["hook"], "best_tier": chk_tier, "combined_impact_ms": 0.0, "findings": [], "_by_key": {}},
            )
            ent["best_tier"] = min(ent["best_tier"], chk_tier)
            ent["combined_impact_ms"] = max(ent["combined_impact_ms"], round(imp_op, 3))
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)
        for ar in (chk.get("anti_recipes") or [])[:1]:
            ent = anti_agg.setdefault(ar["id"], {"id": ar["id"], "hook": ar["hook"], "findings": []})
            for fid in fids:
                if fid not in ent["findings"]:
                    ent["findings"].append(fid)

    for ent in plan_agg.values():
        ent.pop("_by_key", None)
    ranked_plan = sorted(plan_agg.values(), key=lambda x: (x["best_tier"], -x["combined_impact_ms"], x["id"]))
    # Prevent a single hot finding (3 try_recipes + 2 checklist WINs = 5 slots) from monopolizing top_action_plan
    primary_plan: list[dict[str, Any]] = []
    overflow_plan: list[dict[str, Any]] = []
    per_lead_cnt: dict[str, int] = {}
    for item in ranked_plan:
        fids_i = item.get("findings") or ()
        lead = str(fids_i[0]) if fids_i else ""
        if lead and per_lead_cnt.get(lead, 0) >= 2:
            overflow_plan.append(item)
        else:
            primary_plan.append(item)
            if lead:
                per_lead_cnt[lead] = per_lead_cnt.get(lead, 0) + 1
    top_action_plan = (primary_plan + overflow_plan)[:10]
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


