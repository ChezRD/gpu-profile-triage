"""Sealed triage manifest builder and disposition response scaffolder."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..coverage_gate import compute_manifest_sha256
from ..kb_routing import build_hot_op_checklists, classify_kernel_op, recommend_for_finding
from ..recipes_io import load_recipe_index
from .audit_findings import _collect_audit_findings
from .nsys_and_ncu import _build_nsys_matcher, _collect_ncu_findings, _collect_nsys_findings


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

    _match_nsys_name = _build_nsys_matcher(nsys_data)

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
        _collect_nsys_findings(
            nsys_data, add,
            min_kernel_pct=min_kernel_pct, min_gap_ms=min_gap_ms, group_similar=group_similar,
        )
    if ncu_data:
        _collect_ncu_findings(ncu_data, nsys_data, _match_nsys_name, add, group_similar=group_similar)
    if audit_data:
        _collect_audit_findings(audit_data, _match_nsys_name, add, group_similar=group_similar)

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

