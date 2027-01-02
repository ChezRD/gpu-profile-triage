"""One-shot triage pipeline: headroom + manifest + advise + scaffold-response (+ optional recipe cards)."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import atomic_write_json


def _compute_ncu_only_headroom(nc: dict[str, Any]) -> dict[str, Any]:
    """Compute per-kernel roofline headroom on NCU-only triage so headroom is never null."""
    per_k: list[dict[str, Any]] = []
    tot_w = 0.0
    w_att = 0.0
    local_opt: list[str] = []
    for k in (nc.get("kernels") or []):
        h = k.get("headline") or {}
        dur_us = float(h.get("duration_us") or 0.0)
        pcts = [float(h[key]) for key in ("dram_pct", "tensor_pct", "sm_pct") if h.get(key) is not None]
        att = min(100.0, max(pcts)) if pcts else None
        per_k.append({
            "kernel": k.get("short_name", ""),
            "duration_us": round(dur_us, 2),
            "dram_pct": h.get("dram_pct"),
            "tensor_pct": h.get("tensor_pct"),
            "sm_pct": h.get("sm_pct"),
            "attainable_pct": round(att, 1) if att is not None else None,
        })
        if att is not None and dur_us >= 30.0:
            tot_w += dur_us
            w_att += dur_us * att
            if dur_us >= 50.0 and att < 50.0:
                local_opt.append(f"{k.get('short_name', '?')}({att:.1f}%)")
    agg_att = round(w_att / tot_w, 1) if tot_w > 0.0 else None
    if not per_k:
        verdict = "DIAGNOSE"
    elif local_opt or agg_att is None or agg_att < 80.0:
        verdict = "CONTINUE"
    else:
        verdict = "PIVOT"
    return {
        "kind": "headroom",
        "mode": "ncu_only",
        "verdict": verdict,
        "attainable_pct": agg_att,
        "ncu_coverage_pct": 100.0 if per_k else 0.0,
        "ncu_coverage_sufficient": bool(per_k),
        "false_saturation_alert": bool(local_opt),
        "local_optimum_kernels": local_opt[:8],
        "per_kernel_roofline": per_k[:16],
        "note": "NCU-only per-kernel roofline (duration sums across mutually exclusive microbenches are non-additive).",
    }


def _norm_bin_path(p: Any) -> str | None:
    if not p:
        return None
    s = str(p).strip()
    if not s:
        return None
    try:
        return str(Path(s).expanduser().resolve())
    except OSError:
        return s


def compute_prior_high_ncu_count(prev_mf_path: Path | None, cur_audit_binary: Any = None) -> int:
    """Preserve prior open HIGH NCU count when overwriting a manifest for the same binary without `--ncu`."""
    if prev_mf_path is None or not prev_mf_path.is_file():
        return 0
    try:
        import json as _json
        prev_mf = _json.loads(prev_mf_path.read_text(encoding="utf-8"))
        if not isinstance(prev_mf, dict):
            return 0
        prev_bin = _norm_bin_path((prev_mf.get("sources") or {}).get("audit_binary"))
        cur_bin = _norm_bin_path(cur_audit_binary)
        if not prev_bin or not cur_bin or prev_bin == cur_bin:
            return max(
                int(prev_mf.get("prior_open_high_ncu_count") or 0),
                sum(
                    1
                    for pf in (prev_mf.get("findings") or [])
                    if isinstance(pf, dict)
                    and str(pf.get("category") or "").upper().startswith("NCU_")
                    and str(pf.get("severity") or "").upper() == "HIGH"
                ),
            )
    except Exception:
        return 0
    return 0


def run_triage(
    out_dir: Path,
    *,
    nsys_path: Path | None = None,
    ncu_path: Path | None = None,
    audit_path: Path | None = None,
    load_json_fn: Callable[[Path, tuple[str, ...]], dict[str, Any]],
    build_manifest_fn: Callable[..., dict[str, Any]],
    compute_headroom_fn: Callable[..., dict[str, Any]],
    advise_report_fn: Callable[..., dict[str, Any]],
    scaffold_response_fn: Callable[[Path], dict[str, Any]],
    read_recipes_fn: Callable[[list[str]], list[dict[str, str]]],
    backend: str = "cuda",
    framework: str = "auto",
    bytes_per_round_gb: float | None = None,
    bw_gb_s: float | None = None,
    rounds: int | None = None,
    reference_ms: float | None = None,
    min_kernel_pct: float = 1.5,
    min_gap_ms: float = 1.0,
    read_top_recipes: int = 0,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run the complete triage bundle in one deterministic invocation."""
    if not (nsys_path or ncu_path or audit_path):
        raise RuntimeError("`triage` requires at least one of `--nsys`, `--ncu`, or `--audit`.")
    out_dir.mkdir(parents=True, exist_ok=True)

    ns = load_json_fn(nsys_path, ("nsys",)) if nsys_path else None
    nc = load_json_fn(ncu_path, ("ncu",)) if ncu_path else None
    au = load_json_fn(audit_path, ("audit",)) if audit_path else None

    mf_path = out_dir / "diag_manifest.json"
    hr_path = out_dir / "diag_headroom.json"
    adv_path = out_dir / "diag_advice.json"
    resp_path = out_dir / "diag_response.json"

    # NCU coverage continuity: preserve prior open HIGH NCU count if overwriting a bundle for the same binary without `--ncu`.
    prior_high_ncu = compute_prior_high_ncu_count(mf_path, au.get("binary") if au else None) if nc is None else 0

    bm_kwargs: dict[str, Any] = {
        "min_kernel_pct": min_kernel_pct,
        "min_gap_ms": min_gap_ms,
        "group_similar": True,
        "source_report_paths": {"nsys": nsys_path, "ncu": ncu_path, "audit": audit_path},
        "prior_open_high_ncu_count": prior_high_ncu,
    }
    try:
        bm_params = inspect.signature(build_manifest_fn).parameters
        if "backend" in bm_params:
            bm_kwargs["backend"] = backend
        if "framework" in bm_params:
            bm_kwargs["framework"] = framework
    except (TypeError, ValueError):
        pass
    manifest = build_manifest_fn(ns, nc, au, **bm_kwargs)
    atomic_write_json(mf_path, manifest)

    headroom: dict[str, Any] | None = None
    if nsys_path is not None:
        headroom = compute_headroom_fn(
            nsys_path,
            ncu_path=ncu_path,
            reference_ms=reference_ms,
            bytes_per_round_gb=bytes_per_round_gb,
            bw_gb_s=bw_gb_s,
            rounds=rounds,
        )
        atomic_write_json(hr_path, headroom)
    elif nc is not None:
        headroom = _compute_ncu_only_headroom(nc)
        atomic_write_json(hr_path, headroom)

    advice = advise_report_fn(
        mf_path,
        backend=backend,
        framework=framework,
        headroom_path=hr_path if headroom is not None else None,
        ledger_path=ledger_path,
        top=12,
    )
    atomic_write_json(adv_path, advice)

    scaffold = scaffold_response_fn(mf_path)
    atomic_write_json(resp_path, scaffold)

    all_try = [r["id"] for r in advice.get("top_action_plan", []) if r.get("id")]
    all_anti = [a["id"] for a in advice.get("top_anti_traps", []) if a.get("id")]
    top_try = all_try[:3]
    top_anti = all_anti[:2]
    recipe_cards: list[dict[str, str]] = []
    if read_top_recipes > 0:
        wanted: list[str] = []
        if read_top_recipes >= 2 and all_anti:
            for rid in all_try[: read_top_recipes - 1]:
                if rid not in wanted:
                    wanted.append(rid)
            if all_anti[0] not in wanted:
                wanted.append(all_anti[0])
            # Backfill up to read_top_recipes from remaining try, then remaining anti
            for rid in all_try[read_top_recipes - 1 :] + all_anti[1:]:
                if len(wanted) >= read_top_recipes:
                    break
                if rid not in wanted:
                    wanted.append(rid)
        else:
            for rid in (all_try + all_anti)[: max(1, read_top_recipes)]:
                if rid not in wanted:
                    wanted.append(rid)
        if wanted:
            recipe_cards = read_recipes_fn(wanted)

    return {
        "kind": "triage",
        "out_dir": str(out_dir),
        "decision": advice["decision"],
        "decision_reason": advice["decision_reason"],
        "finding_count": manifest["finding_count"],
        "manifest_sha256": manifest["manifest_sha256"],
        "outputs": {
            "manifest": str(mf_path),
            "headroom": str(hr_path) if headroom is not None else None,
            "advice": str(adv_path),
            "response_scaffold": str(resp_path),
        },
        "headroom_verdict": headroom["verdict"] if headroom else None,
        "attainable_pct": headroom.get("attainable_pct") if headroom else None,
        "ncu_coverage_pct": headroom.get("ncu_coverage_pct") if headroom else None,
        "top_try_recipes": top_try,
        "top_anti_recipes": top_anti,
        "ledger_warnings": advice.get("ledger_warnings") or [],
        "recipe_cards": recipe_cards,
        "next_cmd": (
            f"python3 gpu_diag.py check-coverage {mf_path} {resp_path}"
            + (f" --headroom {hr_path}" if headroom is not None else "")
        ),
    }
