"""Fail-closed 100% finding coverage, anti-rubber-stamp, and NCU continuity gate."""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .parsing import _load_json_report, sha256_canonical

VALID_VERDICTS = {"FIX_NOW", "PROVEN_FLOOR", "MERGED_WITH", "ACCEPT_TRADEOFF", "DEFER_NON_HOT"}
_PLACEHOLDER_RE = re.compile(r"\bTODO(?:_FILL)?\b", re.IGNORECASE)
_NON_FLOOR_CATEGORIES = {
    "AUDIT_SPILL", "AUDIT_BANNED", "AUDIT_DEAD_CODE", "AUDIT_HOST_POLLING_LOOP",
    "AUDIT_CROSS_CTX_SHARED_STATE", "AUDIT_DEFAULT_STREAM_CROSS_CTX",
    "AUDIT_SFU_MUFU_OFFLOAD", "AUDIT_IMAD_WIDE_HI", "AUDIT_SMEM_BYTE_WIDE_ACCESS",
    "AUDIT_DIVERGENT_LDC", "AUDIT_HALF_ZERO_IMMA_K32",
    "NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION",
    "NSYS_GPU_AUTONOMY", "NSYS_GPU_IDLE", "NSYS_PCIE_MEMCPY",
    "NSYS_TINY_GRID_GLUE_STORM", "NSYS_ALLOC_IN_HOT_WINDOW",
    "NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS", "NSYS_STAGING_PAGEABLE_MEMCPY",
    "NSYS_PCIE_SMALL_SLICE_FRAGMENTATION",
    "NSYS_HIGH_RUN_VARIANCE", "NSYS_BIMODAL_CAPTURE",
    "NSYS_BIMODAL_REGIME_DETECTED", "NSYS_CV_GATE_FAILED",
}
_NEVER_ACCEPT_TRADEOFF_CATEGORIES = {
    "AUDIT_SPILL",
    "AUDIT_BANNED",
    "AUDIT_HOST_POLLING_LOOP",
    "AUDIT_CROSS_CTX_SHARED_STATE",
    "AUDIT_FP_MAT_SMEM_HALF_OR_FP64",
    "NCU_SPILL_BOUND",
    "NSYS_HIGH_RUN_VARIANCE",
    "NSYS_BIMODAL_CAPTURE",
    "NSYS_BIMODAL_REGIME_DETECTED",
    "NSYS_CV_GATE_FAILED",
    "NSYS_ALLOC_IN_HOT_WINDOW",
    "NSYS_GRAPH_KERNELS_HIDDEN_IN_NSYS",
    "NSYS_STAGING_PAGEABLE_MEMCPY",
    "NSYS_GPU_AUTONOMY",
}
_BOGUS_IMAD_PTR_EXCUSE_RE = re.compile(
    r"pointer\s+offset|64-?bit\s+pointer|pointer\s+arithmetic|address\s+arithmetic",
    re.IGNORECASE,
)
_QUANT_TRADEOFF_PROOF_RE = re.compile(
    r"dram|xu_pipe|sfu|sass|ncu|nsys|ablat|regress|measured|stall|occup|spill|smem|cta|lut|cold|not in|e2e|cycles|delta|Δ|gb/s|us|ms|%|ozaki_fp32_boundary|final_host_io_boundary|read_only_weight_scale",
    re.IGNORECASE,
)
_SFU_PROOF_RE = re.compile(
    r"xu_pipe|stall|ablat|regress|measured|delta|Δ|0\s*ex2|0\s*rcp|only\s*tanh|cold|not in trace",
    re.IGNORECASE,
)
_NON_FLOOR_DEFECT_PATTERNS = {
    "UNCOALESCED_GLOBAL_LD", "PARTIAL_SECTOR_GLOBAL_LD", "SPARSE_GLOBAL_ST", "SMEM_BANK_CONFLICTS",
    "SM_STARVED", "BARRIER_BOUND", "MIO_THROTTLED", "LOCAL_MEM_SPILL", "SPILL_BOUND",
    "MEMORY_LATENCY_BOUND", "TILE_QUANTIZATION_SUSPECT", "SFU_OR_EPILOGUE_BOUND",
    "FP_PIPELINE_VIOLATION", "KV_GQA_MULTI_READ", "STAGE2_SPLITKV_MERGE_UNDERFILLED",
    "ICACHE_FETCH_STALL",
}


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Compute tamper-evident manifest digest (v3+ seals security metadata alongside findings)."""
    if int(manifest.get("schema_version") or 0) >= 3:
        srcs = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
        return sha256_canonical({
            "findings": manifest.get("findings", []),
            "ncu_omitted": bool(manifest.get("ncu_omitted")),
            "prior_open_high_ncu_count": int(manifest.get("prior_open_high_ncu_count") or 0),
            "min_report_mtime": manifest.get("min_report_mtime"),
            "audit_src_paths": list(srcs.get("audit_src_paths") or []),
        })
    return sha256_canonical(manifest.get("findings", []))


def check_coverage(
    manifest_path: Path,
    response_path: Path,
    headroom_path: Path | None = None,
    prev_manifest_path: Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    manifest = _load_json_report(manifest_path)
    if manifest.get("kind") is not None and manifest.get("kind") != "manifest":
        raise RuntimeError(f"Expected manifest JSON report, got kind={manifest.get('kind')!r}: `{manifest_path}`")
    if not isinstance(manifest.get("findings"), list):
        return False, [f"Manifest `{manifest_path}` is missing a `findings` list."], {}
    try:
        response = json.loads(response_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Failed to parse response JSON `{response_path}`: {exc}"], {}
    if not isinstance(response, dict):
        return False, [f"Response `{response_path}` must be a JSON object."], {}
    headroom_data: dict[str, Any] | None = None
    if headroom_path is not None:
        headroom_data = _load_json_report(headroom_path, ("headroom",))
    errors: list[str] = []
    warnings_out: list[str] = []

    # NCU coverage continuity gate: forbid silently dropping `--ncu` after open HIGH NCU defects existed.
    ncu_omitted = bool(manifest.get("ncu_omitted")) or (
        isinstance(manifest.get("sources"), dict) and manifest["sources"].get("ncu") is None
    )
    prior_high_ncu = int(manifest.get("prior_open_high_ncu_count") or 0)
    if prev_manifest_path is not None:
        if not prev_manifest_path.is_file():
            errors.append(f"PREV_MANIFEST_INVALID: `--prev-manifest` file not found: `{prev_manifest_path}`.")
        else:
            try:
                prev_mf = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
                prev_kind = prev_mf.get("kind") if isinstance(prev_mf, dict) else None
                is_valid_prev_kind = (prev_kind == "manifest") or (prev_kind is None and isinstance(prev_mf, dict) and "manifest_sha256" in prev_mf)
                if not isinstance(prev_mf, dict) or not is_valid_prev_kind or not isinstance(prev_mf.get("findings"), list):
                    errors.append(f"PREV_MANIFEST_INVALID: `{prev_manifest_path}` is not a valid manifest JSON object.")
                else:
                    prior_high_ncu = max(
                        prior_high_ncu,
                        int(prev_mf.get("prior_open_high_ncu_count") or 0),
                        sum(
                            1
                            for pf in prev_mf["findings"]
                            if isinstance(pf, dict)
                            and str(pf.get("category") or "").upper().startswith("NCU_")
                            and str(pf.get("severity") or "").upper() == "HIGH"
                        ),
                    )
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"PREV_MANIFEST_INVALID: failed to parse `{prev_manifest_path}`: {exc}")
    if ncu_omitted and prior_high_ncu > 0:
        errors.append(
            f"NCU_COVERAGE_DROPPED: prior triage manifest had {prior_high_ncu} open HIGH NCU finding(s), "
            "but current manifest omitted `--ncu` (`ncu_omitted=true`). Re-capture NCU instead of dropping `--ncu` to claim 0 open defects."
        )
    elif ncu_omitted:
        warnings_out.append("NCU_OMITTED: manifest has no `--ncu` report (`ncu_omitted=true`); microarchitectural stalls/roofline are unverified.")

    # Freshness gate: fail if any audited source file was modified after the input profile reports
    srcs = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    ref_mtime = manifest.get("min_report_mtime") or manifest.get("generated_at")
    if isinstance(ref_mtime, (int, float)) and ref_mtime > 0:
        stale_files: list[str] = []
        for sp_str in (srcs.get("audit_src_paths") or []):
            sp = Path(str(sp_str))
            if sp.is_file():
                try:
                    if sp.stat().st_mtime > float(ref_mtime) + 1.0:
                        stale_files.append(sp.name)
                except OSError:
                    pass
        if stale_files:
            errors.append(
                f"STALE PROFILE: audited source file(s) modified AFTER profile reports were captured "
                f"({', '.join(stale_files[:6])}) — re-run nsys/ncu/audit/manifest after the final edit, never certify stale profiles."
            )

    expected_sha = manifest.get("manifest_sha256")
    actual_sha = compute_manifest_sha256(manifest)
    if expected_sha != actual_sha:
        errors.append(f"Manifest tampered: stored sha {expected_sha} != computed {actual_sha}")
    if response.get("manifest_sha256") != expected_sha:
        errors.append(f"Response manifest_sha256 mismatch: {response.get('manifest_sha256')} != {expected_sha}")

    m_ids = [f["id"] for f in manifest.get("findings", [])]
    resp_list = response.get("dispositions", [])
    if not isinstance(resp_list, list):
        errors.append("Response must contain a `dispositions` list.")
        return False, errors, {}

    by_id: dict[str, dict[str, Any]] = {}
    for idx_e, entry in enumerate(resp_list):
        if not isinstance(entry, dict):
            errors.append(f"dispositions[{idx_e}] must be a JSON object.")
            continue
        fid = entry.get("id")
        if fid in by_id:
            errors.append(f"Duplicate disposition for {fid}")
        by_id[str(fid)] = entry

    missing = [fid for fid in m_ids if fid not in by_id]
    extra = [fid for fid in by_id if fid not in set(m_ids)]
    if missing:
        errors.append(f"Incomplete coverage — missing {len(missing)} finding(s): {', '.join(missing)}")
    if extra:
        errors.append(f"Unknown finding IDs in response: {', '.join(extra)}")

    verdict_counts: dict[str, int] = defaultdict(int)
    high_fix_count = 0
    total_fix_loss_ms = 0.0
    high_actionable_ids: list[str] = []
    high_accept_ids: list[str] = []
    high_accept_ms = 0.0
    high_total_ms = 0.0
    for f in manifest.get("findings", []):
        fid = f["id"]
        d = by_id.get(fid)
        if not d:
            continue
        v = d.get("verdict")
        if v not in VALID_VERDICTS:
            errors.append(f"{fid}: invalid verdict {v!r}; expected one of {sorted(VALID_VERDICTS)}")
            continue
        verdict_counts[v] += 1
        cat_u = str(f.get("category") or "").upper()
        title_u = str(f.get("title") or "").upper()
        f_sev = str(f.get("severity") or "").upper()
        f_imp_ms = float(f.get("impact_ms") or 0.0)
        if f_sev == "HIGH":
            high_total_ms += f_imp_ms
            if v == "FIX_NOW":
                high_fix_count += 1
            if v == "ACCEPT_TRADEOFF":
                high_accept_ids.append(fid)
                high_accept_ms += f_imp_ms
            has_act_pat = any(p in title_u for p in _NON_FLOOR_DEFECT_PATTERNS)
            det_ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            if not has_act_pat and isinstance(det_ev.get("diagnoses"), list):
                has_act_pat = any(
                    str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper() in _NON_FLOOR_DEFECT_PATTERNS
                    for dg in det_ev["diagnoses"]
                )
            if (
                cat_u in _NON_FLOOR_CATEGORIES
                or cat_u.startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_"))
                or (cat_u.startswith("NCU_") and (cat_u[4:] in _NON_FLOOR_DEFECT_PATTERNS or has_act_pat))
            ):
                high_actionable_ids.append(fid)
        rc = str(d.get("root_cause", "")).strip()
        ev = str(d.get("evidence", "")).strip()
        if not rc or _PLACEHOLDER_RE.search(rc):
            errors.append(f"{fid}: empty or placeholder `root_cause`")
        if not ev or _PLACEHOLDER_RE.search(ev):
            errors.append(f"{fid}: empty or placeholder `evidence` (start from `scaffold-response` or cite measured trace/ncu/audit numbers in `evidence`)")
        ev_f_cur = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        diag_pats = {
            str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper()
            for dg in (ev_f_cur.get("diagnoses") if isinstance(ev_f_cur.get("diagnoses"), list) else [])
        }
        has_fp_diag = "FP_PIPELINE_VIOLATION" in diag_pats
        has_spill_diag = "SPILL_BOUND" in diag_pats
        is_fp_gate = (
            cat_u.startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_"))
            or cat_u in ("NSYS_FP_MATERIALIZATION_IN_TRACE", "NCU_FP_PIPELINE_VIOLATION")
            or has_fp_diag
        )
        is_hard_defect = (
            cat_u in _NEVER_ACCEPT_TRADEOFF_CATEGORIES
            or is_fp_gate
            or has_spill_diag
            or (cat_u == "NSYS_GPU_IDLE" and f_imp_ms >= 5.0)
            or (cat_u == "NSYS_TINY_GRID_GLUE_STORM" and f_imp_ms >= 2.0)
        )
        if v == "FIX_NOW":
            pi = str(d.get("plan_item", "")).strip()
            if not pi or _PLACEHOLDER_RE.search(pi):
                errors.append(f"{fid}: verdict=FIX_NOW requires non-empty `plan_item`")
        if v == "MERGED_WITH":
            mi = d.get("merged_into")
            if mi not in set(m_ids) or mi == fid:
                errors.append(f"{fid}: verdict=MERGED_WITH requires valid non-self `merged_into` finding ID")
            else:
                # Cycle detection + prevent merging hard defects into non-FIX_NOW targets
                seen_chain = {fid}
                cur_m = str(mi)
                while cur_m in by_id and by_id[cur_m].get("verdict") == "MERGED_WITH":
                    if cur_m in seen_chain:
                        errors.append(f"{fid}: circular `MERGED_WITH` cycle detected involving {cur_m}")
                        break
                    seen_chain.add(cur_m)
                    cur_m = str(by_id[cur_m].get("merged_into") or "")
                else:
                    root_v = str((by_id.get(cur_m) or {}).get("verdict") or "")
                    if is_hard_defect and root_v != "FIX_NOW":
                        errors.append(
                            f"{fid}: hard defect `{cat_u}` cannot `MERGED_WITH` `{cur_m}` (verdict={root_v!r}); target must resolve to `FIX_NOW`."
                        )
        if v == "DEFER_NON_HOT":
            rep_by = str(d.get("replaced_by") or "").strip()
            e2e_sh = d.get("e2e_share_pct")
            ev_f = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
            nsys_pct = ev_f.get("pct_kernel_time")
            if is_hard_defect:
                errors.append(
                    f"{fid}: `DEFER_NON_HOT` is FORBIDDEN on hard defect / purity category `{cat_u}` — requires `FIX_NOW`."
                )
            elif not rep_by or _PLACEHOLDER_RE.search(rep_by):
                errors.append(
                    f"{fid}: verdict=DEFER_NON_HOT requires non-empty `replaced_by` naming the active default kernel."
                )
            elif isinstance(e2e_sh, bool) or not isinstance(e2e_sh, (int, float)) or not math.isfinite(float(e2e_sh)) or float(e2e_sh) < 0.0 or float(e2e_sh) > 5.0:
                errors.append(
                    f"{fid}: verdict=DEFER_NON_HOT requires finite numeric `e2e_share_pct` in [0, 5] (0 for unused legacy/microbench alternative)."
                )
            elif cat_u == "NSYS_KERNEL" and (
                (nsys_pct is not None and float(nsys_pct) > 5.0)
                or (nsys_pct is None and f_imp_ms >= 5.0)
            ):
                errors.append(
                    f"{fid}: `DEFER_NON_HOT` rejected on hot NSYS trace kernel ({f_imp_ms:.2f} ms, pct={nsys_pct}%, e2e_share_pct={e2e_sh}) — cannot defer a hot E2E kernel."
                )
            elif cat_u.startswith("NCU_") and (
                ev_f.get("nsys_pct_kernel_time") is not None or ev_f.get("nsys_total_ms") is not None
            ) and (
                (ev_f.get("nsys_pct_kernel_time") is not None and float(ev_f["nsys_pct_kernel_time"]) > 5.0)
                or (ev_f.get("nsys_pct_kernel_time") is None and float(ev_f.get("nsys_total_ms") or 0.0) >= 5.0)
            ):
                errors.append(
                    f"{fid}: `DEFER_NON_HOT` rejected on hot NSYS-matched NCU kernel (nsys_total_ms={ev_f.get('nsys_total_ms')}, nsys_pct={ev_f.get('nsys_pct_kernel_time')}%) — cannot defer a hot E2E kernel."
                )
        if v == "PROVEN_FLOOR":
            ff = str(d.get("floor_formula", "")).strip()
            if not ff or _PLACEHOLDER_RE.search(ff) or not re.search(r"\d", ff):
                errors.append(f"{fid}: verdict=PROVEN_FLOOR requires numeric `floor_formula` (bytes/BW or FLOPs/peak)")
            # Anti-gaming: forbid disguising active microarch/autonomy/spill/FP defects as PROVEN_FLOOR
            # Exception: micro-kernels (<30 us and <= 2.5x launch floor) whose ONLY defect is SM_STARVED / merge-underfilled.
            active_defects: list[str] = []
            if cat_u in _NON_FLOOR_CATEGORIES or cat_u.startswith(("AUDIT_FP_MAT_", "AUDIT_FP_BITCAST_")):
                active_defects.append(cat_u)
            if cat_u.startswith("NCU_") and cat_u[4:] in _NON_FLOOR_DEFECT_PATTERNS:
                active_defects.append(cat_u[4:])
            det = f.get("evidence") if isinstance(f.get("evidence"), dict) else (f.get("details") if isinstance(f.get("details"), dict) else {})
            for dg in (det.get("diagnoses") or []):
                pat = str((dg.get("pattern") if isinstance(dg, dict) else dg) or "").upper()
                if pat in _NON_FLOOR_DEFECT_PATTERNS and pat not in active_defects:
                    active_defects.append(pat)
            for pat in _NON_FLOOR_DEFECT_PATTERNS:
                if pat in title_u and pat not in active_defects:
                    active_defects.append(pat)
            mk_fl = det.get("micro_kernel_floor") if isinstance(det, dict) else None
            hl_d = det.get("headline") if isinstance(det, dict) else None
            dur_us_f = float((mk_fl or {}).get("duration_us") or (hl_d or {}).get("duration_us") or (f_imp_ms * 1000.0))
            launch_fl_us = float((mk_fl or {}).get("launch_floor_us") or 8.0)
            micro_floor_exempt = (
                bool(active_defects)
                and set(active_defects).issubset({"SM_STARVED", "STAGE2_SPLITKV_MERGE_UNDERFILLED"})
                and 0.0 < dur_us_f < 30.0
                and dur_us_f <= 2.5 * launch_fl_us
            )
            if active_defects and not micro_floor_exempt:
                errors.append(
                    f"{fid}: `PROVEN_FLOOR` rejected on active defect(s) [{', '.join(active_defects)}] — "
                    "fix the defect (`FIX_NOW`), defer inactive legacy kernel (`DEFER_NON_HOT`), or justify (`ACCEPT_TRADEOFF`), never stamp an open defect as a physical floor."
                )
        if is_fp_gate and v == "ACCEPT_TRADEOFF":
            if cat_u == "AUDIT_FP_MAT_SMEM_HALF_OR_FP64":
                errors.append(
                    f"{fid}: PURE-INT GATE unconditionally rejects `ACCEPT_TRADEOFF` on `{cat_u}`! "
                    "Eliminate `__shared__ half`/`__nv_bfloat16`/`double` buffers (`verdict=FIX_NOW`)."
                )
            elif not any(tok in rc.upper() for tok in ("FINAL_HOST_IO_BOUNDARY", "READ_ONLY_WEIGHT_SCALE", "OZAKI_FP32_BOUNDARY")):
                errors.append(
                    f"{fid}: PURE-INT GATE rejects `ACCEPT_TRADEOFF` on `{cat_u}`! Eliminate FP materialization using the provided "
                    "INT/Ozaki-IMMA/bitwise/constant fix (`verdict=FIX_NOW`) or prove an unavoidable ABI boundary (`FINAL_HOST_IO_BOUNDARY` / `READ_ONLY_WEIGHT_SCALE` / `OZAKI_FP32_BOUNDARY` in `root_cause`)."
                )
        if v == "ACCEPT_TRADEOFF":
            proof_txt = f"{d.get('tradeoff_proof') or ''} {rc}".strip()
            if (cat_u in _NEVER_ACCEPT_TRADEOFF_CATEGORIES and cat_u != "AUDIT_FP_MAT_SMEM_HALF_OR_FP64") or has_spill_diag:
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}`"
                    + (" (`SPILL_BOUND`)" if has_spill_diag else "")
                    + " — hard defect / measurement violation requires `FIX_NOW` (or `MERGED_WITH` an active `FIX_NOW`)."
                )
            elif cat_u == "NSYS_TINY_GRID_GLUE_STORM" and f_imp_ms >= 2.0:
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}` ({f_imp_ms:.2f} ms >= 2.0 ms) — fuse tiny-grid glue onto producer grid (`FIX_NOW` or `MERGED_WITH` active `FIX_NOW`)."
                )
            elif cat_u == "NSYS_GPU_IDLE" and f_imp_ms >= 5.0:
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` is FORBIDDEN on `{cat_u}` ({f_imp_ms:.2f} ms >= 5.0 ms) — eliminate GPU idle gap (`FIX_NOW` or `MERGED_WITH` active `FIX_NOW`)."
                )
            elif cat_u == "AUDIT_SFU_MUFU_OFFLOAD":
                ev_m = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
                hot_cnt = int(ev_m.get("hot_match_count") or 0)
                has_sfu_proof = bool(re.search(r"\d", proof_txt) and _SFU_PROOF_RE.search(proof_txt))
                if hot_cnt > 0 and f_imp_ms >= 1.0 and not has_sfu_proof:
                    errors.append(
                        f"{fid}: `AUDIT_SFU_MUFU_OFFLOAD` ({hot_cnt} hot kernel(s), {f_imp_ms:.2f} ms) rejects bare/DRAM-only `ACCEPT_TRADEOFF`! "
                        "Offload EX2/RCP/RSQ/F2I (`verdict=FIX_NOW`) or cite numeric SFU/ablation proof (`xu_pipe=<X>%`, `stall=<X>%`, or measured `Δus`/`ablation` regression)."
                    )
            elif cat_u == "AUDIT_IMAD_WIDE_HI":
                if _BOGUS_IMAD_PTR_EXCUSE_RE.search(proof_txt):
                    errors.append(
                        f"{fid}: `AUDIT_IMAD_WIDE_HI` rejects false pointer-arithmetic excuse — `audit` ALREADY separates and excludes 64-bit pointer offset arithmetic (`imad_ptr`); "
                        "reported warnings are arithmetic `IMAD.WIDE/IMAD.HI` (e.g. `/3`, `/26`, `int64` mul/div). Inspect SASS (`FIX_NOW`) or cite measured SASS `Δcycles`/`ablation`."
                    )
                elif not (re.search(r"\d", proof_txt) and re.search(r"sass|Δ|delta|cycles|ablat|regress|measured|cold|hot_match_count=0|not in trace", proof_txt, re.IGNORECASE)):
                    errors.append(
                        f"{fid}: `AUDIT_IMAD_WIDE_HI` `ACCEPT_TRADEOFF` requires numeric SASS/measurement proof (`Δcycles`, `ablation`, `measured`, or `cold` kernel)."
                    )
            elif (
                (not is_fp_gate)
                and not (cat_u == "AUDIT_FP_BUFFERS" and f_sev == "MEDIUM" and f_imp_ms == 0.0)
                and (f_imp_ms >= 0.5 or cat_u.startswith(("AUDIT_", "NSYS_")))
                and (len(proof_txt) < 25 or not (re.search(r"\d", proof_txt) and _QUANT_TRADEOFF_PROOF_RE.search(proof_txt)))
            ):
                errors.append(
                    f"{fid}: `ACCEPT_TRADEOFF` on `{cat_u}` ({f_imp_ms:.2f} ms) requires concrete numeric hardware/measurement proof in `root_cause`/`tradeoff_proof` "
                    "(e.g. NCU `stall`/`DRAM%`/`xu_pipe%`, SASS `Δcycles`, or measured `ablation` regression) — no generic excuses."
                )
            # Roofline local-optimum guard: forbid closing hot NCU kernels at <50% silicon ceiling without
            # numeric absolute roofline/ablation/e2e-cold proof (skipped when headroom already proves PIVOT/STOP).
            _hr_v_cur = str((headroom_data or {}).get("verdict") or "").upper()
            _hr_fs_cur = bool((headroom_data or {}).get("false_saturation_alert"))
            _hr_proven_done = (_hr_v_cur in ("PIVOT", "STOP")) and not _hr_fs_cur
            if cat_u.startswith("NCU_") and f_sev == "HIGH" and f_imp_ms >= 0.05 and not _hr_proven_done:
                ev_n = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
                hl_n = ev_n.get("headline") if isinstance(ev_n.get("headline"), dict) else {}
                pcts_n = [float(hl_n[k_p]) for k_p in ("dram_pct", "tensor_pct", "sm_pct") if hl_n.get(k_p) is not None]
                if pcts_n:
                    kern_att = max(pcts_n)
                    if kern_att < 50.0:
                        has_abs_roofline = bool(
                            re.search(r"\d", proof_txt)
                            and re.search(r"roofline|ceiling|gb/s|tops|tflops|ablat|regress|pivot|launch.?floor|bytes/|cold|e2e", proof_txt, re.IGNORECASE)
                        )
                        if not has_abs_roofline:
                            errors.append(
                                f"{fid}: `LOCAL_OPTIMUM_REJECTED` — hot NCU kernel sits at only {kern_att:.1f}% of silicon ceiling "
                                f"(max(DRAM/TC/SM) < 50%). Do not close via `ACCEPT_TRADEOFF` without absolute ceiling proof; "
                                "either optimize (`FIX_NOW`), defer inactive legacy kernel (`DEFER_NON_HOT` with `replaced_by` + `e2e_share_pct=0`), "
                                "or cite numeric roofline/ablation ceiling proof."
                            )
        if v == "FIX_NOW":
            raw_loss = d.get("loss_ms")
            if raw_loss is not None:
                if isinstance(raw_loss, bool):
                    errors.append(f"{fid}: `loss_ms` must be a finite number, got bool {raw_loss!r}")
                else:
                    try:
                        lv = float(raw_loss)
                        if not math.isfinite(lv) or lv < 0.0:
                            errors.append(f"{fid}: `loss_ms` must be a finite non-negative number, got {raw_loss!r}")
                        else:
                            total_fix_loss_ms += lv
                    except (TypeError, ValueError):
                        errors.append(f"{fid}: `loss_ms` must be a finite number, got {raw_loss!r}")
            else:
                total_fix_loss_ms += float(f.get("impact_ms") or 0.0)

    # Anti-rubber-stamp gate: forbid closing all HIGH defects as 100% ACCEPT_TRADEOFF while headroom says CONTINUE or floor is unproven,
    # AND forbid excessive ACCEPT_TRADEOFF abuse (>=3 HIGH accepts exceeding FIX_NOW, or >50% of HIGH impact_ms when >=2ms) even under PIVOT.
    hr_verdict = str((headroom_data or {}).get("verdict") or "").upper()
    hr_false_sat = bool((headroom_data or {}).get("false_saturation_alert"))
    if headroom_data is not None and (hr_verdict == "CONTINUE" or hr_false_sat) and verdict_counts["FIX_NOW"] == 0 and high_actionable_ids:
        errors.append(
            f"RUBBER-STAMP REJECTED: headroom verdict={hr_verdict} (attainable={headroom_data.get('attainable_pct')}%, "
            f"false_saturation={hr_false_sat}) with {len(high_actionable_ids)} open HIGH defect(s) [{', '.join(high_actionable_ids[:8])}], "
            "yet 0 findings are marked `FIX_NOW`. Attack top-loss HIGH findings instead of rubber-stamping `ACCEPT_TRADEOFF`."
        )
    elif (
        hr_verdict not in ("PIVOT", "STOP")
        and len(m_ids) >= 3
        and len(high_actionable_ids) >= 2
        and verdict_counts["FIX_NOW"] == 0
        and verdict_counts["PROVEN_FLOOR"] == 0
    ):
        errors.append(
            f"RUBBER-STAMP REJECTED: 100% `ACCEPT_TRADEOFF` (0 `FIX_NOW`, 0 `PROVEN_FLOOR`) across {len(m_ids)} findings "
            f"including {len(high_actionable_ids)} HIGH defect(s) [{', '.join(high_actionable_ids[:8])}]. "
            "Mark top-loss HIGH defects `FIX_NOW` or pass `--headroom` proving hardware floor (`verdict=PIVOT/STOP`)."
        )
    if hr_verdict != "STOP":
        if len(high_accept_ids) >= 3 and len(high_accept_ids) > high_fix_count:
            errors.append(
                f"EXCESSIVE_ACCEPT_TRADEOFF: {len(high_accept_ids)} HIGH finding(s) [{', '.join(high_accept_ids[:8])}] marked `ACCEPT_TRADEOFF` "
                f"(exceeding HIGH `FIX_NOW`={high_fix_count}). Do not dump open HIGH defects into `ACCEPT_TRADEOFF` — inspect SASS/NCU and fix real bottlenecks (`FIX_NOW`)."
            )
        elif len(high_accept_ids) >= 2 and high_accept_ms >= 2.0 and high_total_ms > 0.0 and high_accept_ms > 0.5 * high_total_ms:
            errors.append(
                f"EXCESSIVE_ACCEPT_TRADEOFF: `ACCEPT_TRADEOFF` discards {high_accept_ms:.2f} ms / {high_total_ms:.2f} ms "
                f"({100.0 * high_accept_ms / high_total_ms:.1f}% > 50%) of HIGH impact across [{', '.join(high_accept_ids[:8])}]. "
                "Convert top-impact findings to `FIX_NOW` or prove hardware floor (`PROVEN_FLOOR`)."
            )

    summary = {
        "total_findings": len(m_ids),
        "covered": len(m_ids) - len(missing),
        "verdict_counts": dict(verdict_counts),
        "total_fix_loss_ms": round(total_fix_loss_ms, 3),
        "ncu_omitted": ncu_omitted,
        "warnings": warnings_out,
    }
    return len(errors) == 0, errors, summary


