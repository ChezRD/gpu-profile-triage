"""Portable cross-rung capability DAG, orthogonal regime basis selector, and deterministic cold variant selector.

Zero project/repo-specific names; designed to be consumed identically by C++20 (`common/dispatch.hpp`),
Rust Driver API (`cuModuleLoadData` + `bundle_manifest.json`), C, or Python hosts.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .config_loader import load_profiles_and_perf_cfg, load_rungs_cfg

BUNDLE_SCHEMA_VERSION = "cg_bundle_v2"
BUNDLE_ABI_VERSION = 1

_RUNGS_CFG = load_rungs_cfg()
_PROF_CFG = load_profiles_and_perf_cfg()

# Stable ISA feature bitmask shared verbatim between Python (`bundle_manifest.json`) and C++20 (`dispatch.hpp`).
ISA_FEATURE_BITS: dict[str, int] = {
    str(feat): (1 << int(bit))
    for feat, bit in _RUNGS_CFG["isa_feature_bits"].items()
}

# Capability-gated rung DAG loaded from `config/rungs.toml`.
RUNG_CAPABILITY_DAG: dict[str, dict[str, Any]] = {
    r_id: {
        "anchor_sm": str(spec["anchor_sm"]),
        "sm_num": int(spec["sm_num"]),
        "parent_rung": str(spec.get("parent_rung") or "") or None,
        "max_smem_per_sm": int(spec["max_smem_kib"]) * 1024,
        "max_warps_per_sm": int(spec["max_warps_per_sm"]),
        "supported_isa_features": tuple(str(f) for f in spec["supported_isa_features"]),
    }
    for r_id in _RUNGS_CFG["rung_order"]
    for spec in (_RUNGS_CFG["rungs"][r_id],)
}

REGIME_ORDER: tuple[str, ...] = tuple(str(x) for x in _PROF_CFG["regimes"]["order"])

REGIME_M_BOUNDS: dict[str, tuple[int, int]] = {
    str(k): (int(v[0]), int(v[1]))
    for k, v in _PROF_CFG["regimes"]["m_bounds"].items()
}

_RUNG_ISA_REQUIRED_FEATURES: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(f) for f in v)
    for k, v in _RUNGS_CFG["rung_isa_required_features"].items()
}


def isa_features_to_mask(features: list[str] | tuple[str, ...] | set[str]) -> int:
    """Encode canonical ISA feature names into a stable uint32 bitmask."""
    mask = 0
    for f in features:
        bit = ISA_FEATURE_BITS.get(str(f))
        if bit is None:
            raise ValueError(f"Unknown ISA feature `{f}` (known: {', '.join(sorted(ISA_FEATURE_BITS))}).")
        mask |= bit
    return mask


def infer_required_isa_features(
    *,
    op: str,
    quant: str | None,
    sm_num: int,
    engine: str | None = None,
    bmma_hw: bool = False,
) -> list[str]:
    """Derive exact required ISA capability tags for a synthesized candidate."""
    feats: list[str] = []
    q = str(quant or "").lower()
    eng = str(engine or "").lower()

    if op == "rung_isa":
        return list(_RUNG_ISA_REQUIRED_FEATURES.get(q, ("dp4a",)))

    if op == "imma_s4":
        feats.append("imma_s4")
        if sm_num >= 80:
            feats.append("cp_async")
        return sorted(set(feats))

    if op == "imma":
        if eng == "dp4a_tiled" or q == "dp4a_tiled_gemm":
            return ["dp4a"]
        if "qmma" in eng or q in ("nvfp4", "nvfp4_qmma", "mxfp8", "fp8_e4m3", "fp8_e4m3_b128", "fp8_e5m2_b128"):
            feats.append("qmma_fp8")
        else:
            feats.append("imma_s8")
        if sm_num >= 80:
            feats.append("cp_async")
        if sm_num >= 89:
            feats.append("l2_evict_first")
        return sorted(set(feats))

    if op == "gemv":
        feats.append("dp4a")
        return feats

    if (op in ("attn_decode", "attn_verify") and bmma_hw) or (
        op == "attn_verify" and q == "bmma_prefilter" and 75 <= sm_num <= 90
    ):
        feats.append("bmma_and" if sm_num >= 90 else "bmma_xor")
    if op == "attn_verify" and q == "k5v5_imma_verify" and sm_num >= 80:
        feats.append("imma_s8")
    if op == "moe_gemm" and q == "resident_grouped" and sm_num >= 80:
        feats.append("imma_s8")
    if op == "train_bwd":
        if q in ("ozaki2_crt_gemm", "ozaki3_gemm", "flash_attn_bwd", "gdn_bwd", "lora_fused_gemm") and sm_num >= 80:
            feats.append("imma_s8")
        elif q == "fp8_bwd_2lvl" and sm_num >= 89:
            feats.append("qmma_fp8")
    if op == "attn_prefill":
        if q == "dp4a_flash_prefill":
            return ["dp4a"]
        if q == "flash_s4":
            feats.append("imma_s4")
        elif sm_num >= 80:
            feats.append("imma_s8")
    if sm_num >= 80 and op in ("attn_prefill", "attn_verify", "moe_gemm", "train_bwd"):
        feats.append("cp_async")
    return sorted(set(feats))


def can_rung_inherit_variant(target_rung: str, variant: dict[str, Any]) -> tuple[bool, str]:
    """Fail-closed hardware capability check for rung-to-rung variant inheritance."""
    cap = RUNG_CAPABILITY_DAG.get(target_rung)
    if cap is None:
        return False, f"Unknown target rung `{target_rung}`."
    supported = set(cap["supported_isa_features"])
    req_feats = [str(f) for f in (variant.get("required_isa_features") or [])]
    missing_isa = sorted(f for f in req_feats if f not in supported)
    if missing_isa:
        return False, f"Target rung `{target_rung}` lacks required ISA feature(s): {', '.join(missing_isa)}."

    launch = variant.get("launch") or {}
    static_smem = int(launch.get("static_smem_bytes") or 0)
    dyn_smem = int(launch.get("dyn_smem_bytes") or 0)
    tot_smem = static_smem + dyn_smem
    max_smem = int(cap["max_smem_per_sm"])
    if tot_smem > max_smem:
        return False, f"SMEM {tot_smem} B exceeds `{target_rung}` limit {max_smem} B."

    threads = max(32, int(launch.get("threads_per_cta") or 128))
    min_blocks = max(1, int(launch.get("min_blocks_per_sm") or 1))
    need_warps = ((threads + 31) // 32) * min_blocks
    max_warps = int(cap["max_warps_per_sm"])
    if need_warps > max_warps:
        return False, f"Launch bounds need {need_warps} warps/SM ({threads}t x {min_blocks} CTA) > `{target_rung}` limit {max_warps}."

    return True, "ok"


def classify_candidate_regime(cand: dict[str, Any], *, split_k: int = 1) -> str:
    """Assign a candidate to its primary hardware execution regime."""
    if split_k > 1 or int(cand.get("split_k") or 1) > 1:
        return "sm_starved_splitk"
    bm = int(cand.get("bm") or 0)
    bn = int(cand.get("bn") or 0)
    smem = int(cand.get("static_smem_bytes") or 0)
    if bm <= 0 or bn <= 0:
        return "low_smem_fallback" if smem <= 48 * 1024 else "prefill_large_m"
    area = bm * bn
    if bm <= 32:
        return "decode_low_m"
    if area <= 64 * 64:
        return "small_m"
    if area <= 64 * 128:
        return "mid_m"
    return "prefill_large_m"


def candidate_dedup_key(cand: dict[str, Any], *, split_k: int = 1) -> tuple[Any, ...]:
    """Structural identity key preventing duplicate regime variants."""
    return (
        int(cand.get("bm") or 0),
        int(cand.get("bn") or 0),
        int(cand.get("bk") or 0),
        int(cand.get("stages") or 1),
        int(cand.get("threads") or 128),
        int(cand.get("min_ctas") or 1),
        int(cand.get("max_regs") or 128),
        int(cand.get("group_m") or 1),
        int(cand.get("split_k") or split_k),
        str(cand.get("engine") or ""),
        str(cand.get("out_epilogue") or ""),
        str(cand.get("io_dtype") or ""),
    )


def select_regime_candidates(
    candidates: list[dict[str, Any]],
    *,
    variants_mode: str = "1",
    max_variants: int = 6,
    split_k: int = 1,
) -> list[tuple[str, dict[str, Any]]]:
    """Select either `[("default", best)]` (`1`) or an orthogonal deduplicated regime basis (`regime`, <= 6)."""
    if not candidates:
        return []
    mode = str(variants_mode or "1").strip().lower()
    if mode not in ("1", "regime"):
        raise ValueError(f"Unsupported `--variants` mode `{variants_mode}` (expected `1` or `regime`).")
    if mode == "1":
        c0 = candidates[0]
        return [(classify_candidate_regime(c0, split_k=split_k), c0)]

    cap = max(1, min(6, int(max_variants)))
    picked: list[tuple[str, dict[str, Any]]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        reg = classify_candidate_regime(c, split_k=split_k)
        by_regime.setdefault(reg, []).append(c)

    # Pass 1: take the top unique candidate from each canonical regime in order.
    for reg in REGIME_ORDER:
        if len(picked) >= cap:
            break
        for c in by_regime.get(reg, ()):
            dk = candidate_dedup_key(c, split_k=split_k)
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            picked.append((reg, c))
            break

    # Pass 2: if a low-SMEM safe fallback (<= 48 KiB) isn't already represented, add the best remaining one.
    if len(picked) < cap and not any(int(c.get("static_smem_bytes") or 0) <= 48 * 1024 for _, c in picked):
        for c in candidates:
            if int(c.get("static_smem_bytes") or 0) <= 48 * 1024:
                dk = candidate_dedup_key(c, split_k=split_k)
                if dk not in seen_keys:
                    seen_keys.add(dk)
                    picked.append(("low_smem_fallback", c))
                    break

    # Pass 3: fill any remaining distinct structural slots (never duplicate!) up to `cap`.
    for c in candidates:
        if len(picked) >= cap:
            break
        dk = candidate_dedup_key(c, split_k=split_k)
        if dk in seen_keys:
            continue
        seen_keys.add(dk)
        picked.append((classify_candidate_regime(c, split_k=split_k), c))

    return picked


def score_offline_candidate(
    *,
    cand: dict[str, Any],
    ptx_row: dict[str, Any] | None,
    sass_metrics: dict[str, Any] | None,
    faial_ok: bool,
    tile_priority: int = 0,
    hot_loop_metrics: dict[str, Any] | None = None,
) -> tuple[int, int, int, int, float, int]:
    """Deterministic 4-layer offline candidate ranking tuple (higher is strictly better).

    Hard invariants outrank soft throughput priors:
      1. `hard_ok`: 0 spills, 0 stack, 0 STL/LDL, 0 user calls, `faial_ok`
      2. `no_cliff`: no occupancy register cliff
      3. `icache_ok`: SASS instruction count <= 4000 (avoids I-cache thrash)
      4. `tile_priority`: silicon-calibrated tile order from policy synthesizer
      5. `occ_or_sol`: actual `ptxas` occupancy % (plus hot-loop TC/mem density bonus when supplied)
      6. `-sass_weighted_cost`: negative weighted SASS issue cost (fewer non-MMA overhead cycles wins)
    """
    row = ptx_row or {}
    sm = sass_metrics or {}
    hard_ok = int(
        bool(faial_ok)
        and int(row.get("stack_bytes") or 0) == 0
        and int(row.get("spill_stores") or 0) == 0
        and int(row.get("spill_loads") or 0) == 0
        and int(row.get("stl_ops") or 0) == 0
        and int(row.get("ldl_ops") or 0) == 0
        and int(row.get("calls") or 0) == 0
    )
    no_cliff = 1 if row.get("occ_cliff") is None else 0
    total_insts = int(sm.get("total_insts") or 0)
    icache_ok = 1 if (total_insts == 0 or total_insts <= 4000) else 0
    occ_pct = float(row.get("occupancy_pct") or cand.get("est_occupancy_pct") or 0.0)
    hl = hot_loop_metrics or {}
    hl_bonus = (float(hl.get("tc_ops_share") or 0.0) * 20.0 + float(hl.get("mem_vec_share") or 0.0) * 10.0)
    hl_pen = int(hl.get("byte_wide_ops") or 0) * 16 + int(hl.get("imad_wide_hi_ops") or 0) * 8 + int(hl.get("scalar_i2f_f2i_ops") or 0) * 8
    sass_cost = (
        total_insts
        + 4 * int(sm.get("imad_wide_hi_ops") or 0)
        + 8 * int(sm.get("mufu_ops") or 0)
        + 8 * int(sm.get("scalar_f2i_i2f_ops") or 0)
        + 16 * int(sm.get("smem_byte_wide_ops") or 0)
        + hl_pen
        + int(row.get("regs") or cand.get("max_regs") or 128)
    )
    return (hard_ok, no_cliff, icache_ok, int(tile_priority), round(occ_pct + hl_bonus, 2), -sass_cost)


def compute_config_sha256(variant: dict[str, Any]) -> str:
    """Deterministic SHA-256 over structural tile/launch/ISA/ABI fields of a single variant."""
    payload = {
        "symbol": variant.get("symbol"),
        "two_stage_reduce_symbol": variant.get("two_stage_reduce_symbol"),
        "abi_sha256": variant.get("abi_sha256"),
        "rung": variant.get("rung"),
        "anchor_sm": variant.get("anchor_sm"),
        "isa_backend": variant.get("isa_backend"),
        "required_isa_features": sorted(str(f) for f in (variant.get("required_isa_features") or [])),
        "tile": variant.get("tile") or {},
        "launch": variant.get("launch") or {},
        "regime": variant.get("regime"),
        "regime_bounds": variant.get("regime_bounds") or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_table_sha256(variants: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over an ordered variant table (invalidates external autotune caches on any change)."""
    digests = [str(v.get("config_sha256") or compute_config_sha256(v)) for v in variants]
    raw = json.dumps(digests, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def select_cold_variant(
    variants: list[dict[str, Any]],
    *,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    sm_count: int,
    max_smem_per_sm: int,
    max_warps_per_sm: int,
    isa_mask: int,
) -> int:
    """Pure-integer deterministic cold variant selector (1-to-1 parity with C++20 `cg_select_variant`).

    Returns the 0-based index into `variants`, or `-1` if no variant is hardware-feasible.
    """
    best_idx = -1
    best_score: tuple[int, int, int, int, int] | None = None
    for idx, v in enumerate(variants):
        req_mask = int(v.get("required_isa_mask") if v.get("required_isa_mask") is not None else isa_features_to_mask(v.get("required_isa_features") or []))
        if (req_mask & ~isa_mask) != 0:
            continue
        launch = v.get("launch") or {}
        smem = int(launch.get("static_smem_bytes") or 0) + int(launch.get("dyn_smem_bytes") or 0)
        if smem > max_smem_per_sm:
            continue
        threads = max(32, int(launch.get("threads_per_cta") or 128))
        min_blocks = max(1, int(launch.get("min_blocks_per_sm") or 1))
        if ((threads + 31) // 32) * min_blocks > max_warps_per_sm:
            continue

        tile = v.get("tile") or {}
        bm = max(1, int(tile.get("bm") or 64))
        bn = max(1, int(tile.get("bn") or 64))
        split_k = max(1, int(tile.get("split_k") or 1))
        g0 = ((max(1, m_dim) + bm - 1) // bm) * ((max(1, n_dim) + bn - 1) // bn)
        sm_slots = max(1, sm_count) * min_blocks
        sm_starved = g0 < sm_slots and k_dim >= 256
        split_match = 1 if ((split_k > 1) == sm_starved) else 0

        rb = v.get("regime_bounds") or {}
        min_m = max(1, int(rb.get("min_m") or 1))
        max_m = int(rb.get("max_m") or 0)
        in_range = 1 if (m_dim >= min_m and (max_m == 0 or m_dim <= max_m)) else 0
        # Closer lower bound wins when multiple ranges match (e.g., `small_m [17,64]` beats generic `[1,0]`)
        specificity = min_m if in_range else -abs(m_dim - min_m)

        score = (in_range, split_match, specificity, min_blocks, -idx)
        if best_score is None or score > best_score:
            best_score = score
            best_idx = idx
    return best_idx
