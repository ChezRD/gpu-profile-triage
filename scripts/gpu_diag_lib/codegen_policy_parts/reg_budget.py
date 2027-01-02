"""Hardware-exact 4-SMSP register/SMEM occupancy, universal launch-bounds, and tile register-floor budget."""
from __future__ import annotations

import math
from typing import Any

from ..cuda_caps import resolve_sm_hw_caps_authoritative

# Dual-accumulator quant modes that keep BOTH an inner INT32 accumulator (`ic`) and an outer FP32 accumulator (`acc`).
_DUAL_ACC_QUANTS: frozenset[str] = frozenset({
    "q3_k",
    "int4_g128",
    "int8_g64",
    "lut16",
    "vq2d_dup8",
    "sym64_16b",
    "sym64_12b",
    "mxfp4_s3",
    "trellis_4b",
    "trellis_2b",
    "w4a4_keeper",
    "w158a8_dual",
    "fitq_t2",
    "fitq_t3",
    "mxfp4_prmt",
})

_DUAL_ACC_PREFIXES: tuple[str, ...] = ("fq", "exl3_", "dict", "rdict", "plain8_g")


def _arch_max_regs_per_thread(arch: str) -> int:
    # R255 is the hardware zero register (RZ) across sm_50..sm_121a; ptxas caps per-thread registers at 255.
    _ = arch
    return 255


def _resolve_caps(
    arch: str,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> tuple[int, int, int, int, int, int, int, int]:
    caps, _src = resolve_sm_hw_caps_authoritative(arch, fallback_table=fallback_table)
    return caps


def exact_max_regs_for_launch_bounds(
    arch: str,
    block_threads: int,
    min_ctas: int,
    *,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> int:
    """Exact 4-SMSP per-thread register ceiling implied by `__launch_bounds__(block_threads, min_ctas)`."""
    if block_threads <= 0 or min_ctas <= 0:
        return 0
    max_regs_sm = _resolve_caps(arch, fallback_table=fallback_table)[0]
    warps_per_cta = (block_threads + 31) // 32
    need_warps = min_ctas * warps_per_cta
    warps_per_subp = (need_warps + 3) // 4
    if warps_per_subp <= 0:
        return 0
    regs_per_warp_max = (((max_regs_sm // 4) // warps_per_subp) // 256) * 256
    max_r_thr = _arch_max_regs_per_thread(arch)
    return min(max_r_thr, regs_per_warp_max // 32)


def rung_legal_max_ctas(
    archs: list[str] | tuple[str, ...],
    block_threads: int,
    *,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> int:
    """Return the strictest legal `min_ctas` ceiling across all target SMs in a rung."""
    if block_threads <= 0 or not archs:
        return 1
    warps_per_cta = (block_threads + 31) // 32
    lim = 64
    for a in archs:
        _r, max_warps_sm, max_ctas_sm, *_ = _resolve_caps(a, fallback_table=fallback_table)
        lim = min(lim, max_ctas_sm, max_warps_sm // warps_per_cta)
    return max(1, lim)


def estimate_occupancy_breakdown(
    arch: str,
    regs: int,
    smem_bytes: int,
    block_threads: int,
    barriers: int | None = None,
    *,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Hardware-exact 4-SMSP occupancy breakdown with register staircase ceiling, next tier, and SMEM parity."""
    if block_threads <= 0 or block_threads > 1024:
        return {
            "ctas": 0,
            "warps": 0,
            "occ_pct": 0.0,
            "ctas_by_regs": 0,
            "ctas_by_smem": 0,
            "ctas_by_warps": 0,
            "ctas_by_bars": 0,
            "max_ctas_sm": 0,
            "limiting_factor": "invalid",
            "max_regs_for_same_ctas": 0,
            "next_tier_regs": None,
            "smem_capped_reg_budget": 0,
            "reg_smem_imbalanced": False,
        }
    (
        max_regs_sm,
        max_warps_sm,
        max_ctas_sm,
        max_smem_sm,
        res_smem,
        smem_align,
        max_bars_sm,
        max_smem_blk,
    ) = _resolve_caps(arch, fallback_table=fallback_table)
    warps_per_cta = (block_threads + 31) // 32
    ctas_by_warps = max_warps_sm // warps_per_cta
    max_regs_thread = _arch_max_regs_per_thread(arch)

    if regs > max_regs_thread or smem_bytes > max_smem_blk:
        return {
            "ctas": 0,
            "warps": 0,
            "occ_pct": 0.0,
            "ctas_by_regs": 0 if regs > max_regs_thread else max_ctas_sm,
            "ctas_by_smem": 0 if smem_bytes > max_smem_blk else max_ctas_sm,
            "ctas_by_warps": ctas_by_warps,
            "ctas_by_bars": max_ctas_sm,
            "max_ctas_sm": max_ctas_sm,
            "limiting_factor": "regs" if regs > max_regs_thread else "smem",
            "max_regs_for_same_ctas": 0,
            "next_tier_regs": None,
            "smem_capped_reg_budget": 0,
            "reg_smem_imbalanced": False,
        }

    if regs > 0:
        regs_per_warp = ((regs * 32 + 255) // 256) * 256
        warps_per_subp = (max_regs_sm // 4) // max(1, regs_per_warp)
        max_warps_by_regs = warps_per_subp * 4
        ctas_by_regs = max_warps_by_regs // warps_per_cta
    else:
        ctas_by_regs = max_ctas_sm

    if smem_bytes > 0:
        raw_smem = smem_bytes + res_smem
        tot_smem = ((raw_smem + smem_align - 1) // smem_align) * smem_align
    else:
        tot_smem = res_smem
    ctas_by_smem = (max_smem_sm // tot_smem) if tot_smem > 0 else max_ctas_sm
    ctas_by_bars = (max_bars_sm // barriers) if (barriers is not None and barriers > 0) else max_ctas_sm

    ctas = max(0, min(max_ctas_sm, ctas_by_warps, ctas_by_regs, ctas_by_smem, ctas_by_bars))
    warps = ctas * warps_per_cta
    occ_pct = round(100.0 * warps / max(1, max_warps_sm), 1)

    non_reg_cap = max(0, min(max_ctas_sm, ctas_by_warps, ctas_by_smem, ctas_by_bars))
    if ctas == 0:
        limiting = "invalid"
    elif ctas_by_regs < non_reg_cap:
        limiting = "regs"
    elif ctas_by_smem <= min(max_ctas_sm, ctas_by_warps, ctas_by_regs, ctas_by_bars):
        limiting = "smem"
    elif ctas_by_warps <= min(max_ctas_sm, ctas_by_regs, ctas_by_smem, ctas_by_bars):
        limiting = "warps"
    elif ctas_by_bars <= min(max_ctas_sm, ctas_by_regs, ctas_by_smem, ctas_by_warps):
        limiting = "barriers"
    else:
        limiting = "max_ctas"

    eff_c_reg = min(ctas_by_regs, max_ctas_sm, ctas_by_warps)
    max_regs_same = (
        exact_max_regs_for_launch_bounds(arch, block_threads, max(1, eff_c_reg), fallback_table=fallback_table)
        if eff_c_reg > 0
        else 0
    )
    next_c = eff_c_reg + 1
    legal_max = min(max_ctas_sm, ctas_by_warps)
    if next_c <= legal_max:
        nr = exact_max_regs_for_launch_bounds(arch, block_threads, next_c, fallback_table=fallback_table)
        next_tier_regs: int | None = nr if nr > 0 else None
    else:
        next_tier_regs = None

    smem_reg_budget = (
        exact_max_regs_for_launch_bounds(arch, block_threads, max(1, non_reg_cap), fallback_table=fallback_table)
        if non_reg_cap > 0
        else 0
    )
    reg_smem_imbalanced = (ctas > 0) and (ctas_by_regs < non_reg_cap) and (next_tier_regs is not None)

    return {
        "ctas": ctas,
        "warps": warps,
        "occ_pct": occ_pct,
        "ctas_by_regs": ctas_by_regs,
        "ctas_by_smem": ctas_by_smem,
        "ctas_by_warps": ctas_by_warps,
        "ctas_by_bars": ctas_by_bars,
        "max_ctas_sm": max_ctas_sm,
        "non_reg_ctas_cap": non_reg_cap,
        "limiting_factor": limiting,
        "max_regs_for_same_ctas": max_regs_same,
        "next_tier_regs": next_tier_regs,
        "smem_capped_reg_budget": smem_reg_budget,
        "reg_smem_imbalanced": reg_smem_imbalanced,
    }


def min_ctas_for_reg_cap(
    arch: str,
    block_threads: int,
    target_regs: int,
    *,
    max_ctas_cap: int | None = None,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> int:
    """Compute the exact legal 2-arg `__launch_bounds__(threads, min_ctas)` CTA count enforcing `target_regs`."""
    if block_threads <= 0 or target_regs <= 0:
        return 1
    max_regs_sm, max_warps_sm, max_ctas_sm, *_ = _resolve_caps(arch, fallback_table=fallback_table)
    warps_per_cta = (block_threads + 31) // 32
    legal_max = max(1, min(max_ctas_sm, max_warps_sm // warps_per_cta))
    if max_ctas_cap is not None:
        legal_max = max(1, min(legal_max, max_ctas_cap))
    regs_per_warp = ((target_regs * 32 + 255) // 256) * 256
    warps_per_subp = (max_regs_sm // 4) // max(1, regs_per_warp)
    ctas_by_regs = (warps_per_subp * 4) // warps_per_cta
    return max(1, min(legal_max, ctas_by_regs))


def snap_reg_cap_universal(
    arch: str,
    block_threads: int,
    reg_cap: int,
    smem_bytes: int = 0,
    barriers: int | None = None,
    user_max_regs: int | None = None,
    *,
    rung_archs: list[str] | tuple[str, ...] | None = None,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> tuple[int, int, list[str]]:
    """Universal 4-SMSP dead-zone eliminator + SMEM parity snapper + exact 2-arg launch_bounds resolver.

    Works identically across all architectures (`sm_61`..`sm_121a`) and all block sizes (`32`..`1024`).
    Returns `(snapped_max_regs, exact_min_ctas, warnings)`.
    """
    warns: list[str] = []
    bd = estimate_occupancy_breakdown(
        arch, reg_cap, smem_bytes, block_threads, barriers, fallback_table=fallback_table
    )
    snapped = reg_cap
    max_same = int(bd["max_regs_for_same_ctas"] or reg_cap)
    next_tier = bd["next_tier_regs"]
    non_reg_cap = int(bd.get("non_reg_ctas_cap") or bd["ctas"] or 1)
    smem_budget = int(bd["smem_capped_reg_budget"] or max_same)

    # 1. Universal occupancy dead-zone check: `reg_cap` sits strictly below the staircase ceiling for the SAME CTA count
    #    (e.g. 88..120 @ 256t on sm_61..sm_121a -> 2 CTA/SM, wasting 8..40 regs vs 128 without reaching 3 CTA/SM at 80r).
    if bd["ctas"] > 0 and max_same > reg_cap and max_same <= 240:
        if user_max_regs is not None:
            if next_tier is not None and next_tier < reg_cap:
                warns.append(
                    f"Clamped `max_regs` from {reg_cap} to {next_tier} at {block_threads}t on {arch} "
                    f"(eliminates {next_tier + 1}..{max_same - 1} dead-zone while respecting `--max-regs` -> {bd['ctas_by_regs'] + 1} CTA/SM)."
                )
                snapped = next_tier
        else:
            snapped = min(max_same, 240)
            warns.append(
                f"Adjusted `max_regs` from {reg_cap} to {snapped} at {block_threads}t on {arch} "
                f"(eliminates occupancy dead-zone at identical {bd['ctas']} CTA/SM)."
            )
    elif bd["ctas"] > 0 and max_same >= 255 and reg_cap > 128 and reg_cap < 255:
        # Wide top-tier dead-zone (e.g. 129..240 @ 256t or 176..240 @ 128t -> same CTA/SM as full 255r tier)
        if user_max_regs is not None and next_tier is not None and next_tier < reg_cap:
            warns.append(
                f"Clamped `max_regs` from {reg_cap} to {next_tier} at {block_threads}t on {arch} "
                f"(avoids top-tier dead-zone while respecting `--max-regs` -> {bd['ctas_by_regs'] + 1} CTA/SM)."
            )
            snapped = next_tier
        elif user_max_regs is None:
            snapped = 255
            warns.append(
                f"Adjusted `max_regs` from {reg_cap} to 255 at {block_threads}t on {arch} "
                f"(claims full {bd['ctas']}-CTA hardware register ceiling matching 2-arg __launch_bounds__)."
            )

    # 2. SMEM <-> Register parity: never squeeze regs below what SMEM/warps/barriers already cap!
    bd_after = estimate_occupancy_breakdown(
        arch, snapped, smem_bytes, block_threads, barriers, fallback_table=fallback_table
    )
    if bd_after["ctas"] > 0 and bd_after["ctas_by_regs"] > non_reg_cap and smem_budget > snapped:
        parity_cap = min(smem_budget, 255)
        if user_max_regs is None and parity_cap > snapped:
            warns.append(
                f"SMEM-parity relaxed `max_regs` {snapped}->{parity_cap} on {arch} "
                f"(SMEM {smem_bytes}B already caps occupancy at {non_reg_cap} CTA/SM; avoids needless register pressure)."
            )
            snapped = parity_cap
        elif user_max_regs is not None:
            warns.append(
                f"REG_SMEM_PARITY: `--max-regs {snapped}` targets {bd_after['ctas_by_regs']} CTA/SM on {arch}, "
                f"but SMEM ({smem_bytes}B) caps occupancy at {non_reg_cap} CTA/SM (shrink tile/stages to unlock {bd_after['ctas_by_regs']} CTA/SM)."
            )

    # 3. Exact 2-arg launch_bounds CTA count (bounded by min(16, rung_legal_max_ctas) so every GPU in the rung is safe).
    legal_cap = min(
        16,
        rung_legal_max_ctas(rung_archs, block_threads, fallback_table=fallback_table)
        if rung_archs
        else rung_legal_max_ctas([arch], block_threads, fallback_table=fallback_table),
    )
    lb_ctas = min_ctas_for_reg_cap(
        arch, block_threads, snapped, max_ctas_cap=legal_cap, fallback_table=fallback_table
    )
    return snapped, lb_ctas, warns


def is_dual_acc_quant(quant: str | None) -> bool:
    """Return True if an IMMA quant keeps both inner INT32 (`ic`) and outer FP32 (`acc`) accumulators live."""
    q = (quant or "").strip().lower()
    if not q:
        return False
    if q in _DUAL_ACC_QUANTS:
        return True
    return any(q.startswith(p) for p in _DUAL_ACC_PREFIXES)


def estimate_tile_min_regs(
    cand: dict[str, Any],
    *,
    quant: str | None = None,
    split_active: bool = False,
) -> dict[str, Any]:
    """Closed-form Humming-style register lower bound per thread for an IMMA / IMMA_S4 tile candidate.

    Formula:
      R_floor = n_acc * (BM * BN / threads) + R_frag + R_base + dR_group_m + dR_split_k + dR_unroll
    """
    bm = int(cand.get("bm") or 0)
    bn = int(cand.get("bn") or 0)
    threads = max(1, int(cand.get("threads") or 256))
    eng = str(cand.get("engine") or "")
    if bm <= 0 or bn <= 0 or eng in ("imma_s4_sm75", "modern_nvfp4_2limb_f16"):
        return {
            "applicable": False,
            "r_floor": 0,
            "r_acc": 0,
            "n_acc_sets": 0,
            "r_frag": 0,
            "r_base": 0,
            "dr_group_m": 0,
            "dr_split_k": 0,
            "dr_unroll": 0,
        }

    q_l = (quant or "").strip().lower()
    dual = is_dual_acc_quant(q_l) and eng not in ("mxfp4_swapab", "modern_qmma")
    n_acc_sets = 2 if dual else 1
    acc_per_thr = math.ceil((bm * bn) / threads)
    r_acc = n_acc_sets * acc_per_thr

    if eng == "modern_qmma" or q_l == "q3_k":
        r_frag = 16
    elif eng in ("swapab", "imma_s4", "mxfp4_swapab", "gguf_imma"):
        r_frag = 12
    else:
        r_frag = 10

    r_base = 14
    dr_group_m = 4 if int(cand.get("group_m") or 1) > 1 else 0
    dr_split_k = 4 if split_active else 0
    dr_unroll = 8 if bool(cand.get("heavy_unroll")) else 0
    r_floor = r_acc + r_frag + r_base + dr_group_m + dr_split_k + dr_unroll

    return {
        "applicable": True,
        "r_floor": r_floor,
        "r_acc": r_acc,
        "n_acc_sets": n_acc_sets,
        "r_frag": r_frag,
        "r_base": r_base,
        "dr_group_m": dr_group_m,
        "dr_split_k": dr_split_k,
        "dr_unroll": dr_unroll,
    }
