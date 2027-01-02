"""Intel Xe hardware capability tables and cross-rung GRF/SLM/spill/occupancy predictor.

All hardware rung specifications, profiles, aliases, and predictor thresholds are loaded
declaratively from `config/xe/rungs.toml` via `config_loader.load_xe_rungs_cfg()`.
"""
from __future__ import annotations

import math
from typing import Any

from .config_loader import load_xe_rungs_cfg


def _load_xe_rungs_tables() -> tuple[
    dict[str, str],
    dict[str, tuple[str, ...]],
    dict[str, dict[str, Any]],
    tuple[str, ...],
    str,
    str,
    dict[str, Any],
]:
    cfg = load_xe_rungs_cfg()
    aliases = {str(k).strip().lower(): str(v).strip().lower() for k, v in (cfg.get("aliases") or {}).items()}
    profiles = {
        str(k).strip().lower(): tuple(str(a).strip().lower() for a in (v or ()))
        for k, v in (cfg.get("profiles") or {}).items()
    }
    hw_caps: dict[str, dict[str, Any]] = {}
    for arch, spec in (cfg.get("rungs") or {}).items():
        canon = str(arch).strip().lower()
        row = dict(spec)
        row["arch"] = canon
        row["grf_tiers"] = tuple(int(t) for t in (row.get("grf_tiers") or (128, 256)))
        hw_caps[canon] = row
    disasm_order = tuple(str(a).strip().lower() for a in (cfg.get("disasm_probe_order") or ("dg2", "bmg-g21", "lnl-m", "ptl-h", "pvc")))
    default_profile = str(cfg.get("default_profile") or "all").strip().lower()
    fallback_arch = str(cfg.get("fallback_arch") or "acm-g10").strip().lower()
    pred_defaults = dict(cfg.get("predictor_defaults") or {})
    return aliases, profiles, hw_caps, disasm_order, default_profile, fallback_arch, pred_defaults


(
    XE_ARCH_ALIASES,
    XE_RUNG_PROFILES,
    XE_HW_CAPS,
    XE_DISASM_PROBE_ORDER,
    XE_DEFAULT_PROFILE,
    XE_FALLBACK_ARCH,
    XE_PREDICTOR_DEFAULTS,
) = _load_xe_rungs_tables()


def canonical_xe_arch(arch: str) -> str:
    key = arch.strip().lower()
    return XE_ARCH_ALIASES.get(key, key)


def get_xe_arch_caps(arch: str) -> dict[str, Any]:
    """Return authoritative hardware capabilities for an Intel Xe arch (loaded from `config/xe/rungs.toml`)."""
    canon = canonical_xe_arch(arch)
    base = XE_HW_CAPS.get(canon)
    if base is not None:
        return dict(base)
    fallback = dict(XE_HW_CAPS[XE_FALLBACK_ARCH])
    fallback["arch"] = canon
    fallback["unknown_arch"] = True
    return fallback


def resolve_xe_rungs(spec: str | list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Expand profile aliases (`all`, `dgpu`, `igpu`, `full`) or comma-separated arch tokens into deduplicated rungs."""
    default_rungs = list(XE_RUNG_PROFILES[XE_DEFAULT_PROFILE])
    if spec is None:
        return default_rungs
    raw_items: list[str] = []
    if isinstance(spec, str):
        raw_items = [x.strip().lower() for x in spec.split(",") if x.strip()]
    else:
        for item in spec:
            raw_items.extend([x.strip().lower() for x in str(item).split(",") if x.strip()])
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw_items:
        expanded = XE_RUNG_PROFILES.get(tok)
        if expanded:
            for a in expanded:
                if a not in seen:
                    seen.add(a)
                    out.append(a)
        else:
            canon = canonical_xe_arch(tok)
            if canon and canon not in seen:
                seen.add(canon)
                out.append(canon)
    return out or default_rungs


def xe_threads_per_xve(arch: str, grf_count: int) -> int:
    """Exact hardware thread slots per XVE for a given GRF count (matches IGC 26.44 `.ze_info` `eu_thread_count`)."""
    caps = get_xe_arch_caps(arch)
    if grf_count <= 0:
        return int(caps["max_threads_per_xve"])
    return max(1, min(int(caps["max_threads_per_xve"]), int(caps["total_grf_per_xve"]) // int(grf_count)))


def xe_slm_allocated_bytes(arch: str, slm_bytes: int) -> int:
    """Hardware-allocated SLM bytes per WG (power-of-2 tiers on Xe1; aligned blocks on Xe2/Xe3/PVC)."""
    if slm_bytes <= 0:
        return 0
    caps = get_xe_arch_caps(arch)
    if caps["slm_pow2_rounding"]:
        tier = int(XE_PREDICTOR_DEFAULTS.get("slm_pow2_min_tier", 4096))
        max_tier = int(XE_PREDICTOR_DEFAULTS.get("slm_pow2_max_tier", 65536))
        while tier < slm_bytes and tier < max_tier:
            tier *= 2
        return max(slm_bytes, tier)
    align = int(XE_PREDICTOR_DEFAULTS.get("slm_align_bytes", 4096))
    return ((slm_bytes + align - 1) // align) * align


def is_xe_slm_pow2_cliff(arch: str, slm_bytes: int) -> bool:
    """True when `slm_bytes` hits a power-of-2 SLM rounding overhang or >32 KiB 1-WG/XC cliff."""
    if slm_bytes <= 0 or not get_xe_arch_caps(arch)["slm_pow2_rounding"]:
        return False
    over = int(XE_PREDICTOR_DEFAULTS.get("slm_cliff_over_bytes", 32768))
    if slm_bytes > over:
        return True
    for pair in XE_PREDICTOR_DEFAULTS.get("slm_cliff_ranges") or ():
        if len(pair) == 2 and int(pair[0]) < slm_bytes <= int(pair[1]):
            return True
    return False


def estimate_xe_occupancy(
    arch: str,
    grf_count: int | None,
    simd_size: int | None,
    slm_bytes: int = 0,
    wg_threads: int = int(XE_PREDICTOR_DEFAULTS.get("wg_threads", 256)),
    eu_thread_count: int | None = None,
) -> dict[str, Any]:
    """Hardware-exact Intel Xe per-Xe-Core occupancy breakdown (mirrors CUDA `estimate_occupancy_breakdown`)."""
    caps = get_xe_arch_caps(arch)
    xves = int(caps["xves_per_xc"])
    max_t_xve = int(caps["max_threads_per_xve"])
    max_hw_threads_xc = xves * max_t_xve
    grf = int(grf_count) if (grf_count is not None and grf_count > 0) else int(caps["default_grf"])
    simd = int(simd_size) if (simd_size is not None and simd_size > 0) else int(caps["native_simd"])
    t_xve_model = xe_threads_per_xve(arch, grf)
    t_xve = int(eu_thread_count) if (eu_thread_count is not None and eu_thread_count > 0) else t_xve_model
    avail_hw_threads_xc = xves * t_xve

    hw_threads_per_wg = max(1, (max(1, wg_threads) + simd - 1) // simd)
    wgs_by_threads = avail_hw_threads_xc // hw_threads_per_wg
    slm_max = int(caps["slm_max_bytes"])
    slm_alloc = xe_slm_allocated_bytes(arch, max(0, int(slm_bytes)))
    if slm_bytes > slm_max:
        wgs_by_slm = 0
    elif slm_alloc > 0:
        wgs_by_slm = slm_max // slm_alloc
    else:
        wgs_by_slm = max_hw_threads_xc

    wgs_per_xc = max(0, min(wgs_by_threads, wgs_by_slm))
    active_hw_threads_xc = wgs_per_xc * hw_threads_per_wg
    occ_pct = round(100.0 * active_hw_threads_xc / max(1, max_hw_threads_xc), 1)

    if wgs_by_slm == 0:
        limiting = "slm_overflow"
    elif wgs_by_slm < wgs_by_threads:
        limiting = "slm"
    elif t_xve < max_t_xve:
        limiting = "grf_threads"
    elif active_hw_threads_xc < avail_hw_threads_xc:
        limiting = "wg_tail"
    else:
        limiting = "max_threads"

    return {
        "arch": caps["arch"],
        "family": caps["family"],
        "grf": grf,
        "grf_bytes": int(caps["grf_bytes"]),
        "simd": simd,
        "threads_per_xve": t_xve,
        "max_threads_per_xve": max_t_xve,
        "hw_threads_per_wg": hw_threads_per_wg,
        "wgs_by_threads": wgs_by_threads,
        "wgs_by_slm": wgs_by_slm,
        "wgs_per_xc": wgs_per_xc,
        "active_hw_threads_xc": active_hw_threads_xc,
        "max_hw_threads_xc": max_hw_threads_xc,
        "occ_pct": occ_pct,
        "slm_bytes": max(0, int(slm_bytes)),
        "slm_allocated_bytes": slm_alloc,
        "limiting_factor": limiting,
        "grf_cliff": t_xve < max_t_xve,
        "slm_cliff": is_xe_slm_pow2_cliff(arch, int(slm_bytes)),
    }


def predict_xe_tile_fit(
    arch: str,
    live_bytes_per_lane: int,
    simd_size: int = int(XE_PREDICTOR_DEFAULTS.get("simd_size", 16)),
    slm_bytes: int = 0,
    wg_threads: int = int(XE_PREDICTOR_DEFAULTS.get("wg_threads", 256)),
    *,
    allow_large_grf: bool = False,
    headroom_grfs: int = int(XE_PREDICTOR_DEFAULTS.get("headroom_grfs", 16)),
    needs_xmx: bool = False,
    needs_block2d: bool = False,
    needs_fp64: bool = False,
) -> dict[str, Any]:
    """Predict GRF tier, spill bytes, occupancy, and ISA legality for a codegen tile on one Intel Xe rung."""
    caps = get_xe_arch_caps(arch)
    grf_bytes = int(caps["grf_bytes"])
    simd = max(8, int(simd_size))
    live_bytes_thread = max(0, int(live_bytes_per_lane)) * simd
    needed_grfs = math.ceil(live_bytes_thread / grf_bytes) + max(0, int(headroom_grfs))

    tiers = tuple(caps["grf_tiers"])
    if caps["has_vrt"]:
        usable_tiers = tiers
    else:
        usable_tiers = tiers if allow_large_grf else tuple(t for t in tiers if t <= int(caps["default_grf"]))
    max_tier = usable_tiers[-1]

    selected_tier = max_tier
    for t in usable_tiers:
        if needed_grfs <= t:
            selected_tier = t
            break

    will_spill = needed_grfs > max_tier
    predicted_spill_bytes = max(0, (needed_grfs - max_tier) * grf_bytes) if will_spill else 0
    occ = estimate_xe_occupancy(caps["arch"], selected_tier, simd, slm_bytes, wg_threads)

    blockers: list[str] = []
    if slm_bytes > int(caps["slm_max_bytes"]):
        blockers.append("SLM_OVERFLOW")
    if will_spill:
        blockers.append("WILL_SPILL")
    if needs_xmx and int(caps["xmx_lanes"]) == 0:
        blockers.append("NO_XMX_DP4A_ONLY")
    if needs_block2d and not bool(caps["has_block2d"]):
        blockers.append("NO_BLOCK2D_DG2_HANG")
    if needs_fp64 and not bool(caps["has_fp64"]):
        blockers.append("NO_FP64")

    if "SLM_OVERFLOW" in blockers:
        verdict = "SLM_OVERFLOW"
    elif "NO_BLOCK2D_DG2_HANG" in blockers or "NO_FP64" in blockers:
        verdict = "ISA_ILLEGAL"
    elif "NO_XMX_DP4A_ONLY" in blockers:
        verdict = "FALLBACK_DP4A"
    elif will_spill:
        verdict = "WILL_SPILL"
    elif occ["grf_cliff"]:
        verdict = "LARGE_GRF_CLIFF"
    elif caps["has_vrt"]:
        verdict = "FIT_VRT"
    else:
        verdict = "FIT_128"

    return {
        "arch": caps["arch"],
        "family": caps["family"],
        "form_factor": caps["form_factor"],
        "grf_bytes": grf_bytes,
        "xmx_lanes": int(caps["xmx_lanes"]),
        "has_vrt": bool(caps["has_vrt"]),
        "has_block2d": bool(caps["has_block2d"]),
        "has_fp64": bool(caps["has_fp64"]),
        "simd": simd,
        "live_bytes_per_thread": live_bytes_thread,
        "needed_grfs": needed_grfs,
        "selected_grf_tier": selected_tier,
        "will_spill": will_spill,
        "predicted_spill_bytes": predicted_spill_bytes,
        "threads_per_xve": occ["threads_per_xve"],
        "max_threads_per_xve": occ["max_threads_per_xve"],
        "wgs_per_xc": occ["wgs_per_xc"],
        "occ_pct": occ["occ_pct"],
        "slm_bytes": occ["slm_bytes"],
        "slm_allocated_bytes": occ["slm_allocated_bytes"],
        "slm_cliff": occ["slm_cliff"],
        "grf_cliff": occ["grf_cliff"],
        "limiting_factor": occ["limiting_factor"],
        "blockers": blockers,
        "verdict": verdict,
    }


def predict_xe_matrix(
    live_bytes_per_lane: int,
    simd_size: int = int(XE_PREDICTOR_DEFAULTS.get("simd_size", 16)),
    slm_bytes: int = 0,
    wg_threads: int = int(XE_PREDICTOR_DEFAULTS.get("wg_threads", 256)),
    *,
    archs: str | list[str] | tuple[str, ...] | None = None,
    allow_large_grf: bool = False,
    headroom_grfs: int = int(XE_PREDICTOR_DEFAULTS.get("headroom_grfs", 16)),
    needs_xmx: bool = False,
    needs_block2d: bool = False,
    needs_fp64: bool = False,
) -> dict[str, Any]:
    """Cross-rung Intel Xe spill, occupancy, and ISA legality prediction matrix for codegen tile selection."""
    rungs = resolve_xe_rungs(archs)
    rows = [
        predict_xe_tile_fit(
            arch,
            live_bytes_per_lane,
            simd_size=simd_size,
            slm_bytes=slm_bytes,
            wg_threads=wg_threads,
            allow_large_grf=allow_large_grf,
            headroom_grfs=headroom_grfs,
            needs_xmx=needs_xmx,
            needs_block2d=needs_block2d,
            needs_fp64=needs_fp64,
        )
        for arch in rungs
    ]
    spill_rungs = [r["arch"] for r in rows if r["will_spill"]]
    no_xmx_rungs = [r["arch"] for r in rows if "NO_XMX_DP4A_ONLY" in r["blockers"]]
    no_b2d_rungs = [r["arch"] for r in rows if "NO_BLOCK2D_DG2_HANG" in r["blockers"]]
    no_fp64_rungs = [r["arch"] for r in rows if "NO_FP64" in r["blockers"]]
    slm_over_rungs = [r["arch"] for r in rows if "SLM_OVERFLOW" in r["blockers"]]
    grf_cliff_rungs = [r["arch"] for r in rows if r["grf_cliff"]]
    worst_occ = min((r["occ_pct"] for r in rows), default=0.0)

    hints: list[str] = []
    if spill_rungs:
        xe1_only = all(get_xe_arch_caps(a)["grf_bytes"] == 32 for a in spill_rungs)
        if xe1_only:
            hints.append(
                f"32B-GRF Xe1 spill ({', '.join(spill_rungs)}) while 64B-GRF Xe2/Xe3 fit cleanly: "
                "halve tile K/M or use dpasw (128-GRF) for Xe1 rung, keep wide tile for Xe2/Xe3."
            )
        else:
            hints.append(f"Tile exceeds GRF budget on {', '.join(spill_rungs)}: shrink accumulator tile or enable 256-GRF mode.")
    if no_xmx_rungs:
        hints.append(f"No XMX hardware on {', '.join(no_xmx_rungs)} (Xe-LPG): emit SIMD16 DP4a fallback rung.")
    if no_b2d_rungs:
        hints.append(f"No load/store_block2d on {', '.join(no_b2d_rungs)}: emit 1D LSC block I/O rung.")
    if no_fp64_rungs:
        hints.append(f"No native FP64 on {', '.join(no_fp64_rungs)}: forbid double or use FP32/Ozaki split.")
    if slm_over_rungs:
        hints.append(f"SLM {slm_bytes}B exceeds 128 KiB limit on {', '.join(slm_over_rungs)}.")

    passed = not (spill_rungs or no_b2d_rungs or no_fp64_rungs or slm_over_rungs)
    return {
        "kind": "xe_predict",
        "passed": passed,
        "inputs": {
            "live_bytes_per_lane": live_bytes_per_lane,
            "simd_size": simd_size,
            "slm_bytes": slm_bytes,
            "wg_threads": wg_threads,
            "allow_large_grf": allow_large_grf,
            "headroom_grfs": headroom_grfs,
            "needs_xmx": needs_xmx,
            "needs_block2d": needs_block2d,
            "needs_fp64": needs_fp64,
        },
        "summary": {
            "rungs": len(rows),
            "will_spill_rungs": spill_rungs,
            "no_xmx_rungs": no_xmx_rungs,
            "no_block2d_rungs": no_b2d_rungs,
            "no_fp64_rungs": no_fp64_rungs,
            "slm_overflow_rungs": slm_over_rungs,
            "grf_cliff_rungs": grf_cliff_rungs,
            "worst_occ_pct": worst_occ,
        },
        "hints": hints,
        "archs": rows,
    }
