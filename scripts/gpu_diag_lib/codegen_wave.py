"""Cross-rung capability registry and analytical wave-balancing planner for `gpu_diag.py codegen`."""
from __future__ import annotations

import math
from typing import Any

from .config_loader import load_rungs_cfg
from .cuda_caps import (
    get_sm_feature_flags,
    probe_live_cuda_device,
    resolve_sm_hw_caps_authoritative,
)

# Canonical rung ladder loaded strictly from `config/rungs.toml` (zero SKU/rung hardcodes).
_RUNGS_CFG = load_rungs_cfg()
RUNG_SPECS: dict[str, dict[str, Any]] = {
    str(r_id): {
        "anchor_sm": str(sp["anchor_sm"]),
        "sms": [str(s) for s in sp["sms"]],
        "engines": [str(e) for e in sp["engines"]],
        "streamk_merge_divisor": int(sp["streamk_merge_divisor"]),
        "note": str(sp["note"]),
    }
    for r_id in _RUNGS_CFG["rung_order"]
    for sp in (_RUNGS_CFG["rungs"][r_id],)
}

SUPPORTED_RUNGS: tuple[str, ...] = tuple(RUNG_SPECS.keys())

EXTENDED_RUNG_SPECS: dict[str, dict[str, Any]] = {}


def rung_id_for_sm(sm_num: int) -> str:
    if sm_num <= 70:
        return "r0_dp4a"
    if sm_num == 75:
        return "r1_turing"
    if sm_num in (80, 86, 87, 88):
        return "r2_ampere"
    if sm_num == 89:
        return "r2b_ada"
    if sm_num == 90:
        return "r3_hopper"
    if sm_num in (100, 103, 107):
        return "r4_bw_dc"
    return "r5_bw_rtx"


def streamk_merge_divisor(sm_num: int, *, two_stage: bool = False) -> int:
    """Return architecture-specific Stream-K wave-tail merge divisor.

    `two_stage=False` is for zero-buffer in-kernel atomic Stream-K (`sm_89 -> 2`).
    `two_stage=True` is for 2-stage deterministic `d_part` Stream-K (`sm_89 -> 10`, silicon-measured;
    SK-2w dumps an extra P tiles into DRAM, regressing 13-19% above 10% tail). `sm_120a -> 10` is unmeasured.
    """
    if sm_num == 89:
        return 10 if two_stage else 2
    if sm_num in (100, 103, 107):
        return 1
    return 10


def _mat_penalty_dict(*, d_part_bytes: int, part_dtype: str = "fp32", part_bytes_per_el: float = 4.0) -> dict[str, Any]:
    """Explicit intermediate-buffer DRAM round-trip penalty (write + read = 2 * d_part_bytes)."""
    b = max(0, int(d_part_bytes))
    return {
        "materializations": 1 if b > 0 else 0,
        "part_dtype": part_dtype,
        "part_bytes_per_el": round(float(part_bytes_per_el), 6),
        "d_part_bytes": b,
        "dram_roundtrip_bytes": 2 * b,
    }


PART_DTYPES: tuple[str, ...] = ("fp32", "i16_ue8m7", "i8_ue8m7", "q15_16")
PART_BYTES_PER_EL: dict[str, float] = {
    "fp32": 4.0,
    "i16_ue8m7": 2.0 + 2.0 / 128.0,
    "i8_ue8m7": 1.0 + 2.0 / 128.0,
    "q15_16": 4.0,
}


def _part_buffer_bytes(elems: int, part_dtype: str) -> int:
    if elems <= 0:
        return 0
    if part_dtype in ("fp32", "q15_16"):
        return elems * 4
    elem_b = 2 if part_dtype == "i16_ue8m7" else 1
    return elems * elem_b + math.ceil(elems / 128) * 2


def plan_streamk_merge(
    g0: int,
    wave_slots: int | None,
    merge_div: int,
    *,
    sm_count: int | None = None,
    tile_elems: int = 0,
    part_bytes_per_el: float = 4.0,
) -> dict[str, Any]:
    """Compute Stream-K steady/tail wave-merge split metadata (decoupling N_SM activation from P=N_SM*C grid)."""
    if not wave_slots or wave_slots <= 0 or g0 <= wave_slots:
        return {
            "enabled": False,
            "mode": "dp_underfill_or_1w",
            "merge_divisor": merge_div,
            "steady_tiles": g0,
            "tail_tiles": 0,
            "rem_tiles": 0,
            "merge_cta_count": 0,
            "eta_sm": (round(g0 / (sm_count * math.ceil(g0 / sm_count)), 4) if (sm_count and sm_count > 0 and g0 > 0) else None),
            "d_part_bytes": 0,
            "dram_roundtrip_bytes": 0,
        }
    eta_sm = (g0 / (sm_count * math.ceil(g0 / sm_count))) if (sm_count and sm_count > 0) else None
    if eta_sm is not None and eta_sm >= 0.90:
        return {
            "enabled": False,
            "mode": "dp_eta_sm_saturated",
            "merge_divisor": merge_div,
            "steady_tiles": g0,
            "tail_tiles": 0,
            "rem_tiles": 0,
            "merge_cta_count": 0,
            "eta_sm": round(eta_sm, 4),
            "d_part_bytes": 0,
            "dram_roundtrip_bytes": 0,
        }
    tail = g0 % wave_slots
    if tail == 0:
        return {
            "enabled": False,
            "mode": "dp_exact_wave",
            "merge_divisor": merge_div,
            "steady_tiles": g0,
            "tail_tiles": 0,
            "rem_tiles": 0,
            "merge_cta_count": 0,
            "eta_sm": round(eta_sm, 4) if eta_sm is not None else None,
            "d_part_bytes": 0,
            "dram_roundtrip_bytes": 0,
        }
    use_2w = tail * merge_div <= wave_slots
    steady = (g0 - tail - wave_slots) if use_2w else (g0 - tail)
    rem_tiles = (wave_slots + tail) if use_2w else tail
    d_part_bytes = round(rem_tiles * tile_elems * part_bytes_per_el) if tile_elems > 0 else 0
    return {
        "enabled": use_2w,
        "mode": "sk_2w" if use_2w else "sk_1w",
        "merge_divisor": merge_div,
        "steady_tiles": steady,
        "tail_tiles": tail,
        "rem_tiles": rem_tiles,
        "merge_cta_count": wave_slots if use_2w else min(wave_slots, rem_tiles),
        "eta_sm": round(eta_sm, 4) if eta_sm is not None else None,
        "d_part_bytes": d_part_bytes,
        "dram_roundtrip_bytes": 2 * d_part_bytes,
    }


def resolve_device_vram_gb(
    sm_num: int,
    vram_gb: float | None,
    *,
    prefer_live: bool = True,
) -> float | None:
    """Resolve target GPU VRAM (GiB) from explicit `--vram-gb` or matching live `libcuda` probe."""
    if vram_gb is not None:
        if vram_gb <= 0.0:
            raise ValueError(f"`--vram-gb` must be > 0 (got {vram_gb}).")
        return float(vram_gb)
    if prefer_live:
        live = probe_live_cuda_device(0)
        if live is not None and live.get("sm_num") == sm_num and live.get("vram_gb") is not None:
            return float(live["vram_gb"])
    return None


def resolve_device_geometry(
    sm_num: int,
    sm_count: int | None,
    l2_mb: float | None,
    *,
    prefer_live: bool = True,
) -> tuple[int | None, float | None, str]:
    """Resolve effective `(sm_count, l2_mb, source)` from explicit flags or matching live `libcuda+cuda.h` GPU."""
    eff_sm = sm_count
    eff_l2 = l2_mb
    used_live = False
    if (eff_sm is None or eff_l2 is None) and prefer_live:
        live = probe_live_cuda_device(0)
        if live is not None and live.get("sm_num") == sm_num:
            if eff_sm is None and live.get("sm_count"):
                eff_sm = int(live["sm_count"])
                used_live = True
            if eff_l2 is None and live.get("l2_mb") is not None:
                eff_l2 = float(live["l2_mb"])
                used_live = True
    if eff_sm is not None and eff_sm <= 0:
        raise ValueError(f"`--sm-count` must be > 0 (got {eff_sm}).")
    if eff_l2 is not None and eff_l2 <= 0.0:
        raise ValueError(f"`--l2-mb` must be > 0 (got {eff_l2}).")
    if used_live and (sm_count is not None or l2_mb is not None):
        src = "explicit+libcuda"
    elif used_live:
        src = "libcuda+cuda.h"
    elif sm_count is not None or l2_mb is not None:
        src = "explicit"
    else:
        src = "unspecified"
    return eff_sm, eff_l2, src


def describe_rung_from_headers(
    rung: str,
    fallback_table: dict[str, tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Return rung metadata enriched with SM caps and `__CUDA_ARCH__` flags parsed from NVIDIA CUDA `.h` headers."""
    spec = dict(RUNG_SPECS[rung] if rung in RUNG_SPECS else EXTENDED_RUNG_SPECS[rung])
    anchor = str(spec["anchor_sm"])
    caps, caps_src = resolve_sm_hw_caps_authoritative(anchor, fallback_table=fallback_table, prefer_live=False)
    feats = get_sm_feature_flags(anchor)
    spec["caps_source"] = caps_src
    spec["max_regs_per_sm"] = caps[0]
    spec["max_warps_per_sm"] = caps[1]
    spec["max_ctas_per_sm"] = caps[2]
    spec["max_smem_per_sm"] = caps[3]
    spec["reserved_smem_bytes"] = caps[4]
    spec["max_barriers_per_sm"] = caps[6]
    spec["max_smem_per_block"] = caps[7]
    spec["features"] = feats
    return spec


def resolve_rung_and_sm(rung: str | None, sm: str | None) -> tuple[str | None, str]:
    """Validate optional `--rung` and `--sm`, resolving `--rung` to its anchor SM when `--sm` is omitted."""
    r_norm = rung.strip().lower() if rung else None
    s_norm = sm.strip().lower() if sm else None
    all_specs = {**RUNG_SPECS, **EXTENDED_RUNG_SPECS}
    if r_norm is not None and r_norm not in all_specs:
        raise ValueError(f"Unsupported `--rung` `{rung}` (supported: {', '.join(all_specs)}).")
    if r_norm is None and s_norm is None:
        raise ValueError("Provide `--sm` (e.g. `sm_89`) or `--rung` (e.g. `r2b_ada`).")
    if s_norm is None and r_norm is not None:
        return r_norm, str(all_specs[r_norm]["anchor_sm"])
    assert s_norm is not None
    if r_norm is not None:
        allowed = set(all_specs[r_norm]["sms"])
        key = s_norm if s_norm.startswith("sm_") else f"sm_{s_norm}"
        if key not in allowed and f"{key}a" not in allowed:
            raise ValueError(
                f"Conflicting `--rung {r_norm}` and `--sm {sm}` (valid SMs for `{r_norm}`: {', '.join(sorted(allowed))})."
            )
    return r_norm, s_norm


def parse_split_mode(raw: str | None, flag_name: str, max_splits: int, *, allow_streamk: bool = False) -> str | int:
    """Parse `off | auto | [streamk |] <int 1..max_splits>` split directive."""
    if raw is None:
        return "off"
    txt = str(raw).strip().lower()
    if txt in ("", "off", "none", "0"):
        return "off"
    if txt == "auto":
        return "auto"
    if allow_streamk and txt == "streamk":
        return "streamk"
    try:
        val = int(txt)
    except ValueError as exc:
        opts = "`off`, `auto`, `streamk`" if allow_streamk else "`off`, `auto`"
        raise ValueError(
            f"Invalid `{flag_name}` value `{raw}` (expected {opts}, or integer in [1, {max_splits}])."
        ) from exc
    if val < 1 or val > max_splits:
        raise ValueError(f"`{flag_name}` must be in [1, {max_splits}] (got {val}).")
    return val


def compute_l2_group_m(
    *,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    bm: int,
    bn: int,
    sm_count: int | None,
    l2_mb: float | None,
    bytes_a: float = 1.0,
    bytes_b: float = 1.0,
    fallback: int = 8,
) -> tuple[int, str]:
    """Closed-form L2-bounded `GROUP_M` strip height (zero wasted swizzle regs when weights fit L2)."""
    m_blocks = math.ceil(m_dim / bm)
    n_blocks = math.ceil(n_dim / bn)
    if m_blocks <= 1 or n_blocks <= 1:
        return 1, "m_blocks<=1 or n_blocks<=1 -> group_m=1"
    if l2_mb is None or l2_mb <= 0.0:
        return min(fallback, m_blocks), "no --l2-mb supplied -> default capped to m_blocks"
    l2_bytes = l2_mb * 1024.0 * 1024.0
    w_bytes = float(n_dim) * float(k_dim) * bytes_b
    if w_bytes <= 0.7 * l2_bytes:
        return 1, f"weights ({w_bytes / 1e6:.2f} MB) <= 0.7 * L2 ({0.7 * l2_bytes / 1e6:.2f} MB) -> group_m=1"
    r_frac = min(0.5, 0.12 + 0.28 * (bytes_b / max(bytes_a, 1e-6)))
    act_budget = (1.0 - r_frac) * l2_bytes
    ub = math.floor(act_budget / max(1.0, float(bm) * float(k_dim) * bytes_a))
    eff_sm = sm_count if (sm_count is not None and sm_count > 0) else 1
    lb = math.ceil(eff_sm / n_blocks)
    if ub <= 1:
        return 1, "activation strip exceeds L2 budget -> group_m=1"
    g = max(1, min(m_blocks, ub))
    return g, f"L2={l2_mb:g}MiB r={r_frac:.2f} ub={ub} (lb_ref={lb}) -> group_m={g}"


def _makespan_cost(g0: int, splits: int, slots: int, p_max: int, p_prologue: int = 8) -> int:
    waves = math.ceil((g0 * splits) / max(1, slots))
    pages_per_split = math.ceil(p_max / max(1, splits))
    return waves * (pages_per_split + p_prologue)


def plan_split_kv(
    *,
    batch_size: int,
    n_kv_heads: int,
    n_q_heads: int,
    seq_len: int,
    page_tokens: int,
    sm_count: int | None,
    ctas_per_sm: int,
    mode: str | int,
    batch_invariant: bool = False,
    split_size: int | None = None,
    max_splits: int = 64,
    p_prologue: int = 8,
    is_screen_only: bool = False,
    vram_gb: float | None = None,
    head_dim: int = 128,
) -> dict[str, Any]:
    """Compute wave-balanced Split-KV plan using the KB integer makespan heuristic + 6/5 combine gate."""
    if batch_size < 1:
        raise ValueError(f"`--batch-size` must be >= 1 (got {batch_size}).")
    if page_tokens < 1:
        raise ValueError(f"`page_tokens` must be >= 1 (got {page_tokens}).")
    warnings: list[str] = []
    if vram_gb is not None and vram_gb > 0.0:
        bytes_per_split = max(1, batch_size * n_q_heads * (head_dim + 2) * 4)
        vram_budget_bytes = int(vram_gb * (1024.0 ** 3) * 0.10)
        vram_split_cap = max(1, vram_budget_bytes // bytes_per_split)
        if vram_split_cap < max_splits:
            warnings.append(
                f"VRAM budget ({vram_gb:g} GiB, 10% partial cap) capped Split-KV max_splits {max_splits}->{vram_split_cap}."
            )
            max_splits = vram_split_cap
    eff_seq = seq_len if seq_len > 0 else 4096
    p_max = math.ceil(eff_seq / page_tokens)
    g0_kv = batch_size * n_kv_heads
    g0_q = batch_size * n_q_heads
    g0 = g0_kv if is_screen_only else g0_q
    eff_sm = sm_count if (sm_count is not None and sm_count > 0) else None
    eff_ctas = max(1, ctas_per_sm)
    sm_waves = round(g0 / eff_sm, 3) if eff_sm else None
    slot_waves = round(g0 / (eff_sm * eff_ctas), 3) if eff_sm else None

    if batch_invariant:
        chunk = split_size if split_size is not None else 512
        if chunk < page_tokens or chunk % page_tokens != 0:
            raise ValueError(
                f"`--split-size` ({chunk}) must be a positive multiple of `page_tokens` ({page_tokens})."
            )
        splits = max(1, math.ceil(eff_seq / chunk))
        if splits > max_splits:
            raise ValueError(
                f"Fixed `--split-size {chunk}` at seq_len={eff_seq} needs {splits} splits > max {max_splits}; increase `--split-size`."
            )
        return {
            "enabled": True,
            "mode": "batch_invariant",
            "n_splits": splits,
            "split_size_tok": chunk,
            "batch_size": batch_size,
            "n_kv_heads": n_kv_heads,
            "n_q_heads": n_q_heads,
            "seq_len": eff_seq,
            "p_max": p_max,
            "g0": g0,
            "sm_count": eff_sm,
            "ctas_per_sm": eff_ctas,
            "sm_waves": sm_waves,
            "slot_waves": slot_waves,
            "reason": f"fixed constant split_size={chunk} -> {splits} split(s) (0 ULP batch & SM-count invariant)",
            "warnings": warnings,
        }

    if mode == "off":
        return {
            "enabled": False,
            "mode": "off",
            "n_splits": 1,
            "split_size_tok": 0,
            "batch_size": batch_size,
            "n_kv_heads": n_kv_heads,
            "n_q_heads": n_q_heads,
            "seq_len": eff_seq,
            "p_max": p_max,
            "g0": g0,
            "sm_count": eff_sm,
            "ctas_per_sm": eff_ctas,
            "sm_waves": sm_waves,
            "slot_waves": slot_waves,
            "reason": "single-pass decode (--split-kv off)",
            "warnings": warnings,
        }

    if isinstance(mode, int):
        if mode > 1 and p_max < 2 * mode:
            warnings.append(
                f"Split-KV requested S={mode} with only p_max={p_max} pages (< 2*S); prologue/merge overhead may dominate."
            )
        return {
            "enabled": mode > 1,
            "mode": "explicit",
            "n_splits": mode,
            "split_size_tok": split_size or 0,
            "batch_size": batch_size,
            "n_kv_heads": n_kv_heads,
            "n_q_heads": n_q_heads,
            "seq_len": eff_seq,
            "p_max": p_max,
            "g0": g0,
            "sm_count": eff_sm,
            "ctas_per_sm": eff_ctas,
            "sm_waves": sm_waves,
            "slot_waves": slot_waves,
            "reason": f"explicit --split-kv {mode}",
            "warnings": warnings,
        }

    # `mode == "auto"`: emit 2-stage Split-KV kernel with exact KB makespan sizing.
    if eff_sm is None:
        return {
            "enabled": True,
            "mode": "auto_runtime",
            "n_splits": 1,
            "split_size_tok": 0,
            "batch_size": batch_size,
            "n_kv_heads": n_kv_heads,
            "n_q_heads": n_q_heads,
            "seq_len": eff_seq,
            "p_max": p_max,
            "g0": g0,
            "sm_count": None,
            "ctas_per_sm": eff_ctas,
            "sm_waves": None,
            "slot_waves": None,
            "reason": "runtime planner emitted (pass --sm-count for compile-time split recommendation)",
            "warnings": warnings,
        }

    # Model waves against SM count (KB empirical 6/5 gate + explicit Tq < 5/6*sm_count SM-starvation gate).
    slots = eff_sm
    base_cost = _makespan_cost(g0_kv, 1, slots, p_max, p_prologue)
    s_cap = min(max_splits, p_max // 2, max(1, eff_seq // 256))
    best_s = 1
    best_cost = base_cost
    sm_starved = (6 * g0_kv < 5 * eff_sm)
    if sm_starved:
        for s in range(2, s_cap + 1):
            c = _makespan_cost(g0_kv, s, slots, p_max, p_prologue)
            if c < best_cost:
                best_cost = c
                best_s = s
    # Strict 6/5 combine gate (rejects < 20% predicted makespan improvement and non-starved grids).
    if best_s > 1 and 6 * best_cost >= 5 * base_cost:
        best_s = 1
        best_cost = base_cost
        reason = (
            f"makespan gate kept S=1 (B={batch_size}, H_kv={n_kv_heads}, SMs={eff_sm}, "
            f"waves_kv={g0_kv / eff_sm:.2f}, p_max={p_max}, cost1={base_cost})"
        )
    elif not sm_starved:
        reason = (
            f"SM-saturated gate kept S=1 (g0_kv={g0_kv} >= 5/6*{eff_sm}, "
            f"B={batch_size}, H_kv={n_kv_heads}, p_max={p_max}, cost1={base_cost})"
        )
    else:
        reason = (
            f"makespan selected S={best_s} (cost {base_cost}->{best_cost}, "
            f"B={batch_size}, H_kv={n_kv_heads}, SMs={eff_sm}, p_max={p_max})"
        )
    return {
        "enabled": True,
        "mode": "auto",
        "n_splits": best_s,
        "split_size_tok": 0,
        "batch_size": batch_size,
        "n_kv_heads": n_kv_heads,
        "n_q_heads": n_q_heads,
        "seq_len": eff_seq,
        "p_max": p_max,
        "g0": g0,
        "sm_count": eff_sm,
        "ctas_per_sm": eff_ctas,
        "sm_waves": sm_waves,
        "slot_waves": slot_waves,
        "makespan_cost_1": base_cost,
        "makespan_cost_best": best_cost,
        "reason": reason,
        "warnings": warnings,
    }


def plan_split_k(
    *,
    m_dim: int,
    n_dim: int,
    k_dim: int,
    bm: int,
    bn: int,
    bk: int,
    sm_num: int,
    scale_word_k: int,
    sm_count: int | None,
    ctas_per_sm: int,
    mode: str | int,
    batch_invariant: bool = False,
    k_keeper_tail: int = 0,
    max_splits: int = 10,
    vram_gb: float | None = None,
    part_dtype: str = "fp32",
) -> dict[str, Any]:
    """Compute wave-balanced deterministic 2-step Split-K & Stream-K tail-merge plan for GEMM."""
    part_norm = (part_dtype or "fp32").strip().lower()
    if part_norm not in PART_DTYPES:
        raise ValueError(f"Unsupported `--part-dtype` `{part_dtype}` (supported: {', '.join(PART_DTYPES)}).")
    part_bpe = PART_BYTES_PER_EL[part_norm]
    warnings: list[str] = []
    if vram_gb is not None and vram_gb > 0.0:
        bytes_per_split = max(1, _part_buffer_bytes(m_dim * n_dim, part_norm))
        vram_budget_bytes = int(vram_gb * (1024.0 ** 3) * 0.10)
        vram_split_cap = max(1, vram_budget_bytes // bytes_per_split)
        if vram_split_cap < max_splits:
            warnings.append(
                f"VRAM budget ({vram_gb:g} GiB, 10% partial cap, {part_norm}) capped Split-K max_splits {max_splits}->{vram_split_cap}."
            )
            max_splits = vram_split_cap
    eff_k = k_dim - k_keeper_tail
    k_align = max(bk, scale_word_k)
    if eff_k < k_align or eff_k % k_align != 0:
        raise ValueError(
            f"Split-K requires effective K ({eff_k}) to be a positive multiple of scale-word alignment ({k_align})."
        )
    k_chunks = eff_k // k_align
    m_tiles = math.ceil(m_dim / bm)
    n_tiles = math.ceil(n_dim / bn)
    g0 = m_tiles * n_tiles
    eff_sm = sm_count if (sm_count is not None and sm_count > 0) else None
    eff_ctas = max(1, ctas_per_sm)
    wave_slots = (eff_sm * eff_ctas) if eff_sm else None
    waves_sm = round(g0 / eff_sm, 3) if eff_sm else None
    waves_slot = round(g0 / wave_slots, 3) if wave_slots else None
    merge_div = streamk_merge_divisor(sm_num, two_stage=True)
    tile_elems = bm * bn
    streamk_plan = plan_streamk_merge(
        g0, wave_slots, merge_div, sm_count=eff_sm, tile_elems=tile_elems, part_bytes_per_el=part_bpe
    )
    streamk_merge = bool(streamk_plan["enabled"])
    zero_mat = _mat_penalty_dict(d_part_bytes=0, part_dtype=part_norm, part_bytes_per_el=part_bpe)

    if batch_invariant:
        return {
            "enabled": False,
            "mode": "batch_invariant",
            "n_splits": 1,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": wave_slots,
            "waves_sm": waves_sm,
            "waves_slot": waves_slot,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": streamk_merge,
            "streamk_plan": streamk_plan,
            "mat_penalty": zero_mat,
            "bn_half_alt": False,
            "reason": "batch-invariant mode keeps fixed single-pass K reduction (n_splits=1)",
            "warnings": warnings,
        }

    if mode == "off":
        return {
            "enabled": False,
            "mode": "off",
            "n_splits": 1,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": wave_slots,
            "waves_sm": waves_sm,
            "waves_slot": waves_slot,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": streamk_merge,
            "streamk_plan": streamk_plan,
            "mat_penalty": zero_mat,
            "bn_half_alt": False,
            "reason": "single-pass GEMM (--split-k off)",
            "warnings": warnings,
        }

    if isinstance(mode, int):
        if mode > k_chunks:
            raise ValueError(
                f"`--split-k {mode}` exceeds aligned K-chunk count {k_chunks} "
                f"(eff_k={eff_k}, k_align={k_align})."
            )
        if wave_slots and mode > 1 and g0 >= wave_slots:
            warnings.append(
                f"Split-K S={mode} requested on already-saturated grid (g0={g0} >= wave_slots={wave_slots}); "
                "KB warns of 15-50% partial write/reduce regression."
            )
        return {
            "enabled": mode > 1,
            "mode": "explicit",
            "n_splits": mode,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": wave_slots,
            "waves_sm": waves_sm,
            "waves_slot": waves_slot,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": streamk_merge,
            "streamk_plan": streamk_plan,
            "mat_penalty": _mat_penalty_dict(
                d_part_bytes=(_part_buffer_bytes(mode * m_dim * n_dim, part_norm) if mode > 1 else 0),
                part_dtype=part_norm,
                part_bytes_per_el=part_bpe,
            ),
            "bn_half_alt": (bn == 128 and m_dim <= 64 and wave_slots is not None and g0 < wave_slots),
            "reason": f"explicit --split-k {mode} (k_align={k_align}, 0 ATOM/RED)",
            "warnings": warnings,
        }

    if mode == "streamk":
        if wave_slots is None:
            steady = 0
            rem_t = g0
            n_ctas = max(1, g0)
        elif g0 % wave_slots == 0:
            steady = g0
            rem_t = 0
            n_ctas = wave_slots
        elif g0 < wave_slots:
            steady = 0
            rem_t = g0
            n_ctas = min(wave_slots, max(1, g0 * k_chunks))
        elif streamk_plan.get("mode") == "dp_eta_sm_saturated":
            steady = g0
            rem_t = 0
            n_ctas = wave_slots
        elif streamk_merge:
            steady = int(streamk_plan["steady_tiles"])
            rem_t = int(streamk_plan["rem_tiles"])
            n_ctas = min(wave_slots, max(1, rem_t * k_chunks))
        else:
            # SK-1w above 1/merge_div tail: run all full waves as pure DP (0 d_part traffic on steady wave).
            tail = g0 % wave_slots
            steady = g0 - tail
            rem_t = tail
            n_ctas = min(wave_slots, max(1, rem_t * k_chunks)) if rem_t > 0 else wave_slots
        tot_it = rem_t * k_chunks
        eff_c = min(n_ctas, tot_it) if tot_it > 0 else 1
        base_it = (tot_it // eff_c) if tot_it > 0 else 1
        max_parts = 1 if (tot_it <= 0 or k_chunks <= 1) else (2 + (k_chunks - 2) // max(1, base_it))
        sk_part_bytes = _part_buffer_bytes(rem_t * max_parts * tile_elems, part_norm) if (rem_t > 0 and max_parts > 1) else 0
        return {
            "enabled": True,
            "mode": "streamk",
            "n_splits": max_parts,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": wave_slots,
            "waves_sm": waves_sm,
            "waves_slot": waves_slot,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": rem_t > 0,
            "mat_penalty": _mat_penalty_dict(d_part_bytes=sk_part_bytes, part_dtype=part_norm, part_bytes_per_el=part_bpe),
            "streamk_plan": {
                **streamk_plan,
                "enabled": rem_t > 0,
                "steady_tiles": steady,
                "rem_tiles": rem_t,
                "launch_ctas": n_ctas,
                "max_parts": max_parts,
            },
            "bn_half_alt": False,
            "reason": (
                f"persistent Stream-K wave-merge ({streamk_plan.get('mode')}, G0={g0}, steady={steady}, "
                f"rem={rem_t}, ctas={n_ctas}, max_parts={max_parts}, d_part={sk_part_bytes}B, 0 ATOM/RED)"
            ),
            "warnings": warnings,
        }

    # `mode == "auto"`
    if wave_slots is None:
        return {
            "enabled": True,
            "mode": "auto_runtime",
            "n_splits": 1,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": None,
            "waves_sm": None,
            "waves_slot": None,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": False,
            "streamk_plan": streamk_plan,
            "bn_half_alt": False,
            "reason": "runtime Split-K planner emitted (pass --sm-count for static split sizing)",
            "warnings": warnings,
        }

    bn_half_alt = (bn == 128 and m_dim <= 64 and g0 < wave_slots)
    if g0 >= wave_slots or k_chunks < 2:
        reason = (
            f"grid saturated (g0={g0} >= wave_slots={wave_slots}) -> n_splits=1"
            if g0 >= wave_slots
            else f"k_chunks={k_chunks} < 2 -> n_splits=1"
        )
        if streamk_merge:
            reason += f" (Stream-K tail <= 1/{merge_div} wave detected)"
        return {
            "enabled": True,
            "mode": "auto",
            "n_splits": 1,
            "k_align": k_align,
            "k_chunks": k_chunks,
            "g0": g0,
            "wave_slots": wave_slots,
            "waves_sm": waves_sm,
            "waves_slot": waves_slot,
            "streamk_merge_divisor": merge_div,
            "streamk_tail_merge": streamk_merge,
            "streamk_plan": streamk_plan,
            "mat_penalty": zero_mat,
            "bn_half_alt": False,
            "reason": reason,
            "warnings": warnings,
        }

    # SM-starved: pick minimal S filling wave-1 without dropping below 2 K-chunks/split when possible.
    need = math.ceil(wave_slots / max(1, g0))
    s_cap = min(max_splits, (k_chunks // 2) if k_chunks >= 4 else k_chunks)
    n_splits = max(1, min(need, s_cap))
    if bn_half_alt:
        warnings.append(
            f"KB WAVE TIP: g0={g0} < wave_slots={wave_slots} with M={m_dim} <= 64 and BN=128; "
            "halving BN to 64 avoids Stage-2 global partial traffic when A fits in L2."
        )
    return {
        "enabled": n_splits > 1,
        "mode": "auto",
        "n_splits": n_splits,
        "k_align": k_align,
        "k_chunks": k_chunks,
        "g0": g0,
        "wave_slots": wave_slots,
        "waves_sm": waves_sm,
        "waves_slot": waves_slot,
        "streamk_merge_divisor": merge_div,
        "streamk_tail_merge": streamk_merge,
        "streamk_plan": streamk_plan,
        "mat_penalty": _mat_penalty_dict(
            d_part_bytes=(_part_buffer_bytes(n_splits * m_dim * n_dim, part_norm) if n_splits > 1 else 0),
            part_dtype=part_norm,
            part_bytes_per_el=part_bpe,
        ),
        "bn_half_alt": bn_half_alt,
        "reason": f"SM-starved g0={g0} < wave_slots={wave_slots} -> Split-K={n_splits} (k_align={k_align}, 0 ATOM/RED)",
        "warnings": warnings,
    }


def plan_cublaslt_fp8_layout(
    m: int,
    n: int,
    k: int,
    *,
    beta: float = 0.0,
    sm_num: int = 89,
    c_dtype: str = "fp16",
) -> dict[str, Any]:
    """Plan cuBLASLt FP8 (`E4M3`) leading-dimension padding and `C` pointer policy.

    Silicon-verified rules (`sm_89 @ 2535 MHz`):
    - At `beta == 0`, pass `C = nullptr` (non-null `C=f16` passes `AlgoGetHeuristic` with `heur=0` yet fails `Matmul` with `rc=7`).
    - `N % 16 != 0` fails with `CUBLAS_STATUS_NOT_SUPPORTED (15)` (e.g. `N=1208`).
    - Padding `ld` to `32 B` (`((n + 31) // 32) * 32`, e.g. `1200 -> 1216`) improves throughput (`-4.8%`, `75.6 -> 79.4 TF/s`)
      while avoiding wasteful `128 B` over-padding (`1280` drops to `73.6 TF/s`).
    - On consumer `sm_89` (`R=4.0`), `CUBLAS_COMPUTE_16F` runs `1.82x` faster than `COMPUTE_32F` (opposite datacenter `R=2.0`).
    """
    n_eff = max(1, int(n))
    m_eff = max(1, int(m))
    k_eff = max(1, int(k))
    ld_pad_32b = ((n_eff + 31) // 32) * 32
    k_pad_16b = ((k_eff + 15) // 16) * 16
    c_must_be_null = abs(float(beta)) == 0.0
    warnings: list[str] = []
    if n_eff % 16 != 0:
        warnings.append(
            f"FP8_ALIGN16_REQUIRED: N={n_eff} is not 16-byte aligned (cuBLASLt FP8 returns rc=15; pad N/ld to {ld_pad_32b})."
        )
    elif n_eff % 32 != 0:
        warnings.append(
            f"FP8_LD_PAD_32B: N={n_eff} is 16B-aligned but not 32B-aligned; pad ld={n_eff}->{ld_pad_32b} (+{ld_pad_32b - n_eff}) for ~4.8% higher FP8 TF/s."
        )
    if c_must_be_null:
        warnings.append(
            f"FP8_BETA0_C_NULLPTR: beta==0 with D=E4M3 and C={c_dtype} requires C=nullptr (non-null C fails cublasLtMatmul rc=7 despite heur=0)."
        )
    compute_hint = "CUBLAS_COMPUTE_16F (1.82x faster on sm_89 R=4.0; check overflow)" if sm_num == 89 else "CUBLAS_COMPUTE_32F"
    return {
        "m": m_eff,
        "n": n_eff,
        "k": k_eff,
        "ld_recommended": ld_pad_32b,
        "k_recommended": k_pad_16b,
        "c_must_be_null": c_must_be_null,
        "align1_cliff_risk": (n_eff % 16 != 0),
        "compute_hint": compute_hint,
        "warnings": warnings,
    }


def render_wave_host_helpers_cpp(*, op: str, sm_num: int, bm: int = 0, bn: int = 0, bk: int = 0, scale_word_k: int = 0, page_tokens: int = 32) -> str:
    """Emit compact inline C++ host launch planners gated under `#ifdef` so unused host helpers never trip hygiene."""
    merge_div_atomic = streamk_merge_divisor(sm_num, two_stage=False)
    merge_div = streamk_merge_divisor(sm_num, two_stage=True)
    if op == "attn_decode":
        return (
            "// Host launch planner (enable via -DGPU_TRIAGE_CG_HOST_PLANNER when integrating into C++ runtime).\n"
            "#ifdef GPU_TRIAGE_CG_HOST_PLANNER\n"
            "inline int cg_plan_split_kv(int batch, int n_heads, int seq_len, int sm_count, int ctas_per_sm = 1, int max_splits = 64, int page_tokens = "
            f"{page_tokens}, int p_prologue = 8) {{\n"
            "    // Pass n_heads = n_q_heads for decode attention, or n_kv_heads for screen-only kernels.\n"
            "    if (batch <= 0 || n_heads <= 0 || seq_len <= 0 || sm_count <= 0) return 1;\n"
            "    int p_max = (seq_len + page_tokens - 1) / page_tokens;\n"
            "    int g0 = batch * n_heads;\n"
            "    int slots = sm_count * (ctas_per_sm > 0 ? ctas_per_sm : 1);\n"
            "    int best_s = 1;\n"
            "    int base_cost = ((g0 + slots - 1) / slots) * (p_max + p_prologue);\n"
            "    int best_cost = base_cost;\n"
            "    int s_cap = max_splits < (p_max / 2) ? max_splits : (p_max / 2);\n"
            "    int tok_cap = seq_len / 256;\n"
            "    if (tok_cap < 1) tok_cap = 1;\n"
            "    if (tok_cap < s_cap) s_cap = tok_cap;\n"
            "    for (int s = 2; s <= s_cap; ++s) {\n"
            "        int waves = (g0 * s + slots - 1) / slots;\n"
            "        int ps = (p_max + s - 1) / s;\n"
            "        int c = waves * (ps + p_prologue);\n"
            "        if (c < best_cost) { best_cost = c; best_s = s; }\n"
            "    }\n"
            "    return (best_s > 1 && 6 * best_cost < 5 * base_cost) ? best_s : 1;\n"
            "}\n"
            "inline int cg_plan_split_kv_invariant(int seq_len, int split_size = 512) {\n"
            "    return (seq_len > 0 && split_size > 0) ? ((seq_len + split_size - 1) / split_size) : 1;\n"
            "}\n"
            "#endif\n\n"
        )
    k_align = max(bk, scale_word_k) if bk > 0 else 64
    return (
        "// Host launch planner (enable via -DGPU_TRIAGE_CG_HOST_PLANNER when integrating into C++ runtime).\n"
        "#ifdef GPU_TRIAGE_CG_HOST_PLANNER\n"
        f"inline int cg_plan_split_k(int m, int n, int k_eff, int sm_count, int ctas_per_sm, int max_splits = 10, int k_align = {k_align}) {{\n"
        f"    int g0 = ((m + {bm} - 1) / {bm}) * ((n + {bn} - 1) / {bn});\n"
        "    int slots = sm_count * (ctas_per_sm > 0 ? ctas_per_sm : 1);\n"
        "    int k_chunks = (k_align > 0) ? (k_eff / k_align) : 1;\n"
        "    if (g0 <= 0 || slots <= 0 || g0 >= slots || k_chunks < 2) return 1;\n"
        "    int need = (slots + g0 - 1) / g0;\n"
        "    int s_cap = (k_chunks >= 4) ? (k_chunks / 2) : k_chunks;\n"
        "    if (max_splits < s_cap) s_cap = max_splits;\n"
        "    int s = need < s_cap ? need : s_cap;\n"
        "    return (s >= 2) ? s : 1;\n"
        "}\n"
        "inline int cg_plan_l2_group_m(int m, int n, int k, int sm_count, double l2_bytes, double bytes_a = 1.0, double bytes_b = 1.0) {\n"
        f"    int mb = (m + {bm} - 1) / {bm}, nb = (n + {bn} - 1) / {bn};\n"
        "    if (mb <= 1 || nb <= 1 || l2_bytes <= 0.0) return 1;\n"
        "    if (static_cast<double>(n) * static_cast<double>(k) * bytes_b <= 0.7 * l2_bytes) return 1;\n"
        "    double r = 0.12 + 0.28 * (bytes_b / (bytes_a > 1e-6 ? bytes_a : 1e-6));\n"
        "    if (r > 0.5) r = 0.5;\n"
        f"    int ub = static_cast<int>(((1.0 - r) * l2_bytes) / ({bm}.0 * static_cast<double>(k) * bytes_a));\n"
        "    if (ub <= 1) return 1;\n"
        "    int g = (ub > mb) ? mb : ub;\n"
        "    return (g >= 1) ? g : 1;\n"
        "}\n"
        f"inline constexpr int cg_streamk_merge_divisor(bool two_stage = true) {{ return two_stage ? {merge_div} : {merge_div_atomic}; }}\n"
        f"struct CgStreamkPlan {{ int steady_tiles; int tail_tiles; int rem_tiles; int merge_ctas; bool enabled; }};\n"
        f"inline CgStreamkPlan cg_plan_streamk_merge(int m, int n, int sm_count, int ctas_per_sm = 1, bool two_stage = true) {{\n"
        f"    int g0 = ((m + {bm} - 1) / {bm}) * ((n + {bn} - 1) / {bn});\n"
        "    int slots = sm_count * (ctas_per_sm > 0 ? ctas_per_sm : 1);\n"
        "    if (slots <= 0 || g0 <= slots) return CgStreamkPlan{g0, 0, 0, 0, false};\n"
        "    int sm_waves = (g0 + sm_count - 1) / sm_count;\n"
        "    if (g0 * 10 >= sm_count * sm_waves * 9) return CgStreamkPlan{g0, 0, 0, 0, false};\n"
        "    int tail = g0 % slots;\n"
        "    if (tail == 0) return CgStreamkPlan{g0, 0, 0, 0, false};\n"
        f"    int div = two_stage ? {merge_div} : {merge_div_atomic};\n"
        "    bool use_2w = (tail * div <= slots);\n"
        "    int steady = use_2w ? (g0 - tail - slots) : (g0 - tail);\n"
        "    int rem = use_2w ? (slots + tail) : tail;\n"
        "    return CgStreamkPlan{steady, tail, rem, use_2w ? slots : (rem < slots ? rem : slots), use_2w};\n"
        "}\n"
        "inline int cg_streamk_max_parts(int rem_tiles, int n_chunks, int n_ctas) {\n"
        "    int tot = rem_tiles * n_chunks;\n"
        "    if (tot <= 0 || n_chunks <= 1 || n_ctas <= 0) return 1;\n"
        "    int eff_c = (n_ctas < tot) ? n_ctas : tot;\n"
        "    int base = tot / eff_c;\n"
        "    if (base < 1) base = 1;\n"
        "    return 2 + (n_chunks - 2) / base;\n"
        "}\n"
        "inline int cg_pad_fp8_ld_32b(int n) { return (n > 0) ? (((n + 31) / 32) * 32) : 32; }\n"
        "inline const void* cg_cublaslt_fp8_c_ptr(const void* c_ptr, float beta) { return (beta == 0.0f) ? nullptr : c_ptr; }\n"
        "#endif\n\n"
    )
