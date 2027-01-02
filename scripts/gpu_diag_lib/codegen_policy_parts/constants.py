"""Canonical op, quant, rung, and lattice constants for `codegen_policy` (loaded from `config/quant_catalog.toml`)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..config_loader import load_quant_catalog_cfg
from .helpers import _align_up

_QC = load_quant_catalog_cfg()
_MODES = _QC["modes"]
_QUANTS = _QC["quants"]
_EPIS = _QC["epilogues"]


def _tup(items: Sequence[Any]) -> tuple[str, ...]:
    return tuple(str(x) for x in items)


SUPPORTED_OPS: tuple[str, ...] = _tup(_QC["supported_ops"])
VISION_MODES: tuple[str, ...] = _tup(_MODES["vision"])
COLLECTIVE_MODES: tuple[str, ...] = _tup(_MODES["collective"])
DEQUANT_TILE_MODES: tuple[str, ...] = _tup(_MODES["dequant_tile"])
BLOCK_LDLQ_MODES: tuple[str, ...] = _tup(_MODES["block_ldlq"])
EMBED_MODES: tuple[str, ...] = _tup(_MODES["embed"])
SAMPLE_MODES: tuple[str, ...] = _tup(_MODES["sample"])
SPEC_CTRL_MODES: tuple[str, ...] = _tup(_MODES["spec_ctrl"])
SUBLAYER_L2_MODES: tuple[str, ...] = _tup(_MODES["sublayer_l2"])
ATTN_PREFILL_MODES: tuple[str, ...] = _tup(_MODES["attn_prefill"])
ATTN_MLA_SWA_MODES: tuple[str, ...] = _tup(_MODES["attn_mla_swa"])
ATTN_MLA_SWA_KV_MAP: dict[str, str] = {str(k): str(v) for k, v in _QC["attn_mla_swa_kv_map"].items()}
ATTN_VERIFY_MODES: tuple[str, ...] = (*_tup(_MODES["attn_verify"]), *ATTN_MLA_SWA_MODES)
ATTN_VERIFY_PARITY_MAP: dict[str, str] = {str(k): str(v) for k, v in _QC["attn_verify_parity_map"].items()}
ATTN_PREFILL_BIDIR_MODES: tuple[str, ...] = _tup(_MODES["attn_prefill_bidir"])
GDN_SSM_MODES: tuple[str, ...] = _tup(_MODES["gdn_ssm"])
MOE_GEMM_MODES: tuple[str, ...] = _tup(_MODES["moe_gemm"])
TRAIN_BWD_MODES: tuple[str, ...] = _tup(_MODES["train_bwd"])
TRAIN_OPT_MODES: tuple[str, ...] = _tup(_MODES["train_opt"])
RUNG_ISA_MODES: tuple[str, ...] = _tup(_MODES["rung_isa"])
EXT_REPACK_MODES: tuple[str, ...] = _tup(_MODES["repack_ext"])
REPACK_MODES: tuple[str, ...] = (*_tup(_MODES["repack_base"]), *EXT_REPACK_MODES)
PLANAR_IMMA_QUANTS: tuple[str, ...] = _tup(_QUANTS["planar_imma"])

# (k_align, row_bytes_per_block, block_elems, default_broadcast_hdr)
EXT_GEMV_SPECS: dict[str, tuple[int, int, int, bool]] = {
    str(k): (int(v[0]), int(v[1]), int(v[2]), bool(v[3]))
    for k, v in _QC["ext_gemv_specs"].items()
}
EXT_GEMV_QUANTS: tuple[str, ...] = tuple(EXT_GEMV_SPECS.keys())
EXL3_BITS: dict[str, int] = {str(k): int(v) for k, v in _QC["exl3_bits"].items()}
EXL3_QUANTS: tuple[str, ...] = tuple(EXL3_BITS.keys())

# (fam, V, L, kS_c, wc, wf, f_bits, sc, delta, c256, unit_hex, bpw)
FITQ2_SPECS: dict[str, tuple[int, int, int, int, int, int, int, int, int, int, int, float]] = {
    str(k): (
        int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]), int(v[5]),
        int(v[6]), int(v[7]), int(v[8]), int(v[9]), int(v[10]), float(v[11]),
    )
    for k, v in _QC["fitq2_specs"].items()
}
FITQ2_QUANTS: tuple[str, ...] = tuple(FITQ2_SPECS.keys())
VDICT_QUANTS: tuple[str, ...] = _tup(_QUANTS["vdict"])
EXL3_FITQ2_VDICT_QUANTS: tuple[str, ...] = (*EXL3_QUANTS, *FITQ2_QUANTS, *VDICT_QUANTS)


def validate_coprime_lattice(sc: int, delta: int, delta2: int = 1) -> None:
    """Reject non-coprime two-/three-plane lattice scales (`gcd > 1` creates unreachable grid holes)."""
    if sc <= 0 or delta <= 0 or delta2 <= 0:
        raise ValueError(f"Lattice scales must be positive (got sc={sc}, delta={delta}, delta2={delta2}).")
    if math.gcd(sc, delta) != 1 or math.gcd(sc, delta2) != 1 or math.gcd(delta, delta2) != 1:
        raise ValueError(
            f"Non-coprime lattice scales (sc={sc}, delta={delta}, delta2={delta2}) create GCD holes "
            f"(gcd={math.gcd(sc, delta)}); see KB recipe `trellis-fine-ladder-gcd-hole-trap-and-row-scale-heal`."
        )


def shannon_gaussian_sqnr_db(bpw: float) -> float:
    """Shannon Gaussian rate-distortion upper bound (`6.0206 * R dB`) for rotated i.i.d. N(0,1) weights."""
    if bpw <= 0.0:
        raise ValueError(f"Bitrate must be positive (got {bpw}).")
    return 6.020599913279624 * float(bpw)


def row_scale_heal_alpha(
    y_ref: Sequence[float],
    y_hat: Sequence[float],
    *,
    clamp: tuple[float, float] = (0.85, 1.15),
) -> float:
    """Closed-form zero-byte activation-weighted row scale refit `<y_ref, y_hat> / ||y_hat||^2`."""
    if len(y_ref) != len(y_hat) or not y_ref:
        raise ValueError("row_scale_heal_alpha requires equal non-empty sequences.")
    num = sum(float(a) * float(b) for a, b in zip(y_ref, y_hat, strict=True))
    den = sum(float(b) * float(b) for b in y_hat)
    if den <= 1e-30:
        return 1.0
    return max(clamp[0], min(clamp[1], num / den))


for _spec in FITQ2_SPECS.values():
    if _spec[6] > 0:
        validate_coprime_lattice(_spec[7], _spec[8])

MODERN_GEMV_QUANTS: tuple[str, ...] = _tup(_QUANTS["modern_gemv"])
MODERN_IMMA_QUANTS: tuple[str, ...] = _tup(_QUANTS["modern_imma"])
PARETO_R9_QUANTS: tuple[str, ...] = _tup(_QUANTS["pareto_r9"])
GGUF_QUANTS: tuple[str, ...] = _tup(_QUANTS["gguf"])
GGUF_BLOCK_ELEMS: dict[str, int] = {str(k): int(v) for k, v in _QC["gguf_block_elems"].items()}
GGUF_BLOCK_BYTES: dict[str, int] = {str(k): int(v) for k, v in _QC["gguf_block_bytes"].items()}
GEMV_QUANTS: tuple[str, ...] = (
    *_tup(_QUANTS["gemv_base"]),
    *MODERN_GEMV_QUANTS,
    *GGUF_QUANTS,
    *EXL3_FITQ2_VDICT_QUANTS,
    *EXT_GEMV_QUANTS,
    *PARETO_R9_QUANTS,
)
IMMA_SWAPAB_ONLY_QUANTS: tuple[str, ...] = _tup(_QUANTS["imma_swapab_only"])
IMMA_QUANTS: tuple[str, ...] = (
    *_tup(_QUANTS["imma_base"]),
    *IMMA_SWAPAB_ONLY_QUANTS,
    *MODERN_IMMA_QUANTS,
    *GGUF_QUANTS,
    *EXL3_FITQ2_VDICT_QUANTS,
    *PLANAR_IMMA_QUANTS,
    *PARETO_R9_QUANTS,
)
IMMA_S4_QUANTS: tuple[str, ...] = _tup(_QUANTS["imma_s4"])
IMMA_OUT_EPILOGUES: tuple[str, ...] = _tup(_EPIS["imma_out"])
IMMA_S4_OUT_EPILOGUES: tuple[str, ...] = _tup(_EPIS["imma_s4_out"])
NORM_EPILOGUES: tuple[str, ...] = _tup(_EPIS["norm"])
ATTN_QUANTS: tuple[str, ...] = (*_tup(_QUANTS["attn_base"]), *ATTN_MLA_SWA_MODES)
IO_DTYPES: tuple[str, ...] = _tup(_QC["io_dtypes"])
KV_PACKS: tuple[str, ...] = _tup(_QC["kv_packs"])
SCALE_FMTS: tuple[str, ...] = _tup(_QC["scale_fmts"])
FAST_EXPS: tuple[str, ...] = _tup(_QC["fast_exps"])
MOE_EPILOGUES: tuple[str, ...] = _tup(_EPIS["moe"])
LM_HEAD_QUANTS: tuple[str, ...] = _tup(_QUANTS["lm_head_screen"])
TRELLIS_DP_EPILOGUES: tuple[str, ...] = _tup(_EPIS["trellis_dp"])

_MAX_STATIC_SMEM_BYTES = int(_QC["max_static_smem_bytes"])
_SCALE_WORD_K: dict[str, int] = {
    **GGUF_BLOCK_ELEMS,
    **{str(k): int(v) for k, v in _QC["scale_word_k_extra"].items()},
}

_QUANT_MODE_MAP: dict[str, dict[str, int]] = {
    "gemv": {q: i for i, q in enumerate(GEMV_QUANTS)},
    "imma": {q: i for i, q in enumerate(IMMA_QUANTS)},
    "imma_s4": {q: i for i, q in enumerate(IMMA_S4_QUANTS)},
    "attn_decode": {q: i for i, q in enumerate(ATTN_QUANTS)},
    "lm_head_screen": {q: i for i, q in enumerate(LM_HEAD_QUANTS)},
    "repack": {m: i for i, m in enumerate(REPACK_MODES)},
    "rung_isa": {m: i for i, m in enumerate(RUNG_ISA_MODES)},
    "attn_prefill": {m: i for i, m in enumerate(ATTN_PREFILL_MODES)},
    "attn_verify": {m: i for i, m in enumerate(ATTN_VERIFY_MODES)},
    "gdn_ssm": {m: i for i, m in enumerate(GDN_SSM_MODES)},
    "moe_gemm": {m: i for i, m in enumerate(MOE_GEMM_MODES)},
    "train_bwd": {m: i for i, m in enumerate(TRAIN_BWD_MODES)},
    "train_opt": {m: i for i, m in enumerate(TRAIN_OPT_MODES)},
    "sublayer_l2": {m: i for i, m in enumerate(SUBLAYER_L2_MODES)},
    "embed": {m: i for i, m in enumerate(EMBED_MODES)},
    "sample": {m: i for i, m in enumerate(SAMPLE_MODES)},
    "spec_ctrl": {m: i for i, m in enumerate(SPEC_CTRL_MODES)},
    "vision": {m: i for i, m in enumerate(VISION_MODES)},
    "collective": {m: i for i, m in enumerate(COLLECTIVE_MODES)},
    "dequant_tile": {m: i for i, m in enumerate(DEQUANT_TILE_MODES)},
    "block_ldlq": {m: i for i, m in enumerate(BLOCK_LDLQ_MODES)},
}
_EPI_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(NORM_EPILOGUES)}
_MOE_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(MOE_EPILOGUES)}
_TRELLIS_DP_MODE_MAP: dict[str, int] = {e: i for i, e in enumerate(TRELLIS_DP_EPILOGUES)}

# SwapAB 2-CTA/SM static SMEM geometry per quant: (bm, warps_m, warps_n, w_stage_u4, aux_words)
_SWAPAB_SPEC: dict[str, tuple[int, int, int, int, int]] = {
    **{
        str(k): (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]))
        for k, v in _QC["swapab_spec_static"].items()
    },
    **{q: (128, 1, 8, 64 * b, 0) for q, b in EXL3_BITS.items()},
    **{q: (128, 2, 4, 8 * (sp[4] + sp[5]), (8 * (sp[4] + sp[5]) if q == "fq5" else 0)) for q, sp in FITQ2_SPECS.items()},
}

IMMA_S4_SPECS: dict[str, tuple[int, int, int, int, int, int, int, str]] = {
    str(k): (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]), int(v[5]), int(v[6]), str(v[7]))
    for k, v in _QC["imma_s4_specs"].items()
}

ATTN_KV_SPECS: dict[str, tuple[str, str, int, int, int, int, float, str]] = {
    str(k): (str(v[0]), str(v[1]), int(v[2]), int(v[3]), int(v[4]), int(v[5]), float(v[6]), str(v[7]))
    for k, v in _QC["attn_kv_specs"].items()
}


def compute_paged_4k_geometry(quant: str, head_dim: int, scale_fmt: str, page_tokens: int) -> dict[str, Any]:
    """Compute exact 4 KiB-aligned page-first slot stride and pad waste for `attn_decode --kv-pack paged_4k`."""
    _kb, _vb, kp0, kp1, vp0, vp1, _bpe, _note = ATTN_KV_SPECS[quant]
    wph = head_dim // 4
    k0w = wph // kp0
    k1w = (wph // kp1) if kp1 > 0 else 0
    v0w = wph // vp0
    v1w = (wph // vp1) if vp1 > 0 else 0
    sc_bytes = 1 if scale_fmt in ("e8m0", "ue5m3") else 2
    sc_u32 = (page_tokens * sc_bytes + 3) // 4
    used_u32 = page_tokens * (k0w + k1w + v0w + v1w) + 2 * sc_u32
    used_bytes = used_u32 * 4
    page_bytes = _align_up(used_bytes, 4096)
    pad_waste_pct = round(100.0 * (page_bytes - used_bytes) / float(page_bytes), 2) if page_bytes > 0 else 0.0
    return {
        "page_tokens": page_tokens,
        "used_bytes": used_bytes,
        "page_bytes": page_bytes,
        "pad_waste_pct": pad_waste_pct,
    }
