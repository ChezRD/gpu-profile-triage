"""Structured catalog summary of all supported codegen ops, quants, and rungs (loaded from `config/quant_catalog.toml`)."""
from __future__ import annotations

from typing import Any

from ..codegen_codec_registry import build_codec_catalog_summary, build_engine_contract_summary
from ..codegen_wave import SUPPORTED_RUNGS, describe_rung_from_headers
from ..config_loader import load_quant_catalog_cfg
from ..ptxas_tool import _SM_HW_CAPS
from .constants import (
    ATTN_KV_SPECS,
    ATTN_PREFILL_MODES,
    ATTN_QUANTS,
    ATTN_VERIFY_MODES,
    COLLECTIVE_MODES,
    EMBED_MODES,
    GDN_SSM_MODES,
    GEMV_QUANTS,
    IMMA_OUT_EPILOGUES,
    IMMA_QUANTS,
    IMMA_S4_OUT_EPILOGUES,
    IMMA_S4_SPECS,
    LM_HEAD_QUANTS,
    MOE_EPILOGUES,
    MOE_GEMM_MODES,
    NORM_EPILOGUES,
    REPACK_MODES,
    RUNG_ISA_MODES,
    SAMPLE_MODES,
    SPEC_CTRL_MODES,
    SUBLAYER_L2_MODES,
    SUPPORTED_OPS,
    TRAIN_BWD_MODES,
    TRAIN_OPT_MODES,
    TRELLIS_DP_EPILOGUES,
    VISION_MODES,
    shannon_gaussian_sqnr_db,
)

_QC_CFG = load_quant_catalog_cfg()
_CAT_OPS = _QC_CFG["catalog_ops"]
_CAT_META = _QC_CFG["catalog_meta"]


def _op_entry(op: str, **extra: Any) -> dict[str, Any]:
    spec = _CAT_OPS[op]
    knobs = list(spec.get("knobs") or [])
    if "prefix_knobs" in extra:
        knobs = [*extra.pop("prefix_knobs"), *knobs]
    if "insert_knob_at_1" in extra:
        knobs.insert(1, extra.pop("insert_knob_at_1"))
    return {"description": str(spec["description"]), **extra, "knobs": knobs}


def build_codegen_catalog(op_filter: str | None = None) -> dict[str, Any]:
    """Return the complete accuracy x VRAM x bandwidth constructor catalog across all ops and KB knobs."""
    ops: dict[str, Any] = {
        "imma": _op_entry(
            "imma",
            quants=list(IMMA_QUANTS),
            out_epilogues=list(IMMA_OUT_EPILOGUES),
            io_dtypes={k: dict(v) for k, v in _CAT_META["imma_io_dtypes"].items()},
            prefix_knobs=["--out-epilogue " + "|".join(IMMA_OUT_EPILOGUES)],
        ),
        "imma_s4": _op_entry(
            "imma_s4",
            s4_codecs=[{"quant": q, "tile": f"{sp[0]}x128x128", "stages": sp[6], "note": sp[7]} for q, sp in IMMA_S4_SPECS.items()],
            out_epilogues=list(IMMA_S4_OUT_EPILOGUES),
            io_dtypes={k: dict(v) for k, v in _CAT_META["imma_s4_io_dtypes"].items()},
            insert_knob_at_1="--out-epilogue " + "|".join(IMMA_S4_OUT_EPILOGUES),
        ),
        "gemv": _op_entry("gemv", quants=list(GEMV_QUANTS)),
        "norm_quant": _op_entry("norm_quant", epilogues=list(NORM_EPILOGUES), io_dtypes=list(_QC_CFG["io_dtypes"])),
        "attn_decode": _op_entry(
            "attn_decode",
            modes=list(ATTN_QUANTS),
            kv_codecs=[
                {"quant": q, "bits_per_el": spec[6], "sqnr_ceiling_db": round(shannon_gaussian_sqnr_db(float(spec[6])), 2), "k_bits": spec[0], "v_bits": spec[1], "note": spec[7]}
                for q, spec in ATTN_KV_SPECS.items()
            ],
            kv_packs=dict(_CAT_META["attn_kv_packs"]),
            scale_fmts=dict(_CAT_META["attn_scale_fmts"]),
            fast_exps=dict(_CAT_META["attn_fast_exps"]),
            io_dtypes=dict(_CAT_META["attn_io_dtypes"]),
        ),
        "moe_route": _op_entry("moe_route", epilogues=list(MOE_EPILOGUES)),
        "lm_head_screen": _op_entry("lm_head_screen", quants=list(LM_HEAD_QUANTS)),
        "trellis_dp": _op_entry("trellis_dp", epilogues=list(TRELLIS_DP_EPILOGUES)),
        "repack": _op_entry("repack", quants=list(REPACK_MODES), prefix_knobs=["--quant " + "|".join(REPACK_MODES)]),
        "rung_isa": _op_entry("rung_isa", quants=list(RUNG_ISA_MODES)),
        "attn_prefill": _op_entry("attn_prefill", quants=list(ATTN_PREFILL_MODES), prefix_knobs=["--quant " + "|".join(ATTN_PREFILL_MODES)]),
        "attn_verify": _op_entry("attn_verify", quants=list(ATTN_VERIFY_MODES), prefix_knobs=["--quant " + "|".join(ATTN_VERIFY_MODES)]),
        "gdn_ssm": _op_entry("gdn_ssm", quants=list(GDN_SSM_MODES)),
        "moe_gemm": _op_entry("moe_gemm", quants=list(MOE_GEMM_MODES)),
        "train_bwd": _op_entry("train_bwd", quants=list(TRAIN_BWD_MODES), prefix_knobs=["--quant " + "|".join(TRAIN_BWD_MODES)]),
        "train_opt": _op_entry("train_opt", quants=list(TRAIN_OPT_MODES), prefix_knobs=["--quant " + "|".join(TRAIN_OPT_MODES)]),
        "sublayer_l2": _op_entry("sublayer_l2", quants=list(SUBLAYER_L2_MODES), prefix_knobs=["--quant " + "|".join(SUBLAYER_L2_MODES)]),
        "embed": _op_entry("embed", quants=list(EMBED_MODES), io_dtypes=list(_QC_CFG["io_dtypes"]), prefix_knobs=["--quant " + "|".join(EMBED_MODES)]),
        "sample": _op_entry("sample", quants=list(SAMPLE_MODES), prefix_knobs=["--quant " + "|".join(SAMPLE_MODES)]),
        "spec_ctrl": _op_entry("spec_ctrl", quants=list(SPEC_CTRL_MODES), prefix_knobs=["--quant " + "|".join(SPEC_CTRL_MODES)]),
        "vision": _op_entry("vision", quants=list(VISION_MODES), prefix_knobs=["--quant " + "|".join(VISION_MODES)]),
        "collective": _op_entry("collective", quants=list(COLLECTIVE_MODES), prefix_knobs=["--quant " + "|".join(COLLECTIVE_MODES)]),
    }
    if op_filter:
        of = op_filter.strip().lower()
        if of not in ops:
            raise ValueError(f"Unsupported `--op` `{op_filter}` for `--catalog` (supported: {', '.join(SUPPORTED_OPS)}).")
        ops = {of: ops[of]}
    return {
        "kind": "codegen_catalog",
        "ops": ops,
        "codec_registry": build_codec_catalog_summary(),
        "engine_kernel_contract": build_engine_contract_summary(),
        "rungs": {r: describe_rung_from_headers(r, fallback_table=_SM_HW_CAPS) for r in SUPPORTED_RUNGS},
        "wave_balancing_knobs": list(_CAT_META["wave_balancing_knobs"]),
        "kb_optimizations_built_in": list(_CAT_META["kb_optimizations_built_in"]),
    }
