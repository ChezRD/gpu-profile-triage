"""Shared imports and synthetic variant builders for `test_codegen_bundle_gate.py` mixins."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import (  # noqa: E402
    compute_abi_sha256,
    extract_global_c_abi,
    verify_bundle,
)
from gpu_diag_lib.codegen_codec_registry import (  # noqa: E402
    BUNDLE_PROFILE_REQUIREMENTS,
    ENGINE_KERNEL_CONTRACT,
    KV_CODEC_ORDER,
    KV_CODEC_REGISTRY,
    classify_kv_layer,
    classify_weight_hadamard,
    resolve_quant_alias,
    validate_kv_producer_math,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import build_codegen_catalog, synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_policy_parts.constants import compute_paged_4k_geometry  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import (  # noqa: E402
    BUNDLE_SCHEMA_VERSION,
    RUNG_CAPABILITY_DAG,
    can_rung_inherit_variant,
    compute_config_sha256,
    compute_table_sha256,
    isa_features_to_mask,
    score_offline_candidate,
    select_cold_variant,
    select_regime_candidates,
)


def _make_variant(
    *,
    symbol: str,
    bm: int = 128,
    bn: int = 64,
    bk: int = 64,
    split_k: int = 1,
    threads: int = 256,
    min_blocks: int = 2,
    smem: int = 32768,
    min_m: int = 65,
    max_m: int = 256,
    isa_feats: list[str] | None = None,
) -> dict[str, Any]:
    feats = list(isa_feats or ["imma_s8", "cp_async"])
    return {
        "symbol": symbol,
        "tile": {"bm": bm, "bn": bn, "bk": bk, "stages": 2, "group_m": 8, "split_k": split_k},
        "launch": {
            "threads_per_cta": threads,
            "min_blocks_per_sm": min_blocks,
            "max_regs": 128,
            "static_smem_bytes": smem,
            "dyn_smem_bytes": 0,
        },
        "regime_bounds": {"min_m": min_m, "max_m": max_m},
        "required_isa_features": feats,
        "required_isa_mask": isa_features_to_mask(feats),
    }


def _rehash_variant(v: dict[str, Any]) -> None:
    v["config_sha256"] = compute_config_sha256(v)

__all__ = [
    "BUNDLE_PROFILE_REQUIREMENTS",
    "BUNDLE_SCHEMA_VERSION",
    "ENGINE_KERNEL_CONTRACT",
    "GPU_DIAG",
    "KV_CODEC_ORDER",
    "KV_CODEC_REGISTRY",
    "RUNG_CAPABILITY_DAG",
    "SCRIPTS_DIR",
    "SKILL_DIR",
    "_make_variant",
    "_rehash_variant",
    "build_codegen_catalog",
    "can_rung_inherit_variant",
    "classify_kv_layer",
    "classify_weight_hadamard",
    "compute_abi_sha256",
    "compute_config_sha256",
    "compute_paged_4k_geometry",
    "compute_table_sha256",
    "emit_multirung_bundle",
    "extract_global_c_abi",
    "isa_features_to_mask",
    "resolve_quant_alias",
    "score_offline_candidate",
    "select_cold_variant",
    "select_regime_candidates",
    "synthesize_policies",
    "validate_kv_producer_math",
    "verify_bundle",
]
