"""Model-capability multi-level fusion orchestrator (`--fusion-level L0|L1|L2`, `--model-traits`, `--emit-bundle`)."""
from __future__ import annotations

from typing import Any

from .codegen_bundle_graph import _base_compatible
from .codegen_bundle_parts.emitter import build_pipeline_graph, emit_fusion_bundle
from .codegen_bundle_parts.planner import plan_fusion_bundle as _plan_fusion_bundle_impl
from .codegen_bundle_parts.traits_and_codecs import (
    DEFAULT_MODEL_TRAITS,
    FUSION_LEVELS,
    MODEL_TRAIT_SCHEMA,
    _append_role_group,
    _check_codec_sm_support,
    _codec_norm_role,
    _tag_codec_spec,
    infer_role_layouts,
    parse_model_traits,
    parse_weight_quants,
)


def plan_fusion_bundle(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _plan_fusion_bundle_impl(*args, **kwargs)


__all__ = [
    "DEFAULT_MODEL_TRAITS",
    "FUSION_LEVELS",
    "MODEL_TRAIT_SCHEMA",
    "_append_role_group",
    "_base_compatible",
    "_check_codec_sm_support",
    "_codec_norm_role",
    "_tag_codec_spec",
    "build_pipeline_graph",
    "emit_fusion_bundle",
    "infer_role_layouts",
    "parse_model_traits",
    "parse_weight_quants",
    "plan_fusion_bundle",
]
