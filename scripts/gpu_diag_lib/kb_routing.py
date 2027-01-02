"""Deterministic diagnosis-to-KB recipe routing powered by declarative recipe triggers & checklists."""
from __future__ import annotations

from .kb_routing_parts.infer_targets import classify_kernel_op, infer_finding_targets
from .kb_routing_parts.recommend import (
    PYTORCH_ONLY_RE,
    _blob_tokens,
    _collect_op_checklists,
    _compile_trigger_re,
    _declarative_trigger_bonus,
    build_hot_op_checklists,
    recommend_for_finding,
)
from .kb_routing_parts.signals import (
    _BOTTLENECK_GROUPS,
    BOTTLENECK_ALIASES,
    SIGNAL_KB_PAIRS,
    expand_bottlenecks,
    surface_kb_pairs_for_signals,
)

__all__ = [
    "BOTTLENECK_ALIASES",
    "PYTORCH_ONLY_RE",
    "SIGNAL_KB_PAIRS",
    "_BOTTLENECK_GROUPS",
    "_blob_tokens",
    "_collect_op_checklists",
    "_compile_trigger_re",
    "_declarative_trigger_bonus",
    "build_hot_op_checklists",
    "classify_kernel_op",
    "expand_bottlenecks",
    "infer_finding_targets",
    "recommend_for_finding",
    "surface_kb_pairs_for_signals",
]
