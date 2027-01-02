"""Static CUDA CTA barrier-divergence & ITS warp-uniformity analyzer via Clang LLVM SSA IR."""
from __future__ import annotations

from .sync_tool_parts.analyzer import _detect_cuda_path, analyze_llvm_ir_sync, run_sync_check
from .sync_tool_parts.cfg_uniformity import (
    _build_warp_uniform_sets,
    _compute_divergent_regions,
    _compute_postdom_and_ipdom,
    _is_branch_warp_uniform,
    _propagate_divergence,
)
from .sync_tool_parts.ir_parse import (
    _CTA_BARRIER_IR_RE,
    _NAMED_BAR_SOURCE_RE,
    _classify_warp_collective,
    _demangle_list,
    _extract_lane_guard_mask,
    _extract_named_barrier_info,
    _parse_i32_lit,
    _parse_ir_call_args,
    _parse_ir_debug_locs,
)

__all__ = [
    "_CTA_BARRIER_IR_RE",
    "_NAMED_BAR_SOURCE_RE",
    "_build_warp_uniform_sets",
    "_classify_warp_collective",
    "_compute_divergent_regions",
    "_compute_postdom_and_ipdom",
    "_demangle_list",
    "_detect_cuda_path",
    "_extract_lane_guard_mask",
    "_extract_named_barrier_info",
    "_is_branch_warp_uniform",
    "_parse_i32_lit",
    "_parse_ir_call_args",
    "_parse_ir_debug_locs",
    "_propagate_divergence",
    "analyze_llvm_ir_sync",
    "run_sync_check",
]
