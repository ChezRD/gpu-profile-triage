"""Faial AST constexpr folding, template wrappers, warp shims, and error/type helpers."""
from __future__ import annotations

from typing import Any

from .faial_ast_parts.const_fold import _fold_constexpr_and_pure_calls
from .faial_ast_parts.prune_and_meta import _prune_and_collect_meta
from .faial_ast_parts.types_and_shims import (
    _CAT_JSON_SHIM_SH,
    _FAIAL_COST_UNDEF_VAR_RE,
    _FAIAL_COST_UNKNOWN_CALL_RE,
    _FAIAL_COST_UNKNOWN_READ_RE,
    _FAIAL_FATAL_RE,
    _FAIAL_QF_BV_NOTE_RE,
    _FAIAL_WARN_RE,
    _INT_OR_BOOL_TYPE_RE,
    _LAUNCH_BOUNDS_RE,
    _TYPE_ELEM_BYTES_MAP,
    _WARP_SHIMS_CUH,
    _build_template_wrapper,
    _c_div,
    _c_rem,
    _extract_arch_num,
    _is_int_or_bool_type,
    _parse_block_dim_threads,
    _summarize_faial_error,
    _type_elem_bytes,
)


def fold_cu_to_json_ast(
    ast: dict[str, Any],
    *,
    fold_constexpr: bool = True,
    kernel_filter: str = "",
    target_file: str = "",
    include_header_kernels: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold non-std:: integer/bool constexpr DeclRefExprs into literals and optionally prune non-matching __global__ kernels."""
    ast, eval_fn, pass1_stats = _fold_constexpr_and_pure_calls(ast, fold_constexpr=fold_constexpr)
    return _prune_and_collect_meta(
        ast,
        eval_fn,
        pass1_stats,
        kernel_filter=kernel_filter,
        target_file=target_file,
        include_header_kernels=include_header_kernels,
    )


__all__ = [
    "_CAT_JSON_SHIM_SH",
    "_FAIAL_COST_UNDEF_VAR_RE",
    "_FAIAL_COST_UNKNOWN_CALL_RE",
    "_FAIAL_COST_UNKNOWN_READ_RE",
    "_FAIAL_FATAL_RE",
    "_FAIAL_QF_BV_NOTE_RE",
    "_FAIAL_WARN_RE",
    "_INT_OR_BOOL_TYPE_RE",
    "_LAUNCH_BOUNDS_RE",
    "_TYPE_ELEM_BYTES_MAP",
    "_WARP_SHIMS_CUH",
    "_build_template_wrapper",
    "_c_div",
    "_c_rem",
    "_extract_arch_num",
    "_is_int_or_bool_type",
    "_parse_block_dim_threads",
    "_summarize_faial_error",
    "_type_elem_bytes",
    "fold_cu_to_json_ast",
]
