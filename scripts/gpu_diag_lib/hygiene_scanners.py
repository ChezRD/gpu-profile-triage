"""Static CUDA hygiene scanners: SYNC-01..07, dead helpers, TU zoo, naming, pragmas, and anti-stub guards."""
from __future__ import annotations

from .hygiene_scanners_parts.contracts_and_naming import (
    _RELEASE_FENCE_RE,
    _SILENT_DIM_TRUNC_RE,
    _SINGLE_CTA_IF_RE,
    _ZERO_STUB_PTR_RE,
    _extract_comment_spans,
    _is_harness_path,
    _kernel_op_subfamily,
    _scan_compiler_pragma_opportunities,
    _scan_dead_helpers,
    _scan_naming_recommendations,
    _scan_stub_and_deadlock_defects,
    _scan_tu_zoo_and_contracts,
)
from .hygiene_scanners_parts.cross_ctx_hazards import _scan_cross_ctx_hazards
from .hygiene_scanners_parts.sync_hazards import (
    _DEAD_HELPER_OK_RE,
    _DISTINCT_ROLE_RE,
    _IDENT_RE,
    _INCLUDE_RE,
    _PTX_SYNC_INSN_RE,
    _scan_sync_hazards,
)

__all__ = [
    "_DEAD_HELPER_OK_RE",
    "_DISTINCT_ROLE_RE",
    "_IDENT_RE",
    "_INCLUDE_RE",
    "_PTX_SYNC_INSN_RE",
    "_RELEASE_FENCE_RE",
    "_SILENT_DIM_TRUNC_RE",
    "_SINGLE_CTA_IF_RE",
    "_ZERO_STUB_PTR_RE",
    "_extract_comment_spans",
    "_is_harness_path",
    "_kernel_op_subfamily",
    "_scan_compiler_pragma_opportunities",
    "_scan_cross_ctx_hazards",
    "_scan_dead_helpers",
    "_scan_naming_recommendations",
    "_scan_stub_and_deadlock_defects",
    "_scan_sync_hazards",
    "_scan_tu_zoo_and_contracts",
]
