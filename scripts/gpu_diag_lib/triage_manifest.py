"""Sealed triage manifest builder and disposition response scaffolder."""
from __future__ import annotations

from .triage_manifest_parts.builder import build_manifest, scaffold_response
from .triage_manifest_parts.nsys_and_ncu import _base_kname_only, _norm_tpl_name, _strip_outer_ns

__all__ = [
    "_base_kname_only",
    "_norm_tpl_name",
    "_strip_outer_ns",
    "build_manifest",
    "scaffold_response",
]
