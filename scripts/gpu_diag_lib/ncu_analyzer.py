"""NCU (.ncu-rep / .ncu-repz / .csv) ingestion, bottleneck classification, capture, and SASS stalls."""
from __future__ import annotations

from .common import find_nvidia_bin, run_cmd
from .ncu_analyzer_parts.capture_and_sass import (
    _build_ncu_kernel_regex,
    _parse_sass_sh_exc_split_csv,
    analyze_ncu,
    analyze_sass_stalls,
    capture_ncu,
)
from .ncu_analyzer_parts.classifier import _classify_ncu_kernel, _derive_ncu_warp_stalls
from .ncu_analyzer_parts.csv_ingest import (
    _describe_empty_ncu_csv,
    _duration_to_us,
    _expand_ncu_inputs,
    _import_ncu_rep_csvs,
    _ingest_ncu_rows,
    _pick_metric,
    _read_ncu_csv_text,
    _run_ncu_import_csv,
    _scale_ncu_sector_metric,
)

__all__ = [
    "_build_ncu_kernel_regex",
    "_classify_ncu_kernel",
    "_derive_ncu_warp_stalls",
    "_describe_empty_ncu_csv",
    "_duration_to_us",
    "_expand_ncu_inputs",
    "_import_ncu_rep_csvs",
    "_ingest_ncu_rows",
    "_parse_sass_sh_exc_split_csv",
    "_pick_metric",
    "_read_ncu_csv_text",
    "_run_ncu_import_csv",
    "_scale_ncu_sector_metric",
    "analyze_ncu",
    "analyze_sass_stalls",
    "capture_ncu",
    "find_nvidia_bin",
    "run_cmd",
]
