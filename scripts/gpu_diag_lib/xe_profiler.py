"""Intel Arc / Xe GPU profiling, tracing, hotspots, clock locking, and canonical schema adapters (facade)."""
from __future__ import annotations

from .xe_profiler_parts.parsers import (
    _parse_unitrace_chrome_json,
    _parse_unitrace_kernel_props,
    _parse_unitrace_metric_query,
    _parse_vtune_csv,
    _to_float,
    _vtune_rows_to_kernels,
)
from .xe_profiler_parts.runners import (
    _single_xe_trace_run,
    xe_hotspots,
    xe_trace,
)
from .xe_profiler_parts.samplers import (
    _parse_intel_gpu_top_stream,
    _sample_proc_and_mem,
    _sample_xe_throttle,
    _sample_xpu_smi,
    _summarize_igt_samples,
)
from .xe_profiler_parts.sysfs_env import (
    _XE_DEV_SPECS,
    _XE_TOOL_SEARCH_DIRS,
    _detect_intel_card,
    _find_intel_bin,
    _get_card_clocks,
    _get_engine_watchdog,
    _get_throttle_reasons,
    _gt0_dir,
    _intel_gpu_meta,
    _read_int,
    _read_str,
    _resolve_pcie_links,
    locked_xe_clocks,
    xe_env_check,
)

__all__ = [
    "_XE_DEV_SPECS",
    "_XE_TOOL_SEARCH_DIRS",
    "_detect_intel_card",
    "_find_intel_bin",
    "_get_card_clocks",
    "_get_engine_watchdog",
    "_get_throttle_reasons",
    "_gt0_dir",
    "_intel_gpu_meta",
    "_parse_intel_gpu_top_stream",
    "_parse_unitrace_chrome_json",
    "_parse_unitrace_kernel_props",
    "_parse_unitrace_metric_query",
    "_parse_vtune_csv",
    "_read_int",
    "_read_str",
    "_resolve_pcie_links",
    "_sample_proc_and_mem",
    "_sample_xe_throttle",
    "_sample_xpu_smi",
    "_single_xe_trace_run",
    "_summarize_igt_samples",
    "_to_float",
    "_vtune_rows_to_kernels",
    "locked_xe_clocks",
    "xe_env_check",
    "xe_hotspots",
    "xe_trace",
]
