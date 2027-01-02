"""Zero-boilerplate `bundle-autotune` bridge with mirrored AB..F/F..BA rounds and `table_sha256` caching."""
from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .codegen_autotune_parts.args_and_grid import (
    _append_dev_ptr_init,
    _is_index_or_ctrl_ptr,
    _non_gemm_grid,
    _reduce_grid,
    _scalar_arg_expr,
)
from .codegen_autotune_parts.regime_and_sanity import (
    REGIME_SWEEP_M_VALUES,
    _allows_wildcard_entry,
    _check_buf_spec,
    _check_gpu_clocks_locked,
    _detect_host_sm_num,
    _is_mutable_float_ptr,
    _resolve_sm_count,
    _sanity_buf_kind,
    _select_target_rung,
    _variant_regime_sig,
    bucket_shape_key,
    build_mirrored_schedule,
    dedup_orthogonal_variants,
    m_regime_bucket,
)
from .codegen_autotune_parts.runner import (
    _load_cache,
    _measure_role_variants_gpu,
    _merge_and_save_cache_locked,
    _save_cache_atomic,
)
from .codegen_autotune_parts.runner import autotune_bundle as _autotune_bundle_impl
from .cuda_caps import probe_live_cuda_device
from .docker_tool import resolve_dynamic_cpu_budget


def autotune_bundle(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _autotune_bundle_impl(*args, **kwargs)


__all__ = [
    "REGIME_SWEEP_M_VALUES",
    "ThreadPoolExecutor",
    "_allows_wildcard_entry",
    "_append_dev_ptr_init",
    "_check_buf_spec",
    "_check_gpu_clocks_locked",
    "_detect_host_sm_num",
    "_is_index_or_ctrl_ptr",
    "_is_mutable_float_ptr",
    "_load_cache",
    "_measure_role_variants_gpu",
    "_merge_and_save_cache_locked",
    "_non_gemm_grid",
    "_reduce_grid",
    "_resolve_sm_count",
    "_sanity_buf_kind",
    "_save_cache_atomic",
    "_scalar_arg_expr",
    "_select_target_rung",
    "_variant_regime_sig",
    "autotune_bundle",
    "bucket_shape_key",
    "build_mirrored_schedule",
    "dedup_orthogonal_variants",
    "m_regime_bucket",
    "probe_live_cuda_device",
    "resolve_dynamic_cpu_budget",
    "shutil",
    "subprocess",
]
