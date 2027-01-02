"""Shared regex patterns, ratchet ceilings, and contract lists for `codegen-lint`."""
from __future__ import annotations

import re

from ..config_loader import (
    load_domains_and_naming_cfg,
    load_profiles_and_perf_cfg,
)

_DN_CFG = load_domains_and_naming_cfg()
_PROF_CFG = load_profiles_and_perf_cfg()

_PLAN_ID_FILENAME_RE = re.compile(
    r"(?:^|_)(?:t\d+_\d+|plan\d+|task\d+[a-z]?|\x62ug_?p\d+(?:_\d+)?|\x6dat_\d+|\x73tep\d{2,}|sprint\d+|ticket\d+)(?:_|$)",
    re.IGNORECASE,
)
_PLAN_ID_CONTENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\x54\d+\.\d+(?![A-Za-z0-9_])"
    r"|(?:^|[^A-Za-z0-9_])t\d+_\d+(?=$|[^A-Za-z0-9_])"
    r"|(?<=_)t\d+_\d+(?=_|\b)"
    r"|\b\x42UG-P\d+-\d+\b"
    r"|\b\x4dAT-\d+\b"
    r"|\b\x53TEP\d{2,}\b"
    r"|\xa7\s*\d+"
)
_SILENT_DIM_NOOP_RE = re.compile(
    r"^\s*if\s*\(\s*head_dim\s*<=\s*0\s*\|\|\s*head_dim\s*>\s*\d+\s*\)\s*(?:\{\s*return\s*;\s*\}|return\s*;)"
)
_RAW_NVCC_ARCH_RE = re.compile(r'["\']-arch=')
_PLAN_ID_TEST_NAME_RE = re.compile(
    r"(?:^|_)(?:t1[78](?:_\d+)?|r19(?:_\d+)?|g[1-9]|h[1-6]|p[0-7](?:_\d+)?|mat\d|ncu\d|kb\d)(?:_|$)",
    re.IGNORECASE,
)

_REQUIRED_RUNTIME_CONTRACT_HELPERS: tuple[tuple[str, str], ...] = (
    # Core CLI & orchestration pipeline
    ("codegen_tool.py", "run_codegen"),
    ("codegen_batch.py", "run_codegen_batch"),
    ("codegen_bundle.py", "plan_fusion_bundle"),
    ("codegen_multirung.py", "emit_multirung_bundle"),
    ("codegen_bundle_gate.py", "verify_bundle"),
    ("codegen_bundle_gate.py", "compute_abi_sha256"),
    ("codegen_autotune.py", "autotune_bundle"),
    ("codegen_bench.py", "render_bench_harness"),
    ("codegen_policy.py", "synthesize_policies"),
    ("codegen_policy_parts/catalog.py", "build_codegen_catalog"),
    # Policy validation, wave planning, register budgets, roofline & geometry
    ("codegen_policy_parts/synth_validate.py", "validate_policy_request"),
    ("codegen_policy_parts/synth_wave.py", "score_and_plan_wave"),
    ("codegen_policy_parts/reg_budget.py", "exact_max_regs_for_launch_bounds"),
    ("codegen_policy_parts/reg_budget.py", "snap_reg_cap_universal"),
    ("codegen_policy_parts/constants.py", "compute_paged_4k_geometry"),
    ("codegen_policy_parts/constants.py", "shannon_gaussian_sqnr_db"),
    ("codegen_policy_parts/helpers.py", "validate_canonical_kernel_name"),
    ("config_loader.py", "validate_skill_configs"),
    ("codegen_wave.py", "resolve_device_geometry"),
    ("codegen_wave.py", "resolve_rung_and_sm"),
    ("codegen_wave.py", "plan_cublaslt_fp8_layout"),
    # Regime basis, offline 4-layer selector & rung capability inheritance
    ("codegen_regime_basis.py", "score_offline_candidate"),
    ("codegen_regime_basis.py", "select_regime_candidates"),
    ("codegen_regime_basis.py", "select_cold_variant"),
    ("codegen_regime_basis.py", "can_rung_inherit_variant"),
    ("codegen_regime_basis.py", "compute_table_sha256"),
    ("codegen_regime_basis.py", "compute_config_sha256"),
    # KV / codec registry & autonomous VRAM ring ABI
    ("codegen_codec_registry.py", "classify_kv_layer"),
    ("codegen_codec_registry.py", "validate_kv_producer_math"),
    ("codegen_codec_registry.py", "build_role_codec_contracts"),
    ("codegen_codec_registry.py", "render_cg_ring_abi_h"),
    # C11 FFI bundle launcher & full-cycle runtime / pipeline / optional bindings
    ("codegen_bundle_api.py", "render_cg_bundle_api_h"),
    ("codegen_bundle_api.py", "render_cg_launcher_cu"),
    ("codegen_runtime_api.py", "render_cg_runtime_loader_h"),
    ("codegen_runtime_api.py", "render_cg_runtime_loader_c"),
    ("codegen_pipeline_api.py", "render_cg_pipeline_api_h"),
    ("codegen_pipeline_api.py", "render_cg_pipeline_exec_c"),
    ("codegen_py_demo.py", "emit_py_demo"),
    ("codegen_offline_roofline.py", "analyze_cubin_hot_loop"),
    ("codegen_offline_roofline.py", "check_offline_roofline_floor"),
    ("codegen_hw_calibrate.py", "measure_or_load_hw_ceilings"),
    ("codegen_perf_gate.py", "run_codegen_perf_gate"),
    ("codegen_perf_ledger.py", "save_perf_baseline"),
    ("codegen_perf_ledger.py", "compare_perf_baseline"),
)

_REQUIRED_ISA_TAG_PROBES: tuple[tuple[str, str, int, str, str], ...] = tuple(
    (str(p[0]), str(p[1]), int(p[2]), str(p[3]), str(p[4]))
    for p in _PROF_CFG["self_gates"]["required_isa_tag_probes"]
)

_REQUIRED_MULTIRUNG_CLI_FLAGS: tuple[str, ...] = tuple(
    str(f) for f in _PROF_CFG["self_gates"]["required_multirung_cli_flags"]
)

_LEGACY_INLINE_ALLOW: frozenset[str] = frozenset()

# Strict zero-clone ceiling across templates/{cuda,runtime,bench}/ (jscpd >=6L/50tok).
_MAX_TEMPLATE_CLONES = 0

# Naming canonicalization ratchets (0 allowed in isolated/new skills; burned down to 0 on live skill).
_MAX_BENCH_AUTO_DUMP_FILES = 0
_MAX_WRAPPER_NUMERIC_SECTIONS = 0
_MAX_WRAPPER_POS_PLACEHOLDERS = 0
_MAX_CUDA_HYBRID_STRUCTS = 0
_MAX_CUDA_POL_ABBREV = 0
_MAX_TEST_WORKFLOW_NAMES = 0
_MAX_TEST_RAW_ARCH_FLAGS = 0
_MAX_FAIAL_ARCH_PTX_SKIPS = 4
_TEMPLATE_SUPPRESS_OR_STUB_RE = re.compile(
    r"#\s*pragma\s+(?:nv_)?diag_suppress\b"
    r"|^\s*#\s*if\s+0\b"
    r"|\b(?:NAMING_SCHEME_OK|DEAD_HELPER_OK|LAUNCH_MAGIC_OK|COMPILER_NAME_OK)\b"
    r"|\b(?:TODO|FIXME|HACK|WORKAROUND|BYPASS)\b"
    r"|\b(?:timer|dummy|placeholder)\s+stub\b",
    re.IGNORECASE | re.MULTILINE,
)
_WORKFLOW_FILENAME_RE = re.compile(
    r"(?:^|_)(?:" + "|".join(_DN_CFG["naming"]["workflow_filename_tokens"]) + r")(?:_|$)",
    re.IGNORECASE,
)
_WRAPPER_NUMERIC_SEC_RE = re.compile(r"@tmpl:begin\s+(w(?:core|gemm|ops)_\d+)\b")
_WRAPPER_POS_PLACEHOLDER_RE = re.compile(r"@@P\d+@@")
_CUDA_HYBRID_STRUCT_RE = re.compile(r"^\s*(?:struct|class)\s+([A-Z][A-Za-z0-9]*_[a-z0-9_]+)\b", re.MULTILINE)
_CUDA_POL_ABBREV_RE = re.compile(r"\b(?:typename|class)\s+Pol\b")
_TEST_WORKFLOW_NAME_RE = re.compile(
    r"(?:^|_)(?:" + "|".join(_DN_CFG["naming"]["test_workflow_tokens"]) + r")(?:_|$)",
    re.IGNORECASE,
)

_CODE_BLOB_TOKENS = (
    "#include",
    "__global__",
    'extern "C"',
    "int32_t",
    "uint32_t",
    "ctypes.Structure",
    "cudaLaunchKernel",
    "cuLaunchKernel",
    "CUmodule",
    "typedef struct",
    "def main(",
)

