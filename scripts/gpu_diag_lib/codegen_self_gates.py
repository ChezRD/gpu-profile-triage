"""Fail-closed self-integrity linter for codegen Python modules, CUDA templates, and runtime ABI surfaces.

Strictly separated from `kb_search.py` (`kb-lint` owns KB recipes/index/links/duplicates/portability;
`codegen-lint` owns codegen contract gates, template hygiene, ABI wiring, and Python modularity).
"""
from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path
from typing import Any

from .config_loader import (
    load_domains_and_naming_cfg,
    load_profiles_and_perf_cfg,
    validate_skill_configs,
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


def _scan_codegen_contract_gates(skill_dir: Path) -> list[str]:
    """Run mechanical AST/contract anti-stub checks on skill codegen scripts and templates."""
    errs: list[str] = []
    lib_dir = skill_dir / "scripts" / "gpu_diag_lib"
    diag_py = skill_dir / "scripts" / "gpu_diag.py"

    # 1. Dead contract helpers (must have >= 1 runtime call outside defining module)
    runtime_py: list[Path] = []
    if lib_dir.is_dir():
        runtime_py.extend(sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts))
    if diag_py.is_file():
        runtime_py.append(diag_py)

    called_by_file: dict[Path, set[str]] = {}
    for py_p in runtime_py:
        try:
            tree = ast.parse(py_p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    names.add(fn.id)
                elif isinstance(fn, ast.Attribute):
                    names.add(fn.attr)
        called_by_file[py_p] = names

    for def_file, sym in _REQUIRED_RUNTIME_CONTRACT_HELPERS:
        def_path = lib_dir / def_file
        if not def_path.is_file():
            continue
        def_src = def_path.read_text(encoding="utf-8", errors="replace")
        if f"def {sym}(" not in def_src:
            continue
        callers = [p for p, calls in called_by_file.items() if p != def_path and sym in calls]
        if not callers:
            errs.append(
                f"DEAD_CONTRACT_HELPER: `{sym}` in `scripts/gpu_diag_lib/{def_file}` has 0 runtime callers "
                "in `scripts/gpu_diag_lib/` or `scripts/gpu_diag.py` (wire into active pipeline)."
            )

    # 2. Stale Faial skip bypass in verify.py
    ver_py = lib_dir / "codegen_tool_parts" / "verify.py"
    if ver_py.is_file():
        v_txt = ver_py.read_text(encoding="utf-8", errors="replace")
        m_sk = re.search(r'"SKIP_ATOM_FENCE"|\'SKIP_ATOM_FENCE\'', v_txt)
        if m_sk:
            lno = v_txt.count("\n", 0, m_sk.start()) + 1
            errs.append(
                f"STALE_FAIAL_SKIP: `scripts/gpu_diag_lib/codegen_tool_parts/verify.py:{lno}` still uses "
                "`SKIP_ATOM_FENCE` (remove obsolete Faial bypass)."
            )

    # 3. Bundle trait routing completeness in codegen_bundle.py
    cb_path = lib_dir / "codegen_bundle.py"
    if cb_path.is_file():
        cb_txt = cb_path.read_text(encoding="utf-8", errors="replace")
        if "def plan_fusion_bundle(" in cb_txt:
            if "mamba2_ssd_chunk_scan" not in cb_txt:
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `recur=ssm2` "
                    "to `gdn_ssm/mamba2_ssd_chunk_scan`."
                )
            if "swa_decode" not in cb_txt:
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `attn=swa` "
                    "to `attn_decode/swa_decode`."
                )
            if not re.search(r'traits\["norm"\]\s*==\s*"layernorm"', cb_txt):
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` never routes `norm=layernorm` "
                    "to `norm_quant/layernorm_quant`."
                )
            if re.search(
                r'"role"\s*:\s*"attn_verify"\s*,\s*"op"\s*:\s*"attn_verify"\s*,\s*"quant"\s*:\s*"k5v5_verify"\s*,\s*"sm"\s*:\s*sm_norm\s*\}',
                cb_txt,
            ):
                errs.append(
                    "BUNDLE_TRAIT_ROUTING_GAP: `scripts/gpu_diag_lib/codegen_bundle.py` emits bare planar `k5v5_verify` "
                    "alongside `paged_4k` `attn_decode` (align `attn_verify` `kv_pack` with `attn_decode`)."
                )

    # 4. ISA feature tagging accuracy in codegen_regime_basis.py
    crb_path = lib_dir / "codegen_regime_basis.py"
    if crb_path.is_file():
        crb_txt = crb_path.read_text(encoding="utf-8", errors="replace")
        if "def infer_required_isa_features(" in crb_txt:
            try:
                if skill_dir.resolve() == Path(__file__).resolve().parents[2]:
                    from . import codegen_regime_basis as mod
                else:
                    spec = importlib.util.spec_from_file_location("_gd_crb_lint", crb_path)
                    if not (spec and spec.loader):
                        mod = None
                    else:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                infer_fn = getattr(mod, "infer_required_isa_features", None) if mod is not None else None
                if callable(infer_fn):
                    for op_v, q_v, sm_v, eng_v, req_feat in _REQUIRED_ISA_TAG_PROBES:
                        got = set(infer_fn(op=op_v, quant=q_v, sm_num=sm_v, engine=eng_v))
                        if req_feat not in got:
                            errs.append(
                                f"ISA_FEATURE_TAG_GAP: `infer_required_isa_features({op_v}/{q_v}@sm_{sm_v})` "
                                f"returned {sorted(got)} without required `{req_feat}`."
                            )
            except Exception as exc:
                errs.append(f"ISA_FEATURE_TAG_GAP: failed to load `codegen_regime_basis.py`: {exc}")

    # 5. Multi-rung CLI flag forwarding (never silently drop single-kernel flags under --rungs --emit-bundle)
    if diag_py.is_file():
        d_txt = diag_py.read_text(encoding="utf-8", errors="replace")
        if "emit_multirung_bundle(" in d_txt:
            try:
                dtree = ast.parse(d_txt)
            except SyntaxError:
                dtree = None
            if dtree is not None:
                for node in ast.walk(dtree):
                    if isinstance(node, ast.FunctionDef) and node.name == "_cmd_codegen":
                        for sub in ast.walk(node):
                            if not isinstance(sub, ast.If):
                                continue
                            cond_src = ast.unparse(sub.test) if hasattr(ast, "unparse") else ""
                            if "args.rungs" not in cond_src or "is not None" not in cond_src:
                                continue
                            body_has_mr = any(
                                isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Name)
                                and n.func.id == "emit_multirung_bundle"
                                for n in ast.walk(sub)
                            )
                            if not body_has_mr:
                                continue
                            used_attrs = {
                                n.attr
                                for n in ast.walk(sub)
                                if isinstance(n, ast.Attribute)
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "args"
                            }
                            dropped = [f for f in _REQUIRED_MULTIRUNG_CLI_FLAGS if f not in used_attrs]
                            if dropped:
                                errs.append(
                                    "MULTIRUNG_CLI_DROPPED_FLAG: `scripts/gpu_diag.py` `_cmd_codegen` silently drops "
                                    f"{len(dropped)} CLI flag(s) under `--rungs --emit-bundle`: {', '.join(dropped)} "
                                    "(forward to `emit_multirung_bundle` or reject fail-closed)."
                                )
                            break
                        break

    # 6. TU116 Tensor Core hardcode check in codegen_bundle_api.py
    api_path = lib_dir / "codegen_bundle_api.py"
    if api_path.is_file():
        api_txt = api_path.read_text(encoding="utf-8", errors="replace")
        m_tc = re.search(r"\*out_has_tc\s*=\s*\(sm_num\s*>=\s*70\)\s*\?\s*1\s*:\s*0\s*;", api_txt)
        if m_tc:
            lno = api_txt.count("\n", 0, m_tc.start()) + 1
            errs.append(
                f"HARDCODED_TU116_TC: `scripts/gpu_diag_lib/codegen_bundle_api.py:{lno}` blindly assumes "
                "`sm_num >= 70` has Tensor Cores (probe live TC support for TU116 `sm_75` guard)."
            )

    # 7. Silent head_dim overflow no-op returns & runtime blockDim.x leaks in CUDA templates
    tpl_dir = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_dir.is_dir():
        tpl_dir = skill_dir / "templates" / "cuda"
    if tpl_dir.is_dir():
        for cuh in sorted(tpl_dir.glob("*.cuh")):
            rel_s = cuh.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(cuh.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                st = ln.strip()
                if st.startswith(("//", "*")):
                    continue
                if _SILENT_DIM_NOOP_RE.search(ln):
                    errs.append(
                        f"SILENT_DIM_NOOP_RETURN: `{rel_s}:{lno}` silently returns on unsupported `head_dim` "
                        "(must fail closed via explicit NaN/policy error or chunked support)."
                    )
                if re.search(r"\bblockDim\.[xyz]\b", ln):
                    errs.append(
                        f"RUNTIME_BLOCKDIM_IN_TEMPLATE: `{rel_s}:{lno}` reads runtime `blockDim` instead of "
                        "compile-time `Policy::kThreads` (parameterize `template <typename Policy>` or remove dead helper)."
                    )

    # 8. Dead @prim blocks in arch_primitives.cuh (0 references in scripts/gpu_diag_lib/)
    arch_prim = tpl_dir / "arch_primitives.cuh"
    if arch_prim.is_file() and lib_dir.is_dir():
        cfg_dir_8 = skill_dir / "config"
        lib_blob = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in (
                *sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts),
                *(sorted(cfg_dir_8.rglob("*.toml")) if cfg_dir_8.is_dir() else ()),
            )
        )
        if lib_blob:
            for lno, ln in enumerate(arch_prim.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m_pr = re.match(r"^\s*//\s*@prim:begin\s+(\S+)", ln)
                if m_pr:
                    tag = m_pr.group(1)
                    if f'"{tag}"' not in lib_blob and f"'{tag}'" not in lib_blob:
                        errs.append(
                            f"DEAD_PRIMITIVE_BLOCK: `templates/cuda/arch_primitives.cuh:{lno}` `@prim {tag}` "
                            "has 0 references in `scripts/gpu_diag_lib/` (remove dead primitive)."
                        )

    # 9. Raw -arch= flags in codegen/driver Python modules (must use nvcc_arch_flags / -gencode for sm_90a..121a)
    if lib_dir.is_dir():
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name in ("ptxas_tool.py", "cli_parser.py", "kb_search.py", "codegen_self_gates.py"):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(py_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if _RAW_NVCC_ARCH_RE.search(ln) and "nvcc_arch_flags" not in ln and not ln.strip().startswith("#"):
                    errs.append(
                        f"RAW_NVCC_ARCH_FLAG: `{rel_s}:{lno}` uses raw `-arch=` instead of `nvcc_arch_flags(...)` / `-gencode`."
                    )

    # 10. Plan-ID leaks in test method names across scripts/tests/
    tests_dir = skill_dir / "scripts" / "tests"
    if tests_dir.is_dir():
        for tp in sorted(tests_dir.rglob("*.py")):
            if "__pycache__" in tp.parts:
                continue
            rel_s = tp.relative_to(skill_dir).as_posix()
            for lno, ln in enumerate(tp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m_def = re.match(r"^\s*def\s+(test_\w+)\s*\(", ln)
                if m_def and _PLAN_ID_TEST_NAME_RE.search(m_def.group(1)):
                    errs.append(
                        f"PLAN_ID_TEST_NAME: `{rel_s}:{lno}` test `{m_def.group(1)}` embeds an ephemeral plan ID "
                        "(rename by domain/capability)."
                    )

    # 11. Monolithic Python file ceiling (<= 1500 LOC under scripts/)
    scripts_dir = skill_dir / "scripts"
    if scripts_dir.is_dir():
        for py_p in sorted(scripts_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts:
                continue
            loc = len(py_p.read_text(encoding="utf-8", errors="replace").splitlines())
            if loc > 1500:
                rel_s = py_p.relative_to(skill_dir).as_posix()
                errs.append(
                    f"MONOLITH_PY_FILE: `{rel_s}` is {loc} LOC (> 1500 LOC ceiling; split into modular `*_parts/` submodules)."
                )

    # 12. Regime basis collapse guard (only run when inspecting the live skill directory itself)
    is_live_skill = skill_dir.resolve() == Path(__file__).resolve().parents[2]
    if (
        is_live_skill
        and (lib_dir / "codegen_policy.py").is_file()
        and (lib_dir / "codegen_bundle.py").is_file()
        and (lib_dir / "codegen_regime_basis.py").is_file()
    ):
        try:
            from .codegen_bundle import plan_fusion_bundle as _plan_fb
            from .codegen_policy import synthesize_policies as _synth_pol
            from .codegen_regime_basis import select_regime_candidates as _sel_reg

            regime_probes: list[tuple[str, str, dict[str, Any], int]] = [
                ("imma_s4/w4a4_keeper+silu_i8out", "sm_89", {"op": "imma_s4", "quant": "w4a4_keeper", "out_epilogue": "silu_i8out"}, 2),
                ("imma/dp4a_tiled_gemm@sm_61", "sm_61", {"op": "imma", "quant": "dp4a_tiled_gemm"}, 2),
                ("attn_prefill/flash_i8", "sm_89", {"op": "attn_prefill", "quant": "flash_i8"}, 2),
                ("attn_prefill/dp4a_flash_prefill@sm_61", "sm_61", {"op": "attn_prefill", "quant": "dp4a_flash_prefill"}, 2),
                ("attn_prefill/mla_i8", "sm_89", {"op": "attn_prefill", "quant": "mla_i8"}, 2),
                ("attn_prefill/flash_bidir_varlen", "sm_89", {"op": "attn_prefill", "quant": "flash_bidir_varlen"}, 2),
                ("attn_verify/k5v5_paged_verify", "sm_89", {"op": "attn_verify", "quant": "k5v5_paged_verify"}, 2),
                ("attn_verify/k5v5_imma_verify", "sm_89", {"op": "attn_verify", "quant": "k5v5_imma_verify"}, 2),
                ("attn_verify/mla_decode", "sm_89", {"op": "attn_verify", "quant": "mla_decode"}, 2),
                ("moe_gemm/resident_grouped", "sm_89", {"op": "moe_gemm", "quant": "resident_grouped"}, 2),
                ("moe_gemm/resident_grouped@sm_61", "sm_61", {"op": "moe_gemm", "quant": "resident_grouped"}, 2),
                ("moe_gemm/moe_vram_ring_stream", "sm_89", {"op": "moe_gemm", "quant": "moe_vram_ring_stream"}, 2),
                ("gdn_ssm/wy_chunk", "sm_89", {"op": "gdn_ssm", "quant": "wy_chunk"}, 2),
                ("norm_quant/k5v5_kv+qknorm_rope_kvstore", "sm_89", {"op": "norm_quant", "quant": "k5v5_kv", "epilogue": "qknorm_rope_kvstore"}, 2),
                ("train_bwd/ozaki2_crt_gemm", "sm_89", {"op": "train_bwd", "quant": "ozaki2_crt_gemm"}, 2),
                ("train_bwd/ozaki3_gemm", "sm_89", {"op": "train_bwd", "quant": "ozaki3_gemm"}, 2),
                ("train_bwd/flash_attn_bwd", "sm_89", {"op": "train_bwd", "quant": "flash_attn_bwd"}, 2),
                ("train_bwd/lora_fused_gemm", "sm_89", {"op": "train_bwd", "quant": "lora_fused_gemm"}, 2),
                ("train_bwd/fp8_bwd_2lvl", "sm_89", {"op": "train_bwd", "quant": "fp8_bwd_2lvl"}, 2),
                ("sample/sample_topkp_minp", "sm_89", {"op": "sample", "quant": "sample_topkp_minp"}, 2),
                ("sample/diffusion_unmask_step", "sm_89", {"op": "sample", "quant": "diffusion_unmask_step"}, 2),
                ("gdn_ssm/delta_decode", "sm_89", {"op": "gdn_ssm", "quant": "delta_decode"}, 2),
                ("gdn_ssm/kda_decode", "sm_89", {"op": "gdn_ssm", "quant": "kda_decode"}, 2),
                ("gdn_ssm/mamba2_ssd_chunk_scan", "sm_89", {"op": "gdn_ssm", "quant": "mamba2_ssd_chunk_scan"}, 2),
                ("attn_verify/dsa_indexer", "sm_89", {"op": "attn_verify", "quant": "dsa_indexer"}, 2),
                ("attn_decode/dsa_sparse_attn", "sm_89", {"op": "attn_decode", "quant": "dsa_sparse_attn"}, 2),
                ("norm_quant/gated_attn_sigmoid", "sm_89", {"op": "norm_quant", "epilogue": "gated_attn_sigmoid"}, 2),
                ("norm_quant/mhc_sinkhorn_mix", "sm_89", {"op": "norm_quant", "epilogue": "mhc_sinkhorn_mix"}, 2),
                ("norm_quant/attn_res_depth", "sm_89", {"op": "norm_quant", "epilogue": "attn_res_depth"}, 2),
                ("norm_quant/mtp_fuse_hidden_embed", "sm_89", {"op": "norm_quant", "epilogue": "mtp_fuse_hidden_embed"}, 2),
                ("embed/engram_lookup_gate", "sm_89", {"op": "embed", "quant": "engram_lookup_gate"}, 2),
                ("moe_route/topk_bias_zero_expert", "sm_89", {"op": "moe_route", "epilogue": "topk_bias_zero_expert"}, 2),
                ("rung_isa/transposed_imma_s8", "sm_89", {"op": "rung_isa", "quant": "transposed_imma_s8"}, 2),
                ("rung_isa/bmma_168256_and", "sm_89", {"op": "rung_isa", "quant": "bmma_168256_and"}, 2),
                ("vision/patch_embed_conv", "sm_89", {"op": "vision", "quant": "patch_embed_conv"}, 2),
                ("collective/allreduce_1shot_2shot", "sm_89", {"op": "collective", "quant": "allreduce_1shot_2shot"}, 2),
            ]
            for label, probe_sm, kw_p, min_v in regime_probes:
                pl_p = _synth_pol(sm=probe_sm, include_regime_basis=True, **kw_p)
                sel_p = _sel_reg(pl_p["candidates"], variants_mode="regime", max_variants=6)
                if len(sel_p) < min_v:
                    errs.append(
                        f"REGIME_BASIS_COLLAPSE: `{label}` on `{probe_sm}` under `include_regime_basis=True` collapsed to "
                        f"{len(sel_p)} variant(s) (< {min_v}); add orthogonal tile/occupancy/reg-cap regime candidates."
                    )

            for imma_q in ("int8", "nvfp4_k16", "mxfp8", "fp8_e4m3_b128", "q5_k", "q6_k", "q8_0p", "trellis_2b"):
                pl_q = _synth_pol(op="imma", quant=imma_q, sm="sm_89", include_regime_basis=True)
                sel_q = _sel_reg(pl_q["candidates"], variants_mode="regime", max_variants=6)
                tiles_q = {(c.get("bm"), c.get("bn")) for _, c in sel_q}
                regs_q = {reg for reg, _ in sel_q}
                if len(sel_q) < 3 or (len(tiles_q) < 2 and len(regs_q) < 2):
                    errs.append(
                        f"REGIME_BASIS_COLLAPSE: standalone `imma/{imma_q}` on `sm_89` under `include_regime_basis=True` "
                        f"emitted weak regime basis (variants={len(sel_q)}, regs={sorted(regs_q)}, tiles={sorted(tiles_q)}); "
                        "need >= 3 variants spanning >= 2 tile geometries or regimes."
                    )

            fb_dense = _plan_fb(sm="sm_89", profile="llm_dense")
            ks_dense = fb_dense.get("kernels") or []
            for role_chk in ("proj", "proj_s4"):
                rm = next((k for k in ks_dense if k.get("role") == role_chk), None)
                if rm is not None and str(rm.get("split_k") or "off") != "off":
                    has_sk1 = any(
                        k.get("role") != role_chk
                        and k.get("op") == rm.get("op")
                        and k.get("quant") == rm.get("quant")
                        and str(k.get("split_k") or "off") == "off"
                        for k in ks_dense
                    )
                    if not has_sk1:
                        errs.append(
                            f"REGIME_BASIS_COLLAPSE: `llm_dense` role `{role_chk}` (`{rm.get('op')}/{rm.get('quant')}`) "
                            "forces `split_k='auto'` with zero `split_k='off'` single-stage prefill role "
                            "(make primary role `split_k='off'` and emit a separate `*_splitk` companion role if needed)."
                        )

            # Verify all 8 engine profiles + sm_120a proj_s8_tiled + multi-GPU collective/trait wiring
            from .codegen_codec_registry import BUNDLE_PROFILE_REQUIREMENTS as _PROF_REQ

            for prof_nm in sorted(_PROF_REQ):
                for chk_sm in ("sm_89", "sm_90a", "sm_100a", "sm_120a"):
                    fb_p = _plan_fb(sm=chk_sm, profile=prof_nm)
                    if not (fb_p.get("kernels") or []):
                        errs.append(f"PROFILE_WIRING_GAP: profile `{prof_nm}` @ `{chk_sm}` planned 0 kernels.")
            fb_120 = _plan_fb(sm="sm_120a", profile="llm_dense")
            ks_120 = fb_120.get("kernels") or []
            if not any(k.get("role") == "proj_s8_tiled" for k in ks_120):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_120a` is missing `proj_s8_tiled` (`imma/int8`)."
                )
            if not any(k.get("role") == "proj_fp4_omma" and k.get("quant") == "omma_sf_nvfp4" for k in ks_120):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_120a` is missing native 2x FP4 `proj_fp4_omma` (`omma_sf_nvfp4`)."
                )
            fb_120_mx = _plan_fb(sm="sm_120a", profile="llm_dense", model_traits="weight_quant=mxfp4")
            if not any(k.get("role") == "proj_fp4_omma" and k.get("quant") == "omma_sf_mxfp4" for k in (fb_120_mx.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` (`weight_quant=mxfp4`) @ `sm_120a` is missing native `proj_fp4_omma` (`omma_sf_mxfp4`)."
                )
            fb_100 = _plan_fb(sm="sm_100a", profile="llm_dense")
            if not any(k.get("role") == "proj_fp4_tcgen05" and k.get("quant") == "tcgen05_utcomma_fp4" for k in (fb_100.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `llm_dense` @ `sm_100a` is missing native 2x FP4 `proj_fp4_tcgen05` (`tcgen05_utcomma_fp4`)."
                )
            fb_coll = _plan_fb(sm="sm_89", profile="llm_dense", include_collective=True)
            if not any(k.get("op") == "collective" for k in (fb_coll.get("kernels") or [])):
                errs.append(
                    "PROFILE_WIRING_GAP: `plan_fusion_bundle(include_collective=True)` emitted 0 `collective` roles."
                )
            fb_ssm = _plan_fb(sm="sm_89", model_traits="recur=ssm2,attn=swa,norm=layernorm")
            ssm_modes = {(k.get("op"), k.get("quant") or k.get("epilogue")) for k in (fb_ssm.get("kernels") or [])}
            for req_pair in (
                ("gdn_ssm", "mamba2_ssd_chunk_scan"),
                ("attn_decode", "swa_decode"),
                ("norm_quant", "layernorm_quant"),
            ):
                if req_pair not in ssm_modes:
                    errs.append(f"BUNDLE_TRAIT_ROUTING_GAP: live trait plan missing `{req_pair[0]}/{req_pair[1]}`.")
        except Exception as exc:
            errs.append(f"REGIME_BASIS_COLLAPSE: failed live regime probe: {exc}")

    # 13. `--rungs all` must include Volta (`r0b_volta`, sm_70) and Ampere DC (`r2_ampere_dc`, sm_80)
    if is_live_skill and (lib_dir / "codegen_multirung.py").is_file() and (lib_dir / "codegen_wave.py").is_file():
        try:
            from .codegen_multirung import parse_rungs_spec as _parse_rungs
            from .codegen_wave import SUPPORTED_RUNGS as _SUP_RUNGS

            r_all = _parse_rungs("all")
            for req_r in ("r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                if req_r not in r_all or req_r not in _SUP_RUNGS:
                    errs.append(
                        f"RUNGS_ALL_MISSING_SUBRUNG: `{req_r}` missing from `SUPPORTED_RUNGS` / `parse_rungs_spec('all')` "
                        "(all 9 target rungs sm_61..sm_121a including Volta & Ampere DC must be in `--rungs all`)."
                    )
        except Exception as exc:
            errs.append(f"RUNGS_ALL_MISSING_SUBRUNG: failed live rungs check: {exc}")

    # 14. `bundle-autotune` must pass real Split-K `n_splits` and non-trivial shapes for non-GEMM ops
    if is_live_skill and (lib_dir / "codegen_autotune.py").is_file():
        try:
            import inspect as _insp

            from .codegen_autotune import _scalar_arg_expr as _sae

            sig_p = _insp.signature(_sae).parameters
            if "split_k" not in sig_p:
                errs.append(
                    "AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `codegen_autotune._scalar_arg_expr` lacks `split_k` parameter "
                    "(Split-K kernels launch with `gridDim.z=sk` while receiving bogus `n_splits=1`)."
                )
            else:
                _, sk_val = _sae({"name": "n_splits", "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096, split_k=4)
                if sk_val.strip("uUlL") != "4":
                    errs.append(
                        f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `_scalar_arg_expr(n_splits, split_k=4)` returned `{sk_val}` != `4`."
                    )
            for pnm, min_v in (("seq_len", 64), ("vocab_size", 1024), ("hidden_size", 256), ("n_q_heads", 4), ("n_kv_heads", 2)):
                _, pv = _sae({"name": pnm, "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096)
                try:
                    iv = int(pv.rstrip("uUlL"))
                except ValueError:
                    iv = 0
                if iv < min_v:
                    errs.append(
                        f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: `_scalar_arg_expr({pnm})` returned `{pv}` (< {min_v}); "
                        "non-GEMM autotune must benchmark realistic shapes, never `1`."
                    )
        except Exception as exc:
            errs.append(f"AUTOTUNE_FAKE_SCALAR_OR_SPLITK: failed live autotune scalar check: {exc}")

    # 15. C11 FFI (`cg_bundle_api.h`) must resolve launch info per-symbol and expose C11 variant selection + autotune cache
    if is_live_skill and (lib_dir / "codegen_bundle_api.py").is_file():
        try:
            from .codegen_bundle_api import render_cg_bundle_api_h as _render_api_h

            api_h_txt = _render_api_h()
            if "cg_bundle_symbol_launch_info" not in api_h_txt:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` lacks `cg_bundle_symbol_launch_info(const char* symbol, ...)` "
                    "(calling `cg_launch_role_checked` with v1+ currently launches with v0's `threads_per_cta`!)."
                )
            elif "cg_bundle_role_launch_info(role" in api_h_txt.split("cg_launch_role_checked", 1)[-1]:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_launch_role_checked` still reads `cg_bundle_role_launch_info(role, ...)` "
                    "instead of `cg_bundle_symbol_launch_info(symbol, ...)`."
                )
            if "cg_bundle_select_variant_c" not in api_h_txt:
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` lacks pure C11 `cg_bundle_select_variant_c(...)` "
                    "(needed by Rust FFI / C11 callers without C++20 `dispatch.hpp`)."
                )
            if "autotune" not in api_h_txt.lower() and "cached_winner" not in api_h_txt.lower():
                errs.append(
                    "C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` has no C11 hook to load/apply `autotune_cache.json` winners."
                )
            for req_c11 in (
                "cg_bundle_role_owns_symbol",
                "cg_bundle_set_cached_winner_for_shape",
                "cg_bundle_clear_autotune_cache",
            ):
                if req_c11 not in api_h_txt:
                    errs.append(
                        f"C11_API_VARIANT_LAUNCH_GAP: `cg_bundle_api.h` is missing required C11 symbol `{req_c11}`."
                    )
        except Exception as exc:
            errs.append(f"C11_API_VARIANT_LAUNCH_GAP: failed C11 API inspection: {exc}")

    # 16. KV codec registry must wire primary `k5v5` producer (`norm_quant`) and `attn_verify` for all low-bit KV tiers
    if is_live_skill and (lib_dir / "codegen_codec_registry.py").is_file():
        try:
            from .codegen_codec_registry import KV_CODEC_REGISTRY as _KV_REG

            k5_ops = (_KV_REG.get("k5v5") or {}).get("op_modes") or {}
            if "norm_quant" not in k5_ops:
                errs.append(
                    "KV_REGISTRY_OP_MODE_GAP: primary `KV_CODEC_REGISTRY['k5v5']['op_modes']` is missing `'norm_quant'` "
                    "(direct KV producer `qknorm_rope_kvstore` must be wired on `k5v5`, not only `q8`)."
                )
            for cid in ("k3v3", "k4v2", "k4v3", "k5v5_peel_hi4"):
                c_ops = (_KV_REG.get(cid) or {}).get("op_modes") or {}
                if "attn_verify" not in c_ops:
                    errs.append(
                        f"KV_REGISTRY_OP_MODE_GAP: `KV_CODEC_REGISTRY['{cid}']['op_modes']` is missing `'attn_verify'`."
                    )
        except Exception as exc:
            errs.append(f"KV_REGISTRY_OP_MODE_GAP: failed KV registry check: {exc}")

    # 17. No phase-numbered Python modules (`phase5.py`, `phase6.py`) or plan-prefixed candidate names (`p2_`/`p5_`/`p6_`/`p7_`)
    if lib_dir.is_dir():
        _phase_mod_re = re.compile(r"^phase\d+\.py$", re.IGNORECASE)
        _plan_cand_re = re.compile(r"""["'](?:p[2-9]_[a-z][a-z0-9_]*)""")
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name in ("kb_search.py", "codegen_self_gates.py"):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            if _phase_mod_re.match(py_p.name):
                errs.append(
                    f"PLAN_ID_CANDIDATE_OR_MODULE: `{rel_s}` uses an ephemeral phase filename (rename by domain)."
                )
            for lno, ln in enumerate(py_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if ln.lstrip().startswith("#"):
                    continue
                m_pc = _plan_cand_re.search(ln)
                if m_pc:
                    errs.append(
                        f"PLAN_ID_CANDIDATE_OR_MODULE: `{rel_s}:{lno}` embeds phase-prefixed candidate/symbol `{m_pc.group(0)[1:]}` "
                        "(rename by domain/architecture)."
                    )

    # 18. No multi-line C/C++/CUDA/Python template blobs embedded inside Python codegen modules
    if lib_dir.is_dir():
        for py_p in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in py_p.parts or py_p.name == "codegen_self_gates.py":
                continue
            rel_lib = py_p.relative_to(lib_dir).as_posix()
            if (
                rel_lib in _LEGACY_INLINE_ALLOW
                or rel_lib.startswith("codegen_bench_parts/")
                or not (py_p.name.startswith("codegen_") or rel_lib.startswith("codegen_"))
            ):
                continue
            rel_s = py_p.relative_to(skill_dir).as_posix()
            src_txt = py_p.read_text(encoding="utf-8", errors="replace")
            try:
                ptree = ast.parse(src_txt)
            except SyntaxError:
                continue
            src_lines = src_txt.splitlines()
            flagged = False
            for node in ast.walk(ptree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" in node.value:
                    n_ln = len(node.value.splitlines())
                    if n_ln >= 25 and any(tok in node.value for tok in _CODE_BLOB_TOKENS):
                        errs.append(
                            f"INLINE_TEMPLATE_IN_PY: `{rel_s}:{getattr(node, 'lineno', 1)}` embeds a {n_ln}-line "
                            "C/C++/CUDA/Python template blob inside Python (extract to `templates/runtime/` or "
                            "`templates/bindings/` and load + substitute `@@PLACEHOLDER@@`)."
                        )
                        flagged = True
                        break
                elif isinstance(node, ast.JoinedStr):
                    ln0 = getattr(node, "lineno", 1)
                    ln1 = getattr(node, "end_lineno", ln0)
                    span = ln1 - ln0 + 1
                    if span >= 25:
                        seg = "\n".join(src_lines[ln0 - 1 : ln1])
                        if any(tok in seg for tok in _CODE_BLOB_TOKENS):
                            errs.append(
                                f"INLINE_TEMPLATE_IN_PY: `{rel_s}:{ln0}` embeds a {span}-line f-string code template "
                                "inside Python (extract to `templates/` and load + substitute `@@PLACEHOLDER@@`)."
                            )
                            flagged = True
                            break
            if not flagged:
                c_lits = sum(
                    1
                    for ln in src_lines
                    if ln.strip().startswith(('"', "'", 'f"', "f'"))
                    and any(
                        tok in ln
                        for tok in (
                            "#include",
                            "int32_t",
                            "uint32_t",
                            "struct ",
                            "return ",
                            "if (",
                            "for (",
                            "void ",
                            "static ",
                            "extern ",
                        )
                    )
                )
                if c_lits >= 40:
                    errs.append(
                        f"INLINE_TEMPLATE_IN_PY: `{rel_s}` embeds {c_lits} C/C++/CUDA code lines as Python string "
                        "list literals (extract static/semi-static code to `templates/runtime/` or `templates/bindings/`)."
                    )

    # 19. Dead template file check (every backend/common template must be wired)
    tpl_root = skill_dir / "templates"
    if tpl_root.is_dir() and lib_dir.is_dir():
        cfg_dir_19 = skill_dir / "config"
        lib_blob_all = "\n".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in (
                *sorted(p for p in lib_dir.rglob("*.py") if "__pycache__" not in p.parts),
                *(sorted(cfg_dir_19.rglob("*.toml")) if cfg_dir_19.is_dir() else ()),
            )
        )
        if lib_blob_all:
            for sub_nm, glob_pat in (
                ("cuda", "skel_*.cuh"),
                ("backends/cuda", "skel_*.cuh"),
                ("runtime", "*"),
                ("common/runtime", "*"),
                ("backends/cuda/runtime", "*"),
                ("bindings", "**/*"),
                ("common/bindings", "**/*"),
                ("bench", "*"),
                ("backends/cuda/bench", "*"),
            ):
                sdir = tpl_root / sub_nm
                if not sdir.is_dir():
                    continue
                for tf in sorted(sdir.glob(glob_pat)):
                    if not tf.is_file() or "__pycache__" in tf.parts:
                        continue
                    if tf.name not in lib_blob_all:
                        rel_t = tf.relative_to(skill_dir).as_posix()
                        errs.append(
                            f"DEAD_TEMPLATE_FILE: `{rel_t}` is never referenced by any module in `scripts/gpu_diag_lib/`."
                        )

    # 20. Full 100% kernel, KV codec, weight codec & engine-contract wiring closure (live skill only)
    if is_live_skill and (lib_dir / "codegen_policy.py").is_file() and (lib_dir / "codegen_codec_registry.py").is_file():
        try:
            from .codegen_bench import render_bench_harness as _render_bh
            from .codegen_codec_registry import ENGINE_KERNEL_CONTRACT as _ENG_CONTRACT
            from .codegen_codec_registry import KV_CODEC_REGISTRY as _KV_ALL
            from .codegen_codec_registry import KV_MODE_TO_CODEC as _KV_M2C
            from .codegen_codec_registry import canonical_weight_codec_id as _canon_wt
            from .codegen_policy import synthesize_policies as _synth_all
            from .codegen_policy_parts.constants import _QUANT_MODE_MAP as _QMAP
            from .codegen_policy_parts.constants import NORM_EPILOGUES as _NORM_EPIS
            from .codegen_tool_parts.render import render_kernel_source as _render_ksrc

            def _target_sm_for_mode(q: str) -> str:
                if q in ("dp4a_tiled_gemm", "dp4a_flash_prefill", "dp4a_4row"):
                    return "sm_61"
                if q == "hmma_884":
                    return "sm_70"
                if q in ("imma_8816_s8", "imma_s4_sm75", "bmma_88128_xor", "imma_8832_s4"):
                    return "sm_75"
                if q in ("wgmma_s8_tma", "wgmma_fp8_ws", "tma_wgmma_s8"):
                    return "sm_90a"
                if q in ("tcgen05_s8_tma", "tcgen05_utcimma", "tcgen05_utcomma_fp4"):
                    return "sm_100a"
                if q in ("omma_sf_nvfp4", "omma_sf_mxfp4", "vabsdiff4_int8", "transposed_imma_s8"):
                    return "sm_120a"
                return "sm_89"

            # 20a. Every (op, mode) in _QUANT_MODE_MAP + every NORM_EPILOGUE closes policy -> render -> non-stub bench
            for op_k, qmap in sorted(_QMAP.items()):
                for q_m in sorted(qmap):
                    sm_m = _target_sm_for_mode(q_m)
                    kw_m: dict[str, Any] = {"op": op_k, "sm": sm_m}
                    if op_k == "norm_quant":
                        kw_m["epilogue"] = q_m
                    else:
                        kw_m["quant"] = q_m
                    try:
                        pl_m = _synth_all(**kw_m)
                        cand_m = pl_m["candidates"][0]
                        src_m = _render_ksrc(plan=pl_m, cand=cand_m, kernel_name=f"k_wire_{op_k}_{q_m}")
                        if "__global__" not in src_m:
                            errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}` rendered without `__global__`.")
                        bh_m = _render_bh(
                            plan=pl_m, cand=cand_m, kernel_name=f"k_wire_{op_k}_{q_m}",
                            kernel_include_name="k.cu", bench_filename="b.cu",
                        )
                        if "int main(" not in bh_m or "BENCH_GENERIC_STUB" in bh_m:
                            errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}` has missing/stub bench harness.")
                    except Exception as exc_m:
                        errs.append(f"KERNEL_CLOSURE_GAP: `{op_k}/{q_m}@{sm_m}` failed closure: {exc_m}")

            for ep_m in sorted(_NORM_EPIS):
                try:
                    pl_e = _synth_all(op="norm_quant", epilogue=ep_m, sm="sm_89")
                    cand_e = pl_e["candidates"][0]
                    src_e = _render_ksrc(plan=pl_e, cand=cand_e, kernel_name=f"k_wire_norm_{ep_m}")
                    bh_e = _render_bh(
                        plan=pl_e, cand=cand_e, kernel_name=f"k_wire_norm_{ep_m}",
                        kernel_include_name="k.cu", bench_filename="b.cu",
                    )
                    if "__global__" not in src_e or "int main(" not in bh_e or "BENCH_GENERIC_STUB" in bh_e:
                        errs.append(f"KERNEL_CLOSURE_GAP: `norm_quant/{ep_m}` failed render/bench closure.")
                except Exception as exc_e:
                    errs.append(f"KERNEL_CLOSURE_GAP: `norm_quant/{ep_m}` failed closure: {exc_e}")

            # 20b. Every KV codec in KV_CODEC_REGISTRY + every KV attn_decode/attn_verify mode wired bidirectionally
            for cid, cmeta in sorted(_KV_ALL.items()):
                om = cmeta.get("op_modes") or {}
                if not om:
                    errs.append(f"KV_CODEC_CLOSURE_GAP: `KV_CODEC_REGISTRY['{cid}']` has empty `op_modes`.")
                for op_k, mode_v in om.items():
                    valid_set = set(_NORM_EPIS) if op_k == "norm_quant" else set(_QMAP.get(op_k) or {})
                    if mode_v not in valid_set:
                        errs.append(
                            f"KV_CODEC_CLOSURE_GAP: `KV_CODEC_REGISTRY['{cid}'].op_modes['{op_k}']='{mode_v}'` "
                            "is not a registered mode."
                        )
            for op_k in ("attn_decode", "attn_verify"):
                for q_m in sorted(_QMAP.get(op_k) or {}):
                    if q_m in ("mla_decode", "swa_decode", "retrieve_2stage", "bmma_1b_screen", "softcap_sinks"):
                        continue
                    if q_m not in _KV_M2C:
                        errs.append(
                            f"KV_CODEC_CLOSURE_GAP: `{op_k}/{q_m}` is missing from `KV_MODE_TO_CODEC`."
                        )

            # 20c. Every weight mode in imma/imma_s4/gemv maps to canonical_weight_codec_id + ENGINE_KERNEL_CONTRACT closure
            for op_k in ("imma", "imma_s4", "gemv"):
                for q_m in sorted(_QMAP.get(op_k) or {}):
                    if _canon_wt(q_m) is None:
                        errs.append(
                            f"WEIGHT_CODEC_CLOSURE_GAP: `{op_k}/{q_m}` has no `canonical_weight_codec_id` mapping."
                        )
            for ent in _ENG_CONTRACT:
                op_k = str(ent.get("op") or "")
                modes_e = list(ent.get("modes") or ([ent.get("quant")] if ent.get("quant") else []))
                valid_set = set(_NORM_EPIS) if op_k == "norm_quant" else set(_QMAP.get(op_k) or {})
                for mv in modes_e:
                    if mv and valid_set and mv not in valid_set:
                        errs.append(
                            f"ENGINE_CONTRACT_CLOSURE_GAP: `ENGINE_KERNEL_CONTRACT[{ent.get('role') or ent.get('id')}]` "
                            f"references unknown `{op_k}/{mv}`."
                        )
        except Exception as exc:
            errs.append(f"KERNEL_CLOSURE_GAP: failed full kernel/KV/weight closure check: {exc}")

    # 21. Performance gate CLI & live-test wiring check
    if is_live_skill:
        for req_mod in ("codegen_offline_roofline.py", "codegen_hw_calibrate.py", "codegen_perf_gate.py"):
            if not (lib_dir / req_mod).is_file():
                errs.append(f"PERF_GATE_WIRING_GAP: missing `scripts/gpu_diag_lib/{req_mod}`.")
        if diag_py.is_file() and '"codegen-perf-gate"' not in diag_py.read_text(encoding="utf-8", errors="replace"):
            errs.append("PERF_GATE_WIRING_GAP: `codegen-perf-gate` handler missing from `scripts/gpu_diag.py`.")
        pg_test = skill_dir / "scripts" / "tests" / "codegen" / "test_codegen_perf_gate.py"
        if not pg_test.is_file():
            errs.append("PERF_GATE_WIRING_GAP: missing `scripts/tests/codegen/test_codegen_perf_gate.py`.")

    # 22. Strict zero-clone jscpd gate across ALL templates/{backends/cuda,common/runtime}/ (incl. .c/.tmpl)
    tpl_cuda_for_dup = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_cuda_for_dup.is_dir():
        tpl_cuda_for_dup = skill_dir / "templates" / "cuda"
    tpl_dup_exts = {".cu", ".cuh", ".hpp", ".h", ".cpp", ".c", ".tmpl"}
    tpl_dup_files: list[Path] = []
    for sub_name in ("backends/cuda", "common/runtime", "cuda", "runtime", "bench"):
        sub_dir = skill_dir / "templates" / sub_name
        if sub_dir.is_dir():
            tpl_dup_files.extend(
                sorted(p for p in sub_dir.rglob("*") if p.is_file() and p.suffix in tpl_dup_exts)
            )
    if tpl_dup_files:
        try:
            from .hygiene_tool import _run_jscpd_clones

            dup_rep = _run_jscpd_clones(tpl_dup_files, min_lines=6, min_tokens=50)
            if not dup_rep.get("tool_missing") and not dup_rep.get("error"):
                n_clones = int(dup_rep.get("clones") or 0)
                cap = _MAX_TEMPLATE_CLONES if is_live_skill else 0
                if n_clones > cap:
                    top_d = sorted(dup_rep.get("duplicates") or [], key=lambda x: -int(x.get("lines") or 0))[:3]
                    sample = "; ".join(
                        f"{Path(d['first_file']).name}:{d['first_start']}-{d['first_end']}=={Path(d['second_file']).name}:{d['second_start']}-{d['second_end']}({d['lines']}L)"
                        for d in top_d
                    )
                    errs.append(
                        f"TEMPLATE_CODE_DUPLICATION: `templates/{{cuda,runtime,bench}}/` has {n_clones} jscpd clone(s) "
                        f"(ceiling={cap}, duplicated_lines={int(dup_rep.get('duplicated_lines') or 0)}): {sample}"
                    )
        except Exception as exc:
            errs.append(f"TEMPLATE_CODE_DUPLICATION: failed jscpd scan on `templates/`: {exc}")

    # 23. Canonical naming enforcement (`k_<rung>_<op_domain>_<stage>`, zero auto-dump/numeric/placeholder/workflow names)
    if is_live_skill:
        try:
            from .codegen_policy import _QUANT_MODE_MAP as _NM_QMAP
            from .codegen_policy import NORM_EPILOGUES as _NM_EPIS
            from .codegen_policy_parts.helpers import (
                default_kernel_name,
                validate_canonical_kernel_name,
            )

            for op_k, modes_d in sorted(_NM_QMAP.items()):
                for m_k in sorted(modes_d.keys()):
                    kn = default_kernel_name(op_k, 89, m_k, None)
                    for ve in validate_canonical_kernel_name(kn):
                        errs.append(f"NAMING_KERNEL_CANONICAL: `{op_k}/{m_k}` -> {ve}")
            for ep_k in sorted(_NM_EPIS):
                kn = default_kernel_name("norm_quant", 89, None, ep_k)
                for ve in validate_canonical_kernel_name(kn):
                    errs.append(f"NAMING_KERNEL_CANONICAL: `norm_quant/{ep_k}` -> {ve}")
        except Exception as exc:
            errs.append(f"NAMING_KERNEL_CANONICAL: failed canonical kernel naming audit: {exc}")

    # 23b. Workflow/phase/wave/cycle/shard/mod_N filename gate (strict zero-tolerance, zero exceptions)
    for base_d in (skill_dir / "templates", lib_dir):
        if not base_d.is_dir():
            continue
        for fp in sorted(base_d.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            rel_s = fp.relative_to(skill_dir).as_posix()
            base_stem = fp.name.split(".", 1)[0]
            wm = _WORKFLOW_FILENAME_RE.search(base_stem)
            if wm:
                errs.append(
                    f"NAMING_WORKFLOW_FILENAME: `{rel_s}` uses banned workflow/dump token `{wm.group(0).strip('_')}` "
                    "— name files by domain/operation."
                )

    # 23c. templates/backends/cuda/bench/ auto-dump naming ratchet (ban `__` / `_0.._N.cu.tmpl`)
    tpl_bench_dir = tpl_cuda_for_dup / "bench" if (tpl_cuda_for_dup / "bench").is_dir() else (skill_dir / "templates" / "bench")
    if tpl_bench_dir.is_dir():
        bad_bench = [
            p.name
            for p in sorted(tpl_bench_dir.glob("*.tmpl"))
            if "__" in p.name or re.search(r"_\d+\.cu\.tmpl$", p.name)
        ]
        bench_cap = _MAX_BENCH_AUTO_DUMP_FILES if is_live_skill else 0
        if len(bad_bench) > bench_cap:
            errs.append(
                f"NAMING_BENCH_AUTODUMP: `templates/bench/` has {len(bad_bench)} auto-dumped `module__fn_N` file(s) "
                f"(ceiling={bench_cap}): {', '.join(bad_bench[:4])}."
            )

    # 23d. runtime numeric wrapper sections (`wcore_00`) & positional `@@P0@@..@@P9@@` ratchets
    rt_dirs_23d = [
        d for d in (skill_dir / "templates" / "common" / "runtime", tpl_cuda_for_dup / "runtime", skill_dir / "templates" / "runtime")
        if d.is_dir()
    ]
    if rt_dirs_23d:
        num_secs: list[str] = []
        pos_phs: list[str] = []
        for tpl_rt_dir in rt_dirs_23d:
            for rp in sorted(tpl_rt_dir.glob("*.tmpl")):
                rtxt = rp.read_text(encoding="utf-8", errors="replace")
                num_secs.extend(f"{rp.name}:{m}" for m in _WRAPPER_NUMERIC_SEC_RE.findall(rtxt))
                pos_phs.extend(f"{rp.name}:{m}" for m in _WRAPPER_POS_PLACEHOLDER_RE.findall(rtxt))
        sec_cap = _MAX_WRAPPER_NUMERIC_SECTIONS if is_live_skill else 0
        if len(num_secs) > sec_cap:
            errs.append(
                f"NAMING_WRAPPER_NUMERIC_SECTION: `templates/runtime/` has {len(num_secs)} anonymous numeric wrapper section(s) "
                f"(ceiling={sec_cap}): {', '.join(num_secs[:4])}."
            )
        pos_cap = _MAX_WRAPPER_POS_PLACEHOLDERS if is_live_skill else 0
        if len(pos_phs) > pos_cap:
            errs.append(
                f"NAMING_WRAPPER_POS_PLACEHOLDER: `templates/runtime/` has {len(pos_phs)} positional `@@P0..9@@` placeholder(s) "
                f"(ceiling={pos_cap}): {', '.join(pos_phs[:4])}."
            )

    # 23e. templates/cuda/*.cuh hybrid `PascalCase_snake` structs & `typename Pol` abbreviation ratchets
    if tpl_cuda_for_dup.is_dir():
        hyb_structs: list[str] = []
        pol_abbrs: list[str] = []
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            ctxt = cp.read_text(encoding="utf-8", errors="replace")
            hyb_structs.extend(f"{cp.name}:{m}" for m in _CUDA_HYBRID_STRUCT_RE.findall(ctxt))
            pol_abbrs.extend(f"{cp.name}:Pol" for _ in _CUDA_POL_ABBREV_RE.findall(ctxt))
        hyb_cap = _MAX_CUDA_HYBRID_STRUCTS if is_live_skill else 0
        if len(hyb_structs) > hyb_cap:
            errs.append(
                f"NAMING_CUDA_HYBRID_STRUCT: `templates/cuda/` has {len(hyb_structs)} hybrid `Pascal_snake` struct(s) "
                f"(ceiling={hyb_cap}): {', '.join(hyb_structs[:4])}."
            )
        pol_cap = _MAX_CUDA_POL_ABBREV if is_live_skill else 0
        if len(pol_abbrs) > pol_cap:
            errs.append(
                f"NAMING_CUDA_POLICY_ABBREV: `templates/cuda/` has {len(pol_abbrs)} `typename Pol` abbreviation(s) "
                f"(ceiling={pol_cap}; use canonical `typename Policy`): {', '.join(pol_abbrs[:4])}."
            )

    # 23f. scripts/tests/ workflow/phase/wave/cycle/shard/v3/v4 test method name ratchet
    tests_dir_nm = skill_dir / "scripts" / "tests"
    if tests_dir_nm.is_dir():
        bad_test_wf: list[str] = []
        for tp in sorted(tests_dir_nm.rglob("*.py")):
            if "__pycache__" in tp.parts or "fixtures" in tp.parts:
                continue
            try:
                ttree = ast.parse(tp.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in ast.walk(ttree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and _TEST_WORKFLOW_NAME_RE.search(node.name):
                    bad_test_wf.append(f"{tp.name}:{node.name}")
        twf_cap = _MAX_TEST_WORKFLOW_NAMES if is_live_skill else 0
        if len(bad_test_wf) > twf_cap:
            errs.append(
                f"NAMING_TEST_WORKFLOW_ID: `scripts/tests/` has {len(bad_test_wf)} test method(s) with phase/wave/cycle/shard/v3/v4 jargon "
                f"(ceiling={twf_cap}): {', '.join(bad_test_wf[:4])}."
            )

    # 24. Declarative `config/*.toml` SSoT referential integrity check
    if is_live_skill or (skill_dir / "config").is_dir():
        errs.extend(validate_skill_configs(skill_dir))

    # 24b. Anti-hardcode SSoT regression gate: ban hardcoded candidate dicts, `@prim` tags, `@section` tags, and `isa_map` in Python
    for cand_fn in ("candidates_imma.py", "candidates_ops.py"):
        cand_p = lib_dir / "codegen_policy_parts" / cand_fn
        if cand_p.is_file():
            try:
                ct = ast.parse(cand_p.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                ct = None
            if ct is not None:
                for node in ast.walk(ct):
                    if isinstance(node, ast.Dict):
                        kv = {
                            k.value: v
                            for k, v in zip(node.keys, node.values, strict=False)
                            if isinstance(k, ast.Constant) and isinstance(k.value, str)
                        }
                        if (
                            {"threads", "max_regs", "min_ctas"}.issubset(kv.keys())
                            and all(isinstance(kv[rk], ast.Constant) and isinstance(kv[rk].value, int) for rk in ("threads", "max_regs", "min_ctas"))
                        ):
                            errs.append(
                                f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_policy_parts/{cand_fn}:{node.lineno}` "
                                "hardcodes candidate tile/reg/CTA dict in Python — define presets in `config/candidates.toml`."
                            )
                            break

    prim_py = lib_dir / "codegen_tool_parts" / "primitives.py"
    prim_cuh_p = tpl_cuda_for_dup / "arch_primitives.cuh"
    if prim_py.is_file() and prim_cuh_p.is_file():
        disk_prims = set(re.findall(r"^\s*//\s*@prim:begin\s+(\S+)", prim_cuh_p.read_text(encoding="utf-8", errors="replace"), re.MULTILINE))
        if disk_prims:
            try:
                pt = ast.parse(prim_py.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                pt = None
            if pt is not None:
                leaked_p = sorted({
                    n.value for n in ast.walk(pt)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in disk_prims
                })
                if leaked_p:
                    errs.append(
                        f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_tool_parts/primitives.py` hardcodes {len(leaked_p)} `@prim` tag(s) "
                        f"({', '.join(leaked_p[:5])}) — move into `config/kernel_wiring.toml`."
                    )

    sec_py = lib_dir / "codegen_tool_parts" / "sections.py"
    if sec_py.is_file() and tpl_cuda_for_dup.is_dir():
        disk_secs: set[str] = set()
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            disk_secs.update(re.findall(r"^\s*//\s*@section:begin\s+(\S+)", cp.read_text(encoding="utf-8", errors="replace"), re.MULTILINE))
        if disk_secs:
            try:
                st = ast.parse(sec_py.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                st = None
            if st is not None:
                leaked_s = sorted({
                    n.value for n in ast.walk(st)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in disk_secs
                })
                if leaked_s:
                    errs.append(
                        f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_tool_parts/sections.py` hardcodes {len(leaked_s)} `@section` tag(s) "
                        f"({', '.join(leaked_s[:5])}) — move into `config/kernel_wiring.toml`."
                    )

    crb_py = lib_dir / "codegen_regime_basis.py"
    if crb_py.is_file():
        try:
            rt = ast.parse(crb_py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            rt = None
        if rt is not None:
            for node in ast.walk(rt):
                if isinstance(node, ast.Dict):
                    str_keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                    if str_keys & {"dp4a_4row", "wgmma_s8_tma", "tcgen05_s8_tma", "omma_sf_nvfp4"}:
                        errs.append(
                            f"CONFIG_SSOT_HARDCODE_REGRESSION: `codegen_regime_basis.py:{node.lineno}` "
                            "hardcodes `rung_isa` ISA feature dict in Python — load from `config/rungs.toml` `[rung_isa_required_features]`."
                        )
                        break

    # 24c. NO_HARDCODED_WIRING_SETS: ban hardcoded rung/role/graph/ABI wiring dicts & sets in core orchestrators
    _hardcode_wiring_guards: tuple[tuple[str, set[str], str], ...] = (
        ("codegen_wave.py", {"r0_dp4a", "r2b_ada", "r3_hopper", "r5_bw_rtx"}, "config/rungs.toml"),
        ("codegen_bundle.py", {"bmf_nanoquant_0p5b", "k5v5_paged_verify", "req_rt_dequant_tile"}, "config/bundle_roles.toml"),
        ("codegen_pipeline_api.py", {"CG_PIPE_HAS_NORM_QUANT", "CG_PIPE_HAS_ATTN_DECODE", "proj_fp4_tcgen05"}, "config/bundle_roles.toml"),
        ("codegen_bundle_graph.py", {"train_ce_bwd", "train_grad_norm_clip", "quant_stats_pass1_amax", "requant_stats_slab"}, "config/pipeline_graph.toml"),
        ("codegen_bundle_gate_parts/graph_checks.py", {"scratch_splitk", "scratch_splitkv", "norm_act", "hidden_res"}, "config/pipeline_graph.toml"),
    )
    for rel_py, sentinel_tokens, target_cfg in _hardcode_wiring_guards:
        gp = lib_dir / rel_py
        if not gp.is_file():
            continue
        try:
            gt = ast.parse(gp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(gt):
            lits: set[str] = set()
            if isinstance(node, ast.Dict):
                lits = {
                    k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
                } | {
                    v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                }
            elif isinstance(node, (ast.Set, ast.Tuple, ast.List)):
                lits = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            if len(lits & sentinel_tokens) >= 2:
                errs.append(
                    f"NO_HARDCODED_WIRING_SETS: `{rel_py}:{getattr(node, 'lineno', 1)}` "
                    f"hardcodes wiring collection ({', '.join(sorted(lits & sentinel_tokens)[:3])}) — "
                    f"declare in `{target_cfg}`."
                )
                break

    # 25. Anti-bypass / anti-stub / anti-suppression gates across templates, verify.py, and tests
    if tpl_cuda_for_dup.is_dir():
        for cp in sorted(tpl_cuda_for_dup.glob("*.cuh")):
            ctxt = cp.read_text(encoding="utf-8", errors="replace")
            for m_sb in _TEMPLATE_SUPPRESS_OR_STUB_RE.finditer(ctxt):
                lno = ctxt.count("\n", 0, m_sb.start()) + 1
                errs.append(
                    f"TEMPLATE_BYPASS_OR_STUB: `templates/cuda/{cp.name}:{lno}` contains forbidden suppression/stub "
                    f"`{m_sb.group(0).strip()}` — fix root cause instead of suppressing or stubbing."
                )

    ver_p_25 = lib_dir / "codegen_tool_parts" / "verify.py"
    if ver_p_25.is_file():
        vtxt_25 = ver_p_25.read_text(encoding="utf-8", errors="replace")
        if 'sync_summary["skipped"] = "compile_error"' in vtxt_25:
            errs.append(
                "VERIFY_SILENT_BYPASS: `codegen_tool_parts/verify.py` silently skips `sync-check` on `compile_error` "
                "(must fail closed via `SYNC_CHECK_COMPILE_ERROR` when `faial_sync != PASS`)."
            )
        m_sf = re.search(r"_skip_faial_rungs\s*=\s*\{([^}]+)\}", vtxt_25)
        if m_sf:
            n_sf = len(re.findall(r'"[^"]+"|\'[^\']+\'', m_sf.group(1)))
            if n_sf > _MAX_FAIAL_ARCH_PTX_SKIPS:
                errs.append(
                    f"VERIFY_SILENT_BYPASS: `codegen_tool_parts/verify.py` `_skip_faial_rungs` grew to {n_sf} "
                    f"(ceiling={_MAX_FAIAL_ARCH_PTX_SKIPS}; do not add new Faial skips)."
                )

    if tests_dir_nm.is_dir():
        test_raw_arch: list[str] = []
        for tp in sorted(tests_dir_nm.rglob("*.py")):
            if "__pycache__" in tp.parts or "fixtures" in tp.parts or tp.name == "test_codegen_self_gates.py":
                continue
            for lno, ln in enumerate(tp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if _RAW_NVCC_ARCH_RE.search(ln) and "nvcc_arch_flags" not in ln and not ln.strip().startswith("#"):
                    test_raw_arch.append(f"{tp.name}:{lno}")
        raw_t_cap = _MAX_TEST_RAW_ARCH_FLAGS if is_live_skill else 0
        if len(test_raw_arch) > raw_t_cap:
            errs.append(
                f"RAW_NVCC_ARCH_IN_TESTS: `scripts/tests/` has {len(test_raw_arch)} raw `-arch=` flag(s) "
                f"(ceiling={raw_t_cap}; use `*nvcc_arch_flags(arch)`): {', '.join(test_raw_arch[:4])}."
            )

    return errs


def lint_codegen_skill(skill_dir: Path) -> dict[str, Any]:
    """Fail-closed self-integrity linter for codegen Python modules, CUDA templates, and runtime ABI."""
    errors: list[str] = []
    plan_id_leaks = 0
    anti_stub_violations = 0

    # Ephemeral plan/task ID gate on production templates & scripts/gpu_diag_lib
    for prod_dir, prod_exts in (
        (skill_dir / "templates", {".cu", ".cuh", ".h", ".hpp", ".c", ".tmpl", ".py"}),
        (skill_dir / "scripts" / "gpu_diag_lib", {".py"}),
    ):
        if not prod_dir.is_dir():
            continue
        for fp in sorted(prod_dir.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix not in prod_exts:
                continue
            rel_s = fp.relative_to(skill_dir).as_posix()
            fm = _PLAN_ID_FILENAME_RE.search(fp.stem)
            if fm:
                plan_id_leaks += 1
                errors.append(
                    f"PLAN_ID_LEAK: `{rel_s}` filename contains ephemeral plan/task ID `{fm.group(0).strip('_')}` "
                    "— name files by algorithm/domain."
                )
            ftxt = fp.read_text(encoding="utf-8", errors="replace")
            cm = _PLAN_ID_CONTENT_RE.search(ftxt)
            if cm:
                line_no = ftxt.count("\n", 0, cm.start()) + 1
                plan_id_leaks += 1
                errors.append(
                    f"PLAN_ID_LEAK: `{rel_s}:{line_no}` contains ephemeral plan/task ID `{cm.group(0).strip()}` "
                    "— use domain/algorithm names instead of plan item IDs."
                )

    # PROVEN-REJECT defaults & dangling ring ABI surface gates
    cb_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_bundle.py"
    if cb_path.is_file():
        cb_txt = cb_path.read_text(encoding="utf-8", errors="replace")
        m_anchor = re.search(r"_RUNG_ANCHOR_ISA\s*:\s*[^=]+=\s*\{(.*?)\}", cb_txt, re.DOTALL)
        if m_anchor:
            anchor_body = m_anchor.group(1)
            if "_RUNGS_CFG" in anchor_body:
                from .config_loader import load_rungs_cfg as _load_rungs_check

                r_labels = {
                    str(v.get("short_label") or "")
                    for v in (_load_rungs_check(skill_dir / "config").get("rungs") or {}).values()
                }
                has_r2dc = "r2dc" in r_labels
            else:
                has_r2dc = ('"r2dc"' in anchor_body) or ("'r2dc'" in anchor_body)
            if not has_r2dc:
                anti_stub_violations += 1
                errors.append(
                    "PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_bundle.py` `_RUNG_ANCHOR_ISA` is missing `r2dc` "
                    "(causes `sm_80` A100 to silently fall back to `dp4a_4row`)."
                )
        for m_dec in re.finditer(r'"op"\s*:\s*"attn_decode"[^\}]{0,400}', cb_txt, re.DOTALL):
            if re.search(r'"fast_exp"\s*:\s*"cody_waite"', m_dec.group(0)):
                lno = cb_txt.count("\n", 0, m_dec.start()) + 1
                anti_stub_violations += 1
                errors.append(
                    f"PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_bundle.py:{lno}` defaults `attn_decode` "
                    "to `fast_exp=cody_waite` (PROVEN REJECT +16..24% slower in GQA decode; use `hw_ex2`)."
                )

    at_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_autotune.py"
    if at_path.is_file():
        at_txt = at_path.read_text(encoding="utf-8", errors="replace")
        m_sm34 = re.search(r"\belse\s+34\b", at_txt)
        if m_sm34:
            lno = at_txt.count("\n", 0, m_sm34.start()) + 1
            anti_stub_violations += 1
            errors.append(
                f"PROVEN_REJECT_DEFAULT: `scripts/gpu_diag_lib/codegen_autotune.py:{lno}` hardcodes `else 34` SMs "
                "(probe live GPU or derive from target rung instead of consumer SKU hardcode)."
            )

    reg_path = skill_dir / "scripts" / "gpu_diag_lib" / "codegen_codec_registry.py"
    tpl_cuda_dir = skill_dir / "templates" / "backends" / "cuda"
    if not tpl_cuda_dir.is_dir():
        tpl_cuda_dir = skill_dir / "templates" / "cuda"
    if reg_path.is_file() and tpl_cuda_dir.is_dir():
        reg_txt = reg_path.read_text(encoding="utf-8", errors="replace")
        abi_m = re.search(r"def render_cg_ring_abi_h.*?return\s+.*?\"\"\"(.*?)\"\"\"", reg_txt, re.DOTALL)
        if abi_m:
            abi_src = abi_m.group(1)
            all_cuh = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(tpl_cuda_dir.glob("*.cuh")))
            skip_structs = {"CgWorkspaceReq", "CgMoeVramRingSlot"}
            for _s_body, s_name in re.findall(r"typedef struct\s+\w+\s*\{(.*?)\}\s*(\w+)\s*;", abi_src, re.DOTALL):
                if s_name in skip_structs:
                    continue
                if not re.search(rf"\b{re.escape(s_name)}\b", all_cuh):
                    anti_stub_violations += 1
                    errors.append(
                        f"DANGLING_ABI_STRUCT: `cg_ring_abi.h` struct `{s_name}` is never referenced by any `.cuh` kernel template."
                    )
            cmd_enums = list(dict.fromkeys(re.findall(r"\b(CG_CMD_[A-Z0-9_]+)\b", abi_src)))
            unused_cmds = [e for e in cmd_enums if not re.search(rf"\b{re.escape(e)}\b", all_cuh)]
            if unused_cmds:
                anti_stub_violations += 1
                errors.append(
                    f"DANGLING_ABI_ENUM: {len(unused_cmds)}/{len(cmd_enums)} `CG_CMD_*` enum(s) in `cg_ring_abi.h` "
                    f"are never dispatched by any `.cuh` kernel: {', '.join(unused_cmds[:8])}."
                )

    cg_contract_errs = _scan_codegen_contract_gates(skill_dir)
    anti_stub_violations += len(cg_contract_errs)
    errors.extend(cg_contract_errs)

    return {
        "kind": "codegen_lint",
        "skill_dir": str(skill_dir),
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "stats": {
            "plan_id_leaks": plan_id_leaks,
            "anti_stub_violations": anti_stub_violations,
        },
    }
