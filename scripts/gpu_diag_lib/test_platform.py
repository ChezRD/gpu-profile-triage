"""Host capability probing and platform/requirement classification for `scripts/run_tests.py`.

Zero external dependencies (Python 3 stdlib only). Allows `run_tests.py` to separate
platform-neutral (`common`), NVIDIA CUDA (`cuda`), Intel Arc / Xe (`xe`), and Docker
(`docker`) tests cleanly so running on a CUDA-less / Docker-less host (e.g. an Intel Xe
or CPU-only box) executes every supported test without false failures.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import Any

from .common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    FAIAL_DOCKER_IMAGE_DEFAULT,
    find_nvidia_bin_optional,
)
from .hygiene_tool import _find_jscpd_bin
from .xe_profiler import _detect_intel_card, _find_intel_bin

PLATFORMS: tuple[str, ...] = ("common", "cuda", "xe", "intel_cpu", "docker")
PLATFORM_ALIASES: dict[str, str] = {
    "cpu": "common",
    "nvidia": "cuda",
    "intel-xe": "xe",
    "intel": "xe",
    "sycl": "xe",
    "intel-cpu": "intel_cpu",
    "ocl-cpu": "intel_cpu",
}
PLATFORM_CHOICES: tuple[str, ...] = (
    "auto", "common", "cpu", "cuda", "nvidia", "xe", "intel-xe", "intel_cpu", "intel-cpu", "docker", "all",
)

ALL_CAPABILITIES: tuple[str, ...] = (
    "cuda_gpu",
    "cuda_host_nvcc",
    "cuda_ptxas",
    "cuda_legacy_ptxas",
    "cuda_sanitizer",
    "cuda_profilers",
    "docker_daemon",
    "docker_faial",
    "docker_cuda_legacy",
    "docker_cuda_modern",
    "xe_gpu",
    "xe_toolchain",
    "xe_profilers",
    "opencl_aot",
    "llvm_mca",
    "spirv_val",
    "oclgrind",
    "cliloader",
    "icpx_device_san",
    "gtpin",
    "cc_cmake",
    "clang",
    "rustc",
    "jscpd",
    "tree_sitter",
)

_CAP_GROUPS: dict[str, tuple[str, ...]] = {
    "cuda": ("cuda_gpu", "cuda_host_nvcc", "cuda_ptxas", "cuda_legacy_ptxas", "cuda_sanitizer", "cuda_profilers"),
    "docker": ("docker_daemon", "docker_faial", "docker_cuda_legacy", "docker_cuda_modern"),
    "xe": ("xe_gpu", "xe_toolchain", "xe_profilers", "spirv_val", "oclgrind", "cliloader", "icpx_device_san", "gtpin"),
    "intel_cpu": ("opencl_aot", "llvm_mca", "spirv_val", "oclgrind", "cliloader"),
}

# Patterns identifying platform & concrete tool/hardware requirements in test IDs / sources.
_XE_ID_RE = re.compile(r"(?:\bxe_|_xe_|xe1|xe2|XeSkill|unitrace|ocloc|xpu_smi|ze_info)", re.IGNORECASE)
_DOCKER_ID_RE = re.compile(
    r"(?:docker_tool_pool|docker_status|docker_live|docker_pool|hygiene_docker_pool|"
    r"docker_reap_stale|docker_exec_session|40c_docker_pool|docker_exec_timeout)",
    re.IGNORECASE,
)
_FAIAL_USE_RE = re.compile(
    r"(?:[\"']faial[\"']|\brun_faial\b|faial_tool|faial_and_ptxas|faial_sync|"
    r"faial_exact_bc|faial_inline_ptx|faial_template|faial_launch_bounds|faial_fold|"
    r"faial_drf|faial_cost|faial_ast|faial_profiler|faial_rejected|faial_abs_source|"
    r"faial_handles|faial_builtin|faial_reinterpreted|faial_multi_kernel|faial_scalar|"
    r"faial_0017|faial_and_hygiene|faial_formal_proof|streamk_stage1_full_faial|"
    r"ro_indirect_ptr_byval|switch_fallthrough_return|uint4_and_uint2_subwarp|"
    r"partial_conjunctive_divergence|warp_uniform_tid_div|cvta_bitop_aligned|"
    r"bitwise_loop_range|wave2_faial|cycle2_faial|--faial-cost)",
    re.IGNORECASE,
)
_PTXAS_USE_RE = re.compile(
    r"(?:ptxas-matrix|ptxas_matrix|\brun_ptxas_matrix\b|\bnvcc\b|cuobjdump|nvdisasm|"
    r"sass-verify|sass_verify|sass-inspect|sass_inspect|audit_binary|\"--binary\"|"
    r"'--binary'|nvcc_arch_flags|compile_cubin|compile_cuda)",
    re.IGNORECASE,
)
_LEGACY_ARCH_RE = re.compile(
    r"(?:sm_61|sm_70|r0_dp4a|r0b_volta|all_9_rungs|all_10_sm|all_rungs|legacy_image|cuda-legacy|--rungs[\"'\s,=]+all)",
    re.IGNORECASE,
)
_CODEGEN_VERIFY_RE = re.compile(
    r"(?:\brun_codegen\b|\"codegen\"|'codegen'|codegen_verify|emit_multirung_bundle|build_bundle|autotune_bundle)",
    re.IGNORECASE,
)
_CODEGEN_NOVERIFY_RE = re.compile(r"(?:--no-verify|verify\s*=\s*False)", re.IGNORECASE)
_HYGIENE_JSCPD_FORCE_RE = re.compile(
    r"(?:jscpd|zero_clones|duplicate_gate|body_clones|clone_hint)",
    re.IGNORECASE,
)
_HYGIENE_RUN_RE = re.compile(
    r"(?:\brun_hygiene\b|\"hygiene\"|'hygiene'|standalone_render_hygiene|standalone_hygiene)",
    re.IGNORECASE,
)
_HYGIENE_NODUP_RE = re.compile(r"(?:--no-dup-check|check_dupes\s*=\s*False|dup_check\s*=\s*False)", re.IGNORECASE)
_TREE_SITTER_AST_RE = re.compile(
    r"(?:emit_multirung_bundle|verify_bundle|extract_global_c_abi|parse_cuda_source|prefetch_cuda_asts|"
    r"cuda_ast|tree_sitter|\brun_hygiene\b|\"hygiene\"|'hygiene'|\brun_codegen\b|\"codegen\"|'codegen'|"
    r"codegen_lint|codegen-lint|lint_codegen_skill|bundle-verify|bundle-build|"
    r"C11Bind|RuntimeGraphs|RuntimeCudaGraphs|BundleGate|StrictEdgeGate|Turnkey|FullGraphs|"
    r"PipelineWire|UpdateGraphs|BundleConnectivity|MixedBpwBundle|R6Swa|R6Ue8m7|Fp4I8|Fp8Guard|"
    r"test_launcher_registers_companion_symbols|test_02_qknorm_rope_q_quant)",
    re.IGNORECASE,
)
_SANITIZER_RE = re.compile(r"(?:compute-sanitizer|\brun_sanitize\b|\"sanitize\"|'sanitize'|memcheck|initcheck|racecheck|synccheck)", re.IGNORECASE)
_PROFILER_LIVE_RE = re.compile(r"(?:nsys-capture|ncu-capture|nsys_capture|ncu_capture|live_sm89_ncu|(?:nsys|ncu)_[^.]*_live|sass_stalls_live|sass_conflicts_live)", re.IGNORECASE)
_SYNC_CHECK_RE = re.compile(r"(?:sync-check|\brun_sync_check\b)", re.IGNORECASE)
_CC_CMAKE_RE = re.compile(r"(?:\bcmake\b|\bobjdump\b|libcg_runtime\.so|\bg\+\+\b|build_runtime\s*=\s*True|subprocess\.run\(\s*\[\s*[\"'](?:cc|gcc|g\+\+|cmake|objdump)[\"'])", re.IGNORECASE)
_RUSTC_RE = re.compile(r"(?:[\"']rustc[\"']|\brustc\b\s+--edition)", re.IGNORECASE)
_DOCKER_REAL_RE = re.compile(
    r"(?:--docker-reuse|--docker-modern|docker_status_and_missing_tag|docker_tool_pool|"
    r"hygiene_docker_pool|isolated_portable_copy_docker_live|docker_exec_timeout|"
    r"40c_docker_pool|docker_pool_conflict|warm_docker_containers|ensure_docker_image|"
    r"\"docker\",\s*\"(?:status|warm|down|prune|build|ensure)\")",
    re.IGNORECASE,
)
_MOCK_ONLY_RE = re.compile(r"\bmock\.patch\b", re.IGNORECASE)
_CUDA_GPU_LIVE_RE = re.compile(
    r"(?:probe_live_cuda_device|cudaMalloc|nvidia-smi|cg_linear_exec|cg_moe_linear_exec|"
    r"demo_layer_cycle|run_codegen_bench|--live\b|_live(?:_|\b)|live_gpu|live_silicon|"
    r"live_sm89|live_regime|gpu_lock_contention|autotune_bundle|bundle-autotune|"
    r"streaming_requant|pareto_turnkey|pareto_bundle_wiring|bench_dual_pareto)",
    re.IGNORECASE,
)
_XE_LIVE_RE = re.compile(r"(?:xe_trace_live|xe_hotspots_live|xe_live|live_xe|xe_ocloc_matrix_live)", re.IGNORECASE)


def _expand_cap_tokens(raw: str) -> set[str]:
    out: set[str] = set()
    for tok in re.split(r"[\s,;]+", raw.strip().lower()):
        if not tok:
            continue
        if tok in _CAP_GROUPS:
            out.update(_CAP_GROUPS[tok])
        elif tok in ALL_CAPABILITIES:
            out.add(tok)
    return out


def _nvcc_supports_legacy_sms(nvcc_bin: str) -> bool:
    for flag, prefix in (("--list-gpu-code", "sm_"), ("--list-gpu-arch", "compute_")):
        try:
            r = subprocess.run([nvcc_bin, flag], capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0 and r.stdout.strip():
                sms = {
                    "sm_" + ln.strip()[len(prefix):]
                    for ln in r.stdout.splitlines()
                    if ln.strip().startswith(prefix)
                }
                if sms:
                    return ("sm_61" in sms) and ("sm_70" in sms)
        except Exception:
            continue
    return False


def _probe_docker_images() -> tuple[bool, set[str]]:
    """Return `(daemon_ok, present_repo_tags)` using fast read-only Docker commands (zero auto-build)."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, set()
    try:
        info = subprocess.run([docker_bin, "info"], capture_output=True, text=True, timeout=5, check=False)
        if info.returncode != 0:
            return False, set()
        imgs = subprocess.run(
            [docker_bin, "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if imgs.returncode != 0:
            return True, set()
        tags = {ln.strip() for ln in imgs.stdout.splitlines() if ln.strip() and "<none>" not in ln}
        return True, tags
    except Exception:
        return False, set()


def _probe_cuda_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        r = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode != 0:
            return False
        return any(re.match(r"^\s*\d+\.\d+\s*$", ln) for ln in r.stdout.splitlines())
    except Exception:
        return False


def _probe_host_nvidia_bin(name: str) -> str | None:
    """Locate NVIDIA binary; honors `CUDA_HOME=/nonexistent...` override for clean no-CUDA simulation."""
    ch = os.environ.get("CUDA_HOME", "").strip()
    if ch and not Path(ch).exists() and shutil.which(name) is None:
        return None
    return find_nvidia_bin_optional(name)


def _probe_jscpd() -> bool:
    bin_p = _find_jscpd_bin()
    if not bin_p:
        return False
    try:
        r = subprocess.run([bin_p, "--version"], capture_output=True, text=True, timeout=5, check=False)
        return r.returncode == 0
    except Exception:
        return False


def _has_python_tree_sitter() -> bool:
    if os.environ.get("GPU_TRIAGE_TREE_SITTER_NO_PY", "").strip().lower() in ("1", "true", "yes"):
        return False
    return (
        importlib.util.find_spec("tree_sitter") is not None
        and importlib.util.find_spec("tree_sitter_cuda") is not None
    )


@functools.lru_cache(maxsize=1)
def probe_host_capabilities() -> dict[str, bool]:
    """Probe real local hardware, compilers, profilers, and pre-built Docker images (<0.3s)."""
    cuda_gpu = _probe_cuda_gpu()
    nvcc_bin = _probe_host_nvidia_bin("nvcc")
    cuobjdump_bin = _probe_host_nvidia_bin("cuobjdump")
    cuda_host_nvcc = bool(nvcc_bin and cuobjdump_bin)
    host_legacy_ok = bool(cuda_host_nvcc and nvcc_bin and _nvcc_supports_legacy_sms(nvcc_bin))

    docker_ok, docker_tags = _probe_docker_images()
    docker_faial = bool(shutil.which("faial-drf") or (docker_ok and FAIAL_DOCKER_IMAGE_DEFAULT in docker_tags))
    docker_cuda_legacy = bool(docker_ok and CUDA_LEGACY_IMAGE_DEFAULT in docker_tags)
    docker_cuda_modern = bool(docker_ok and CUDA_MODERN_IMAGE_DEFAULT in docker_tags)

    cuda_ptxas = bool(cuda_host_nvcc or docker_cuda_modern)
    cuda_legacy_ptxas = bool(host_legacy_ok or docker_cuda_legacy)
    cuda_sanitizer = bool(cuda_gpu and _probe_host_nvidia_bin("compute-sanitizer"))
    cuda_profilers = bool(cuda_gpu and _probe_host_nvidia_bin("nsys") and _probe_host_nvidia_bin("ncu"))

    xe_gpu = _detect_intel_card() is not None
    xe_toolchain = bool(_find_intel_bin("ocloc") or _find_intel_bin("icpx"))
    xe_profilers = bool(xe_gpu and (_find_intel_bin("unitrace") or _find_intel_bin("vtune") or _find_intel_bin("intel_gpu_top")))
    opencl_aot_ok = bool(_find_intel_bin("opencl-aot"))
    llvm_mca_ok = bool(shutil.which("llvm-mca") or shutil.which("llvm-mca-18") or shutil.which("llvm-mca-19"))
    spirv_val_ok = shutil.which("spirv-val") is not None
    oclgrind_ok = shutil.which("oclgrind") is not None
    cliloader_ok = shutil.which("cliloader") is not None
    icpx_device_san_ok = bool(xe_gpu and _find_intel_bin("icpx"))
    gtpin_ok = bool(xe_gpu and _find_intel_bin("gtpin"))

    cc_cmake = bool(shutil.which("cmake") and (shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")) and shutil.which("g++"))
    clang_ok = shutil.which("clang") is not None
    rustc_ok = shutil.which("rustc") is not None
    jscpd_ok = _probe_jscpd()
    tree_sitter_ok = bool(_has_python_tree_sitter() or shutil.which("tree-sitter") or docker_faial)

    caps: dict[str, bool] = {
        "cuda_gpu": cuda_gpu,
        "cuda_host_nvcc": cuda_host_nvcc,
        "cuda_ptxas": cuda_ptxas,
        "cuda_legacy_ptxas": cuda_legacy_ptxas,
        "cuda_sanitizer": cuda_sanitizer,
        "cuda_profilers": cuda_profilers,
        "docker_daemon": docker_ok,
        "docker_faial": docker_faial,
        "docker_cuda_legacy": docker_cuda_legacy,
        "docker_cuda_modern": docker_cuda_modern,
        "xe_gpu": xe_gpu,
        "xe_toolchain": xe_toolchain,
        "xe_profilers": xe_profilers,
        "opencl_aot": opencl_aot_ok,
        "llvm_mca": llvm_mca_ok,
        "spirv_val": spirv_val_ok,
        "oclgrind": oclgrind_ok,
        "cliloader": cliloader_ok,
        "icpx_device_san": icpx_device_san_ok,
        "gtpin": gtpin_ok,
        "cc_cmake": cc_cmake,
        "clang": clang_ok,
        "rustc": rustc_ok,
        "jscpd": jscpd_ok,
        "tree_sitter": tree_sitter_ok,
    }

    disabled = _expand_cap_tokens(os.environ.get("GPU_TRIAGE_DISABLE_CAPS", ""))
    for k in disabled:
        caps[k] = False
    enabled = _expand_cap_tokens(os.environ.get("GPU_TRIAGE_ENABLE_CAPS", ""))
    for k in enabled:
        caps[k] = True
    return caps


def resolve_platform_filter(platform_args: list[str]) -> tuple[set[str], bool]:
    """Resolve `--platform` args into `(allowed_platforms, auto_filter_by_host_caps)`.

    Default (`[]` or `["auto"]`): allow all platforms and filter each test against probed host capabilities.
    Explicit `--platform all`: allow all platforms with auto-cap filtering OFF unless overridden.
    Explicit `--platform common|xe|cuda|docker`: filter to those platforms AND still filter missing caps
    unless `--strict-platform` is passed by caller.
    """
    if not platform_args:
        return set(PLATFORMS), True
    norm: list[str] = []
    for raw in platform_args:
        tok = raw.strip().lower()
        tok = PLATFORM_ALIASES.get(tok, tok)
        if tok not in ("auto", "all", *PLATFORMS):
            raise SystemExit(f"Unknown platform `{raw}` (available: {', '.join(PLATFORM_CHOICES)})")
        norm.append(tok)
    if "all" in norm:
        return set(PLATFORMS), False
    if norm == ["auto"]:
        return set(PLATFORMS), True
    out = {t for t in norm if t in PLATFORMS}
    if not out:
        return set(PLATFORMS), True
    return out, True


def classify_test_platform(
    tc: unittest.TestCase,
    *,
    tier: str,
    source_blob: str,
) -> tuple[str, frozenset[str]]:
    """Return `(platform, required_capabilities)` for a discovered unittest TestCase."""
    tid = tc.id()
    cls = type(tc)
    meth_name = getattr(tc, "_testMethodName", "")
    meth = getattr(cls, meth_name, None)

    explicit_plat = getattr(meth, "PLATFORM", None) or getattr(cls, "PLATFORM", None)
    explicit_caps = getattr(meth, "REQUIRES_CAPS", None)
    if explicit_caps is None:
        explicit_caps = getattr(cls, "REQUIRES_CAPS", None)

    reqs: set[str] = set()
    if explicit_caps is not None:
        reqs.update(str(c) for c in explicit_caps)
    else:
        is_mock_only = bool(_MOCK_ONLY_RE.search(source_blob)) and tier == "unit"
        needs_jscpd = bool(
            _HYGIENE_JSCPD_FORCE_RE.search(tid)
            or _HYGIENE_JSCPD_FORCE_RE.search(source_blob)
            or ((_HYGIENE_RUN_RE.search(tid) or _HYGIENE_RUN_RE.search(source_blob)) and not _HYGIENE_NODUP_RE.search(source_blob))
        )
        needs_ts = bool(_TREE_SITTER_AST_RE.search(tid) or _TREE_SITTER_AST_RE.search(source_blob))
        if tier == "unit":
            if _CC_CMAKE_RE.search(source_blob) and not is_mock_only:
                reqs.add("cc_cmake")
            if _RUSTC_RE.search(source_blob) and not is_mock_only:
                reqs.add("rustc")
            if needs_jscpd and not is_mock_only:
                reqs.add("jscpd")
            if needs_ts and not is_mock_only and ("codegen_lint" in tid.lower() or "codegen-lint" in source_blob.lower() or "emit_multirung_bundle" in source_blob):
                reqs.add("tree_sitter")
        elif tier == "static":
            if _DOCKER_REAL_RE.search(tid) or (_DOCKER_REAL_RE.search(source_blob) and not _MOCK_ONLY_RE.search(source_blob)):
                reqs.add("docker_daemon")
            if _FAIAL_USE_RE.search(tid) or _FAIAL_USE_RE.search(source_blob):
                reqs.add("docker_faial")
            if _CODEGEN_VERIFY_RE.search(source_blob) and not _CODEGEN_NOVERIFY_RE.search(source_blob):
                reqs.update({"cuda_ptxas", "docker_faial", "jscpd", "tree_sitter"})
            if _PTXAS_USE_RE.search(tid) or _PTXAS_USE_RE.search(source_blob):
                reqs.add("cuda_ptxas")
            if (_LEGACY_ARCH_RE.search(tid) or _LEGACY_ARCH_RE.search(source_blob)) and "cuda_ptxas" in reqs:
                reqs.add("cuda_legacy_ptxas")
            if needs_jscpd:
                reqs.add("jscpd")
            if needs_ts:
                reqs.add("tree_sitter")
            if _SYNC_CHECK_RE.search(tid) or _SYNC_CHECK_RE.search(source_blob):
                reqs.add("clang")
            if _CC_CMAKE_RE.search(source_blob):
                reqs.add("cc_cmake")
            if _RUSTC_RE.search(source_blob):
                reqs.add("rustc")
            if "isolated_portable_copy" in tid.lower():
                reqs.update({"cuda_ptxas", "jscpd", "tree_sitter"})
            if "25_unified_toolchain_subcommands" in tid.lower() or "44_ozaki_fp32_boundary" in tid.lower():
                reqs.update({"cuda_ptxas", "docker_faial", "jscpd", "tree_sitter"})
            if (
                "codegen_verify" in tid.lower()
                or "20_vlm_vision" in tid.lower()
                or "19_extended_training" in tid.lower()
                or "qknorm_rope_q_quant" in tid.lower()
            ):
                reqs.update({"cuda_ptxas", "docker_faial", "jscpd", "tree_sitter"})
        else:
            # tier in ("gpu", "e2e")
            if _XE_ID_RE.search(tid) and (_XE_LIVE_RE.search(tid) or _XE_LIVE_RE.search(source_blob)):
                reqs.add("xe_gpu")
                if "ocloc" in source_blob.lower():
                    reqs.add("xe_toolchain")
                if any(k in source_blob.lower() for k in ("unitrace", "vtune", "intel_gpu_top")):
                    reqs.add("xe_profilers")
            elif _DOCKER_ID_RE.search(tid):
                reqs.add("docker_daemon")
                if "faial" in source_blob.lower() or "hygiene" in tid.lower() or "43b_isolated_portable" in tid.lower():
                    reqs.add("docker_faial")
                if "cuda-legacy" in source_blob.lower() or "legacy" in tid.lower():
                    reqs.add("docker_cuda_legacy")
                if "cuda-modern" in source_blob.lower() or "modern" in tid.lower():
                    reqs.add("docker_cuda_modern")
            else:
                if _CUDA_GPU_LIVE_RE.search(tid) or _CUDA_GPU_LIVE_RE.search(source_blob) or tier == "gpu" or "gpu_fp64_parity" in tid.lower():
                    reqs.update({"cuda_gpu", "cuda_host_nvcc"})
                if _PTXAS_USE_RE.search(tid) or _PTXAS_USE_RE.search(source_blob):
                    reqs.add("cuda_ptxas")
                if _LEGACY_ARCH_RE.search(tid) or _LEGACY_ARCH_RE.search(source_blob):
                    reqs.add("cuda_legacy_ptxas")
                if (
                    _FAIAL_USE_RE.search(tid)
                    or _FAIAL_USE_RE.search(source_blob)
                    or "router_faial" in tid.lower()
                    or (_CODEGEN_VERIFY_RE.search(source_blob) and not _CODEGEN_NOVERIFY_RE.search(source_blob))
                ):
                    reqs.add("docker_faial")
                if _SANITIZER_RE.search(tid) or _SANITIZER_RE.search(source_blob):
                    reqs.add("cuda_sanitizer")
                if _PROFILER_LIVE_RE.search(tid) or _PROFILER_LIVE_RE.search(source_blob):
                    reqs.add("cuda_profilers")
                if _CC_CMAKE_RE.search(source_blob):
                    reqs.add("cc_cmake")
                if _RUSTC_RE.search(source_blob):
                    reqs.add("rustc")
                if needs_jscpd:
                    reqs.add("jscpd")
                if needs_ts or tier == "e2e":
                    reqs.add("tree_sitter")
                if _DOCKER_REAL_RE.search(source_blob) and not _MOCK_ONLY_RE.search(source_blob):
                    reqs.add("docker_daemon")

    if explicit_plat in PLATFORMS:
        plat = str(explicit_plat)
    elif _XE_ID_RE.search(tid):
        plat = "xe"
    elif _DOCKER_ID_RE.search(tid) or ("docker_daemon" in reqs and "cuda_gpu" not in reqs and "cuda_ptxas" not in reqs):
        plat = "docker"
    elif (
        reqs & {"cuda_gpu", "cuda_host_nvcc", "cuda_ptxas", "cuda_legacy_ptxas", "cuda_sanitizer", "cuda_profilers", "docker_faial", "docker_cuda_legacy", "docker_cuda_modern"}
        or (tier != "unit" and (".faial." in tid or ".audit." in tid or ".codegen." in tid))
    ):
        plat = "cuda"
    else:
        plat = "common"

    return plat, frozenset(reqs)


def missing_capabilities(reqs: frozenset[str], host_caps: dict[str, bool]) -> tuple[str, ...]:
    """Return sorted tuple of required capability names absent on this host."""
    return tuple(sorted(c for c in reqs if not host_caps.get(c, False)))


def format_host_caps_summary(host_caps: dict[str, bool]) -> str:
    """Compact one-line digest of host capabilities for `run_tests.py` banner."""
    keys = (
        "cuda_gpu", "cuda_host_nvcc", "cuda_ptxas", "cuda_legacy_ptxas",
        "docker_daemon", "docker_faial", "xe_gpu", "xe_toolchain", "cc_cmake", "rustc", "jscpd",
    )
    return ", ".join(f"{k}={int(bool(host_caps.get(k, False)))}" for k in keys)


def platform_matrix_report(
    all_metas: list[dict[str, Any]],
    host_caps: dict[str, bool],
    tiers: tuple[str, ...],
) -> dict[str, Any]:
    """Build structured platform x tier breakdown for `--list-platforms` and unit tests."""
    by_plat: dict[str, dict[str, Any]] = {}
    for p in PLATFORMS:
        p_metas = [m for m in all_metas if m["platform"] == p]
        runnable = [m for m in p_metas if not missing_capabilities(m["requires"], host_caps)]
        tier_map = {
            t: {
                "total": sum(1 for m in p_metas if m["tier"] == t),
                "runnable": sum(1 for m in runnable if m["tier"] == t),
            }
            for t in tiers
        }
        miss_counts: dict[str, int] = {}
        for m in p_metas:
            for mc in missing_capabilities(m["requires"], host_caps):
                miss_counts[mc] = miss_counts.get(mc, 0) + 1
        by_plat[p] = {
            "total": len(p_metas),
            "runnable": len(runnable),
            "tiers": tier_map,
            "missing_cap_hits": dict(sorted(miss_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
    return {
        "host_caps": dict(host_caps),
        "platforms": by_plat,
        "total": len(all_metas),
        "runnable": sum(v["runnable"] for v in by_plat.values()),
    }
