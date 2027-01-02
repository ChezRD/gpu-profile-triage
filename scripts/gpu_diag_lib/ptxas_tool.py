"""Cross-rung CUDA compilation & `ptxas -v` + SASS spill/trampoline matrix (`sm_61`..`sm_121a`)."""
from __future__ import annotations

import contextlib
import functools
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .codegen_policy_parts.reg_budget import (
    estimate_occupancy_breakdown,
    exact_max_regs_for_launch_bounds,
    min_ctas_for_reg_cap,
)
from .common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    find_nvidia_bin_optional,
    get_work_tmp_root,
    run_cmd,
)
from .cuda_caps import resolve_sm_hw_caps_authoritative
from .docker_tool import (
    DockerExecSession,
    acquire_docker_session,
    docker_namespace,
    resolve_fail_fast,
    resolve_jobs,
    run_in_docker_session,
)
from .ptxas_tool_parts.elf_and_sass import (
    _BAR_RE,
    _CMEM_RE,
    _CUM_STACK_RE,
    _ELF_NORM_HASH_RE,
    _ELF_NORM_INTERNAL_RE,
    _ENTRY_RE,
    _FUNC_PROPS_HDR_RE,
    _PROPS_RE,
    _PTXAS_HAZARD_CODE_RE,
    _SASS_LINE_RE,
    _SMEM_RE,
    _WARN_LINE_RE,
    _classify_cubin_local_callee,
    _demangle_symbols,
    _elf_cstr,
    _extract_cubin_c4_relocs,
    _extract_cubin_local_funcs,
    _extract_cubin_static_smem,
    _parse_cubin_max_threads,
    _parse_cubin_thread_attrs,
    _read_elf64_sections,
    _strip_demangled_params,
    detect_ptxas_hazard_codes,
    elf_section_sha256_diff,
    elf_section_sha256_hashes,
    inspect_bbcfg_sync_hazards,
    inspect_cubin_sass_metrics,
    parse_ptxas_stderr,
)
from .verify_cache import (
    acquire_cpu_slot,
    build_verify_cache_key,
    cached_nvcc_version,
    hash_cuda_tu_closure,
    read_verify_cache,
    verify_cache_enabled,
    write_verify_cache,
)

DEFAULT_RUNGS = ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"]
LEGACY_RUNGS = {"sm_50", "sm_52", "sm_53", "sm_60", "sm_61", "sm_62", "sm_70", "sm_72"}
_ORIG_RUN_CMD = run_cmd
_ORIG_ACQUIRE_DOCKER_SESSION = acquire_docker_session
_ORIG_RUN_IN_DOCKER_SESSION = run_in_docker_session

# Offline fallback table solely for hosts without CUDA headers or a matching live GPU.
# Live `libcuda+cuda.h` and `cuda_occupancy.h` take precedence via `cuda_caps.resolve_sm_hw_caps_authoritative`.
_SM_HW_CAPS: dict[str, tuple[int, int, int, int, int, int, int, int]] = {
    "sm_61": (65536, 64, 32, 98304, 0, 256, 64, 49152),
    "sm_70": (65536, 64, 32, 98304, 0, 256, 64, 98304),
    "sm_75": (65536, 32, 16, 65536, 0, 256, 32, 65536),
    "sm_80": (65536, 64, 32, 167936, 1024, 128, 64, 166912),
    "sm_86": (65536, 48, 16, 102400, 1024, 128, 16, 101376),
    "sm_87": (65536, 48, 16, 167936, 1024, 128, 16, 166912),
    "sm_88": (65536, 48, 16, 102400, 1024, 128, 16, 101376),
    "sm_89": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_90": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_90a": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_100": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_100a": (65536, 64, 32, 233472, 1024, 128, 64, 232448),
    "sm_103": (65536, 64, 32, 233472, 1024, 128, 32, 232448),
    "sm_103a": (65536, 64, 32, 233472, 1024, 128, 32, 232448),
    "sm_107": (65536, 64, 16, 335872, 1024, 128, 16, 334848),
    "sm_107a": (65536, 64, 16, 335872, 1024, 128, 16, 334848),
    "sm_110": (65536, 64, 24, 233472, 1024, 128, 24, 232448),
    "sm_110a": (65536, 64, 24, 233472, 1024, 128, 24, 232448),
    "sm_120": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_120a": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_121": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
    "sm_121a": (65536, 48, 24, 102400, 1024, 128, 24, 101376),
}


def _resolve_sm_hw_caps(arch: str) -> tuple[int, int, int, int, int, int, int, int]:
    caps, _src = resolve_sm_hw_caps_authoritative(arch, fallback_table=_SM_HW_CAPS)
    return caps


_PTXAS_SPLIT_COMPILE_CACHE: dict[str, bool] = {}


def nvcc_arch_flags(arch: str) -> list[str]:
    """Use single-pass `-gencode=arch=compute_<v>,code=sm_<v>` for `a`/`f` suffixes (avoids 2-pass `-arch=sm_90a`)."""
    if arch.startswith("sm_") and arch[-1] in ("a", "f"):
        ver = arch[3:]
        return [f"-gencode=arch=compute_{ver},code={arch}"]
    return [f"-arch={arch}"]


def ptxas_supports_split_compile_zero(
    *,
    nvcc_bin: str | None = None,
    sess: Any = None,
) -> bool:
    """Cached probe for `ptxas --help` `--split-compile` support (never pair with driver `--split-compile 1`)."""
    cache_key = f"docker:{getattr(sess, 'image', 'sess')}" if sess is not None else f"host:{nvcc_bin or 'PATH'}"
    if cache_key in _PTXAS_SPLIT_COMPILE_CACHE:
        return _PTXAS_SPLIT_COMPILE_CACHE[cache_key]
    supported = False
    try:
        if sess is not None:
            from .file_routing import docker_paths_cfg
            cuda_bin = str(docker_paths_cfg()["cuda_bin_dir"])
            res = run_in_docker_session(sess, f"{cuda_bin}/ptxas", ["--help"], timeout=15)
        else:
            ptxas_bin: str | None = None
            if nvcc_bin:
                cand = Path(nvcc_bin).resolve().parent / "ptxas"
                if cand.is_file():
                    ptxas_bin = str(cand)
            ptxas_bin = ptxas_bin or shutil.which("ptxas")
            res = run_cmd([ptxas_bin, "--help"], timeout=15) if ptxas_bin else None
        if res is not None and res.returncode == 0:
            supported = "--split-compile" in ((res.stdout or "") + "\n" + (res.stderr or ""))
    except Exception:
        supported = False
    _PTXAS_SPLIT_COMPILE_CACHE[cache_key] = supported
    return supported


def _estimate_occupancy(
    arch: str,
    regs: int,
    smem_bytes: int,
    block_threads: int,
    barriers: int | None = None,
) -> tuple[int, int, float]:
    """Hardware-exact occupancy model (4-subpartition RF + 128B/256B SMEM alignment + barrier limit)."""
    bd = estimate_occupancy_breakdown(
        arch, regs, smem_bytes, block_threads, barriers, fallback_table=_SM_HW_CAPS
    )
    return int(bd["ctas"]), int(bd["warps"]), float(bd["occ_pct"])


def _analyze_occ_cliff(
    arch: str,
    regs: int,
    smem_bytes: int,
    block_threads: int,
    barriers: int | None = None,
    ctas: int | None = None,
    occ_pct: float | None = None,
    max_overshoot: int = 12,
    min_rel_drop: float = 0.25,
) -> dict[str, Any] | None:
    """Detect unintended register staircase occupancy cliffs (e.g. 128->135 regs dropping 2->1 CTA/SM)."""
    if regs <= 1 or block_threads <= 0:
        return None
    if ctas is None or occ_pct is None:
        ctas, _w, occ_pct = _estimate_occupancy(arch, regs, smem_bytes, block_threads, barriers)
    if ctas <= 0:
        return None
    best_prev_ctas = ctas
    best_prev_occ = occ_pct
    cliff_reg = None
    lo = max(1, regs - max_overshoot)
    for r_try in range(regs - 1, lo - 1, -1):
        c_try, _wt, o_try = _estimate_occupancy(arch, r_try, smem_bytes, block_threads, barriers)
        if c_try > best_prev_ctas:
            best_prev_ctas = c_try
            best_prev_occ = o_try
            cliff_reg = r_try
            break
    if cliff_reg is None or best_prev_ctas <= ctas:
        return None
    rel_drop = (best_prev_ctas - ctas) / float(best_prev_ctas)
    if rel_drop < min_rel_drop:
        return None
    return {
        "cliff_reg": cliff_reg,
        "reg_over": regs - cliff_reg,
        "prev_ctas": best_prev_ctas,
        "cur_ctas": ctas,
        "prev_occ_pct": best_prev_occ,
        "cur_occ_pct": occ_pct,
        "occ_loss_pp": round(best_prev_occ - occ_pct, 1),
        "occ_drop_rel": round(rel_drop, 3),
    }


_COMPILE_ERR_LINE_RE = re.compile(
    r"(?:fatal\s+error|(?<![A-Za-z0-9_])error\s*:|ptxas\s+fatal|nvlink\s+fatal|undefined\s+reference|No\s+such\s+file\s+or\s+directory)",
    re.IGNORECASE,
)
_COMPILE_NOISE_LINE_RE = re.compile(
    r"^(?:Remark:\s*The warnings can be suppressed|\d+\s+errors?\s+detected\s+in\s+the\s+compilation\s+of\b)",
    re.IGNORECASE,
)


_INLINE_MANGLED_RE = re.compile(r"\b(_Z[A-Za-z0-9_]+)\b")


def _demangle_inline_text(text: str) -> str:
    """Replace embedded Itanium C++ mangled symbols (`_Z...`) with short demangled names."""
    found = _INLINE_MANGLED_RE.findall(text)
    if not found:
        return text
    dmap = _demangle_symbols(found)
    return _INLINE_MANGLED_RE.sub(lambda m: dmap.get(m.group(1), m.group(1)), text)


def _extract_compile_error_snippet(stderr: str, stdout: str, max_lines: int = 4) -> str:
    """Prioritize real compiler/ptxas error lines over trailing nvcc Remark/summary boilerplate."""
    raw_lines = [ln.strip() for ln in ((stderr or "") + "\n" + (stdout or "")).splitlines() if ln.strip()]
    err_lines = [ln for ln in raw_lines if _COMPILE_ERR_LINE_RE.search(ln) and not _COMPILE_NOISE_LINE_RE.search(ln)]
    if err_lines:
        return _demangle_inline_text(" ; ".join(err_lines[:max_lines]))
    clean = [ln for ln in raw_lines if not _COMPILE_NOISE_LINE_RE.search(ln)]
    return _demangle_inline_text(" ; ".join((clean or raw_lines)[-max_lines:]))


@functools.lru_cache(maxsize=8)
def _host_nvcc_supported_archs(host_nvcc: str) -> frozenset[str] | None:
    """Query host `nvcc` for supported `sm_XX` code targets (`--list-gpu-code`, fallback `--list-gpu-arch`)."""
    archs: set[str] = set()
    for flag, prefix in (("--list-gpu-code", "sm_"), ("--list-gpu-arch", "compute_")):
        try:
            res = run_cmd([host_nvcc, flag], timeout=10)
        except Exception:
            continue
        if res.returncode != 0:
            continue
        for ln in (res.stdout or "").splitlines():
            tok = ln.strip()
            if tok.startswith(prefix):
                archs.add("sm_" + tok[len(prefix):])
        if archs:
            return frozenset(archs)
    return None


def _arch_supported_by_host(arch: str, host_archs: frozenset[str] | set[str]) -> bool:
    """Return True if `arch` (including `sm_90a`/`sm_100a`/`sm_120a`/`sm_121a` variants) is supported by host `nvcc`.
    Family-specific `f` targets (`sm_90f`, `sm_100f`, `sm_120f`, CUDA 12.9+) require exact membership in `host_archs`.
    """
    if arch in host_archs:
        return True
    return bool(len(arch) > 4 and arch[-1] == "a" and arch[:-1] in host_archs)


def resolve_ptxas_arch_backends(
    target_archs: list[str],
    *,
    host_nvcc: str | None,
    host_cuobjdump: str | None,
    host_supported_archs: frozenset[str] | set[str] | None,
    prefer_docker_modern: bool = False,
) -> dict[str, str]:
    """Resolve per-arch compiler backend (`host` | `cuda-legacy` | `cuda-modern`) with strict `host -> docker` fallback.

    - Host first: any arch supported by host `nvcc` + `cuobjdump` runs natively on host (including legacy rungs on CUDA 12.4 hosts).
    - Docker fallback: archs unsupported by host `nvcc` (or when host `nvcc`/`cuobjdump` is absent) fall back to
      `cuda-legacy` (for `sm_50..sm_72`) or `cuda-modern` (for `sm_75..sm_121a`).
    - Explicit `--docker-modern` (`prefer_docker_modern=True`) forces modern rungs onto `cuda-modern`.
    """
    host_ready = bool(host_nvcc and host_cuobjdump)
    out: dict[str, str] = {}
    for arch in target_archs:
        if prefer_docker_modern and arch not in LEGACY_RUNGS:
            out[arch] = "cuda-modern"
        elif host_ready and host_supported_archs is not None and _arch_supported_by_host(arch, host_supported_archs):
            out[arch] = "host"
        elif arch in LEGACY_RUNGS:
            out[arch] = "cuda-legacy"
        else:
            out[arch] = "cuda-modern"
    return out


def _inspect_launch_bounds_source(source_text: str, arch: str) -> dict[str, Any]:
    """Inspect `__launch_bounds__` clauses on all `__global__` entries using exact 4-SMSP hardware math."""
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source_text, flags=re.DOTALL)
    consts: dict[str, int] = {}
    for m_st in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{([^{}]*)\}", clean):
        sname, body = m_st.group(1), m_st.group(2)
        for m_c in re.finditer(r"\bstatic\s+constexpr\s+int\s+([A-Za-z_]\w*)\s*=\s*(\d+)\s*;", body):
            consts[f"{sname}::{m_c.group(1)}"] = int(m_c.group(2))
            consts[f"gpu_triage_cg::{sname}::{m_c.group(1)}"] = int(m_c.group(2))
    g_matches = list(re.finditer(r"\b__global__\b", clean))
    if not g_matches:
        return {"has_1arg": False, "all_2arg": False, "implied_max_regs": None}

    def _res(tok: str) -> int | None:
        t = tok.strip()
        return int(t) if t.isdigit() else consts.get(t)

    has_1arg = False
    all_2arg = True
    implied: list[int] = []
    for gm in g_matches:
        window = clean[gm.end() : gm.end() + 260]
        m_lb2 = re.match(r"\s*__launch_bounds__\s*\(([^,()]+),\s*([^,()]+)\)", window)
        if m_lb2:
            t_val = _res(m_lb2.group(1))
            c_val = _res(m_lb2.group(2))
            if t_val and c_val and t_val > 0 and c_val > 0:
                implied.append(
                    exact_max_regs_for_launch_bounds(arch, t_val, c_val, fallback_table=_SM_HW_CAPS)
                )
            else:
                all_2arg = False
            continue
        all_2arg = False
        if re.match(r"\s*__launch_bounds__\s*\([^,()]+\)", window):
            has_1arg = True
    return {
        "has_1arg": has_1arg,
        "all_2arg": all_2arg and bool(implied),
        "implied_max_regs": (min(implied) if (all_2arg and implied) else None),
    }


def launch_bounds_implied_max_regs(source_text: str, arch: str) -> int | None:
    """Return min exact 4-SMSP implied reg cap if every `__global__` entry uses a resolvable 2-arg `__launch_bounds__(T, C)`."""
    return _inspect_launch_bounds_source(source_text, arch)["implied_max_regs"]


def run_ptxas_matrix(
    source: Path,
    *,
    archs: list[str] | None = None,
    include_dirs: list[Path] | None = None,
    defines: list[str] | None = None,
    max_regs: int | None = None,
    block_threads: int = 128,
    use_fast_math: bool = False,
    allow_noinline: bool = False,
    allow_noinline_regex: str | None = None,
    strict_sync: bool = False,
    strict_occ: bool = False,
    legacy_image: str = CUDA_LEGACY_IMAGE_DEFAULT,
    modern_image: str = CUDA_MODERN_IMAGE_DEFAULT,
    prefer_docker_modern: bool = False,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
    timeout_secs: int = 120,
    jobs: int | None = None,
    fail_fast: bool | None = None,
) -> dict[str, Any]:
    """Compile `source` to cubin across target SM rungs (`sm_61`..`sm_121a`) and fail closed on spills/warnings."""
    if not source.is_file():
        raise RuntimeError(f"CUDA source not found: `{source}`")
    target_archs = archs or list(DEFAULT_RUNGS)
    inc_dirs = [Path(d).resolve() for d in (include_dirs or [])]
    if source.parent.resolve() not in inc_dirs:
        inc_dirs.append(source.parent.resolve())
    for anc in source.resolve().parents:
        if anc.name in ("src", "csrc") and anc not in inc_dirs:
            inc_dirs.append(anc)
            break

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_cuobjdump = find_nvidia_bin_optional("cuobjdump")
    host_nvdisasm = find_nvidia_bin_optional("nvdisasm")
    host_supported = _host_nvcc_supported_archs(host_nvcc) if (host_nvcc and host_cuobjdump) else None
    arch_backends = resolve_ptxas_arch_backends(
        target_archs,
        host_nvcc=host_nvcc,
        host_cuobjdump=host_cuobjdump,
        host_supported_archs=host_supported,
        prefer_docker_modern=prefer_docker_modern,
    )

    needs_legacy_docker = any(b == "cuda-legacy" for b in arch_backends.values())
    needs_modern_docker = any(b == "cuda-modern" for b in arch_backends.values())

    ptxas_cache_key: str | None = None
    unmocked = (
        run_cmd is _ORIG_RUN_CMD
        and acquire_docker_session is _ORIG_ACQUIRE_DOCKER_SESSION
        and run_in_docker_session is _ORIG_RUN_IN_DOCKER_SESSION
    )
    if unmocked and verify_cache_enabled() and reuse_mode is None:
        tu_sha = hash_cuda_tu_closure(source.resolve(), inc_dirs)
        if tu_sha is not None:
            ptxas_cache_key = build_verify_cache_key(
                "ptxas_matrix",
                {
                    "tu_sha": tu_sha,
                    "ns": docker_namespace(),
                    "archs": list(target_archs),
                    "backends": {k: arch_backends[k] for k in sorted(arch_backends)},
                    "nvcc_ver": cached_nvcc_version(host_nvcc),
                    "legacy_image": legacy_image if needs_legacy_docker else "",
                    "modern_image": modern_image if needs_modern_docker else "",
                    "defines": sorted(defines or ()),
                    "max_regs": max_regs,
                    "block_threads": int(block_threads),
                    "use_fast_math": bool(use_fast_math),
                    "allow_noinline": bool(allow_noinline),
                    "allow_noinline_regex": allow_noinline_regex,
                    "strict_sync": bool(strict_sync),
                    "strict_occ": bool(strict_occ),
                },
            )
            hit = read_verify_cache(ptxas_cache_key)
            if hit is not None:
                hit["source"] = str(source)
                return hit

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_ptxas_", dir=str(tmp_root)))
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    docker_sessions_meta: dict[str, Any] = {}

    required_paths: list[Path] = [source.resolve(), *inc_dirs, work_dir]
    ro_paths: list[Path] = [source.resolve(), *inc_dirs]

    try:
        with contextlib.ExitStack() as stack:
            legacy_sess: DockerExecSession | None = None
            modern_sess: DockerExecSession | None = None

            if needs_legacy_docker:
                legacy_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-legacy",
                        image=legacy_image,
                        required_paths=required_paths,
                        rw_paths=[work_dir],
                        ro_paths=ro_paths,
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
                docker_sessions_meta["cuda-legacy"] = legacy_sess.meta()
            if needs_modern_docker:
                modern_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-modern",
                        image=modern_image,
                        required_paths=required_paths,
                        rw_paths=[work_dir],
                        ro_paths=ro_paths,
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
                docker_sessions_meta["cuda-modern"] = modern_sess.meta()

            eff_fail_fast = resolve_fail_fast(fail_fast)
            cancel_event: threading.Event | None = threading.Event() if eff_fail_fast else None
            src_text_for_lb = source.read_text(encoding="utf-8", errors="replace")

            def _compile_one_arch(arch: str) -> tuple[list[dict[str, Any]], list[str], bool]:
                if cancel_event is not None and cancel_event.is_set():
                    return [], [], True
                rows: list[dict[str, Any]] = []
                failures: list[str] = []
                exec_tmp_arch = work_dir / f"tmp_{arch}"
                exec_tmp_arch.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                out_cubin = work_dir / f"out_{arch}.cubin"
                backend = arch_backends[arch]
                sess = legacy_sess if backend == "cuda-legacy" else (modern_sess if backend == "cuda-modern" else None)
                nvcc_flags = [
                    "-cubin", "-O3", "-std=c++20",
                    *nvcc_arch_flags(arch),
                    "-Werror=all-warnings",
                    "-Xptxas=-v,-warn-lmem-usage,-warn-spills,-Werror",
                ]
                if ptxas_supports_split_compile_zero(nvcc_bin=host_nvcc if sess is None else None, sess=sess):
                    nvcc_flags.extend(["-Xptxas", "--split-compile=0"])
                if use_fast_math:
                    nvcc_flags.append("--use_fast_math")
                lb_src_info = _inspect_launch_bounds_source(src_text_for_lb, arch)
                implied_lb_cap = lb_src_info["implied_max_regs"]
                if max_regs is not None and max_regs > 0 and (implied_lb_cap is None or max_regs < implied_lb_cap):
                    nvcc_flags.append(f"-maxrregcount={max_regs}")
                for d in inc_dirs:
                    nvcc_flags.extend(["-I", str(d)])
                for df in (defines or []):
                    nvcc_flags.append(f"-D{df}")
                nvcc_flags.extend([str(source.resolve()), "-o", str(out_cubin)])

                cancel_kw: dict[str, Any] = {"cancel_event": cancel_event} if cancel_event is not None else {}
                from .file_routing import docker_paths_cfg
                _d_cuda_bin = str(docker_paths_cfg()["cuda_bin_dir"])
                if sess is not None:
                    tc_label = f"docker:{sess.image}"
                    res = run_in_docker_session(sess, f"{_d_cuda_bin}/nvcc", nvcc_flags, timeout=timeout_secs, env={"TMPDIR": str(exec_tmp_arch)}, **cancel_kw)
                else:
                    assert host_nvcc is not None
                    tc_label = "host_nvcc"
                    with acquire_cpu_slot(cancel_event=cancel_event):
                        res = run_cmd([host_nvcc, *nvcc_flags], timeout=timeout_secs, **cancel_kw)
                if cancel_event is not None and cancel_event.is_set():
                    return [], [], True
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                entries, warns = parse_ptxas_stderr((res.stderr or "") + "\n" + (res.stdout or ""))

                if res.returncode != 0:
                    err_snip = _extract_compile_error_snippet(res.stderr or "", res.stdout or "")
                    fail_dmap = _demangle_symbols([e["kernel"] for e in entries]) if entries else {}
                    extra_viols: list[str] = []
                    max_stk = max((e["stack_bytes"] for e in entries), default=0)
                    max_spl_st = max((e["spill_stores"] for e in entries), default=0)
                    max_spl_ld = max((e["spill_loads"] for e in entries), default=0)
                    if max_stk > 0:
                        extra_viols.append(f"STACK({max_stk}B)")
                    if max_spl_st > 0 or max_spl_ld > 0:
                        extra_viols.append(f"SPILL(st={max_spl_st}B,ld={max_spl_ld}B)")
                    extra_viols.append(f"COMPILE_FAILED(rc={res.returncode})")
                    failures.append(f"{arch} ({tc_label}): {', '.join(extra_viols)} | {err_snip}")
                    single_mangled = entries[0]["kernel"] if len(entries) == 1 else ""
                    single_display = fail_dmap.get(single_mangled, single_mangled) if single_mangled else "<compile_error>"
                    rows.append({
                        "arch": arch, "toolchain": tc_label,
                        "kernel": single_display,
                        "kernel_mangled": single_mangled,
                        "regs": entries[0]["regs"] if len(entries) == 1 else 0,
                        "stack_bytes": max_stk, "spill_stores": max_spl_st, "spill_loads": max_spl_ld,
                        "static_smem_bytes": entries[0]["static_smem_bytes"] if len(entries) == 1 else 0,
                        "stl": 0, "ldl": 0, "calls": 0,
                        "exit_trampolines": 0,
                        "ptxas_warnings": [_demangle_inline_text(w) for w in warns],
                        "violations": extra_viols,
                        "elapsed_ms": elapsed_ms,
                    })
                    if eff_fail_fast and failures and cancel_event is not None:
                        cancel_event.set()
                    return rows, failures, False

                # Run cuobjdump -sass + -elf (+ nvdisasm -bbcfg when present) inside the same warm session (or host)
                sass_map: dict[str, dict[str, Any]] = {}
                bbcfg_map: dict[str, dict[str, Any]] = {}
                elf_max_threads: dict[str, int] = {}
                elf_reqntid: dict[str, int] = {}
                elf_static_smem: dict[str, int] = {}
                if out_cubin.is_file():
                    c4_relocs = _extract_cubin_c4_relocs(out_cubin)
                    local_funcs = _extract_cubin_local_funcs(out_cubin)
                    elf_static_smem = _extract_cubin_static_smem(out_cubin)
                    gc_c4_offsets = {off for off, sname in c4_relocs.items() if sname == "cudaGraphSetConditional"}
                    if sess is not None:
                        cres = run_in_docker_session(sess, f"{_d_cuda_bin}/cuobjdump", ["-sass", str(out_cubin)], timeout=60, env={"TMPDIR": str(exec_tmp_arch)}, **cancel_kw)
                        eres = run_in_docker_session(sess, f"{_d_cuda_bin}/cuobjdump", ["-elf", str(out_cubin)], timeout=60, env={"TMPDIR": str(exec_tmp_arch)}, **cancel_kw)
                        bres = run_in_docker_session(sess, f"{_d_cuda_bin}/nvdisasm", ["-bbcfg", str(out_cubin)], timeout=60, env={"TMPDIR": str(exec_tmp_arch)}, **cancel_kw)
                    else:
                        assert host_cuobjdump is not None
                        cres = run_cmd([host_cuobjdump, "-sass", str(out_cubin)], timeout=60, **cancel_kw)
                        eres = run_cmd([host_cuobjdump, "-elf", str(out_cubin)], timeout=60, **cancel_kw)
                        bres = run_cmd([host_nvdisasm, "-bbcfg", str(out_cubin)], timeout=60, **cancel_kw) if host_nvdisasm else None
                    if cancel_event is not None and cancel_event.is_set():
                        return [], [], True
                    if eres.returncode == 0:
                        elf_max_threads, elf_reqntid = _parse_cubin_thread_attrs(eres.stdout)
                    if bres is not None and bres.returncode == 0 and bres.stdout:
                        bbcfg_map = inspect_bbcfg_sync_hazards(bres.stdout)
                    if cres.returncode == 0:
                        sass_map = inspect_cubin_sass_metrics(
                            cres.stdout,
                            graph_cond_c4_offsets=gc_c4_offsets,
                            local_funcs_by_entry=local_funcs,
                            allow_noinline=allow_noinline,
                            allow_noinline_regex=allow_noinline_regex,
                        )
                    else:
                        err_cu = (cres.stderr or cres.stdout or "").strip()[:200]
                        failures.append(f"{arch}: CUOBJDUMP_FAILED(rc={cres.returncode}) | {err_cu}")

                if not entries:
                    failures.append(f"{arch}: 0 entry kernels found in ptxas output")
                if warns:
                    hazards = detect_ptxas_hazard_codes(warns)
                    hz_tag = f" [WGMMA_HAZARD:{','.join(hazards)}]" if hazards else ""
                    failures.append(f"{arch}: PTXAS_WARNINGS({len(warns)}){hz_tag} | {_demangle_inline_text(warns[0])[:160]}")
                demangled_map = _demangle_symbols([e["kernel"] for e in entries])
                for ent in entries:
                    mangled_k = ent["kernel"]
                    display_k = demangled_map.get(mangled_k, mangled_k)
                    sm = sass_map.get(mangled_k, {})
                    stl = int(sm.get("stl", 0))
                    ldl = int(sm.get("ldl", 0))
                    calls = int(sm.get("calls", 0))
                    call_details = list(sm.get("call_details") or [])
                    tramps = int(sm.get("exit_trampolines", 0))
                    gc_calls = int(sm.get("graph_cond_calls", 0))
                    shfl_tramp_spills = int(sm.get("shfl_trampoline_spills", 0))
                    noinline_calls = int(sm.get("noinline_calls", 0))
                    noinline_allowed = int(sm.get("noinline_allowed_calls", 0))
                    noinline_callees = list(sm.get("noinline_callees") or [])
                    slowpath_calls = int(sm.get("slowpath_calls", 0))
                    l1_wipe_loops = list(sm.get("l1_wipe_spin_loops") or [])
                    ldgsts_unawaited = list(sm.get("ldgsts_unawaited_bars") or [])
                    sass_inst_count = int(sm.get("sass_inst_count", 0))
                    text_kb = float(sm.get("text_kb", 0.0))
                    bb_info = bbcfg_map.get(mangled_k, {})
                    bb_pred_warp = list(bb_info.get("pred_warp_ops") or [])
                    bb_bssy_bar = list(bb_info.get("bssy_bar_crossings") or [])
                    bb_sts_lds = list(bb_info.get("sts_lds_no_bar") or [])
                    req_t = elf_reqntid.get(mangled_k)
                    eff_threads = req_t if req_t is not None else elf_max_threads.get(mangled_k, block_threads)
                    eff_smem = max(int(ent["static_smem_bytes"]), int(elf_static_smem.get(mangled_k, 0)))
                    ent["static_smem_bytes"] = eff_smem
                    bd = estimate_occupancy_breakdown(
                        arch, ent["regs"], eff_smem, eff_threads, ent.get("barriers"), fallback_table=_SM_HW_CAPS
                    )
                    ctas, warps, occ = int(bd["ctas"]), int(bd["warps"]), float(bd["occ_pct"])
                    occ_cliff = _analyze_occ_cliff(arch, ent["regs"], eff_smem, eff_threads, ent.get("barriers"), ctas, occ)
                    viols: list[str] = []
                    sync_warns: list[str] = []
                    occ_warns: list[str] = []
                    icache_warns: list[str] = []
                    if bb_pred_warp:
                        msg_pw = f"BBCFG_PREDICATED_WARP_OP({';'.join(bb_pred_warp[:2])})"
                        sync_warns.append(msg_pw)
                        if strict_sync:
                            viols.append(msg_pw)
                    if bb_bssy_bar:
                        msg_bb = f"BBCFG_BSSY_CROSSES_BAR({';'.join(bb_bssy_bar[:2])})"
                        sync_warns.append(msg_bb)
                        if strict_sync:
                            viols.append(msg_bb)
                    if bb_sts_lds:
                        sync_warns.append(f"BBCFG_STS_LDS_NO_BAR({';'.join(bb_sts_lds[:2])})")
                    if occ_cliff is not None:
                        near_hint = (
                            "try `#pragma unroll 1` / UR promotion / `-Xptxas=--register-usage-level=2` (non-`nv_mma_throughput` only); "
                            if int(occ_cliff.get("reg_over") or 0) <= 4
                            else ""
                        )
                        msg_occ = (
                            f"OCCUPANCY_CLIFF_DROP({ent['regs']}r>{occ_cliff['cliff_reg']}r [+{occ_cliff['reg_over']}r]: "
                            f"{occ_cliff['prev_ctas']}->{occ_cliff['cur_ctas']} CTA/SM, "
                            f"{occ_cliff['prev_occ_pct']:.1f}%->{occ_cliff['cur_occ_pct']:.1f}% [-{occ_cliff['occ_drop_rel']*100:.0f}%]; "
                            f"{near_hint}See KB recipe `smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering`)"
                        )
                        occ_warns.append(msg_occ)
                        if strict_occ and (occ_cliff["occ_drop_rel"] >= 0.33 or occ_cliff["cur_occ_pct"] < 50.0):
                            viols.append(msg_occ)
                    if bd["reg_smem_imbalanced"] and bd["next_tier_regs"] is not None:
                        msg_imb = (
                            f"REG_SMEM_IMBALANCE(ctas_reg={bd['ctas_by_regs']}<ctas_smem={bd['ctas_by_smem']} "
                            f"at {ent['regs']}r/{eff_smem}B: try same-tile <={bd['next_tier_regs']}r for "
                            f"{bd['ctas_by_regs'] + 1} CTA/SM or widen tile/stages to use free SMEM; do not halve BN on large-M GEMM without ablate)"
                        )
                        occ_warns.append(msg_imb)
                    if text_kb > 64.0:
                        icache_warns.append(
                            f"ICACHE_BLOAT_RISK({sass_inst_count}i/{text_kb:.1f}KB>64KB:cap #pragma unroll; See KB recipe `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`)"
                        )
                    elif sass_inst_count > 3000:
                        icache_warns.append(
                            f"ICACHE_UNROLL_BLOAT({sass_inst_count}i/{text_kb:.1f}KB>3000i:advisory — check I-cache stall in ncu & ablate before capping inner unroll; See KB recipe `pragma-unroll-sra-mlp-icache-rf-and-smem-rules`)"
                        )
                    if ldgsts_unawaited:
                        viols.append(f"CP_ASYNC_MISSING_WAIT({';'.join(ldgsts_unawaited[:2])}; See KB recipe `compute-sanitizer-cp-async-and-divergent-sync-hazards`)")
                    if l1_wipe_loops:
                        msg_l1 = f"L1_WIPE_IN_SPIN_LOOP({';'.join(l1_wipe_loops[:2])}; See KB recipe `megakernel-grid-barrier-cctl-ivall-vs-cuda-graph-conditionals`)"
                        sync_warns.append(msg_l1)
                        if strict_sync:
                            viols.append(msg_l1)
                    if ent["stack_bytes"] > 0 or ent["cum_stack_bytes"] > 0:
                        viols.append(f"STACK({ent['stack_bytes']}B/cum={ent['cum_stack_bytes']}B: return struct by value vs out-param array/ref, anti-LICM volatile LDS; KB `anti-licm-volatile-lds-and-hash-spill-barrier`)")
                    if ent["spill_stores"] > 0 or ent["spill_loads"] > 0:
                        viols.append(f"SPILL(st={ent['spill_stores']}B,ld={ent['spill_loads']}B: return struct by value vs out-param, anti-LICM volatile LDS; KB `anti-licm-volatile-lds-and-hash-spill-barrier`)")
                    if stl > 0 or ldl > 0:
                        viols.append(f"SASS_SPILL(STL={stl},LDL={ldl}: return struct by value vs out-param array)")
                    if shfl_tramp_spills > 0:
                        viols.append(f"SHFL_TRAMPOLINE_SPILL({shfl_tramp_spills}:hoist shfl.sync out of divergent branch; See KB recipe `ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap`)")
                    if calls > 0:
                        det = f":{';'.join(call_details[:2])}" if call_details else ""
                        hint = ""
                        if (
                            not allow_noinline
                            and allow_noinline_regex is None
                            and noinline_calls == calls
                            and slowpath_calls == 0
                            and shfl_tramp_spills == 0
                            and ent["stack_bytes"] == 0
                            and ent["cum_stack_bytes"] == 0
                            and stl == 0
                            and ldl == 0
                        ):
                            hint = ";0B-stack user __noinline__ — pass --allow-noinline if intentional"
                        viols.append(f"OUTLINED_CALL({calls}{det}{hint})")
                    if max_regs is not None and ent["regs"] > max_regs:
                        if lb_src_info["has_1arg"] or (implied_lb_cap is not None and implied_lb_cap > max_regs):
                            req_c = min_ctas_for_reg_cap(arch, eff_threads, max_regs, fallback_table=_SM_HW_CAPS)
                            if exact_max_regs_for_launch_bounds(arch, eff_threads, req_c, fallback_table=_SM_HW_CAPS) > max_regs:
                                req_c = min(
                                    int(bd["max_ctas_sm"]),
                                    int(bd["ctas_by_warps"]),
                                    req_c + 1,
                                )
                            viols.append(
                                f"LAUNCH_BOUNDS_CAP_IGNORED({ent['regs']}r>{max_regs}r: __launch_bounds__ overrides -maxrregcount; "
                                f"use 2-arg __launch_bounds__({eff_threads}, {req_c}) for <={max_regs}r)"
                            )
                        viols.append(f"REG_CAP({ent['regs']}>{max_regs})")
                    if viols:
                        failures.append(f"{arch} {display_k}: {', '.join(viols)}")
                    rows.append({
                        "arch": arch,
                        "toolchain": tc_label,
                        "kernel": display_k,
                        "kernel_mangled": mangled_k,
                        "regs": ent["regs"],
                        "stack_bytes": ent["stack_bytes"],
                        "cum_stack_bytes": ent["cum_stack_bytes"],
                        "spill_stores": ent["spill_stores"],
                        "spill_loads": ent["spill_loads"],
                        "static_smem_bytes": ent["static_smem_bytes"],
                        "barriers": ent["barriers"],
                        "cmem0_bytes": ent["cmem"].get("cmem[0]", 0),
                        "stl": stl,
                        "ldl": ldl,
                        "calls": calls,
                        "call_details": call_details,
                        "exit_trampolines": tramps,
                        "graph_cond_calls": gc_calls,
                        "shfl_trampoline_spills": shfl_tramp_spills,
                        "noinline_calls": noinline_calls,
                        "noinline_allowed_calls": noinline_allowed,
                        "noinline_callees": noinline_callees,
                        "slowpath_calls": slowpath_calls,
                        "ctas_per_sm": ctas,
                        "ctas_by_regs": int(bd["ctas_by_regs"]),
                        "ctas_by_smem": int(bd["ctas_by_smem"]),
                        "occ_limiting_factor": str(bd["limiting_factor"]),
                        "reg_smem_imbalanced": bool(bd["reg_smem_imbalanced"]),
                        "warps_per_sm": warps,
                        "block_threads_eff": eff_threads,
                        "reqntid_threads": req_t,
                        "bbcfg_pred_warp_ops": bb_pred_warp,
                        "bbcfg_bssy_bar_crossings": bb_bssy_bar,
                        "bbcfg_sts_lds_no_bar": bb_sts_lds,
                        "occupancy_pct": occ,
                        "occ_cliff": occ_cliff,
                        "occ_warnings": occ_warns,
                        "ptxas_warnings": warns,
                        "sync_warnings": sync_warns,
                        "icache_warnings": icache_warns,
                        "sass_inst_count": sass_inst_count,
                        "text_kb": text_kb,
                        "l1_wipe_spin_loop_count": len(l1_wipe_loops),
                        "ldgsts_unawaited_bar_count": len(ldgsts_unawaited),
                        "distinct_bar_ids": list(sm.get("distinct_bar_ids") or []),
                        "violations": viols,
                        "elapsed_ms": elapsed_ms,
                    })
                if eff_fail_fast and failures and cancel_event is not None:
                    cancel_event.set()
                return rows, failures, False

            eff_jobs = resolve_jobs(jobs, default_cap=6)
            results_by_arch: dict[str, tuple[list[dict[str, Any]], list[str], bool]] = {}
            if len(target_archs) > 1 and eff_jobs > 1:
                with ThreadPoolExecutor(max_workers=min(len(target_archs), eff_jobs)) as pool:
                    fut_to_arch = {pool.submit(_compile_one_arch, a): a for a in target_archs}
                    for fut in as_completed(fut_to_arch):
                        if fut.cancelled():
                            continue
                        a_key = fut_to_arch[fut]
                        res_a = fut.result()
                        results_by_arch[a_key] = res_a
                        if eff_fail_fast and res_a[1]:
                            if cancel_event is not None:
                                cancel_event.set()
                            for other_fut in fut_to_arch:
                                if not other_fut.done():
                                    other_fut.cancel()
                    for a_key in target_archs:
                        if a_key not in results_by_arch:
                            results_by_arch[a_key] = ([], [], True)
                arch_outputs = [(a, results_by_arch[a]) for a in target_archs]
            else:
                arch_outputs = []
                for a in target_archs:
                    res_a = _compile_one_arch(a)
                    arch_outputs.append((a, res_a))
                    if eff_fail_fast and res_a[1] and cancel_event is not None:
                        cancel_event.set()
            cancelled_archs: list[str] = []
            for a_key, (a_rows, a_failures, a_cancelled) in arch_outputs:
                if a_cancelled:
                    cancelled_archs.append(a_key)
                else:
                    rows.extend(a_rows)
                    failures.extend(a_failures)

        from .kb_routing import surface_kb_pairs_for_signals

        ptxas_signals: list[str] = []
        for r in rows:
            for v in (r.get("violations") or ()):
                ptxas_signals.append(str(v))
            for _w in (r.get("occ_warnings") or ()):
                ws = str(_w)
                if "REG_SMEM_IMBALANCE" in ws:
                    ptxas_signals.append("REG_SMEM_IMBALANCE")
                else:
                    ptxas_signals.append("OCCUPANCY_CLIFF")
            for w in (r.get("icache_warnings") or ()):
                ptxas_signals.append(str(w))
            if int(r.get("regs") or 0) >= 240 and int(r.get("stack_bytes") or 0) > 0:
                ptxas_signals.append("PTXAS_SPILL")
            if detect_ptxas_hazard_codes([str(w) for w in (r.get("ptxas_warnings") or ())]):
                ptxas_signals.append("PTXAS_HAZARD_CODE")
        kb_guidance = surface_kb_pairs_for_signals(ptxas_signals, max_pairs=4)
        result_payload = {
            "kind": "ptxas_matrix",
            "source": str(source),
            "archs": target_archs,
            "docker_sessions": docker_sessions_meta,
            "passed": len(failures) == 0,
            "early_exit": bool(cancelled_archs),
            "cancelled_archs": cancelled_archs,
            "row_count": len(rows),
            "rows": rows,
            "failures": failures,
            "kb_guidance": kb_guidance,
        }
        all_sessions_reused = all(bool((m or {}).get("container_reused")) for m in docker_sessions_meta.values())
        if ptxas_cache_key is not None and result_payload["passed"] and not result_payload["early_exit"] and all_sessions_reused:
            write_verify_cache(ptxas_cache_key, result_payload)
        return result_payload
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

__all__ = [
    "DEFAULT_RUNGS",
    "LEGACY_RUNGS",
    "_BAR_RE",
    "_CMEM_RE",
    "_CUM_STACK_RE",
    "_ELF_NORM_HASH_RE",
    "_ELF_NORM_INTERNAL_RE",
    "_ENTRY_RE",
    "_FUNC_PROPS_HDR_RE",
    "_PROPS_RE",
    "_PTXAS_HAZARD_CODE_RE",
    "_PTXAS_SPLIT_COMPILE_CACHE",
    "_SASS_LINE_RE",
    "_SMEM_RE",
    "_SM_HW_CAPS",
    "_WARN_LINE_RE",
    "_analyze_occ_cliff",
    "_arch_supported_by_host",
    "_classify_cubin_local_callee",
    "_demangle_inline_text",
    "_demangle_symbols",
    "_elf_cstr",
    "_estimate_occupancy",
    "_extract_compile_error_snippet",
    "_extract_cubin_c4_relocs",
    "_extract_cubin_local_funcs",
    "_extract_cubin_static_smem",
    "_host_nvcc_supported_archs",
    "_inspect_launch_bounds_source",
    "_parse_cubin_max_threads",
    "_parse_cubin_thread_attrs",
    "_read_elf64_sections",
    "_resolve_sm_hw_caps",
    "_strip_demangled_params",
    "detect_ptxas_hazard_codes",
    "elf_section_sha256_diff",
    "elf_section_sha256_hashes",
    "inspect_bbcfg_sync_hazards",
    "inspect_cubin_sass_metrics",
    "launch_bounds_implied_max_regs",
    "nvcc_arch_flags",
    "parse_ptxas_stderr",
    "ptxas_supports_split_compile_zero",
    "resolve_ptxas_arch_backends",
    "run_ptxas_matrix",
]
