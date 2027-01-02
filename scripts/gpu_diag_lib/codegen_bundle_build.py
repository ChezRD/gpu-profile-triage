"""Turnkey multi-rung bundle builder (`gpu_diag.py bundle-build`).

Compiles the pure-C11 multi-rung runtime (`libcg_runtime.{so,a}`) AND every selected
emitted rung's `.cu` translation units into `.fatbin` (cubin + PTX) or `.cubin` artifacts,
transparently routing `legacy_12_4` (`sm_61`/`sm_70`) and unsupported modern SMs through
managed Docker CUDA toolchains while using host `nvcc` whenever supported.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    find_nvidia_bin_optional,
    get_work_tmp_root,
    run_cmd,
)
from .docker_tool import (
    DockerExecSession,
    acquire_docker_session,
    resolve_jobs,
    run_in_docker_session,
)
from .ptxas_tool import (
    _host_nvcc_supported_archs,
    ptxas_supports_split_compile_zero,
    resolve_ptxas_arch_backends,
)
from .verify_cache import acquire_cpu_slot


def _resolve_target_rungs(emitted_rungs: list[str], rungs: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if rungs is None:
        return list(emitted_rungs)
    if isinstance(rungs, str):
        tok = rungs.strip()
        if not tok or tok.lower() in ("all", "all_ext"):
            return list(emitted_rungs)
        req = [x.strip() for x in tok.split(",") if x.strip()]
    else:
        req = [str(x).strip() for x in rungs if str(x).strip()]
    unknown = [r for r in req if r not in emitted_rungs]
    if unknown:
        raise ValueError(
            f"Requested rung(s) not present in bundle: {', '.join(unknown)} "
            f"(emitted: {', '.join(emitted_rungs)})."
        )
    return req


def _build_c11_runtime(
    bdir: Path, out_dir: Path, scratch_dir: Path, *, timeout_secs: int,
) -> tuple[bool, str | None, str | None, list[str]]:
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        return False, None, None, ["BUNDLE_BUILD_NO_CMAKE: `cmake` not found on PATH."]
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    c1 = run_cmd(
        [cmake_bin, "-S", str(bdir), "-B", str(scratch_dir), "-DCG_BUILD_CUDA_TARGETS=OFF", "-Wno-author"],
        timeout=timeout_secs,
    )
    if c1.returncode != 0:
        return False, None, None, [f"BUNDLE_BUILD_RUNTIME_CFG_FAIL(rc={c1.returncode}): {(c1.stderr or c1.stdout).strip()[:400]}"]
    c2 = run_cmd(
        [cmake_bin, "--build", str(scratch_dir), "--target", "cg_runtime", "cg_runtime_static", "-j", str(max(1, min(os.cpu_count() or 2, 4)))],
        timeout=timeout_secs,
    )
    if c2.returncode != 0:
        return False, None, None, [f"BUNDLE_BUILD_RUNTIME_COMPILE_FAIL(rc={c2.returncode}): {(c2.stderr or c2.stdout).strip()[:400]}"]
    so_src = scratch_dir / "libcg_runtime.so"
    a_src = scratch_dir / "libcg_runtime.a"
    so_dst = out_dir / "libcg_runtime.so"
    a_dst = out_dir / "libcg_runtime.a"
    errs: list[str] = []
    if so_src.is_file():
        shutil.copy2(so_src, so_dst)
    else:
        errs.append(f"BUNDLE_BUILD_MISSING_RUNTIME_SO: expected `{so_src}`.")
    if a_src.is_file():
        shutil.copy2(a_src, a_dst)
    else:
        errs.append(f"BUNDLE_BUILD_MISSING_RUNTIME_A: expected `{a_src}`.")
    return (not errs), (str(so_dst) if so_dst.is_file() else None), (str(a_dst) if a_dst.is_file() else None), errs


def build_bundle(
    bundle_dir: Path,
    *,
    rungs: str | list[str] | tuple[str, ...] | None = "all",
    cubin_only: bool = False,
    build_runtime: bool = True,
    runtime_build_dir: Path | None = None,
    jobs: int | None = None,
    prefer_docker_modern: bool = False,
    legacy_image: str = CUDA_LEGACY_IMAGE_DEFAULT,
    modern_image: str = CUDA_MODERN_IMAGE_DEFAULT,
    auto_build: bool | None = None,
    reuse_mode: str | None = None,
    timeout_secs: int = 180,
) -> dict[str, Any]:
    """Build C11 `libcg_runtime.{so,a}` and `.fatbin`/`.cubin` artifacts for all selected bundle rungs."""
    t0 = time.monotonic()
    bdir = Path(bundle_dir).resolve()
    man_p = bdir / "bundle_manifest.json"
    if not man_p.is_file():
        raise ValueError(f"Missing `bundle_manifest.json` under `{bdir}`.")
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "cg_bundle_v2":
        raise ValueError(
            f"Unsupported bundle schema `{manifest.get('schema_version')}` (expected `cg_bundle_v2`). "
            "Emit a v2 bundle via `gpu_diag.py codegen --profile <profile> --rungs <rung> --variants regime --emit-bundle <dir>`."
        )

    emitted_rungs = list(manifest.get("emitted_rungs") or [])
    if not emitted_rungs:
        raise ValueError("Bundle manifest has no `emitted_rungs`.")
    target_rungs = _resolve_target_rungs(emitted_rungs, rungs)
    rungs_meta = manifest.get("rungs") or {}

    tmp_root = get_work_tmp_root()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_bbuild_", dir=str(tmp_root)))
    failures: list[str] = []
    rt_ok = True
    rt_so: str | None = None
    rt_a: str | None = None
    if build_runtime:
        rt_dir = Path(runtime_build_dir).resolve() if runtime_build_dir else (bdir / "build_runtime")
        rt_ok, rt_so, rt_a, rt_errs = _build_c11_runtime(
            bdir, rt_dir, work_dir / "cmake_rt", timeout_secs=timeout_secs,
        )
        failures.extend(rt_errs)

    # Collect unique (rung, anchor_sm, cu_path, out_path, define_name) compile jobs
    compile_jobs: list[dict[str, Any]] = []
    target_archs: list[str] = []
    ext = ".cubin" if cubin_only else ".fatbin"
    for r in target_rungs:
        rm = rungs_meta.get(r)
        if not isinstance(rm, dict):
            failures.append(f"BUNDLE_BUILD_MISSING_RUNG_META: `{r}` absent from manifest `rungs`.")
            continue
        anchor_sm = str(rm.get("anchor_sm") or "").strip()
        if not anchor_sm.startswith("sm_"):
            failures.append(f"BUNDLE_BUILD_BAD_ANCHOR_SM: rung `{r}` has invalid anchor_sm `{anchor_sm}`.")
            continue
        if anchor_sm not in target_archs:
            target_archs.append(anchor_sm)
        seen_cu: set[Path] = set()
        for k in (rm.get("kernels") or []):
            cu_rel = str(k.get("path") or "")
            if not cu_rel:
                continue
            cu_p = (bdir / cu_rel).resolve()
            if cu_p in seen_cu:
                continue
            seen_cu.add(cu_p)
            if not cu_p.is_file():
                failures.append(f"BUNDLE_BUILD_MISSING_CU: `{r}` missing `{cu_rel}`.")
                continue
            compile_jobs.append({
                "rung": r,
                "anchor_sm": anchor_sm,
                "arch_num": anchor_sm[3:],
                "define": f"CG_TARGET_RUNG_{r.upper()}=1",
                "cu_path": cu_p,
                "out_path": cu_p.with_suffix(ext),
                "rung_dir": (bdir / "rungs" / r).resolve(),
            })

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_cuobjdump = find_nvidia_bin_optional("cuobjdump")
    host_supported = _host_nvcc_supported_archs(host_nvcc) if (host_nvcc and host_cuobjdump) else None
    arch_backends = resolve_ptxas_arch_backends(
        target_archs,
        host_nvcc=host_nvcc,
        host_cuobjdump=host_cuobjdump,
        host_supported_archs=host_supported,
        prefer_docker_modern=prefer_docker_modern,
    )
    needs_legacy = any(b == "cuda-legacy" for b in arch_backends.values())
    needs_modern = any(b == "cuda-modern" for b in arch_backends.values())

    common_dir = (bdir / "common").resolve()
    rung_reports: dict[str, dict[str, Any]] = {
        r: {"anchor_sm": str((rungs_meta.get(r) or {}).get("anchor_sm") or ""), "backend": "", "outputs": [], "failed": 0}
        for r in target_rungs
    }
    try:
        with contextlib.ExitStack() as stack:
            legacy_sess: DockerExecSession | None = None
            modern_sess: DockerExecSession | None = None
            if needs_legacy:
                legacy_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-legacy",
                        image=legacy_image,
                        required_paths=[bdir, work_dir],
                        rw_paths=[bdir, work_dir],
                        ro_paths=[],
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )
            if needs_modern:
                modern_sess = stack.enter_context(
                    acquire_docker_session(
                        "cuda-modern",
                        image=modern_image,
                        required_paths=[bdir, work_dir],
                        rw_paths=[bdir, work_dir],
                        ro_paths=[],
                        reuse_mode=reuse_mode,
                        auto_build=auto_build,
                    )
                )

            def _compile_one(job: dict[str, Any]) -> tuple[str, str, str, str | None]:
                r = job["rung"]
                arch = job["anchor_sm"]
                arch_num = job["arch_num"]
                backend = arch_backends[arch]
                sess = legacy_sess if backend == "cuda-legacy" else (modern_sess if backend == "cuda-modern" else None)
                flags: list[str] = ["-cubin" if cubin_only else "-fatbin", "-O3", "-std=c++20"]
                flags.extend(["-gencode", f"arch=compute_{arch_num},code={arch}"])
                if not cubin_only:
                    flags.extend(["-gencode", f"arch=compute_{arch_num},code=compute_{arch_num}"])
                if ptxas_supports_split_compile_zero(nvcc_bin=(host_nvcc if sess is None else None), sess=sess):
                    flags.extend(["-Xptxas", "--split-compile=0"])
                flags.extend([
                    f"-I{common_dir}",
                    f"-I{job['rung_dir']}",
                    f"-D{job['define']}",
                    str(job["cu_path"]),
                    "-o",
                    str(job["out_path"]),
                ])
                if sess is not None:
                    tc = f"docker:{sess.image}"
                    tmp_sub = work_dir / f"{r}_{job['cu_path'].stem}"
                    tmp_sub.mkdir(parents=True, exist_ok=True)
                    res = run_in_docker_session(
                        sess, "/usr/local/cuda/bin/nvcc", flags, timeout=timeout_secs, env={"TMPDIR": str(tmp_sub)},
                    )
                else:
                    assert host_nvcc is not None
                    tc = "host_nvcc"
                    with acquire_cpu_slot():
                        res = run_cmd([host_nvcc, *flags], timeout=timeout_secs)
                if res.returncode != 0 or not job["out_path"].is_file():
                    msg = (res.stderr or res.stdout or "").strip()[:400]
                    return r, tc, str(job["out_path"]), f"BUNDLE_BUILD_NVCC_FAIL({r}/{job['cu_path'].name}, {tc}, rc={res.returncode}): {msg}"
                return r, tc, str(job["out_path"]), None

            n_workers = resolve_jobs(jobs, default_cap=min(6, max(1, len(compile_jobs))))
            if n_workers > 1 and len(compile_jobs) > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = [pool.submit(_compile_one, j) for j in compile_jobs]
                    for fut in as_completed(futs):
                        r, tc, out_s, err = fut.result()
                        rung_reports[r]["backend"] = tc
                        if err:
                            rung_reports[r]["failed"] += 1
                            failures.append(err)
                        else:
                            rung_reports[r]["outputs"].append(out_s)
            else:
                for j in compile_jobs:
                    r, tc, out_s, err = _compile_one(j)
                    rung_reports[r]["backend"] = tc
                    if err:
                        rung_reports[r]["failed"] += 1
                        failures.append(err)
                    else:
                        rung_reports[r]["outputs"].append(out_s)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    for rr in rung_reports.values():
        rr["outputs"].sort()
    fatbin_count = sum(len(rr["outputs"]) for rr in rung_reports.values())
    return {
        "kind": "bundle_build",
        "passed": (len(failures) == 0 and rt_ok),
        "bundle_dir": str(bdir),
        "artifact_format": ("cubin" if cubin_only else "fatbin"),
        "runtime_built": bool(build_runtime and rt_ok),
        "runtime_so": rt_so,
        "runtime_a": rt_a,
        "rungs": rung_reports,
        "fatbin_count": fatbin_count,
        "failures": failures,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
