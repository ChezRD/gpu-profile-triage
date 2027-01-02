"""Intel Xe cross-rung AOT matrix (`xe-ocloc-matrix`) and validation-layer runner (`xe-sanitize`)."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..common import atomic_write_json, run_cmd
from ..config_loader import load_xe_audit_checks_cfg
from ..xe_caps import estimate_xe_occupancy, get_xe_arch_caps, resolve_xe_rungs
from .asm_parser import _collect_asm_dir, _disasm_with_ocloc, _extract_aot_zebins_from_elf, _find_bin

_SANITIZE_CFG = load_xe_audit_checks_cfg().get("sanitize") or {}
_SANITIZE_L0_ENV: dict[str, str] = {
    str(k): str(v) for k, v in (_SANITIZE_CFG.get("l0_env_vars") or {}).items()
}
_SANITIZE_L0_LAYERS: tuple[str, ...] = tuple(str(x) for x in (_SANITIZE_CFG.get("l0_layer_names") or ()))
_SANITIZE_VK_LAYER_JSON = Path(str(_SANITIZE_CFG.get("vk_layer_json") or "/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json"))
_SANITIZE_ERR_RE = re.compile(str(_SANITIZE_CFG.get("error_regex") or r"(ZE_RESULT_ERROR_[A-Z0-9_]+)"), re.IGNORECASE)


def _compile_and_audit_xe_rung(
    arch: str,
    target_file: Path,
    tdir: Path,
    *,
    ext: str,
    ocloc: str | None,
    icpx: str | None,
    extra_opts: list[str] | None,
    timeout_secs: int,
    max_grf: int | None,
    wg_threads: int,
    allow_private_mem: bool,
    allow_indirect_grf: bool,
    run_cmd_fn: Callable[..., Any] = run_cmd,
    find_bin_fn: Callable[[str], str | None] = _find_bin,
) -> dict[str, Any]:
    caps = get_xe_arch_caps(arch)
    out_dir = tdir / arch.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_bin: Path | None = None
    if ext in (".cl", ".spv"):
        if not ocloc:
            raise RuntimeError("`ocloc` not found. Install `intel-ocloc`.")
        cmd = [ocloc, "compile", "-device", arch, "-file", str(target_file), "-output_no_suffix", "-out_dir", str(out_dir)]
        if ext == ".spv":
            cmd.append("-spirv_input")
        if extra_opts:
            cmd.extend(["-options", " ".join(extra_opts)])
    else:
        if not icpx:
            raise RuntimeError("`icpx` not found. Source `/opt/intel/oneapi/setvars.sh`.")
        out_bin = out_dir / "a.so"
        cmd = [
            icpx, "-fsycl", "-O2", "-shared", "-fPIC", str(target_file),
            "-fsycl-targets=spir64_gen",
            "-Xsycl-target-backend", f"-device {arch}",
            *(extra_opts or []),
            "-o", str(out_bin),
        ]
    res = run_cmd_fn(cmd, timeout=timeout_secs)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    retry_mgr = bool(re.search(r"RetryManager.*recompilation", combined, re.IGNORECASE))
    fp64_err = bool(
        re.search(r"double type is not supported|fp64.*not supported|cl_khr_fp64", combined, re.IGNORECASE)
        and res.returncode != 0
    )

    isa_kernels: list[dict[str, Any]] = []
    if res.returncode == 0 and ocloc:
        if ext in (".cl", ".spv"):
            bins = sorted(out_dir.glob("*.bin"))
            for b_idx, bf in enumerate(bins):
                ddir = out_dir / f"disasm_{b_idx}"
                ddir.mkdir(exist_ok=True)
                _disasm_with_ocloc(ocloc, bf, ddir, preferred_arch=arch, run_cmd_fn=run_cmd_fn)
                isa_kernels.extend(_collect_asm_dir(ddir, "ocloc_disasm", arch=arch, find_bin_fn=find_bin_fn))
        elif out_bin is not None and out_bin.is_file():
            isa_kernels.extend(_extract_aot_zebins_from_elf(out_bin, ocloc, preferred_arch=arch, run_cmd_fn=run_cmd_fn, find_bin_fn=find_bin_fn))

    ze_spill_bytes = 0
    ze_private_bytes = 0
    asm_spill_ops = 0
    indirect_grf_ops = 0
    dg2_block2d_ops = 0
    dpas_ops = 0
    dpasw_ops = 0
    dp4a_ops = 0
    fp64_ops = 0
    spilled_kernels: list[str] = []
    private_kernels: list[str] = []
    indirect_grf_kernels: list[str] = []
    grf_cliff_kernels: list[str] = []
    slm_cliff_kernels: list[str] = []
    max_grf_seen = 0
    min_occ_pct: float | None = None
    kernel_rows: list[dict[str, Any]] = []

    for k in isa_kernels:
        kn = k.get("display_name") or k["kernel"]
        sb = int(k.get("spill_mem_bytes") or 0)
        pb = int(k.get("private_mem_bytes") or 0)
        a_sp = int(k.get("asm_spill_ops") or 0)
        ig = int(k.get("indirect_grf_ops") or 0)
        b2d = int(k.get("block2d_ops") or 0)
        grf = int(k.get("grf") or caps["default_grf"])
        simd = int(k.get("simd") or caps["native_simd"])
        slm = int(k.get("slm_bytes") or 0)
        occ = estimate_xe_occupancy(
            arch,
            grf,
            simd,
            slm,
            wg_threads=wg_threads,
            eu_thread_count=k.get("eu_thread_count"),
        )
        ze_spill_bytes += sb
        ze_private_bytes += pb
        asm_spill_ops += a_sp
        indirect_grf_ops += ig
        dpas_ops += int(k.get("dpas") or 0)
        dpasw_ops += int(k.get("dpasw") or 0)
        dp4a_ops += int(k.get("dp4a") or 0)
        fp64_ops += int(k.get("fp64_ops") or 0)
        if not caps["has_block2d"]:
            dg2_block2d_ops += b2d
        max_grf_seen = max(max_grf_seen, grf)
        min_occ_pct = occ["occ_pct"] if min_occ_pct is None else min(min_occ_pct, occ["occ_pct"])
        if sb > 0 or a_sp > 0:
            spilled_kernels.append(f"{kn}:{sb}B/{a_sp}op")
        if pb > 0:
            private_kernels.append(f"{kn}:{pb}B")
        if ig > 0:
            indirect_grf_kernels.append(f"{kn}:{ig}op")
        if occ["grf_cliff"]:
            grf_cliff_kernels.append(f"{kn}:{grf}g/{occ['threads_per_xve']}t")
        if occ["slm_cliff"]:
            slm_cliff_kernels.append(f"{kn}:{slm}B->{occ['slm_allocated_bytes']}B")
        kernel_rows.append({
            "kernel": k["kernel"],
            "display_name": kn,
            "simd": simd,
            "grf": grf,
            "eu_thread_count": occ["threads_per_xve"],
            "max_threads_per_xve": occ["max_threads_per_xve"],
            "wgs_per_xc": occ["wgs_per_xc"],
            "occ_pct": occ["occ_pct"],
            "limiting_factor": occ["limiting_factor"],
            "grf_cliff": occ["grf_cliff"],
            "slm_bytes": slm,
            "slm_allocated_bytes": occ["slm_allocated_bytes"],
            "slm_cliff": occ["slm_cliff"],
            "spill_mem_bytes": sb,
            "asm_spill_ops": a_sp,
            "spill_stores": int(k.get("spill_stores") or 0),
            "spill_loads": int(k.get("spill_loads") or 0),
            "private_mem_bytes": pb,
            "indirect_grf_ops": ig,
            "dpas": int(k.get("dpas") or 0),
            "dpasw": int(k.get("dpasw") or 0),
            "dp4a": int(k.get("dp4a") or 0),
            "block2d_ops": b2d,
            "fp64_ops": int(k.get("fp64_ops") or 0),
            "instructions": int(k.get("instructions") or 0),
        })

    fail_reasons: list[str] = []
    if res.returncode != 0:
        fail_reasons.append("COMPILE_FAIL")
    elif not kernel_rows:
        fail_reasons.append("ZERO_KERNELS")
    if ze_spill_bytes > 0 or asm_spill_ops > 0:
        fail_reasons.append("SPILL")
    if ze_private_bytes > 0 and not allow_private_mem:
        fail_reasons.append("PRIVATE_MEM")
    if indirect_grf_ops > 0 and not allow_indirect_grf:
        fail_reasons.append("INDIRECT_GRF")
    if dg2_block2d_ops > 0:
        fail_reasons.append("DG2_BLOCK2D_HANG")
    if max_grf is not None and max_grf_seen > max_grf:
        fail_reasons.append(f"MAX_GRF_EXCEEDED({max_grf_seen}>{max_grf})")

    return {
        "arch": caps["arch"],
        "family": caps["family"],
        "form_factor": caps["form_factor"],
        "grf_bytes": int(caps["grf_bytes"]),
        "xmx_lanes": int(caps["xmx_lanes"]),
        "has_vrt": bool(caps["has_vrt"]),
        "ok": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
        "returncode": res.returncode,
        "elapsed_ms": ms,
        "kernel_count": len(kernel_rows),
        "spills_mentioned": len(spilled_kernels),
        "asm_spill_ops": asm_spill_ops,
        "retry_manager_recompiled": retry_mgr,
        "ze_spill_bytes": ze_spill_bytes,
        "ze_private_bytes": ze_private_bytes,
        "indirect_grf_ops": indirect_grf_ops,
        "dg2_block2d_ops": dg2_block2d_ops,
        "dpas_ops": dpas_ops,
        "dpasw_ops": dpasw_ops,
        "dp4a_ops": dp4a_ops,
        "fp64_ops": fp64_ops,
        "max_grf": max_grf_seen,
        "min_occ_pct": min_occ_pct if min_occ_pct is not None else 0.0,
        "spilled_kernels": spilled_kernels[:15],
        "private_kernels": private_kernels[:15],
        "indirect_grf_kernels": indirect_grf_kernels[:15],
        "grf_cliff_kernels": grf_cliff_kernels[:15],
        "slm_cliff_kernels": slm_cliff_kernels[:15],
        "fp64_unsupported": fp64_err,
        "kernels": kernel_rows[:40],
        "tail": combined.strip()[-400:],
    }


def xe_ocloc_matrix(
    target_file: Path,
    *,
    archs: str | list[str] | tuple[str, ...] | None = None,
    extra_opts: list[str] | None = None,
    json_out: Path | None = None,
    timeout_secs: int = 180,
    max_grf: int | None = None,
    wg_threads: int = 256,
    allow_private_mem: bool = False,
    allow_indirect_grf: bool = False,
    jobs: int | None = None,
    run_cmd_fn: Callable[..., Any] = run_cmd,
    find_bin_fn: Callable[[str], str | None] = _find_bin,
) -> dict[str, Any]:
    """Cross-arch Intel Xe AOT compilation + ISA/spill/GRF/occupancy matrix (full parity with `ptxas-matrix`)."""
    if not target_file.is_file():
        raise RuntimeError(f"Target source/SPIR-V file not found: `{target_file}`")
    ocloc = find_bin_fn("ocloc")
    icpx = find_bin_fn("icpx")
    rungs = resolve_xe_rungs(archs)
    ext = target_file.suffix.lower()
    if ext in (".cl", ".spv") and not ocloc:
        raise RuntimeError("`ocloc` not found. Install `intel-ocloc`.")
    if ext not in (".cl", ".spv") and not icpx:
        raise RuntimeError("`icpx` not found. Source `/opt/intel/oneapi/setvars.sh`.")

    max_workers = max(1, min(int(jobs or 4), len(rungs)))
    rows_by_arch: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="xe_ocloc_mat_") as td:
        tdir = Path(td)
        kw = {
            "ext": ext,
            "ocloc": ocloc,
            "icpx": icpx,
            "extra_opts": extra_opts,
            "timeout_secs": timeout_secs,
            "max_grf": max_grf,
            "wg_threads": wg_threads,
            "allow_private_mem": allow_private_mem,
            "allow_indirect_grf": allow_indirect_grf,
            "run_cmd_fn": run_cmd_fn,
            "find_bin_fn": find_bin_fn,
        }
        if max_workers == 1:
            for arch in rungs:
                rows_by_arch[arch] = _compile_and_audit_xe_rung(arch, target_file, tdir, **kw)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {arch: pool.submit(_compile_and_audit_xe_rung, arch, target_file, tdir, **kw) for arch in rungs}
                for arch in rungs:
                    rows_by_arch[arch] = futs[arch].result()

    rows = [rows_by_arch[a] for a in rungs]
    all_ok = all(r["ok"] for r in rows)

    divergence: list[str] = []
    xe1_spills = [r["arch"] for r in rows if r["grf_bytes"] == 32 and (r["ze_spill_bytes"] > 0 or r["asm_spill_ops"] > 0)]
    xe23_clean = [r["arch"] for r in rows if r["grf_bytes"] == 64 and r["returncode"] == 0 and r["ze_spill_bytes"] == 0 and r["asm_spill_ops"] == 0]
    if xe1_spills and xe23_clean:
        divergence.append(
            f"32B_GRF_SPILL_ON_XE1_ONLY: spills on {', '.join(xe1_spills)} (32B GRF) while clean on {', '.join(xe23_clean)} (64B GRF) — split tile size or use dpasw for Xe1 rung."
        )
    has_xmx_rungs = [r["arch"] for r in rows if r["dpas_ops"] > 0]
    no_xmx_fails = [r["arch"] for r in rows if r["xmx_lanes"] == 0 and r["returncode"] != 0]
    if has_xmx_rungs and no_xmx_fails:
        divergence.append(
            f"NO_XMX_IGPU_BUILD_FAIL: uses DPAS on {', '.join(has_xmx_rungs)} but fails on non-XMX iGPU {', '.join(no_xmx_fails)} (Xe-LPG) — add SIMD16 DP4a fallback rung."
        )
    grf_cliff_rungs = [r["arch"] for r in rows if r["grf_cliff_kernels"]]
    if grf_cliff_rungs:
        divergence.append(
            f"GRF_OCCUPANCY_CLIFF: reduced threads/XVE on {', '.join(grf_cliff_rungs)} (check grf_cliff_kernels)."
        )

    report = {
        "kind": "xe_ocloc_matrix",
        "target": str(target_file),
        "passed": all_ok,
        "summary": {
            "rungs": len(rows),
            "passed_rungs": sum(1 for r in rows if r["ok"]),
            "failed_rungs": [r["arch"] for r in rows if not r["ok"]],
            "spill_rungs": [r["arch"] for r in rows if r["ze_spill_bytes"] > 0 or r["asm_spill_ops"] > 0],
            "private_mem_rungs": [r["arch"] for r in rows if r["ze_private_bytes"] > 0],
            "indirect_grf_rungs": [r["arch"] for r in rows if r["indirect_grf_ops"] > 0],
            "max_grf_seen": max((r["max_grf"] for r in rows), default=0),
            "worst_occ_pct": min((r["min_occ_pct"] for r in rows if r["kernel_count"] > 0), default=0.0),
            "divergence": divergence,
        },
        "archs": rows,
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report


def xe_sanitize(
    cmd_argv: list[str],
    *,
    backend: str = "auto",
    timeout_secs: int = 180,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run target with Intel Level Zero / Unified Runtime / Vulkan validation layers enabled (parity with `sanitize`)."""
    if not cmd_argv:
        raise RuntimeError("Provide target command after `--` for `xe-sanitize`.")
    env = dict(os.environ)
    enabled_layers: list[str] = []
    if backend in ("auto", "sycl", "l0"):
        env.update(_SANITIZE_L0_ENV)
        enabled_layers.extend(_SANITIZE_L0_LAYERS)
    if backend in ("auto", "vulkan") and _SANITIZE_VK_LAYER_JSON.is_file():
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
        enabled_layers.append("VK_LAYER_KHRONOS_validation")

    t0 = time.monotonic()
    p = subprocess.run(cmd_argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_secs, check=False)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    out = p.stdout or ""
    errors = [ln.strip()[:220] for ln in out.splitlines() if _SANITIZE_ERR_RE.search(ln)]
    report = {
        "kind": "xe_sanitize",
        "passed": (p.returncode == 0) and (len(errors) == 0),
        "returncode": p.returncode,
        "wall_ms": wall_ms,
        "enabled_layers": enabled_layers,
        "error_count": len(errors),
        "errors": errors[:40],
        "output_tail": out.strip()[-1500:],
    }
    if json_out:
        atomic_write_json(json_out, report)
    return report
