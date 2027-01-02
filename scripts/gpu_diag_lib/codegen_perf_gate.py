"""Two-tier performance gate (`codegen-perf-gate`): offline 9-rung SASS roofline + live SOL%/NCU/sanitizer."""
from __future__ import annotations

import copy
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

from .codegen_hw_calibrate import (
    compute_sol_pct,
    measure_or_load_hw_ceilings,
    parse_bench_json_lines,
)
from .codegen_offline_roofline import (
    analyze_bbcfg_dot,
    analyze_cubin_hot_loop,
    check_offline_roofline_floor,
    compute_offline_roofline_score,
    validate_predictor_against_live,
)
from .codegen_policy_parts.reg_budget import estimate_occupancy_breakdown
from .codegen_regime_basis import RUNG_CAPABILITY_DAG
from .codegen_tool import run_codegen
from .codegen_tool_parts.verify import launch_bounds_implied_max_regs
from .common import gpu_lock, locked_gpu_clocks, run_cmd
from .config_loader import load_hw_pipe_model_cfg, load_profiles_and_perf_cfg, load_rungs_cfg
from .docker_tool import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    acquire_docker_session,
    run_in_docker_session,
)
from .env_check import find_nvidia_bin_optional
from .ncu_analyzer import analyze_ncu, capture_ncu
from .ptxas_tool import (
    LEGACY_RUNGS,
    _arch_supported_by_host,
    _host_nvcc_supported_archs,
    nvcc_arch_flags,
)
from .sanitize_tool import run_sanitize

_RUNGS_CFG = load_rungs_cfg()
_PROF_CFG = load_profiles_and_perf_cfg()
_PG_THR = load_hw_pipe_model_cfg()["perf_gate_thresholds"]

ALL_RUNGS: tuple[str, ...] = tuple(str(r) for r in _RUNGS_CFG["rung_order"])

ALL_PROFILES: tuple[str, ...] = tuple(str(p) for p in _PROF_CFG["profile_order"])

_RUNG_OFFLINE_MATRIX: dict[str, list[dict[str, Any]]] = {
    r_id: [dict(ent) for ent in _RUNGS_CFG["rungs"][r_id]["offline_matrix"]]
    for r_id in ALL_RUNGS
}

# Representative live roles spanning all 8 engine profiles (loaded from `config/profiles_and_perf.toml`).
_LIVE_PROFILE_ROLES: list[dict[str, Any]] = [
    dict(row) for row in _PROF_CFG["live_perf_roles"]
]

_REG_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.IGNORECASE)
_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)


def _parse_ptxas_stats(stderr: str) -> tuple[int, int, int, int]:
    regs = max((int(m.group(1)) for m in _REG_RE.finditer(stderr)), default=0)
    stack = max((int(m.group(1)) for m in _STACK_RE.finditer(stderr)), default=0)
    sp_st = max((int(m.group(1)) for m in _SPILL_RE.finditer(stderr)), default=0)
    sp_ld = max((int(m.group(2)) for m in _SPILL_RE.finditer(stderr)), default=0)
    return regs, stack, sp_st, sp_ld


def _compile_cubin_and_bbcfg(
    source_path: Path,
    *,
    arch: str,
    max_regs: int,
    kernel_name: str,
    work_dir: Path,
    timeout_secs: int = 120,
) -> tuple[dict[str, Any], tuple[int, int, int, int], str | None]:
    """Compile cubin with ptxas `-v` and run `nvdisasm -bbcfg` via host -> Docker fallback."""
    out_cubin = work_dir / f"perf_{arch}_{kernel_name}.cubin"
    flags = ["-cubin", "-O3", "-std=c++20", "-Xptxas=-v", *nvcc_arch_flags(arch)]
    implied_cap = launch_bounds_implied_max_regs(source_path.read_text(encoding="utf-8", errors="replace"), arch)
    if max_regs > 0 and (implied_cap is None or max_regs < implied_cap):
        flags.append(f"-maxrregcount={max_regs}")
    flags.extend([str(source_path.resolve()), "-o", str(out_cubin)])

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_nvdis = find_nvidia_bin_optional("nvdisasm")
    host_sup = _host_nvcc_supported_archs(host_nvcc) if host_nvcc else None
    if host_nvcc and host_nvdis and host_sup is not None and _arch_supported_by_host(arch, host_sup):
        cr = run_cmd([host_nvcc, *flags], timeout=timeout_secs)
        if cr.returncode != 0 or not out_cubin.is_file():
            return {}, (0, 0, 0, 0), f"nvcc failed ({arch}): {(cr.stderr or cr.stdout).strip()[:300]}"
        stats = _parse_ptxas_stats(cr.stderr or "")
        try:
            hot_map = analyze_cubin_hot_loop(out_cubin, kernel_re=re.escape(kernel_name))
        except RuntimeError as exc:
            return {}, stats, f"nvdisasm -bbcfg failed ({arch}): {exc}"
        if not hot_map:
            return {}, stats, f"nvdisasm -bbcfg found no kernel matching `{kernel_name}` ({arch})"
        return next(iter(hot_map.values())), stats, None

    target_kind = "cuda-legacy" if arch in LEGACY_RUNGS else "cuda-modern"
    img = CUDA_LEGACY_IMAGE_DEFAULT if target_kind == "cuda-legacy" else CUDA_MODERN_IMAGE_DEFAULT
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    ro_paths = [source_path.parent.resolve()]
    with acquire_docker_session(
        target_kind,
        image=img,
        required_paths=[*ro_paths, work_dir],
        rw_paths=[work_dir],
        ro_paths=ro_paths,
        reuse_mode=None,
        auto_build=None,
    ) as sess:
        cr = run_in_docker_session(sess, "/usr/local/cuda/bin/nvcc", flags, timeout=timeout_secs, env={"TMPDIR": str(exec_tmp)})
        if cr.returncode != 0 or not out_cubin.is_file():
            return {}, (0, 0, 0, 0), f"docker nvcc failed ({arch}): {(cr.stderr or cr.stdout).strip()[:300]}"
        stats = _parse_ptxas_stats(cr.stderr or "")
        dr = run_in_docker_session(sess, "/usr/local/cuda/bin/nvdisasm", ["-bbcfg", str(out_cubin)], timeout=60, env={"TMPDIR": str(exec_tmp)})
        if dr.returncode != 0:
            return {}, stats, f"docker nvdisasm -bbcfg failed ({arch}): {(dr.stderr or '').strip()[:300]}"
        hot_map = analyze_bbcfg_dot(dr.stdout, kernel_re=re.escape(kernel_name))
        if not hot_map:
            return {}, stats, f"docker nvdisasm -bbcfg found no kernel matching `{kernel_name}` ({arch})"
        return next(iter(hot_map.values())), stats, None


def _load_proven_floors(path: Path | None) -> tuple[dict[str, float], list[str]]:
    if path is None:
        return {}, []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}, ["PROVEN_FLOOR: file must be a JSON object keyed by role."]
    accepted: dict[str, float] = {}
    errs: list[str] = []
    for role, ent in raw.items():
        if not isinstance(ent, dict):
            errs.append(f"PROVEN_FLOOR[{role}]: entry must be an object with `floor_pct` and `ncu_proof`.")
            continue
        proof = str(ent.get("ncu_proof") or "").strip()
        min_chars = int(_PG_THR["proven_floor_min_proof_chars"])
        if len(proof) < min_chars or not any(ch.isdigit() for ch in proof):
            errs.append(f"PROVEN_FLOOR[{role}]: `ncu_proof` must contain numeric NCU evidence (>={min_chars} chars).")
            continue
        accepted[str(role)] = float(ent["floor_pct"])
    return accepted, errs


def _run_offline_matrix(rungs: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gd_pg_off_") as td:
        td_p = Path(td)
        for rung in rungs:
            cap = RUNG_CAPABILITY_DAG.get(rung)
            if not cap:
                errors.append(f"OFFLINE_ROOFLINE_FLOOR: unknown rung `{rung}`.")
                continue
            sm_tag = str(cap["anchor_sm"])
            for spec in _RUNG_OFFLINE_MATRIX.get(rung, []):
                kname = f"k_pg_{rung}_{spec['role']}"
                cu_p = td_p / f"{kname}.cu"
                kw: dict[str, Any] = {"op": spec["op"], "sm": sm_tag, "rung": rung, "out_path": cu_p, "kernel_name": kname, "verify": False}
                if spec["op"] == "norm_quant":
                    kw["epilogue"] = spec["quant"]
                else:
                    kw["quant"] = spec["quant"]
                try:
                    cg = run_codegen(**kw)
                except Exception as exc:
                    errors.append(f"OFFLINE_ROOFLINE_FLOOR: codegen failed {rung}/{spec['role']}: {exc}")
                    continue
                cand = cg.get("selected_policy") or {}
                max_regs = int(cand.get("max_regs") or 0)
                hot, (regs, stack_b, sp_st, sp_ld), c_err = _compile_cubin_and_bbcfg(
                    cu_p, arch=sm_tag, max_regs=max_regs, kernel_name=kname, work_dir=td_p,
                )
                if c_err:
                    errors.append(f"OFFLINE_ROOFLINE_FLOOR: {rung}/{spec['role']}: {c_err}")
                    continue
                occ_cliff_msg: str | None = None
                th_v = int(cand.get("threads") or 0)
                mc_v = int(cand.get("min_ctas") or 0)
                smem_v = int(cand.get("static_smem_bytes") or 0)
                if regs > 0 and th_v >= 32 and mc_v >= 1:
                    occ_b = estimate_occupancy_breakdown(
                        arch=sm_tag,
                        regs=regs,
                        smem_bytes=smem_v,
                        block_threads=th_v,
                    )
                    act_ctas = int(occ_b.get("ctas") or 0)
                    if act_ctas < mc_v:
                        occ_cliff_msg = f"actual_ctas={act_ctas} < target_min_ctas={mc_v} at regs={regs}/{th_v}t"
                ok, fails = check_offline_roofline_floor(
                    rung=rung,
                    kernel_class=spec["kernel_class"],
                    hot_metrics=hot,
                    stack_bytes=stack_b,
                    spill_stores=sp_st,
                    spill_loads=sp_ld,
                    occ_cliff=occ_cliff_msg,
                    pure_int=bool(spec["pure_int"]),
                    require_async_gemm=bool(spec["req_async"]),
                )
                sc = compute_offline_roofline_score(
                    rung=rung,
                    kernel_class=spec["kernel_class"],
                    hot_metrics=hot,
                    bm=int(cand.get("bm") or 0),
                    bn=int(cand.get("bn") or 0),
                    bk=int(cand.get("bk") or 0),
                    stages=int(cand.get("stages") or 0),
                    occ_pct=float(cand.get("est_occupancy_pct") or 0.0),
                    stack_bytes=stack_b,
                    spill_stores=sp_st,
                    spill_loads=sp_ld,
                )
                row = {
                    "rung": rung,
                    "sm": sm_tag,
                    "role": spec["role"],
                    "op": spec["op"],
                    "quant": spec["quant"],
                    "regs": regs,
                    "stack_bytes": stack_b,
                    "spill_stores": sp_st,
                    "spill_loads": sp_ld,
                    "tc_ops_share": hot.get("tc_ops_share", 0.0),
                    "tc_equiv_share": hot.get("tc_equiv_share", 0.0),
                    "tc_blk_equiv_share": hot.get("tc_blk_equiv_share", 0.0),
                    "mem_vec_share": hot.get("mem_vec_share", 0.0),
                    "alu_overhead_ratio": hot.get("alu_overhead_ratio", 0.0),
                    "icache_insts": hot.get("icache_insts", 0),
                    "uses_async_load": bool(hot.get("uses_async_load")),
                    "est_sol_pct": sc["est_sol_pct"],
                    "limiting_pipe": sc.get("limiting_pipe", ""),
                    "confidence": sc["confidence"],
                    "floor_ok": ok,
                    "floor_errors": fails,
                }
                rows.append(row)
                if not ok:
                    errors.extend(f"{rung}/{spec['role']}: {e}" for e in fails)
    return rows, errors


def _check_ncu_hardware_clean(ncu_data: dict[str, Any], role: str) -> tuple[bool, dict[str, Any], list[str]]:
    errs: list[str] = []
    kernels = ncu_data.get("kernels") or []
    if not kernels:
        return False, {}, [f"NCU_CAPTURE_EMPTY[{role}]: NCU produced 0 kernel records."]
    k = max(kernels, key=lambda x: float((x.get("headline") or {}).get("duration_us") or 0.0))
    h = k.get("headline") or {}
    if h.get("shared_bc_total") is None and h.get("shared_bc_ld") is None:
        errs.append(f"NCU_METRIC_MISSING[{role}]: missing `shared_bc_total` / `shared_bc_ld` in NCU headline.")
    bc_tot = int(h.get("shared_bc_total") or 0)
    bc_ld = int(h.get("shared_bc_ld") or 0)
    bc_st = int(h.get("shared_bc_st") or 0)
    bc_atom = int(h.get("shared_bc_atom") or 0)
    bc_ldgsts = int(h.get("shared_bc_ldgsts") or 0)
    bc_pct = h.get("shared_bc_pct_of_wf")
    ld_bps = h.get("global_ld_bytes_per_sector")
    exc_gl = h.get("excessive_global_sectors_pct")
    ach_occ = h.get("achieved_occ_pct")
    theo_occ = h.get("theoretical_occ_pct")
    bar_pct = h.get("barrier_pct")
    grid_b = int(k.get("grid_blocks") or 0)
    km = k.get("metrics") or {}
    sm_cnt = int(h.get("sm_count") or km.get("device__attribute_multiprocessor_count") or 0)
    static_smem = h.get("static_smem_bytes")
    dyn_smem = h.get("dynamic_smem_bytes")
    mio_pct = h.get("mio_stall_pct")
    sass_split = h.get("sass_sh_exc_split") if isinstance(h.get("sass_sh_exc_split"), dict) else None
    non_ldgsts_exc = (
        int(sass_split.get("non_ldgsts") or 0) + int(sass_split.get("non_ldgsts_conflict_lines") or 0)
        if sass_split is not None
        else 0
    )
    has_smem_bc_diag = any(
        str(d.get("pattern") or "") == "SMEM_BANK_CONFLICTS" and str(d.get("severity") or "") in ("MEDIUM", "HIGH")
        for d in (k.get("diagnostics") or [])
        if isinstance(d, dict)
    )
    zero_bc_max = int(_PG_THR["ncu_zero_smem_bc_max"])
    zero_wf_max = float(_PG_THR["ncu_zero_smem_wf_pct_max"])
    iw_wf_max = float(_PG_THR["ncu_interwarp_bc_wf_pct_max"])
    mio_max = float(_PG_THR["ncu_mio_stall_max_pct"])
    min_ld_bps = float(_PG_THR["ncu_min_ld_bps"])
    max_exc_gl = float(_PG_THR["ncu_max_excessive_gl_pct"])
    max_idle = float(_PG_THR["ncu_max_warp_idle_ratio"])
    max_bar = float(_PG_THR["ncu_max_barrier_stall_pct"])

    # Bounded zero-SMEM PM-counter residual guard (thresholds from `config/hw_pipe_model.toml`).
    zero_smem_noise = (
        static_smem is not None
        and dyn_smem is not None
        and int(static_smem) == 0
        and int(dyn_smem) == 0
        and bc_ld == 0
        and bc_st == 0
        and bc_atom == 0
        and bc_ldgsts == 0
        and 0 < bc_tot <= zero_bc_max
        and (bc_pct is None or float(bc_pct) <= zero_wf_max)
    )
    # Inter-warp / async sub-threshold SMEM arbitration noise on SMEM-using kernels (matches ncu_analyzer.py:324-336).
    low_impact_interwarp_bc = (
        static_smem is not None
        and dyn_smem is not None
        and (int(static_smem) + int(dyn_smem)) > 0
        and bc_pct is not None
        and float(bc_pct) < iw_wf_max
        and mio_pct is not None
        and float(mio_pct) < mio_max
        and non_ldgsts_exc == 0
        and not has_smem_bc_diag
    )

    if bc_tot > 0 and not zero_smem_noise and not low_impact_interwarp_bc:
        if (
            static_smem is not None
            and dyn_smem is not None
            and (int(static_smem) + int(dyn_smem)) > 0
            and bc_pct is not None
            and float(bc_pct) < iw_wf_max
            and non_ldgsts_exc == 0
            and not has_smem_bc_diag
            and mio_pct is not None
            and float(mio_pct) >= mio_max
        ):
            errs.append(
                f"NCU_MIO_THROTTLE_HIGH[{role}]: mio_stall_pct={float(mio_pct):.2f}% >= {mio_max:.1f}% "
                f"(shared_bc_total={bc_tot}, wf_pct={bc_pct}%, non_ldgsts_exc=0)."
            )
        else:
            errs.append(
                f"NCU_SHARED_BC_NONZERO[{role}]: shared_bc_total={bc_tot} "
                f"(ld={bc_ld}, st={bc_st}, ldgsts={bc_ldgsts}, wf_pct={bc_pct}%, mio={mio_pct}%, non_ldgsts_exc={non_ldgsts_exc})."
            )
    # LDGSTS.128 reports 16.0 B/sec even with 0.0% excessive L2 sectors; fail when wasted sectors exist or unknown.
    if ld_bps is not None and float(ld_bps) < min_ld_bps and (exc_gl is None or float(exc_gl) > max_exc_gl):
        errs.append(
            f"NCU_UNCOALESCED_GLOBAL_LD[{role}]: global_ld_bytes_per_sector={float(ld_bps):.2f}/32 "
            f"(excessive_global_sectors_pct={exc_gl}%)."
        )
    warp_idle_ratio: float | None = None
    if theo_occ is not None and float(theo_occ) > 0.0 and ach_occ is not None:
        warp_idle_ratio = max(0.0, (float(theo_occ) - float(ach_occ)) / float(theo_occ))
        if grid_b >= sm_cnt > 0 and warp_idle_ratio >= max_idle:
            errs.append(f"NCU_WARP_IDLE_HIGH[{role}]: warp_idle_ratio={warp_idle_ratio:.2f} >= {max_idle:.2f} (ach={ach_occ}% vs theo={theo_occ}%).")
    if bar_pct is not None and float(bar_pct) >= max_bar:
        errs.append(f"NCU_WARP_IDLE_HIGH[{role}]: barrier_stall_pct={float(bar_pct):.1f}% >= {max_bar:.1f}%.")

    snap = {
        "shared_bc_total": bc_tot,
        "shared_bc_pct_of_wf": bc_pct,
        "mio_stall_pct": mio_pct,
        "sass_non_ldgsts_exc": non_ldgsts_exc,
        "global_ld_bytes_per_sector": ld_bps,
        "excessive_global_sectors_pct": exc_gl,
        "achieved_occ_pct": ach_occ,
        "theoretical_occ_pct": theo_occ,
        "warp_idle_ratio": round(warp_idle_ratio, 3) if warp_idle_ratio is not None else None,
        "barrier_pct": bar_pct,
        "tensor_pct": h.get("tensor_pct"),
        "duration_us": h.get("duration_us"),
    }
    return (len(errs) == 0), snap, errs


def _check_bench_vs_ncu_honesty(
    role: str,
    *,
    bench_rec: dict[str, Any] | None,
    sol_pct: float,
    ncu_snap: dict[str, Any],
    cold_l2: bool,
    bound: str,
) -> list[str]:
    """Fail closed if BENCH_JSON timing/TOPS inflates past NCU L2-cold duration or Tensor Pipe activity."""
    if not cold_l2 or not bench_rec or not ncu_snap:
        return []
    errs: list[str] = []
    min_ncu_us = float(_PG_THR["honesty_min_ncu_us"])
    min_ratio = float(_PG_THR["honesty_min_bench_to_ncu_ratio"])
    min_tc = float(_PG_THR["honesty_min_tensor_pct"])
    max_pp = float(_PG_THR["honesty_max_sol_over_tensor_pp"])
    bench_us = float(bench_rec.get("median_ms") or 0.0) * 1000.0
    ncu_us = ncu_snap.get("duration_us")
    if ncu_us is not None and float(ncu_us) >= min_ncu_us and bench_us > 0.0 and bench_us < float(ncu_us) * min_ratio:
        errs.append(
            f"BENCH_L2_WARM_OR_OPS_INFLATION[{role}]: BENCH_JSON median={bench_us:.2f}us < "
            f"{min_ratio:.2f}x NCU L2-cold duration={float(ncu_us):.2f}us (likely L2-warm reuse or min-vs-median inflation)."
        )
    tc_pct = ncu_snap.get("tensor_pct")
    if bound == "compute" and tc_pct is not None and float(tc_pct) >= min_tc and sol_pct > float(tc_pct) + max_pp:
        errs.append(
            f"BENCH_L2_WARM_OR_OPS_INFLATION[{role}]: claimed compute sol_pct={sol_pct:.2f}% exceeds hardware "
            f"sm__pipe_tensor_cycles_active={float(tc_pct):.2f}% by >{max_pp:.0f}pp (check ops_count or L2-warm reuse)."
        )
    return errs


def _compute_dram_roof_pct(b_rec: dict[str, Any] | None, ceilings: dict[str, Any]) -> float | None:
    """Compute exact mathematical DRAM Roofline ceiling (`AI / ridge_point * 100%`) from `BENCH_JSON` & `ceilings`."""
    if not b_rec or str(b_rec.get("bound") or "").lower() != "compute":
        return None
    ops = float(b_rec.get("ops_count") or 0.0)
    by = float(b_rec.get("bytes_moved") or 0.0)
    peak_bw = float(ceilings.get("peak_dram_gbs") or 0.0)
    if ops <= 0.0 or by <= 0.0 or peak_bw <= 0.0:
        return None
    op = str(b_rec.get("op") or "").lower()
    quant = str(b_rec.get("quant") or "").lower()
    if "s4" in op or "w4a4" in quant:
        peak_t = float(ceilings.get("peak_imma_s4_tops") or 0.0)
    elif "fp8" in quant or "nvfp4_qmma" in quant:
        peak_t = float(ceilings.get("peak_fp8_tops") or 0.0)
    elif "fp32" in quant or op == "vision" or "patch_embed" in quant:
        peak_t = float(ceilings.get("peak_fp32_tflops") or 0.0)
    else:
        peak_t = float(ceilings.get("peak_imma_s8_tops") or 0.0)
    if peak_t <= 0.0:
        return None
    ai = ops / by
    ridge = (peak_t * 1e12) / (peak_bw * 1e9)
    return min(100.0, (ai / ridge) * 100.0) if ridge > 0.0 else None


def _run_live_matrix(
    *,
    profiles: list[str],
    lock_clock: int | None,
    use_ncu: bool,
    use_sanitize: bool,
    proven_floors: dict[str, float],
    validate_predictor: bool,
    device_id: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    live_rows: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    nvcc = find_nvidia_bin_optional("nvcc")
    if not nvcc:
        return {}, [], None, ["LIVE_GATE_UNAVAILABLE: host nvcc not found."]
    prof_set = set(profiles)
    selected = [r for r in _LIVE_PROFILE_ROLES if r["profile"] in prof_set]
    if not selected:
        return {}, [], None, [f"LIVE_GATE_EMPTY: no roles matched profiles={profiles}."]

    with gpu_lock(gpu=device_id, enabled=True), locked_gpu_clocks(lock_clock, gpu_idx=device_id):
        ceilings = measure_or_load_hw_ceilings(device_id=device_id, clock_mhz=lock_clock)
        sm_tag = f"sm_{int(ceilings['sm_num'])}"
        with tempfile.TemporaryDirectory(prefix="gd_pg_live_") as td:
            td_p = Path(td)
            for spec in selected:
                role = spec["role"]
                kname = f"k_live_{spec['profile']}_{role}"
                cu_p = td_p / f"{kname}.cu"
                bench_p = td_p / f"{kname}_bench.cu"
                exe_p = td_p / f"{kname}_bench"
                kw: dict[str, Any] = {
                    "op": spec["op"],
                    "sm": sm_tag,
                    "out_path": cu_p,
                    "kernel_name": kname,
                    "emit_bench_path": bench_p,
                    "verify": False,
                }
                if "quant" in spec:
                    kw["quant"] = spec["quant"]
                if "epilogue" in spec:
                    kw["epilogue"] = spec["epilogue"]
                if "kv_pack" in spec:
                    kw["kv_pack"] = spec["kv_pack"]
                if "split_kv" in spec:
                    kw["split_kv"] = spec["split_kv"]
                try:
                    cg = run_codegen(**kw)
                except Exception as exc:
                    errors.append(f"LIVE_CODEGEN_FAIL[{role}]: {exc}")
                    continue
                cand = cg.get("selected_policy") or {}
                cc = run_cmd([nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(sm_tag), str(bench_p), "-o", str(exe_p)], timeout=180)
                if cc.returncode != 0 or not exe_p.is_file():
                    errors.append(f"LIVE_COMPILE_FAIL[{role}]: {(cc.stderr or cc.stdout).strip()[:300]}")
                    continue

                run_args = [str(exe_p), *list(spec.get("args") or [])]
                ex = run_cmd(run_args, timeout=120)
                if ex.returncode != 0 or "PARITY: PASS" not in (ex.stdout or ""):
                    errors.append(f"LIVE_PARITY_FAIL[{role}]: rc={ex.returncode} out={(ex.stdout or ex.stderr)[:240]}")
                    continue

                pf = run_cmd([str(exe_p), "--plant-fault"], timeout=60)
                if pf.returncode != 2:
                    errors.append(f"LIVE_PLANT_FAULT_FAIL[{role}]: expected rc=2, got rc={pf.returncode}.")
                    continue

                san_ok = True
                if use_sanitize:
                    san_args = [str(exe_p), *list(spec.get("san_args") or [])]
                    san = run_sanitize(san_args, timeout_secs=120, use_gpu_lock=False)
                    san_ok = bool(san.get("passed"))
                    if not san_ok:
                        failed_tools = [t for t, r in (san.get("tools") or {}).items() if not (r or {}).get("passed")]
                        errors.append(f"LIVE_SANITIZE_FAIL[{role}]: failed_tools={failed_tools} total_errors={san.get('total_errors')}")

                b_recs = parse_bench_json_lines(ex.stdout or "")
                b_rec = b_recs[-1] if b_recs else None
                sol_pct = compute_sol_pct(b_rec, ceilings) if b_rec is not None else 0.0
                floor_pct = float(proven_floors.get(role, spec["floor_pct"]))
                if b_rec is None:
                    errors.append(f"LIVE_BENCH_JSON_MISSING[{role}]: harness emitted no BENCH_JSON line.")
                elif floor_pct > 0.0 and sol_pct < floor_pct:
                    errors.append(f"SOL_FLOOR_VIOLATION[{role}]: sol_pct={sol_pct:.2f}% < floor={floor_pct:.2f}%.")

                ncu_snap: dict[str, Any] = {}
                ncu_ok = True
                if use_ncu:
                    rep_base = td_p / f"ncu_{kname}"
                    try:
                        cap_info = capture_ncu(
                            rep_base,
                            kname,
                            run_args,
                            launch_count=1,
                            launch_skip=int(spec["launch_skip"]) if "launch_skip" in spec else (1 if spec.get("cold_l2") else 0),
                            ncu_set="full",
                            timeout_secs=180,
                        )
                        ncu_data = analyze_ncu(Path(cap_info["report_path"]))
                        ncu_ok, ncu_snap, ncu_errs = _check_ncu_hardware_clean(ncu_data, role)
                        honesty_errs = _check_bench_vs_ncu_honesty(
                            role,
                            bench_rec=b_rec,
                            sol_pct=sol_pct,
                            ncu_snap=ncu_snap,
                            cold_l2=bool(spec.get("cold_l2")),
                            bound=str(spec.get("bound") or "memory"),
                        )
                        if honesty_errs:
                            ncu_ok = False
                            ncu_errs.extend(honesty_errs)
                        errors.extend(ncu_errs)
                    except Exception as exc:
                        ncu_ok = False
                        errors.append(f"NCU_CAPTURE_FAIL[{role}]: {exc}")

                est_sol: float | None = None
                if validate_predictor and spec.get("cold_l2") and b_rec is not None:
                    hot, (_regs, st_b, ss, sl), c_err = _compile_cubin_and_bbcfg(
                        cu_p, arch=sm_tag, max_regs=int(cand.get("max_regs") or 0), kernel_name=kname, work_dir=td_p,
                    )
                    if not c_err:
                        dram_roof = _compute_dram_roof_pct(b_rec, ceilings)
                        sc = compute_offline_roofline_score(
                            rung=str(cg.get("rung_id") or cg.get("rung") or "r2b_ada"),
                            kernel_class=spec["op"],
                            hot_metrics=hot,
                            bm=int(cand.get("bm") or 0),
                            bn=int(cand.get("bn") or 0),
                            bk=int(cand.get("bk") or 0),
                            stages=int(cand.get("stages") or 0),
                            occ_pct=float(cand.get("est_occupancy_pct") or 0.0),
                            stack_bytes=st_b,
                            spill_stores=ss,
                            spill_loads=sl,
                            dram_roof_pct=dram_roof,
                        )
                        est_sol = float(sc["est_sol_pct"])
                        pred_records.append({
                            "group": f"{spec['op']}/{spec.get('quant') or spec.get('epilogue')}",
                            "symbol": kname,
                            "est_sol_pct": est_sol,
                            "actual_sol_pct": sol_pct,
                        })
                        # Evaluate a second distinct register-cap variant on `proj` so top-1 ranking regret is live-verified.
                        if role == "proj":
                            alt_max_regs = int(_PG_THR["predictor_alt_variant_max_regs"])
                            alt_kname = f"{kname}_alt{alt_max_regs}r"
                            alt_cu = td_p / f"{alt_kname}.cu"
                            alt_bench = td_p / f"{alt_kname}_bench.cu"
                            alt_exe = td_p / f"{alt_kname}_bench"
                            alt_kw = {**kw, "out_path": alt_cu, "kernel_name": alt_kname, "emit_bench_path": alt_bench, "max_regs": alt_max_regs}
                            alt_cg = run_codegen(**alt_kw)
                            alt_cand = alt_cg.get("selected_policy") or {}
                            alt_cc = run_cmd([nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(sm_tag), str(alt_bench), "-o", str(alt_exe)], timeout=180)
                            if alt_cc.returncode == 0 and alt_exe.is_file():
                                alt_ex = run_cmd([str(alt_exe), *list(spec.get("args") or [])], timeout=120)
                                alt_recs = parse_bench_json_lines(alt_ex.stdout or "")
                                if alt_ex.returncode == 0 and alt_recs:
                                    alt_sol = compute_sol_pct(alt_recs[-1], ceilings)
                                    alt_hot, (_ar, ast_b, ass, asl), alt_cerr = _compile_cubin_and_bbcfg(
                                        alt_cu, arch=sm_tag, max_regs=int(alt_cand.get("max_regs") or alt_max_regs), kernel_name=alt_kname, work_dir=td_p,
                                    )
                                    if not alt_cerr:
                                        alt_sc = compute_offline_roofline_score(
                                            rung=str(alt_cg.get("rung_id") or alt_cg.get("rung") or "r2b_ada"),
                                            kernel_class=spec["op"],
                                            hot_metrics=alt_hot,
                                            bm=int(alt_cand.get("bm") or 0),
                                            bn=int(alt_cand.get("bn") or 0),
                                            bk=int(alt_cand.get("bk") or 0),
                                            stages=int(alt_cand.get("stages") or 0),
                                            occ_pct=float(alt_cand.get("est_occupancy_pct") or 0.0),
                                            stack_bytes=ast_b,
                                            spill_stores=ass,
                                            spill_loads=asl,
                                            dram_roof_pct=_compute_dram_roof_pct(alt_recs[-1], ceilings),
                                        )
                                        pred_records.append({
                                            "group": f"{spec['op']}/{spec.get('quant') or spec.get('epilogue')}",
                                            "symbol": alt_kname,
                                            "est_sol_pct": float(alt_sc["est_sol_pct"]),
                                            "actual_sol_pct": alt_sol,
                                        })

                live_rows.append({
                    "profile": spec["profile"],
                    "role": role,
                    "op": spec["op"],
                    "quant": spec.get("quant") or spec.get("epilogue"),
                    "bound": spec["bound"],
                    "smoke_shape_only": bool(spec.get("smoke_shape_only")),
                    "parity_ok": True,
                    "plant_fault_rc": pf.returncode,
                    "sanitize_ok": san_ok,
                    "median_ms": float(b_rec["median_ms"]) if b_rec else None,
                    "achieved_gbs": float(b_rec["achieved_gbs"]) if b_rec else None,
                    "achieved_tops": float(b_rec["achieved_tops"]) if b_rec else None,
                    "sol_pct": sol_pct,
                    "floor_pct": floor_pct,
                    "est_sol_pct": est_sol,
                    "ncu_ok": ncu_ok,
                    "ncu": ncu_snap,
                })

    pred_report: dict[str, Any] | None = None
    if validate_predictor:
        pred_report = validate_predictor_against_live(
            pred_records,
            require_ranking=("llm_dense" in prof_set),
        )
        if not pred_report.get("passed"):
            errors.extend(pred_report.get("errors") or [])
    return ceilings, live_rows, pred_report, errors


def run_codegen_perf_gate(
    *,
    mode: str = "offline",
    rungs: list[str] | None = None,
    profiles: list[str] | None = None,
    lock_clock: int | None = None,
    use_ncu: bool = False,
    use_sanitize: bool = True,
    proven_floor_path: Path | None = None,
    validate_predictor: bool = False,
    baseline_path: Path | None = None,
    update_baseline: bool = False,
    max_regress_pct: float | None = None,
    ledger_path: Path | None = None,
    device_id: int = 0,
) -> dict[str, Any]:
    """Run offline 9-rung SASS roofline gate and/or live calibrated SOL%+NCU+sanitizer gate."""
    from .codegen_perf_ledger import (
        compare_perf_baseline,
        record_perf_ledger_event,
        save_perf_baseline,
    )

    eff_mode = str(mode or "offline").lower()
    if eff_mode not in ("offline", "live", "all"):
        raise ValueError(f"Unsupported mode `{mode}`; expected offline|live|all.")
    eff_rungs = list(rungs) if rungs else list(ALL_RUNGS)
    eff_profiles = list(profiles) if profiles else list(ALL_PROFILES)

    proven_floors, pf_errs = _load_proven_floors(proven_floor_path)
    errors: list[str] = list(pf_errs)
    offline_rows: list[dict[str, Any]] = []
    live_rows: list[dict[str, Any]] = []
    ceilings: dict[str, Any] = {}
    pred_report: dict[str, Any] | None = None

    if eff_mode in ("offline", "all"):
        offline_rows, off_errs = _run_offline_matrix(eff_rungs)
        errors.extend(off_errs)
    if eff_mode in ("live", "all"):
        ceilings, live_rows, pred_report, live_errs = _run_live_matrix(
            profiles=eff_profiles,
            lock_clock=lock_clock,
            use_ncu=use_ncu,
            use_sanitize=use_sanitize,
            proven_floors=proven_floors,
            validate_predictor=validate_predictor,
            device_id=device_id,
        )
        errors.extend(live_errs)

    report: dict[str, Any] = {
        "kind": "codegen_perf_gate",
        "mode": eff_mode,
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "ceilings": ceilings,
        "offline": offline_rows,
        "live": live_rows,
        "predictor_validation": pred_report,
    }
    baseline_cmp: dict[str, Any] | None = None
    if baseline_path is not None and not update_baseline:
        baseline_cmp = compare_perf_baseline(baseline_path, report, max_regress_pct=max_regress_pct)
        if not baseline_cmp.get("passed"):
            errors.extend(baseline_cmp.get("regressions") or [])
    if baseline_path is not None and update_baseline:
        save_perf_baseline(baseline_path, report)
    report["baseline_comparison"] = baseline_cmp
    report["error_count"] = len(errors)
    report["passed"] = len(errors) == 0
    if ledger_path is not None:
        sm_tag = f"sm_{int(ceilings['sm_num'])}" if ceilings.get("sm_num") else "offline"
        record_perf_ledger_event(ledger_path, run_id=f"perf_gate_{eff_mode}_{sm_tag}", report=report, comparison=baseline_cmp)
    return report


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def _validate_numeric_table(tbl: Any, ctx: str) -> dict[str, float]:
    if not isinstance(tbl, dict) or not tbl:
        raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `{ctx}` must be a non-empty table.")
    out: dict[str, float] = {}
    for k, v in tbl.items():
        fv = _as_finite_float(v)
        if fv is None:
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `{ctx}.{k}` must be a finite number (got {v!r}).")
        out[str(k)] = fv
    return out


def load_dual_pareto_contract(config_dir: Path | None = None) -> dict[str, Any]:
    """Load and validate `[dual_pareto_contract]` strictly from `config/profiles_and_perf.toml`."""
    cfg = load_profiles_and_perf_cfg(config_dir)
    raw = cfg.get("dual_pareto_contract")
    if not isinstance(raw, dict):
        raise ValueError("DUAL_PARETO_CONTRACT_INVALID: missing `[dual_pareto_contract]` in profiles_and_perf.toml.")
    order = raw.get("rate_points_order")
    pts = raw.get("points")
    schema = raw.get("schema")
    gf = raw.get("global_floors")
    if not isinstance(order, list) or not order or len({str(x) for x in order}) != len(order):
        raise ValueError("DUAL_PARETO_CONTRACT_INVALID: `rate_points_order` must be a non-empty list of unique rate keys.")
    if not isinstance(pts, dict) or {str(k) for k in pts} != {str(x) for x in order}:
        raise ValueError("DUAL_PARETO_CONTRACT_INVALID: `points` keys must match `rate_points_order` exactly.")
    if not isinstance(schema, dict) or not isinstance(gf, dict):
        raise ValueError("DUAL_PARETO_CONTRACT_INVALID: missing `schema` or `global_floors` tables.")
    for sk in ("required_speed_keys", "required_matrix_keys", "required_logit_keys"):
        s_list = schema.get(sk)
        if not isinstance(s_list, list) or not s_list or not all(isinstance(x, str) and x for x in s_list):
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `schema.{sk}` must be a non-empty list of strings.")
    for bk in ("cos_must_exceed_noise_floor", "val_e2e_holdout_must_not_regress_rtn"):
        if not isinstance(gf.get(bk), bool):
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `global_floors.{bk}` must be bool.")
    if _as_finite_float(gf.get("thinking_token_inflation_pct_max")) is None:
        raise ValueError("DUAL_PARETO_CONTRACT_INVALID: `global_floors.thinking_token_inflation_pct_max` must be finite.")
    for bpw in order:
        key = str(bpw)
        if _as_finite_float(float(key)) is None or float(key) <= 0.0:
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: invalid rate key `{key}`.")
        ent = pts.get(key)
        if not isinstance(ent, dict):
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `points.{key}` must be a table.")
        codecs = ent.get("codecs")
        if not isinstance(codecs, list) or not codecs or not all(isinstance(c, str) and c for c in codecs):
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `points.{key}.codecs` must be a non-empty list.")
        if not isinstance(ent.get("tier"), str) or not ent["tier"]:
            raise ValueError(f"DUAL_PARETO_CONTRACT_INVALID: `points.{key}.tier` must be a non-empty string.")
        _validate_numeric_table(ent.get("speed"), f"points.{key}.speed")
        _validate_numeric_table(ent.get("matrix"), f"points.{key}.matrix")
        _validate_numeric_table(ent.get("logit"), f"points.{key}.logit")
    return copy.deepcopy(raw)


def _dual_pareto_err(errors: list[dict[str, Any]], code: str, bpw: str, message: str) -> None:
    errors.append({"code": code, "bpw": bpw, "message": message})


def _read_required_metrics(
    section: Any,
    keys: list[str],
    *,
    bpw: str,
    group: str,
    errors: list[dict[str, Any]],
) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(section, dict):
        _dual_pareto_err(errors, "DUAL_PARETO_SECTION_MISSING", bpw, f"{bpw} bpw missing `{group}` metrics table.")
        return out
    for k in keys:
        if k not in section:
            _dual_pareto_err(errors, "DUAL_PARETO_METRIC_MISSING", bpw, f"{bpw} bpw missing `{group}.{k}`.")
            continue
        fv = _as_finite_float(section[k])
        if fv is None:
            _dual_pareto_err(errors, "DUAL_PARETO_METRIC_NONFINITE", bpw, f"{bpw} bpw `{group}.{k}` is non-finite or non-numeric ({section[k]!r}).")
            continue
        out[k] = fv
    return out


def _check_min_floor(
    vals: dict[str, float],
    m_key: str,
    floor: float,
    *,
    code: str,
    bpw: str,
    group: str,
    errors: list[dict[str, Any]],
) -> None:
    if m_key in vals and vals[m_key] < floor:
        _dual_pareto_err(errors, code, bpw, f"{bpw} bpw `{group}.{m_key}={vals[m_key]:.6g}` < min {floor:.6g}.")


def _check_max_floor(
    vals: dict[str, float],
    m_key: str,
    ceiling: float,
    *,
    code: str,
    bpw: str,
    group: str,
    errors: list[dict[str, Any]],
) -> None:
    if m_key in vals and vals[m_key] > ceiling:
        _dual_pareto_err(errors, code, bpw, f"{bpw} bpw `{group}.{m_key}={vals[m_key]:.6g}` > max {ceiling:.6g}.")


def _check_optional_min_floor(
    section: Any,
    cfg: dict[str, Any],
    cfg_key: str,
    m_key: str,
    *,
    code: str,
    bpw: str,
    errors: list[dict[str, Any]],
) -> None:
    if cfg_key not in cfg:
        return
    floor = float(cfg[cfg_key])
    if not isinstance(section, dict) or m_key not in section:
        _dual_pareto_err(errors, "DUAL_PARETO_METRIC_MISSING", bpw, f"{bpw} bpw missing `speed.{m_key}`.")
        return
    fv = _as_finite_float(section[m_key])
    if fv is None:
        _dual_pareto_err(errors, "DUAL_PARETO_METRIC_NONFINITE", bpw, f"{bpw} bpw `speed.{m_key}` is non-finite ({section[m_key]!r}).")
        return
    if fv < floor:
        _dual_pareto_err(errors, code, bpw, f"{bpw} bpw `speed.{m_key}={fv:.6g}` < min {floor:.6g}.")


def _resolve_decode_us_p2_scale(measurements: dict[str, Any]) -> float:
    """Scale P0-calibrated `decode_us_max` strictly by measured Force-P2 DRAM clock ratio (fail-closed <= 1.06x)."""
    meta = measurements.get("meta")
    if not isinstance(meta, dict):
        return 1.0
    cur_mhz = _as_finite_float(meta.get("mem_clock_mhz"))
    p0_mhz = _as_finite_float(meta.get("mem_clock_p0_mhz"))
    if cur_mhz is None or p0_mhz is None or cur_mhz <= 0.0 or p0_mhz <= cur_mhz:
        return 1.0
    return min((p0_mhz / cur_mhz) * 1.02, 1.06)


def evaluate_dual_pareto_gate(
    measurements: dict[str, Any],
    *,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed evaluation of all 13 dual Quality x Speed Pareto rate points against `profiles_and_perf.toml`."""
    spec = load_dual_pareto_contract() if contract is None else contract
    order = [str(x) for x in spec["rate_points_order"]]
    pts_cfg = spec["points"]
    schema = spec["schema"]
    gf = spec["global_floors"]
    errors: list[dict[str, Any]] = []
    point_results: list[dict[str, Any]] = []

    if not isinstance(measurements, dict) or not isinstance(measurements.get("points"), dict):
        _dual_pareto_err(errors, "DUAL_PARETO_SCHEMA_INVALID", "*", "`measurements` must be a dict containing a `points` dict.")
        return {
            "kind": "dual_pareto_quality_speed_gate",
            "contract_id": spec.get("contract_id"),
            "reference_arch": spec.get("reference_arch"),
            "reference_clock_mhz": spec.get("reference_clock_mhz"),
            "passed": False,
            "points_checked": 0,
            "points_expected": len(order),
            "error_count": len(errors),
            "error_codes": [e["code"] for e in errors],
            "errors": errors,
            "point_results": point_results,
        }

    pts_in = measurements["points"]
    decode_us_scale = _resolve_decode_us_p2_scale(measurements)
    expected_set = set(order)
    for extra_bpw in sorted(str(k) for k in pts_in if str(k) not in expected_set):
        _dual_pareto_err(errors, "DUAL_PARETO_POINT_UNKNOWN", extra_bpw, f"Unknown rate point `{extra_bpw}` not in contract.")

    opt_speed_rules = (
        ("prefill_per_row_tops_min", "prefill_per_row_tops", "DUAL_PARETO_SPEED_PER_ROW_TOPS"),
        ("prefill_g128_tops_min", "prefill_g128_tops", "DUAL_PARETO_SPEED_G128_TOPS"),
        ("prefill_w4a4_tops_min", "prefill_w4a4_tops", "DUAL_PARETO_SPEED_W4A4_TOPS"),
    )
    for bpw in order:
        if bpw not in pts_in:
            _dual_pareto_err(errors, "DUAL_PARETO_POINT_MISSING", bpw, f"Missing required rate point `{bpw}` bpw.")
            continue
        m_pt = pts_in[bpw]
        if not isinstance(m_pt, dict):
            _dual_pareto_err(errors, "DUAL_PARETO_SCHEMA_INVALID", bpw, f"{bpw} bpw entry must be a dict.")
            continue
        pt_err_start = len(errors)
        p_cfg = pts_cfg[bpw]
        sp_cfg = p_cfg["speed"]
        mx_cfg = p_cfg["matrix"]
        lg_cfg = p_cfg["logit"]

        sp = _read_required_metrics(m_pt.get("speed"), schema["required_speed_keys"], bpw=bpw, group="speed", errors=errors)
        mx = _read_required_metrics(m_pt.get("matrix"), schema["required_matrix_keys"], bpw=bpw, group="matrix", errors=errors)
        lg = _read_required_metrics(m_pt.get("logit"), schema["required_logit_keys"], bpw=bpw, group="logit", errors=errors)

        _check_min_floor(sp, "prefill_tops", float(sp_cfg["prefill_tops_min"]), code="DUAL_PARETO_SPEED_PREFILL_TOPS", bpw=bpw, group="speed", errors=errors)
        _check_max_floor(sp, "decode_us", float(sp_cfg["decode_us_max"]) * decode_us_scale, code="DUAL_PARETO_SPEED_DECODE_US", bpw=bpw, group="speed", errors=errors)
        _check_min_floor(sp, "decode_gbs", float(sp_cfg["decode_gbs_min"]), code="DUAL_PARETO_SPEED_DECODE_GBS", bpw=bpw, group="speed", errors=errors)
        for cfg_k, m_k, code in opt_speed_rules:
            _check_optional_min_floor(m_pt.get("speed"), sp_cfg, cfg_k, m_k, code=code, bpw=bpw, errors=errors)

        _check_max_floor(mx, "tail_p999_ratio", float(mx_cfg["tail_p999_ratio_max"]), code="DUAL_PARETO_MATRIX_TAIL_P999", bpw=bpw, group="matrix", errors=errors)
        _check_max_floor(mx, "frac_broken_gt1", float(mx_cfg["frac_broken_gt1_max"]), code="DUAL_PARETO_MATRIX_FRAC_BROKEN", bpw=bpw, group="matrix", errors=errors)
        if gf["cos_must_exceed_noise_floor"] and "cos_sim" in mx and "cos_noise_floor" in mx and mx["cos_sim"] <= mx["cos_noise_floor"]:
            _dual_pareto_err(errors, "DUAL_PARETO_MATRIX_COS_NOISE_FLOOR", bpw, f"{bpw} bpw `matrix.cos_sim={mx['cos_sim']:.6g}` <= `cos_noise_floor={mx['cos_noise_floor']:.6g}`.")
        if gf["val_e2e_holdout_must_not_regress_rtn"]:
            if "val_e2e_n_lt_k" in mx and "rtn_val_e2e_n_lt_k" in mx and mx["val_e2e_n_lt_k"] > mx["rtn_val_e2e_n_lt_k"]:
                _dual_pareto_err(errors, "DUAL_PARETO_MATRIX_VAL_E2E_N_LT_K", bpw, f"{bpw} bpw `val_e2e_n_lt_k={mx['val_e2e_n_lt_k']:.6g}` > RTN `{mx['rtn_val_e2e_n_lt_k']:.6g}`.")
            if "val_e2e_n_ge_k" in mx and "rtn_val_e2e_n_ge_k" in mx and mx["val_e2e_n_ge_k"] > mx["rtn_val_e2e_n_ge_k"]:
                _dual_pareto_err(errors, "DUAL_PARETO_MATRIX_VAL_E2E_N_GE_K", bpw, f"{bpw} bpw `val_e2e_n_ge_k={mx['val_e2e_n_ge_k']:.6g}` > RTN `{mx['rtn_val_e2e_n_ge_k']:.6g}`.")

        _check_min_floor(lg, "ear", float(lg_cfg["ear_min"]), code="DUAL_PARETO_LOGIT_EAR", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "cvar10_tv", float(lg_cfg["cvar10_tv_max"]), code="DUAL_PARETO_LOGIT_CVAR10_TV", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "answer_nats", float(lg_cfg["answer_nats_max"]), code="DUAL_PARETO_LOGIT_ANSWER_NATS", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "margin_ge1_flips", float(lg_cfg["margin_ge1_flips_max"]), code="DUAL_PARETO_LOGIT_MARGIN_FLIPS", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "ldd_bf16_lm_head", float(lg_cfg["ldd_bf16_lm_head_max"]), code="DUAL_PARETO_LOGIT_LDD", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "divergence_300_at_32", float(lg_cfg["divergence_300_at_32_max"]), code="DUAL_PARETO_LOGIT_DIVERGENCE_300", bpw=bpw, group="logit", errors=errors)
        _check_max_floor(lg, "thinking_token_inflation_pct", float(gf["thinking_token_inflation_pct_max"]), code="DUAL_PARETO_LOGIT_THINKING_INFLATION", bpw=bpw, group="logit", errors=errors)

        pt_errs = [e["code"] for e in errors[pt_err_start:]]
        point_results.append({"bpw": bpw, "tier": p_cfg["tier"], "passed": len(pt_errs) == 0, "error_codes": pt_errs})

    return {
        "kind": "dual_pareto_quality_speed_gate",
        "contract_id": spec.get("contract_id"),
        "reference_arch": spec.get("reference_arch"),
        "reference_clock_mhz": spec.get("reference_clock_mhz"),
        "decode_us_scale": round(decode_us_scale, 6),
        "passed": len(errors) == 0,
        "points_checked": len(point_results),
        "points_expected": len(order),
        "error_count": len(errors),
        "error_codes": [e["code"] for e in errors],
        "errors": errors,
        "point_results": point_results,
    }
