"""Closed-loop compilation, `#pragma nv_mma_throughput` probe, Faial job builder, and verification gate."""
from __future__ import annotations

import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..audit_tool import audit_binary_and_sources
from ..codegen_policy import (
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_BIDIR_MODES,
    ATTN_VERIFY_PARITY_MAP,
    EXL3_FITQ2_VDICT_QUANTS,
    EXT_GEMV_QUANTS,
    EXT_GEMV_SPECS,
    GGUF_QUANTS,
    MODERN_GEMV_QUANTS,
    PARETO_R9_QUANTS,
)
from ..common import find_nvidia_bin_optional, get_work_tmp_root, run_cmd
from ..docker_tool import acquire_docker_session, run_in_docker_session
from ..faial_tool import _CTA_BARRIER_SOURCE_RE, run_faial
from ..hygiene_tool import run_hygiene
from ..ptxas_tool import (
    CUDA_LEGACY_IMAGE_DEFAULT,
    CUDA_MODERN_IMAGE_DEFAULT,
    LEGACY_RUNGS,
    _arch_supported_by_host,
    _host_nvcc_supported_archs,
    launch_bounds_implied_max_regs,
    nvcc_arch_flags,
    run_ptxas_matrix,
)
from ..sass_verify import verify_sass_binary
from ..sync_tool import _NAMED_BAR_SOURCE_RE, run_sync_check
from .constants import TEMPLATES_DIR


def _compile_cubin_for_audit(
    source_path: Path,
    *,
    arch: str,
    max_regs: int,
    include_dirs: list[Path],
    work_dir: Path,
    timeout_secs: int = 120,
) -> tuple[Path | None, str | None]:
    """Compile a single cubin for `audit --strict-int` using the same host -> docker chain as `ptxas-matrix`."""
    out_cubin = work_dir / f"audit_{arch}.cubin"
    flags = [
        "-cubin", "-O3", "-std=c++20",
        *nvcc_arch_flags(arch),
    ]
    implied_lb_cap = launch_bounds_implied_max_regs(source_path.read_text(encoding="utf-8", errors="replace"), arch)
    if max_regs > 0 and (implied_lb_cap is None or max_regs < implied_lb_cap):
        flags.append(f"-maxrregcount={max_regs}")
    for inc in include_dirs:
        flags.extend(["-I", str(inc)])
    flags.extend([str(source_path.resolve()), "-o", str(out_cubin)])

    host_nvcc = find_nvidia_bin_optional("nvcc")
    host_supported = _host_nvcc_supported_archs(host_nvcc) if host_nvcc else None
    if host_nvcc and host_supported is not None and _arch_supported_by_host(arch, host_supported):
        res = run_cmd([host_nvcc, *flags], timeout=timeout_secs)
        if res.returncode == 0 and out_cubin.is_file():
            return out_cubin, None
        return None, (res.stderr or res.stdout or "").strip()[:300]

    target_kind = "cuda-legacy" if arch in LEGACY_RUNGS else "cuda-modern"
    img = CUDA_LEGACY_IMAGE_DEFAULT if target_kind == "cuda-legacy" else CUDA_MODERN_IMAGE_DEFAULT
    exec_tmp = work_dir / "tmp"
    exec_tmp.mkdir(parents=True, exist_ok=True)
    ro_paths = [source_path.parent.resolve(), *[d.resolve() for d in include_dirs]]
    with acquire_docker_session(
        target_kind,
        image=img,
        required_paths=[*ro_paths, work_dir],
        rw_paths=[work_dir],
        ro_paths=ro_paths,
        reuse_mode=None,
        auto_build=None,
    ) as sess:
        res = run_in_docker_session(sess, "/usr/local/cuda/bin/nvcc", flags, timeout=timeout_secs, env={"TMPDIR": str(exec_tmp)})
        if res.returncode == 0 and out_cubin.is_file():
            return out_cubin, None
        return None, (res.stderr or res.stdout or "").strip()[:300]


_MMA_THROUGHPUT_GUARD = (
    "#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)\n"
    "#pragma nv_mma_throughput\n"
    "#endif\n"
)


def _inject_mma_throughput_pragma(
    source_text: str, kernel_name: str, *, target_sm_num: int | None = None
) -> str:
    """Insert version- (and optionally SM-) guarded `#pragma nv_mma_throughput` before the primary `__global__` entry."""
    if "#pragma nv_mma_throughput" in source_text:
        return source_text
    guard = (
        f"#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)"
        f" && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == {int(target_sm_num) * 10})\n"
        "#pragma nv_mma_throughput\n"
        "#endif\n"
        if target_sm_num is not None and target_sm_num > 0
        else _MMA_THROUGHPUT_GUARD
    )
    pat = re.compile(
        rf'^([ \t]*extern[ \t]+"C"[ \t]+__global__\b[^\n]*\bvoid[ \t]+{re.escape(kernel_name)}\s*\()',
        re.MULTILINE,
    )
    out, n = pat.subn(guard + r"\1", source_text, count=1)
    if n > 0:
        return out
    pat2 = re.compile(r'^([ \t]*(?:extern[ \t]+"C"[ \t]+)?__global__\b)', re.MULTILINE)
    out2, _ = pat2.subn(guard + r"\1", source_text, count=1)
    return out2


def _extract_primary_sass_metrics(aud: dict[str, Any], kernel_name: str) -> tuple[int, int, int]:
    """Return `(total_insts, imad_total, mma_ops)` for the primary generated kernel from an audit report."""
    rows = aud.get("sass_pipe_audit") or []
    best = None
    for r in rows:
        sym = str(r.get("symbol") or "")
        if (sym == kernel_name or kernel_name in sym) and not sym.endswith("_reduce"):
            best = r
            break
    if best is None and rows:
        best = rows[0]
    if not best:
        return 0, 0, 0
    tot = int(best.get("total_insts") or 0)
    imad = int(best.get("imad_wide_hi_ops") or 0) + int(best.get("imad_ptr_ops") or 0)
    mma = int(best.get("mma_ops") or 0)
    return tot, imad, mma


def _probe_mma_throughput(
    *,
    base_src: str,
    base_vres: dict[str, Any],
    plan: dict[str, Any],
    cand: dict[str, Any],
    kernel_name: str,
    standalone: bool,
) -> tuple[bool, str, dict[str, Any]]:
    """Run a fast ptxas+audit A/B probe of `#pragma nv_mma_throughput` on a verified candidate.

    Adopts ONLY when: 0 B stack/spills, 0 warnings, non-regressing occupancy (no occ cliff),
    clean audit, and strict static SASS improvement (`ops` or `imad_total` or `regs` lowered
    without inflating `imad_total`).
    """
    prag_src = _inject_mma_throughput_pragma(base_src, kernel_name, target_sm_num=int(plan["sm_num"]))
    b_ptx = base_vres.get("ptxas") or {}
    b_aud = base_vres.get("audit") or {}
    base_regs = int(b_ptx.get("regs") or 0)
    base_occ = float(b_ptx.get("occupancy_pct") or 0.0)
    base_ops = int(b_aud.get("total_insts") or b_ptx.get("sass_inst_count") or 0)
    base_imad = int(b_aud.get("imad_total") or 0)
    base_stk = int(b_ptx.get("stack_bytes") or 0)

    work_dir = Path(tempfile.mkdtemp(prefix="gd_mmatp_", dir=str(get_work_tmp_root())))
    inc_dirs = [] if standalone else [TEMPLATES_DIR]
    try:
        cand_path = work_dir / f"{kernel_name}.cu"
        cand_path.write_text(prag_src, encoding="utf-8")
        ptx = run_ptxas_matrix(
            cand_path,
            archs=[plan["sm"]],
            include_dirs=inc_dirs,
            max_regs=cand["max_regs"],
            block_threads=cand["threads"],
            use_fast_math=False,
        )
        ptx_passed = bool(ptx.get("passed"))
        ptx_row = (ptx.get("rows") or [{}])[0]
        prag_regs = int(ptx_row.get("regs") or 0)
        prag_occ = float(ptx_row.get("occupancy_pct") or 0.0)
        prag_stk = int(ptx_row.get("stack_bytes") or 0)
        prag_spills = int(ptx_row.get("spill_stores") or 0) + int(ptx_row.get("spill_loads") or 0)
        prag_cliff = ptx_row.get("occ_cliff")

        base_rec: dict[str, Any] = {
            "mode": "auto",
            "status": "KEPT_BASE",
            "base_regs": base_regs,
            "prag_regs": prag_regs,
            "base_occ_pct": base_occ,
            "prag_occ_pct": prag_occ,
            "base_ops": base_ops,
            "prag_ops": int(ptx_row.get("sass_inst_count") or 0),
            "base_imad_total": base_imad,
            "prag_imad_total": base_imad,
            "base_stack_bytes": base_stk,
            "prag_stack_bytes": prag_stk,
            "prag_spill_bytes": prag_spills,
            "reason": "",
        }
        if not ptx_passed or prag_stk > 0 or prag_spills > 0:
            base_rec["status"] = "REJECTED_SPILL" if (prag_stk > 0 or prag_spills > 0) else "REJECTED_PTXAS"
            base_rec["reason"] = f"ptxas rejected pragma variant (stk={prag_stk}B, spill={prag_spills}B)"
            return False, base_src, base_rec
        if prag_occ < base_occ or prag_cliff is not None:
            base_rec["status"] = "REJECTED_OCC"
            base_rec["reason"] = f"occupancy regressed ({base_occ}% -> {prag_occ}%, cliff={prag_cliff})"
            return False, base_src, base_rec

        cubin_path, comp_err = _compile_cubin_for_audit(
            cand_path,
            arch=plan["sm"],
            max_regs=cand["max_regs"],
            include_dirs=inc_dirs,
            work_dir=work_dir,
        )
        if cubin_path is None:
            base_rec["status"] = "REJECTED_AUDIT"
            base_rec["reason"] = f"cubin compile failed: {comp_err}"
            return False, base_src, base_rec
        aud = audit_binary_and_sources(cubin_path, [cand_path])
        aud_s = aud.get("summary") or {}
        prag_ops, prag_imad, _mma = _extract_primary_sass_metrics(aud, kernel_name)
        base_rec["prag_ops"] = prag_ops
        base_rec["prag_imad_total"] = prag_imad
        aud_ok = (
            bool(aud.get("pure_int_gate_passed"))
            and int(aud_s.get("imad_wide_hi_warning_count") or 0) == 0
            and int(aud_s.get("smem_byte_wide_warning_count") or 0) == 0
        )
        if not aud_ok:
            base_rec["status"] = "REJECTED_AUDIT"
            base_rec["reason"] = "audit warnings/errors increased under pragma"
            return False, base_src, base_rec

        if prag_ops == base_ops and prag_imad == base_imad and prag_regs == base_regs:
            base_rec["status"] = "NO_SASS_DIFF"
            base_rec["reason"] = "no static regs/ops/IMAD change; keep baseline (try `--mma-throughput on` + `ablate` for pure schedule-order gains)"
            return False, base_src, base_rec

        improved = (
            prag_imad <= base_imad
            and prag_ops <= base_ops
            and (prag_ops < base_ops or prag_imad < base_imad or prag_regs < base_regs)
        )
        if improved:
            base_rec["status"] = "ADOPTED"
            base_rec["reason"] = (
                f"0B spill, same occ ({prag_occ}%), static win (ops {base_ops}->{prag_ops}, imad {base_imad}->{prag_imad}, reg {base_regs}->{prag_regs}); "
                "verify final wall-clock with `gpu_diag.py ablate`"
            )
            return True, prag_src, base_rec

        base_rec["status"] = "KEPT_BASE"
        base_rec["reason"] = (
            f"pragma increased static cost (ops {base_ops}->{prag_ops}, imad {base_imad}->{prag_imad}, reg {base_regs}->{prag_regs}); "
            "kept baseline (use `--mma-throughput on` + `ablate` to override)"
        )
        return False, base_src, base_rec
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _resolve_streamk_faial_geom(plan: dict[str, Any], cand: dict[str, Any] | None = None) -> tuple[int, int, int, int, int, int]:
    """Return `(m_v, n_v, k_v, steady_tiles, max_parts, launch_ctas)` with a guaranteed active Stream-K partition.

    When the planned shape saturates SMs (`dp_eta_sm_saturated`, `rem_tiles == 0`) or a secondary candidate
    has a different `(bm, bn)` than `top_cand`, synthesize a minimal valid active split (`rem_tiles > 0`,
    `eff_ctas > rem_tiles`, `max_parts >= 2`) so Faial verifies BOTH Phase A/B in Stage-1 and the live
    partial-reduction loop in Stage-2 `_reduce` instead of failing on degenerate `zero-accesses`.
    """
    m_v = int(plan.get("m_dim") or 256)
    n_v = int(plan.get("n_dim") or 1024)
    k_v = int(plan.get("k_dim") or 1024)
    wp_sk = (plan.get("wave_plan") or {}).get("streamk_plan") or {}
    st_v = int(wp_sk.get("steady_tiles") or 0)
    mp_v = max(1, int(wp_sk.get("max_parts") or 2))
    nc_v = max(1, int(wp_sk.get("launch_ctas") or 4))

    bm = max(1, int((cand or {}).get("bm") or 64))
    bn = max(1, int((cand or {}).get("bn") or 64))
    g0_cand = ((m_v + bm - 1) // bm) * ((n_v + bn - 1) // bn)
    n_chunks = max(1, k_v >> 6)
    rem_v = g0_cand - min(max(0, st_v), g0_cand)
    eff_ctas = min(nc_v, rem_v * n_chunks) if rem_v > 0 else 0
    if rem_v <= 0 or eff_ctas <= rem_v or mp_v < 2:
        rem_v = max(1, min(g0_cand, 4))
        st_v = max(0, g0_cand - rem_v)
        nc_v = min(rem_v * n_chunks, max(rem_v * 2, 2))
        mp_v = max(2, (nc_v + rem_v - 1) // rem_v + 1)
    return m_v, n_v, k_v, st_v, mp_v, nc_v


def _mla_swa_faial_jobs(plan: dict[str, Any], is_two_stage: bool) -> list[tuple[str | None, list[str]]]:
    qm = str(plan.get("quant") or "")
    if qm == "mla_decode":
        s1_base = ["n_tok=2", "n_q_heads=8", "seq_len=32", "pos_end=32", "win_len=0"]
    elif qm == "swa_decode":
        s1_base = ["n_tok=2", "n_q_heads=8", "n_kv_heads=2", "seq_len=32", "pos_end=40", "win_len=24"]
    else:
        s1_base = ["n_tok=2", "n_q_heads=8", "n_kv_heads=2", "seq_len=32", "pos_end=32", "win_len=0"]
    if is_two_stage:
        st_tok = "6" if qm == "swa_decode" else "8"
        return [
            (plan["kernel_name"], [*s1_base, "n_splits=4", f"split_size_tok={st_tok}"]),
            (f"{plan['kernel_name']}_reduce", ["n_q_heads=8", "n_splits=4"]),
        ]
    return [(None, s1_base)]


def _build_faial_jobs(
    plan: dict[str, Any], is_two_stage: bool, cand: dict[str, Any] | None = None
) -> list[tuple[str | None, list[str]]]:
    """Return concrete `(kernel_filter, params)` jobs for `run_faial` across all 17 codegen ops."""
    op_name = str(plan["op"])
    if op_name == "attn_prefill":
        if str(plan.get("quant") or "") == "dp4a_flash_prefill":
            return [(None, ["n_q_heads=8", "n_kv_heads=2", "seq_q=8", "seq_kv=16", "kv_mode=1"])]
        if str(plan.get("quant") or "") in ATTN_PREFILL_BIDIR_MODES:
            return [(None, ["n_batches=2", "n_q_heads=8", "n_kv_heads=2", "head_dim=64", "prefix_len=8", "mask_cut=16"])]
        return [(None, ["n_q_heads=8", "n_kv_heads=2", "seq_q=16", "seq_kv=16", "head_dim=64", "window_size=8", "rope_dim=16"])]
    if op_name == "attn_verify":
        qm_v = str(plan.get("quant") or "")
        if qm_v in ATTN_MLA_SWA_MODES:
            return _mla_swa_faial_jobs(plan, is_two_stage)
        hd_v = int((cand or {}).get("head_dim") or plan.get("head_dim") or 128)
        if qm_v == "retrieve_2stage":
            return [(None, ["n_kv_heads=2", "n_pages=4", "page_tokens=32", f"head_dim={hd_v}", "top_k_pages=3", "n_sink_pages=1", "n_recent_pages=1"])]
        if qm_v == "dsa_indexer":
            return [(None, [f"n_tok={plan.get('m_dim') or 4}", "n_idx_heads=4", f"seq_len={plan.get('n_dim') or 32}", f"idx_dim={hd_v}", "top_k_sel=8"])]
        if qm_v in ATTN_VERIFY_PARITY_MAP:
            pt_v = int((cand or {}).get("page_tokens") or plan.get("page_tokens") or 32)
            mp_v = max(1, (32 + pt_v - 1) // pt_v)
            if is_two_stage:
                return [
                    (plan["kernel_name"], ["n_tok=4", "n_q_heads=8", "n_kv_heads=2", "seq_len=32", f"head_dim={hd_v}", f"max_pages={mp_v}", "prefix_len=16", "n_splits=4", "split_size_tok=8"]),
                    (f"{plan['kernel_name']}_reduce", ["n_tok=4", "n_q_heads=8", "n_splits=4"]),
                ]
            return [(None, ["n_tok=4", "n_q_heads=8", "n_kv_heads=2", "seq_len=32", f"head_dim={hd_v}", f"max_pages={mp_v}", "prefix_len=16"])]
        if is_two_stage:
            return [
                (plan["kernel_name"], ["n_tok=4", "n_q_heads=8", "n_kv_heads=2", "kv_len=16", "head_dim=64", "n_splits=4", "split_size_tok=4"]),
                (f"{plan['kernel_name']}_reduce", ["n_tok=4", "n_q_heads=8", "head_dim=64", "n_splits=4"]),
            ]
        return [(None, ["n_tok=4", "n_q_heads=8", "n_kv_heads=2", "kv_len=16", "head_dim=64"])]
    if op_name == "gdn_ssm":
        qm = str(plan.get("quant") or "")
        if qm == "mamba2_ssd_chunk_scan":
            return [(None, ["batch=1", "n_chunks=2", "chunk_size=16", "n_heads=4", "d_head=16", "d_state=32"])]
        if qm in ("wy_chunk", "wy_chunk_ozaki2"):
            return [(None, ["n_chunks=4", "dim=32", "dim_v=32", "split_dv=2"])]
        if qm == "deferred_rollback":
            rb_d = int(plan.get("head_dim") or 32)
            return [(None, ["n_tok=4", "commit_k=2", "n_heads=4", f"dim={rb_d}"])]
        return [(None, ["n_heads=4", "dim=32"])]
    if op_name == "moe_gemm":
        qm_m = str(plan.get("quant") or "")
        if qm_m == "router_plan_last_cta":
            return [(None, [f"n_experts={plan.get('n_dim') or 64}", f"k_dim={plan.get('k_dim') or 64}", "top_k=2"])]
        if qm_m == "moe_vram_ring_stream":
            return [(None, ["n_slots=8", "top_k=2", "n_dim=64", "k_dim=64", "n_cache_slots=4", "num_anchor_slots=1", "poll_iters=4"])]
        if qm_m == "bucket_slots":
            return [(None, ["n_slots=8", "num_experts=8"])]
        if qm_m == "gather_basis_quant":
            return [(None, ["expert_idx=0", "n_slots=8", f"k_dim={plan.get('k_dim') or 256}", "src_is_fp32=1", "do_fwht128=1"])]
        if qm_m == "scatter_weighted":
            return [(None, ["expert_idx=0", "n_slots=8", f"n_dim={plan.get('n_dim') or 256}", "out_is_i8_ue8m7=1"])]
        return [(None, ["n_slots=8", "top_k=2", "n_dim=64", "k_dim=64"])]
    if op_name == "train_bwd":
        qm = str(plan.get("quant") or "")
        if qm == "ozaki2_crt_gemm":
            return [(None, ["m_dim=32", "n_dim=32", "k_dim=64"])]
        if qm == "ozaki3_gemm":
            return [(None, ["m_dim=32", "n_dim=32", "k_dim=64", "target_bits=20"])]
        if qm == "fp8_bwd_2lvl":
            if is_two_stage:
                return [
                    (plan["kernel_name"], ["m_dim=32", "n_dim=32", "k_dim=128", "n_splits=2"]),
                    (f"{plan['kernel_name']}_reduce", ["m_dim=32", "n_dim=32", "n_splits=2"]),
                ]
            return [(None, ["m_dim=32", "n_dim=32", "k_dim=128"])]
        if qm == "rmsnorm_bwd":
            return [
                (plan["kernel_name"], ["n_rows=32", "dim=64"]),
                (f"{plan['kernel_name']}_dgamma_reduce", ["n_rows=32", "dim=64"]),
            ]
        if qm == "rope_bwd":
            return [(None, ["n_rows=16", "head_dim=64"])]
        if qm == "cross_entropy_bwd":
            return [(None, ["n_rows=8", "vocab_size=64"])]
        if qm == "flash_attn_bwd":
            hd = int(plan.get("head_dim") or 64)
            kn = str(plan["kernel_name"])
            return [
                (f"{kn}_fwd_lse", ["batch=1", "n_q_heads=4", "n_kv_heads=2", "seq_len=32", f"head_dim={hd}"]),
                (f"{kn}_dq", ["batch=1", "n_q_heads=4", "n_kv_heads=2", "seq_len=32", f"head_dim={hd}"]),
                (kn, ["batch=1", "n_q_heads=4", "n_kv_heads=2", "seq_len=32", f"head_dim={hd}"]),
            ]
        if qm == "gdn_bwd":
            return [(None, ["n_chunks=4", "dim_k=32", "dim_v=32", "split_dv=2"])]
        if qm == "trit5_bwd_dx":
            return [(None, ["m_dim=4", "n_dim=64", "k_dim=40"])]
        if qm == "lora_fused_gemm":
            return [(None, ["m_dim=32", "n_dim=32", "k_dim=64", "rank=16"])]
        if qm == "conv1d_bwd":
            return [(None, ["batch=2", "channels=16", "seq_len=64", "k_size=4"])]
        if qm == "embed_bwd":
            return [(None, ["vocab_size=32", "d_dim=64"])]
        return [(None, ["n_elems=256"])]
    if op_name == "train_opt":
        if plan.get("quant") == "grad_norm_clip":
            return [(plan["kernel_name"], ["n_elems=256", "n_parts=16"]), (f"{plan['kernel_name']}_reduce", ["n_parts=16"])]
        if plan.get("quant") == "adamw_q7_24":
            return [(plan["kernel_name"], ["n_elems=256"])]
        return [(None, ["n_elems=256"])]
    if op_name == "sublayer_l2":
        qm = str(plan.get("quant") or "")
        if qm == "ring_poll_ctrl":
            return [(None, ["max_active_m=64", "watchdog_us=1000"])]
        if qm == "ring_commit_ctrl":
            return [(None, ["active_m=4", "layer_id=0", "top_k=2", "status_in=0", "accept_len=1"])]
        if qm == "cuda_graph_while":
            return [(plan["kernel_name"], ["ring_cap=16"])]
        if qm == "svd_residual_vx":
            return [(None, ["m_tokens=4", "r_rank=32", "k_cols=256", "x_sc_is_ue8m7=1"])]
        if qm == "svd_residual_uz_add":
            return [(None, ["m_tokens=4", "n_rows=128", "r_rank=32"])]
        if qm == "bmf_bitpack_x":
            return [(None, ["m_tokens=4", "k_cols=256", "k_words_pad=8"])]
        if qm == "bmf_bmma_gemm":
            return [(None, ["m_tokens=4", "n_out=128", "k_cols=256", "k_words_pad=8", "tile_rows=16", "rank=4"])]
        if qm == "bmf_epi_ue8m7":
            return [(None, ["m_tokens=4", "n_out=128", "tile_rows=16"])]
        if qm == "req_rt_dequant_tile":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "src_codec=20", "src_flags=0", "n_rows=64"])]
        if qm == "req_rt_basis_xform":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "s_basis=0", "d_basis=1"])]
        if qm == "req_rt_svd_sketch_slab":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "svd_rank=16", "src_codec=20", "n_rows=64"])]
        if qm == "req_rt_svd_finalize_v":
            return [(None, ["k_cols=256", "svd_rank=16"])]
        if qm == "req_rt_svd_subtract_slab":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "svd_rank=16"])]
        if qm == "req_rt_block_ldlq":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "flags=0"])]
        if qm == "req_rt_quant_encode":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "dst_codec=20", "flags=0", "n_rows=64"])]
        if qm == "req_rt_trellis_dp":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "dst_codec=36", "flags=0", "n_rows=64"])]
        if qm == "req_rt_repack":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "src_codec=20", "dst_codec=20", "flags=0", "src_layout=0", "dst_layout=0", "n_rows=64"])]
        if qm == "req_rt_stats_pass1_amax":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "svd_rank=0", "src_codec=20", "n_rows=64"])]
        if qm == "req_rt_finalize_stats":
            return [(None, ["n_rows=64", "k_cols=256"])]
        if qm == "req_rt_stats_slab":
            return [(None, ["row_offset=0", "slab_rows=16", "k_cols=256", "dst_codec=20", "src_codec=20", "n_rows=64"])]
        return [(None, [f"m_dim={plan.get('m_dim') or 4}", f"n_dim={plan.get('n_dim') or 256}", f"k_dim={plan.get('k_dim') or 128}"])]
    if op_name == "embed":
        d_v = int(plan.get("k_dim") or 256)
        if str(plan.get("quant") or "") == "engram_lookup_gate":
            return [(None, [f"n_tokens={plan.get('m_dim') or 8}", f"d_dim={d_v}", "n_hash_heads=4", "table_slots=32", "ngram_n=3"])]
        return [(None, [f"n_tokens={plan.get('m_dim') or 4}", f"vocab_size={plan.get('n_dim') or 32}", f"d_dim={d_v}", f"row_bytes={d_v * 2}", "fmt=3"])]
    if op_name == "sample":
        if str(plan.get("quant") or "") == "diffusion_unmask_step":
            return [(None, [f"batch_size={plan.get('m_dim') or 2}", "block_len=8", f"vocab_size={plan.get('n_dim') or 64}", "mask_token_id=0", "max_unmask_per_step=4"])]
        return [(None, [f"n_batch={plan.get('m_dim') or 2}", f"vocab_size={plan.get('n_dim') or 128}", "hist_len=8", "top_k=16", "repeat_triggered=0"])]
    if op_name == "spec_ctrl":
        return [(None, ["m_verify=4", "vocab_size=16", "eos_token_id=2", "swa_win=16", "swa_cap=32"])]
    if op_name == "vision":
        qm = str(plan.get("quant") or "")
        if qm == "patch_embed_conv":
            return [(None, ["n_imgs=2", "c_in=3", "p_t=2", "p_h=2", "p_w=2", "d_out=64"])]
        if qm == "mrope_2d":
            return [(None, ["n_imgs=2", "total_tokens=16", "n_heads=4", "head_dim=64", "mrope_t=8", "mrope_h=12", "mrope_w=12"])]
        return [(None, ["n_imgs=2", "total_merged_tokens=8", "d_dim=64", "merge_h=2", "merge_w=2"])]
    if op_name == "collective":
        qm = str(plan.get("quant") or "")
        if qm == "allreduce_1shot_2shot":
            return [(None, ["rank=0", "world_size=4", "n_elems=256", "mode=0", "epoch=1", "max_spins=4"])]
        return [(None, ["rank=0", "world_size=4", "n_recv_tokens=8", "token_dim=64"])]
    if op_name == "rung_isa":
        return [(None, [f"m_dim={plan.get('m_dim') or 32}", f"n_dim={plan.get('n_dim') or 64}", f"k_dim={plan.get('k_dim') or 256}"])]
    if op_name == "repack":
        qm = plan.get("quant")
        if qm == "flat_k16b":
            return [(None, [f"n_dim={plan.get('n_dim') or 256}", f"k_u4={max(16, (plan.get('k_dim') or 256) // 16)}"])]
        if qm == "w8a8_g128":
            return [(None, [f"n_dim={plan.get('n_dim') or 64}", f"k_dim={plan.get('k_dim') or 1024}", "scale_mode=0"])]
        if qm == "ozaki2_soa":
            return [(None, [f"n_dim={plan.get('n_dim') or 64}", f"k_dim={plan.get('k_dim') or 1024}"])]
        if qm == "k5v5_split":
            return [(None, [f"n_rows={plan.get('n_dim') or 64}", f"head_dim={plan.get('k_dim') or 128}"])]
        if qm == "tile_page4k":
            return [(None, [f"n_rows={plan.get('n_dim') or 64}", f"row_u4={max(1, (plan.get('k_dim') or 256) // 16)}", "page_u4=256"])]
        if qm in ("q4_0_r8", "q2_x8_block"):
            return [(None, [f"n_dim={plan.get('n_dim') or 64}", f"k_dim={plan.get('k_dim') or 512}"])]
        if qm in ("planar_u4_p1", "planar_u4_p2", "planar_u4_p3", "planar_u4_p4"):
            return [(None, [f"n_dim={plan.get('n_dim') or 64}", f"k_steps={max(1, (plan.get('k_dim') or 512) // 64)}"])]
        if qm in ("planar_scales_u8", "planar_scales_u16"):
            div = 32 if qm == "planar_scales_u8" else 64
            return [(None, [f"n_dim={plan.get('n_dim') or 64}", f"n_grp={max(1, (plan.get('k_dim') or 512) // div)}"])]
        return [(None, [f"n_dim={plan.get('n_dim') or 256}"])]
    if op_name == "gemv":
        qm = str(plan.get("quant") or "")
        if qm in EXT_GEMV_QUANTS:
            n_v = int(plan.get("n_dim") or 256)
            k_v = int(plan.get("k_dim") or 1024)
            _ka, b_bytes, b_el, _bc = EXT_GEMV_SPECS[qm]
            if qm in ("exl3_half_mcg", "exl3_half_mul1"):
                two_k = 7 if qm == "exl3_half_mcg" else 5
                return [(None, [f"n_dim={n_v}", f"k_dim={k_v}", f"row_bytes={(k_v // 16) * two_k}", f"two_k={two_k}"])]
            if qm in ("prog23_q2", "prog23_q3"):
                return [(None, [f"n_dim={n_v}", f"k_dim={k_v}", f"b2_row_bytes={k_v // 4}", f"l1_row_bytes={k_v // 8}"])]
            rb = (k_v // b_el) * b_bytes
            return [(None, [f"n_dim={n_v}", f"k_dim={k_v}", f"row_bytes={rb}"])]
        if qm in MODERN_GEMV_QUANTS or qm in GGUF_QUANTS or qm in EXL3_FITQ2_VDICT_QUANTS or qm in PARETO_R9_QUANTS:
            k_def_f = 512 if qm == "plain8_g512" else (768 if qm == "leech24_g24_2b" else 1024)
            return [(None, [f"n_dim={plan.get('n_dim') or 256}", f"k_dim={plan.get('k_dim') or k_def_f}"])]
        return [(None, [f"n_out={plan.get('n_dim') or 1024}", f"k_dim={plan.get('k_dim') or 1024}"])]
    if op_name == "norm_quant":
        if plan.get("epilogue") == "kronecker_fwht_quant":
            d_v = plan.get("k_dim") or 768
            return [(None, [f"n_rows={plan.get('m_dim') or 64}", f"d_dim={d_v}", f"kron_m={max(1, d_v // 128)}"])]
        if plan.get("epilogue") == "flatquant_kron_quant":
            d_v = plan.get("k_dim") or 256
            p_l = 16 if (d_v % 16 == 0) else 4
            p_r = max(1, d_v // p_l)
            return [(None, [f"n_rows={plan.get('m_dim') or 64}", f"d_dim={d_v}", f"p_l_dim={p_l}", f"p_r_dim={p_r}"])]
        if plan.get("epilogue") == "qknorm_rope_q_quant":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", "n_q_heads=4", f"rotary_dim={plan.get('k_dim') or 128}"])]
        if plan.get("epilogue") == "qknorm_rope_kvstore" and plan.get("quant") is not None:
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", "n_kv_heads=2", f"seq_len={plan.get('n_dim') or 64}", "max_pages=2", f"rotary_dim={plan.get('k_dim') or 128}"])]
        if plan.get("epilogue") == "k5v5_post_rope_reloc":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", "n_kv_heads=2", f"seq_len={plan.get('n_dim') or 64}", "max_pages=2", f"rotary_dim={plan.get('k_dim') or 128}", "is_pure_rope_layer=1"])]
        if plan.get("epilogue") == "qknorm_rope_kvstore":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", f"head_dim={plan.get('k_dim') or 128}"])]
        if plan.get("epilogue") == "conv1d_silu_quant":
            return [(None, [f"n_rows={plan.get('m_dim') or 8}", f"d_dim={plan.get('k_dim') or 128}", "k_conv=4"])]
        if plan.get("epilogue") == "layernorm_quant":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", f"d_dim={plan.get('k_dim') or 128}"])]
        if plan.get("epilogue") == "residual_bias_cast":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", f"d_dim={plan.get('k_dim') or 256}"])]
        if plan.get("epilogue") == "rhad256_quant":
            return [(None, [f"n_rows={plan.get('m_dim') or 64}"])]
        if plan.get("epilogue") == "rowstats_regcache":
            return [(None, [f"n_rows={plan.get('m_dim') or 64}", f"c_dim={plan.get('k_dim') or 512}"])]
        if plan.get("epilogue") == "gated_attn_sigmoid":
            return [(None, [f"n_rows={plan.get('m_dim') or 16}", f"d_dim={plan.get('k_dim') or 256}", "head_shift=0"])]
        if plan.get("epilogue") == "mhc_sinkhorn_mix":
            return [(None, [f"n_tokens={plan.get('m_dim') or 8}", "n_streams=4", f"d_dim={plan.get('k_dim') or 256}", "sinkhorn_iters=4"])]
        if plan.get("epilogue") == "attn_res_depth":
            return [(None, ["n_blocks=4", f"n_tokens={plan.get('m_dim') or 8}", f"d_dim={plan.get('k_dim') or 256}"])]
        if plan.get("epilogue") == "mtp_fuse_hidden_embed":
            return [(None, [f"n_tokens={plan.get('m_dim') or 8}", f"d_dim={plan.get('k_dim') or 256}"])]
        return [(None, [f"n_rows={plan.get('m_dim') or 64}", f"d_dim={plan.get('k_dim') or 1024}"])]
    if op_name == "trellis_dp":
        return [(None, [f"n_tiles={plan.get('m_dim') or 64}"])]
    if op_name == "dequant_tile":
        return [(None, ["row_offset=0", f"slab_rows={plan.get('m_dim') or 16}", f"k_cols={plan.get('k_dim') or 256}"])]
    if op_name == "block_ldlq":
        q_ldlq = str(plan.get("quant") or "step_tile16")
        if q_ldlq == "hessian_prep":
            return [(None, [f"k_cols={plan.get('k_dim') or 32}"])]
        if q_ldlq == "chol_inv":
            return [(None, [f"k_cols={plan.get('k_dim') or 32}", "flags=0"])]
        return [(None, [f"n_out={plan.get('m_dim') or 16}", f"k_cols={plan.get('k_dim') or 32}", "flags=0"])]
    if op_name == "attn_decode":
        if str(plan.get("quant") or "") == "dsa_sparse_attn":
            hd_d = int((cand or {}).get("head_dim") or plan.get("head_dim") or 128)
            return [(None, [f"n_tok={plan.get('m_dim') or 2}", "n_q_heads=8", "n_kv_heads=2", f"seq_len={plan.get('k_dim') or 32}", "top_k_sel=8", f"head_dim={hd_d}"])]
        if str(plan.get("quant") or "") in ATTN_MLA_SWA_MODES:
            return _mla_swa_faial_jobs(plan, is_two_stage)
        seq_v = int(plan.get("k_dim") or 1024)
        ptok_v = int(plan.get("page_tokens") or 32)
        extra_p4k = [f"max_pages={max(1, (seq_v + ptok_v - 1) // ptok_v)}"] if plan.get("kv_pack") == "paged_4k" else []
        if is_two_stage:
            return [
                (plan["kernel_name"], ["n_q_heads=32", "n_kv_heads=8", f"seq_len={seq_v}", *extra_p4k, "n_splits=4", "split_size_tok=0"]),
                (f"{plan['kernel_name']}_reduce", ["n_q_heads=32", "n_splits=4"]),
            ]
        return [(None, ["n_q_heads=32", "n_kv_heads=8", f"seq_len={seq_v}", *extra_p4k])]
    if op_name == "moe_route":
        if plan.get("epilogue") == "route_dedup_ballot":
            return [(None, [f"n_routes={plan.get('m_dim') or 16}"])]
        if plan.get("epilogue") == "topk_bias_zero_expert":
            nt_e = int(plan.get("n_dim") or 64)
            return [(None, [f"n_tokens={plan.get('m_dim') or 32}", f"n_total_experts={nt_e}", f"n_compute_experts={max(1, (nt_e * 3) // 4)}"])]
        return [(None, [f"n_tokens={plan.get('m_dim') or 32}", f"n_experts={plan.get('n_dim') or 64}"])]
    if op_name == "lm_head_screen":
        return [(None, [f"vocab_size={plan.get('n_dim') or 32768}", f"k_dim={plan.get('k_dim') or 1024}"])]
    if is_two_stage and plan.get("split_k_mode") == "streamk":
        m_v, n_v, k_v, st_v, mp_v, nc_v = _resolve_streamk_faial_geom(plan, cand)
        return [
            (plan["kernel_name"], [f"m_dim={m_v}", f"n_dim={n_v}", f"k_dim={k_v}", f"steady_tiles={st_v}", f"max_parts={mp_v}"]),
            (f"{plan['kernel_name']}_reduce", [f"m_dim={m_v}", f"n_dim={n_v}", f"k_dim={k_v}", f"steady_tiles={st_v}", f"max_parts={mp_v}", f"n_ctas_s1={nc_v}"]),
        ]
    if is_two_stage:
        m_v = plan.get("m_dim") or 256
        n_v = plan.get("n_dim") or 1024
        k_v = plan.get("k_dim") or 1024
        return [
            (plan["kernel_name"], [f"m_dim={m_v}", f"n_dim={n_v}", f"k_dim={k_v}", "n_splits=2"]),
            (f"{plan['kernel_name']}_reduce", [f"m_dim={m_v}", f"n_dim={n_v}", "n_splits=2"]),
        ]
    return [(None, [f"m_dim={plan.get('m_dim') or 256}", f"n_dim={plan.get('n_dim') or 1024}", f"k_dim={plan.get('k_dim') or 1024}"])]


def _slice_global_block(source_text: str, k_flt: str, *, header_stop_markers: tuple[str, ...] = ()) -> str | None:
    """Slice common header plus the single `extern \"C\" __global__` definition matching `k_flt`."""
    hdr_candidates: list[int] = []
    for mk in (*header_stop_markers, 'extern "C" __global__'):
        pos = source_text.find(mk)
        if pos > 0:
            hdr_candidates.append(pos)
    if not hdr_candidates:
        return None
    hdr_cut = min(hdr_candidates)
    common_hdr = source_text[:hdr_cut]
    m_k = re.search(rf'extern\s+"C"\s+__global__[^;{{]*\bvoid\s+{re.escape(k_flt)}\s*\(', source_text)
    if not m_k:
        return None
    blk_start = m_k.start()
    for mk in header_stop_markers:
        m_start = source_text.rfind(mk, 0, m_k.start())
        if m_start >= hdr_cut:
            blk_start = min(blk_start, m_start)
    m_next = re.search(
        r"(?://\s*Stage-[12] launch geometry:|//\s*Forward\(LSE\) launch:|//\s*Backward dQ launch:|"
        r"//\s*Backward dKV \(LPT\) launch:|//\s*Control kernel called at end of WHILE body graph|"
        r"//\s*Batch-prep launch:|//\s*DISTINCT_KERNEL_ROLE\(|extern\s+\"C\"\s+__global__)",
        source_text[m_k.end() :],
    )
    blk_end = (m_k.end() + m_next.start()) if m_next else len(source_text)
    return common_hdr + source_text[blk_start:blk_end]


def _isolate_faial_tu(
    source_text: str,
    op_name: str,
    quant: str | None,
    is_two_stage: bool,
    k_flt: str | None,
    work_dir: Path,
    j_idx: int,
    fallback_path: Path,
) -> Path:
    """Isolate one `__global__` entry point into a temp TU so faial never mixes Stage-1/Stage-2 params."""
    if k_flt and (
        (op_name == "sublayer_l2" and str(quant or "") == "cuda_graph_while")
        or (op_name == "train_opt" and str(quant or "") == "adamw_q7_24")
        or (op_name == "train_bwd" and str(quant or "") == "flash_attn_bwd")
    ):
        markers: tuple[str, ...]
        if op_name == "sublayer_l2":
            markers = ("// Control kernel called at end of WHILE body graph",)
        elif op_name == "train_opt":
            markers = ("// Batch-prep launch:",)
        else:
            markers = ("// Forward(LSE) launch:", "// Backward dQ launch:", "// Backward dKV (LPT) launch:")
        iso_src = _slice_global_block(source_text, k_flt, header_stop_markers=markers)
        if iso_src is not None:
            iso = work_dir / f"faial_iso_{j_idx}.cu"
            iso.write_text(iso_src, encoding="utf-8")
            return iso
    elif is_two_stage and k_flt:
        m_s2 = re.search(r"//\s*(?:Stage-2 launch geometry:|Launch geometry \(Stage-2\):)", source_text)
        if not m_s2:
            raise RuntimeError(f"Failed to isolate two-stage Faial TU for `{k_flt}`: missing Stage-2 marker.")
        s2_marker = m_s2.group(0)
        m_s1 = re.search(r"//\s*(?:Stage-1 launch geometry:|Launch geometry \(Stage-1\):)", source_text)
        s1_marker = m_s1.group(0) if m_s1 else "// Stage-1 launch geometry:"
        stage_marker = s2_marker if k_flt.endswith("_reduce") else s1_marker
        iso_src = _slice_global_block(source_text, k_flt, header_stop_markers=(stage_marker, s1_marker))
        if iso_src is None:
            raise RuntimeError(f"Failed to isolate two-stage Faial TU for `{k_flt}`: kernel definition not found.")
        iso = work_dir / f"faial_iso_{j_idx}.cu"
        iso.write_text(iso_src, encoding="utf-8")
        return iso
    return fallback_path


def _expected_sass_methods(plan: dict[str, Any]) -> list[str] | None:
    """Return required `sass-verify` methods for native ISA / specialized kernels, or `None` if N/A."""
    op = str(plan.get("op") or "")
    quant = str(plan.get("quant") or "")
    sm_str = str(plan.get("sm") or "sm_89")
    sm_num = int(sm_str.split("_")[1].rstrip("af")) if "_" in sm_str else 89
    if op == "attn_prefill" and quant == "dp4a_flash_prefill":
        return ["dp4a_s8", "zero_spills"] if sm_num < 70 else (["dp4a_s8_sm70", "zero_spills"] if sm_num == 70 else ["zero_spills"])
    if op == "imma" and quant == "dp4a_tiled_gemm":
        return ["dp4a_s8", "zero_spills"] if sm_num < 70 else (["dp4a_s8_sm70", "zero_spills"] if sm_num == 70 else ["zero_spills"])
    if op == "imma_s4" and sm_str == "sm_75":
        return ["imma_8832_s4", "zero_spills"]
    if op == "attn_prefill" and quant == "flash_s4":
        return ["imma_s4", "zero_spills"]
    if op == "attn_verify" and quant == "k5v5_imma_verify":
        return ["imma_s8_sm80" if sm_str == "sm_80" else "attn_imma_s8", "zero_spills"]
    if op == "train_bwd" and quant == "ozaki3_gemm":
        return ["imma_s8", "imma_u8", "zero_spills"]
    if op != "rung_isa":
        return None
    exp_map: dict[str, list[str]] = {
        "dp4a_4row": ["dp4a_s8" if sm_num < 75 else "imma_s8", "zero_spills"],
        "hmma_884": ["hmma_884", "zero_spills"],
        "imma_8816_s8": ["imma_8816_s8", "zero_spills"],
        "imma_8832_s4": ["imma_8832_s4", "zero_spills"],
        "bmma_88128_xor": ["bmma_88128_xor", "zero_spills"],
        "bmma_168256_and": ["bmma_168256_and", "zero_spills"],
        "wgmma_fp8_ws": ["wgmma_mma", "pdl_gdc", "pdl_wait", "zero_spills"],
        "wgmma_s8_tma": ["wgmma_mma", "pdl_gdc", "pdl_wait", "zero_spills"],
        "tcgen05_utcimma": ["tcgen05_utcmma", "credux_f32", "pdl_gdc", "zero_spills"],
        "tcgen05_utcomma_fp4": ["tcgen05_utcmma", "credux_f32", "pdl_gdc", "zero_spills"],
        "tcgen05_s8_tma": ["tcgen05_utcmma", "pdl_gdc", "pdl_wait", "zero_spills"],
        "omma_sf_nvfp4": ["omma_sf", "ldsm_mt1616", "zero_spills"],
        "omma_sf_mxfp4": ["omma_sf", "ldsm_mt1616", "zero_spills"],
        "transposed_imma_s8": ["imma_s8_sm80" if sm_str == "sm_80" else "imma_s8", "zero_spills"],
    }
    return exp_map.get(quant, ["zero_spills"])


def _verify_candidate(
    *,
    source_text: str,
    plan: dict[str, Any],
    cand: dict[str, Any],
    standalone: bool,
    strict_mufu: bool = False,
) -> dict[str, Any]:
    """Run closed-loop verification (hygiene + ptxas-matrix + audit + faial) on one candidate."""
    t0 = time.monotonic()
    work_dir = Path(tempfile.mkdtemp(prefix="gd_codegen_", dir=str(get_work_tmp_root())))
    inc_dirs = [] if standalone else [TEMPLATES_DIR]
    try:
        cand_path = work_dir / f"{plan['kernel_name']}.cu"
        cand_path.write_text(source_text, encoding="utf-8")

        failures: list[str] = []
        notes: list[str] = []

        # 1 + 2. Run Hygiene and ptxas-matrix concurrently (independent read-only checks on cand_path).
        with ThreadPoolExecutor(max_workers=2) as _hp_pool:
            _hyg_fut = _hp_pool.submit(
                run_hygiene,
                [cand_path],
                audit_fn=audit_binary_and_sources,
                check_duplicates=True,
                check_dead_helpers=True,
                check_naming=True,
            )
            _ptx_fut = _hp_pool.submit(
                run_ptxas_matrix,
                cand_path,
                archs=[plan["sm"]],
                include_dirs=inc_dirs,
                max_regs=cand["max_regs"],
                block_threads=cand["threads"],
                use_fast_math=False,
            )
            hyg = _hyg_fut.result()
            ptx = _ptx_fut.result()

        hyg_passed = bool(hyg.get("passed"))
        if not hyg_passed:
            for v in (hyg.get("violations") or [])[:5]:
                if v.get("severity") == "HIGH":
                    failures.append(f"HYGIENE:{v['rule']}@{v['line']}: {v['snippet'][:120]}")

        ptx_passed = bool(ptx.get("passed"))
        ptx_row = (ptx.get("rows") or [{}])[0]
        if not ptx_passed:
            for fl in (ptx.get("failures") or [])[:4]:
                failures.append(f"PTXAS: {fl[:160]}")

        # 3 + 3b + 4 + 4b. Once ptxas passes, run cubin/audit/sass, all Faial jobs, and sync-check in parallel.
        aud_summary: dict[str, Any] = {}
        aud_passed = False
        aud_total_insts = 0
        aud_imad_total = 0
        cubin_path: Path | None = None
        sass_passed = True
        sass_methods_checked: list[str] | None = None
        faial_summary: dict[str, Any] = {}
        faial_passed = False
        sync_vs: list[str] = []
        sync_passed = True
        sync_summary: dict[str, Any] = {}

        _skip_faial_rungs = {"wgmma_fp8_ws", "wgmma_s8_tma", "tcgen05_utcimma", "tcgen05_utcomma_fp4"}
        _skip_sync_rungs = _skip_faial_rungs if ptx_passed else set()

        if not ptx_passed:
            notes.append("audit skipped because ptxas-matrix failed")
            notes.append("faial skipped because ptxas-matrix failed")
        else:
            op_name = plan["op"]
            run_faial_now = not (plan["op"] == "rung_isa" and str(plan.get("quant") or "") in _skip_faial_rungs)
            run_sync_now = not (plan["op"] == "rung_isa" and str(plan.get("quant") or "") in _skip_sync_rungs)

            faial_jobs: list[tuple[str | None, list[str]]] = []
            faial_targets: list[Path] = []
            if run_faial_now:
                is_two_stage = (
                    bool(plan.get("split_active"))
                    and not (op_name == "attn_decode" and plan.get("quant") == "bmma_1b_screen")
                ) or (op_name == "train_opt" and str(plan.get("quant") or "") == "grad_norm_clip")
                faial_jobs = _build_faial_jobs(plan, is_two_stage, cand)
                for j_idx, (k_flt, _) in enumerate(faial_jobs):
                    faial_targets.append(
                        _isolate_faial_tu(source_text, op_name, plan.get("quant"), is_two_stage, k_flt, work_dir, j_idx, cand_path)
                    )

            def _worker_audit_and_sass() -> tuple[Path | None, str | None, dict[str, Any] | None, list[str] | None, dict[str, Any] | None, str | None]:
                cp, cerr = _compile_cubin_for_audit(
                    cand_path,
                    arch=plan["sm"],
                    max_regs=cand["max_regs"],
                    include_dirs=inc_dirs,
                    work_dir=work_dir,
                )
                if cp is None:
                    return None, cerr, None, None, None, None
                aud_r = audit_binary_and_sources(cp, [cand_path])
                a_sum = dict(aud_r.get("summary") or {})
                a_ok = (
                    bool(aud_r.get("pure_int_gate_passed"))
                    and int(a_sum.get("imad_wide_hi_warning_count") or 0) == 0
                    and int(a_sum.get("smem_byte_wide_warning_count") or 0) == 0
                    and (not strict_mufu or int(a_sum.get("mufu_offload_warning_count") or 0) == 0)
                )
                sm_chk = _expected_sass_methods(plan) if a_ok else None
                if sm_chk is None:
                    return cp, None, aud_r, None, None, None
                try:
                    sv_r = verify_sass_binary(cp, sm_chk)
                    return cp, None, aud_r, sm_chk, sv_r, None
                except RuntimeError as exc:
                    return cp, None, aud_r, sm_chk, None, str(exc)

            _cold_moe = (op_name == "moe_gemm" and str(plan.get("quant") or "") == "cold_stream")
            _fai_inner_jobs = 2 if len(faial_jobs) > 1 else None

            def _worker_faial_one(j_idx: int) -> tuple[dict[str, Any], bool]:
                k_flt, fai_params = faial_jobs[j_idx]
                fai_target = faial_targets[j_idx]
                _streamk_s1 = (plan.get("split_k_mode") == "streamk" and k_flt is not None and not k_flt.endswith("_reduce"))
                if _cold_moe:
                    with ThreadPoolExecutor(max_workers=2) as _cm_pool:
                        f_drf = _cm_pool.submit(
                            run_faial, fai_target, mode="drf", block_dim=cand["threads"], arch=plan["sm"],
                            include_dirs=inc_dirs, kernel=k_flt, params=fai_params, strict_cost=True,
                        )
                        f_bc = _cm_pool.submit(
                            run_faial, fai_target, mode="bc", block_dim=cand["threads"], arch=plan["sm"],
                            include_dirs=inc_dirs, kernel=k_flt, params=fai_params, strict_cost=True,
                        )
                        fai_drf = f_drf.result()
                        fai_bc = f_bc.result()
                    return {
                        "passed": bool(fai_drf.get("passed")) and bool(fai_bc.get("passed")),
                        "drf": fai_drf.get("drf") or {},
                        "cost": {
                            "bc": (fai_bc.get("cost") or {}).get("bc") or {},
                            "ua": {"verdict": "SKIP_SPARSE_GATHER4"},
                        },
                        "cost_warning_count": int(fai_drf.get("cost_warning_count") or 0) + int(fai_bc.get("cost_warning_count") or 0),
                        "cost_warnings": list(fai_drf.get("cost_warnings") or []) + list(fai_bc.get("cost_warnings") or []),
                        "failures": list(fai_drf.get("failures") or []) + list(fai_bc.get("failures") or []),
                    }, True
                fai_grid = str(_resolve_streamk_faial_geom(plan, cand)[5]) if _streamk_s1 else None
                return run_faial(
                    fai_target,
                    mode="all",
                    block_dim=cand["threads"],
                    grid_dim=fai_grid,
                    arch=plan["sm"],
                    include_dirs=inc_dirs,
                    kernel=k_flt,
                    params=fai_params,
                    strict_cost=True,
                    jobs=_fai_inner_jobs,
                ), False

            n_stage_workers = min(8, 1 + len(faial_jobs) + (1 if run_sync_now else 0))
            with ThreadPoolExecutor(max_workers=max(1, n_stage_workers)) as _vp_pool:
                aud_fut = _vp_pool.submit(_worker_audit_and_sass)
                fai_futs = [_vp_pool.submit(_worker_faial_one, j_idx) for j_idx in range(len(faial_jobs))]
                sync_fut = (
                    _vp_pool.submit(
                        run_sync_check,
                        cand_path,
                        arch=plan["sm"],
                        include_dirs=inc_dirs,
                        strict_warp=True,
                        block_threads=cand["threads"],
                    )
                    if run_sync_now
                    else None
                )
                cubin_path, comp_err, aud, sass_methods_checked, sv_res, sv_err = aud_fut.result()
                fai_outputs = [f.result() for f in fai_futs]
                sc = sync_fut.result() if sync_fut is not None else None

            # Collect Step 3 (audit) + Step 3b (sass-verify) in deterministic order.
            if cubin_path is not None and aud is not None:
                aud_summary = dict(aud.get("summary") or {})
                aud_total_insts, aud_imad_total, _ = _extract_primary_sass_metrics(aud, plan["kernel_name"])
                aud_passed = bool(aud.get("pure_int_gate_passed"))
                if not aud_passed:
                    failures.append(
                        f"AUDIT_PURE_INT: spills={aud_summary.get('binary_spill_count')} "
                        f"fp_err={aud_summary.get('fp_materialization_error_count')} "
                        f"smem_fp={aud_summary.get('smem_fp_tile_error_count')}"
                    )
                if int(aud_summary.get("imad_wide_hi_warning_count") or 0) > 0:
                    imad_warns = list(aud.get("imad_wide_hi_warnings") or [])
                    max_imad_wh = max((int(w.get("imad_wide_hi_ops") or 0) for w in imad_warns), default=0)
                    # Philox-4x32-10 RNG mandates 10 rounds x 2 32x32->64 integer multiplies (<=20 ops).
                    if (
                        plan["op"] in ("spec_ctrl", "sample")
                        and "philox_4x32_10_u01" in source_text
                        and len(imad_warns) == 1
                        and max_imad_wh <= 22
                    ):
                        notes.append(f"audit_imad_wide_hi_philox_rng={max_imad_wh} (contract-mandated Philox-4x32-10)")
                    else:
                        aud_passed = False
                        failures.append(f"AUDIT_IMAD_WIDE_HI: count={aud_summary.get('imad_wide_hi_warning_count')}")
                if int(aud_summary.get("smem_byte_wide_warning_count") or 0) > 0:
                    aud_passed = False
                    failures.append(f"AUDIT_SMEM_BYTE_WIDE: count={aud_summary.get('smem_byte_wide_warning_count')}")
                n_mufu = int(aud_summary.get("mufu_offload_warning_count") or 0)
                if n_mufu > 0:
                    if strict_mufu:
                        aud_passed = False
                        failures.append(f"AUDIT_MUFU_OFFLOAD: count={n_mufu}")
                    else:
                        m_rows = aud.get("mufu_offload_warnings") or []
                        detail = "; ".join(
                            f"{r.get('symbol', '?')}:MUFU={r.get('mufu_ops', '?')}({','.join(f'{k}={v}' for k, v in (r.get('mufu_breakdown') or {}).items())}) F2I/I2F={r.get('scalar_f2i_i2f_ops', 0)}"
                            for r in m_rows[:3]
                        ) or f"count={n_mufu}"
                        notes.append(
                            f"audit_mufu_advisory={n_mufu} ({detail}; inspect via `gpu_diag.py audit --strict-int` for KB guidance)"
                        )
            else:
                failures.append(f"AUDIT_CUBIN_COMPILE_FAILED: {comp_err}")

            if sass_methods_checked is not None and cubin_path is not None:
                if sv_err is not None:
                    sass_passed = False
                    failures.append(f"SASS_VERIFY_ERR: {sv_err[:160]}")
                elif sv_res is not None:
                    sass_passed = bool(sv_res.get("passed"))
                    if not sass_passed:
                        for fl in (sv_res.get("failures") or [])[:4]:
                            failures.append(f"SASS_VERIFY: {fl[:160]}")

            # Collect Step 4 (Faial) in deterministic job order.
            if plan["op"] == "rung_isa" and str(plan.get("quant") or "") in _skip_faial_rungs:
                faial_passed = True
                faial_summary = {"passed": True, "drf": "SKIP_ARCH_PTX", "bc_verdict": "SKIP_ARCH_PTX", "ua_verdict": "SKIP_ARCH_PTX", "cost_warnings": []}
                notes.append(f"faial skipped on arch-specific PTX `{plan.get('quant')}` (verified via ptxas + audit + sass-verify)")
            else:
                faial_passed = True
                cost_warns_all: list[str] = []
                drf_vs: list[str] = []
                bc_vs: list[str] = []
                ua_vs: list[str] = []
                bc_max_v = 0
                bc_exact_nz = 0
                bc_approx_n = 0
                ua_max_v = 0
                ua_max_ratio = 0.0
                for (k_flt, _), (fai, was_cold_moe) in zip(faial_jobs, fai_outputs, strict=True):
                    if was_cold_moe:
                        notes.append("faial ua skipped on sparse 4-slot gather queue in cold_stream (drf+bc+audit+4/4 sanitize strictly verified)")
                    ok_j = bool(fai.get("passed")) and int(fai.get("cost_warning_count") or 0) == 0
                    faial_passed = faial_passed and ok_j
                    drf_v = str((fai.get("drf") or {}).get("verdict") or "UNKNOWN")
                    bc_d = (fai.get("cost") or {}).get("bc") or {}
                    ua_d = (fai.get("cost") or {}).get("ua") or {}
                    drf_vs.append(drf_v)
                    bc_vs.append(str(bc_d.get("verdict") or "UNKNOWN"))
                    ua_vs.append(str(ua_d.get("verdict") or "UNKNOWN"))
                    b_num = bc_d.get("max_numeric_cost")
                    if isinstance(b_num, (int, float)):
                        bc_max_v = max(bc_max_v, int(b_num))
                    elif bc_d.get("verdict") != "PASS":
                        bc_max_v = -1
                    bc_exact_nz += int(bc_d.get("exact_nonzero_count") or 0)
                    bc_approx_n += int(bc_d.get("approx_only_count") or 0)
                    u_num = ua_d.get("max_numeric_cost")
                    if isinstance(u_num, (int, float)):
                        ua_max_v = max(ua_max_v, int(u_num))
                    for ukc in (ua_d.get("kernels") or []):
                        if isinstance(ukc, dict):
                            for rkey in ("max_access_overfetch_ratio", "overfetch_ratio"):
                                rv = ukc.get(rkey)
                                if isinstance(rv, (int, float)):
                                    ua_max_ratio = max(ua_max_ratio, float(rv))
                    if isinstance(fai.get("sync"), dict) and fai["sync"].get("verdict"):
                        sync_vs.append(str(fai["sync"]["verdict"]))
                    cost_warns_all.extend(list(fai.get("cost_warnings") or []))
                    if not ok_j:
                        pfx = f"[{k_flt}] " if k_flt else ""
                        for fl in (fai.get("failures") or [])[:4]:
                            failures.append(f"FAIAL: {pfx}{fl[:160]}")
                        for cw in (fai.get("cost_warnings") or [])[:4]:
                            failures.append(f"FAIAL_COST: {pfx}{cw[:160]}")
                faial_summary = {
                    "passed": faial_passed,
                    "drf": "PASS" if all(v == "PASS" for v in drf_vs) else "/".join(drf_vs),
                    "sync": ("PASS" if all(v == "PASS" for v in sync_vs) else "/".join(sync_vs)) if sync_vs else None,
                    "bc_verdict": "PASS" if all(v == "PASS" for v in bc_vs) else "/".join(bc_vs),
                    "bc_max": (None if bc_max_v < 0 else bc_max_v),
                    "bc_exact_nonzero": bc_exact_nz,
                    "bc_approx_only": bc_approx_n,
                    "ua_verdict": "PASS" if all(v == "PASS" for v in ua_vs) else "/".join(ua_vs),
                    "ua_max": ua_max_v,
                    "ua_max_overfetch_ratio": round(ua_max_ratio, 2),
                    "cost_warnings": cost_warns_all,
                }

            # Collect Step 4b (sync-check) + optional faial-sync fallback.
            if sc is not None:
                if sc.get("tool_missing"):
                    sync_summary["skipped"] = "clang_missing"
                    notes.append("sync-check skipped: clang not installed")
                elif sc.get("compile_error"):
                    sync_summary["compile_error"] = str(sc["compile_error"])[:120]
                    notes.append(f"sync-check compile note: {str(sc['compile_error'])[:120]}")
                else:
                    sync_passed = bool(sc.get("passed"))
                    sync_summary = {
                        "passed": sync_passed,
                        "cta_div": int(sc.get("cta_barrier_divergence_count") or 0),
                        "warp_warn": int(sc.get("warp_collective_warning_count") or 0),
                    }
                    if not sync_passed:
                        for sf in (sc.get("findings") or [])[:4]:
                            if sf.get("severity") == "HIGH":
                                failures.append(f"SYNC_CHECK:{sf['rule']}: {str(sf.get('message') or '')[:140]}")
                need_faial_sync = (not sync_vs) and (
                    bool(_NAMED_BAR_SOURCE_RE.search(source_text))
                    or (
                        (bool(sc.get("tool_missing")) or bool(sc.get("compile_error")))
                        and bool(_CTA_BARRIER_SOURCE_RE.search(source_text))
                    )
                )
                if need_faial_sync:
                    fs = run_faial(cand_path, mode="sync", block_dim=cand["threads"], arch=plan["sm"], include_dirs=inc_dirs)
                    sync_summary["faial_sync"] = (fs.get("sync") or {}).get("verdict")
                    if not fs.get("passed"):
                        sync_passed = False
                        for fl in (fs.get("failures") or [])[:4]:
                            failures.append(f"FAIAL_SYNC: {fl[:160]}")
                elif sync_vs:
                    sync_summary["faial_sync"] = faial_summary.get("sync")
                if sc.get("compile_error") and sync_summary.get("faial_sync") != "PASS":
                    sync_passed = False
                    failures.append(f"SYNC_CHECK_COMPILE_ERROR: {str(sc['compile_error'])[:140]}")
                if "passed" not in sync_summary:
                    if sync_summary.get("faial_sync") == "PASS":
                        sync_summary["passed"] = True
                    elif not sync_passed:
                        sync_summary["passed"] = False
                    else:
                        sync_summary["passed"] = None

        passed = hyg_passed and ptx_passed and aud_passed and sass_passed and faial_passed and sync_passed and len(failures) == 0
        return {
            "candidate": cand["name"],
            "policy": cand,
            "passed": passed,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "hygiene": {
                "passed": hyg_passed,
                "dead_helpers": int((hyg.get("dead_helpers_report") or {}).get("dead_count") or 0),
                "clones": int((hyg.get("duplicates") or {}).get("clones") or 0),
                "naming_recommendations": int((hyg.get("naming_recommendations") or {}).get("count") or 0),
            },
            "ptxas": {
                "passed": ptx_passed,
                "regs": ptx_row.get("regs"),
                "stack_bytes": ptx_row.get("stack_bytes"),
                "spill_stores": ptx_row.get("spill_stores"),
                "spill_loads": ptx_row.get("spill_loads"),
                "static_smem_bytes": ptx_row.get("static_smem_bytes"),
                "ctas_per_sm": ptx_row.get("ctas_per_sm"),
                "occupancy_pct": ptx_row.get("occupancy_pct"),
                "occ_cliff": ptx_row.get("occ_cliff"),
                "occ_warnings": list(ptx_row.get("occ_warnings") or []),
                "sass_inst_count": ptx_row.get("sass_inst_count"),
            },
            "audit": {
                "passed": aud_passed,
                "pure_int_gate_passed": bool(aud_summary) and aud_passed,
                "imad_wide_hi": int(aud_summary.get("imad_wide_hi_warning_count") or 0),
                "mufu_offload": int(aud_summary.get("mufu_offload_warning_count") or 0),
                "smem_byte_wide": int(aud_summary.get("smem_byte_wide_warning_count") or 0),
                "total_insts": aud_total_insts,
                "imad_total": aud_imad_total,
            },
            "faial": faial_summary,
            "sync_check": sync_summary,
            "notes": notes,
            "failures": failures,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
