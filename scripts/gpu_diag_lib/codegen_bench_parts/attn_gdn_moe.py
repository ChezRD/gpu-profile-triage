from __future__ import annotations

from typing import Any

from .attn_verify_prefill import _bench_attn_prefill_bidir, _bench_attn_retrieve_2stage, _bench_attn_verify_parity
from .common import load_bench_tmpl


def _bench_attn_gdn_moe(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import ATTN_MLA_SWA_MODES, ATTN_PREFILL_BIDIR_MODES, ATTN_VERIFY_PARITY_MAP

    op = str(plan["op"])
    q = str(plan["quant"])
    th = int(cand["threads"])
    w_cta = th // 32
    if op == "attn_prefill":
        if q == "dp4a_flash_prefill":
            from .dp4a_legacy import _bench_dp4a_flash_prefill

            return _bench_dp4a_flash_prefill(plan, cand, kname)
        if q in ATTN_PREFILL_BIDIR_MODES:
            return _bench_attn_prefill_bidir(plan, cand, kname)
        mode_id = {"flash_i8": 0, "swa_i8": 1, "mla_i8": 2, "flash_s4": 3}[q]
        q_cta = w_cta * 4
        if mode_id == 3:
            return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_prefill_core", P0=q_cta-1, P1=q_cta, P2=th, P3=kname)
        if str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
            hd_i8 = int(cand.get("head_dim") or plan.get("head_dim") or 128)
            return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_prefill_i8", P0=q_cta-1, P1=q_cta, P2=th, P3=kname, P4=mode_id, P5=q, P6=hd_i8)
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_prefill_variant", P0=q_cta-1, P1=q_cta, P2=th, P3=kname, P4=mode_id, P5=q)
    if op == "attn_verify":
        if q in ATTN_MLA_SWA_MODES:
            from .attn_mla_swa import _bench_attn_mla_swa

            return _bench_attn_mla_swa(plan, cand, kname)
        if q == "retrieve_2stage":
            return _bench_attn_retrieve_2stage(plan, cand, kname)
        if q in ATTN_VERIFY_PARITY_MAP:
            return _bench_attn_verify_parity(plan, cand, kname)
        v_mode = {"q8_verify": 0, "k5v5_verify": 1, "k5v4_verify": 2, "k4v4_verify": 3, "bmma_prefilter": 4}[q]
        split_active = bool(plan.get("split_active"))
        launch_blk = (
            rf'''    int n_sp = 4;
    float *dPo, *dPm, *dPl;
    CG_CK(cudaMalloc(&dPo, (size_t)n_sp * T * Hq * D * 4));
    CG_CK(cudaMalloc(&dPm, (size_t)n_sp * T * Hq * 4));
    CG_CK(cudaMalloc(&dPl, (size_t)n_sp * T * Hq * 4));
    int tok_per_sp = (S + n_sp - 1) / n_sp;
    {kname}<<<dim3((Hq+{w_cta-1})/{w_cta},T,n_sp),dim3({th})>>>(dQ,dKh,dKl,dKs,dVh,dVl,dVs,dTm,dPo,dPm,dPl,T,Hq,Hkv,S,D,n_sp,tok_per_sp,inv_s);
    CG_CK(cudaGetLastError());
    {kname}_reduce<<<dim3((Hq+{w_cta-1})/{w_cta},T),dim3({th})>>>(dPo,dPm,dPl,dO,T,Hq,D,n_sp);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());
    cudaFree(dPo);cudaFree(dPm);cudaFree(dPl);'''
            if split_active
            else rf'''    {kname}<<<dim3((Hq+{w_cta-1})/{w_cta},T),dim3({th})>>>(dQ,dKh,dKl,dKs,dVh,dVl,dVs,dTm,dO,T,Hq,Hkv,S,D,inv_s);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());'''
        )
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_verify_bmma", P0=v_mode, P1=launch_blk, P2=q)
    if op == "gdn_ssm":
        if q == "mamba2_ssd_chunk_scan":
            return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_verify_core", P0=kname, P1=w_cta-1, P2=w_cta, P3=th, P4=kname, P5=th)
        if q in ("wy_chunk", "wy_chunk_ozaki2"):
            tol_wy = "5e-4" if q == "wy_chunk_ozaki2" else "1e-5"
            return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_gdn_wy", P0=kname, P1=th, P2=tol_wy, P3=q)
        if q == "deferred_rollback":
            dk_grp = int(cand.get("dk_group") or 1)
            rb_d = int(plan.get("head_dim") or 32)
            rb_gy = f"((D*{dk_grp}+{th-1})/{th})" if dk_grp > 1 else f"((D+{th-1})/{th})"
            return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_gdn_rollback", P0=rb_d, P1=kname, P2=rb_gy, P3=th)
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_mamba2_ssd", P0=kname, P1=th-1, P2=th, P3=th)
    if op == "moe_gemm" and q == "moe_vram_ring_stream":
        from .autonomous_ring import _bench_moe_vram_ring_stream

        return _bench_moe_vram_ring_stream(plan, cand, kname)
    if op == "moe_gemm" and q == "router_plan_last_cta":
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_moe_plan", P0=kname, P1=th, P2=kname, P3=th)
    if op == "moe_gemm" and q == "bucket_slots":
        launch = f"{kname}<<<1, {th}>>>((const int32_t*)d_i32_a, d_i32_b, d_i32_c, 16, 4);"
        return load_bench_tmpl("bench_pareto_r9.cu.tmpl", "pareto_r9_runtime_bench", LAUNCH_STMT=launch, MODE_TAG=f"moe_gemm/{q}")
    if op == "moe_gemm" and q == "gather_basis_quant":
        launch = f"{kname}<<<4, {th}>>>((const uint8_t*)d_a, (const float*)d_f1, (const int32_t*)d_i32_a, (const int32_t*)d_i32_b, (const int32_t*)d_i32_c, (uint32_t*)d_b, d_f2, d_i32_d, 0, 16, 256, 0, 0);"
        return load_bench_tmpl("bench_pareto_r9.cu.tmpl", "pareto_r9_runtime_bench", LAUNCH_STMT=launch, MODE_TAG=f"moe_gemm/{q}")
    if op == "moe_gemm" and q == "scatter_weighted":
        launch = f"{kname}<<<4, {th}>>>((const uint8_t*)d_a, (const uint16_t*)d_u16_a, (const int32_t*)d_i32_b, (const int32_t*)d_i32_c, (const float*)d_f1, (uint8_t*)d_b, d_u16_b, 0, 16, 256, 1);"
        return load_bench_tmpl("bench_pareto_r9.cu.tmpl", "pareto_r9_runtime_bench", LAUNCH_STMT=launch, MODE_TAG=f"moe_gemm/{q}")
    if op == "moe_gemm" and q in ("resident_grouped", "cold_stream"):
        ring_chk = (
            load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_moe_tail").rstrip("\n")
            if q == "cold_stream"
            else ""
        )
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "attn_gdn_moe_moe_gemm", P0=kname, P1="(N+63)/64" if int(cand.get("use_imma") or 0) else f"(N+{w_cta-1})/{w_cta}", P2=th, P3=ring_chk, P4=q)
    raise ValueError(f"Unsupported attn/gdn/moe op/quant `{op}/{q}` for bench harness")
