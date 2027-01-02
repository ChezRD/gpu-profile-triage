from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_norm_quant_epi(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    ep = str(plan.get("epilogue") or "rmsnorm_quant")
    th = int(cand["threads"])
    m_def = int(plan.get("m_dim") or 8)
    d_def = int(plan.get("k_dim") or 256)
    if ep == "kronecker_fwht_quant":
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_epi_rhad256", P0=kname, P1=th)
    if ep == "flatquant_kron_quant":
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_epi_flatquant_kron", P0=kname, P1=th)
    eid = {"rmsnorm_quant": 0, "rmsnorm_fwht_quant": 1, "swiglu_quant": 2, "silu_quant": 3}[ep]
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_epi_rowstats", P0=eid, P1=m_def, P2=d_def, P3=kname, P4=th, P5=ep)


def _bench_norm_quant(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    ep = str(plan["epilogue"])
    if ep == "qknorm_rope_q_quant":
        hd = int(cand.get("head_dim") or plan.get("k_dim") or 128)
        m_def = int(plan.get("m_dim") or 4)
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_d]
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_q_quant", P0=m_def, P1=hd, P2=io_id, P3=kname, P4=int(cand["threads"]))
    if ep == "qknorm_rope_kvstore" and plan.get("quant") is not None:
        from ..codegen_policy_parts.constants import ATTN_KV_SPECS
        q_kv = str(plan["quant"])
        kb_raw, vb_raw = ATTN_KV_SPECS[q_kv][0], ATTN_KV_SPECS[q_kv][1]
        kb = 4 if kb_raw == "4_peel" else int(kb_raw)
        vb = 4 if vb_raw == "4_peel" else int(vb_raw)
        sf = str(plan.get("scale_fmt") or "ue8m7")
        sf_id = {"ue8m7": 0, "ue5m3": 1, "f16": 2, "e8m0": 3}[sf]
        use_p4k = 1 if str(plan.get("kv_pack") or "planar") == "paged_4k" else 0
        ptok = int(cand.get("page_tokens") or 32)
        hd = int(cand.get("head_dim") or plan.get("k_dim") or 128)
        m_def = int(plan.get("m_dim") or 8)
        def _axis_tol(bits: int) -> float:
            # Asymmetric two's-complement max error 1 / 2^(bits-1) plus scale rounding slack.
            base = 0.54 if bits <= 2 else (0.30 if bits == 3 else (0.16 if bits == 4 else (0.09 if bits == 5 else 0.03)))
            if sf == "e8m0":
                return max(base, 0.25)
            if sf == "ue5m3":
                return max(base, 0.14)
            return base
        tol_k = _axis_tol(kb)
        tol_v = _axis_tol(vb)
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_d]
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_fwht", P0=m_def, P1=hd, P2=ptok, P3=kb, P4=vb, P5=sf_id, P6=use_p4k, P7=kname, P8=int(cand["threads"]), P9=tol_k, P10=tol_v, P11=q_kv, P12=sf, P13=io_id)
    if ep == "k5v5_post_rope_reloc":
        sf = str(plan.get("scale_fmt") or "ue8m7")
        sf_id = {"ue8m7": 0, "ue5m3": 1, "f16": 2, "e8m0": 3}[sf]
        use_p4k = 1 if str(plan.get("kv_pack") or "planar") == "paged_4k" else 0
        ptok = int(cand.get("page_tokens") or 32)
        hd = int(cand.get("head_dim") or plan.get("k_dim") or 128)
        m_def = int(plan.get("m_dim") or 8)
        tol = 0.25 if sf == "e8m0" else (0.14 if sf == "ue5m3" else 0.10)
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_fwht_s4", P0=m_def, P1=hd, P2=ptok, P3=sf_id, P4=use_p4k, P5=kname, P6=int(cand["threads"]), P7=tol, P8=sf)
    if ep == "qknorm_rope_kvstore":
        d_def = int(plan.get("k_dim") or 128)
        m_def = int(plan.get("m_dim") or 16)
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_kronecker_fwht", P0=m_def, P1=d_def, P2=kname, P3=int(cand['threads']))
    if ep == "conv1d_silu_quant":
        d_def = int(plan.get("k_dim") or 128)
        m_def = int(plan.get("m_dim") or 8)
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_qknorm_rope_kv", P0=m_def, P1=d_def, P2=kname, P3=int(cand['threads']))
    if ep == "layernorm_quant":
        from .embed_sample_spec import _bench_layernorm_quant

        return _bench_layernorm_quant(plan, cand, kname)
    if ep == "ue8m7_to_row_i8":
        d_def = int(plan.get("k_dim") or 256)
        m_def = int(plan.get("m_dim") or 16)
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "ue8m7_to_row_i8", P0=m_def, P1=d_def, P2=kname, P3=int(cand["threads"]))
    if ep == "residual_bias_cast":
        from .embed_sample_spec import _bench_residual_bias_cast

        return _bench_residual_bias_cast(plan, cand, kname)
    if ep == "rhad256_quant":
        th = int(cand["threads"])
        warps = max(1, th // 32)
        m_def = int(plan.get("m_dim") or 16)
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_k5v5_reloc", P0=m_def, P1=warps, P2=warps, P3=kname, P4=th)
    if ep == "rowstats_regcache":
        th = int(cand["threads"])
        warps = max(1, th // 32)
        m_def = int(plan.get("m_dim") or 16)
        c_def = min(512, int(plan.get("k_dim") or 512))
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_conv1d_silu", P0=m_def, P1=c_def, P2=warps, P3=warps, P4=kname, P5=th)
    if ep in ("rmsnorm_quant_fp8", "rmsnorm_quant_fp4"):
        m_def = int(plan.get("m_dim") or 8)
        d_def = int(plan.get("k_dim") or 256)
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_d]
        is_fp4 = 1 if ep == "rmsnorm_quant_fp4" else 0
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_fp", P0=m_def, P1=d_def, P2=io_id, P3=kname, P4=int(cand["threads"]), P5=is_fp4)
    if ep in ("rmsnorm_quant", "rmsnorm_fwht_quant", "swiglu_quant", "silu_quant", "kronecker_fwht_quant", "flatquant_kron_quant"):
        return _bench_norm_quant_epi(plan, cand, kname)
    if ep not in ("fwht128_quant", "fwht128_quant_s4"):
        raise ValueError(f"Unsupported norm_quant epilogue `{ep}` for bench harness")
    is_s4 = ep == "fwht128_quant_s4"
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_dtype]
    threads = int(cand["threads"])
    m_def = int(plan.get("m_dim") or 2048)
    d_def = int(plan.get("k_dim") or 4096)
    if is_s4:
        if io_dtype == "fp32":
            call_s = f"{kname}<<<M, {threads}>>>(dXf, dYq, dYsc, M, D);"
        elif io_dtype == "i16_ue8m7":
            call_s = f"{kname}<<<M, {threads}>>>(dXi16, dXsc, dYq, dYsc, M, D);"
        else:
            call_s = f"{kname}<<<M, {threads}>>>(dXi8, dXsc, dYq, dYsc, M, D);"
    elif io_dtype == "fp32":
        call_s = f"{kname}<<<M, {threads}>>>(dXf, dYq, dYsc, dYsum, M, D);"
    elif io_dtype == "i16_ue8m7":
        call_s = f"{kname}<<<M, {threads}>>>(dXi16, dXsc, dYq, dYsc, dYsum, M, D);"
    else:
        call_s = f"{kname}<<<M, {threads}>>>(dXi8, dXsc, dYq, dYsc, dYsum, M, D);"
    s4_flag = 1 if is_s4 else 0
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "norm_quant_core", P0=m_def, P1=d_def, P2=io_id, P3=s4_flag, P4=call_s, P5=io_dtype, P6=call_s, P7=kname, P8=io_dtype)


def _bench_moe_route(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    ep = str(plan.get("epilogue") or "topk_softmax")
    th = int(cand["threads"])
    w_cta = th // 32
    top_k = int(cand.get("top_k") or 2)
    if ep == "route_dedup_ballot":
        return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "moe_route_topk", P0=kname, P1=th)
    is_sm = 1 if ep == "topk_softmax" else 0
    return load_bench_tmpl("bench_gdn_moe.cu.tmpl", "moe_route_dedup", P0=top_k, P1=is_sm, P2=kname, P3=w_cta - 1, P4=w_cta, P5=th, P6=ep)


def _bench_graph_sublayer(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan.get("quant") or "cuda_graph_while")
    th = int(cand["threads"])
    if q == "ring_poll_ctrl":
        from .autonomous_ring import _bench_ring_poll_ctrl

        return _bench_ring_poll_ctrl(plan, cand, kname)
    if q == "ring_commit_ctrl":
        from .autonomous_ring import _bench_ring_commit_ctrl

        return _bench_ring_commit_ctrl(plan, cand, kname)
    if q == "cuda_graph_while":
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "graph_while_ctrl", P0=kname, P1=th, P2=kname, P3=th)
    if q == "gate_up_act_i8out":
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", "graph_gate_up_act", P0=kname, P1=th)
    if q == "down_resadd_norm":
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        tmpl_k = "graph_down_resadd_norm_i8" if io_d == "i8_ue8m7" else "graph_down_resadd_norm"
        return load_bench_tmpl("bench_norm_epi.cu.tmpl", tmpl_k, P0=kname, P1=th)
    r9_launches = {
        "svd_residual_vx": f"{kname}<<<1, {th}>>>((const int8_t*)d_a, (const void*)d_f1, (const int8_t*)d_b, (const float*)d_f2, (int8_t*)d_c, d_f3, 4, 16, 256, 0);",
        "svd_residual_uz_add": f"{kname}<<<1, {th}>>>((const int8_t*)d_a, (const float*)d_f1, (const int8_t*)d_b, (const float*)d_f2, (int8_t*)d_c, d_u16_a, 4, 128, 16, 1.0f);",
        "bmf_bitpack_x": f"{kname}<<<1, {th}>>>((const uint32_t*)d_a, (uint32_t*)d_b, 4, 256, 8);",
        "bmf_bmma_gemm": f"{kname}<<<dim3(1, 1), {th}>>>((const uint32_t*)d_a, (const uint32_t*)d_b, (const uint32_t*)d_c, d_i32_d, 4, 128, 256, 8, 16, 16);",
        "bmf_epi_ue8m7": f"{kname}<<<dim3(1, 4), {th}>>>((const int32_t*)d_i32_a, (const float*)d_f1, (const float*)d_f2, (int8_t*)d_b, d_u16_a, 4, 128, 16);",
        "req_rt_dequant_tile": f"{kname}<<<1, {th}>>>((const void*)d_f1, d_f2, 0, 16, 256, 1u, (const void*)d_f3, (const void*)d_u16_a, 0u, 16);",
        "req_rt_basis_xform": f"{kname}<<<1, {th}>>>(d_f1, 0, 16, 256, 0u, 1u);",
        "req_rt_svd_sketch_slab": f"{kname}<<<1, {th}>>>((const void*)d_f1, d_f2, 0, 16, 256, 16, 1u, (const void*)d_f3, (const void*)d_u16_a, 16);",
        "req_rt_svd_finalize_v": f"{kname}<<<1, {th}>>>(d_f1, (int8_t*)d_a, d_f2, 256, 16);",
        "req_rt_svd_subtract_slab": f"{kname}<<<1, {th}>>>(d_f1, (int8_t*)d_a, d_f2, (const int8_t*)d_b, (const float*)d_f3, 0, 16, 256, 16);",
        "req_rt_block_ldlq": f"{kname}<<<1, {th}>>>(d_f1, (const float*)d_f2, (const float*)d_f3, (const float*)nullptr, 0, 16, 256, 0.25f, 0.0f, 0.01f, 0u);",
        "req_rt_quant_encode": f"{kname}<<<1, {th}>>>((const float*)d_f1, d_a, 0, 16, 256, 20u, 0u, 0.25f, 0.0f, 0.01f, d_f2, d_f3, d_b, 16);",
        "req_rt_trellis_dp": f"{kname}<<<1, {th}>>>((const float*)d_f1, d_a, 0, 16, 256, 36u, 0u, 0.25f, 0.0f, 0.01f, d_f2, d_f3, d_b, 16);",
        "req_rt_repack": f"{kname}<<<1, {th}>>>((const void*)d_a, d_b, d_c, 0, 16, 256, 20u, 20u, 0u, 0.0f, 0.0f, 0.0f, (const void*)d_f1, d_f2, (const void*)d_u16_a, d_u16_b, 0u, 0u, 16);",
        "req_rt_stats_pass1_amax": f"{kname}<<<1, {th}>>>((const void*)d_f1, d_f2, 0, 16, 256, 0, 1u, (const void*)d_f3, (const void*)d_u16_a, 16);",
        "req_rt_finalize_stats": f"{kname}<<<1, {th}>>>((const float*)d_f1, d_f2, 16, 256);",
        "req_rt_stats_slab": f"{kname}<<<1, {th}>>>((const void*)d_f1, (const void*)d_a, d_f2, 0, 16, 256, 20u, 1u, (const void*)d_f3, (const void*)d_u16_a, (const void*)d_f3, (const void*)d_u16_b, 16);",
    }
    if q in r9_launches:
        return load_bench_tmpl("bench_pareto_r9.cu.tmpl", "pareto_r9_runtime_bench", LAUNCH_STMT=r9_launches[q], MODE_TAG=f"sublayer_l2/{q}")
    raise ValueError(f"Unsupported sublayer_l2 quant `{q}` for bench harness")
