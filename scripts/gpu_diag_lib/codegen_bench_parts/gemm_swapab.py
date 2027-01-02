from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_swapab_epilogue(plan: dict[str, Any], cand: dict[str, Any], kname: str, *, is_s4: bool) -> str:
    oe = str(plan.get("out_epilogue") or "sqrelu_i8out")
    act_id = {"sqrelu_i8out": 1, "gelu_i8out": 2, "i8_o8": 3, "argmax_partial": 4}[oe]
    bm, bn, th = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
    s4_flag = 1 if is_s4 else 0
    if is_s4:
        launch_s = (
            f"{kname}<<<grid, {th}>>>(dX, dW, nullptr, dSa, dSb, dPv, dPi, mix_scale, M, N, K);"
            if act_id == 4
            else f"{kname}<<<grid, {th}>>>(dX, dW, nullptr, dSa, dSb, dOq, dOs, mix_scale, M, N, K);"
        )
    else:
        launch_s = (
            "CG_CK(cudaMalloc(&dXs, M * 4)); CG_CK(cudaMemcpy(dXs, hXs.data(), M * 4, cudaMemcpyHostToDevice)); "
            + (
                f"{kname}<<<grid, {th}>>>(dX, dW, nullptr, nullptr, dSa, dXs, dSb, dPv, dPi, mix_scale, M, N, K);"
                if act_id == 4
                else f"{kname}<<<grid, {th}>>>(dX, dW, nullptr, nullptr, dSa, dXs, dSb, dOq, dOs, mix_scale, M, N, K);"
            )
        )
    return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_swapab_epi", P0=s4_flag, P1=act_id, P2=bn, P3=bn, P4=bm, P5=bm, P6=launch_s, P7=bn, P8=bn, P9=plan['op'], P10=oe)


def _bench_imma_swapab(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    oe = str(plan.get("out_epilogue") or "plain")
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    bm, bn, threads = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
    m_def = int(plan.get("m_dim") or 2048)
    n_def = int(plan.get("n_dim") or 4096)
    k_def = int(plan.get("k_dim") or 4096)

    q_id_map = {
        "int8": 0, "int8_g64": 1, "int4_g128": 2, "lut16": 3, "vq2d_dup8": 4,
        "sym64_12b": 5, "sym64_16b": 6, "mxfp4_s3": 7, "trellis_2b": 8,
        "trellis_4b": 9, "trellis_8b_pair": 10, "q4_0": 11, "q8_0p": 12,
    }
    io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_dtype]
    qid = q_id_map[quant]
    if oe in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial"):
        return _bench_swapab_epilogue(plan, cand, kname, is_s4=False)
    has_fwht = 1 if oe == "fwht128_out" else 0
    has_res = 1 if oe in ("fwht128_out", "resadd") else 0
    split_active = 1 if plan.get("split_active") else 0
    streamk_active = 1 if plan.get("split_k_mode") == "streamk" else 0
    part_dtype = str(plan.get("part_dtype") or "fp32") if (split_active and not streamk_active) else "fp32"
    part_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[part_dtype]
    use_dm_ptr = 1 if plan.get("d_m_ptr") else 0
    wp_sk = plan.get("wave_plan") or {}
    sk_slots_def = int(wp_sk.get("wave_slots") or 68)
    sk_mdiv_def = int(wp_sk.get("streamk_merge_divisor") or 2)
    sk_align_def = max(1, int(wp_sk.get("k_align") or int(cand["bk"])) // max(1, int(cand["bk"])))
    s_def = max(1, int(wp_sk.get("n_splits") or 2)) if split_active else 1
    dm_call = ", dMPtr" if use_dm_ptr else ""
    warps_cta = max(1, threads // 32)
    if streamk_active:
        launch_call = (
            f"{kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, dC, dPart, M, N, K, sk_steady, sk_maxp); "
            f"if (sk_rem > 0) {kname}_reduce<<<grid_r, block, 0, st>>>(dPart, dC, M, N, K, sk_steady, sk_maxp, sk_ctas);"
        )
        launch_call0 = (
            f"{kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, dC, dPart, M, N, K, sk_steady, sk_maxp); "
            f"if (sk_rem > 0) {kname}_reduce<<<grid_r, block>>>(dPart, dC, M, N, K, sk_steady, sk_maxp, sk_ctas);"
        )
    elif split_active:
        if io_dtype == "fp32":
            red_args = "HAS_RES ? dRes : nullptr, dC"
        elif io_dtype == "i16_ue8m7":
            red_args = "HAS_RES ? dResI16 : nullptr, HAS_RES ? dResSc : nullptr, dOutI16, dOutSc"
        else:
            red_args = "HAS_RES ? dResI8 : nullptr, HAS_RES ? dResSc : nullptr, dOutI8, dOutSc"
        part_call_args = "dPart, dPartSc" if part_id > 0 else "dPart"
        launch_call = (
            f"{kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, {part_call_args}, mix_scale, M, N, K, n_splits{dm_call}); "
            f"{kname}_reduce<<<grid_r, block, 0, st>>>({part_call_args}, {red_args}, mix_scale, M, N, n_splits{dm_call});"
        )
        launch_call0 = (
            f"{kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, {part_call_args}, mix_scale, M, N, K, n_splits{dm_call}); "
            f"{kname}_reduce<<<grid_r, block>>>({part_call_args}, {red_args}, mix_scale, M, N, n_splits{dm_call});"
        )
    elif io_dtype == "fp32":
        launch_call = f"{kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, HAS_RES ? dRes : nullptr, dC, mix_scale, M, N, K{dm_call});"
        launch_call0 = f"{kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, HAS_RES ? dRes : nullptr, dC, mix_scale, M, N, K{dm_call});"
    elif io_dtype == "i16_ue8m7":
        launch_call = f"{kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, HAS_RES ? dResI16 : nullptr, HAS_RES ? dResSc : nullptr, dOutI16, dOutSc, mix_scale, M, N, K{dm_call});"
        launch_call0 = f"{kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, HAS_RES ? dResI16 : nullptr, HAS_RES ? dResSc : nullptr, dOutI16, dOutSc, mix_scale, M, N, K{dm_call});"
    else:
        launch_call = f"{kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, HAS_RES ? dResI8 : nullptr, HAS_RES ? dResSc : nullptr, dOutI8, dOutSc, mix_scale, M, N, K{dm_call});"
        launch_call0 = f"{kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, HAS_RES ? dResI8 : nullptr, HAS_RES ? dResSc : nullptr, dOutI8, dOutSc, mix_scale, M, N, K{dm_call});"
    rel_tol = "2.5e-2" if part_id == 2 else ("1.5e-2" if io_dtype == "i8_ue8m7" else ("2e-3" if part_id == 1 else "1e-3"))
    return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_swapab", P0=m_def, P1=n_def, P2=k_def, P3=s_def, P4=qid, P5=io_id, P6=has_fwht, P7=has_res, P8=split_active, P9=streamk_active, P10=sk_slots_def, P11=sk_mdiv_def, P12=sk_align_def, P13=use_dm_ptr, P14="uint2* dPart = nullptr; uint16_t* dPartSc = nullptr;" if part_id == 1 else ("uint32_t* dPart = nullptr; uint16_t* dPartSc = nullptr;" if part_id == 2 else "float* dPart = nullptr;"), P15=bm, P16=bm, P17=bn, P18=bn, P19=bm, P20=bn, P21=f"CG_CK(cudaMalloc(&dPart, static_cast<size_t>(n_splits) * static_cast<size_t>(M) * static_cast<size_t>(N) * {2 if part_id == 1 else 1})); CG_CK(cudaMalloc(&dPartSc, static_cast<size_t>(n_splits) * static_cast<size_t>(M) * static_cast<size_t>(n_grp) * sizeof(uint16_t)));" if part_id > 0 else "CG_CK(cudaMalloc(&dPart, static_cast<size_t>(n_splits) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float)));", P22=bn, P23=bn, P24=bm, P25=bm, P26=warps_cta, P27=warps_cta, P28=threads, P29=launch_call0, P30=launch_call0, P31=rel_tol, P32=io_dtype, P33=launch_call, P34=kname, P35=io_dtype)


def _bench_imma_tiled(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    bm, bn, threads = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
    m_def = max(bm, int(plan.get("m_dim") or bm))
    n_def = max(bn, int(plan.get("n_dim") or bn))
    k_def = max(int(cand.get("bk") or 64), int(plan.get("k_dim") or 128))
    qid = {"int8": 0, "q8_0p": 1, "q4_0": 2, "mxfp4": 3}[quant]
    return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_tiled", P0=qid, P1=m_def, P2=n_def, P3=k_def, P4=kname, P5=bn - 1, P6=bn, P7=bm - 1, P8=bm, P9=threads, P10=quant)
