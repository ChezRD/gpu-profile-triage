"""Kernel wrapper emitters for GEMM/IMMA engines (imma_s4, modern NVFP4/FP8, GGUF IMMA, SwapAB, classic IMMA)."""
from __future__ import annotations

from typing import Any

from ..codegen_policy import _SCALE_WORD_K, EXL3_FITQ2_VDICT_QUANTS
from .constants import _swapab_w_type, load_runtime_tmpl_sections, pascal_suffix, subst_tmpl

_T = load_runtime_tmpl_sections("wrappers_gemm.cu.tmpl")
_T_OPS = load_runtime_tmpl_sections("wrappers_ops.cu.tmpl")

def render_gemm_wrapper(
    op: str,
    sm_num: int,
    quant: str | None,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
    *,
    pinfo: dict[str, Any],
    io_dtype: str,
    anti_licm: bool,
    split_active: bool,
    dm_param: str,
    dm_arg: str,
    dm_tpl: str,
    lb: str,
) -> str:
    if op == "imma_s4" and cand.get("engine") == "imma_s4_sm75":
        return (
            subst_tmpl(_T_OPS["rung_isa_imma_8832_s4"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "imma_s4":
        w_ty = f"S4W{pascal_suffix(quant)}"
        loop_ty = "S4LoopIntscale" if quant == "w158a4" else ("S4LoopDualA8" if quant == "w158a8_dual" else "S4LoopDirect")
        keep_ty = "S4KeeperOn" if quant == "w4a4_keeper" else "S4KeeperOff"
        oe = cand.get("out_epilogue") or "plain"
        licm_ty = "SwapLicmOn" if (anti_licm and quant != "w158a8_dual") else "SwapLicmOff"
        fwht_ty = "gpu_triage_cg::SwapFwhtOn" if oe == "fwht128_out" else "gpu_triage_cg::SwapFwhtOff"
        if oe == "silu_i8out":
            epi_ty = "S4EpiSiluI8out"
        elif oe in ("sqrelu_i8out", "gelu_i8out", "i8_o8"):
            act_map = {"sqrelu_i8out": "SwapActSqrelu", "gelu_i8out": "SwapActGelu", "i8_o8": "SwapActIdent"}
            epi_ty = f"SwapEpiActI8out<gpu_triage_cg::{act_map[oe]}>"
        elif oe == "argmax_partial":
            epi_ty = "SwapEpiArgmaxPartial"
        elif oe == "resadd":
            epi_ty = f"SwapEpiStaged<gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}, gpu_triage_cg::SwapFwhtOff>"
        elif io_dtype == "fp32":
            epi_ty = (
                f"SwapEpiStaged<gpu_triage_cg::SwapResFp32, {fwht_ty}>"
                if oe == "fwht128_out"
                else "SwapEpiPlain"
            )
        else:
            epi_ty = f"SwapEpiStaged<gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}, {fwht_ty}>"

        k_extra_params = ""
        k_extra_args = "nullptr, nullptr, scale_a, scale_b_f16, nullptr, nullptr"
        if quant == "w4a4_keeper":
            k_extra_params = (
                _T["imma_s4_keeper_params"]
            )
            k_extra_args = "x_keep_u4, w_keep_u4, scale_a, scale_b_f16, scale_a_keep, scale_b_keep_f16"

        if oe in ("silu_i8out", "sqrelu_i8out", "gelu_i8out", "i8_o8"):
            out_params = (
                "    uint32_t* __restrict__ d_out_i8,\n"
                "    uint16_t* __restrict__ d_out_scales,\n"
            )
            out_args = "nullptr, nullptr, d_out_i8, d_out_scales"
            tag_note = (
                " | fused [64 gate, 64 up] -> SiLU*up -> int8x4+UE8M7"
                if oe == "silu_i8out"
                else f" | fused {oe} -> int8x4+UE8M7"
            )
        elif oe == "argmax_partial":
            out_params = (
                _T["imma_s4_argmax_out_params"]
            )
            out_args = "nullptr, nullptr, d_part_val, reinterpret_cast<uint16_t*>(d_part_idx)"
            tag_note = " | deterministic row argmax partials (0 ATOM/RED)"
        elif io_dtype == "fp32":
            out_params = (
                _T["imma_s4_f32_out_params"]
            )
            out_args = "res_in, nullptr, d_c, nullptr"
            tag_note = ""
        else:
            res_ptr_in = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
            out_ptr_q = "uint2*" if io_dtype == "i16_ue8m7" else "uint32_t*"
            out_params = (
                subst_tmpl(_T["imma_s4_int_out_params"], {"RES_PTR_IN": res_ptr_in, "OUT_PTR_Q": out_ptr_q})
            )
            out_args = "res_q_in, res_scales_in, d_out_q, d_out_scales"
            tag_note = f" | Pure-INT {io_dtype} residual/output"
        if split_active:
            wp = pinfo.get("wave_plan") or {}
            s_rec = int(wp.get("n_splits") or 1)
            stage1 = (
                subst_tmpl(_T["imma_s4_splitk_stage1"], {"BN": cand['bn'], "BM": cand['bm'], "S_REC": s_rec, "THREADS": cand['threads'], "TAG_NOTE": tag_note, "LB": lb, "KERNEL_NAME": kernel_name, "KEEPER_PARAMS": k_extra_params, "DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "LOOP_TYPE": loop_ty, "KEEPER_TYPE": keep_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "KEEPER_ARGS": k_extra_args, "DM_ARG": dm_arg})
            )
            if oe == "silu_i8out":
                stage2 = (
                    subst_tmpl(_T["imma_s4_splitk_reduce_silu_i8out"], {"WARPS_CTA": cand['threads'] // 32, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "DM_ARG": dm_arg})
                )
            else:
                res_ty = f"gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}"
                stage2 = (
                    subst_tmpl(_T["imma_s4_splitk_reduce"], {"WARPS_CTA": cand['threads'] // 32, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "OUT_PARAMS": out_params, "DM_PARAM": dm_param, "RED_G128_BODY": subst_tmpl(_T["swapab_reduce_g128_body"], {"POLICY_STRUCT": policy_struct, "RES_TY": res_ty, "FWHT_TY": fwht_ty, "OUT_ARGS": out_args, "DM_ARG": dm_arg})})
                )
            return stage1 + stage2
        return (
            subst_tmpl(_T["imma_s4_single"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "TAG_NOTE": tag_note, "LB": lb, "KERNEL_NAME": kernel_name, "KEEPER_PARAMS": k_extra_params, "OUT_PARAMS": out_params, "DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "LOOP_TYPE": loop_ty, "KEEPER_TYPE": keep_ty, "EPI_TY": epi_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "KEEPER_ARGS": k_extra_args, "OUT_ARGS": out_args, "DM_ARG": dm_arg})
        )
    # imma
    if cand.get("engine") == "dp4a_tiled":
        bm_d, bn_d = int(cand["bm"]), int(cand["bn"])
        return (
            subst_tmpl(_T["dp4a_tiled_gemm"], {"BN_M1": bn_d - 1, "BN": bn_d, "BM_M1": bm_d - 1, "BM": bm_d, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "modern_nvfp4_k16":
        if str(io_dtype) == "i8_ue8m7":
            bm_nv = int(cand["bm"])
            return (
                subst_tmpl(_T["modern_nvfp4_k16_i8"], {"BM_M1": bm_nv - 1, "BM": bm_nv, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["modern_nvfp4_k16"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "modern_nvfp4_2limb_f16":
        return (
            subst_tmpl(_T["modern_nvfp4_2limb_f16"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "modern_nvfp4_macro128":
        return (
            subst_tmpl(_T["modern_nvfp4_macro128"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "modern_qmma":
        if quant == "nvfp4_qmma":
            return (
                subst_tmpl(_T["modern_nvfp4_qmma"], {"BN_M1": int(cand['bn']) - 1, "BM_M1": int(cand['bm']) - 1, "THREADS": cand['threads'], "BM": cand['bm'], "BN": cand['bn'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        sc_ty = "Fp8ScB32E8m0" if quant == "mxfp8" else "Fp8ScB128F32"
        mma_ty = "Fp8MmaE5m2" if quant == "fp8_e5m2_b128" else "Fp8MmaE4m3"
        if quant == "fp8_e4m3_b128" and str(io_dtype) == "i8_ue8m7":
            bm_fp8 = int(cand["bm"])
            return (
                subst_tmpl(_T["modern_fp8_qmma_i8"], {"BM_M1": bm_fp8 - 1, "BM": bm_fp8, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "SCALE_TYPE": sc_ty, "MMA_TYPE": mma_ty})
            )
        return (
            subst_tmpl(_T["modern_fp8_qmma"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "SCALE_TYPE": sc_ty, "MMA_TYPE": mma_ty})
        )
    if cand.get("engine") == "gguf_imma":
        fn = "gguf_imma_exec"
        if quant == "q3_k":
            codec_tpl = "gpu_triage_cg::GgufRunQ3k, "
        elif quant == "tq2_0":
            codec_tpl = "gpu_triage_cg::GgufRunTq20, "
        elif quant == "q4_k":
            codec_tpl = "gpu_triage_cg::GgufRunQ4k, "
        elif quant in ("iq4_nl", "iq4_xs", "tq1_0", "q1_0_g128"):
            codec_tpl = f"gpu_triage_cg::GgufRunDirect<gpu_triage_cg::Gguf{pascal_suffix(quant)}, gpu_triage_cg::DirectMmaS8>, "
        else:
            codec_tpl = f"gpu_triage_cg::GgufRunCore<gpu_triage_cg::Gguf{pascal_suffix(quant)}>, "
        bias_tpl = ""
        oe = cand.get("out_epilogue") or "plain"
        fwht_ty = "gpu_triage_cg::SwapFwhtOn" if oe == "fwht128_out" else "gpu_triage_cg::SwapFwhtOff"
        res_ty = f"gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}"
        bm_c, bn_c, th_c = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
        if split_active:
            wp = pinfo.get("wave_plan") or {}
            s_rec = int(wp.get("n_splits") or 1)
            if io_dtype == "fp32":
                red_params = (
                    _T["gguf_imma_splitk_f32_out_params"]
                )
                red_args = "res_in, nullptr, d_c, nullptr"
            else:
                res_ptr_in = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                out_ptr_q = "uint2*" if io_dtype == "i16_ue8m7" else "uint32_t*"
                red_params = (
                    subst_tmpl(_T["gguf_imma_splitk_int_out_params"], {"RES_PTR_IN": res_ptr_in, "OUT_PTR_Q": out_ptr_q})
                )
                red_args = "res_q_in, res_scales_in, d_out_q, d_out_scales"
            s1 = (
                subst_tmpl(_T["gguf_imma_splitk_stage1"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "S_REC": s_rec, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "DM_PARAM": dm_param, "IMPL_FN": fn, "POLICY_STRUCT": policy_struct, "CODEC_TPL": codec_tpl, "BIAS_TPL": bias_tpl, "DM_ARG": dm_arg})
            )
            s2 = (
                subst_tmpl(_T["gguf_imma_splitk_reduce"], {"WARPS_M1": th_c // 32 - 1, "WARPS_CTA": th_c // 32, "THREADS": th_c, "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "RED_PARAMS": red_params, "DM_PARAM": dm_param, "RED_G128_BODY": subst_tmpl(_T["swapab_reduce_g128_body"], {"POLICY_STRUCT": policy_struct, "RES_TY": res_ty, "FWHT_TY": fwht_ty, "OUT_ARGS": red_args, "DM_ARG": dm_arg})})
            )
            return s1 + s2
        if oe != "plain" or io_dtype != "fp32" or bool(dm_param):
            if io_dtype == "fp32":
                out_params = (
                    _T["gguf_imma_epi_f32_out_params"]
                )
                out_args = "res_in, nullptr, d_c, nullptr"
            else:
                res_ptr_in = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                out_ptr_q = "uint2*" if io_dtype == "i16_ue8m7" else "uint32_t*"
                out_params = (
                    subst_tmpl(_T["gguf_imma_epi_int_out_params"], {"RES_PTR_IN": res_ptr_in, "OUT_PTR_Q": out_ptr_q})
                )
                out_args = "res_q_in, res_scales_in, d_out_q, d_out_scales"
            epi_ty = (
                "gpu_triage_cg::SwapEpiPlain"
                if (oe == "plain" and io_dtype == "fp32")
                else f"gpu_triage_cg::SwapEpiStaged<{res_ty}, {fwht_ty}>"
            )
            return (
                subst_tmpl(_T["gguf_imma_epi"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "OUT_EPILOGUE": oe, "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "OUT_PARAMS": out_params, "DM_PARAM": dm_param, "IMPL_FN": fn, "POLICY_STRUCT": policy_struct, "CODEC_TPL": codec_tpl, "EPI_TY": epi_ty, "BIAS_TPL": bias_tpl, "OUT_ARGS": out_args, "DM_ARG": dm_arg})
            )
        return (
            subst_tmpl(_T["gguf_imma_plain"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "IMPL_FN": fn, "POLICY_STRUCT": policy_struct, "CODEC_TPL": codec_tpl, "BIAS_TPL": bias_tpl})
        )
    if cand.get("engine") == "planar_imma":
        bm_c, bn_c, th_c = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
        if quant == "sp_2to4_s8":
            if split_active:
                wp = pinfo.get("wave_plan") or {}
                s_rec = int(wp.get("n_splits") or 1)
                s1 = (
                    subst_tmpl(_T["planar_sp_2to4_splitk_stage1"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "S_REC": s_rec, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
                s2 = (
                    subst_tmpl(_T["planar_sp_2to4_splitk_reduce"], {"THREADS_M1": th_c - 1, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
                return s1 + s2
            return (
                subst_tmpl(_T["planar_sp_2to4_single"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "mxfp6_e2m3_planar":
            return (
                subst_tmpl(_T["planar_mxfp6_e2m3"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "PLANAR_MX_PARAMS": _T["planar_mx_params"], "POLICY_STRUCT": policy_struct})
            )
        if quant == "mxint8_planar":
            return (
                subst_tmpl(_T["planar_mxint8"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "PLANAR_MX_PARAMS": _T["planar_mx_params"], "POLICY_STRUCT": policy_struct})
            )
        if quant == "q4_1_planar":
            return (
                subst_tmpl(_T["planar_q4_1"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "q2_0_planar":
            return (
                subst_tmpl(_T["planar_q2_0"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["planar_nf4"], {"BN_M1": bn_c - 1, "BN": bn_c, "BM_M1": bm_c - 1, "BM": bm_c, "THREADS": th_c, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "mxfp4_swapab":
        return (
            subst_tmpl(_T["mxfp4_swapab"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "BK": cand['bk'], "LB": lb, "KERNEL_NAME": kernel_name, "GEMM_F32_PARAMS": _T["gemm_f32_params"], "POLICY_STRUCT": policy_struct})
        )
    if cand.get("engine") == "swapab":
        w_ty = _swapab_w_type(quant or "int8", int(cand["bn"]))
        is_p3 = (quant in EXL3_FITQ2_VDICT_QUANTS)
        sb_param = "    const float* __restrict__ row_scales,\n" if is_p3 else "    const uint16_t* __restrict__ scale_b_f16,\n"
        swapab_in_params = subst_tmpl(_T["swapab_in_params"], {"SB_PARAM": sb_param})
        sb_f16_arg = "nullptr" if is_p3 else "scale_b_f16"
        sb_f32_arg = "row_scales" if is_p3 else "nullptr"
        oe = cand.get("out_epilogue") or "plain"
        licm_ty = "SwapLicmOn" if anti_licm else "SwapLicmOff"
        fwht_ty = "gpu_triage_cg::SwapFwhtOn" if oe == "fwht128_out" else "gpu_triage_cg::SwapFwhtOff"
        streamk_active = (pinfo.get("split_k_mode") == "streamk")
        if streamk_active:
            wp = pinfo.get("wave_plan") or {}
            sk = wp.get("streamk_plan") or {}
            k_step_align = max(int(cand["bk"]), _SCALE_WORD_K.get(quant or "", 0)) // int(cand["bk"])
            st_rec = int(sk.get("steady_tiles") or 0)
            rt_rec = int(sk.get("rem_tiles") or 0)
            nc_rec = int(sk.get("launch_ctas") or 1)
            mp_rec = int(sk.get("max_parts") or 1)
            stage1 = (
                subst_tmpl(_T["swapab_streamk_stage1"], {"LAUNCH_CTAS": nc_rec, "THREADS": cand['threads'], "STEADY_TILES": st_rec, "REM_TILES": rt_rec, "MAX_PARTS": mp_rec, "K_STEP_ALIGN": k_step_align, "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "LICM_TY": licm_ty, "SB_F16_ARG": sb_f16_arg, "SB_F32_ARG": sb_f32_arg})
            )
            stage2 = (
                subst_tmpl(_T["swapab_streamk_reduce"], {"REM_TILES_GRID": max(1, rt_rec), "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "K_STEP_ALIGN": k_step_align})
            )
            return stage1 + stage2
        if split_active:
            wp = pinfo.get("wave_plan") or {}
            s_rec = int(wp.get("n_splits") or 1)
            k_step_align = max(int(cand["bk"]), _SCALE_WORD_K.get(quant or "", 0)) // int(cand["bk"])
            if io_dtype == "fp32":
                red_params = (
                    _T["swapab_splitk_f32_out_params"]
                )
                red_args = "res_in, nullptr, d_c, nullptr"
            else:
                res_ptr_in = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                out_ptr_q = "uint2*" if io_dtype == "i16_ue8m7" else "uint32_t*"
                red_params = (
                    subst_tmpl(_T["swapab_splitk_int_out_params"], {"RES_PTR_IN": res_ptr_in, "OUT_PTR_Q": out_ptr_q})
                )
                red_args = "res_q_in, res_scales_in, d_out_q, d_out_scales"
            res_ty = f"gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}"
            part_dtype = str(pinfo.get("part_dtype") or "fp32")
            if part_dtype != "fp32":
                part_kbytes = 2 if part_dtype == "i16_ue8m7" else 1
                part_ptr_mut = "uint2*" if part_dtype == "i16_ue8m7" else "uint32_t*"
                part_ptr_const = "const uint2*" if part_dtype == "i16_ue8m7" else "const uint32_t*"
                part_ty = f"gpu_triage_cg::SwapRes{pascal_suffix(part_dtype)}"
                s1_part_params = (
                    f"    {part_ptr_mut} __restrict__ d_part,\n"
                    "    uint16_t* __restrict__ d_part_scales,\n"
                )
                s1_epi_ty = f"gpu_triage_cg::SwapEpiSplitkPartUe8m7<{part_ty}>"
                s1_call_tail = f"d_part, d_part_scales, mix_scale, m_dim, n_dim, k_dim, n_splits, {k_step_align}, {dm_arg}, {sb_f32_arg}"
                s1_tpl_tail = f", {part_kbytes}"
                s2_part_params = (
                    f"    {part_ptr_const} __restrict__ d_part,\n"
                    "    const uint16_t* __restrict__ d_part_scales,\n"
                )
                s2_call = (
                    subst_tmpl(_T["swapab_splitk_reduce_ue8m7_call"], {"POLICY_STRUCT": policy_struct, "PART_TYPE": part_ty, "RES_TY": res_ty, "FWHT_TY": fwht_ty, "RED_ARGS": red_args, "DM_ARG": dm_arg})
                )
            else:
                s1_part_params = (
                    "    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 partial GEMM [S, M, N] consumed once by Stage-2 deterministic reduce)\n"
                    "    float* __restrict__ d_part,\n"
                )
                s1_epi_ty = "gpu_triage_cg::SwapEpiSplitkPart"
                s1_call_tail = f"d_part, nullptr, mix_scale, m_dim, n_dim, k_dim, n_splits, {k_step_align}, {dm_arg}, {sb_f32_arg}"
                s1_tpl_tail = ""
                s2_part_params = (
                    "    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 partial GEMM [S, M, N] consumed once by Stage-2 deterministic reduce)\n"
                    "    const float* __restrict__ d_part,\n"
                )
                s2_call = (
                    subst_tmpl(_T["swapab_reduce_g128_body"], {"POLICY_STRUCT": policy_struct, "RES_TY": res_ty, "FWHT_TY": fwht_ty, "OUT_ARGS": red_args, "DM_ARG": dm_arg})
                )
            stage1 = (
                subst_tmpl(_T["swapab_splitk_stage1"], {"BN": cand['bn'], "BM": cand['bm'], "S_REC": s_rec, "THREADS": cand['threads'], "K_STEP_ALIGN": k_step_align, "PART_DTYPE": part_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "S1_PART_PARAMS": s1_part_params, "DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "S1_EPI_TYPE": s1_epi_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "S1_TPL_TAIL": s1_tpl_tail, "SB_F16_ARG": sb_f16_arg, "S1_CALL_TAIL": s1_call_tail})
            )
            stage2 = (
                subst_tmpl(_T["swapab_splitk_reduce"], {"WARPS_CTA": cand['threads'] // 32, "THREADS": cand['threads'], "PART_DTYPE": part_dtype, "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "S2_PART_PARAMS": s2_part_params, "RED_PARAMS": red_params, "DM_PARAM": dm_param, "S2_CALL": s2_call})
            )
            return stage1 + stage2
        if oe in ("sqrelu_i8out", "gelu_i8out", "i8_o8"):
            act_map = {"sqrelu_i8out": "SwapActSqrelu", "gelu_i8out": "SwapActGelu", "i8_o8": "SwapActIdent"}
            epi_ty = f"SwapEpiActI8out<gpu_triage_cg::{act_map[oe]}>"
            tail = subst_tmpl(_T["swapab_tail"], {"DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "EPI_TY": epi_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "SB_F16_ARG": sb_f16_arg, "CALL_OUT_ARGS": "nullptr, nullptr, d_out_i8, d_out_scales", "DM_ARG": dm_arg, "SB_F32_ARG": sb_f32_arg})
            return (
                subst_tmpl(_T["swapab_act_i8out"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "OUT_EPILOGUE": oe, "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "SWAPAB_TAIL": tail})
            )
        if oe == "argmax_partial":
            tail = subst_tmpl(_T["swapab_tail"], {"DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "EPI_TY": "SwapEpiArgmaxPartial", "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "SB_F16_ARG": sb_f16_arg, "CALL_OUT_ARGS": "nullptr, nullptr, d_part_val, reinterpret_cast<uint16_t*>(d_part_idx)", "DM_ARG": dm_arg, "SB_F32_ARG": sb_f32_arg})
            return (
                subst_tmpl(_T["swapab_argmax_partial"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "SWAPAB_TAIL": tail})
            )
        if io_dtype == "fp32":
            epi_ty = (
                f"SwapEpiStaged<gpu_triage_cg::SwapResFp32, {fwht_ty}>"
                if oe in ("fwht128_out", "resadd")
                else "SwapEpiPlain"
            )
            tail = subst_tmpl(_T["swapab_tail"], {"DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "EPI_TY": epi_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "SB_F16_ARG": sb_f16_arg, "CALL_OUT_ARGS": "res_in, nullptr, d_c, nullptr", "DM_ARG": dm_arg, "SB_F32_ARG": sb_f32_arg})
            return (
                subst_tmpl(_T["swapab_f32_out"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "SWAPAB_TAIL": tail})
            )
        res_ptr_in = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
        out_ptr_q = "uint2*" if io_dtype == "i16_ue8m7" else "uint32_t*"
        epi_ty = f"SwapEpiStaged<gpu_triage_cg::SwapRes{pascal_suffix(io_dtype)}, {fwht_ty}>"
        tail = subst_tmpl(_T["swapab_tail"], {"DM_PARAM": dm_param, "POLICY_STRUCT": policy_struct, "W_TY": w_ty, "EPI_TY": epi_ty, "LICM_TY": licm_ty, "DM_TPL": dm_tpl, "SB_F16_ARG": sb_f16_arg, "CALL_OUT_ARGS": "res_q_in, res_scales_in, d_out_q, d_out_scales", "DM_ARG": dm_arg, "SB_F32_ARG": sb_f32_arg})
        return (
            subst_tmpl(_T["swapab_int_out"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "SWAPAB_IN_PARAMS": swapab_in_params, "RES_PTR_IN": res_ptr_in, "OUT_PTR_Q": out_ptr_q, "SWAPAB_TAIL": tail})
        )
    is_sm80 = sm_num >= 80
    impl_fn = "imma_gemm_sm80_impl" if is_sm80 else "imma_gemm_sm75_impl"
    if quant in ("int8", "q8_0p"):
        stager_ty = "ImmaBStagerU4Sm80" if is_sm80 else "ImmaBStagerU4Sm75"
    elif quant == "q4_0":
        stager_ty = "ImmaBStagerQ40"
    else:
        stager_ty = "ImmaBStagerMxfp4"
    scaler_ty = (
        "ImmaScalerInt8" if quant == "int8" else ("ImmaScalerE8m0K32" if quant == "mxfp4" else "ImmaScalerF16K32")
    )
    return (
        subst_tmpl(_T["imma_tiled_gemm"], {"BN": cand['bn'], "BM": cand['bm'], "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "GEMM_F32_PARAMS": _T["gemm_f32_params"], "IMPL_FN": impl_fn, "POLICY_STRUCT": policy_struct, "STAGER_TYPE": stager_ty, "SCALER_TYPE": scaler_ty})
    )
