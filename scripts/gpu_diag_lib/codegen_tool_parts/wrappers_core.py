"""Kernel wrapper emitters for core ops (GEMV, norm/quant, attention decode, MoE route, lm_head, trellis_dp)."""
from __future__ import annotations

from typing import Any

from ..codegen_policy import (
    ATTN_KV_SPECS,
    ATTN_MLA_SWA_MODES,
    EXL3_BITS,
    EXL3_QUANTS,
    EXT_GEMV_QUANTS,
    FITQ2_QUANTS,
    FITQ2_SPECS,
    GGUF_QUANTS,
    VDICT_QUANTS,
)
from .constants import _FITQ2_FAM_NAMES, _vdict_type_expr, load_runtime_tmpl_sections, pascal_suffix, subst_tmpl

_T = load_runtime_tmpl_sections("wrappers_core.cu.tmpl")

def render_core_wrapper(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
    *,
    pinfo: dict[str, Any],
    io_dtype: str,
    kv_pack: str,
    scale_fmt: str,
    fast_exp: str,
    split_active: bool,
    lb: str,
) -> str | None:
    if op == "gemv":
        rows_per_cta = (cand["threads"] // 32) * cand["rows_per_warp"]
        if quant in EXT_GEMV_QUANTS:
            hdr_note = f"bcast={int(bool(cand.get('broadcast_hdr')))}"
            if quant in ("fp8_e4m3_row", "fp8_e4m3fnuz_row"):
                is_fnuz = "true" if quant == "fp8_e4m3fnuz_row" else "false"
                return (
                    subst_tmpl(_T["gemv_fp8_row"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "QUANT": quant, "HDR_NOTE": hdr_note, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IS_FNUZ": is_fnuz})
                )
            if quant == "bf16_pass":
                return (
                    subst_tmpl(_T["gemv_bf16_pass"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
            if quant in ("exl3_half_mcg", "exl3_half_mul1"):
                k_cb = 1 if quant == "exl3_half_mcg" else 2
                return (
                    subst_tmpl(_T["gemv_exl3_half"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "QUANT": quant, "CODEBOOK_ID": k_cb, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
            if quant in ("prog23_q2", "prog23_q3"):
                use_q3 = "true" if quant == "prog23_q3" else "false"
                return (
                    subst_tmpl(_T["gemv_prog23"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "QUANT": quant, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "USE_Q3": use_q3})
                )
            return (
                subst_tmpl(_T["gemv_ext_generic"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "QUANT": quant, "HDR_NOTE": hdr_note, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in EXL3_QUANTS:
            b_bits = EXL3_BITS[quant]
            if io_dtype == "i8_ue8m7":
                return (
                    subst_tmpl(_T["gemv_exl3_i8"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "BITS": b_bits, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
            return (
                subst_tmpl(_T["gemv_exl3_f32"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "BITS": b_bits, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in FITQ2_QUANTS:
            fam, vv, ll, ksc, wc, wf, fb, sc, dl, c256, uh, _bpw = FITQ2_SPECS[quant]
            fam_type = f"gpu_triage_cg::Fitq2Fam{pascal_suffix(_FITQ2_FAM_NAMES[fam])}"
            fq_rows_per_cta = ((cand["threads"] // 32) * 16) if (wc <= 32 and wf == 0) else rows_per_cta
            tmpl_key = "gemv_fitq2_i8" if io_dtype == "i8_ue8m7" else "gemv_fitq2_f32"
            return subst_tmpl(
                _T[tmpl_key],
                {
                    "ROWS_PER_CTA": fq_rows_per_cta,
                    "THREADS": cand["threads"],
                    "LB": lb,
                    "KERNEL_NAME": kernel_name,
                    "POLICY_STRUCT": policy_struct,
                    "FAM_TYPE": fam_type,
                    "VV": vv,
                    "LL": ll,
                    "KSC": ksc,
                    "WC": wc,
                    "WF": wf,
                    "FB": fb,
                    "SC": sc,
                    "DL": dl,
                    "C256": c256,
                    "UNIT_HEX": f"0x{uh:08X}u",
                },
            )
        if quant in VDICT_QUANTS:
            vdict_type = _vdict_type_expr(quant)
            if io_dtype == "i8_ue8m7":
                red_type = "VDictRedF32" if quant in ("plain8_g32", "plain8_g512", "mxfp4_prmt") else "VDictRedI32"
                return (
                    subst_tmpl(_T["gemv_vdict_i8"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "VDICT_TYPE": vdict_type, "RED_TYPE": red_type})
                )
            return (
                subst_tmpl(_T["gemv_vdict_f32"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "VDICT_TYPE": vdict_type})
            )
        if quant == "nvfp4":
            return (
                subst_tmpl(_T["gemv_nvfp4"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128"):
            dec_ty = "Fp8DecE5m2" if quant == "fp8_e5m2_b128" else "Fp8DecE4m3fn"
            sc_ty = "Fp8ScB32E8m0" if quant == "mxfp8" else "Fp8ScB128F32"
            return (
                subst_tmpl(_T["gemv_fp8_block"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "DEC_TYPE": dec_ty, "SCALE_TYPE": sc_ty})
            )
        if quant in GGUF_QUANTS:
            return (
                subst_tmpl(_T["gemv_gguf"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "GGUF_TYPE": f"Gguf{pascal_suffix(quant)}"})
            )
        if quant in ("q8_0", "q8_0p", "q4_0", "mxfp4"):
            loader_fn = f"gemv_load_half_{quant}"
            tmpl_key = "gemv_half_loader_i8_ue8m7" if (io_dtype == "i8_ue8m7" and quant in ("q4_0", "q8_0p")) else "gemv_half_loader"
            return (
                subst_tmpl(_T[tmpl_key], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "LOADER_FN": loader_fn, "QUANT": quant})
            )
        if quant == "int8_row":
            tmpl_key = "gemv_int8_row_i8_ue8m7" if io_dtype == "i8_ue8m7" else "gemv_int8_row"
            return (
                subst_tmpl(_T[tmpl_key], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "int8_g64":
            return (
                subst_tmpl(_T["gemv_int8_g64"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "int4_g128":
            tmpl_key = "gemv_int4_g128_i8_ue8m7" if io_dtype == "i8_ue8m7" else "gemv_int4_g128"
            return (
                subst_tmpl(_T[tmpl_key], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "sym64_12b":
            return (
                subst_tmpl(_T["gemv_sym64_12b"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("lut16", "vq2d_dup4", "sym64_16b", "mxfp4_s3"):
            dec_ty = f"GemvDec{pascal_suffix(quant)}"
            return (
                subst_tmpl(_T["gemv_dec_generic"], {"ROWS_PER_CTA": rows_per_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "DEC_TYPE": dec_ty})
            )
        # trellis_2b / trellis_4b / trellis_8b_pair
        tr_ty = f"GemvTr{pascal_suffix(quant)}"
        return (
            subst_tmpl(_T["gemv_trellis"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "TRELLIS_TYPE": tr_ty})
        )
    if op == "norm_quant":
        if epilogue == "qknorm_rope_q_quant":
            in_ty = f"gpu_triage_cg::NormIn{pascal_suffix(io_dtype)}"
            if io_dtype == "fp32":
                q_in_params = "    const float4* __restrict__ q_in,\n"
                q_in_args = "q_in, nullptr,"
            else:
                in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                q_in_params = f"    {in_ptr_ty} __restrict__ q_q_in,\n    const uint16_t* __restrict__ q_scales_in,\n"
                q_in_args = "q_q_in, q_scales_in,"
            return subst_tmpl(
                _T["norm_qknorm_rope_q_quant"],
                {
                    "THREADS": cand["threads"],
                    "IO_DTYPE": io_dtype,
                    "LB": lb,
                    "KERNEL_NAME": kernel_name,
                    "Q_IN_PARAMS": q_in_params,
                    "POLICY_STRUCT": policy_struct,
                    "IN_TY": in_ty,
                    "Q_IN_ARGS": q_in_args,
                },
            )
        if epilogue == "qknorm_rope_kvstore" and quant is not None:
            kb_raw, vb_raw = ATTN_KV_SPECS[quant][0], ATTN_KV_SPECS[quant][1]
            kb = "4" if kb_raw == "4_peel" else kb_raw
            vb = "4" if vb_raw == "4_peel" else vb_raw
            sf = scale_fmt or "ue8m7"
            mode_note = "parallel K||V" if int(cand["threads"]) == 64 else "seq K+V"
            in_ty = f"gpu_triage_cg::NormIn{pascal_suffix(io_dtype)}"
            if io_dtype == "fp32":
                kv_in_params = "    const float4* __restrict__ k_in, const float4* __restrict__ v_in,\n"
                kv_in_args = "k_in, nullptr, v_in, nullptr,"
            else:
                in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                kv_in_params = (
                    f"    {in_ptr_ty} __restrict__ k_q_in, const uint16_t* __restrict__ k_scales_in,\n"
                    f"    {in_ptr_ty} __restrict__ v_q_in, const uint16_t* __restrict__ v_scales_in,\n"
                )
                kv_in_args = "k_q_in, k_scales_in, v_q_in, v_scales_in,"
            return (
                subst_tmpl(_T["norm_qknorm_rope_kv_typed"], {"THREADS": cand['threads'], "QUANT": quant, "SCALE_FMT": sf, "IO_DTYPE": io_dtype, "MODE_NOTE": mode_note, "LB": lb, "KERNEL_NAME": kernel_name, "KV_IN_PARAMS": kv_in_params, "POLICY_STRUCT": policy_struct, "K_BITS_ENC": f"KvBitsEnc{pascal_suffix(kb)}", "V_BITS_ENC": f"KvBitsEnc{pascal_suffix(vb)}", "KV_SCALE_ENC": f"KvScaleEnc{pascal_suffix(sf)}", "IN_TY": in_ty, "KV_IN_ARGS": kv_in_args})
            )
        if epilogue == "k5v5_post_rope_reloc":
            sf = scale_fmt or "ue8m7"
            return (
                subst_tmpl(_T["norm_k5v5_post_rope_reloc"], {"THREADS": cand['threads'], "SCALE_FMT": sf, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "KV_SCALE_ENC": f"KvScaleEnc{pascal_suffix(sf)}"})
            )
        if epilogue == "qknorm_rope_kvstore":
            return (
                subst_tmpl(_T["norm_qknorm_rope_kv"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "conv1d_silu_quant":
            return (
                subst_tmpl(_T["norm_conv1d_silu_quant"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "layernorm_quant":
            in_ty = f"gpu_triage_cg::NormIn{pascal_suffix(io_dtype)}"
            if io_dtype == "fp32":
                x_params = "    const float4* __restrict__ x_in,\n"
                x_args = "x_in, nullptr,"
            else:
                in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
                x_params = f"    {in_ptr_ty} __restrict__ x_q_in,\n    const uint16_t* __restrict__ x_scales_in,\n"
                x_args = "x_q_in, x_scales_in,"
            return (
                subst_tmpl(_T["norm_layernorm_quant"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "X_IN_PARAMS": x_params, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty, "X_IN_ARGS": x_args})
            )
        if epilogue == "residual_bias_cast":
            return (
                subst_tmpl(_T["norm_residual_bias_cast"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "rhad256_quant":
            warps_cta = max(1, int(cand["threads"]) // 32)
            return (
                subst_tmpl(_T["norm_rhad256_quant"], {"WARPS_CTA": warps_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "rowstats_regcache":
            warps_cta = max(1, int(cand["threads"]) // 32)
            return (
                subst_tmpl(_T["norm_rowstats_regcache"], {"WARPS_CTA": warps_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "fwht128_quant_s4":
            in_ty = f"NormIn{pascal_suffix(io_dtype)}"
            if io_dtype == "fp32":
                return (
                    subst_tmpl(_T["norm_fwht128_quant_s4_f32"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty})
                )
            in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
            return (
                subst_tmpl(_T["norm_fwht128_quant_s4_int"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "IN_PTR_TYPE": in_ptr_ty, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty})
            )
        if epilogue == "ue8m7_to_row_i8":
            return subst_tmpl(
                _T["norm_ue8m7_to_row_i8"],
                {"THREADS": cand["threads"], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct},
            )
        if epilogue == "fwht128_quant":
            in_ty = f"NormIn{pascal_suffix(io_dtype)}"
            if io_dtype == "fp32":
                return (
                    subst_tmpl(_T["norm_fwht128_quant_f32"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty})
                )
            in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
            return (
                subst_tmpl(_T["norm_fwht128_quant_int"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "IN_PTR_TYPE": in_ptr_ty, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty})
            )
        if epilogue == "kronecker_fwht_quant":
            return (
                subst_tmpl(_T["norm_kronecker_fwht_quant"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "flatquant_kron_quant":
            return (
                subst_tmpl(_T["norm_flatquant_kron_quant"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if epilogue == "gated_attn_sigmoid":
            out_i8 = io_dtype == "i8_ue8m7"
            if out_i8:
                y_params = "    uint32_t* __restrict__ y_out,\n    uint16_t* __restrict__ y_scales,\n"
                y_args = "y_out, y_scales"
            else:
                y_params = "    // FP32_BOUNDARY(reason=host_boundary, proof=Gated attention FP32 output [M, D] consumed by W_o/host; 4*M*D bytes)\n    float* __restrict__ y_out,\n"
                y_args = "y_out, nullptr"
            return subst_tmpl(_T["norm_gated_attn_sigmoid"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "Y_OUT_PARAMS": y_params, "POLICY_STRUCT": policy_struct, "OUT_I8_BOOL": "true" if out_i8 else "false", "Y_OUT_ARGS": y_args})
        if epilogue == "mhc_sinkhorn_mix":
            return subst_tmpl(_T["norm_mhc_sinkhorn_mix"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        if epilogue == "attn_res_depth":
            return subst_tmpl(_T["norm_attn_res_depth"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        if epilogue == "mtp_fuse_hidden_embed":
            out_i8 = io_dtype == "i8_ue8m7"
            if out_i8:
                o_params = "    uint32_t* __restrict__ out_cat,\n    uint16_t* __restrict__ out_scales,\n"
                o_args = "out_cat, out_scales"
            else:
                o_params = "    // FP32_BOUNDARY(reason=host_boundary, proof=MTP fused dual-RMSNorm concat [T, 2*D] in FP32; 8*T*D bytes)\n    float* __restrict__ out_cat,\n"
                o_args = "out_cat, nullptr"
            return subst_tmpl(_T["norm_mtp_fuse_hidden_embed"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "OUT_PARAMS": o_params, "POLICY_STRUCT": policy_struct, "OUT_I8_BOOL": "true" if out_i8 else "false", "OUT_ARGS": o_args})
        epi_ty = f"EpiOp{pascal_suffix(epilogue)}"
        in_ty = f"gpu_triage_cg::NormIn{pascal_suffix(io_dtype)}"
        if io_dtype == "fp32":
            x_params = "    const float4* __restrict__ x_in,\n"
            x_args = "x_in, nullptr,"
        else:
            in_ptr_ty = "const uint2*" if io_dtype == "i16_ue8m7" else "const uint32_t*"
            x_params = f"    {in_ptr_ty} __restrict__ x_q_in,\n    const uint16_t* __restrict__ x_scales_in,\n"
            x_args = "x_q_in, x_scales_in,"
        if epilogue in ("rmsnorm_quant_fp8", "rmsnorm_quant_fp4"):
            tmpl_key = "norm_rmsnorm_quant_fp8" if epilogue == "rmsnorm_quant_fp8" else "norm_rmsnorm_quant_fp4"
            return subst_tmpl(_T[tmpl_key], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "X_IN_PARAMS": x_params, "POLICY_STRUCT": policy_struct, "IN_TY": in_ty, "X_IN_ARGS": x_args})
        return (
            subst_tmpl(_T["norm_rmsnorm_epilogue"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "X_IN_PARAMS": x_params, "POLICY_STRUCT": policy_struct, "EPI_TY": epi_ty, "IN_TY": in_ty, "X_IN_ARGS": x_args})
        )
    if op == "attn_decode":
        if quant in ATTN_MLA_SWA_MODES:
            from .wrappers_ops import render_mla_swa_wrapper

            return render_mla_swa_wrapper(
                str(quant), kernel_name, policy_struct, cand, pinfo=pinfo, split_active=split_active, lb=lb, sm_num=sm_num
            )
        if quant == "bmma_1b_screen":
            if cand.get("bmma_hw"):
                return (
                    subst_tmpl(_T["attn_bmma_1b_screen_hw"], {"THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
            return (
                subst_tmpl(_T["attn_bmma_1b_screen_swar"], {"THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "dsa_sparse_attn":
            return (
                subst_tmpl(_T["attn_decode_dsa_sparse"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        kb, vb, _kp0, kp1, _vp0, vp1, _bpe, _note = ATTN_KV_SPECS[quant or "q8_kv"]
        kb_ty = f"gpu_triage_cg::KvBits{pascal_suffix(kb)}"
        vb_ty = f"gpu_triage_cg::KvBits{pascal_suffix(vb)}"
        sc_ty = f"gpu_triage_cg::AttnScale{pascal_suffix(scale_fmt)}"
        pk_ty = f"gpu_triage_cg::AttnPack{pascal_suffix(kv_pack)}<gpu_triage_cg::{policy_struct}, {kb_ty}, {vb_ty}, {sc_ty}>"
        ex_ty = f"gpu_triage_cg::AttnExp{pascal_suffix(fast_exp)}"
        io_ty = f"gpu_triage_cg::AttnIo{pascal_suffix(io_dtype)}"
        targs = f"gpu_triage_cg::{policy_struct}, {kb_ty}, {vb_ty}, {sc_ty}, {pk_ty}, {ex_ty}, {io_ty}"
        q_sc_param = "const uint16_t* __restrict__ q_scales_ue8m7" if io_dtype == "i8_ue8m7" else "const float* __restrict__ q_scales"
        q_sc_arg = "q_scales_ue8m7" if io_dtype == "i8_ue8m7" else "q_scales"
        if io_dtype == "i8_ue8m7":
            out_params = "    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,"
            out_args = "d_out_q, d_out_scales"
        else:
            out_params = (
                "    // FP32_BOUNDARY(reason=host_boundary, proof=Attention decode FP32 output [n_q_heads, head_dim] consumed by o_proj quant/host; 4*H*D bytes)\n"
                "    float* __restrict__ d_out,"
            )
            out_args = "d_out, nullptr"
        has_lo = (kp1 > 0 or vp1 > 0) and quant != "k5v5_peel_hi4"
        if split_active:
            wp = pinfo.get("wave_plan") or {}
            s_rec = int(wp.get("n_splits") or 1)
            red_fn = (
                subst_tmpl(_T["attn_decode_splitkv_reduce"], {"RED_PART_PARAMS": _T["attn_red_part_params"], "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "OUT_PARAMS": out_params, "POLICY_STRUCT": policy_struct, "EXP_TYPE": ex_ty, "IO_TYPE": io_ty, "OUT_ARGS": out_args})
            )
            part_params = (
                _T["attn_decode_part_params"]
            )
            if kv_pack == "paged_4k":
                pg_note = f"page_tokens={cand.get('page_tokens', 32)} page_bytes={cand.get('page_bytes', 4096)}"
                stage1 = (
                    subst_tmpl(_T["attn_decode_splitkv_paged4k"], {"S_REC": s_rec, "THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "PAGE_NOTE": pg_note, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "PART_PARAMS": part_params, "Q_SC_ARG": q_sc_arg, "TARGS": targs})
                )
            elif has_lo:
                stage1 = (
                    subst_tmpl(_T["attn_decode_splitkv_lo"], {"S_REC": s_rec, "THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "QUANT": quant, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "PART_PARAMS": part_params, "Q_SC_ARG": q_sc_arg, "TARGS": targs})
                )
            else:
                stage1 = (
                    subst_tmpl(_T["attn_decode_splitkv_hi"], {"S_REC": s_rec, "THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "QUANT": quant, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "PART_PARAMS": part_params, "Q_SC_ARG": q_sc_arg, "TARGS": targs})
                )
            return stage1 + red_fn
        if kv_pack == "paged_4k":
            pg_note = f"page_tokens={cand.get('page_tokens', 32)} page_bytes={cand.get('page_bytes', 4096)}"
            return (
                subst_tmpl(_T["attn_decode_single_paged4k"], {"THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "PAGE_NOTE": pg_note, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "OUT_PARAMS": out_params, "Q_SC_ARG": q_sc_arg, "TARGS": targs, "OUT_ARGS": out_args})
            )
        if has_lo:
            tail = subst_tmpl(_T["attn_single_tail"], {"OUT_PARAMS": out_params, "Q_SC_ARG": q_sc_arg, "K_LO_ARG": "k_lo", "V_LO_ARG": "v_lo", "TARGS": targs, "OUT_ARGS": out_args})
            return (
                subst_tmpl(_T["attn_decode_single_lo"], {"THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "QUANT": quant, "SCALE_FMT": scale_fmt, "FAST_EXP": fast_exp, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "ATTN_SINGLE_TAIL": tail})
            )
        tail = subst_tmpl(_T["attn_single_tail"], {"OUT_PARAMS": out_params, "Q_SC_ARG": q_sc_arg, "K_LO_ARG": "nullptr", "V_LO_ARG": "nullptr", "TARGS": targs, "OUT_ARGS": out_args})
        return (
            subst_tmpl(_T["attn_decode_single_hi"], {"THREADS": cand['threads'], "HEAD_DIM": cand['head_dim'], "QUANT": quant, "SCALE_FMT": scale_fmt, "FAST_EXP": fast_exp, "LB": lb, "KERNEL_NAME": kernel_name, "Q_SC_PARAM": q_sc_param, "ATTN_SINGLE_TAIL": tail})
        )
    if op == "moe_route":
        if epilogue == "route_dedup_ballot":
            return (
                subst_tmpl(_T["moe_route_dedup_ballot"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        warps_per_cta = cand["threads"] // 32
        if epilogue == "topk_bias_zero_expert":
            return (
                subst_tmpl(_T["moe_route_topk_bias_zero_expert"], {"WARPS_PER_CTA": warps_per_cta, "THREADS": cand['threads'], "TOP_K": cand['top_k'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        impl_fn = "moe_route_topk_softmax_impl" if epilogue == "topk_softmax" else "moe_route_topk_sigmoid_impl"
        return (
            subst_tmpl(_T["moe_route_topk"], {"WARPS_PER_CTA": warps_per_cta, "THREADS": cand['threads'], "TOP_K": cand['top_k'], "LB": lb, "KERNEL_NAME": kernel_name, "IMPL_FN": impl_fn, "POLICY_STRUCT": policy_struct})
        )
    if op == "lm_head_screen":
        if quant == "q8_cert":
            return (
                subst_tmpl(_T["lm_head_q8_cert"], {"ROWS_PER_CTA": cand['rows_per_cta'], "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["lm_head_screen_bmma"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "trellis_dp":
        if epilogue == "vabsdiff4_int":
            return (
                subst_tmpl(_T["trellis_dp_vabsdiff4"], {"THREADS": cand['threads'], "STATES": cand['states'], "STEPS": cand['steps'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["trellis_dp_generic"], {"THREADS": cand['threads'], "STATES": cand['states'], "STEPS": cand['steps'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    return None
