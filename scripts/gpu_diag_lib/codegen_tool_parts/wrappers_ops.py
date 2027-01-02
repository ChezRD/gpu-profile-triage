"""Kernel wrapper emitters for Phase 4-7 ops (attention prefill/verify, GDN/SSM, MoE GEMM, L2, training, rung ISA, repack)."""
from __future__ import annotations

from typing import Any

from ..codegen_policy import (
    ATTN_KV_SPECS,
    ATTN_MLA_SWA_KV_MAP,
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_BIDIR_MODES,
    ATTN_VERIFY_PARITY_MAP,
    EXL3_BITS,
    FITQ2_SPECS,
    PARETO_R9_QUANTS,
)
from .constants import _FITQ2_FAM_NAMES, load_runtime_tmpl_sections, pascal_suffix, subst_tmpl

_T = load_runtime_tmpl_sections("wrappers_ops.cu.tmpl")
_T_CORE = load_runtime_tmpl_sections("wrappers_core.cu.tmpl")
_RG_I8_PARAMS = subst_tmpl(_T["moe_rg_params"], {"RG_XW_PARAMS": "const int8_t* x_i8, const int8_t* w_i8,"})
_RG_U8_PARAMS = subst_tmpl(_T["moe_rg_params"], {"RG_XW_PARAMS": "const uint8_t* x_in, const uint8_t* w_in,"})

def render_mla_swa_wrapper(
    quant: str,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
    *,
    pinfo: dict[str, Any],
    split_active: bool,
    lb: str,
    sm_num: int = 89,
) -> str:
    """Emit flat `extern "C"` wrapper(s) for absorbed MLA decode, circular SWA ring, softcap, and sinks."""
    sf = str(cand.get("scale_fmt") or pinfo.get("scale_fmt") or "ue8m7")
    ex = str(cand.get("fast_exp") or pinfo.get("fast_exp") or "hw_ex2")
    is_mla = quant == "mla_decode"
    if is_mla and sm_num >= 80:
        ex = "hw_ex2"
    sc_ty = f"gpu_triage_cg::AttnScale{pascal_suffix(sf)}"
    ex_ty = f"gpu_triage_cg::AttnExp{pascal_suffix(ex)}"
    wp = pinfo.get("wave_plan") or {}
    s_rec = int(wp.get("n_splits") or 1)
    hd = int(cand.get("head_dim") or (512 if is_mla else 128))
    part_params = (
        _T["attn_mla_swa_part_params"]
    )
    out_params = (
        "    // FP32_BOUNDARY(reason=host_boundary, proof=Attention FP32 output [T, H_q, D] consumed by host/epilogue; 4*T*H*D bytes)\n"
        "    float* __restrict__ d_out,\n"
    )
    red_lb = (
        f"__launch_bounds__(gpu_triage_cg::{policy_struct}::kThreads, 4)"
        if (is_mla and sm_num >= 80 and int(cand["threads"]) >= 256)
        else lb
    )
    red_fn = (
        subst_tmpl(_T["attn_mla_swa_splitkv_reduce"], {"RED_PART_PARAMS": _T_CORE["attn_red_part_params"], "THREADS": cand['threads'], "LB": red_lb, "KERNEL_NAME": kernel_name, "OUT_PARAMS": out_params, "POLICY_STRUCT": policy_struct, "EXP_TYPE": ex_ty})
    )
    if is_mla:
        targs = f"gpu_triage_cg::{policy_struct}, {sc_ty}, {ex_ty}, {'true' if split_active else 'false'}"
        mla_fn = "attn_mla_decode_imma_impl" if sm_num >= 80 else "attn_mla_decode_impl"
        kv_params = (
            _T["attn_mla_kv_params"]
        )
        if split_active:
            stage1 = (
                subst_tmpl(_T["attn_mla_splitkv_stage1"], {"S_REC": s_rec, "THREADS": cand['threads'], "HEAD_DIM": hd, "LB": lb, "KERNEL_NAME": kernel_name, "KV_PARAMS": kv_params, "PART_PARAMS": part_params, "TARGS": targs, "MLA_FN": mla_fn})
            )
            return stage1 + red_fn
        return (
            subst_tmpl(_T["attn_mla_single"], {"THREADS": cand['threads'], "HEAD_DIM": hd, "LB": lb, "KERNEL_NAME": kernel_name, "KV_PARAMS": kv_params, "OUT_PARAMS": out_params, "TARGS": targs, "MLA_FN": mla_fn})
        )
    kv_id = ATTN_MLA_SWA_KV_MAP[quant]
    kb, vb = ATTN_KV_SPECS[kv_id][0], ATTN_KV_SPECS[kv_id][1]
    targs = f"gpu_triage_cg::{policy_struct}, gpu_triage_cg::KvBits{pascal_suffix(kb)}, gpu_triage_cg::KvBits{pascal_suffix(vb)}, {sc_ty}, {ex_ty}, {'true' if split_active else 'false'}"
    kv_params = (
        _T["attn_swa_kv_params"]
    )
    if split_active:
        stage1 = (
            subst_tmpl(_T["attn_swa_splitkv_stage1"], {"S_REC": s_rec, "THREADS": cand['threads'], "QUANT": quant, "KV_ID": kv_id, "HEAD_DIM": hd, "LB": lb, "KERNEL_NAME": kernel_name, "KV_PARAMS": kv_params, "PART_PARAMS": part_params, "TARGS": targs})
        )
        return stage1 + red_fn
    return (
        subst_tmpl(_T["attn_swa_single"], {"THREADS": cand['threads'], "QUANT": quant, "KV_ID": kv_id, "HEAD_DIM": hd, "LB": lb, "KERNEL_NAME": kernel_name, "KV_PARAMS": kv_params, "OUT_PARAMS": out_params, "TARGS": targs})
    )


_QTIP_SPECS: dict[str, tuple[int, int]] = {
    "qtip_hyb_2b": (0, 2), "qtip_hyb_3b": (0, 3), "qtip_hyb_4b": (0, 4),
    "qtip_3inst_2b": (1, 2), "qtip_3inst_3b": (1, 3), "qtip_3inst_4b": (1, 4),
    "xor_trellis_2b": (2, 2), "xor_trellis_3b": (2, 3), "xor_trellis_4b": (2, 4),
}
_AQLM_SPECS: dict[str, tuple[int, int]] = {
    "aqlm_2cb_1p5b": (0, 0), "aqlm_2cb_2b": (0, 1),
    "vptq_res_1p5b": (1, 0), "vptq_res_2b": (1, 1),
}
_IK_VARIANTS: dict[str, int] = {
    "iq1_kt": 0, "iq2_kt": 1, "iq3_kt": 2, "iq4_kt": 3, "iq3_nt": 4, "iq4_nt": 5, "formau1": 6,
}
_EXL3_HALF_SPECS: dict[str, tuple[int, int]] = {
    "exl3_half_mcg_1p5b": (1, 3), "exl3_half_mcg_2p5b": (1, 5),
    "exl3_half_mcg_3p5b": (1, 7), "exl3_half_mcg_4p5b": (1, 9),
    "exl3_half_mul1_1p5b": (2, 3), "exl3_half_mul1_2p5b": (2, 5),
    "exl3_half_mul1_3p5b": (2, 7), "exl3_half_mul1_4p5b": (2, 9),
}


def _render_pareto_r9_wrapper(op: str, quant: str, kernel_name: str, cand: dict[str, Any], lb: str) -> str:
    th = int(cand["threads"])
    bm = int(cand.get("bm") or 8)
    m_tiles = max(1, bm // 8)
    stg = int(cand.get("stages") or 3)
    dyn_smem = int(cand.get("dyn_smem_bytes") or 56320)
    is_gemv = op == "gemv"
    if quant in ("int6_g128_peel", "int7_g128_peel"):
        pm = 6 if quant == "int6_g128_peel" else 7
        tk = "r9_int67_peel_gemv" if is_gemv else "r9_int67_peel_imma"
        return subst_tmpl(
            _T[tk],
            {"THREADS": th, "LB": lb, "KERNEL_NAME": kernel_name, "PEEL_MODE": pm, "BM": bm, "BM_M1": bm - 1, "STAGES": stg, "DYN_SMEM": dyn_smem},
        )
    if quant.startswith("w8_w4_ksplit"):
        tk = "r9_w8_w4_ksplit_gemv" if is_gemv else "r9_w8_w4_ksplit_imma"
        return subst_tmpl(_T[tk], {"THREADS": th, "LB": lb, "KERNEL_NAME": kernel_name, "BM": bm, "BM_M1": bm - 1})
    if quant in _AQLM_SPECS:
        km, kr = _AQLM_SPECS[quant]
        tk = "r9_aqlm_vptq_gemv" if is_gemv else "r9_aqlm_vptq_imma"
        return subst_tmpl(
            _T[tk],
            {"THREADS": th, "LB": lb, "KERNEL_NAME": kernel_name, "QUANT": quant, "AQLM_MODE": km, "AQLM_RATE": kr, "M_TILES": m_tiles, "BM": bm, "BM_M1": bm - 1},
        )
    if quant in ("e8_nestquant_2b", "e8_nestquant_3b"):
        kb = 2 if quant == "e8_nestquant_2b" else 3
        w_decl = "const uint32_t* __restrict__ w_packed"
        call = (
            f"gpu_triage_cg::lattice_e8_gemv_ue8m7_impl<{kb}, {th}>(w_packed, row_scales, x_i8, d_out_q, d_out_scales, x_scales[0], n_dim, k_dim);"
            if is_gemv else
            f"gpu_triage_cg::lattice_e8_imma_ue8m7_impl<{kb}, {m_tiles}, {th}>(w_packed, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);"
        )
    elif quant == "leech24_g24_2b":
        w_decl = "const uint64_t* __restrict__ w_packed"
        call = (
            f"gpu_triage_cg::lattice_leech24_gemv_ue8m7_impl<{th}>(w_packed, row_scales, x_i8, d_out_q, d_out_scales, x_scales[0], n_dim, k_dim);"
            if is_gemv else
            f"gpu_triage_cg::lattice_leech24_imma_ue8m7_impl<{m_tiles}, {th}>(w_packed, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);"
        )
    elif quant in _QTIP_SPECS:
        kf, kb = _QTIP_SPECS[quant]
        w_decl = "const uint32_t* __restrict__ w_tiles"
        call = (
            f"gpu_triage_cg::qtip_trellis_gemv_ue8m7_impl<{kf}, {kb}, {th}>(w_tiles, row_scales, x_i8, d_out_q, d_out_scales, x_scales[0], n_dim, k_dim);"
            if is_gemv else
            f"gpu_triage_cg::qtip_trellis_imma_ue8m7_impl<{kf}, {kb}, {m_tiles}>(w_tiles, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);"
        )
    elif quant in _IK_VARIANTS:
        kv = _IK_VARIANTS[quant]
        w_decl = "const uint32_t* __restrict__ w_blocks"
        call = (
            f"gpu_triage_cg::ik_trellis_gemv_ue8m7_impl<{kv}, {th}>(w_blocks, row_scales, x_i8, d_out_q, d_out_scales, x_scales[0], n_dim, k_dim);"
            if is_gemv else
            f"gpu_triage_cg::ik_trellis_imma_ue8m7_impl<{kv}, {m_tiles}>(w_blocks, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);"
        )
    else:
        cb, two_k = _EXL3_HALF_SPECS[quant]
        w_decl = "const uint8_t* __restrict__ w_base"
        rb = f"const int row_bytes = (k_dim >> 4) * {two_k}; "
        call = (
            f"{rb}gpu_triage_cg::exl3_half_gemv_ue8m7_impl<{cb}, {two_k}, {th}>(w_base, row_scales, x_i8, d_out_q, d_out_scales, x_scales[0], n_dim, k_dim, row_bytes);"
            if is_gemv else
            f"{rb}gpu_triage_cg::exl3_half_imma_ue8m7_impl<{cb}, {two_k}, {m_tiles}, {th}>(w_base, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim, row_bytes);"
        )
    tk = "r9_rowscale_gemv" if is_gemv else "r9_rowscale_imma"
    return subst_tmpl(
        _T[tk],
        {"THREADS": th, "LB": lb, "KERNEL_NAME": kernel_name, "QUANT": quant, "W_PTR_DECL": w_decl, "CALL_STMT": call, "BM": bm, "BM_M1": bm - 1},
    )


def render_ops_wrapper(
    op: str,
    sm_num: int,
    quant: str | None,
    epilogue: str | None,
    kernel_name: str,
    policy_struct: str,
    cand: dict[str, Any],
    *,
    pinfo: dict[str, Any],
    split_active: bool,
    lb: str,
) -> str | None:
    if op in ("gemv", "imma") and str(quant) in PARETO_R9_QUANTS:
        return _render_pareto_r9_wrapper(op, str(quant), kernel_name, cand, lb)
    if op == "sublayer_l2" and (
        str(quant) in ("svd_residual_vx", "svd_residual_uz_add", "bmf_bitpack_x", "bmf_bmma_gemm", "bmf_epi_ue8m7")
        or str(quant).startswith("req_rt_")
    ):
        q_l2 = str(quant)
        if q_l2 == "bmf_bmma_gemm":
            isa_m = 1 if sm_num == 75 else (2 if 80 <= sm_num <= 89 else (3 if sm_num == 90 else 0))
            return subst_tmpl(_T["sublayer_bmf_bmma_gemm"], {"THREADS": cand["threads"], "LB": lb, "KERNEL_NAME": kernel_name, "ISA_MODE": isa_m})
        return subst_tmpl(_T[f"sublayer_{q_l2}"], {"THREADS": cand["threads"], "LB": lb, "KERNEL_NAME": kernel_name})
    if op == "gemv" and str(quant) == "nvfp4" and str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32") == "i8_ue8m7":
        return subst_tmpl(
            _T["gemv_nvfp4_i8_ue8m7"],
            {"THREADS": cand["threads"], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct},
        )
    if op == "attn_prefill":
        if str(quant) == "dp4a_flash_prefill":
            w_cta = cand["threads"] // 32
            sf = str(cand.get("scale_fmt") or pinfo.get("scale_fmt") or "ue8m7")
            sc_ty = f"gpu_triage_cg::AttnScale{pascal_suffix(sf)}"
            return (
                subst_tmpl(_T["attn_prefill_dp4a_flash"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "HEAD_DIM": cand.get('head_dim', 128), "SCALE_FMT": sf, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "SCALE_TYPE": sc_ty})
            )
        if str(quant) in ATTN_PREFILL_BIDIR_MODES:
            b_mode = {"flash_bidir_varlen": 0, "flash_state_no_q": 1, "flash_state_all_q": 2}[str(quant)]
            w_cta = cand["threads"] // 32
            note = {0: "FULL_BIDIR", 1: "STATE_NO_Q (prefix-fork)", 2: "STATE_ALL_Q (prefix+causal)"}[b_mode]
            return (
                subst_tmpl(_T["attn_prefill_bidir"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "MODE_NOTE": note, "HEAD_DIM": cand.get('head_dim', 128), "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "BIDIR_MODE": b_mode})
            )
        p_mode = {"flash_i8": 0, "swa_i8": 1, "mla_i8": 2, "flash_s4": 3}[str(quant)]
        q_cta = (cand["threads"] // 32) * 4
        qk_op = "gpu_triage_cg::PrefillQkS4" if p_mode == 3 else "gpu_triage_cg::PrefillQkS8"
        io_now = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
        is_fa2_d64 = (p_mode == 0 and io_now != "i8_ue8m7" and int(cand.get("head_dim") or pinfo.get("head_dim") or 64) == 64)
        fast_op = "gpu_triage_cg::PrefillFastD64" if is_fa2_d64 else "gpu_triage_cg::PrefillFastNone"
        note = "Pure-INT Tiled FlashPrefill IMMA.16864.S4 QK + IMMA.16832.U8.S8 PV" if p_mode == 3 else "Pure-INT Tiled FlashPrefill IMMA.16832 (U8.S8 PV)"
        ap_tmpl = "attn_prefill_imma_i8" if io_now == "i8_ue8m7" else "attn_prefill_imma"
        return (
            subst_tmpl(_T[ap_tmpl], {"W_CTA_M1": q_cta - 1, "W_CTA": q_cta, "THREADS": cand['threads'], "MODE_NOTE": note, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "PREFILL_MODE": p_mode, "QK_OP": qk_op, "FAST_OP": fast_op})
        )
    if op == "attn_verify":
        if str(quant) in ATTN_MLA_SWA_MODES:
            return render_mla_swa_wrapper(
                str(quant), kernel_name, policy_struct, cand, pinfo=pinfo, split_active=split_active, lb=lb, sm_num=sm_num
            )
        if str(quant) == "retrieve_2stage":
            return (
                subst_tmpl(_T["attn_verify_retrieve_2stage"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if str(quant) == "dsa_indexer":
            impl_fn = "dsa_lightning_indexer_imma_impl" if sm_num >= 80 else "dsa_lightning_indexer_impl"
            return (
                subst_tmpl(_T["attn_verify_dsa_indexer"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IMPL_FN": impl_fn})
            )
        if str(quant) in ATTN_VERIFY_PARITY_MAP:
            kv_id = ATTN_VERIFY_PARITY_MAP[str(quant)]
            kb, vb = ATTN_KV_SPECS[kv_id][0], ATTN_KV_SPECS[kv_id][1]
            sf = str(cand.get("scale_fmt") or pinfo.get("scale_fmt") or "ue8m7")
            is_imma = str(quant) == "k5v5_imma_verify"
            sc_ty = f"gpu_triage_cg::AttnScale{pascal_suffix(sf)}"
            is_i8 = str(quant) in ("k5v5_paged_verify", "k5v5_imma_verify") and str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32") == "i8_ue8m7"
            out_ty = "gpu_triage_cg::VerifyOutI8" if is_i8 else "gpu_triage_cg::VerifyOutFp32"
            if is_imma:
                call_s1 = f"gpu_triage_cg::attn_verify_k5v5_imma_impl<gpu_triage_cg::{policy_struct}, {sc_ty}, {out_ty}>"
                g_expr = "(n_kv_heads, n_splits, (n_tok * gqa + 15) / 16)"
            else:
                use_paged_imma = (
                    sm_num >= 80
                    and int(cand.get("use_paged_4k") or 0) == 1
                    and int(cand.get("head_dim") or 128) == 128
                    and int(cand.get("page_tokens") or 32) == 32
                    and int(cand.get("threads") or 128) == 256
                )
                fn_s1 = "attn_verify_paged_imma32_stage1_impl" if use_paged_imma else "attn_verify_paged_stage1_impl"
                call_s1 = f"gpu_triage_cg::{fn_s1}<gpu_triage_cg::{policy_struct}, gpu_triage_cg::KvBits{pascal_suffix(kb)}, gpu_triage_cg::KvBits{pascal_suffix(vb)}, {sc_ty}, {out_ty}>"
                g_expr = "(n_kv_heads, n_splits, 1)"
            if split_active:
                wp = pinfo.get("wave_plan") or {}
                s_rec = int(wp.get("n_splits") or 1)
                w_cta = cand["threads"] // 32
                red_note = (
                    "Zero-FP32 int8x4+UE8M7 deterministic merge"
                    if is_i8
                    else "0 ATOM/RED deterministic merge"
                )
                red_out_params = (
                    "    uint32_t* __restrict__ d_out_q,\n    uint16_t* __restrict__ d_out_scales,\n"
                    if is_i8
                    else (
                        "    // FP32_BOUNDARY(reason=host_boundary, proof=Merged verify FP32 output [T, H_q, D]; 4*T*H*D bytes)\n"
                        "    float* __restrict__ out_f32,\n"
                    )
                )
                out_args = "d_out_q, d_out_scales" if is_i8 else "out_f32, nullptr"
                stage1 = (
                    subst_tmpl(_T["attn_verify_paged_splitkv_stage1"], {"VP_IN_PARAMS": _T["verify_paged_in_params"], "GRID_EXPR": g_expr, "S_REC": s_rec, "THREADS": cand['threads'], "KV_ID": kv_id, "KV_PACK": cand.get('kv_pack'), "SCALE_FMT": sf, "PART_DTYPE": pinfo.get('part_dtype', 'fp32'), "LB": lb, "KERNEL_NAME": kernel_name, "CALL_S1": call_s1})
                )
                stage2 = (
                    subst_tmpl(_T["attn_verify_paged_splitkv_reduce"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "RED_NOTE": red_note, "RED_OUT_PARAMS": red_out_params, "OUT_OP": out_ty, "OUT_ARGS": out_args})
                )
                return stage1 + stage2
            sgl_tmpl = "attn_verify_paged_single_i8" if is_i8 else "attn_verify_paged_single"
            return (
                subst_tmpl(_T[sgl_tmpl], {"VP_IN_PARAMS": _T["verify_paged_in_params"], "GRID_EXPR": g_expr.replace('n_splits', '1'), "THREADS": cand['threads'], "KV_ID": kv_id, "KV_PACK": cand.get('kv_pack'), "SCALE_FMT": sf, "LB": lb, "KERNEL_NAME": kernel_name, "CALL_S1": call_s1})
            )
        v_mode = {"q8_verify": 0, "k5v5_verify": 1, "k5v4_verify": 2, "k4v4_verify": 3, "bmma_prefilter": 4}[str(quant)]
        w_cta = cand["threads"] // 32
        bmma_ty = "gpu_triage_cg::VerifyBmmaXor" if int(cand.get("bmma_mode", 0)) == 1 else ("gpu_triage_cg::VerifyBmmaAnd" if int(cand.get("bmma_mode", 0)) == 2 else "gpu_triage_cg::VerifyBmmaSwar")
        if split_active:
            wp = pinfo.get("wave_plan") or {}
            s_rec = int(wp.get("n_splits") or 1)
            stage1 = (
                subst_tmpl(_T["attn_verify_multi_splitkv_stage1"], {"VMT_IN_PARAMS": _T["verify_multi_in_params"], "W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "S_REC": s_rec, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "VERIFY_MODE": v_mode, "BMMA_TYPE": bmma_ty})
            )
            stage2 = (
                subst_tmpl(_T["attn_verify_multi_splitkv_reduce"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
            return stage1 + stage2
        return (
            subst_tmpl(_T["attn_verify_multi_single"], {"VMT_IN_PARAMS": _T["verify_multi_in_params"], "W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "VERIFY_MODE": v_mode, "BMMA_TYPE": bmma_ty})
        )
    if op == "gdn_ssm":
        if quant == "mamba2_ssd_chunk_scan":
            w_cta = cand["threads"] // 32
            return (
                subst_tmpl(_T["gdn_mamba2_ssd_chunk_scan"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("wy_chunk", "wy_chunk_ozaki2"):
            fn_wy = "GdnWyModeOzaki2" if quant == "wy_chunk_ozaki2" else "GdnWyModeF32"
            note_wy = "Pure-INT Q10.21 Ozaki-2 dp4a WY Binary Block Inversion + split-dv V-mul" if quant == "wy_chunk_ozaki2" else "Gate-factored log-depth WY Binary Block Inversion + split-dv V-mul"
            return (
                subst_tmpl(_T["gdn_wy_chunk"], {"THREADS": cand['threads'], "WY_NOTE": note_wy, "LB": lb, "KERNEL_NAME": kernel_name, "WY_MODE_TYPE": fn_wy, "POLICY_STRUCT": policy_struct})
            )
        if quant == "deferred_rollback":
            dk_g = int(cand.get("dk_group") or 1)
            gy_expr = f"(dim * {dk_g} + {cand['threads'] - 1}) / {cand['threads']}" if dk_g > 1 else f"(dim + {cand['threads'] - 1}) / {cand['threads']}"
            return (
                subst_tmpl(_T["gdn_deferred_rollback"], {"GRID_Y_EXPR": gy_expr, "THREADS": cand['threads'], "DK_GROUP": dk_g, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "kda_decode":
            return (
                subst_tmpl(_T["gdn_kda_decode"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["gdn_recurrent_step"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "moe_gemm":
        w_cta = cand["threads"] // 32
        if quant == "router_plan_last_cta":
            return (
                subst_tmpl(_T["moe_router_plan_last_cta"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "bucket_slots":
            return (
                subst_tmpl(_T["moe_bucket_slots"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "gather_basis_quant":
            return (
                subst_tmpl(_T["moe_gather_basis_quant"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "scatter_weighted":
            return (
                subst_tmpl(_T["moe_scatter_weighted"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "moe_vram_ring_stream":
            return subst_tmpl(
                _T["moe_vram_ring_stream"],
                {"W_CTA_M1": 31, "W_CTA": 32, "THREADS": cand["threads"], "LAUNCH_BOUNDS": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct},
            )
        use_imma = int(cand.get("use_imma") or 0)
        fn = "moe_gemm_cold_stream_impl" if quant == "cold_stream" else ("moe_gemm_resident_imma_impl" if use_imma else "moe_gemm_resident_impl")
        gx_expr = "(n_dim + 63) / 64" if use_imma else f"(n_dim + {w_cta - 1}) / {w_cta}"
        note_m = "Tiled 32x64x64 2-stage cp.async IMMA.16832.S8 warp-ballot MoE" if use_imma else "Inline 2-ballot dedup MoE"
        return (
            subst_tmpl(_T["moe_gemm_dispatch"], {"GRID_X_EXPR": gx_expr, "THREADS": cand['threads'], "MOE_NOTE": note_m, "LB": lb, "KERNEL_NAME": kernel_name, "IMPL_FN": fn, "POLICY_STRUCT": policy_struct})
        )
    if op == "sublayer_l2":
        if quant == "ring_poll_ctrl":
            return (
                subst_tmpl(_T["sublayer_ring_poll_ctrl"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name})
            )
        if quant == "ring_commit_ctrl":
            return (
                subst_tmpl(_T["sublayer_ring_commit_ctrl"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name})
            )
        if quant == "cuda_graph_while":
            return (
                subst_tmpl(_T["sublayer_cuda_graph_while"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name})
            )
        if quant == "gate_up_act_i8out":
            return (
                subst_tmpl(_T["sublayer_gate_up_act_i8out"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        io_dtype = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
        tmpl_k = "sublayer_down_resadd_norm_i8" if io_dtype == "i8_ue8m7" else "sublayer_rmsnorm_qkv"
        return (
            subst_tmpl(_T[tmpl_k], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "embed":
        if quant == "engram_lookup_gate":
            return (
                subst_tmpl(_T["embed_engram_lookup_gate"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        io_dtype = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
        out_ty = f"gpu_triage_cg::EmbedOut{pascal_suffix(io_dtype)}"
        if io_dtype == "fp32":
            y_params = (
                _T["embed_f32_out_params"]
            )
        elif io_dtype == "i16_ue8m7":
            y_params = (
                "    uint2* __restrict__ y_out,\n"
                "    uint16_t* __restrict__ y_scales,\n"
            )
        else:
            y_params = (
                "    uint32_t* __restrict__ y_out,\n"
                "    uint16_t* __restrict__ y_scales,\n"
            )
        return (
            subst_tmpl(_T["embed_lookup"], {"THREADS": cand['threads'], "IO_DTYPE": io_dtype, "LB": lb, "KERNEL_NAME": kernel_name, "Y_OUT_PARAMS": y_params, "POLICY_STRUCT": policy_struct, "OUT_TY": out_ty})
        )
    if op == "sample":
        if quant == "diffusion_unmask_step":
            return (
                subst_tmpl(_T["sample_diffusion_unmask_step"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["sample_topk_topp"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "spec_ctrl":
        return subst_tmpl(
            _T["spec_accept_reject"],
            {"THREADS": cand["threads"], "LAUNCH_BOUNDS": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct},
        )
    if op == "vision":
        if quant == "patch_embed_conv":
            return (
                subst_tmpl(_T["vision_patch_embed_conv"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "mrope_2d":
            return (
                subst_tmpl(_T["vision_mrope_2d"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["vision_spatial_merge"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "collective":
        if quant == "allreduce_1shot_2shot":
            return (
                subst_tmpl(_T["collective_allreduce_1shot_2shot"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["collective_allgather_rs"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "train_bwd":
        w_cta = cand["threads"] // 32
        if quant == "ozaki2_crt_gemm":
            return (
                subst_tmpl(_T["train_bwd_ozaki2_crt_gemm"], {"W_CTA_X8_M1": w_cta * 8 - 1, "W_CTA_X8": w_cta * 8, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "ozaki3_gemm":
            return (
                subst_tmpl(_T["train_bwd_ozaki3_gemm"], {"W_CTA_X8_M1": w_cta * 8 - 1, "W_CTA_X8": w_cta * 8, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "fp8_bwd_2lvl":
            if split_active:
                wp = pinfo.get("wave_plan") or {}
                s_rec = int(wp.get("n_splits") or 1)
                stage1 = (
                    subst_tmpl(_T["train_bwd_fp8_2lvl_splitk_stage1"], {"S_REC": s_rec, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
                stage2 = (
                    subst_tmpl(_T["train_bwd_fp8_2lvl_splitk_reduce"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
                )
                return stage1 + stage2
            return (
                subst_tmpl(_T["train_bwd_fp8_2lvl_single"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "rmsnorm_bwd":
            return (
                subst_tmpl(_T["train_bwd_rmsnorm"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "THREADS_M1": cand['threads'] - 1})
            )
        if quant == "rope_bwd":
            return (
                subst_tmpl(_T["train_bwd_rope"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "swiglu_bwd":
            return (
                subst_tmpl(_T["train_bwd_swiglu"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "sqrelu_bwd":
            return (
                subst_tmpl(_T["train_bwd_sqrelu"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "flash_attn_bwd":
            return (
                subst_tmpl(_T["train_bwd_flash_attn"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "gdn_bwd":
            return (
                subst_tmpl(_T["train_bwd_gdn"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "trit5_bwd_dx":
            return (
                subst_tmpl(_T["train_bwd_trit5_dx"], {"W_CTA_X20_M1": w_cta * 20 - 1, "W_CTA_X20": w_cta * 20, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "lora_fused_gemm":
            return (
                subst_tmpl(_T["train_bwd_lora_fused_gemm"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "conv1d_bwd":
            return (
                subst_tmpl(_T["train_bwd_conv1d"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "embed_bwd":
            return (
                subst_tmpl(_T["train_bwd_embed"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["train_bwd_generic_dx"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "train_opt":
        if quant == "lion_fused":
            return (
                subst_tmpl(_T["train_opt_lion_fused"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "grad_norm_clip":
            return (
                subst_tmpl(_T["train_opt_grad_norm_clip"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "adamw_q7_24":
            return (
                subst_tmpl(_T["train_opt_adamw_q7_24"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "adamw_8bit_ue8m7":
            w_cta = cand["threads"] // 32
            return (
                subst_tmpl(_T["train_opt_adamw_8bit_ue8m7"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["train_opt_adamw_fp32_master"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "rung_isa":
        w_cta = cand["threads"] // 32
        if quant == "dp4a_4row":
            return (
                subst_tmpl(_T["rung_isa_dp4a_4row"], {"W_CTA_M1": w_cta - 1, "W_CTA": w_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant == "hmma_884":
            return (
                subst_tmpl(_T["rung_isa_hmma_884"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant == "imma_8816_s8":
            return (
                subst_tmpl(_T["rung_isa_imma_8816_s8"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant == "imma_8832_s4":
            return (
                subst_tmpl(_T["rung_isa_imma_8832_s4"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "bmma_88128_xor":
            return (
                subst_tmpl(_T["rung_isa_bmma_88128_xor"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "BMMA_PARAMS": _T["rung_bmma_params"], "POLICY_STRUCT": policy_struct})
            )
        if quant == "bmma_168256_and":
            return (
                subst_tmpl(_T["rung_isa_bmma_168256_and"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "BMMA_PARAMS": _T["rung_bmma_params"], "POLICY_STRUCT": policy_struct})
            )
        if quant == "wgmma_fp8_ws":
            return (
                subst_tmpl(_T["rung_isa_wgmma_fp8_ws"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_U8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant == "wgmma_s8_tma":
            return (
                subst_tmpl(_T["rung_isa_wgmma_s8_tma"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant == "tcgen05_s8_tma":
            return (
                subst_tmpl(_T["rung_isa_tcgen05_s8_tma"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("tcgen05_utcimma", "tcgen05_utcomma_fp4"):
            is_fp4 = "true" if quant == "tcgen05_utcomma_fp4" else "false"
            io_d = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
            t_key = "rung_isa_tcgen05_utc_i8" if (quant == "tcgen05_utcomma_fp4" and io_d == "i8_ue8m7") else "rung_isa_tcgen05_utc"
            return (
                subst_tmpl(_T[t_key], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IS_FP4": is_fp4})
            )
        if quant in ("omma_sf_nvfp4", "omma_sf_mxfp4"):
            is_nv = "true" if quant == "omma_sf_nvfp4" else "false"
            cap_note = " | EXPERIMENTAL_CAPMERC_E0M3(scale_vec::4X; dual-patch .nv.capmerc+.text)" if pinfo.get("experimental_capmerc_e0m3") else ""
            io_d = str(cand.get("io_dtype") or pinfo.get("io_dtype") or "fp32")
            t_key = "rung_isa_omma_sf_i8" if (quant in ("omma_sf_nvfp4", "omma_sf_mxfp4") and io_d == "i8_ue8m7") else "rung_isa_omma_sf"
            return (
                subst_tmpl(_T[t_key], {"THREADS": cand['threads'], "CAP_NOTE": cap_note, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "IS_NVFP4": is_nv})
            )
        return (
            subst_tmpl(_T["rung_isa_imma_16832_s8"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "RG_PARAMS": _RG_I8_PARAMS, "POLICY_STRUCT": policy_struct})
        )
    if op == "repack":
        if quant == "flat_k16b":
            return (
                subst_tmpl(_T["repack_flat_k16b"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "w8a8_g128":
            warps_cta = cand["threads"] // 32
            return (
                subst_tmpl(_T["repack_w8a8_g128"], {"WARPS_CTA": warps_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "ozaki2_soa":
            warps_cta = cand["threads"] // 32
            return (
                subst_tmpl(_T["repack_ozaki2_soa"], {"WARPS_CTA": warps_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "k5v5_split":
            warps_cta = cand["threads"] // 32
            return (
                subst_tmpl(_T["repack_k5v5_split"], {"WARPS_CTA": warps_cta, "THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("q4_0_r8", "q2_x8_block"):
            sh = 5 if quant == "q4_0_r8" else 6
            return (
                subst_tmpl(_T["repack_block_r8"], {"SHIFT_BITS": sh, "THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "QUANT": quant, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("planar_u4_p1", "planar_u4_p2", "planar_u4_p3", "planar_u4_p4"):
            planes = int(str(quant)[-1])
            return (
                subst_tmpl(_T["repack_planar_u4"], {"THREADS_M1": cand['threads'] - 1, "THREADS": cand['threads'], "PLANES": planes, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant in ("planar_scales_u8", "planar_scales_u16"):
            elem_t = "uint8_t" if quant == "planar_scales_u8" else "uint16_t"
            return (
                subst_tmpl(_T["repack_planar_scales"], {"THREADS": cand['threads'], "ELEM_TYPE": elem_t, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        if quant == "tile_page4k":
            return (
                subst_tmpl(_T["repack_tile_page4k"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
            )
        return (
            subst_tmpl(_T["repack_generic"], {"THREADS": cand['threads'], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct})
        )
    if op == "dequant_tile":
        q_s = str(quant)
        dec_map = {
            "bf16": "gpu_triage_cg::DequantFp16Bf16<true>",
            "fp16": "gpu_triage_cg::DequantFp16Bf16<false>",
            "fp8_e4m3_b128": "gpu_triage_cg::DequantFp8E4m3B128",
            "mxfp8": "gpu_triage_cg::DequantMxfp8",
            "int8_row": "gpu_triage_cg::DequantInt8Row",
            "q8_0": "gpu_triage_cg::DequantStreamBlk<34, true>",
            "mxfp6_e2m3": "gpu_triage_cg::DequantStreamBlk<25, false>",
            "q6_k": "gpu_triage_cg::DequantQ6KU32",
            "nvfp4": "gpu_triage_cg::DequantNvfp4",
            "mxfp4": "gpu_triage_cg::DequantK32FourBit<0>",
            "int4_g128": "gpu_triage_cg::DequantK32FourBit<1>",
            "q4_0": "gpu_triage_cg::DequantK32FourBit<2>",
            "q4_k": "gpu_triage_cg::DequantGgufElem<gpu_triage_cg::GgufQ4K>",
            "dict4d_sym64_12b": "gpu_triage_cg::DequantVdictSym6412b",
            "tq1_0": "gpu_triage_cg::DequantTq10U32",
            "trit5": "gpu_triage_cg::DequantGgufElem<gpu_triage_cg::GgufTrit5>",
            "q1_0_g128": "gpu_triage_cg::DequantGgufElem<gpu_triage_cg::GgufQ10G128>",
        }
        if q_s in dec_map:
            dec_ty = dec_map[q_s]
        elif q_s in FITQ2_SPECS:
            fam_i, vec, bits_l, shift_k, wc, wf, fb, fs, fd, c256, u_hex, _bpw = FITQ2_SPECS[q_s]
            fam_ty = "gpu_triage_cg::Fitq2Fam" + pascal_suffix(_FITQ2_FAM_NAMES[fam_i])
            dec_ty = f"gpu_triage_cg::DequantFitq2<{fam_ty}, {vec}, {bits_l}, {shift_k}, {wc}, {wf}, {fb}, {fs}, {fd}, {c256}, 0x{u_hex:08X}u>"
        elif q_s in EXL3_BITS:
            dec_ty = f"gpu_triage_cg::DequantExl3Bytesum<{EXL3_BITS[q_s]}>"
        else:
            raise ValueError(f"Unsupported dequant_tile mode `{q_s}`")
        return subst_tmpl(
            _T["dequant_tile_dispatch"],
            {"THREADS": cand["threads"], "QUANT": q_s, "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct, "DECODE_TYPE": dec_ty},
        )
    if op == "block_ldlq":
        q_s = str(quant)
        tmpl_key = f"ldlq_{q_s}_dispatch"
        if tmpl_key not in _T:
            raise ValueError(f"Unsupported block_ldlq mode `{q_s}`")
        return subst_tmpl(
            _T[tmpl_key],
            {"THREADS": cand["threads"], "LB": lb, "KERNEL_NAME": kernel_name, "POLICY_STRUCT": policy_struct},
        )
    return None
