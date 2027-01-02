"""Declarative TOML-driven `@section` selection per op/quant/rung (zero hardcoded `@section` tags)."""
from __future__ import annotations

from typing import Any

from ..codegen_policy import (
    ATTN_KV_SPECS,
    ATTN_MLA_SWA_KV_MAP,
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_BIDIR_MODES,
    ATTN_VERIFY_PARITY_MAP,
    EXL3_QUANTS,
    EXT_GEMV_QUANTS,
    FITQ2_QUANTS,
    FITQ2_SPECS,
    GGUF_QUANTS,
    MODERN_GEMV_QUANTS,
    VDICT_QUANTS,
)
from ..config_loader import load_kernel_wiring_cfg
from .constants import _FITQ2_FAM_NAMES

_KW = load_kernel_wiring_cfg()
_DIRECT_ROUTES: dict[str, dict[str, Any]] = _KW["direct_routes"]
_EXT_GEMV_GROUPS: dict[str, frozenset[str]] = {
    str(k): frozenset(str(x) for x in v) for k, v in _KW["ext_gemv_section_groups"].items()
}
_EXT_GEMV_LEAF: dict[str, str] = {str(k): str(v) for k, v in _KW["ext_gemv_leaf_section"].items()}
_CLASSIC_GEMV = _KW["classic_gemv_routes"]
_MODERN_GEMV = _KW["modern_gemv_routes"]
_GGUF_GEMV = _KW["gguf_gemv_routes"]
_GGUF_IMMA = _KW["gguf_imma_routes"]
_ENGINE_STATIC = _KW["engine_static_routes"]
_PLANAR_IMMA = _KW["planar_imma_routes"]
_NORM_QUANT = _KW["norm_quant_routes"]
_SWAPAB_W = _KW["swapab_w_routes"]
_VDICT_SWAPAB = _KW["vdict_swapab_routes"]
_S4_W = _KW["s4_w_routes"]
_CLASSIC_IMMA = _KW["classic_imma_routes"]
_OUT_EPI_ACT = _KW["out_epi_act_section"]
_OP_SECS = _KW["op_section_sets"]
_SW_EPI = _KW["swapab_epilogue_sections"]
_DYN_PREF = _KW["dynamic_section_prefixes"]
_POL_LISTS = _KW["wiring_policy_lists"]
_W_CUH = _KW["wiring_cuh"]
_PARETO_R9_BY_QUANT: dict[str, dict[str, Any]] = {
    str(q): fam
    for fam in (_KW.get("pareto_r9_families") or {}).values()
    for q in fam["quants"]
}


def _pairs(rows: list[Any]) -> list[tuple[str, str]]:
    return [(str(s[0]), str(s[1])) for s in rows]


def _sset(key: str) -> list[tuple[str, str]]:
    return _pairs(_OP_SECS[key])


def _esec(key: str) -> list[tuple[str, str]]:
    return _pairs(_SW_EPI[key])


def _dyn(key: str, suffix: str = "") -> tuple[str, str]:
    cuh, pref = _DYN_PREF[key]
    return (str(cuh), f"{pref}{suffix}")


def _mla_swa_section_specs(quant: str, scale_fmt: str, fast_exp: str, split_active: bool, sm_num: int = 89) -> list[tuple[str, str]]:
    use_mla_imma = quant == "mla_decode" and sm_num >= 80
    secs: list[tuple[str, str]] = [
        _dyn("attn_scale", scale_fmt),
        *_sset("mla_swa_exp_cw" if (fast_exp == "cody_waite" and not use_mla_imma) else "mla_swa_exp_hw"),
    ]
    if quant != "mla_decode":
        kv_id = ATTN_MLA_SWA_KV_MAP[quant]
        kb, vb = ATTN_KV_SPECS[kv_id][0], ATTN_KV_SPECS[kv_id][1]
        secs.extend([*_sset("mla_swa_kv_struct"), _dyn("attn_bits", kb)])
        if vb != kb:
            secs.append(_dyn("attn_bits", vb))
    if (not use_mla_imma) or split_active:
        secs.extend(_sset("mla_swa_merge"))
    if split_active:
        secs.extend(_sset("mla_swa_split"))
    if use_mla_imma:
        secs.extend(_sset("mla_swa_tail_mla_imma"))
    else:
        secs.extend(_sset("mla_swa_tail_mla" if quant == "mla_decode" else "mla_swa_tail_other"))
    return secs


def _swapab_epilogue_secs(
    out_epi: str | None, io_dtype: str, part_dtype: str, split_active: bool, *, is_s4: bool = False,
) -> list[tuple[str, str]]:
    if split_active:
        if (not is_s4) and part_dtype != "fp32":
            out = [*_esec("res_ue8m7_base"), _dyn("swapab_res", part_dtype)]
            if io_dtype != part_dtype:
                out.append(_dyn("swapab_res", io_dtype))
            out.extend(_esec("fwht_off"))
            if out_epi == "fwht128_out":
                out.extend(_esec("fwht_on"))
            out.extend(_esec("splitk_part_ue8m7"))
            return out
        if is_s4 and out_epi == "silu_i8out":
            return _esec("s4_silu_splitk")
        mid: list[tuple[str, str]] = []
        if is_s4 or io_dtype != "fp32":
            mid.extend(_esec("res_ue8m7_base"))
        mid.append(_dyn("swapab_res", io_dtype))
        mid.extend(_esec("fwht_on" if out_epi == "fwht128_out" else "fwht_off"))
        if is_s4:
            return [*_esec("splitk_part_plain"), *mid, *_esec("splitk_reduce_plain")]
        return [*mid, *_esec("splitk_part_plain"), *_esec("splitk_reduce_plain")]
    if is_s4 and out_epi == "silu_i8out":
        return _esec("s4_silu_direct")
    if out_epi in _OUT_EPI_ACT:
        return [*_esec("staged_helper"), (str(_W_CUH["swapab"]), str(_OUT_EPI_ACT[out_epi])), *_esec("act_i8out_tail")]
    if out_epi == "argmax_partial":
        return _esec("argmax_partial")
    if out_epi in ("fwht128_out", "resadd") or io_dtype != "fp32":
        out = _esec("res_ue8m7_base") if io_dtype != "fp32" else []
        out.append(_dyn("swapab_res", io_dtype))
        out.extend(_esec("fwht_on" if out_epi == "fwht128_out" else "fwht_off"))
        out.extend(_esec("fwht128"))
        return out
    return _esec("plain")


def _select_section_specs(plan: dict[str, Any], cand: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ordered `(skel_filename, section_tag)` pairs required for `(plan, cand)`."""
    op, sm_num = plan["op"], int(plan["sm_num"])
    quant, epilogue, engine = plan.get("quant"), plan.get("epilogue"), cand.get("engine")
    out_epi = cand.get("out_epilogue") or plan.get("out_epilogue")
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    part_dtype = str(plan.get("part_dtype") or "fp32")
    kv_pack = str(cand.get("kv_pack") or plan.get("kv_pack") or "planar")
    scale_fmt = str(cand.get("scale_fmt") or plan.get("scale_fmt") or ("f16" if quant in _POL_LISTS["attn_decode_f16_default_quants"] else "ue8m7"))
    fast_exp = str(cand.get("fast_exp") or plan.get("fast_exp") or "hw_ex2")
    anti_licm = bool(cand.get("anti_licm") or plan.get("anti_licm"))
    split_active = bool(plan.get("split_active"))

    if op == "attn_prefill":
        if quant in _POL_LISTS["attn_prefill_dp4a_modes"]:
            return [*_sset("attn_prefill_dp4a_head"), _dyn("attn_scale", scale_fmt), *_sset("attn_prefill_dp4a_tail")]
        if quant in ATTN_PREFILL_BIDIR_MODES:
            return _sset("attn_prefill_bidir_sm80" if sm_num >= 80 else "attn_prefill_bidir_legacy")
        base_k = "attn_prefill_flash_s4" if quant == "flash_s4" else "attn_prefill_flash_s8"
        if base_k == "attn_prefill_flash_s8" and io_dtype != "i8_ue8m7" and quant == "flash_i8" and int((cand or {}).get("head_dim") or plan.get("head_dim") or 64) == 64:
            return _sset("attn_prefill_flash_s8_d64")
        return _sset(f"{base_k}_i8" if io_dtype == "i8_ue8m7" else base_k)

    if op == "attn_verify":
        if quant in ATTN_MLA_SWA_MODES:
            return _mla_swa_section_specs(str(quant), scale_fmt, fast_exp, split_active, sm_num)
        if quant == "retrieve_2stage":
            return _sset("attn_verify_retrieve_2stage")
        if quant == "dsa_indexer":
            return _pairs(_DIRECT_ROUTES["attn_verify.dsa_indexer_imma" if sm_num >= 80 else "attn_verify.dsa_indexer"]["sections"])
        if quant in ATTN_VERIFY_PARITY_MAP:
            kb, vb = ATTN_KV_SPECS[ATTN_VERIFY_PARITY_MAP[str(quant)]][:2]
            v_secs = [*_sset("attn_verify_parity_head"), _dyn("attn_scale", scale_fmt or "ue8m7"), _dyn("attn_bits", kb)]
            if vb != kb:
                v_secs.append(_dyn("attn_bits", vb))
            use_paged_imma = (
                quant != "k5v5_imma_verify"
                and sm_num >= 80
                and int(cand.get("use_paged_4k") or 0) == 1
                and int(cand.get("head_dim") or 128) == 128
                and int(cand.get("page_tokens") or 32) == 32
                and int(cand.get("threads") or 128) == 256
            )
            if quant == "k5v5_imma_verify":
                v_secs.extend(_sset("attn_verify_parity_imma_i8" if io_dtype == "i8_ue8m7" else "attn_verify_parity_imma"))
            elif use_paged_imma:
                v_secs.extend(_sset("attn_verify_parity_paged_imma_i8" if (io_dtype == "i8_ue8m7" and quant == "k5v5_paged_verify") else "attn_verify_parity_paged_imma"))
            elif io_dtype == "i8_ue8m7" and quant == "k5v5_paged_verify":
                v_secs.extend(_sset("attn_verify_parity_paged_i8"))
            else:
                v_secs.extend(_sset("attn_verify_parity_paged"))
            if split_active:
                v_secs.extend(_sset("attn_verify_parity_reduce"))
            return v_secs
        bm = int(cand.get("bmma_mode", 0))
        b_secs = _sset("set_av_bmma_xor" if bm == 1 else "set_av_bmma_and") if bm in (1, 2) else _sset("set_av_bmma_swar")
        return [*b_secs, *_sset("set_av_core"), *(_sset("set_av_splitkv") if split_active else [])]

    direct_key = f"{op}.{quant if quant is not None else epilogue}"
    if direct_key in _DIRECT_ROUTES:
        if direct_key == "sublayer_l2.down_resadd_norm" and io_dtype == "i8_ue8m7":
            direct_key = "sublayer_l2.down_resadd_norm_i8"
        elif direct_key in ("rung_isa.tcgen05_utcomma_fp4", "rung_isa.omma_sf_nvfp4", "rung_isa.omma_sf_mxfp4") and io_dtype == "i8_ue8m7":
            direct_key = f"{direct_key}_i8"
        r_spec = _DIRECT_ROUTES[direct_key]
        out_secs = _pairs(r_spec["sections"])
        if split_active and r_spec.get("split_sections"):
            out_secs.extend(_pairs(r_spec["split_sections"]))
        return out_secs

    if op == "moe_gemm":
        is_imma_moe = quant == "resident_grouped" and int(cand.get("use_imma") or 0)
        secs_m = _sset("moe_gemm_head")
        if not is_imma_moe:
            secs_m.extend(_sset("moe_gemm_non_imma_pre"))
        secs_m.extend(_sset("set_moe_res_imma" if is_imma_moe else ("set_moe_cold" if quant == "cold_stream" else "set_moe_res_dp4a")))
        return secs_m

    if op == "embed":
        head = _sset("embed_quant_helper") if io_dtype != "fp32" else []
        return [*head, _dyn("embed_out", io_dtype), *_sset("embed_tail")]

    if op in ("gemv", "imma") and str(quant) in _PARETO_R9_BY_QUANT:
        fam = _PARETO_R9_BY_QUANT[str(quant)]
        return _pairs(fam["gemv_sections" if op == "gemv" else "imma_sections"])

    if op == "gemv":
        qs = str(quant)
        if qs in EXT_GEMV_QUANTS:
            g_ext = [_dyn("gemv_ext_grp", grp) for grp in _POL_LISTS["ext_gemv_group_order"] if qs in _EXT_GEMV_GROUPS[grp]]
            g_ext.extend(_sset("ext_gemv_emit_scaled" if qs in _EXT_GEMV_GROUPS["emit_scaled"] else "ext_gemv_emit_out"))
            leaf = _EXT_GEMV_LEAF[qs]
            if leaf == f"{_DYN_PREF['gemv_ext_grp'][1]}{qs}" and qs not in _EXT_GEMV_GROUPS["no_run"]:
                g_ext.extend(_sset("ext_gemv_run"))
            return [*g_ext, (str(_W_CUH["ext_gemv"]), leaf)]
        if qs in EXL3_QUANTS:
            return _sset("exl3_gemv_i8" if io_dtype == "i8_ue8m7" else "exl3_gemv_fp32")
        if qs in FITQ2_QUANTS:
            return [_dyn("fitq2_fam", _FITQ2_FAM_NAMES[FITQ2_SPECS[qs][0]]), *_sset("fitq2_gemv_mid"), *_sset("fitq2_gemv_i8" if io_dtype == "i8_ue8m7" else "fitq2_gemv_fp32")]
        if qs in VDICT_QUANTS:
            v_secs = _sset("vdict_gemv_head")
            if qs == "rdict4d":
                v_secs.extend(_sset("vdict_gemv_rdict_dep"))
            v_secs.append(_dyn("vdict_plain8") if qs in ("plain8_g32", "plain8_g512") else _dyn("vdict_pref", qs))
            if io_dtype == "i8_ue8m7":
                return [*v_secs, *_sset("vdict_gemv_i8_f32" if qs in _POL_LISTS["vdict_f32_quants"] else "vdict_gemv_i8_i32")]
            return [*v_secs, *_sset("vdict_gemv_fp32")]
        if qs in MODERN_GEMV_QUANTS:
            m_key = "nvfp4_i8_ue8m7" if (qs == "nvfp4" and io_dtype == "i8_ue8m7") else qs
            return _pairs(_MODERN_GEMV[m_key]["sections"])
        if qs in GGUF_QUANTS:
            return _pairs(_GGUF_GEMV[qs]["sections"])
        if qs in ("int4_g128", "q4_0", "q8_0p", "int8_row") and io_dtype == "i8_ue8m7":
            return _sset(f"gemv_{qs}_i8")
        return _pairs(_CLASSIC_GEMV[qs]["sections"])

    if op == "norm_quant":
        if epilogue == "qknorm_rope_q_quant":
            return [
                _dyn("epi_in", io_dtype),
                _dyn("kvp_scale", "ue8m7"),
                _dyn("kvp_bits", "8"),
                *_sset("kvp_q_quant_tail"),
            ]
        if epilogue == "qknorm_rope_kvstore" and quant is not None:
            kb_raw, vb_raw = ATTN_KV_SPECS[quant][0], ATTN_KV_SPECS[quant][1]
            kb, vb = ("4" if kb_raw == "4_peel" else kb_raw), ("4" if vb_raw == "4_peel" else vb_raw)
            secs_k = [_dyn("epi_in", io_dtype), *_sset("kvp_struct"), _dyn("kvp_scale", scale_fmt or "ue8m7"), _dyn("kvp_bits", kb)]
            if vb != kb:
                secs_k.append(_dyn("kvp_bits", vb))
            return [*secs_k, *_sset("kvp_tail")]
        if epilogue == "k5v5_post_rope_reloc":
            return [*_sset("kvp_struct"), _dyn("kvp_scale", scale_fmt or "ue8m7"), *_sset("kvp_reloc_tail")]
        if epilogue == "qknorm_rope_kvstore":
            return _sset("epi_qknorm_plain")
        return [_dyn("epi_in", io_dtype) if s[1] == "@io_dtype" else (str(s[0]), str(s[1])) for s in _NORM_QUANT[str(epilogue)]["sections"]]

    if op == "attn_decode":
        if quant in ATTN_MLA_SWA_MODES:
            return _mla_swa_section_specs(str(quant), scale_fmt, fast_exp, split_active, sm_num)
        if quant == "bmma_1b_screen":
            return _sset("attn_decode_bmma_hw" if cand.get("bmma_hw") else "attn_decode_bmma_swar")
        if quant == "dsa_sparse_attn":
            return _pairs(_DIRECT_ROUTES["attn_decode.dsa_sparse_attn"]["sections"])
        kb, vb = ATTN_KV_SPECS[quant or "q8_kv"][:2]
        specs_a = [
            *_sset("attn_decode_head"),
            _dyn("attn_scale", scale_fmt),
            *_sset("mla_swa_exp_cw" if fast_exp == "cody_waite" else "mla_swa_exp_hw"),
            _dyn("attn_bits", kb),
        ]
        if vb != kb:
            specs_a.append(_dyn("attn_bits", vb))
        specs_a.extend([_dyn("attn_pack", kv_pack), _dyn("attn_io", io_dtype), *_sset("attn_decode_core")])
        if split_active:
            specs_a.extend(_sset("attn_decode_splitkv"))
        return specs_a

    if op == "imma_s4":
        if engine == "imma_s4_sm75":
            return _pairs(_ENGINE_STATIC["imma_s4_sm75"]["sections"])
        specs_s4 = _sset("s4_licm_on" if (anti_licm and quant != "w158a8_dual") else "s4_licm_off")
        if quant != "w158a8_dual":
            specs_s4.extend(_sset("s4_stage_x"))
        specs_s4.extend(_pairs(_S4_W[str(quant)]["sections"]))
        specs_s4.extend(_swapab_epilogue_secs(out_epi, io_dtype, part_dtype, split_active, is_s4=True))
        return [*specs_s4, *_sset("s4_tail")]

    if engine == "modern_qmma":
        q_key = f"{quant}_i8" if (quant == "fp8_e4m3_b128" and io_dtype == "i8_ue8m7") else str(quant)
        return _pairs(_ENGINE_STATIC[f"modern_qmma.{q_key}"]["sections"])
    if engine in _ENGINE_STATIC:
        e_key = "modern_nvfp4_k16_i8" if (engine == "modern_nvfp4_k16" and io_dtype == "i8_ue8m7") else str(engine)
        return _pairs(_ENGINE_STATIC[e_key]["sections"])
    if engine == "dp4a_tiled" or quant in _POL_LISTS["dp4a_tiled_quants"]:
        return _pairs(_ENGINE_STATIC["dp4a_tiled"]["sections"])

    if engine == "gguf_imma":
        f_g = str(_W_CUH["gguf"])
        oe, io_d = cand.get("out_epilogue") or "plain", cand.get("io_dtype") or "fp32"
        g_sp = _GGUF_IMMA[str(quant)]
        gs: list[tuple[str, str]] = []
        if oe != "plain" or io_d != "fp32" or split_active:
            if io_d != "fp32":
                gs.extend(_esec("res_ue8m7_base"))
            gs.append(_dyn("swapab_res", io_d))
            gs.extend(_esec("fwht_on" if oe == "fwht128_out" else "fwht_off"))
            gs.extend([*_esec("splitk_part_plain"), *_esec("splitk_reduce_plain")] if split_active else _esec("fwht128"))
        else:
            gs.extend(_esec("plain"))
        gs.extend((f_g, str(h)) for h in g_sp["helpers"])
        if g_sp["add_codec"]:
            gs.append(_dyn("gguf_codec", str(quant)))
        gs.extend(_sset("set_gguf_x_stage"))
        if g_sp["add_x_acc"]:
            gs.extend(_sset("set_gguf_x_acc"))
        gs.extend(_sset("set_gguf_emit_epi"))
        if g_sp["add_w_stager"]:
            gs.extend(_sset("set_gguf_w_stager"))
        if g_sp["add_mma_s8"]:
            gs.extend(_sset("set_gguf_mma_s8"))
        return [*gs, (f_g, str(g_sp["core"])), *_sset("set_gguf_exec")]

    if engine == "planar_imma":
        f_p = str(_W_CUH["planar_imma"])
        p_sp = _PLANAR_IMMA[str(quant)]
        p_specs = [(f_p, str(s)) for s in [*p_sp["pre_sections"], p_sp["core_section"]]]
        if quant == "sp_2to4_s8":
            p_specs.extend(_sset("planar_sp_splitk" if split_active else "planar_sp_plain"))
        return p_specs

    if engine == "swapab":
        specs = _sset("swapab_head_licm_on" if anti_licm else "swapab_head_licm_off")
        if quant in EXL3_QUANTS:
            specs.extend(_sset("swapab_exl3"))
        elif quant in FITQ2_QUANTS:
            specs.extend([_dyn("fitq2_fam", _FITQ2_FAM_NAMES[FITQ2_SPECS[quant][0]]), *_sset("swapab_fitq2_tail")])
        elif quant in VDICT_QUANTS:
            specs.extend(_pairs(_VDICT_SWAPAB[str(quant)]["sections"]))
        else:
            specs.extend(_pairs(_SWAPAB_W[str(quant)]["sections"]))
        if plan.get("split_k_mode") == "streamk":
            return [*specs, *_sset("swapab_streamk_tail")]
        return [*specs, *_swapab_epilogue_secs(out_epi, io_dtype, part_dtype, split_active), *_sset("swapab_tail")]

    f_c = str(_W_CUH["classic_imma"])
    is_sm80 = sm_num >= 80
    c_sp = _CLASSIC_IMMA[str(quant)]
    return [
        *_sset("classic_imma_head_sm80" if is_sm80 else "classic_imma_head_sm75"),
        *_pairs(c_sp["b_sm80"] if is_sm80 else c_sp["b_sm75"]),
        *((f_c, str(s)) for s in c_sp["scaler"]),
        *_sset("classic_imma_tail_sm80" if is_sm80 else "classic_imma_tail_sm75"),
    ]
