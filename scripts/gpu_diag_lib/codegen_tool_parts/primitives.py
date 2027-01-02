"""Declarative TOML-driven primitive helper tag selection for `codegen_tool` (zero hardcoded `@prim` tags)."""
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
from ..config_loader import load_kernel_wiring_cfg, resolve_prim_tag

_KW = load_kernel_wiring_cfg()
_DIRECT_ROUTES = _KW["direct_routes"]
_EXT_GEMV_PRIMS = _KW["ext_gemv_prims"]
_KV_BIT_PRIMS = _KW["kv_bit_prims"]
_KV_SCALE_INFO = _KW["kv_scale_info"]
_KV_PACK_PRIMS = _KW["kv_pack_prims"]
_FITQ2_FAM_PRIMS = _KW["fitq2_fam_prims"]
_OUT_EPI_PRIMS = _KW["out_epi_prims"]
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
_IO_PRIMS = _KW["io_dtype_prims"]
_OP_PRIMS = _KW["op_primitive_sets"]
_POL_LISTS = _KW["wiring_policy_lists"]
_PRIM_DEPS: dict[str, tuple[str, ...]] = {str(k): tuple(str(x) for x in v) for k, v in _KW["prim_deps"].items()}
_PARETO_R9_BY_QUANT: dict[str, dict[str, Any]] = {
    str(q): fam
    for fam in (_KW.get("pareto_r9_families") or {}).values()
    for q in fam["quants"]
}


def _resolve_list(tags: list[str], sm_num: int) -> list[str]:
    return [resolve_prim_tag(str(t), sm_num, _KW) for t in tags]


def _pset(key: str, sm_num: int) -> list[str]:
    return _resolve_list(_OP_PRIMS[key], sm_num)


def _append_ue8m7_io_tags(tags: list[str], io_set: set[str], *, sm_num: int, swapab_fixed: bool = False) -> None:
    suf = "_fixed" if swapab_fixed else ""
    if "i16_ue8m7" in io_set:
        tags.extend(_resolve_list(_IO_PRIMS[f"i16_ue8m7{suf}"], sm_num))
    if "i8_ue8m7" in io_set:
        tags.extend(_resolve_list(_IO_PRIMS[f"i8_ue8m7{suf}"], sm_num))


def _kv_bit_tags(kb: str, vb: str) -> list[str]:
    return [str(_KV_BIT_PRIMS[bt]) for bt in (kb, vb) if bt in _KV_BIT_PRIMS]


def _mla_swa_primitive_tags(quant: str, sm_num: int, scale_fmt: str | None, fast_exp: str | None) -> list[str]:
    if quant == "mla_decode" and sm_num >= 80:
        out = _pset("mla_imma_sm80", sm_num)
        out.append(str(_KV_SCALE_INFO.get(scale_fmt or "ue8m7", _KV_SCALE_INFO["e8m0"])["decode"]))
        return list(dict.fromkeys(out))
    out = _pset("mla_swa_base", sm_num)
    out.append(str(_KV_SCALE_INFO.get(scale_fmt or "ue8m7", _KV_SCALE_INFO["e8m0"])["decode"]))
    if fast_exp == "cody_waite":
        out.extend(_pset("cody_waite_extra", sm_num))
    if quant != "mla_decode":
        kb, vb = ATTN_KV_SPECS[ATTN_MLA_SWA_KV_MAP[quant]][:2]
        out.extend(_kv_bit_tags(kb, vb))
    return list(dict.fromkeys(out))


def _select_primitive_tags(
    op: str, quant: str | None, epilogue: str | None, sm_num: int, *,
    engine: str | None = None, out_epilogue: str | None = None, io_dtype: str = "fp32",
    part_dtype: str = "fp32", scale_fmt: str | None = None, fast_exp: str | None = None,
    anti_licm: bool = False, bmma_hw: bool = False, streamk: bool = False, split_active: bool = False,
    cand: dict[str, Any] | None = None,
) -> list[str]:
    """Return the exact minimal ordered list of primitive tags required (guarantees 0 dead helpers)."""
    return expand_prim_deps(
        _select_primitive_tags_raw(
            op, quant, epilogue, sm_num,
            engine=engine, out_epilogue=out_epilogue, io_dtype=io_dtype, part_dtype=part_dtype,
            scale_fmt=scale_fmt, fast_exp=fast_exp, anti_licm=anti_licm, bmma_hw=bmma_hw,
            streamk=streamk, split_active=split_active, cand=cand,
        ),
        sm_num=sm_num,
    )


def _select_primitive_tags_raw(
    op: str, quant: str | None, epilogue: str | None, sm_num: int, *,
    engine: str | None = None, out_epilogue: str | None = None, io_dtype: str = "fp32",
    part_dtype: str = "fp32", scale_fmt: str | None = None, fast_exp: str | None = None,
    anti_licm: bool = False, bmma_hw: bool = False, streamk: bool = False, split_active: bool = False,
    cand: dict[str, Any] | None = None,
) -> list[str]:
    is_sm80 = sm_num >= 80
    direct_key = f"{op}.{quant if quant is not None else epilogue}"
    if direct_key in _DIRECT_ROUTES:
        if direct_key == "sublayer_l2.down_resadd_norm" and io_dtype == "i8_ue8m7":
            direct_key = "sublayer_l2.down_resadd_norm_i8"
        elif direct_key in ("rung_isa.tcgen05_utcomma_fp4", "rung_isa.omma_sf_nvfp4", "rung_isa.omma_sf_mxfp4") and io_dtype == "i8_ue8m7":
            direct_key = f"{direct_key}_i8"
        elif direct_key == "attn_verify.dsa_indexer" and is_sm80:
            direct_key = "attn_verify.dsa_indexer_imma"
        return _resolve_list(_DIRECT_ROUTES[direct_key]["primitives"], sm_num)

    if op == "attn_prefill":
        if quant == "dp4a_flash_prefill":
            sc_tag = str(_KV_SCALE_INFO.get(scale_fmt or "ue8m7", _KV_SCALE_INFO["e8m0"])["decode"])
            return [*_pset("attn_prefill_dp4a", sm_num), sc_tag]
        if quant in ATTN_PREFILL_BIDIR_MODES:
            return _pset("attn_prefill_bidir_sm80" if is_sm80 else "attn_prefill_bidir_legacy", sm_num)
        base_k = "attn_prefill_flash_s4" if quant == "flash_s4" else "attn_prefill_flash_s8"
        if base_k == "attn_prefill_flash_s8" and io_dtype != "i8_ue8m7" and quant == "flash_i8" and int((cand or {}).get("head_dim") or 64) == 64:
            return _pset("attn_prefill_flash_s8_d64", sm_num)
        return _pset(f"{base_k}_i8" if io_dtype == "i8_ue8m7" else base_k, sm_num)

    if op == "attn_verify":
        if quant in ATTN_MLA_SWA_MODES:
            return _mla_swa_primitive_tags(str(quant), sm_num, scale_fmt, fast_exp)
        if quant == "retrieve_2stage":
            return _pset("attn_verify_retrieve_2stage", sm_num)
        if quant in ATTN_VERIFY_PARITY_MAP:
            vt_p = _pset("attn_verify_parity_base", sm_num)
            c = cand or {}
            use_paged_imma = (
                quant != "k5v5_imma_verify"
                and sm_num >= 80
                and int(c.get("use_paged_4k") or 0) == 1
                and int(c.get("head_dim") or 128) == 128
                and int(c.get("page_tokens") or 32) == 32
                and int(c.get("threads") or 128) == 256
            )
            if quant == "k5v5_imma_verify":
                vt_p.extend(_pset("attn_verify_parity_imma", sm_num))
            elif use_paged_imma:
                vt_p.extend(_pset("attn_verify_parity_paged_imma", sm_num))
            else:
                vt_p.extend(_pset("attn_verify_parity_dp4a", sm_num))
            if io_dtype == "i8_ue8m7" and quant in ("k5v5_paged_verify", "k5v5_imma_verify"):
                vt_p.extend(_pset("attn_verify_parity_i8_extra", sm_num))
            if split_active:
                vt_p.extend(_pset("attn_verify_parity_reduce_extra", sm_num))
            sf_v = scale_fmt or "ue8m7"
            if sf_v != "ue8m7" and sf_v in _KV_SCALE_INFO:
                vt_p.append(str(_KV_SCALE_INFO[sf_v]["decode"]))
            kb, vb = ATTN_KV_SPECS[ATTN_VERIFY_PARITY_MAP[str(quant)]][:2]
            vt_p.extend(_kv_bit_tags(kb, vb))
            return list(dict.fromkeys(vt_p))
        vt = _pset("attn_verify_legacy_base", sm_num)
        if quant == "bmma_prefilter":
            if 80 <= sm_num <= 89:
                vt.extend(_pset("attn_verify_bmma_sm80", sm_num))
            elif sm_num == 90:
                vt.extend(_pset("attn_verify_bmma_sm90", sm_num))
        return vt

    if op == "moe_gemm":
        if quant == "resident_grouped":
            return _pset("moe_gemm_resident_sm80" if is_sm80 else "moe_gemm_resident_legacy", sm_num)
        return _pset("moe_gemm_cold_stream", sm_num)

    if op == "embed":
        e_tags = _pset("embed_base", sm_num)
        if io_dtype == "i16_ue8m7":
            e_tags.extend(_pset("embed_io_i16", sm_num))
        elif io_dtype == "i8_ue8m7":
            e_tags.extend(_pset("embed_io_i8", sm_num))
        return e_tags

    if op in ("gemv", "imma") and str(quant) in _PARETO_R9_BY_QUANT:
        fam = _PARETO_R9_BY_QUANT[str(quant)]
        return _resolve_list(fam["gemv_primitives" if op == "gemv" else "imma_primitives"], sm_num)

    if op == "gemv":
        qs = str(quant)
        if qs in EXT_GEMV_QUANTS:
            return _resolve_list(_EXT_GEMV_PRIMS[qs], sm_num)
        if qs in EXL3_QUANTS:
            return _pset("gemv_exl3_i8" if io_dtype == "i8_ue8m7" else "gemv_exl3_fp32", sm_num)
        if qs in FITQ2_QUANTS:
            base_f = _pset("gemv_fitq2_i8" if io_dtype == "i8_ue8m7" else "gemv_fitq2_fp32", sm_num)
            return [*base_f, *(str(x) for x in _FITQ2_FAM_PRIMS[str(FITQ2_SPECS[qs][0])])]
        if qs in VDICT_QUANTS:
            if io_dtype == "i8_ue8m7":
                base_d = _pset("gemv_vdict_i8_f32" if qs in _POL_LISTS["vdict_f32_quants"] else "gemv_vdict_i8_i32", sm_num)
            else:
                base_d = _pset("gemv_vdict_fp32", sm_num)
            return [*base_d, *(str(x) for x in _VDICT_SWAPAB[qs]["extra_prims"])]
        if qs in MODERN_GEMV_QUANTS:
            m_key = "nvfp4_i8_ue8m7" if (qs == "nvfp4" and io_dtype == "i8_ue8m7") else qs
            return _resolve_list(_MODERN_GEMV[m_key]["primitives"], sm_num)
        if qs in GGUF_QUANTS:
            return _resolve_list(_GGUF_GEMV[qs]["primitives"], sm_num)
        tags = _resolve_list(_CLASSIC_GEMV[qs]["primitives"], sm_num)
        if qs in ("int4_g128", "q4_0", "q8_0p", "int8_row") and io_dtype == "i8_ue8m7":
            tags.extend(_pset("gemv_int4_g128_i8_extra", sm_num))
        return tags

    if op == "norm_quant":
        if epilogue == "qknorm_rope_q_quant":
            tags = [*_pset("norm_qknorm_ladder", sm_num), *_pset("norm_qknorm_ladder_q8", sm_num)]
            if io_dtype == "i16_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i16"], sm_num))
            elif io_dtype == "i8_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i8"], sm_num))
            tags.extend(str(x) for x in _KV_SCALE_INFO["ue8m7"]["pair"])
            return tags
        if epilogue == "qknorm_rope_kvstore" and quant is not None:
            tags = _pset("norm_qknorm_ladder", sm_num)
            if io_dtype == "i16_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i16"], sm_num))
            elif io_dtype == "i8_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i8"], sm_num))
            bset = {"4" if x == "4_peel" else x for x in ATTN_KV_SPECS[quant][:2]}
            if "8" in bset:
                tags.extend(_pset("norm_qknorm_ladder_q8", sm_num))
            if bset & {"5", "4", "3", "2"}:
                tags.extend(_pset("norm_qknorm_ladder_sub8", sm_num))
            for b in ("5", "4", "3", "2"):
                if b in bset:
                    tags.extend(str(x) for x in _KV_PACK_PRIMS[b])
            tags.extend(str(x) for x in _KV_SCALE_INFO.get(scale_fmt or "ue8m7", _KV_SCALE_INFO["e8m0"])["pair"])
            return tags
        if epilogue == "k5v5_post_rope_reloc":
            tags = _pset("norm_k5v5_reloc", sm_num)
            tags.extend(str(x) for x in _KV_SCALE_INFO.get(scale_fmt or "ue8m7", _KV_SCALE_INFO["e8m0"])["pair"])
            return tags
        if epilogue == "qknorm_rope_kvstore":
            return _pset("norm_qknorm_plain", sm_num)
        tags = _resolve_list(_NORM_QUANT[str(epilogue)]["primitives"], sm_num)
        if epilogue in _POL_LISTS["norm_io_unpack_epilogues"]:
            if io_dtype == "i16_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i16"], sm_num))
            elif io_dtype == "i8_ue8m7":
                tags.extend(_resolve_list(_IO_PRIMS["norm_unpack_i8"], sm_num))
        return tags

    if op == "attn_decode":
        if quant in ATTN_MLA_SWA_MODES:
            return _mla_swa_primitive_tags(str(quant), sm_num, scale_fmt, fast_exp)
        if quant == "bmma_1b_screen":
            return [*_pset("attn_decode_bmma_base", sm_num), *(_pset("attn_decode_bmma_hw", sm_num) if bmma_hw else [])]
        tags = _pset("attn_decode_base", sm_num)
        sf = scale_fmt or ("f16" if quant in _POL_LISTS["attn_decode_f16_default_quants"] else "ue8m7")
        tags.append(str(_KV_SCALE_INFO.get(sf, _KV_SCALE_INFO["e8m0"])["decode"]))
        if fast_exp == "cody_waite":
            tags.extend(_pset("cody_waite_extra", sm_num))
        kb, vb = ATTN_KV_SPECS[quant or "q8_kv"][:2]
        tags.extend(_kv_bit_tags(kb, vb))
        if io_dtype == "i8_ue8m7":
            tags.extend(_pset("attn_decode_io_i8", sm_num))
        return tags

    if op == "imma_s4":
        if engine == "imma_s4_sm75":
            return []
        tags = _pset("imma_s4_base", sm_num)
        if quant != "w158a8_dual":
            tags.extend(_pset("imma_s4_ldmatrix", sm_num))
        if anti_licm and quant != "w158a8_dual":
            tags.extend(_pset("anti_licm_pin", sm_num))
        tags.extend(str(x) for x in _S4_W[str(quant)]["extra_prims"])
        if out_epilogue in _OUT_EPI_PRIMS:
            tags.extend(str(x) for x in _OUT_EPI_PRIMS[out_epilogue])
        _append_ue8m7_io_tags(tags, {io_dtype, part_dtype}, sm_num=sm_num, swapab_fixed=True)
        return tags

    if engine == "modern_qmma":
        q_key = f"{quant}_i8" if (quant == "fp8_e4m3_b128" and io_dtype == "i8_ue8m7") else str(quant)
        return [str(x) for x in _ENGINE_STATIC[f"modern_qmma.{q_key}"]["primitives"]]
    if engine in _ENGINE_STATIC:
        e_key = "modern_nvfp4_k16_i8" if (engine == "modern_nvfp4_k16" and io_dtype == "i8_ue8m7") else str(engine)
        return _resolve_list(_ENGINE_STATIC[e_key]["primitives"], sm_num)
    if engine == "dp4a_tiled" or quant == "dp4a_tiled_gemm":
        return [str(x) for x in _ENGINE_STATIC["dp4a_tiled"]["primitives"]]

    if engine == "gguf_imma":
        g_sp = _GGUF_IMMA[str(quant)]
        g_tags = [
            *_pset("gguf_imma_pre", sm_num),
            *_pset("gguf_imma_q3_k_mma" if quant == "q3_k" else "gguf_imma_default_mma", sm_num),
            *_pset("gguf_imma_post", sm_num),
        ]
        if quant not in _POL_LISTS["gguf_imma_no_u16_quants"]:
            g_tags.extend(_pset("gguf_imma_u16", sm_num))
        if (not g_sp["direct_i8"]) or (io_dtype == "i8_ue8m7"):
            g_tags.extend(_pset("gguf_imma_quant_pack", sm_num))
        strip_set = set(_OP_PRIMS["gguf_imma_strip_helpers"])
        g_tags.extend(str(x) for x in g_sp["extra_prims"] if x not in strip_set)
        if out_epilogue == "fwht128_out":
            g_tags.extend(_pset("gguf_imma_fwht", sm_num))
        if io_dtype == "i16_ue8m7":
            g_tags.extend(_resolve_list(_IO_PRIMS["gguf_io_i16"], sm_num))
        elif io_dtype == "i8_ue8m7":
            g_tags.extend(_resolve_list(_IO_PRIMS["gguf_io_i8"], sm_num))
        return g_tags

    if engine == "planar_imma":
        p_tags = _pset("planar_imma_base", sm_num)
        if quant == "sp_2to4_s8" and split_active:
            p_tags.extend(_pset("planar_imma_sp_splitk", sm_num))
        return [*p_tags, *(str(x) for x in _PLANAR_IMMA[str(quant)]["extra_prims"])]

    if engine == "swapab":
        tags = [*_pset("swapab_pre", sm_num), *([] if streamk else _pset("swapab_cta_swizzle", sm_num)), *_pset("swapab_post", sm_num)]
        if anti_licm:
            tags.extend(_pset("anti_licm_pin", sm_num))
        if quant in EXL3_QUANTS:
            tags.extend(_pset("swapab_exl3", sm_num))
        elif quant in FITQ2_QUANTS:
            tags.extend([*_pset("swapab_fitq2", sm_num), *(str(x) for x in _FITQ2_FAM_PRIMS[str(FITQ2_SPECS[quant][0])])])
        elif quant in VDICT_QUANTS:
            tags.extend([*_pset("swapab_vdict", sm_num), *(str(x) for x in _VDICT_SWAPAB[str(quant)]["extra_prims"])])
        else:
            tags.extend(str(x) for x in _SWAPAB_W[str(quant)]["extra_prims"])
        if out_epilogue in _OUT_EPI_PRIMS and out_epilogue != "silu_i8out":
            tags.extend(str(x) for x in _OUT_EPI_PRIMS[out_epilogue])
        _append_ue8m7_io_tags(tags, {io_dtype, part_dtype}, sm_num=sm_num, swapab_fixed=True)
        return tags

    tags = [*_pset("classic_imma_base", sm_num), *_pset("classic_imma_sm80" if is_sm80 else "classic_imma_sm75", sm_num)]
    tags.extend(str(x) for x in _CLASSIC_IMMA[str(quant)]["extra_prims"])
    return tags


def expand_prim_deps(tags: list[str], *, sm_num: int | None = None) -> list[str]:
    """Transitively expand `[prim_deps]` in topological order, resolving `@variant` refs when `sm_num` is given."""
    expanded: list[str] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def _visit(raw_tag: str) -> None:
        tag = resolve_prim_tag(raw_tag, sm_num, _KW) if (sm_num is not None and raw_tag.startswith("@")) else raw_tag
        if tag in visited or tag in visiting:
            return
        visiting.add(tag)
        for dep in _PRIM_DEPS.get(tag, ()):
            _visit(dep)
        visiting.discard(tag)
        visited.add(tag)
        expanded.append(tag)

    for t in tags:
        _visit(str(t))
    return expanded
