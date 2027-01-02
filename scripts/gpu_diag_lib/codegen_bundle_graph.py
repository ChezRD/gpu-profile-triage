"""Declarative logical layer tensor/step/edge pipeline graph builder backed by `config/pipeline_graph.toml`."""
from __future__ import annotations

from typing import Any

from .config_loader import load_pipeline_graph_cfg

_PG_CFG = load_pipeline_graph_cfg()
_PTR_COMPAT = _PG_CFG["ptr_compatibility"]
_FP32_VEC_TYPES = frozenset(str(x) for x in _PTR_COMPAT["fp32_vec"])
_PACKED_I8_TYPES = frozenset(str(x) for x in _PTR_COMPAT["packed_i8"])
_SELECTORS = _PG_CFG["role_selectors"]
_NORM_ROLES: tuple[str, ...] = tuple(str(x) for x in _SELECTORS["norm_roles"])
_PROJ_RESERVED = frozenset(str(x) for x in _SELECTORS["proj_reserved"])
_VERIFY_CONSUMERS: tuple[str, ...] = tuple(str(x) for x in _SELECTORS["verify_consumers"])
_KV_PLANAR_PAIRS: tuple[tuple[str, str], ...] = tuple((str(a), str(b)) for a, b in _SELECTORS["kv_planar_pairs"])
_BASE_TENSORS: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in _PG_CFG["base_tensors"].items()}
_DOMAIN_TENSORS: dict[str, dict[str, dict[str, Any]]] = {
    str(ph): {str(tn): dict(ts) for tn, ts in tbl.items()}
    for ph, tbl in _PG_CFG["domain_tensors"].items()
}
_ROLE_PORTS: dict[str, dict[str, dict[str, str]]] = {
    str(k): {
        "inputs": {str(pk): str(pv) for pk, pv in (v.get("inputs") or {}).items()},
        "outputs": {str(pk): str(pv) for pk, pv in (v.get("outputs") or {}).items()},
    }
    for k, v in _PG_CFG["role_ports"].items()
}
_CORE_PHASES = _PG_CFG["core_phases"]
_DOMAIN_PHASES: tuple[dict[str, Any], ...] = tuple(_PG_CFG["domain_phases"])
_CORE_EDGES = _PG_CFG["core_edges"]


def _param_map_for_role(roles_spec: dict[str, dict[str, Any]], role: str) -> dict[str, dict[str, Any]]:
    rs = roles_spec.get(role) or {}
    return {str(p.get("name")): p for p in (rs.get("c_abi_params") or []) if isinstance(p, dict) and p.get("name")}


def _ptr_base(p: dict[str, Any]) -> str:
    return str(p.get("c_type") or "").removeprefix("const ").rstrip("*").strip()


def _base_compatible(src_base: str, dst_base: str) -> bool:
    if src_base == dst_base:
        return True
    if src_base in _FP32_VEC_TYPES and dst_base in _FP32_VEC_TYPES:
        return True
    return src_base in _PACKED_I8_TYPES and dst_base in _PACKED_I8_TYPES


def _tensor_entry(spec: dict[str, Any], *, page_tokens: Any = None) -> dict[str, Any]:
    return {
        "dtype": str(spec["dtype"]),
        "scale_fmt": str(spec["scale_fmt"]),
        "layout": str(spec["layout"]),
        "page_tokens": page_tokens,
        "role_group": str(spec["role_group"]),
    }


def _build_base_tensors(
    roles_spec: dict[str, dict[str, Any]],
    io_cg: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    ad_p = _param_map_for_role(roles_spec, "attn_decode")
    av_p = _param_map_for_role(roles_spec, "attn_verify")
    ps4_p = _param_map_for_role(roles_spec, "proj_s4")
    pfa_p = _param_map_for_role(roles_spec, "proj_ffn_act")
    qk_kv = (roles_spec.get("norm_qk_rope_kv") or {}).get("kv_contract") or {}
    ad_kv = (roles_spec.get("attn_decode") or {}).get("kv_contract") or {}
    kv_pack = str(qk_kv.get("kv_pack") or ad_kv.get("kv_pack") or "planar")
    kv_sf = str(qk_kv.get("scale_fmt") or ad_kv.get("scale_fmt") or "ue8m7")
    kv_ptok = qk_kv.get("page_tokens") if qk_kv.get("page_tokens") is not None else ad_kv.get("page_tokens")

    tensors: dict[str, dict[str, Any]] = {
        "hidden_res": {"dtype": io_cg, "scale_fmt": ("ue8m7" if io_cg != "fp32" else "none"), "layout": "rowmajor", "page_tokens": None, "role_group": "residual"},
        "norm_act": _tensor_entry(_BASE_TENSORS["norm_act"]),
        "qkv_out": {"dtype": io_cg, "scale_fmt": ("ue8m7" if io_cg != "fp32" else "none"), "layout": "rowmajor", "page_tokens": None, "role_group": "activation"},
        "kv_pages": {"dtype": str(qk_kv.get("codec_id") or ad_kv.get("codec_id") or "k5v5"), "scale_fmt": kv_sf, "layout": kv_pack, "page_tokens": kv_ptok, "role_group": "kv_cache"},
        "kv_k_b1": _tensor_entry(_BASE_TENSORS["kv_k_b1"]),
        "block_tables": {"dtype": "i32", "scale_fmt": "none", "layout": "rowmajor", "page_tokens": kv_ptok, "role_group": "metadata"},
        "slot_mapping": {"dtype": "i32", "scale_fmt": "none", "layout": "vector", "page_tokens": kv_ptok, "role_group": "metadata"},
        "attn_out": {"dtype": ("i8_ue8m7" if ("d_out_q" in ad_p or "d_out_q" in av_p) else "fp32"), "scale_fmt": ("ue8m7" if ("d_out_scales" in ad_p or "d_out_scales" in av_p) else "none"), "layout": "rowmajor", "page_tokens": None, "role_group": "activation"},
        "ffn_act": {"dtype": ("i8_ue8m7" if ("d_out_i8" in ps4_p or "d_out_i8" in pfa_p) else io_cg), "scale_fmt": ("ue8m7" if ("d_out_i8" in ps4_p or "d_out_i8" in pfa_p or io_cg != "fp32") else "none"), "layout": "rowmajor", "page_tokens": None, "role_group": "activation"},
        "logits": _tensor_entry(_BASE_TENSORS["logits"]),
        "sampled_tokens": _tensor_entry(_BASE_TENSORS["sampled_tokens"]),
        "scratch_splitk": _tensor_entry(_BASE_TENSORS["scratch_splitk"]),
        "scratch_splitkv": _tensor_entry(_BASE_TENSORS["scratch_splitkv"]),
    }
    return tensors, kv_pack


def build_pipeline_graph(
    *,
    roles_spec: dict[str, dict[str, Any]],
    model_traits: dict[str, str] | None = None,
    profile: str | None = None,
    default_traits: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build logical layer tensor/step/edge graph strictly from `roles_spec[*].c_abi_params` and `config/pipeline_graph.toml`."""
    traits = dict(model_traits or default_traits or {})
    io_cg = traits.get("resid") if traits.get("resid") in ("fp32", "i16_ue8m7", "i8_ue8m7") else "fp32"
    tensors, kv_pack = _build_base_tensors(roles_spec, io_cg)

    proj_p = _param_map_for_role(roles_spec, "proj")
    nq_p = _param_map_for_role(roles_spec, "norm_quant")
    nrq_p = _param_map_for_role(roles_spec, "norm_rot_quant")
    active_norm_role = "norm_rot_quant" if (nrq_p and not nq_p) else ("norm_quant" if nq_p else ("norm_rot_quant" if nrq_p else ""))
    active_norm_p = _param_map_for_role(roles_spec, active_norm_role) if active_norm_role else {}
    qk_p = _param_map_for_role(roles_spec, "norm_qk_rope_kv")
    qq_p = _param_map_for_role(roles_spec, "norm_qk_rope_q")
    pd_p = _param_map_for_role(roles_spec, "proj_decode")
    ad_p = _param_map_for_role(roles_spec, "attn_decode")
    av_p = _param_map_for_role(roles_spec, "attn_verify")
    avi_p = _param_map_for_role(roles_spec, "attn_verify_imma")
    ps4_p = _param_map_for_role(roles_spec, "proj_s4")
    pfa_p = _param_map_for_role(roles_spec, "proj_ffn_act")
    ap_p = _param_map_for_role(roles_spec, "attn_prefill")

    norm_roles = [r for r in _NORM_ROLES if r in roles_spec]
    proj_roles = [r for r in roles_spec if r == "proj" or (r.startswith("proj_") and r not in _PROJ_RESERVED and not r.startswith("proj_decode"))]
    pd_roles = [r for r in roles_spec if r == "proj_decode" or r.startswith("proj_decode_")]
    rung_isa_roles = sorted(r for r in roles_spec if r.startswith("rung_isa_"))
    has_verify_consumer = any(r in roles_spec for r in _VERIFY_CONSUMERS)

    role_groups: dict[str, list[str]] = {
        "$norm": norm_roles,
        "$proj": proj_roles,
        "$proj_decode": pd_roles,
        "$rung_isa": rung_isa_roles,
    }
    conds = {"has_verify_consumer": has_verify_consumer}

    steps: dict[str, list[dict[str, Any]]] = {"prefill": [], "decode": [], "verify": []}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str, str, str, str]] = set()

    def _add_edge(mode: str, fr: str, fp: str, tr: str, tp: str, tensor: str) -> None:
        if not fr or not tr or fr not in roles_spec or tr not in roles_spec:
            return
        fpm = _param_map_for_role(roles_spec, fr)
        tpm = _param_map_for_role(roles_spec, tr)
        if fp not in fpm or tp not in tpm:
            return
        if int(fpm[fp].get("ptr_depth") or 0) != int(tpm[tp].get("ptr_depth") or 0):
            return
        if int(fpm[fp].get("ptr_depth") or 0) > 0 and not _base_compatible(_ptr_base(fpm[fp]), _ptr_base(tpm[tp])):
            return
        key = (mode, fr, fp, tr, tp, tensor)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append({"mode": mode, "from_role": fr, "from_param": fp, "to_role": tr, "to_param": tp, "tensor": tensor})

    def _step(role: str, port_key: str) -> dict[str, Any]:
        pm = _param_map_for_role(roles_spec, role)
        port = _ROLE_PORTS[port_key]
        return {
            "role": role,
            "inputs": {k: v for k, v in port["inputs"].items() if k in pm},
            "outputs": {k: v for k, v in port["outputs"].items() if k in pm},
        }

    # 1. Core phase steps (`prefill`, `decode`, `verify`) from `config/pipeline_graph.toml`
    for ph_name in ("prefill", "decode", "verify"):
        for item in _CORE_PHASES[ph_name]["items"]:
            tok, port_key = str(item[0]), str(item[1])
            if len(item) >= 3 and not conds.get(str(item[2]), False):
                continue
            targets = role_groups.get(tok, [tok] if tok in roles_spec else [])
            for rname in targets:
                steps[ph_name].append(_step(rname, port_key))

    # 2. Core phase verified ABI edges
    for nrole in norm_roles:
        npm = _param_map_for_role(roles_spec, nrole)
        if "embed_lookup" in roles_spec:
            for mode in ("prefill", "decode"):
                if "x_q_in" in npm:
                    _add_edge(mode, "embed_lookup", "y_out", nrole, "x_q_in", "hidden_res")
                    _add_edge(mode, "embed_lookup", "y_scales", nrole, "x_scales_in", "hidden_res")
                elif "x_in" in npm:
                    _add_edge(mode, "embed_lookup", "y_out", nrole, "x_in", "hidden_res")
                    if proj_p and "res_q_in" in proj_p:
                        _add_edge(mode, "embed_lookup", "y_out", "proj", "res_q_in", "hidden_res")
                        _add_edge(mode, "embed_lookup", "y_scales", "proj", "res_scales_in", "hidden_res")
        for pr in proj_roles:
            pr_p = _param_map_for_role(roles_spec, pr)
            pr_is_fp8 = "x_e4m3_u32" in pr_p
            for mode in ("prefill", "decode"):
                if nrole == "norm_quant_fp8" or pr_is_fp8:
                    if pr_is_fp8 and "y_e4m3_u32" in npm:
                        for fp, tp in _CORE_EDGES["norm_to_proj_fp8"]:
                            _add_edge(mode, nrole, fp, pr, tp, "norm_act")
                else:
                    for fp, tp in _CORE_EDGES["norm_to_proj_int"]:
                        _add_edge(mode, nrole, fp, pr, tp, "norm_act")
                if "d_out_q" in pr_p and "x_q_in" in npm:
                    _add_edge(mode, pr, "d_out_q", nrole, "x_q_in", "hidden_res")
                    _add_edge(mode, pr, "d_out_scales", nrole, "x_scales_in", "hidden_res")
                elif "d_c" in pr_p and "x_in" in npm:
                    _add_edge(mode, pr, "d_c", nrole, "x_in", "hidden_res")
        if "proj_nvfp4_qmma" in roles_spec:
            _add_edge("prefill", nrole, "y_e4m3_u32", "proj_nvfp4_qmma", "x_e4m3", "norm_act")
            _add_edge("prefill", nrole, "y_scale", "proj_nvfp4_qmma", "scale_a", "norm_act")
        if "proj_fp4_omma" in roles_spec:
            om_p = _param_map_for_role(roles_spec, "proj_fp4_omma")
            _add_edge("prefill", nrole, "y_fp4_u32", "proj_fp4_omma", "a_fp4", "norm_act")
            _add_edge("prefill", nrole, "y_scales_ue4m3", "proj_fp4_omma", "sfa_words", "norm_act")
            if "d_out_q" in om_p and "x_q_in" in npm:
                _add_edge("prefill", "proj_fp4_omma", "d_out_q", nrole, "x_q_in", "hidden_res")
                _add_edge("prefill", "proj_fp4_omma", "d_out_scales", nrole, "x_scales_in", "hidden_res")
        for pdr in pd_roles:
            pdr_p = _param_map_for_role(roles_spec, pdr)
            if nrole != "norm_quant_fp8":
                for fp, tp in _CORE_EDGES["norm_to_proj_decode"]:
                    _add_edge("decode", nrole, fp, pdr, tp, "norm_act")
            if "d_out_q" in pdr_p and "x_q_in" in npm:
                _add_edge("decode", pdr, "d_out_q", nrole, "x_q_in", "hidden_res")
                _add_edge("decode", pdr, "d_out_scales", nrole, "x_scales_in", "hidden_res")
            elif "d_out" in pdr_p and "x_in" in npm:
                _add_edge("decode", pdr, "d_out", nrole, "x_in", "hidden_res")
            if "residual_bias_cast" in roles_spec:
                for fp, tp, tn in _CORE_EDGES["rbc_to_proj_decode"]:
                    _add_edge("decode", "residual_bias_cast", fp, pdr, tp, tn)
                if "y_out" in pdr_p:
                    _add_edge("decode", pdr, "y_out", "residual_bias_cast", "x_in", "qkv_out")
            if "x_f32" in pdr_p and ad_p:
                if "d_out" in ad_p:
                    _add_edge("decode", "attn_decode", "d_out", pdr, "x_f32", "attn_out")
                elif "part_o" in ad_p:
                    _add_edge("decode", "attn_decode", "part_o", pdr, "x_f32", "scratch_splitkv")
        if "proj_s8_tiled" in roles_spec and nrole != "norm_quant_fp8":
            _add_edge("prefill", nrole, "y_q_u32", "proj_s8_tiled", "x_u4", "norm_act")
            _add_edge("prefill", nrole, "y_scale", "proj_s8_tiled", "scale_a", "norm_act")
            _add_edge("prefill", "proj_s8_tiled", "d_c", "residual_bias_cast", "x_in", "qkv_out")
        for r_isa in rung_isa_roles:
            if nrole != "norm_quant_fp8":
                for fp, tp in _CORE_EDGES["norm_to_rung_isa"]:
                    _add_edge("prefill", nrole, fp, r_isa, tp, "norm_act")
            _add_edge("prefill", r_isa, "d_c", "residual_bias_cast", "x_in", "qkv_out")
            _add_edge("prefill", r_isa, "d_out", "residual_bias_cast", "x_in", "qkv_out")
        if "x_q_in" in npm:
            _add_edge("prefill", "svd_residual_uz_add", "y_q", nrole, "x_q_in", "qkv_out")
            _add_edge("prefill", "bmf_epi_ue8m7", "y_q_out", nrole, "x_q_in", "qkv_out")
        if nrole != "norm_quant_fp8":
            for spec in _CORE_EDGES["non_fp8_norm_fanout"]:
                to_r = str(spec["to"])
                if to_r not in roles_spec:
                    continue
                for mode in spec["modes"]:
                    for fp, tp in spec["pairs"]:
                        _add_edge(str(mode), nrole, str(fp), to_r, str(tp), "norm_act")
        if "proj_fp4_tcgen05" in roles_spec:
            tc_p = _param_map_for_role(roles_spec, "proj_fp4_tcgen05")
            _add_edge("prefill", nrole, "y_scale", "proj_fp4_tcgen05", "scale_a", "norm_act")
            if "d_out_q" in tc_p and "x_q_in" in npm:
                _add_edge("prefill", "proj_fp4_tcgen05", "d_out_q", nrole, "x_q_in", "hidden_res")
                _add_edge("prefill", "proj_fp4_tcgen05", "d_out_scales", nrole, "x_scales_in", "hidden_res")
        if "residual_bias_cast" in roles_spec:
            for mode in ("prefill", "decode"):
                _add_edge(mode, "residual_bias_cast", "y_q_u32", nrole, "x_q_in", "hidden_res")
                _add_edge(mode, "residual_bias_cast", "y_scales", nrole, "x_scales_in", "hidden_res")
                _add_edge(mode, "embed_lookup", "y_out", "residual_bias_cast", "x_in", "hidden_res")
                if proj_p and "d_c" in proj_p:
                    _add_edge(mode, "proj", "d_c", "residual_bias_cast", "x_in", "hidden_res")
                elif "proj_s8" in roles_spec:
                    _add_edge(mode, "proj_s8", "d_c", "residual_bias_cast", "x_in", "hidden_res")
        if "q_nope_i8" in ad_p:
            _add_edge("decode", nrole, "y_q_u32", "attn_decode", "q_nope_i8", "norm_act")
        if "q_nope_i8" in av_p:
            _add_edge("verify", nrole, "y_q_u32", "attn_verify", "q_nope_i8", "norm_act")
        if ap_p and "y_q_u32" in npm:
            _add_edge("prefill", nrole, "y_q_u32", "attn_prefill", "q_i8", "norm_act")
        if "attn_prefill_dp4a" in roles_spec:
            _add_edge("prefill", nrole, "y_q_u32", "attn_prefill_dp4a", "q_i8", "norm_act")
            _add_edge("prefill", nrole, "y_scale", "attn_prefill_dp4a", "q_scales", "norm_act")

    for mode, fr, fp, tr, tp, tn in _CORE_EDGES["static_core_edges"]:
        _add_edge(str(mode), str(fr), str(fp), str(tr), str(tp), str(tn))

    if "residual_bias_cast" in roles_spec and ad_p:
        if "d_out" in ad_p:
            _add_edge("decode", "attn_decode", "d_out", "residual_bias_cast", "x_in", "attn_out")
        elif "part_o" in ad_p:
            _add_edge("decode", "attn_decode", "part_o", "residual_bias_cast", "x_in", "scratch_splitkv")
    for src_r, src_p, modes in (("proj", proj_p, ("prefill", "decode")), ("proj_decode", pd_p, ("decode",))):
        if src_p and qk_p:
            for mode in modes:
                if "d_out_q" in src_p and "k_q_in" in qk_p:
                    for fp, tp in (("d_out_q", "k_q_in"), ("d_out_scales", "k_scales_in"), ("d_out_q", "v_q_in"), ("d_out_scales", "v_scales_in")):
                        _add_edge(mode, src_r, fp, "norm_qk_rope_kv", tp, "qkv_out")
                elif ("d_c" if src_r == "proj" else "d_out") in src_p and "k_in" in qk_p:
                    op_out = "d_c" if src_r == "proj" else "d_out"
                    _add_edge(mode, src_r, op_out, "norm_qk_rope_kv", "k_in", "qkv_out")
                    _add_edge(mode, src_r, op_out, "norm_qk_rope_kv", "v_in", "qkv_out")
        if src_p and qq_p:
            for mode in modes:
                if "d_out_q" in src_p and "q_q_in" in qq_p:
                    _add_edge(mode, src_r, "d_out_q", "norm_qk_rope_q", "q_q_in", "qkv_out")
                    _add_edge(mode, src_r, "d_out_scales", "norm_qk_rope_q", "q_scales_in", "qkv_out")
                elif ("d_c" if src_r == "proj" else "d_out") in src_p and "q_in" in qq_p:
                    _add_edge(mode, src_r, "d_c" if src_r == "proj" else "d_out", "norm_qk_rope_q", "q_in", "qkv_out")
    if "ue8m7_to_row" in roles_spec:
        for mode, ar, apm in (("prefill", "attn_prefill", ap_p), ("decode", "attn_decode", ad_p), ("verify", "attn_verify", av_p)):
            if apm and "d_out_q" in apm:
                _add_edge(mode, ar, "d_out_q", "ue8m7_to_row", "x_q_in", "attn_out")
                _add_edge(mode, ar, "d_out_scales", "ue8m7_to_row", "x_scales_in", "attn_out")
        for fr, fpm, fmodes in (("proj_s4", ps4_p, ("prefill",)), ("proj_ffn_act", pfa_p, ("prefill", "decode"))):
            if not fpm:
                continue
            for mode in fmodes:
                if "d_out_i8" in fpm:
                    _add_edge(mode, fr, "d_out_i8", "ue8m7_to_row", "x_q_in", "ffn_act")
                elif "d_out_q" in fpm:
                    _add_edge(mode, fr, "d_out_q", "ue8m7_to_row", "x_q_in", "ffn_act")
                _add_edge(mode, fr, "d_out_scales", "ue8m7_to_row", "x_scales_in", "ffn_act")
        for mode in ("prefill", "decode", "verify"):
            for fp, tp in _CORE_EDGES["ue8m7_to_proj"]:
                _add_edge(mode, "ue8m7_to_row", fp, "proj", tp, "norm_act")
        for fp, tp in _CORE_EDGES["ue8m7_to_proj_decode"]:
            _add_edge("decode", "ue8m7_to_row", fp, "proj_decode", tp, "norm_act")
        for mode in ("prefill", "decode"):
            for fp, tp in _CORE_EDGES["ue8m7_to_proj_s8"]:
                _add_edge(mode, "ue8m7_to_row", fp, "proj_s8", tp, "norm_act")
    for act_role in ("act_swiglu", "act_silu"):
        if act_role in roles_spec:
            for mode in ("prefill", "decode"):
                if proj_p and "d_c" in proj_p:
                    _add_edge(mode, "proj", "d_c", act_role, "x_in", "qkv_out")
                elif "proj_s8" in roles_spec:
                    _add_edge(mode, "proj_s8", "d_c", act_role, "x_in", "qkv_out")
                _add_edge(mode, act_role, "y_q_u32", "proj", "x_u4", "ffn_act")
                _add_edge(mode, act_role, "y_scale", "proj", "scale_a", "ffn_act")
                _add_edge(mode, act_role, "y_q_u32", "proj_s8", "x_i8", "ffn_act")
                _add_edge(mode, act_role, "y_scale", "proj_s8", "scale_a", "ffn_act")
    if qk_p:
        for mode, dst_r, dst_pm in (("decode", "attn_decode", ad_p), ("verify", "attn_verify", av_p), ("verify", "attn_verify_imma", avi_p)):
            if not dst_pm:
                continue
            d_kv = (roles_spec.get(dst_r) or {}).get("kv_contract") or {}
            eff_pack = str(d_kv.get("kv_pack") or kv_pack) if mode == "verify" else kv_pack
            if eff_pack == "paged_4k":
                _add_edge(mode, "norm_qk_rope_kv", "kv_pages", dst_r, "kv_pages", "kv_pages")
            else:
                for sp, dp in _KV_PLANAR_PAIRS:
                    _add_edge(mode, "norm_qk_rope_kv", sp, dst_r, dp, "kv_pages")
    if ad_p and proj_p:
        if "d_out_q" in ad_p and "res_q_in" in proj_p:
            _add_edge("decode", "attn_decode", "d_out_q", "proj", "res_q_in", "attn_out")
            _add_edge("decode", "attn_decode", "d_out_scales", "proj", "res_scales_in", "attn_out")
        elif "d_out" in ad_p and "res_in" in proj_p:
            _add_edge("decode", "attn_decode", "d_out", "proj", "res_in", "attn_out")
    if av_p and proj_p:
        if "d_out_q" in av_p and "res_q_in" in proj_p:
            _add_edge("verify", "attn_verify", "d_out_q", "proj", "res_q_in", "attn_out")
            _add_edge("verify", "attn_verify", "d_out_scales", "proj", "res_scales_in", "attn_out")
        elif "out_f32" in av_p and "res_in" in proj_p:
            _add_edge("verify", "attn_verify", "out_f32", "proj", "res_in", "attn_out")
    if not active_norm_p and ap_p and nq_p and "y_q_u32" in nq_p:
        _add_edge("prefill", "norm_quant", "y_q_u32", "attn_prefill", "q_i8", "norm_act")

    # 3. Domain-specific phases (`l2`, `moe`, `frontier`, `diffusion`, `recur`, `vision`, `train`, `ring`, `requant`)
    for dp in _DOMAIN_PHASES:
        ph_name = str(dp["name"])
        if "trigger_roles" in dp:
            active = any(str(r) in roles_spec for r in dp["trigger_roles"])
        elif "trigger_prefix" in dp:
            pref = str(dp["trigger_prefix"])
            active = any(r.startswith(pref) for r in roles_spec)
        elif "trigger_selector" in dp:
            active = any(str(r) in roles_spec for r in _SELECTORS[str(dp["trigger_selector"])])
        else:
            active = False
        if not active:
            continue
        steps[ph_name] = []
        for tname, tspec in (_DOMAIN_TENSORS.get(ph_name) or {}).items():
            tensors.setdefault(tname, _tensor_entry(tspec))
        if "items_from_selector" in dp:
            sel_k, port_k = str(dp["items_from_selector"][0]), str(dp["items_from_selector"][1])
            for rname in _SELECTORS[sel_k]:
                if str(rname) in roles_spec:
                    steps[ph_name].append(_step(str(rname), port_k))
        else:
            for item in dp.get("items") or ():
                rname, port_k = str(item[0]), str(item[1])
                if rname in roles_spec:
                    steps[ph_name].append(_step(rname, port_k))
        for edge_spec in dp.get("edges") or ():
            fr, fp, tr, tp, tn = (str(x) for x in edge_spec)
            if tr == "$active_norm":
                if not active_norm_role:
                    continue
                tr = active_norm_role
            _add_edge(ph_name, fr, fp, tr, tp, tn)

    repack_roles = sorted(r for r in roles_spec if r.startswith("repack_"))
    if repack_roles:
        steps["repack"] = []
        for tname, tspec in (_DOMAIN_TENSORS.get("repack") or {}).items():
            tensors.setdefault(tname, _tensor_entry(tspec))
        for rname in repack_roles:
            pm = _param_map_for_role(roles_spec, rname)
            ins = {k: "weight_repack" for k, v in pm.items() if int(v.get("ptr_depth") or 0) > 0 and str(v.get("c_type") or "").startswith("const ")}
            outs = {k: "weight_repack" for k, v in pm.items() if int(v.get("ptr_depth") or 0) > 0 and not str(v.get("c_type") or "").startswith("const ")}
            steps["repack"].append({"role": rname, "inputs": ins, "outputs": outs})

    return {"profile": profile, "tensors": tensors, "steps": steps, "edges": edges}
