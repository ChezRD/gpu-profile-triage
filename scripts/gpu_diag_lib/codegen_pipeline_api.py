"""Thin loader for pure-C11 typed pipeline API and layer executor templates."""
from __future__ import annotations

from typing import Any

from .codegen_core import resolve_template_dir
from .config_loader import load_abi_schema_cfg, load_bundle_roles_cfg, load_codecs_cfg

_TMPL_DIR = resolve_template_dir("common_runtime")
_ROLES_CFG = load_bundle_roles_cfg()
_PIPE_API_CFG = _ROLES_CFG["pipeline_api"]
_SCALAR_C11_MAP: dict[str, str] = {str(k): str(v) for k, v in _PIPE_API_CFG["scalar_c11_map"].items()}
_ROLE_HAS_FLAGS: dict[str, str] = {str(k): str(v) for k, v in _PIPE_API_CFG["role_has_flags"].items()}
_LINEAR_CONTRACT_CFG = _PIPE_API_CFG["linear_contract"]
_LINEAR_BIND_MAP: dict[str, str] = {str(k): str(v) for k, v in _PIPE_API_CFG["linear_bind_map"].items()}
_EXT_GEMV_ROW_BYTES: dict[str, tuple[int, int]] = {
    str(k): (int(v[0]), int(v[1])) for k, v in _PIPE_API_CFG["ext_gemv_row_bytes"].items()
}
_BMF_ROLES_SET: frozenset[str] = frozenset(str(x) for x in _ROLES_CFG["bmf"]["roles"])
_BMF_CODECS_LIST: tuple[str, ...] = tuple(str(x) for x in _ROLES_CFG["bmf"]["codecs"])


def _ident(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def _c11_param_field(p: dict[str, Any], idx: int) -> tuple[str, str]:
    pnm = _ident(str(p.get("name") or f"arg{idx}"))
    if int(p.get("ptr_depth") or 0) > 0:
        return "uint64_t", pnm
    return _SCALAR_C11_MAP.get(str(p.get("kind") or "i32"), "int32_t"), pnm


def _param_map(roles_spec: dict[str, dict[str, Any]], role: str) -> dict[str, dict[str, Any]]:
    rs = roles_spec.get(role) or {}
    return {str(p.get("name")): p for p in (rs.get("c_abi_params") or []) if isinstance(p, dict)}


def _is_u16_ptr(p: dict[str, Any] | None) -> bool:
    return bool(p and "uint16_t" in str(p.get("c_type") or ""))


def _is_f32_ptr(p: dict[str, Any] | None) -> bool:
    return bool(p and "float" in str(p.get("c_type") or "") and int(p.get("ptr_depth") or 0) > 0)


def _bind_lines(var_nm: str, pm: dict[str, dict[str, Any]], mapping: dict[str, str]) -> str:
    return "\n".join(f"    {var_nm}.{k} = {expr};" for k, expr in mapping.items() if k in pm)


def _has_attn_splitkv(roles_spec: dict[str, dict[str, Any]]) -> bool:
    return "n_splits" in _param_map(roles_spec, "attn_decode")


def _attn_reduce_is_i8(roles_spec: dict[str, dict[str, Any]]) -> bool:
    ad_p = _param_map(roles_spec, "attn_decode")
    return "q_scales_ue8m7" in ad_p or _is_u16_ptr(ad_p.get("q_scales"))


def _render_role_decls(roles_spec: dict[str, dict[str, Any]]) -> str:
    out: list[str] = []
    for role in sorted(roles_spec):
        rid = _ident(role)
        params = list((roles_spec[role] or {}).get("c_abi_params") or [])
        out.append(f"typedef struct CgArgs_{rid} {{")
        for idx, p in enumerate(params):
            ct, fnm = _c11_param_field(p, idx)
            out.append(f"    {ct} {fnm};")
        if not params:
            out.append("    int32_t reserved;")
        out.append(f"}} CgArgs_{rid};")
        out.append(
            f"int32_t cg_launch_{rid}(const CgRuntimeCtx* ctx, const char* symbol_opt, "
            "uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t dyn_smem_bytes, "
            f"void* stream, const CgArgs_{rid}* args);"
        )
    return "\n".join(out)


def _render_role_launch_fns(roles_spec: dict[str, dict[str, Any]]) -> str:
    out: list[str] = []
    for role in sorted(roles_spec):
        rid = _ident(role)
        params = list((roles_spec[role] or {}).get("c_abi_params") or [])
        sig = (
            f"int32_t cg_launch_{rid}(const CgRuntimeCtx* ctx, const char* symbol_opt, "
            "uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t dyn_smem_bytes, "
            f"void* stream, const CgArgs_{rid}* args)"
        )
        sel = f'if (sym == NULL && (cg_runtime_select_variant(ctx, "{role}", 1, 1, 1, &sym) < 0 || sym == NULL)) return -1;'
        if params:
            refs = ", ".join(f"(void*)&local_a.{_c11_param_field(p, i)[1]}" for i, p in enumerate(params))
            body = f"CgArgs_{rid} local_a = *args; void* kp[] = {{ {refs} }}; return cg_runtime_launch_role(ctx, \"{role}\", sym, grid_x, grid_y, grid_z, dyn_smem_bytes, stream, kp);"
        else:
            body = f'return cg_runtime_launch_role(ctx, "{role}", sym, grid_x, grid_y, grid_z, dyn_smem_bytes, stream, NULL);'
        out.append(f"{sig} {{ if (ctx == NULL || args == NULL) return -1; const char* sym = symbol_opt; {sel} {body} }}")
    return "\n".join(out)


def _splitk_reduce_is_i8(roles_spec: dict[str, dict[str, Any]]) -> bool:
    pr_p = _param_map(roles_spec, "proj")
    if "d_out_q" in pr_p:
        return True
    psk = roles_spec.get("proj_splitk") or {}
    return any(("i8_ue8m7" in str(v.get("symbol") or "") or "i16_ue8m7" in str(v.get("symbol") or "")) for v in (psk.get("variants") or []))


def _render_extra_launch(roles_spec: dict[str, dict[str, Any]]) -> tuple[str, str]:
    decls: list[str] = []
    impls: list[str] = []
    if _has_attn_splitkv(roles_spec):
        is_i8 = _attn_reduce_is_i8(roles_spec)
        out_f = "uint64_t d_out_q; uint64_t d_out_scales;" if is_i8 else "uint64_t d_out;"
        refs = (
            "(void*)&la.part_o, (void*)&la.part_m, (void*)&la.part_l, "
            + ("(void*)&la.d_out_q, (void*)&la.d_out_scales, " if is_i8 else "(void*)&la.d_out, ")
            + "(void*)&la.n_q_heads, (void*)&la.n_splits"
        )
        decls.append(
            f"typedef struct CgArgs_attn_decode_reduce {{ uint64_t part_o; uint64_t part_m; uint64_t part_l; {out_f} int32_t n_q_heads; int32_t n_splits; }} CgArgs_attn_decode_reduce;\n"
            "int32_t cg_launch_attn_decode_reduce(const CgRuntimeCtx* ctx, const char* reduce_sym, uint32_t grid_x, uint32_t grid_y, void* stream, const CgArgs_attn_decode_reduce* args);"
        )
        impls.append(
            "int32_t cg_launch_attn_decode_reduce(const CgRuntimeCtx* ctx, const char* reduce_sym, uint32_t grid_x, uint32_t grid_y, void* stream, const CgArgs_attn_decode_reduce* args) "
            f"{{ if (ctx == NULL || reduce_sym == NULL || args == NULL) return -1; CgArgs_attn_decode_reduce la = *args; void* kp[] = {{ {refs} }}; return cg_runtime_launch_role(ctx, \"attn_decode\", reduce_sym, grid_x, grid_y, 1u, 0u, stream, kp); }}"
        )
    if "proj_splitk" in roles_spec:
        sk_i8 = _splitk_reduce_is_i8(roles_spec)
        if sk_i8:
            sk_f = "uint64_t d_part; uint64_t res_q_in; uint64_t res_scales_in; uint64_t d_out_q; uint64_t d_out_scales; float mix_scale; int32_t m_dim; int32_t n_dim; int32_t n_splits;"
            sk_refs = "(void*)&la.d_part, (void*)&la.res_q_in, (void*)&la.res_scales_in, (void*)&la.d_out_q, (void*)&la.d_out_scales, (void*)&la.mix_scale, (void*)&la.m_dim, (void*)&la.n_dim, (void*)&la.n_splits"
        else:
            sk_f = "uint64_t d_part; uint64_t res_in; uint64_t d_c; float mix_scale; int32_t m_dim; int32_t n_dim; int32_t n_splits;"
            sk_refs = "(void*)&la.d_part, (void*)&la.res_in, (void*)&la.d_c, (void*)&la.mix_scale, (void*)&la.m_dim, (void*)&la.n_dim, (void*)&la.n_splits"
        decls.append(
            f"typedef struct CgArgs_proj_splitk_reduce {{ {sk_f} }} CgArgs_proj_splitk_reduce;\n"
            "int32_t cg_launch_proj_splitk_reduce(const CgRuntimeCtx* ctx, const char* reduce_sym, uint32_t grid_x, uint32_t grid_y, void* stream, const CgArgs_proj_splitk_reduce* args);"
        )
        impls.append(
            "int32_t cg_launch_proj_splitk_reduce(const CgRuntimeCtx* ctx, const char* reduce_sym, uint32_t grid_x, uint32_t grid_y, void* stream, const CgArgs_proj_splitk_reduce* args) "
            f"{{ if (ctx == NULL || reduce_sym == NULL || args == NULL) return -1; CgArgs_proj_splitk_reduce la = *args; void* kp[] = {{ {sk_refs} }}; return cg_runtime_launch_role(ctx, \"proj_splitk\", reduce_sym, grid_x, grid_y, 1u, 0u, stream, kp); }}"
        )
    return "\n".join(decls), "\n".join(impls)


def _role_flags(roles_spec: dict[str, dict[str, Any]]) -> str:
    nq_spec = roles_spec.get("norm_quant") or {}
    nq_p = _param_map(roles_spec, "norm_quant")
    ps4_p = _param_map(roles_spec, "proj_s4")
    pd_p = _param_map(roles_spec, "proj_decode")
    fo_p = _param_map(roles_spec, "proj_fp4_omma")
    ft_p = _param_map(roles_spec, "proj_fp4_tcgen05")
    av_p = _param_map(roles_spec, "attn_verify")
    avi_p = _param_map(roles_spec, "attn_verify_imma")
    ap_p = _param_map(roles_spec, "attn_prefill")
    apd_p = _param_map(roles_spec, "attn_prefill_dp4a")
    ad_p = _param_map(roles_spec, "attn_decode")
    qk_kv = (roles_spec.get("norm_qk_rope_kv") or {}).get("kv_contract") or {}
    kv_is_paged = str(qk_kv.get("kv_pack") or "planar").strip().lower() == "paged_4k"
    dn_p = _param_map(roles_spec, "l2_down_resadd_norm")
    norm_is_fp8 = ("y_e4m3_u32" in nq_p) or (str(nq_spec.get("mode") or "") == "rmsnorm_quant_fp8")
    proj_decode_needs_f32 = (
        ("x_f32" in pd_p)
        and ("x_q_u4" not in pd_p)
        and ("x_i8" not in pd_p)
        and ("x_u32" not in pd_p)
    )
    proj_spec = roles_spec.get("proj") or {}
    proj_cname = str(proj_spec.get("weight_codec") or proj_spec.get("mode") or "")
    wc_map = load_codecs_cfg()["weight_codecs"]
    proj_default_basis_fwht = int(str((wc_map.get(proj_cname) or {}).get("required_basis") or "NONE") == "FWHT_128")
    flags: dict[str, int] = {macro: int(role in roles_spec) for macro, role in _ROLE_HAS_FLAGS.items()}
    flags.update({
        "CG_PIPE_NORM_IS_FP8": int(norm_is_fp8),
        "CG_PIPE_PROJ_DEFAULT_BASIS_FWHT": proj_default_basis_fwht,
        "CG_PIPE_KV_IS_PAGED": int(kv_is_paged),
        "CG_PIPE_PROJ_DECODE_I8": int("d_out_q" in pd_p),
        "CG_PIPE_PROJ_DECODE_NEEDS_F32": int(proj_decode_needs_f32),
        "CG_PIPE_SPLITK_RED_I8": int(_splitk_reduce_is_i8(roles_spec)),
        "CG_PIPE_PROJ_S4_HAS_KEEPER": int("x_keep_u4" in ps4_p),
        "CG_PIPE_HAS_PROJ_FP4": int(("proj_fp4_tcgen05" in roles_spec) or ("proj_fp4_omma" in roles_spec)),
        "CG_PIPE_PROJ_FP4_TCGEN05_I8": int("d_out_q" in ft_p),
        "CG_PIPE_PROJ_FP4_OMMA_I8": int("d_out_q" in fo_p),
        "CG_PIPE_HAS_ATTN_SPLITKV": int(_has_attn_splitkv(roles_spec)),
        "CG_PIPE_ATTN_RED_I8": int(_attn_reduce_is_i8(roles_spec)),
        "CG_PIPE_ATTN_PREFILL_I8": int("d_out_q" in ap_p),
        "CG_PIPE_ATTN_PREFILL_DP4A_I8": int("d_out_q" in apd_p),
        "CG_PIPE_ATTN_DECODE_I8": int(_attn_reduce_is_i8(roles_spec) if _has_attn_splitkv(roles_spec) else ("d_out_q" in ad_p)),
        "CG_PIPE_ATTN_DECODE_IS_MLA": int("c_kv_i8" in ad_p),
        "CG_PIPE_ATTN_VERIFY_NEEDS_F32": int("d_out" in av_p or "out_f32" in av_p),
        "CG_PIPE_ATTN_VERIFY_QHEAD_GRID": int("d_out" in av_p and "out_f32" not in av_p),
        "CG_PIPE_ATTN_VERIFY_IMMA_NEEDS_F32": int("out_f32" in avi_p),
        "CG_PIPE_ATTN_VERIFY_IMMA_NEEDS_I8": int("d_out_q" in avi_p),
        "CG_PIPE_L2_DOWN_I8": int("x_scales" in dn_p),
    })
    return "\n".join(f"#define {k} {v}" for k, v in flags.items())


def _build_bindings(roles_spec: dict[str, dict[str, Any]]) -> dict[str, str]:
    nq_p = _param_map(roles_spec, "norm_quant")
    nq4_p = _param_map(roles_spec, "norm_quant_fp4")
    nrq_p = _param_map(roles_spec, "norm_rot_quant")
    pr_p = _param_map(roles_spec, "proj")
    pd_p = _param_map(roles_spec, "proj_decode")
    dp_p = _param_map(roles_spec, "proj_dp4a")
    psk_p = _param_map(roles_spec, "proj_splitk")
    fo_p = _param_map(roles_spec, "proj_fp4_omma")
    ft_p = _param_map(roles_spec, "proj_fp4_tcgen05")
    s8_p = _param_map(roles_spec, "proj_s8")
    asg_p = _param_map(roles_spec, "act_swiglu")
    asl_p = _param_map(roles_spec, "act_silu")
    ffn_p = _param_map(roles_spec, "proj_ffn_act")
    qk_p = _param_map(roles_spec, "norm_qk_rope_kv")
    qq_p = _param_map(roles_spec, "norm_qk_rope_q")
    ps4_p = _param_map(roles_spec, "proj_s4")
    ad_p = _param_map(roles_spec, "attn_decode")
    ap_p = _param_map(roles_spec, "attn_prefill")
    apd_p = _param_map(roles_spec, "attn_prefill_dp4a")
    av_p = _param_map(roles_spec, "attn_verify")
    gu_p = _param_map(roles_spec, "l2_gate_up_act")
    dn_p = _param_map(roles_spec, "l2_down_resadd_norm")
    return {
        "@@BIND_NORM_QUANT@@": _bind_lines("na", nq_p, {
            "x_in": "sc->resid_f32 ? sc->resid_f32 : in_q",
            "x_q_in": "in_q", "x_scales_in": "in_sc",
            "w_or_up": "gamma_ptr", "gamma": "gamma_ptr",
            "y_q_u32": "sc->act_q", "y_e4m3_u32": "sc->act_q",
            "y_scale": "sc->act_scale_f32",
            "y_sum": "sc->act_sum_i32",
            "n_rows": "step->n_tokens", "d_dim": "step->hidden_size", "eps": "step->eps",
        }),
        "@@BIND_NORM_QUANT_FP4@@": _bind_lines("nq4", nq4_p, {
            "x_in": "sc->resid_f32 ? sc->resid_f32 : in_q",
            "x_q_in": "in_q", "x_scales_in": "in_sc",
            "gamma": "gamma_ptr", "y_fp4_u32": "sc->act_q", "y_scales_ue4m3": "sc->act_scale_f32",
            "n_rows": "step->n_tokens", "d_dim": "step->hidden_size", "eps": "step->eps",
        }),
        "@@BIND_NORM_ROT_QUANT@@": _bind_lines("na", nrq_p, {
            "x_in": "sc->resid_f32 ? sc->resid_f32 : in_q",
            "x_q_in": "in_q", "x_scales_in": "in_sc",
            "q_mat": "gamma_ptr",
            "y_q_u32": "sc->act_q", "y_scale": "sc->act_scale_f32", "y_sum": "sc->act_sum_i32",
            "n_rows": "step->n_tokens", "d_dim": "step->hidden_size", "eps": "step->eps",
            "kron_m": "(step->kron_m > 0 ? step->kron_m : 3)",
        }),
        "@@BIND_UE8M7_TO_ROW@@": _bind_lines("u2r", _param_map(roles_spec, "ue8m7_to_row"), {
            "x_q_in": "in_q", "x_scales_in": "in_sc",
            "y_q_u32": "out_q", "y_scale": "out_sc_f32", "y_sum": "out_sum_i32",
            "n_rows": "n_rows", "d_dim": "d_dim",
        }),
        "@@BIND_PROJ@@": _bind_lines("pa", pr_p, {
            "x_u4": "in_q", "a_u4": "in_q", "x_i8": "in_q",
            "x_e4m3_u32": "in_q", "x_e4m3": "in_q",
            "w_raw": "w_raw", "b_raw": "w_raw", "w_blocks": "w_raw", "w_fp8_u32": "w_raw",
            "w_e4m3_u32": "w_raw", "w_packed": "w_raw", "w_codes": "w_raw", "w_tiles": "w_raw",
            "w_words": "w_raw", "w_hi4_u32": "w_raw", "w_lo2_u32": "w_aux",
            "w_lo1_u32": "(g_lut != 0u ? g_lut : (w_aux != 0u ? (w_aux + (uint64_t)n_dim * (uint64_t)(k_dim >> 2)) : 0u))",
            "w_scales_u16": "w_scales", "x_scales_u16": "in_sc_f32",
            "w8_u32": "w_raw", "w8_scales_u16": "w_scales", "w4_u32": "w_aux", "w4_scales_u16": "g_lut",
            "k_split": "(k_dim >> 1)", "aux_ptr": "w_aux", "res_shift_num": "8",
            "g_lut": "g_lut", "w_aux": "w_aux",
            "scale_a": "in_sc_f32", "x_scales": "in_sc_f32", "x_sum": "sc->act_sum_i32",
            "scale_b_f16": "w_scales", "scale_b": "w_scales",
            "w_scales": "w_scales", "row_scales": "w_scales",
            "tensor_scale": "step->tensor_scale",
            "res_q_in": "res_q", "res_scales_in": "res_sc", "res_in": "sc->resid_f32",
            "d_out_q": "out_q", "d_out_scales": "out_sc", "d_out_i8": "out_q",
            "d_out": "sc->d_out_f32", "d_c": "sc->d_out_f32",
            "mix_scale": "mix_scale", "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_dim": "k_dim",
        }),
        "@@BIND_PROJ_DECODE@@": _bind_lines("da", pd_p, {
            "w_q4_u4": "w_raw", "w_data": "w_raw", "w_u4": "w_raw",
            "w_blocks": "w_raw", "w_u32": "w_raw", "w_words": "w_raw",
            "w_tiles": "w_raw", "w_base": "w_raw", "w_packed": "w_raw", "w_codes": "w_raw",
            "w_hi4_u32": "w_raw", "w_lo2_u32": "w_aux",
            "w_lo1_u32": "(g_lut != 0u ? g_lut : (w_aux != 0u ? (w_aux + (uint64_t)n_dim * (uint64_t)(k_dim >> 2)) : 0u))",
            "w_scales_u16": "w_scales", "x_scales_u16": "in_sc_f32",
            "w8_u32": "w_raw", "w8_scales_u16": "w_scales", "w4_u32": "w_aux", "w4_scales_u16": "g_lut",
            "k_split": "(k_dim >> 1)", "aux_ptr": "w_aux", "res_shift_num": "8",
            "g_lut": "g_lut", "g_scales": "w_aux",
            "w_scales_f16": "w_aux ? w_aux : w_scales", "w_scales": "w_scales",
            "w_row_scales_f16": "w_scales", "row_scales": "w_scales",
            "x_q_u4": "in_q", "x_i8": "in_q", "x_u32": "in_q",
            "x_f32": "sc->resid_f32",
            "x_scale_row": "in_sc_f32", "x_scales": "in_sc_f32",
            "scale_a": "in_sc_f32", "x_sum": "sc->act_sum_i32",
            "res_q_in": "res_q", "res_scales_in": "res_sc",
            "d_out_q": "out_q", "d_out_scales": "out_sc", "mix_scale": "mix_scale",
            "d_out": "sc->d_out_f32", "y_out": "sc->d_out_f32", "d_y": "sc->d_out_f32",
            "n_out": "n_dim", "n_dim": "n_dim", "k_dim": "k_dim",
            "tensor_scale": "step->tensor_scale",
        }),
        "@@BIND_PROJ_DP4A@@": _bind_lines("dp", dp_p, {
            "x_i8": "in_q", "w_i8": "w_raw", "scale_a": "in_sc_f32",
            "row_scales": "w_scales", "d_c": "sc->d_out_f32",
            "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_dim": "k_dim",
        }),
        "@@BIND_PROJ_FP4_OMMA@@": _bind_lines("fo", fo_p, {
            "a_fp4": "in_q", "b_fp4": "w_raw",
            "sfa_words": "in_sc_f32", "sfb_words": "w_scales",
            "res_q_in": "res_q", "res_scales_in": "res_sc",
            "d_out_q": "out_q", "d_out_scales": "out_sc", "mix_scale": "mix_scale",
            "d_c": "sc->d_out_f32",
            "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_dim": "k_dim",
        }),
        "@@BIND_PROJ_FP4_TCGEN05@@": _bind_lines("ft", ft_p, {
            "desc_a": "in_q", "desc_b": "w_raw",
            "idesc": "(uint32_t)g_lut", "tmem_sfa": "(uint32_t)in_sc_f32", "tmem_sfb": "(uint32_t)w_scales",
            "scale_a": "in_sc_f32", "row_scales": "w_scales",
            "d_out_q": "out_q", "d_out_scales": "out_sc",
            "d_c": "sc->d_out_f32",
            "d_row_max": ("sc->d_out_f32" if "d_out_q" in ft_p else "out_sc"),
            "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_tiles": "(k_dim + 31) / 32",
        }),
        "@@BIND_PROJ_SPLITK@@": _bind_lines("psk", psk_p, {
            "x_u4": "in_q", "a_u4": "in_q", "x_i8": "in_q",
            "w_raw": "w_raw", "b_raw": "w_raw", "w_blocks": "w_raw",
            "g_lut": "g_lut", "w_aux": "w_aux",
            "scale_a": "in_sc_f32", "x_sum": "sc->act_sum_i32",
            "scale_b_f16": "w_scales", "scale_b": "w_scales", "row_scales": "w_scales",
            "d_part": "sc->splitk_part",
            "mix_scale": "mix_scale",
            "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_dim": "k_dim",
            "n_splits": "n_sp",
        }),
        "@@BIND_ACT_SWIGLU@@": _bind_lines("asg", asg_p, {
            "x_in": "sc->d_out_f32",
            "w_or_up": "sc->resid_f32 ? sc->resid_f32 : sc->d_out_f32",
            "y_q_u32": "sc->down_in_q", "y_scale": "sc->down_in_scale_f32",
            "n_rows": "step->n_tokens", "d_dim": "step->intermediate_size", "eps": "step->eps",
        }),
        "@@BIND_ACT_SILU@@": _bind_lines("asl", asl_p, {
            "x_in": "sc->d_out_f32",
            "w_or_up": "sc->resid_f32 ? sc->resid_f32 : sc->d_out_f32",
            "y_q_u32": "sc->down_in_q", "y_scale": "sc->down_in_scale_f32",
            "n_rows": "step->n_tokens", "d_dim": "step->intermediate_size", "eps": "step->eps",
        }),
        "@@BIND_PROJ_S8@@": _bind_lines("s8", s8_p, {
            "x_i8": "in_q", "w_i8": "w_raw", "scale_a": "in_sc_f32",
            "row_scales": "w_scales", "d_c": "sc->d_out_f32",
            "m_dim": "step->n_tokens", "n_dim": "n_dim", "k_dim": "k_dim",
        }),
        "@@BIND_PROJ_FFN_ACT@@": _bind_lines("ffn", ffn_p, {
            "x_u4": "sc->act_q", "w_raw": "w->w_ffn.data_ptr", "g_lut": "w->w_ffn.lut_ptr",
            "w_aux": "w->w_ffn.aux_ptr", "scale_a": "sc->act_scale_f32",
            "x_sum": "sc->act_sum_i32", "scale_b_f16": "w->w_ffn.scales_ptr",
            "row_scales": "w->w_ffn.scales_ptr", "d_out_i8": "out_q",
            "d_out_scales": "out_sc", "mix_scale": "eff_mix",
            "m_dim": "step->n_tokens", "n_dim": "step->intermediate_size", "k_dim": "step->hidden_size",
        }),
        "@@BIND_QK_ROPE_KV@@": _bind_lines("qa", qk_p, {
            "k_in": "sc->k_in", "v_in": "sc->v_in", "k_q_in": "sc->k_in", "v_q_in": "sc->v_in",
            "k_scales_in": "sc->k_scales_in" if _is_u16_ptr(qk_p.get("k_scales_in")) else "sc->k_scales_f32",
            "v_scales_in": "sc->v_scales_in" if _is_u16_ptr(qk_p.get("v_scales_in")) else "sc->v_scales_f32",
            "gamma_k": "w->qk_gamma_k", "gamma_v": "w->qk_gamma_v", "k_mean": "w->k_mean",
            "pos": "kv->pos ? kv->pos : step->d_kv_pos", "slot_mapping": "kv->slot_mapping", "block_tables": "kv->block_tables",
            "k_p0": "kv->k_p0", "k_p1": "kv->k_p1", "k_scales": "kv->k_scales", "k_b1": "kv->k_b1",
            "v_p0": "kv->v_p0", "v_p1": "kv->v_p1", "v_scales": "kv->v_scales", "kv_pages": "kv->kv_pages",
            "n_rows": "step->n_tokens", "n_kv_heads": "step->n_kv_heads", "seq_len": "step->seq_len",
            "max_pages": "kv->max_pages", "rotary_dim": "kv->rotary_dim", "eps": "step->eps",
            "neg_two_log2_theta_over_d": "step->neg_two_log2_theta_over_d",
            "rad_seed": "step->rad_seed", "ring_sink": "kv->ring_sink", "ring_win_mask": "kv->ring_win_mask",
        }),
        "@@BIND_QK_ROPE_Q@@": _bind_lines("qq", qq_p, {
            "q_in": "sc->d_out_f32 ? sc->d_out_f32 : sc->pong_q", "q_q_in": "sc->pong_q",
            "q_scales_in": "sc->pong_scales",
            "gamma_q": "w->qk_gamma_k",
            "pos": "kv->pos ? kv->pos : step->d_kv_pos",
            "q_q": "sc->q_q", "q_scales_ue8m7": "sc->q_scales_ue8m7",
            "n_rows": "step->n_tokens", "n_q_heads": "step->n_q_heads",
            "rotary_dim": "kv->rotary_dim", "eps": "step->eps",
            "neg_two_log2_theta_over_d": "step->neg_two_log2_theta_over_d",
            "rad_seed": "step->rad_seed",
        }),
        "@@BIND_PROJ_S4@@": _bind_lines("fa", ps4_p, {
            "x_u4": "sc->act_q", "w_raw": "w->w_ffn.data_ptr", "w_aux": "w->w_ffn.aux_ptr",
            "x_keep_u4": "sc->x_keep_u4", "w_keep_u4": "w->w_ffn.keeper_w_ptr",
            "scale_a_keep": "sc->x_keep_scale_f32", "scale_b_keep_f16": "w->w_ffn.keeper_scales_ptr",
            "scale_a": "sc->act_scale_f32", "scale_b_f16": "w->w_ffn.scales_ptr",
            "res_q_in": "0u", "res_scales_in": "0u",
            "d_out_i8": "out_q", "d_out_q": "out_q", "d_out_scales": "out_sc",
            "mix_scale": "eff_mix", "m_dim": "step->n_tokens",
            "n_dim": "step->intermediate_size", "k_dim": "step->hidden_size",
        }),
        "@@BIND_ATTN_DECODE@@": _bind_lines("aa", ad_p, {
            "q_q": "sc->q_q",
            "q_scales": "sc->q_scales_ue8m7" if _is_u16_ptr(ad_p.get("q_scales")) else "sc->q_scales_f32",
            "q_scales_ue8m7": "sc->q_scales_ue8m7",
            "kv_pages": "kv->kv_pages", "block_tables": "kv->block_tables",
            "k_data": "kv->k_p0", "k_lo": "kv->k_p1", "k_scales": "kv->k_scales",
            "v_data": "kv->v_p0", "v_lo": "kv->v_p1", "v_scales": "kv->v_scales",
            "part_o": "sc->part_o", "part_m": "sc->part_m", "part_l": "sc->part_l",
            "d_out": "sc->d_out_f32", "d_out_q": "sc->pong_q", "d_out_scales": "sc->pong_scales",
            "q_nope_i8": "sc->q_nope_i8", "q_nope_sc": "sc->q_nope_sc",
            "q_rope_i8": "sc->q_rope_i8", "q_rope_sc": "sc->q_rope_sc",
            "c_kv_i8": "kv->c_kv_i8", "c_kv_sc": "kv->c_kv_sc",
            "k_rope_i8": "kv->k_rope_i8", "k_rope_sc": "kv->k_rope_sc",
            "sinks_ptr": "kv->sinks_ptr",
            "n_tok": "step->n_tokens", "pos_end": "step->pos_end",
            "win_len": "step->win_len", "softcap": "step->softcap",
            "n_q_heads": "step->n_q_heads", "n_kv_heads": "step->n_kv_heads", "seq_len": "step->seq_len",
            "max_pages": "kv->max_pages", "n_splits": "n_sp", "split_size_tok": "ssz", "inv_sqrt_d": "step->inv_sqrt_d",
        }),
        "@@BIND_ATTN_PREFILL@@": _bind_lines("pa", ap_p, {
            "q_i8": "sc->q_q", "k_i8": "sc->k_in", "v_i8": "sc->v_in",
            "q_scales": "sc->q_scales_f32" if _is_f32_ptr(ap_p.get("q_scales")) else "sc->q_scales_ue8m7",
            "k_scales": "sc->k_scales_f32" if _is_f32_ptr(ap_p.get("k_scales")) else "kv->k_scales",
            "v_scales": "sc->v_scales_f32" if _is_f32_ptr(ap_p.get("v_scales")) else "kv->v_scales",
            "out_f32": "sc->d_out_f32", "d_out_q": "sc->pong_q", "d_out_scales": "sc->pong_scales",
            "n_q_heads": "step->n_q_heads", "n_kv_heads": "step->n_kv_heads",
            "seq_q": "step->n_tokens", "seq_kv": "step->seq_len", "head_dim": "step->head_dim",
            "window_size": "step->seq_len", "rope_dim": "kv->rotary_dim", "inv_sqrt_d": "step->inv_sqrt_d",
        }),
        "@@BIND_ATTN_PREFILL_DP4A@@": _bind_lines("pa", apd_p, {
            "q_i8": "sc->q_q",
            "q_scales": "sc->q_scales_f32" if _is_f32_ptr(apd_p.get("q_scales")) else "sc->q_scales_ue8m7",
            "k_data": "kv->k_p0 ? kv->k_p0 : sc->k_in", "k_lo": "kv->k_p1",
            "k_scales": "kv->k_scales ? kv->k_scales : sc->k_scales_f32",
            "v_data": "kv->v_p0 ? kv->v_p0 : sc->v_in", "v_lo": "kv->v_p1",
            "v_scales": "kv->v_scales ? kv->v_scales : sc->v_scales_f32",
            "d_o": "sc->d_out_f32", "n_q_heads": "step->n_q_heads", "n_kv_heads": "step->n_kv_heads",
            "seq_q": "step->n_tokens", "seq_kv": "step->seq_len", "kv_mode": "0", "inv_sqrt_d": "step->inv_sqrt_d",
        }),
        "@@BIND_ATTN_VERIFY@@": _bind_lines("va", av_p, {
            "q_q": "sc->q_q",
            "q_scales": "sc->q_scales_f32" if _is_f32_ptr(av_p.get("q_scales")) else "sc->q_scales_ue8m7",
            "q_sc_ue8m7": "sc->q_scales_ue8m7", "k_data": "kv->k_p0", "k_lo": "kv->k_p1", "k_scales": "kv->k_scales",
            "v_data": "kv->v_p0", "v_lo": "kv->v_p1", "v_scales": "kv->v_scales",
            "kv_pages": "kv->kv_pages", "block_tables": "kv->block_tables", "active_pages": "kv->active_pages",
            "tree_mask": "sc->tree_mask", "out_f32": "sc->d_out_f32", "d_out": "sc->d_out_f32",
            "d_out_q": "sc->pong_q", "d_out_scales": "sc->pong_scales",
            "part_o_f32": "sc->part_o", "part_o_i16": "sc->part_i16", "part_o_sc": "sc->part_sc",
            "part_out_q16": "sc->part_q16", "part_lse_q16": "sc->part_lse_q16",
            "part_m": "sc->part_m", "part_l": "sc->part_l",
            "q_nope_i8": "sc->q_nope_i8", "q_nope_sc": "sc->q_nope_sc",
            "q_rope_i8": "sc->q_rope_i8", "q_rope_sc": "sc->q_rope_sc",
            "c_kv_i8": "kv->c_kv_i8", "c_kv_sc": "kv->c_kv_sc",
            "k_rope_i8": "kv->k_rope_i8", "k_rope_sc": "kv->k_rope_sc",
            "sinks_ptr": "kv->sinks_ptr",
            "n_tok": "step->n_tokens", "pos_end": "step->pos_end",
            "win_len": "step->win_len", "softcap": "step->softcap",
            "n_q_heads": "step->n_q_heads", "n_kv_heads": "step->n_kv_heads",
            "seq_len": "step->seq_len", "head_dim": "step->head_dim", "max_pages": "kv->max_pages",
            "prefix_len": "step->prefix_len", "n_splits": "n_sp",
            "split_size_tok": "((step->seq_len + n_sp - 1) / n_sp)", "inv_sqrt_d": "step->inv_sqrt_d",
        }),
        "@@BIND_ATTN_VERIFY_IMMA@@": _bind_lines("avi", _param_map(roles_spec, "attn_verify_imma"), {
            "q_q": "sc->q_q", "q_sc_ue8m7": "sc->q_scales_ue8m7",
            "k_data": "kv->k_p0", "k_lo": "kv->k_p1", "k_scales": "kv->k_scales",
            "v_data": "kv->v_p0", "v_lo": "kv->v_p1", "v_scales": "kv->v_scales",
            "kv_pages": "kv->kv_pages", "block_tables": "kv->block_tables", "active_pages": "kv->active_pages",
            "tree_mask": "sc->tree_mask", "out_f32": "sc->d_out_f32",
            "d_out_q": "sc->pong_q", "d_out_scales": "sc->pong_scales",
            "n_tok": "step->n_tokens", "n_q_heads": "step->n_q_heads", "n_kv_heads": "step->n_kv_heads",
            "seq_len": "step->seq_len", "head_dim": "step->head_dim", "max_pages": "kv->max_pages",
            "prefix_len": "step->prefix_len", "inv_sqrt_d": "step->inv_sqrt_d",
        }),
        "@@BIND_MOE_ROUTE@@": _bind_lines("mr", _param_map(roles_spec, "moe_route"), {
            "logits": "desc->router_logits", "out_ids": "desc->out_ids",
            "out_weights": "desc->out_weights", "n_tokens": "desc->n_tokens", "n_experts": "desc->n_experts",
        }),
        "@@BIND_MOE_ROUTER_LAST_CTA@@": _bind_lines("mrl", _param_map(roles_spec, "moe_router_last_cta"), {
            "x_f32": "desc->router_x_f32", "w_router": "desc->w_router",
            "d_logits": "desc->router_logits", "d_done_ctr": "desc->router_done_ctr",
            "d_top_ids": "desc->out_ids", "d_top_weights": "desc->out_weights",
            "n_experts": "desc->n_experts", "k_dim": "desc->k_dim", "top_k": "desc->top_k",
        }),
        "@@BIND_MOE_GEMM_RES@@": _bind_lines("mg", _param_map(roles_spec, "moe_gemm_res"), {
            "x_i8": "desc->x_i8", "w_experts_i8": "desc->w_experts_i8",
            "slot_experts": "desc->out_ids", "scale_a": "desc->scale_a",
            "w_scales": "desc->w_scales", "route_weights": "desc->out_weights",
            "out_slots": "desc->out_slots", "n_slots": "n_slots", "top_k": "desc->top_k",
            "n_dim": "desc->n_dim", "k_dim": "desc->k_dim",
        }),
        "@@BIND_RECUR_CONV1D@@": _bind_lines("rc1", _param_map(roles_spec, "recur_conv1d_silu"), {
            "x_in": "desc->x_in", "conv_state": "desc->conv_state", "w_conv": "desc->w_conv",
            "y_q_u32": "desc->conv_out_q", "y_scale": "desc->conv_out_scale",
            "n_rows": "desc->n_rows", "d_dim": "desc->d_dim", "k_conv": "desc->k_conv", "eps": "desc->eps",
        }),
        "@@BIND_RECUR_DECODE@@": _bind_lines("rd", _param_map(roles_spec, "recur_decode"), {
            "q_in": "desc->q_in", "k_in": "desc->k_in", "v_in": "desc->v_in",
            "decay_alpha": "desc->decay_alpha", "beta_in": "desc->beta_in",
            "state_s": "desc->state_s", "out_y": "desc->out_y",
            "n_heads": "desc->n_heads", "dim": "desc->head_dim",
        }),
        "@@BIND_RECUR_WY_CHUNK@@": _bind_lines("wy", _param_map(roles_spec, "recur_wy_chunk"), {
            "k_chunk": "desc->k_in", "beta_chunk": "desc->beta_in",
            "inv_out": "desc->wy_inv_out", "n_chunks": "desc->n_chunks",
            "dim": "desc->head_dim", "v_chunk": "desc->v_in",
            "u_out": "desc->wy_u_out",
            "dim_v": "(desc->dim_v > 0 ? desc->dim_v : desc->head_dim)",
            "split_dv": "(desc->split_dv > 0 ? desc->split_dv : 1)",
        }),
        "@@BIND_RECUR_ROLLBACK@@": _bind_lines("rb", _param_map(roles_spec, "recur_rollback"), {
            "q_seq": "desc->q_in", "k_seq": "desc->k_in", "v_seq": "desc->v_in",
            "alpha_seq": "desc->decay_alpha", "beta_seq": "desc->beta_in",
            "state_base": "desc->state_s", "state_tmp": "desc->rb_state_tmp",
            "out_seq": "desc->out_y", "n_tok": "desc->n_rows",
            "commit_k": "desc->commit_k", "n_heads": "desc->n_heads", "dim": "desc->head_dim",
        }),
        "@@BIND_VIS_PATCH@@": _bind_lines("vp", _param_map(roles_spec, "vision_patch_embed"), {
            "src_pixels": "desc->src_pixels", "weight": "desc->patch_weight", "bias": "desc->patch_bias",
            "grid_thw": "desc->grid_thw", "cu_seqlens": "desc->cu_seqlens", "out_tokens": "desc->patch_tokens",
            "n_imgs": "desc->n_imgs", "c_in": "desc->c_in", "p_t": "desc->p_t",
            "p_h": "desc->p_h", "p_w": "desc->p_w", "d_out": "desc->d_out",
        }),
        "@@BIND_VIS_MROPE@@": _bind_lines("vm", _param_map(roles_spec, "vision_mrope_2d"), {
            "x_in": "desc->patch_tokens", "grid_thw": "desc->grid_thw", "cu_seqlens": "desc->cu_seqlens",
            "x_out": "desc->mrope_tokens", "n_imgs": "desc->n_imgs", "total_tokens": "desc->total_tokens",
            "n_heads": "desc->n_heads", "head_dim": "desc->head_dim",
            "mrope_t": "desc->mrope_t", "mrope_h": "desc->mrope_h", "mrope_w": "desc->mrope_w",
            "neg_two_log2_theta_over_d": "desc->neg_two_log2_theta_over_d",
        }),
        "@@BIND_VIS_MERGE@@": _bind_lines("vs", _param_map(roles_spec, "vision_spatial_merge"), {
            "src_tokens": "desc->mrope_tokens ? desc->mrope_tokens : desc->patch_tokens",
            "grid_thw": "desc->grid_thw", "cu_seqlens": "desc->cu_seqlens",
            "out_merged": "desc->out_merged", "n_imgs": "desc->n_imgs",
            "total_merged_tokens": "desc->total_merged_tokens", "d_dim": "desc->d_out",
            "merge_h": "desc->merge_h", "merge_w": "desc->merge_w",
        }),
        "@@BIND_VIS_LAYERNORM@@": _bind_lines("vln", _param_map(roles_spec, "vision_layernorm"), {
            "x_in": "desc->mrope_tokens ? desc->mrope_tokens : desc->patch_tokens",
            "gamma": "desc->ln_gamma", "beta": "desc->ln_beta",
            "y_q_u32": "desc->ln_out_q", "y_scale": "desc->ln_out_scale",
            "n_rows": "desc->total_tokens", "d_dim": "desc->d_out", "eps": "desc->eps",
        }),
        "@@BIND_VIS_FLASH_BIDIR@@": _bind_lines("vfb", _param_map(roles_spec, "vision_flash_bidir"), {
            "q_i8": "desc->fb_q_i8", "k_i8": "desc->fb_k_i8", "v_i8": "desc->fb_v_i8",
            "q_scales": "desc->fb_q_scales", "k_scales": "desc->fb_k_scales", "v_scales": "desc->fb_v_scales",
            "cu_seqlens": "desc->cu_seqlens", "out_f32": "desc->fb_out_f32",
            "n_batches": "desc->n_imgs", "n_q_heads": "desc->n_heads",
            "n_kv_heads": "(desc->n_kv_heads > 0 ? desc->n_kv_heads : desc->n_heads)",
            "head_dim": "desc->head_dim", "prefix_len": "desc->prefix_len",
            "mask_cut": "desc->mask_cut", "inv_sqrt_d": "desc->inv_sqrt_d",
        }),
        "@@BIND_TRAIN_CE_BWD@@": _bind_lines("ce", _param_map(roles_spec, "train_ce_bwd"), {
            "logits": "desc->logits", "targets": "desc->targets", "dlogits": "desc->dlogits",
            "losses": "desc->losses", "n_rows": "desc->n_rows", "vocab_size": "desc->vocab_size",
            "inv_active_rows": "desc->inv_active_rows",
        }),
        "@@BIND_TRAIN_GRAD_CLIP@@": _bind_lines("gc", _param_map(roles_spec, "train_grad_norm_clip"), {
            "g": "desc->grad_buf ? desc->grad_buf : desc->dlogits",
            "part_sq": "desc->part_sq", "part_max": "desc->part_max",
            "n_elems": "desc->n_grad_elems", "n_parts": "desc->n_grad_parts",
        }),
        "@@BIND_TRAIN_FLASH_ATTN_BWD@@": _bind_lines("fa", _param_map(roles_spec, "train_flash_attn_bwd"), {
            "q_ptr": "desc->fa_q", "k_ptr": "desc->fa_k", "v_ptr": "desc->fa_v",
            "o_ptr": "desc->fa_o", "do_ptr": "desc->fa_do", "lse_ptr": "desc->fa_lse",
            "dk_ptr": "desc->fa_dk", "dv_ptr": "desc->fa_dv",
            "batch": "desc->fa_batch", "n_q_heads": "desc->fa_n_q_heads",
            "n_kv_heads": "desc->fa_n_kv_heads", "seq_len": "desc->fa_seq_len",
            "head_dim": "desc->fa_head_dim", "sm_scale": "desc->fa_sm_scale",
        }),
        "@@BIND_TRAIN_RMSNORM_BWD@@": _bind_lines("rn", _param_map(roles_spec, "train_rmsnorm_bwd"), {
            "dy": "desc->rn_dy", "x": "desc->rn_x", "gamma": "desc->rn_gamma",
            "rstd": "desc->rn_rstd", "dx": "desc->rn_dx", "dg_part": "desc->rn_dg_part",
            "n_rows": "desc->rn_n_rows", "dim": "desc->rn_dim",
        }),
        "@@BIND_TRAIN_ACT_BWD@@": _bind_lines("ab", _param_map(roles_spec, "train_act_bwd"), {
            "dy": "desc->act_dy", "gate": "desc->act_gate", "up": "desc->act_up",
            "dgate": "desc->act_dgate", "dup": "desc->act_dup", "n_elems": "desc->act_n_elems",
        }),
        "@@BIND_TRAIN_OPT_8BIT@@": _bind_lines("op", _param_map(roles_spec, "train_opt_8bit"), {
            "w": "desc->opt_w", "m_q": "desc->opt_m_q", "m_sc": "desc->opt_m_sc",
            "v_q": "desc->opt_v_q", "v_sc": "desc->opt_v_sc", "g": "desc->opt_g",
            "n_elems": "desc->opt_n_elems", "lr": "desc->opt_lr", "wd": "desc->opt_wd",
            "b1": "desc->opt_b1", "b2": "desc->opt_b2",
            "inv_bc1": "desc->opt_inv_bc1", "inv_bc2": "desc->opt_inv_bc2",
            "eps": "desc->opt_eps", "clip_scale": "desc->opt_clip_scale",
            "sr_seed": "desc->opt_sr_seed",
        }),
        "@@BIND_ENGRAM@@": _bind_lines("ea", _param_map(roles_spec, "engram_lookup_gate"), {
            "token_ids": "desc->token_ids", "table_data": "desc->engram_table",
            "hash_coeffs": "desc->engram_hash_coeffs", "h_state": "desc->h_state",
            "w_k_diag": "desc->engram_wk", "w_v_diag": "desc->engram_wv", "conv_w": "desc->engram_conv_w",
            "out_h": "desc->engram_out_h", "out_alpha": "desc->engram_out_alpha",
            "n_tokens": "desc->n_tokens", "d_dim": "desc->d_dim", "n_hash_heads": "desc->n_hash_heads",
            "table_slots": "desc->table_slots", "ngram_n": "desc->ngram_n", "eps": "desc->eps",
        }),
        "@@BIND_DSA_INDEXER@@": _bind_lines("ia", _param_map(roles_spec, "dsa_indexer"), {
            "q_idx_i8": "desc->q_idx_i8", "q_idx_sc": "desc->q_idx_sc", "head_w": "desc->idx_head_w",
            "k_idx_i8": "desc->k_idx_i8", "k_idx_sc": "desc->k_idx_sc",
            "out_scores": "desc->idx_scores", "out_topk_idx": "desc->topk_idx",
            "n_tok": "desc->n_tokens", "n_idx_heads": "desc->n_idx_heads",
            "seq_len": "desc->seq_len", "idx_dim": "desc->idx_dim", "top_k_sel": "desc->top_k_sel",
        }),
        "@@BIND_DSA_SPARSE@@": _bind_lines("sa", _param_map(roles_spec, "dsa_sparse_attn"), {
            "q_i8": "desc->q_i8", "q_sc": "desc->q_sc", "k_i8": "desc->k_i8", "k_sc": "desc->k_sc",
            "v_i8": "desc->v_i8", "v_sc": "desc->v_sc", "active_tok_ids": "desc->topk_idx",
            "out_y": "desc->attn_out", "n_tok": "desc->n_tokens", "n_q_heads": "desc->n_q_heads",
            "n_kv_heads": "desc->n_kv_heads", "seq_len": "desc->seq_len", "top_k_sel": "desc->top_k_sel",
            "head_dim": "desc->head_dim", "inv_sqrt_d": "desc->inv_sqrt_d",
        }),
        "@@BIND_KDA_DECODE@@": _bind_lines("ka", _param_map(roles_spec, "recur_kda_decode"), {
            "q_in": "desc->kda_q", "k_in": "desc->kda_k", "v_in": "desc->kda_v",
            "decay_alpha_vec": "desc->kda_alpha_vec", "beta_in": "desc->kda_beta",
            "out_gate_logits": "desc->kda_gate", "state_s": "desc->kda_state_s", "out_y": "desc->kda_out_y",
            "n_heads": "desc->kda_heads", "dim": "desc->kda_dim",
        }),
        "@@BIND_GATED_ATTN@@": _bind_lines("ga", _param_map(roles_spec, "gated_attn_sigmoid"), {
            "attn_out": "desc->attn_out", "gate_logits": "desc->gate_logits",
            "y_out": "desc->gated_out", "y_q_u32": "desc->gated_out", "y_scales": "desc->gated_scales",
            "n_rows": "desc->n_tokens", "d_dim": "desc->d_dim", "head_shift": "desc->head_shift",
        }),
        "@@BIND_MHC_SINKHORN@@": _bind_lines("ma", _param_map(roles_spec, "mhc_sinkhorn_mix"), {
            "x_streams": "desc->mhc_x_streams", "h_pre_logits": "desc->mhc_h_pre",
            "h_post_logits": "desc->mhc_h_post", "h_res_logits": "desc->mhc_h_res",
            "f_out": "desc->mhc_f_out", "x_in_out": "desc->mhc_x_in_out", "x_next_out": "desc->mhc_x_next_out",
            "n_tokens": "desc->n_tokens", "n_streams": "desc->n_streams",
            "d_dim": "desc->d_dim", "sinkhorn_iters": "desc->sinkhorn_iters",
        }),
        "@@BIND_ATTN_RES@@": _bind_lines("ar", _param_map(roles_spec, "attn_res_depth"), {
            "v_blocks": "desc->attn_res_v_blocks", "w_query": "desc->attn_res_w_query",
            "out_h": "desc->attn_res_out_h", "out_alpha": "desc->attn_res_out_alpha",
            "n_blocks": "desc->n_blocks", "n_tokens": "desc->n_tokens",
            "d_dim": "desc->d_dim", "eps": "desc->eps",
        }),
        "@@BIND_MOE_ZERO_EXPERT@@": _bind_lines("mz", _param_map(roles_spec, "moe_zero_expert_route"), {
            "logits": "desc->router_logits", "router_bias": "desc->router_bias",
            "out_ids": "desc->moe_out_ids", "out_weights": "desc->moe_out_weights",
            "out_zero_weight": "desc->moe_out_zero_weight", "n_tokens": "desc->n_tokens",
            "n_total_experts": "desc->n_total_experts", "n_compute_experts": "desc->n_compute_experts",
        }),
        "@@BIND_MTP_FUSE@@": _bind_lines("mt", _param_map(roles_spec, "mtp_fuse_hidden_embed"), {
            "h_prev": "desc->mtp_h_prev", "emb_next": "desc->mtp_emb_next",
            "gamma_h": "desc->mtp_gamma_h", "gamma_e": "desc->mtp_gamma_e",
            "out_cat": "desc->mtp_out", "out_q_u32": "desc->mtp_out", "out_scales": "desc->mtp_out_scales",
            "n_tokens": "desc->n_tokens", "d_dim": "desc->d_dim", "eps": "desc->eps",
        }),
        "@@BIND_ATTN_BIDIR@@": _bind_lines("ba", _param_map(roles_spec, "attn_prefill_bidir"), {
            "q_i8": "desc->q_i8", "q_scales": "desc->q_scales", "k_i8": "desc->k_i8", "k_scales": "desc->k_scales",
            "v_i8": "desc->v_i8", "v_scales": "desc->v_scales", "cu_seqlens": "desc->cu_seqlens",
            "out_f32": "desc->attn_out", "n_batches": "desc->batch_size", "n_q_heads": "desc->n_q_heads",
            "n_kv_heads": "desc->n_kv_heads", "head_dim": "desc->head_dim",
            "prefix_len": "desc->prefix_len", "mask_cut": "desc->mask_cut", "inv_sqrt_d": "desc->inv_sqrt_d",
        }),
        "@@BIND_DIFF_UNMASK@@": _bind_lines("ua", _param_map(roles_spec, "diffusion_unmask_step"), {
            "logits": "desc->logits", "token_ids": "desc->token_ids",
            "out_conf": "desc->out_conf", "out_unmasked_count": "desc->out_unmasked_count",
            "batch_size": "desc->batch_size", "block_len": "desc->block_len",
            "vocab_size": "desc->vocab_size", "mask_token_id": "desc->mask_token_id",
            "conf_threshold": "desc->conf_threshold", "max_unmask_per_step": "desc->max_unmask_per_step",
            "temperature": "desc->temperature", "rng_seed": "desc->rng_seed", "step_idx": "desc->step_idx",
        }),
        "@@BIND_L2_GRAPH_WHILE@@": _bind_lines("la", _param_map(roles_spec, "l2_graph_while"), {
            "st": "desc->state_ptr", "d_ring_out": "desc->ring_out_ptr",
            "d_m_ptr": "desc->d_m_ptr", "ring_cap": "desc->ring_cap",
        }),
        "@@BIND_L2_GATE_UP_ACT@@": _bind_lines("gu", gu_p, {
            "x_q": "desc->x_q", "x_scale": "desc->x_scale", "x_scales": "desc->x_scales",
            "w_gate_q": "desc->w_gate_q", "w_gate_scale": "desc->w_gate_scale",
            "w_up_q": "desc->w_up_q", "w_up_scale": "desc->w_up_scale",
            "out_q": "desc->mid_q", "out_scales": "desc->mid_scales",
            "m_dim": "desc->m_dim", "n_dim": "desc->inter_dim",
            "k_dim": "desc->hidden_dim", "act_mode": "desc->act_mode",
        }),
        "@@BIND_L2_DOWN_RESADD_NORM@@": _bind_lines("dn", dn_p, {
            "x_q": "desc->mid_q", "x_scale": "desc->mid_scale_f32", "x_scales": "desc->mid_scales",
            "w_down_q": "desc->w_down_q", "w_down_scale": "desc->w_down_scale",
            "res_io": "desc->res_io", "res_q_io": "desc->res_q_io", "res_scales_io": "desc->res_scales_io",
            "gamma": "desc->gamma", "out_q": "desc->out_q",
            "out_scale": "desc->out_scale", "out_scales": "desc->out_scales",
            "m_dim": "desc->m_dim", "n_dim": "desc->hidden_dim",
            "k_dim": "desc->inter_dim", "eps": "desc->eps",
        }),
        "@@BIND_RING_POLL_CTRL@@": _bind_lines("rp", _param_map(roles_spec, "ring_poll_ctrl"), {
            "hdr": "desc->hdr", "cmd_ring": "desc->cmd_ring", "d_out_cmd": "desc->d_out_cmd",
            "d_kv_xfer_out": "desc->d_kv_xfer_out", "d_m_ptr": "desc->d_m_ptr",
            "d_cancel_seq_out": "desc->d_cancel_seq_out", "d_fault_out": "desc->d_fault_out",
            "d_cmd_status_out": "desc->d_cmd_status_out", "d_exec_flag": "desc->d_exec_flag",
            "kv_dev_base_ptr": "desc->kv_dev_base_ptr", "kv_host_base_ptr": "desc->kv_host_base_ptr",
            "last_step_ns": "desc->last_step_ns", "max_active_m": "desc->max_active_m",
            "watchdog_us": "desc->watchdog_us",
        }),
        "@@BIND_RING_COMMIT_CTRL@@": _bind_lines("rc_a", _param_map(roles_spec, "ring_commit_ctrl"), {
            "hdr": "desc->hdr", "resp_ring": "desc->resp_ring", "telem_ring": "desc->telem_ring",
            "d_out_token": "desc->d_out_token", "d_metric_a": "desc->d_metric_a",
            "d_metric_b": "desc->d_metric_b", "d_expert_ids": "desc->d_expert_ids",
            "d_expert_loads": "desc->d_expert_loads", "seq_id": "desc->seq_id",
            "active_m": "desc->active_m", "layer_id": "desc->layer_id", "top_k": "desc->top_k",
            "status_in": "desc->status_in", "accept_len": "desc->accept_len",
        }),
        "@@BIND_MOE_VRAM_RING@@": _bind_lines("ms", _param_map(roles_spec, "moe_vram_ring_stream"), {
            "ring_desc": "desc->ring_desc", "vram_mailbox": "desc->vram_mailbox",
            "x_i8": "desc->x_i8", "w_ring_i8": "desc->w_ring_i8",
            "slot_experts": "desc->slot_experts", "slot_to_ring": "desc->slot_to_ring",
            "task_resident": "desc->task_resident", "cache_states": "desc->cache_states",
            "cache_last_step": "desc->cache_last_step", "scale_a": "desc->scale_a",
            "w_scales": "desc->w_scales", "route_weights": "desc->route_weights",
            "out_slots": "desc->out_slots", "d_group_tiles": "desc->d_group_tiles",
            "d_task_to_pos": "desc->d_task_to_pos", "d_n_groups": "desc->d_n_groups",
            "d_lru_victim": "desc->d_lru_victim", "d_prefetch_ok": "desc->d_prefetch_ok",
            "d_fault_out": "desc->d_fault_out", "n_slots": "desc->n_slots",
            "top_k": "desc->top_k", "n_dim": "desc->n_dim", "k_dim": "desc->k_dim",
            "n_cache_slots": "desc->n_cache_slots", "num_anchor_slots": "desc->num_anchor_slots",
            "expected_seq": "desc->expected_seq", "poll_iters": "desc->poll_iters",
        }),
        "@@BIND_EMBED_LOOKUP@@": _bind_lines("el", _param_map(roles_spec, "embed_lookup"), {
            "token_ids": "desc->token_ids", "table_bytes": "desc->table_bytes",
            "y_out": "desc->embed_y_out", "y_scales": "desc->embed_y_scales",
            "n_tokens": "desc->n_tokens", "vocab_size": "desc->vocab_size",
            "d_dim": "desc->d_dim", "row_bytes": "desc->row_bytes", "fmt": "desc->embed_fmt",
        }),
        "@@BIND_LM_HEAD_SCREEN@@": _bind_lines("lm", _param_map(roles_spec, "lm_head_screen"), {
            "w_q_u4": "desc->lm_w_q_u4", "w_scales_f16": "desc->lm_w_scales_f16",
            "w_row_bound": "desc->lm_w_row_bound", "x_q_u4": "desc->lm_x_q_u4",
            "x_scales": "desc->lm_x_scales", "seed_best_ptr": "desc->lm_seed_best_ptr",
            "out_cta_val": "desc->lm_out_cta_val", "out_cta_idx": "desc->lm_out_cta_idx",
            "vocab_size": "desc->vocab_size", "k_dim": "desc->lm_k_dim", "x_norm": "desc->lm_x_norm",
        }),
        "@@BIND_GPU_SAMPLE@@": _bind_lines("sp", _param_map(roles_spec, "gpu_sample"), {
            "logits": "desc->logits", "token_ids": "desc->hist_token_ids",
            "token_counts": "desc->token_counts",
            "rectifier_script_mask": "desc->rectifier_script_mask",
            "rectifier_hesit_mask": "desc->rectifier_hesit_mask",
            "out_token_ids": "desc->out_token_ids", "n_batch": "desc->n_batch",
            "vocab_size": "desc->vocab_size", "hist_len": "desc->hist_len",
            "inv_temp": "desc->inv_temp", "rep_penalty": "desc->rep_penalty",
            "freq_penalty": "desc->freq_penalty", "pres_penalty": "desc->pres_penalty",
            "top_k": "desc->top_k", "top_p": "desc->top_p", "min_p": "desc->min_p",
            "rectifier_pen": "desc->rectifier_pen", "repeat_triggered": "desc->repeat_triggered",
            "rng_seed": "desc->rng_seed", "step_offset": "desc->step_offset",
        }),
        "@@BIND_RETRIEVE_2STAGE@@": _bind_lines("r2s", _param_map(roles_spec, "retrieve_2stage"), {
            "q_sign": "desc->q_sign", "q_i8": "desc->q_i8",
            "k_b1": "desc->k_b1", "k_hi4": "desc->k_hi4",
            "out_page_ids": "desc->out_page_ids", "out_n_selected": "desc->out_n_selected",
            "n_kv_heads": "desc->n_kv_heads", "n_pages": "desc->n_pages",
            "page_tokens": "desc->page_tokens", "head_dim": "desc->head_dim",
            "top_k_pages": "desc->top_k_pages", "n_sink_pages": "desc->n_sink_pages",
            "n_recent_pages": "desc->n_recent_pages",
        }),
        "@@BIND_SPEC_ACCEPT_REJECT@@": _bind_lines("sar", _param_map(roles_spec, "spec_accept_reject"), {
            "draft_token_ids": "desc->draft_token_ids", "target_token_ids": "desc->target_token_ids",
            "draft_probs": "desc->draft_probs", "target_probs": "desc->target_probs",
            "draft_dist": "desc->draft_dist", "target_dist": "desc->target_dist",
            "out_token_ids": "desc->out_token_ids", "d_m_ptr": "desc->d_m_ptr",
            "d_kv_pos": "desc->d_kv_pos", "d_gdn_rollback": "desc->d_gdn_rollback",
            "d_gdn_rollback_steps": "desc->d_gdn_rollback_steps",
            "d_update_coarse_kv": "desc->d_update_coarse_kv",
            "d_fault_code": "desc->d_fault_code",
            "d_indexer_rollback_pos": "desc->d_indexer_rollback_pos",
            "d_indexer_do_rollback": "desc->d_indexer_do_rollback",
            "d_eos_seen": "desc->d_eos_seen",
            "d_b_in": "desc->d_b_in", "d_tree_m": "desc->d_tree_m",
            "d_n_accepted": "desc->d_n_accepted", "d_n_emitted": "desc->d_n_emitted",
            "m_verify": "desc->m_verify", "vocab_size": "desc->vocab_size",
            "eos_token_id": "desc->eos_token_id", "swa_win": "desc->swa_win",
            "swa_cap": "desc->swa_cap", "rng_seed": "desc->rng_seed",
            "step_offset": "desc->step_offset",
        }),
    }


def _render_weight_desc_fallback() -> str:
    spec = load_abi_schema_cfg()["structs"]["CgWeightDesc"]
    lines = ["typedef struct CgWeightDesc {"]
    for fld in spec["fields"]:
        lines.append(f"    {fld['type']} {fld['name']};")
    lines.append("} CgWeightDesc;")
    return "\n".join(lines)


def render_cg_pipeline_api_h(
    *,
    roles_spec: dict[str, dict[str, Any]],
    pipeline_graph: dict[str, Any] | None = None,
) -> str:
    """Render `cg_pipeline_api.h` from `templates/runtime/cg_pipeline_api.h.tmpl`."""
    tmpl = (_TMPL_DIR / "cg_pipeline_api.h.tmpl").read_text(encoding="utf-8")
    extra_decl, _ = _render_extra_launch(roles_spec)
    g_note = f"/* Emitted pipeline_graph edges: {len(pipeline_graph.get('edges') or [])} */" if pipeline_graph else ""
    return (
        tmpl.replace("@@CODEC_WEIGHT_DESC_FALLBACK@@", _render_weight_desc_fallback())
        .replace("@@ROLE_ARGS_AND_LAUNCH@@", _render_role_decls(roles_spec))
        .replace("@@EXTRA_LAUNCH_DECLS@@", extra_decl)
        .replace("@@GRAPH_COMMENT@@", g_note)
    )


_AUX_NON_DISPATCH_PROJ_ROLES = frozenset(str(x) for x in _PIPE_API_CFG["aux_non_dispatch_proj_roles"])


def _infer_linear_role_contract(
    pmap: dict[str, dict[str, Any]],
) -> tuple[str, str, str, bool, bool, bool]:
    """Infer `(x_dtype, y_dtype, res_dtype, needs_x_sum, needs_w_scales, is_i8_out)` from kernel `c_abi_params`."""
    lc = _LINEAR_CONTRACT_CFG
    if any(k in pmap for k in lc["x_fp8_params"]):
        x_dtype = "CG_DTYPE_FP8_E4M3"
    elif any(k in pmap for k in lc["x_fp4_params"]):
        x_dtype = "CG_DTYPE_FP4_E2M1_UE4M3"
    elif any(k in pmap for k in lc["x_f32_params"]):
        x_dtype = "CG_DTYPE_FP32"
    elif any(k in pmap for k in lc["x_ue8m7_params"]):
        x_dtype = "CG_DTYPE_I8_UE8M7"
    elif any(
        k in pmap and "float" in str(pmap[k].get("c_type") or "")
        for k in lc["x_row_f32_scale_params"]
    ) or ("x_i8" in pmap and "x_sum" not in pmap):
        x_dtype = "CG_DTYPE_I8_ROW_F32"
    else:
        x_dtype = "CG_DTYPE_I8_UE8M7"

    is_i8_out = any(k in pmap for k in lc["y_i8_params"])
    y_dtype = "CG_DTYPE_I8_UE8M7" if is_i8_out else "CG_DTYPE_FP32"
    if "res_q_in" in pmap:
        res_dtype = "CG_DTYPE_I8_UE8M7"
    elif "res_in" in pmap:
        res_dtype = "CG_DTYPE_FP32"
    else:
        res_dtype = "0u"
    needs_x_sum = any(k in pmap for k in lc["x_sum_params"])
    needs_w_scales = any(k in pmap for k in lc["w_scale_params"])
    return x_dtype, y_dtype, res_dtype, needs_x_sum, needs_w_scales, is_i8_out


def _render_single_linear_helper(
    role: str,
    rs: dict[str, Any],
    req_basis: str,
    is_decode: bool,
    k_align: int = 1,
    codec_name: str = "",
) -> str:
    rid = _ident(role)
    pmap = _param_map({role: rs}, role)
    x_dtype, y_dtype, res_dtype, needs_x_sum, needs_w_scales, is_i8_out = _infer_linear_role_contract(pmap)
    bind_map = dict(_LINEAR_BIND_MAP)
    extra_checks: list[str] = []
    if k_align > 1:
        extra_checks.append(
            f'    if ((w->k_cols % {k_align}) != 0) {{ '
            f'cg_runtime_set_last_error("cg_linear_exec: k_cols must be a multiple of {k_align} for {role}"); '
            "return CG_ERR_INVALID_ARG; }"
        )
    req_aux_flags = 0
    if codec_name == "int4_g128" or role in ("proj", "proj_int4_g128", "proj_decode", "proj_decode_int4_g128"):
        if "w_aux" in pmap and "scale_b_f16" in pmap:
            bind_map["w_aux"] = "(w->aux_ptr != 0u ? w->aux_ptr : w->scales_ptr)"
            bind_map["scale_b_f16"] = "(w->aux_ptr != 0u ? w->scales_ptr : 0u)"
        elif "w_scales_f16" in pmap:
            bind_map["w_scales_f16"] = "(w->aux_ptr != 0u ? w->aux_ptr : w->scales_ptr)"
    elif codec_name in ("q4_0", "q8_0p") and "w_aux" in pmap and "scale_b_f16" in pmap:
        bind_map["w_aux"] = "w->scales_ptr"
        bind_map["scale_b_f16"] = "0u"
    elif codec_name == "mxfp4" or role in ("proj_mxfp4", "proj_decode_mxfp4"):
        req_aux_flags |= 1
    if "w4_u32" in pmap and "w4_scales_u16" in pmap:
        req_aux_flags |= 7
    elif "w_lo8_u2" in pmap and "w_hi4_u32" in pmap:
        bind_map["w_hi4_u32"] = "w->aux_ptr"
        req_aux_flags |= 3
    elif ("w_hi4_u32" in pmap and "w_lo2_u32" in pmap) or (codec_name.startswith(("aqlm_", "vptq_")) and "aux_ptr" in pmap):
        req_aux_flags |= 1
    if "w_gsc_u8" in pmap:
        req_aux_flags |= 1
    if "g_lut64" in pmap or ("g_lut" in pmap and codec_name in ("lut16", "vq2d", "sym64_16b", "dict2d", "dict4d")):
        req_aux_flags |= 2
    if "row_bytes" in pmap:
        rb_spec = _EXT_GEMV_ROW_BYTES.get(codec_name)
        if rb_spec is None:
            raise ValueError(f"Missing ext_gemv_row_bytes spec in config/bundle_roles.toml for codec `{codec_name}` (role `{role}`)")
        b_shift, b_bytes = rb_spec
        bind_map["row_bytes"] = f"((w->k_cols >> {b_shift}) * {b_bytes})"
    unbound_params = [k for k in pmap if k not in bind_map]
    if unbound_params:
        raise ValueError(f"Unbound CgArgs_{role} parameters for codec `{codec_name}`: {unbound_params}")
    binds = _bind_lines("la", pmap, bind_map)
    sel_m = "1" if is_decode else "x->m_tokens"
    dec_flag = 1 if is_decode else 0
    i8_flag = 1 if is_i8_out else 0
    if codec_name == "q8_0" and is_decode and "w_data" in pmap and "w_scales" in pmap:
        # AoS q8_0 GEMV (gemv_load_half_q8_0) reads 34B blocks from w_data and ignores w_scales.
        needs_w_scales = False
    sum_flag = 1 if needs_x_sum else 0
    wsc_flag = 1 if needs_w_scales else 0
    mix_flag = 1 if ("mix_scale" in pmap) else 0
    hi4_smem = int(_LINEAR_CONTRACT_CFG["dyn_smem_hi4_bytes"])
    is_hi4_imma = ("w_hi4_u32" in pmap and "m_dim" in pmap)
    dyn_smem_decl = (
        f"\n    int32_t bm_sel = 128; (void)cg_runtime_variant_tile(ctx, \"{role}\", sym, &bm_sel, NULL, NULL, NULL);\n"
        f"    uint32_t dyn_smem = (bm_sel == 64) ? 32768u : {hi4_smem}u;"
        if is_hi4_imma
        else ""
    )
    dyn_smem = "dyn_smem" if is_hi4_imma else "0u"
    grid_fix = (
        "\n    gx = (uint32_t)((w->n_rows + 127) / 128);"
        if (not is_decode and "w_blocks" in pmap and "m_dim" in pmap and is_i8_out)
        else ""
    )
    extra_block = ("\n" + "\n".join(extra_checks)) if extra_checks else ""
    return (
        f"static int32_t cg_pipe_linear_call_{rid}("
        "const CgRuntimeCtx* ctx, const CgActDesc* x, const CgWeightDesc* w, "
        "const CgActDesc* res_opt, CgActDesc* y, const CgLinearOpts* opts, "
        "float mix_scale, void* stream) {\n"
        "    (void)opts; (void)res_opt; (void)mix_scale;\n"
        f"    int32_t vrc = cg_pipe_linear_validate(x, w, res_opt, y, CG_BASIS_{req_basis}, "
        f"{x_dtype}, {y_dtype}, {res_dtype}, {sum_flag}, {wsc_flag}, {mix_flag}, mix_scale, {req_aux_flags}u);\n"
        f"    if (vrc != CG_ERR_OK) return vrc;{extra_block}\n"
        "    const char* sym = NULL;\n"
        f'    if (cg_runtime_select_variant(ctx, "{role}", {sel_m}, w->n_rows, w->k_cols, &sym) < 0 || sym == NULL) '
        "return CG_ERR_UNSUPPORTED_SM;\n"
        "    uint32_t gx = 1u, gy = 1u;\n"
        f'    cg_pipe_linear_grid(ctx, "{role}", sym, x->m_tokens, w->n_rows, {dec_flag}, {i8_flag}, &gx, &gy);{grid_fix}{dyn_smem_decl}\n'
        f"    CgArgs_{rid} la; memset(&la, 0, sizeof(la));\n"
        f"{binds}\n"
        f"    if (cg_launch_{rid}(ctx, sym, gx, gy, 1u, {dyn_smem}, stream, &la) != 0) "
        f'{{ cg_runtime_set_last_error("cg_linear_exec: launch failed for {role}"); return CG_ERR_CUDA_ERROR; }}\n'
        "    cg_runtime_set_last_error(NULL);\n"
        "    return CG_ERR_OK;\n"
        "}"
    )


def _render_linear_exec_dispatch(roles_spec: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Build per-role helpers and switch cases for `cg_linear_exec` from `roles_spec`."""
    wc = load_codecs_cfg()["weight_codecs"]
    by_id: dict[int, dict[str, tuple[str, dict[str, Any], str, str]]] = {}

    for role in sorted(roles_spec):
        rs = roles_spec[role]
        if not isinstance(rs, dict):
            continue
        is_dec = role == "proj_decode" or role.startswith("proj_decode_")
        is_pref = role == "proj" or (role.startswith("proj_") and not is_dec and role not in _AUX_NON_DISPATCH_PROJ_ROLES)
        explicit_cid = rs.get("codec_id")
        if not is_dec and not is_pref and not (isinstance(explicit_cid, int) and explicit_cid > 0):
            continue
        op = str(rs.get("op") or "")
        if op not in ("imma", "gemv"):
            continue
        if op == "gemv":
            is_dec = True
        cname = str(rs.get("weight_codec") or rs.get("mode") or "")
        if cname not in wc:
            stripped = role.removeprefix("proj_decode_").removeprefix("proj_")
            if stripped in wc:
                cname = stripped
        cid = int(explicit_cid) if isinstance(explicit_cid, int) and explicit_cid > 0 else (int(wc[cname]["codec_id"]) if cname in wc else 0)
        if cid <= 0:
            continue
        if cname not in wc:
            for k, sp in wc.items():
                if int(sp["codec_id"]) == cid:
                    cname = k
                    break
        req_basis = str(wc[cname]["required_basis"]) if cname in wc else "NONE"
        slot = "decode" if is_dec else "prefill"
        by_id.setdefault(cid, {})[slot] = (role, rs, cname, req_basis)

    helpers: list[str] = []
    emitted_roles: set[str] = set()
    cases: list[str] = []
    for cid in sorted(by_id):
        slots = by_id[cid]
        for slot in ("decode", "prefill"):
            if slot not in slots:
                continue
            rn, rs, cname, req_basis = slots[slot]
            if rn not in emitted_roles:
                emitted_roles.add(rn)
                k_align = int((wc.get(cname) or {}).get("k_align") or 1)
                helpers.append(
                    _render_single_linear_helper(rn, rs, req_basis, is_decode=(slot == "decode"), k_align=k_align, codec_name=cname)
                )
        dec_info = slots.get("decode")
        pref_info = slots.get("prefill")
        case_body: list[str] = []
        if dec_info:
            dr = dec_info[0]
            dr_pmap = _param_map({dr: dec_info[1]}, dr)
            dec_x_dt, dec_y_dt, _, _, dec_needs_wsc, _ = _infer_linear_role_contract(dr_pmap)
            if dec_info[2] == "q8_0" and "w_data" in dr_pmap and "w_scales" in dr_pmap:
                dec_needs_wsc = False
            if pref_info:
                pref_x_dt, pref_y_dt, _, _, pref_needs_wsc, _ = _infer_linear_role_contract(
                    _param_map({pref_info[0]: pref_info[1]}, pref_info[0])
                )
            else:
                pref_x_dt, pref_y_dt, pref_needs_wsc = dec_x_dt, dec_y_dt, dec_needs_wsc
            cond_parts: list[str] = ["x->m_tokens == 1"]
            if pref_info and dec_x_dt != pref_x_dt:
                cond_parts.append(f"x->dtype_id == {dec_x_dt}")
            if pref_info and dec_y_dt != pref_y_dt:
                cond_parts.append(f"y->dtype_id == {dec_y_dt}")
            if pref_info and (not dec_needs_wsc) and pref_needs_wsc:
                cond_parts.append("w->scales_ptr == 0u")
            cond_parts.append(f'cg_runtime_has_role(ctx, "{dr}") == 1')
            cond = " && ".join(cond_parts)
            case_body.append(
                f"        if ({cond}) return cg_pipe_linear_call_{_ident(dr)}(ctx, x, w, res_opt, y, opts, mix_scale, stream);"
            )
            if not pref_info:
                case_body.append(
                    f'        if (cg_runtime_has_role(ctx, "{dr}") == 1) {{ '
                    'cg_runtime_set_last_error("cg_linear_exec: decode-only role requires m_tokens == 1"); '
                    "return CG_ERR_INVALID_ARG; }"
                )
        if pref_info:
            pr = pref_info[0]
            case_body.append(
                f'        if (cg_runtime_has_role(ctx, "{pr}") == 1) '
                f"return cg_pipe_linear_call_{_ident(pr)}(ctx, x, w, res_opt, y, opts, mix_scale, stream);"
            )
        case_body.append('        cg_runtime_set_last_error("cg_linear_exec: codec unavailable on active rung"); return CG_ERR_UNSUPPORTED_SM;')
        cases.append(f"    case {cid}u: {{\n" + "\n".join(case_body) + "\n    }")
    if _BMF_ROLES_SET.issubset(roles_spec):
        bmf_cases = "\n".join(f"    case {int(wc[c]['codec_id'])}u:" for c in _BMF_CODECS_LIST if c in wc)
        cases.append(
            f"{bmf_cases}\n"
            "        return cg_pipe_linear_run_bmf_nanoquant(ctx, x, w, res_opt, y, scratch_ptr, scratch_bytes, mix_scale, stream);"
        )
    return "\n\n".join(helpers), "\n".join(cases)


def render_cg_pipeline_exec_c(*, roles_spec: dict[str, dict[str, Any]]) -> str:
    """Render `cg_pipeline_exec.c` from `templates/runtime/cg_pipeline_exec.c.tmpl`."""
    src = (_TMPL_DIR / "cg_pipeline_exec.c.tmpl").read_text(encoding="utf-8")
    _, extra_impl = _render_extra_launch(roles_spec)
    lin_helpers, lin_cases = _render_linear_exec_dispatch(roles_spec)
    src = (
        src.replace("@@ROLE_FLAGS@@", _role_flags(roles_spec))
        .replace("@@ROLE_LAUNCH_FNS@@", _render_role_launch_fns(roles_spec))
        .replace("@@EXTRA_LAUNCH_FNS@@", extra_impl)
        .replace("@@CODEC_ABI_LINEAR_DISPATCH_HELPERS@@", lin_helpers)
        .replace("@@CODEC_ABI_LINEAR_DISPATCH_CASES@@", lin_cases)
    )
    for tok, val in _build_bindings(roles_spec).items():
        src = src.replace(tok, val)
    return src
