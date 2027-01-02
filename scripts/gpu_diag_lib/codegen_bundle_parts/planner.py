"""Multi-level fusion bundle role planner (`plan_fusion_bundle`)."""
from __future__ import annotations

from typing import Any

from ..codegen_codec_registry import (
    BUNDLE_PROFILE_REQUIREMENTS,
    KV_CODEC_REGISTRY,
    KV_MODE_TO_CODEC,
    classify_kv_layer,
    classify_weight_hadamard,
    resolve_quant_alias,
)
from ..codegen_policy import (
    EXL3_QUANTS,
    FITQ2_QUANTS,
    GGUF_QUANTS,
    PARETO_R9_QUANTS,
    SUPPORTED_RUNGS,
    VDICT_QUANTS,
    parse_sm_arch,
    rung_label,
)
from ..codegen_wave import resolve_rung_and_sm
from .traits_and_codecs import (
    _ALL_REPACK_MODES,
    _ATTN_ALL_TRAITS,
    _ATTN_PREFILL_DEFAULT,
    _ATTN_PREFILL_MODES,
    _AUTONOMOUS_RING_ROLES,
    _BMF_DISPATCH_ROLE,
    _BMF_NANOQUANT_CODECS,
    _BMF_ROLES,
    _DIRECT_OUT_EPILOGUES,
    _EXTRA_GEMV_IN_ALIASES,
    _EXTRA_IMMA_IN_ALIASES,
    _FP8_MIN_SM,
    _FP8_QUANTS,
    _GEMV_I8_UE8M7_BASE,
    _GEMV_IN_ALIASES,
    _IMMA_FORCE_OVERRIDES,
    _IMMA_GROUP_M_OVERRIDES,
    _IMMA_I8_UE8M7_EXTRA,
    _IMMA_IN_ALIASES,
    _INDEXER_ATTN_TRAITS,
    _KV_VERIFY_MODE_MAP,
    _PROFILE_TRAIT_OVERRIDES,
    _Q8_ATTN_TRAITS,
    _RECURRENT_TRAITS,
    _REQUANT_RUNTIME_ROLES,
    _ROT_EPILOGUES,
    _RUNG_ANCHOR_ISA,
    _S8_MODE_DEFAULT,
    _S8_MODE_EXACT,
    _SVD_RESIDUAL_ROLES,
    _SWAPAB_BASE,
    _WEIGHT_CODECS,
    FUSION_LEVELS,
    MODEL_TRAIT_SCHEMA,
    _append_role_group,
    _check_codec_sm_support,
    _codec_norm_role,
    _tag_codec_spec,
    infer_role_layouts,
    parse_model_traits,
    parse_weight_quants,
)


def plan_fusion_bundle(
    *,
    sm: str | None = None,
    rung: str | None = None,
    fusion_level: str = "L1",
    model_traits: str | dict[str, str] | None = None,
    weight_quants: str | list[str] | tuple[str, ...] | None = None,
    primary_weight_quant: str | None = None,
    sm_count: int | None = None,
    l2_mb: float | None = None,
    batch_size: int = 1,
    include_training: bool = False,
    include_vision: bool = False,
    include_collective: bool = False,
    include_requant: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """Build a legal, wave-balanced kernel bundle spec gated by target SM/rung, fusion level, profile, and model traits."""
    fl = fusion_level.strip().upper()
    if fl not in FUSION_LEVELS:
        raise ValueError(f"Unsupported `--fusion-level` `{fusion_level}` (expected L0|L1|L2).")
    prof_norm: str | None = None
    if profile is not None:
        prof_norm = str(profile).strip().lower()
        if prof_norm not in BUNDLE_PROFILE_REQUIREMENTS:
            raise ValueError(
                f"Unsupported `--profile` `{profile}` (supported: {', '.join(sorted(BUNDLE_PROFILE_REQUIREMENTS))})."
            )
    traits = dict(model_traits) if isinstance(model_traits, dict) else parse_model_traits(model_traits)
    if isinstance(model_traits, dict):
        for k, v in model_traits.items():
            if k not in MODEL_TRAIT_SCHEMA or v not in MODEL_TRAIT_SCHEMA[k]:
                raise ValueError(f"Invalid model trait `{k}={v}`.")

    if prof_norm and prof_norm in _PROFILE_TRAIT_OVERRIDES:
        ov = _PROFILE_TRAIT_OVERRIDES[prof_norm]
        for tk, tv in (ov.get("force") or {}).items():
            traits[str(tk)] = str(tv)
        for tk, pair in (ov.get("when_default") or {}).items():
            if traits.get(str(tk)) == str(pair[0]):
                traits[str(tk)] = str(pair[1])
        if ov.get("include_training"):
            include_training = True
        if ov.get("include_vision"):
            include_vision = True

    if not sm and not rung:
        raise ValueError("Provide `--sm` or `--rung` for fusion bundle planning.")
    eff_rung, eff_sm = resolve_rung_and_sm(rung, sm)
    sm_norm, sm_num = parse_sm_arch(eff_sm)
    rlbl = rung_label(sm_num)

    warnings: list[str] = []
    notes: list[str] = []
    specs: list[dict[str, Any]] = []

    # Validate cross-trait / cross-arch constraints fail-closed
    if traits["attn"] == "mla" and sm_num < 80:
        raise ValueError(
            f"Trait `attn=mla` with `attn_prefill/mla_i8` requires `sm_80+` (got `{sm_norm}`); "
            "see KB recipe `sm89-sm90-sm100-sm120-cross-rung-execution-cliffs`."
        )
    if prof_norm == "train_full" and sm_num < 80:
        raise ValueError(
            f"Profile `train_full` requires `sm_80+` for Ozaki-2/3 CRT GEMM and FlashAttn-2 backward (got `{sm_norm}`); "
            "see KB recipe `sm89-sm90-sm100-sm120-cross-rung-execution-cliffs`."
        )
    if traits["moe"] == "shared_plus_topk" and fl == "L2" and sm_num < 80:
        raise ValueError(
            f"Fusion `L2` + `moe=shared_plus_topk` requires `sm_80+` for `atom.acq_rel.gpu` router plan (got `{sm_norm}`); "
            "see KB recipe `last-cta-atomic-router-plan-ordered-redux-and-fabs-inf-topk`."
        )
    if traits["resid"] == "bf16":
        warnings.append(
            "PURE_INT_RESID_RECOMMENDED: `resid=bf16` uses 2.0 B/elem; consider `resid=i8_ue8m7` (1.016 B/elem, "
            "1.97x less traffic vs BF16, 3.94x vs FP32) for memory-bound chains."
        )
    elif traits["resid"] == "fp32" and fl in ("L1", "L2"):
        warnings.append(
            "FP32_RESID_BANDWIDTH_WARN: `resid=fp32` (4.0 B/elem) inflates residual chain traffic 3.94x vs `i8_ue8m7`."
        )

    io_cg = traits["resid"] if traits["resid"] in ("fp32", "i16_ue8m7", "i8_ue8m7") else "fp32"

    if prof_norm == "requant":
        requant_specs = [
            {"role": r_name, "op": "sublayer_l2", "quant": q_mode, "sm": sm_norm}
            for r_name, q_mode in _REQUANT_RUNTIME_ROLES
        ]
        return {
            "kind": "codegen_bundle_plan",
            "sm": sm_norm,
            "rung": (eff_rung or rlbl),
            "supported_rungs": list(SUPPORTED_RUNGS),
            "fusion_level": fl,
            "profile": prof_norm,
            "model_traits": traits,
            "sm_count": sm_count,
            "l2_mb": l2_mb,
            "batch_size": batch_size,
            "autonomy": {"cuda_graph_while_recommended": False, "pdl_gdc_enabled": False},
            "warnings": warnings,
            "notes": notes,
            "kernels": requant_specs,
        }

    if prof_norm == "repack":
        repack_specs = [
            {"role": f"repack_{rm}", "op": "repack", "quant": rm, "sm": sm_norm}
            for rm in _ALL_REPACK_MODES
        ]
        return {
            "kind": "codegen_bundle_plan",
            "sm": sm_norm,
            "rung": (eff_rung or rlbl),
            "supported_rungs": list(SUPPORTED_RUNGS),
            "fusion_level": fl,
            "profile": prof_norm,
            "model_traits": traits,
            "sm_count": sm_count,
            "l2_mb": l2_mb,
            "batch_size": batch_size,
            "autonomy": {"cuda_graph_while_recommended": False, "pdl_gdc_enabled": False},
            "warnings": warnings,
            "notes": notes,
            "kernels": repack_specs,
        }

    if prof_norm == "autonomous_ring":
        ring_specs = [{**ent, "sm": sm_norm} for ent in _AUTONOMOUS_RING_ROLES]
        return {
            "kind": "codegen_bundle_plan",
            "sm": sm_norm,
            "rung": (eff_rung or rlbl),
            "supported_rungs": list(SUPPORTED_RUNGS),
            "fusion_level": fl,
            "profile": prof_norm,
            "model_traits": traits,
            "sm_count": sm_count,
            "l2_mb": l2_mb,
            "batch_size": batch_size,
            "autonomy": {"cuda_graph_while_recommended": True, "pdl_gdc_enabled": (fl == "L2" and sm_num >= 90)},
            "warnings": warnings,
            "notes": notes,
            "kernels": ring_specs,
        }

    # 1. Rung ISA anchor
    if sm_num == 70:
        isa_mode = "hmma_884"
    elif rlbl in _RUNG_ANCHOR_ISA:
        isa_mode = _RUNG_ANCHOR_ISA[rlbl]
    else:
        isa_mode = "dp4a_4row"
    specs.append({"role": f"rung_isa_{isa_mode}", "op": "rung_isa", "quant": isa_mode, "sm": sm_norm})

    # Resolve weight & KV codec selections early so required Hadamard policies can auto-wire FWHT.
    wq_list = parse_weight_quants(weight_quants)
    multi_wq_mode = wq_list is not None
    wq_trait = traits.get("weight_quant", "int4_g128")
    if wq_list is not None:
        active_wqs: list[str] = []
        codec_availability: dict[str, dict[str, Any]] = {}
        for cand_wq in wq_list:
            g_in = _GEMV_IN_ALIASES.get(cand_wq, cand_wq)
            i_in = _IMMA_IN_ALIASES.get(cand_wq, cand_wq)
            gq, _ = resolve_quant_alias("gemv", g_in, sm_num=sm_num)
            iq, _ = resolve_quant_alias("imma", i_in, sm_num=sm_num)
            gq = gq or cand_wq
            iq = _IMMA_FORCE_OVERRIDES.get(cand_wq, iq or cand_wq)
            ok_sm, sm_rsn = _check_codec_sm_support(cand_wq, sm_num, sm_norm)
            meta = _WEIGHT_CODECS[cand_wq]
            n_role = _codec_norm_role(
                iq,
                gq,
                sm_num,
                traits["rot"],
                multi_wq_mode=True,
                required_basis=str(meta.get("required_basis") or "NONE"),
            )
            if not ok_sm:
                codec_availability[cand_wq] = {
                    "codec_id": int(meta["codec_id"]),
                    "required_basis": str(meta["required_basis"]),
                    "norm_role": n_role,
                    "prefill_role": None,
                    "decode_role": None,
                    "available": False,
                    "reason": sm_rsn,
                }
                notes.append(f"Filtered unsupported codec `{cand_wq}` on `{sm_norm}`: {sm_rsn}")
                continue
            active_wqs.append(cand_wq)
            codec_availability[cand_wq] = {
                "codec_id": int(meta["codec_id"]),
                "required_basis": str(meta["required_basis"]),
                "norm_role": n_role,
                "prefill_role": None,
                "decode_role": None,
                "available": True,
                "reason": None,
            }
        if not active_wqs:
            reasons = "; ".join(f"{k}: {v['reason']}" for k, v in codec_availability.items())
            raise ValueError(
                f"No requested `--weight-quants` codecs are supported on `{sm_norm}` ({reasons})."
            )
        if primary_weight_quant is not None:
            if primary_weight_quant in active_wqs and primary_weight_quant not in _BMF_NANOQUANT_CODECS:
                eff_primary: str | None = primary_weight_quant
            else:
                eff_primary = None
        else:
            eff_primary = next((w for w in active_wqs if w not in _BMF_NANOQUANT_CODECS), active_wqs[0])
        wq_trait = (
            eff_primary
            if eff_primary is not None
            else next((w for w in active_wqs if w not in _BMF_NANOQUANT_CODECS), active_wqs[0])
        )
    else:
        active_wqs = [wq_trait]
        codec_availability = {}
        eff_primary = wq_trait

    gemv_wq_in = _GEMV_IN_ALIASES.get(wq_trait, wq_trait)
    imma_wq_in = _IMMA_IN_ALIASES.get(wq_trait, wq_trait)
    gemv_wq, _ = resolve_quant_alias("gemv", gemv_wq_in, sm_num=sm_num)
    imma_wq, _ = resolve_quant_alias("imma", imma_wq_in, sm_num=sm_num)
    gemv_wq = gemv_wq or "int4_g128"
    imma_wq = imma_wq or "int4_g128"
    proj_qmma_wq: str | None = None
    if wq_trait in _IMMA_FORCE_OVERRIDES:
        # Keep `proj` on uniform cross-rung ABI across sm_80+; expose nvfp4_qmma separately on sm_89+.
        imma_wq = _IMMA_FORCE_OVERRIDES[wq_trait]
        if wq_trait == "nvfp4" and sm_num >= 89:
            proj_qmma_wq = "nvfp4_qmma"
    if not multi_wq_mode and sm_num < _FP8_MIN_SM and wq_trait in _FP8_QUANTS:
        raise ValueError(
            f"Trait `weight_quant={wq_trait}` QMMA FP8 projection requires `sm_{_FP8_MIN_SM}+` (got `{sm_norm}`)."
        )

    kv_trait = traits.get("kv_codec", "k5v5_kv")
    kv_prod_q = "k5v5_kv" if kv_trait == "k5v5_peel_hi4" else kv_trait
    kv_ver_q = _KV_VERIFY_MODE_MAP.get(kv_trait, "k5v5_paged_verify")
    kv_cid = KV_MODE_TO_CODEC.get(kv_trait, "q8")
    kv_had_req = KV_CODEC_REGISTRY.get(kv_cid, {}).get("hadamard_policy") == "required"
    any_wq_had_req = any(
        classify_weight_hadamard(resolve_quant_alias("imma", w, sm_num=sm_num)[0] or w)[0] == "required"
        or classify_weight_hadamard(resolve_quant_alias("gemv", w, sm_num=sm_num)[0] or w)[0] == "required"
        for w in active_wqs
    )
    any_wq_flatquant_req = any(
        _WEIGHT_CODECS.get(w, {}).get("required_basis") == "FLATQUANT_KRON"
        for w in active_wqs
    )
    if any_wq_flatquant_req and traits["rot"] == "none":
        traits["rot"] = "flatquant_kron"
        notes.append("Auto-wired `norm_rot_quant` (`flatquant_kron_quant`) for required FLATQUANT_KRON basis.")
    elif (kv_had_req or any_wq_had_req) and traits["rot"] == "none":
        traits["rot"] = "fwht128"
        req_reasons = []
        if any_wq_had_req:
            req_reasons.append(f"weight_quant={','.join(active_wqs) if multi_wq_mode else wq_trait}")
        if kv_had_req:
            req_reasons.append(f"kv_codec={kv_trait}")
        req_str = ", ".join(req_reasons)
        warnings.append(
            f"AUTO_FWHT128_REQUIRED: enabled `rot=fwht128` producer for {req_str} (hadamard_policy=required)."
        )
        notes.append(f"Auto-wired `norm_rot_quant` (`fwht128_quant`) for required Hadamard ({req_str}).")

    # 2. Norm / rotation boundary (co-emit all required norm producers in multi-quant mode).
    if traits["rot"] == "fwht128":
        epi = "fwht128_quant" if (fl in ("L1", "L2") or kv_had_req or any_wq_had_req) else "rmsnorm_quant"
        specs.append({"role": "norm_rot_quant", "op": "norm_quant", "epilogue": epi, "io_dtype": io_cg, "sm": sm_norm})
    elif traits["rot"] in _ROT_EPILOGUES:
        rot_sp = _ROT_EPILOGUES[traits["rot"]]
        specs.append({"role": "norm_rot_quant", "op": "norm_quant", **rot_sp, "sm": sm_norm})

    if traits["attn"] != "mla" and (
        fl in ("L1", "L2") or traits["norm"] == "qk_norm" or prof_norm == "llm_dense"
    ):
        qk_pack = "planar" if traits["attn"] in ("swa", "dsa") else "paged_4k"
        qk_q = "q8_kv" if traits["attn"] == "dsa" else kv_prod_q
        specs.append({
            "role": "norm_qk_rope_kv",
            "op": "norm_quant",
            "epilogue": "qknorm_rope_kvstore",
            "quant": qk_q,
            "kv_pack": qk_pack,
            "page_tokens": 32,
            "scale_fmt": "ue8m7",
            "io_dtype": io_cg,
            "k_dim": 128,
            "sm": sm_norm,
        })
        specs.append({
            "role": "norm_qk_rope_q",
            "op": "norm_quant",
            "epilogue": "qknorm_rope_q_quant",
            "io_dtype": io_cg,
            "k_dim": 128,
            "sm": sm_norm,
        })
    if multi_wq_mode:
        need_std_norm = any(codec_availability[w]["norm_role"] == "norm_quant" for w in active_wqs)
        need_fp8_norm = any(codec_availability[w]["norm_role"] == "norm_quant_fp8" for w in active_wqs) and sm_num >= 89
        if need_std_norm or (not any_wq_had_req and traits["rot"] == "none" and not need_fp8_norm):
            std_epi = "layernorm_quant" if traits["norm"] == "layernorm" else "rmsnorm_quant"
            specs.append({"role": "norm_quant", "op": "norm_quant", "epilogue": std_epi, "io_dtype": io_cg, "sm": sm_norm})
        if need_fp8_norm:
            specs.append({"role": "norm_quant_fp8", "op": "norm_quant", "epilogue": "rmsnorm_quant_fp8", "io_dtype": io_cg, "sm": sm_norm})
    elif traits["rot"] == "none":
        if imma_wq in _FP8_QUANTS and sm_num >= _FP8_MIN_SM:
            norm_base_epi = "rmsnorm_quant_fp8"
        elif traits["norm"] == "layernorm":
            norm_base_epi = "layernorm_quant"
        else:
            norm_base_epi = "rmsnorm_quant"
        specs.append({"role": "norm_quant", "op": "norm_quant", "epilogue": norm_base_epi, "io_dtype": io_cg, "sm": sm_norm})
    needs_rbc = prof_norm == "llm_dense" and traits["resid"] in ("i8_ue8m7", "i16_ue8m7")
    if multi_wq_mode and traits["resid"] in ("i8_ue8m7", "i16_ue8m7"):
        i8_gemv_set = set(_GEMV_I8_UE8M7_BASE) | set(EXL3_QUANTS) | set(FITQ2_QUANTS) | set(VDICT_QUANTS) | set(PARETO_R9_QUANTS) | _BMF_NANOQUANT_CODECS
        for cw in active_wqs:
            cgq, _ = resolve_quant_alias("gemv", _GEMV_IN_ALIASES.get(cw, cw), sm_num=sm_num)
            if (cgq or cw) not in i8_gemv_set:
                needs_rbc = True
                break
    if needs_rbc:
        specs.append({"role": "residual_bias_cast", "op": "norm_quant", "epilogue": "residual_bias_cast", "sm": sm_norm})

    # 3. Projection / activation path: one stable role name, layout, and C ABI per capability tier.
    # `proj_s8` (row-major int8 GEMM) keeps one flat C ABI and `int8_rowmajor_f32` layout across ALL 9 rungs
    # (dp4a -> HMMA.884 -> IMMA.8816 -> IMMA.16832 -> WGMMA+PDL -> tcgen05 S8+PDL -> transposed IMMA.16832).
    # Note: `credux_f32` lives in `rung_isa_tcgen05_utcimma` (adds `d_row_max`), and `OMMA.SF`+`LDSM.8.MT1616`
    # lives in `rung_isa_omma_sf_nvfp4` (FP4 K-major `b_fp4`, distinct from `int8_rowmajor_f32`).
    s8_mode = _S8_MODE_EXACT.get(sm_num, _S8_MODE_DEFAULT)
    specs.append({
        "role": "proj_s8",
        "op": "rung_isa",
        "quant": s8_mode,
        "weight_layout": "int8_rowmajor_f32",
        "sm": sm_norm,
    })
    if 80 <= sm_num <= 89 or sm_num >= 120:
        # Keep `proj_s8` on unified cross-rung `int8_rowmajor_f32` ABI; expose tiled IMMA.16832 separately.
        specs.append({
            "role": "proj_s8_tiled",
            "op": "imma",
            "quant": "int8",
            "weight_layout": "int8_rowmajor_u4_f32",
            "sm": sm_norm,
        })
    proj_w_layout = infer_role_layouts("gemv", gemv_wq)[0] or gemv_wq
    # `proj_decode` shares the requested weight layout across all rungs (sm_61..sm_121a).
    has_bmf_wq = any(w in _BMF_NANOQUANT_CODECS for w in active_wqs)
    if has_bmf_wq:
        for bmf_role in _BMF_ROLES:
            specs.append({"role": bmf_role, "op": "sublayer_l2", "quant": bmf_role, "sm": sm_norm})
        for bw in active_wqs:
            if bw in _BMF_NANOQUANT_CODECS and bw in codec_availability:
                codec_availability[bw]["decode_role"] = _BMF_DISPATCH_ROLE
                codec_availability[bw]["prefill_role"] = _BMF_DISPATCH_ROLE
    if multi_wq_mode:
        for svd_role in _SVD_RESIDUAL_ROLES:
            specs.append({"role": svd_role, "op": "sublayer_l2", "quant": svd_role, "sm": sm_norm})
    if wq_trait not in _BMF_NANOQUANT_CODECS:
        pd_spec: dict[str, Any] = {
            "role": "proj_decode",
            "op": "gemv",
            "quant": gemv_wq,
            "weight_layout": proj_w_layout,
            "sm": sm_norm,
        }
        if (
            gemv_wq in _GEMV_I8_UE8M7_BASE
            or gemv_wq in EXL3_QUANTS
            or gemv_wq in FITQ2_QUANTS
            or gemv_wq in VDICT_QUANTS
            or gemv_wq in PARETO_R9_QUANTS
        ) and (io_cg == "i8_ue8m7" or gemv_wq in PARETO_R9_QUANTS):
            pd_spec["io_dtype"] = "i8_ue8m7"
        _tag_codec_spec(pd_spec, wq_trait)
        if multi_wq_mode and eff_primary is not None:
            codec_availability[eff_primary]["decode_role"] = "proj_decode"
        if not multi_wq_mode or eff_primary is not None:
            specs.append(pd_spec)
    if multi_wq_mode:
        for extra_wq in active_wqs:
            if extra_wq == eff_primary or extra_wq in _BMF_NANOQUANT_CODECS:
                continue
            eg_in = _EXTRA_GEMV_IN_ALIASES.get(extra_wq, extra_wq)
            eg_q, _ = resolve_quant_alias("gemv", eg_in, sm_num=sm_num)
            eg_q = eg_q or extra_wq
            epd_role = f"proj_decode_{extra_wq}"
            epd_spec: dict[str, Any] = {
                "role": epd_role,
                "op": "gemv",
                "quant": eg_q,
                "weight_layout": infer_role_layouts("gemv", eg_q)[0] or eg_q,
                "sm": sm_norm,
            }
            if (
                eg_q in _GEMV_I8_UE8M7_BASE
                or eg_q in EXL3_QUANTS
                or eg_q in FITQ2_QUANTS
                or eg_q in VDICT_QUANTS
                or eg_q in PARETO_R9_QUANTS
            ) and (io_cg == "i8_ue8m7" or eg_q in PARETO_R9_QUANTS):
                epd_spec["io_dtype"] = "i8_ue8m7"
            _tag_codec_spec(epd_spec, extra_wq)
            codec_availability[extra_wq]["decode_role"] = epd_role
            specs.append(epd_spec)
    if sm_num <= 70:
        specs.append({
            "role": "proj_dp4a",
            "op": "imma",
            "quant": "dp4a_tiled_gemm",
            "weight_layout": "int8_rowmajor_f32",
            "sm": sm_norm,
        })
    has_proj_s4 = False
    if sm_num >= 80:
        out_epi = "plain"
        ffn_act_epi: str | None = None
        if fl in ("L1", "L2"):
            if traits["rot"] == "fwht128":
                out_epi = "fwht128_out"
            elif traits["act"] == "swiglu" and 80 <= sm_num <= 89:
                out_epi = "silu_i8out"
            if traits["act"] == "sqrelu":
                ffn_act_epi = "sqrelu_i8out"
            elif traits["act"] == "geglu":
                ffn_act_epi = "gelu_i8out"
        is_swapab_wq = (imma_wq in _SWAPAB_BASE) or (imma_wq in EXL3_QUANTS) or (imma_wq in FITQ2_QUANTS) or (imma_wq in VDICT_QUANTS)
        is_gguf_wq = imma_wq in GGUF_QUANTS
        # Keep `proj` strictly linear (`plain` / `fwht128_out` / `resadd`); route activation epilogues to `proj_ffn_act`.
        # In multi-quant mixed-bpw bundles, keep `proj` output in plain basis to match `proj_<extra>` and `proj_decode`.
        if multi_wq_mode:
            im_epi = "plain"
        elif is_swapab_wq:
            im_epi = out_epi if out_epi in ("fwht128_out", "resadd") else "plain"
        elif is_gguf_wq:
            im_epi = "fwht128_out" if out_epi == "fwht128_out" else "plain"
        else:
            im_epi = "plain"
        im_w_layout = infer_role_layouts("imma", imma_wq)[0] or imma_wq
        if wq_trait not in _BMF_NANOQUANT_CODECS:
            im_spec: dict[str, Any] = {
                "role": "proj",
                "op": "imma",
                "quant": imma_wq,
                "weight_layout": im_w_layout,
                "out_epilogue": im_epi,
                "split_k": "off",
                "sm": sm_norm,
            }
            if (is_swapab_wq or is_gguf_wq or imma_wq in _IMMA_I8_UE8M7_EXTRA or imma_wq in PARETO_R9_QUANTS) and im_epi not in _DIRECT_OUT_EPILOGUES:
                im_spec["io_dtype"] = "i8_ue8m7" if imma_wq in PARETO_R9_QUANTS else io_cg
            if imma_wq in _IMMA_GROUP_M_OVERRIDES:
                im_spec["group_m"] = _IMMA_GROUP_M_OVERRIDES[imma_wq]
            _tag_codec_spec(im_spec, wq_trait)
            if multi_wq_mode and eff_primary is not None:
                codec_availability[eff_primary]["prefill_role"] = "proj"
            if not multi_wq_mode or eff_primary is not None:
                specs.append(im_spec)
        if multi_wq_mode:
            for extra_wq in active_wqs:
                if extra_wq == eff_primary or extra_wq in _BMF_NANOQUANT_CODECS:
                    continue
                ei_in = _EXTRA_IMMA_IN_ALIASES.get(extra_wq, extra_wq)
                ei_q, _ = resolve_quant_alias("imma", ei_in, sm_num=sm_num)
                ei_q = _IMMA_FORCE_OVERRIDES.get(extra_wq, ei_q or extra_wq)
                e_swapab = (ei_q in _SWAPAB_BASE) or (ei_q in EXL3_QUANTS) or (ei_q in FITQ2_QUANTS) or (ei_q in VDICT_QUANTS)
                e_gguf = ei_q in GGUF_QUANTS
                ep_role = f"proj_{extra_wq}"
                ep_spec: dict[str, Any] = {
                    "role": ep_role,
                    "op": "imma",
                    "quant": ei_q,
                    "weight_layout": infer_role_layouts("imma", ei_q)[0] or ei_q,
                    "out_epilogue": "plain",
                    "split_k": "off",
                    "sm": sm_norm,
                }
                if e_swapab or e_gguf or ei_q in _IMMA_I8_UE8M7_EXTRA or ei_q in PARETO_R9_QUANTS:
                    ep_spec["io_dtype"] = "i8_ue8m7" if ei_q in PARETO_R9_QUANTS else io_cg
                if ei_q in _IMMA_GROUP_M_OVERRIDES:
                    ep_spec["group_m"] = _IMMA_GROUP_M_OVERRIDES[ei_q]
                _tag_codec_spec(ep_spec, extra_wq)
                codec_availability[extra_wq]["prefill_role"] = ep_role
                specs.append(ep_spec)
        if proj_qmma_wq is not None:
            qmma_lay = infer_role_layouts("imma", proj_qmma_wq)[0] or proj_qmma_wq
            specs.append({
                "role": "proj_nvfp4_qmma",
                "op": "imma",
                "quant": proj_qmma_wq,
                "weight_layout": qmma_lay,
                "out_epilogue": "plain",
                "split_k": "off",
                "sm": sm_norm,
            })
        if is_swapab_wq and ffn_act_epi is not None:
            specs.append({
                "role": "proj_ffn_act",
                "op": "imma",
                "quant": imma_wq,
                "weight_layout": im_w_layout,
                "out_epilogue": ffn_act_epi,
                "split_k": "off",
                "sm": sm_norm,
            })
        if is_swapab_wq and im_epi in ("plain", "fwht128_out") and (not multi_wq_mode or eff_primary is not None):
            im_sk_spec: dict[str, Any] = {
                "role": "proj_splitk",
                "op": "imma",
                "quant": imma_wq,
                "weight_layout": im_w_layout,
                "out_epilogue": im_epi,
                "split_k": "auto",
                "sm": sm_norm,
            }
            if im_epi not in _DIRECT_OUT_EPILOGUES:
                im_sk_spec["io_dtype"] = io_cg
            specs.append(im_sk_spec)
        # Optional capability-gated IMMA.S4 FFN role (never aliased to `proj` or inherited onto sm_90a/100a/120a).
        if 80 <= sm_num <= 89 and traits["act"] in ("swiglu", "silu", "sqrelu", "geglu") and fl in ("L1", "L2"):
            s4_epi = (
                "silu_i8out"
                if traits["act"] == "swiglu" and traits["rot"] != "fwht128"
                else (ffn_act_epi if ffn_act_epi is not None else out_epi)
            )
            s4_spec: dict[str, Any] = {
                "role": "proj_s4",
                "op": "imma_s4",
                "quant": "w4a4_keeper",
                "weight_layout": "w4a4_keeper_s4",
                "out_epilogue": s4_epi,
                "split_k": "off",
                "sm": sm_norm,
            }
            if s4_epi not in _DIRECT_OUT_EPILOGUES:
                s4_spec["io_dtype"] = io_cg
            specs.append(s4_spec)
            has_proj_s4 = True
        # Blackwell native 2x FP4 Tensor Core fast-path (distinct ABIs: TMEM descriptors on sm_100a vs register OMMA.SF on sm_120a).
        if sm_num in (100, 103):
            tc_spec: dict[str, Any] = {
                "role": "proj_fp4_tcgen05",
                "op": "rung_isa",
                "quant": "tcgen05_utcomma_fp4",
                "weight_layout": "nvfp4_k64_tmem",
                "sm": sm_norm,
            }
            if io_cg == "i8_ue8m7":
                tc_spec["io_dtype"] = io_cg
            specs.append(tc_spec)
            notes.append(
                "Blackwell DC (sm_100a/103a) FP4-first: wired native 2x `proj_fp4_tcgen05` (`tcgen05_utcomma_fp4`, 16384 MAC/SM/clk vs 8192 FP8/INT8)."
            )
        elif sm_num >= 120:
            bw_fp4_q = "omma_sf_mxfp4" if wq_trait == "mxfp4" else "omma_sf_nvfp4"
            bw_fp4_lay = "mxfp4_k64_smem" if wq_trait == "mxfp4" else "nvfp4_k64_smem"
            om_spec: dict[str, Any] = {
                "role": "proj_fp4_omma",
                "op": "rung_isa",
                "quant": bw_fp4_q,
                "weight_layout": bw_fp4_lay,
                "sm": sm_norm,
            }
            if bw_fp4_q in ("omma_sf_nvfp4", "omma_sf_mxfp4") and io_cg == "i8_ue8m7":
                om_spec["io_dtype"] = io_cg
            specs.append(om_spec)
            notes.append(
                f"Blackwell RTX (sm_120a+) FP4-first: wired native 2x `proj_fp4_omma` (`{bw_fp4_q}`, 2048 MAC/SM/clk vs 1024 INT8; avoids 0.5x dp4a)."
            )
        if sm_num >= 100 or wq_trait == "nvfp4" or (multi_wq_mode and "nvfp4" in active_wqs):
            specs.append({
                "role": "norm_quant_fp4",
                "op": "norm_quant",
                "epilogue": "rmsnorm_quant_fp4",
                "io_dtype": io_cg,
                "sm": sm_norm,
            })
        if traits["act"] == "sqrelu" and fl in ("L1", "L2"):
            notes.append("Trait `act=sqrelu`: wired fused `sqrelu_i8out` epilogue on `proj_ffn_act`; pair with `train_bwd/sqrelu_bwd` for training.")
        elif traits["act"] == "geglu" and fl in ("L1", "L2"):
            notes.append("Trait `act=geglu`: wired fused `gelu_i8out` epilogue on `proj_ffn_act`.")
    if fl == "L0" or (fl == "L1" and not has_proj_s4):
        if traits["act"] == "swiglu":
            specs.append({"role": "act_swiglu", "op": "norm_quant", "epilogue": "swiglu_quant", "sm": sm_norm})
        elif traits["act"] == "silu":
            specs.append({"role": "act_silu", "op": "norm_quant", "epilogue": "silu_quant", "sm": sm_norm})

    if io_cg == "i8_ue8m7" and any(
        str(s.get("role")) in ("proj", "proj_decode", "proj_fp4_omma", "proj_fp4_tcgen05") for s in specs
    ):
        specs.append({
            "role": "ue8m7_to_row",
            "op": "norm_quant",
            "epilogue": "ue8m7_to_row_i8",
            "io_dtype": "i8_ue8m7",
            "sm": sm_norm,
        })

    # 4. Attention decode / prefill / verify (`hw_ex2` avoids Cody-Waite GQA decode regression)
    attn_prefill_mode = _ATTN_PREFILL_MODES.get(traits["attn"], _ATTN_PREFILL_DEFAULT)
    if traits["attn"] == "mla":
        specs.append({
            "role": "attn_decode",
            "op": "attn_decode",
            "quant": "mla_decode",
            "kv_pack": "planar",
            "scale_fmt": "ue8m7",
            "split_kv": "auto",
            "head_dim": 512,
            "batch_size": batch_size,
            "sm": sm_norm,
        })
    elif traits["attn"] == "swa":
        specs.append({
            "role": "attn_decode",
            "op": "attn_decode",
            "quant": "swa_decode",
            "kv_pack": "planar",
            "scale_fmt": "ue8m7",
            "fast_exp": "hw_ex2",
            "split_kv": "auto",
            "head_dim": 128,
            "batch_size": batch_size,
            "sm": sm_norm,
        })
    elif traits["attn"] == "dsa":
        pass  # `dsa_indexer` + `dsa_sparse_attn` emitted in section 6a with matching `q8` planar KV contract
    else:
        ad_io = "i8_ue8m7" if io_cg == "i8_ue8m7" else "fp32"
        specs.append({
            "role": "attn_decode",
            "op": "attn_decode",
            "quant": kv_trait,
            "kv_pack": "paged_4k",
            "page_tokens": 32,
            "scale_fmt": "ue8m7",
            "io_dtype": ad_io,
            "fast_exp": "hw_ex2",
            "split_kv": "auto",
            "batch_size": batch_size,
            "sm": sm_norm,
        })
    if sm_num >= 80:
        ap_spec: dict[str, Any] = {"role": "attn_prefill", "op": "attn_prefill", "quant": attn_prefill_mode, "head_dim": 128, "sm": sm_norm}
        if attn_prefill_mode == "flash_i8" and io_cg == "i8_ue8m7":
            ap_spec["io_dtype"] = io_cg
        specs.append(ap_spec)
    elif sm_num < 80:
        specs.append({
            "role": "attn_prefill_dp4a",
            "op": "attn_prefill",
            "quant": "dp4a_flash_prefill",
            "head_dim": 128,
            "scale_fmt": "ue8m7",
            "sm": sm_norm,
        })
    if fl in ("L1", "L2") or prof_norm == "llm_speculative":
        if traits["attn"] == "mla":
            specs.append({
                "role": "attn_verify",
                "op": "attn_verify",
                "quant": "mla_decode",
                "kv_pack": "planar",
                "scale_fmt": "ue8m7",
                "head_dim": 512,
                "sm": sm_norm,
            })
        elif traits["attn"] == "swa":
            specs.append({
                "role": "attn_verify",
                "op": "attn_verify",
                "quant": "swa_decode",
                "kv_pack": "planar",
                "scale_fmt": "ue8m7",
                "head_dim": 128,
                "sm": sm_norm,
            })
        elif traits["attn"] == "dsa":
            pass  # `dsa_indexer` is the sparse token selector for DSA
        else:
            av_spec: dict[str, Any] = {
                "role": "attn_verify",
                "op": "attn_verify",
                "quant": kv_ver_q,
                "kv_pack": "paged_4k",
                "page_tokens": 32,
                "scale_fmt": "ue8m7",
                "head_dim": 128,
                "sm": sm_norm,
            }
            if kv_ver_q == "k5v5_paged_verify" and io_cg == "i8_ue8m7":
                av_spec["io_dtype"] = io_cg
            specs.append(av_spec)

    # 5. Hybrid recurrence (GDN / KDA / SSM2)
    if traits["recur"] == "ssm2":
        specs.append({"role": "recur_mamba2_ssd", "op": "gdn_ssm", "quant": "mamba2_ssd_chunk_scan", "sm": sm_norm})
    elif traits["recur"] == "kda":
        specs.append({"role": "recur_kda_decode", "op": "gdn_ssm", "quant": "kda_decode", "sm": sm_norm})
    elif traits["recur"] == "gdn":
        specs.append({"role": "recur_decode", "op": "gdn_ssm", "quant": "delta_decode", "sm": sm_norm})
        specs.append({"role": "recur_wy_chunk", "op": "gdn_ssm", "quant": "wy_chunk", "sm": sm_norm})
        if fl in ("L1", "L2") or prof_norm == "llm_hybrid_gdn":
            specs.append({"role": "recur_rollback", "op": "gdn_ssm", "quant": "deferred_rollback", "sm": sm_norm})
        if prof_norm == "llm_hybrid_gdn":
            specs.append({"role": "recur_conv1d_silu", "op": "norm_quant", "epilogue": "conv1d_silu_quant", "sm": sm_norm})

    # 6. MoE routing & grouped GEMM
    if traits["moe"] == "cold_offload":
        specs.append({"role": "moe_gemm_cold", "op": "moe_gemm", "quant": "cold_stream", "sm": sm_norm})
    elif traits["moe"] == "zero_expert":
        specs.append({"role": "moe_zero_expert_route", "op": "moe_route", "epilogue": "topk_bias_zero_expert", "sm": sm_norm})
        _append_role_group(specs, "moe_grouped", sm_norm)
    elif traits["moe"] in ("dense_topk", "shared_plus_topk"):
        _append_role_group(specs, "moe_grouped", sm_norm)
        if sm_num >= 80 and fl in ("L1", "L2"):
            specs.append({"role": "moe_router_last_cta", "op": "moe_gemm", "quant": "router_plan_last_cta", "sm": sm_norm})
            if prof_norm == "llm_moe":
                specs.append({"role": "moe_route", "op": "moe_route", "epilogue": "topk_softmax", "sm": sm_norm})
        else:
            specs.append({"role": "moe_route", "op": "moe_route", "epilogue": "topk_softmax", "sm": sm_norm})

    # 6a. Frontier LLM & Diffusion architecture roles (DSA, Gated Attention, mHC, Block AttnRes, Engram, MTP, Diffusion)
    frontier_io = "i8_ue8m7" if io_cg == "i8_ue8m7" else "fp32"
    if traits["attn"] == "dsa" or prof_norm == "llm_frontier":
        specs.append({"role": "dsa_indexer", "op": "attn_verify", "quant": "dsa_indexer", "head_dim": 64, "sm": sm_norm})
        specs.append({"role": "dsa_sparse_attn", "op": "attn_decode", "quant": "dsa_sparse_attn", "head_dim": 128, "sm": sm_norm})
    if traits["attn"] == "gated_gqa" or prof_norm == "llm_frontier":
        specs.append({"role": "gated_attn_sigmoid", "op": "norm_quant", "epilogue": "gated_attn_sigmoid", "io_dtype": frontier_io, "sm": sm_norm})
    if traits["resid_arch"] == "mhc" or prof_norm == "llm_frontier":
        specs.append({"role": "mhc_sinkhorn_mix", "op": "norm_quant", "epilogue": "mhc_sinkhorn_mix", "sm": sm_norm})
    if traits["resid_arch"] == "attn_res" or prof_norm == "llm_frontier":
        specs.append({"role": "attn_res_depth", "op": "norm_quant", "epilogue": "attn_res_depth", "sm": sm_norm})
    if traits["memory"] == "engram" or prof_norm == "llm_frontier":
        specs.append({"role": "engram_lookup_gate", "op": "embed", "quant": "engram_lookup_gate", "sm": sm_norm})
    if traits["decode_mode"] == "mtp" or prof_norm == "llm_frontier":
        specs.append({"role": "mtp_fuse_hidden_embed", "op": "norm_quant", "epilogue": "mtp_fuse_hidden_embed", "io_dtype": frontier_io, "sm": sm_norm})
    if traits["decode_mode"] == "diffusion" or prof_norm == "llm_diffusion":
        specs.append({"role": "attn_prefill_bidir", "op": "attn_prefill", "quant": "flash_bidir_varlen", "head_dim": 128, "sm": sm_norm})
        specs.append({"role": "diffusion_unmask_step", "op": "sample", "quant": "diffusion_unmask_step", "sm": sm_norm})

    # 6b. Profile-required autonomy, embedding, screening, speculative, and ring controllers
    if prof_norm in ("llm_dense", "llm_frontier"):
        specs.append({"role": "embed_lookup", "op": "embed", "quant": "embed_quant_lookup", "io_dtype": io_cg, "sm": sm_norm})
        specs.append({"role": "lm_head_screen", "op": "lm_head_screen", "quant": "q8_cert", "sm": sm_norm})
        specs.append({"role": "gpu_sample", "op": "sample", "quant": "sample_topkp_minp", "sm": sm_norm})
    elif prof_norm == "llm_diffusion":
        specs.append({"role": "embed_lookup", "op": "embed", "quant": "embed_quant_lookup", "io_dtype": io_cg, "sm": sm_norm})
        specs.append({"role": "lm_head_screen", "op": "lm_head_screen", "quant": "q8_cert", "sm": sm_norm})
    elif prof_norm == "llm_speculative":
        specs.append({"role": "spec_accept_reject", "op": "spec_ctrl", "quant": "spec_accept_reject", "sm": sm_norm})
        specs.append({"role": "lm_head_screen", "op": "lm_head_screen", "quant": "q8_cert", "sm": sm_norm})
        specs.append({
            "role": "retrieve_2stage",
            "op": "attn_verify",
            "quant": "retrieve_2stage",
            "kv_pack": "paged_4k",
            "page_tokens": 32,
            "head_dim": 128,
            "sm": sm_norm,
        })
        if sm_num >= 80 and traits["attn"] not in ("mla", "swa"):
            avi_spec: dict[str, Any] = {
                "role": "attn_verify_imma",
                "op": "attn_verify",
                "quant": "k5v5_imma_verify",
                "kv_pack": "paged_4k",
                "page_tokens": 32,
                "scale_fmt": "ue8m7",
                "head_dim": 128,
                "sm": sm_norm,
            }
            if io_cg == "i8_ue8m7":
                avi_spec["io_dtype"] = io_cg
            specs.append(avi_spec)

    # 7. L2 device-autonomy metadata (PDL strictly sm_90a+, CUDA Graph WHILE always noted)
    autonomy: dict[str, Any] = {
        "cuda_graph_while_recommended": fl == "L2",
        "pdl_gdc_enabled": (fl == "L2" and sm_num >= 90),
    }
    if fl == "L2":
        if sm_num >= 70:
            specs.append({"role": "l2_graph_while", "op": "sublayer_l2", "quant": "cuda_graph_while", "sm": sm_norm})
        else:
            notes.append(f"L2 autonomy: skipped `l2_graph_while` on `{sm_norm}` (requires sm_70+ CUDA Graph Conditionals).")
        if sm_num >= 80:
            specs.append({"role": "l2_gate_up_act", "op": "sublayer_l2", "quant": "gate_up_act_i8out", "sm": sm_norm})
            specs.append({"role": "l2_down_resadd_norm", "op": "sublayer_l2", "quant": "down_resadd_norm", "sm": sm_norm, **({"io_dtype": io_cg} if io_cg == "i8_ue8m7" else {})})
        else:
            notes.append(f"L2 autonomy: skipped `l2_gate_up_act` and `l2_down_resadd_norm` on `{sm_norm}` (requires sm_80+).")
        if sm_num >= 90:
            notes.append("L2 autonomy: PDL (`griddepcontrol`) + CUDA Graph WHILE loop legal on target rung (KB: `pdl-gdc-prologue-overlap-vs-sm-saturation-cliff`).")
        elif sm_num >= 70:
            notes.append("L2 autonomy: PDL unavailable below sm_90a; use CUDA Graph WHILE loop with mapped ring (`cuda-graph-conditional-while-autonomy`).")

    # 8. Optional training suite
    if include_training:
        if sm_num >= 80:
            _append_role_group(specs, "training_sm80", sm_norm)
            if traits["recur"] in ("gdn", "ssm2"):
                specs.append({"role": "train_gdn_bwd", "op": "train_bwd", "quant": "gdn_bwd", "sm": sm_norm})
        if sm_num >= 89:
            specs.append({"role": "train_fp8_bwd", "op": "train_bwd", "quant": "fp8_bwd_2lvl", "sm": sm_norm})
        _append_role_group(specs, "training_base", sm_norm)
        if traits["act"] == "sqrelu":
            specs.append({"role": "train_act_bwd", "op": "train_bwd", "quant": "sqrelu_bwd", "sm": sm_norm})
        elif traits["act"] == "swiglu":
            specs.append({"role": "train_act_bwd", "op": "train_bwd", "quant": "swiglu_bwd", "sm": sm_norm})
        specs.append({"role": "train_rope_bwd", "op": "train_bwd", "quant": "rope_bwd", "sm": sm_norm})
        opt_role = "train_opt_8bit" if sm_num >= 80 else "train_opt_fp32"
        specs.append({"role": opt_role, "op": "train_opt", "quant": ("adamw_8bit_ue8m7" if sm_num >= 80 else "adamw_fused"), "sm": sm_norm})
        specs.append({"role": "train_opt_q7_24", "op": "train_opt", "quant": "adamw_q7_24", "sm": sm_norm})
        specs.append({"role": "train_grad_norm_clip", "op": "train_opt", "quant": "grad_norm_clip", "sm": sm_norm})

    # 9. Optional vision / multimodal suite (`--profile vlm`)
    if include_vision:
        _append_role_group(specs, "vision", sm_norm)

    # 10. Optional multi-GPU collectives (`include_collective=True`)
    if include_collective:
        _append_role_group(specs, "collective", sm_norm)

    # 11. Optional streaming GPU requant runtime roles (`--include-requant`)
    if include_requant:
        for r_name, q_mode in _REQUANT_RUNTIME_ROLES:
            specs.append({"role": r_name, "op": "sublayer_l2", "quant": q_mode, "sm": sm_norm})

    kv_layer_policy = classify_kv_layer(
        is_recurrent=(traits["recur"] in _RECURRENT_TRAITS and traits["attn"] not in _ATTN_ALL_TRAITS),
        sliding_window=(4096 if traits["attn"] == "swa" else 0),
        seq_len=32768,
        n_kv_heads=8,
        head_dim=(512 if traits["attn"] == "mla" else 128),
        n_global_layers=(8 if traits["recur"] in _RECURRENT_TRAITS else 32),
        codec_id=("q8" if traits["attn"] in _Q8_ATTN_TRAITS else "k5v5"),
        has_indexer=(traits["attn"] in _INDEXER_ATTN_TRAITS),
    )
    notes.append(
        f"KV layer policy: class={kv_layer_policy['layer_class']} codec={kv_layer_policy['codec_id']} "
        f"recommend_quant={kv_layer_policy['recommend_kv_quant']} ({kv_layer_policy['reason']})."
    )

    return {
        "kind": "codegen_bundle_plan",
        "sm": sm_norm,
        "rung": (eff_rung or rlbl),
        "supported_rungs": list(SUPPORTED_RUNGS),
        "fusion_level": fl,
        "profile": prof_norm,
        "model_traits": traits,
        "weight_quants": wq_list,
        "codec_availability": codec_availability,
        "kv_layer_policy": kv_layer_policy,
        "sm_count": sm_count,
        "l2_mb": l2_mb,
        "batch_size": batch_size,
        "autonomy": autonomy,
        "warnings": warnings,
        "notes": notes,
        "kernels": specs,
    }
