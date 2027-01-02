"""Model-capability multi-level fusion orchestrator (`--fusion-level L0|L1|L2`, `--model-traits`, `--emit-bundle`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .codegen_codec_registry import (
    BUNDLE_PROFILE_REQUIREMENTS,
    KV_CODEC_REGISTRY,
    KV_MODE_TO_CODEC,
    classify_kv_layer,
    classify_weight_hadamard,
    resolve_quant_alias,
)
from .codegen_policy import (
    EXL3_QUANTS,
    FITQ2_QUANTS,
    GGUF_QUANTS,
    PARETO_R9_QUANTS,
    SUPPORTED_RUNGS,
    VDICT_QUANTS,
    parse_sm_arch,
    rung_label,
)
from .codegen_wave import resolve_rung_and_sm
from .config_loader import (
    load_bundle_roles_cfg,
    load_codecs_cfg,
    load_profiles_and_perf_cfg,
    load_quant_catalog_cfg,
    load_rungs_cfg,
)

_PROF_CFG = load_profiles_and_perf_cfg()
_RUNGS_CFG = load_rungs_cfg()
_QUANT_CFG = load_quant_catalog_cfg()
_ROLES_CFG = load_bundle_roles_cfg()
_CODECS_CFG = load_codecs_cfg()
_WEIGHT_CODECS: dict[str, dict[str, Any]] = dict(_CODECS_CFG["weight_codecs"])
_ALL_REPACK_MODES: tuple[str, ...] = tuple(
    str(x) for x in (*_QUANT_CFG["modes"]["repack_base"], *_QUANT_CFG["modes"]["repack_ext"])
)
_KV_VERIFY_MODE_MAP: dict[str, str] = {str(k): str(v) for k, v in _ROLES_CFG["kv_verify_mode_map"].items()}

FUSION_LEVELS: tuple[str, ...] = tuple(str(x) for x in _PROF_CFG["fusion_levels"])

MODEL_TRAIT_SCHEMA: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(v) for v in vals)
    for k, vals in _PROF_CFG["model_traits"]["schema"].items()
}

DEFAULT_MODEL_TRAITS: dict[str, str] = {
    str(k): str(v)
    for k, v in _PROF_CFG["model_traits"]["defaults"].items()
}

_RUNG_ANCHOR_ISA: dict[str, str] = {
    str(spec["short_label"]): str(spec["anchor_isa"])
    for r_id in _RUNGS_CFG["rung_order"]
    for spec in (_RUNGS_CFG["rungs"][r_id],)
}


_DIRECT_OUT_EPILOGUES = frozenset(str(x) for x in _PROF_CFG["direct_out_epilogues"])
_BMF_CFG = _ROLES_CFG["bmf"]
_BMF_NANOQUANT_CODECS = frozenset(str(x) for x in _BMF_CFG["codecs"])
_BMF_ROLES: tuple[str, ...] = tuple(str(x) for x in _BMF_CFG["roles"])
_BMF_DISPATCH_ROLE: str = str(_BMF_CFG["dispatch_role"])
_REQUANT_RUNTIME_ROLES: tuple[tuple[str, str], ...] = tuple(
    (str(ent["role"]), str(ent["mode"])) for ent in _ROLES_CFG["requant_runtime_roles"]
)
_AUTONOMOUS_RING_ROLES: tuple[dict[str, Any], ...] = tuple(dict(ent) for ent in _ROLES_CFG["autonomous_ring_roles"])
_ROLE_LAYOUTS_CFG = _ROLES_CFG["role_layouts"]
_WEIGHT_LAYOUT_OPS = frozenset(str(x) for x in _ROLE_LAYOUTS_CFG["weight_ops"])
_KV_LAYOUT_OPS = frozenset(str(x) for x in _ROLE_LAYOUTS_CFG["kv_ops"])
_WEIGHT_LAYOUT_OVERRIDES: dict[str, str] = {str(k): str(v) for k, v in _ROLE_LAYOUTS_CFG["weight_overrides"].items()}
_NORM_ROUTING_CFG = _ROLES_CFG["norm_routing"]
_ROT_BASES = frozenset(str(x) for x in _NORM_ROUTING_CFG["rot_bases"])
_FP8_QUANTS = frozenset(str(x) for x in _NORM_ROUTING_CFG["fp8_quants"])
_FP8_MIN_SM = int(_NORM_ROUTING_CFG["fp8_min_sm"])
_FP4_QUANTS = frozenset(str(x) for x in _NORM_ROUTING_CFG["fp4_quants"])
_FP4_MIN_SM = int(_NORM_ROUTING_CFG["fp4_min_sm"])
_ROT_EPILOGUES: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in _NORM_ROUTING_CFG["rot_epilogues"].items()}
_PROFILE_TRAIT_OVERRIDES: dict[str, dict[str, Any]] = {
    str(k): dict(v) for k, v in _ROLES_CFG["profile_trait_overrides"].items()
}
_S8_MODE_EXACT: dict[int, str] = {int(k): str(v) for k, v in _ROLES_CFG["s8_mode_by_sm"]["exact"].items()}
_S8_MODE_DEFAULT: str = str(_ROLES_CFG["s8_mode_by_sm"]["default"])
_WQ_ROUTING_CFG = _ROLES_CFG["weight_quant_routing"]
_GEMV_IN_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _WQ_ROUTING_CFG["gemv_input_aliases"].items()}
_EXTRA_GEMV_IN_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _WQ_ROUTING_CFG["extra_gemv_input_aliases"].items()}
_IMMA_IN_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _WQ_ROUTING_CFG["imma_input_aliases"].items()}
_EXTRA_IMMA_IN_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _WQ_ROUTING_CFG["extra_imma_input_aliases"].items()}
_IMMA_FORCE_OVERRIDES: dict[str, str] = {str(k): str(v) for k, v in _WQ_ROUTING_CFG["imma_force_overrides"].items()}
_GEMV_I8_UE8M7_BASE = frozenset(str(x) for x in _WQ_ROUTING_CFG["gemv_i8_ue8m7_base"])
_SWAPAB_BASE = frozenset(str(x) for x in _WQ_ROUTING_CFG["swapab_base"])
_IMMA_I8_UE8M7_EXTRA = frozenset(str(x) for x in _WQ_ROUTING_CFG["imma_i8_ue8m7_extra"])
_IMMA_GROUP_M_OVERRIDES: dict[str, int] = {str(k): int(v) for k, v in _WQ_ROUTING_CFG["imma_group_m_overrides"].items()}
_SVD_RESIDUAL_ROLES: tuple[str, ...] = tuple(str(x) for x in _WQ_ROUTING_CFG["svd_residual_roles"])
_ATTN_PREFILL_MODES: dict[str, str] = {str(k): str(v) for k, v in _ROLES_CFG["attn_prefill_modes"].items() if k != "default"}
_ATTN_PREFILL_DEFAULT: str = str(_ROLES_CFG["attn_prefill_modes"]["default"])
_STATIC_ROLE_GROUPS: dict[str, tuple[dict[str, Any], ...]] = {
    str(k): tuple(dict(ent) for ent in ents)
    for k, ents in _ROLES_CFG["static_role_groups"].items()
}
_KV_LAYER_POL_CFG = _ROLES_CFG["kv_layer_policy"]
_RECURRENT_TRAITS = frozenset(str(x) for x in _KV_LAYER_POL_CFG["recurrent_traits"])
_ATTN_ALL_TRAITS = frozenset(str(x) for x in _KV_LAYER_POL_CFG["attn_all_traits"])
_INDEXER_ATTN_TRAITS = frozenset(str(x) for x in _KV_LAYER_POL_CFG["indexer_attn_traits"])
_Q8_ATTN_TRAITS = frozenset(str(x) for x in _KV_LAYER_POL_CFG["q8_attn_traits"])


def _append_role_group(specs: list[dict[str, Any]], group_name: str, sm_norm: str) -> None:
    for ent in _STATIC_ROLE_GROUPS[group_name]:
        specs.append({**ent, "sm": sm_norm})


def infer_role_layouts(
    op: str,
    quant: str | None,
    *,
    kv_pack: str | None = None,
) -> tuple[str | None, str | None]:
    """Return canonical `(weight_layout, kv_layout)` tags shared across rungs and variants."""
    op_n = str(op or "").strip().lower()
    q_n = str(quant or "").strip().lower() or None
    if op_n in _WEIGHT_LAYOUT_OPS:
        if q_n is not None and q_n in _WEIGHT_LAYOUT_OVERRIDES:
            return _WEIGHT_LAYOUT_OVERRIDES[q_n], None
        return q_n, None
    if op_n in _KV_LAYOUT_OPS:
        pk = str(kv_pack or "planar").strip().lower()
        return None, f"{q_n or op_n}:{pk}"
    return None, None


def parse_model_traits(raw: str | None) -> dict[str, str]:
    """Parse and fail-closed validate comma-separated `key=value` model capability traits."""
    traits = dict(DEFAULT_MODEL_TRAITS)
    if not raw:
        return traits
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid `--model-traits` entry `{tok}` (expected `key=value`).")
        k, v = tok.split("=", 1)
        kn = k.strip().lower()
        vn = v.strip().lower()
        if kn not in MODEL_TRAIT_SCHEMA:
            raise ValueError(
                f"Unknown model trait `{kn}` (supported: {', '.join(sorted(MODEL_TRAIT_SCHEMA))})."
            )
        allowed = MODEL_TRAIT_SCHEMA[kn]
        if vn not in allowed:
            raise ValueError(
                f"Invalid value `{vn}` for trait `{kn}` (supported: {', '.join(allowed)})."
            )
        traits[kn] = vn
    return traits


def parse_weight_quants(raw: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    """Parse and validate heterogeneous `--weight-quants` list against `config/codecs.toml`."""
    if raw is None:
        return None
    wmap = _CODECS_CFG.get("weight_mode_to_codec") or {}
    parts = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        tok = str(p).strip().lower()
        if not tok:
            continue
        if tok not in _WEIGHT_CODECS and tok in wmap:
            tok = str(wmap[tok]).strip().lower()
        if tok in seen:
            continue
        if tok not in _WEIGHT_CODECS:
            raise ValueError(f"Unknown weight codec `{tok}` in `--weight-quants` (not in config/codecs.toml).")
        seen.add(tok)
        out.append(tok)
    if not out:
        raise ValueError("`--weight-quants` must specify at least one codec.")
    return out


def _codec_norm_role(
    imma_wq: str,
    gemv_wq: str,
    sm_num: int,
    traits_rot: str,
    *,
    multi_wq_mode: bool = False,
    required_basis: str | None = None,
) -> str:
    req_b = str(required_basis or "NONE").strip().upper()
    if multi_wq_mode:
        if req_b in _ROT_BASES:
            return "norm_rot_quant"
        if (
            classify_weight_hadamard(imma_wq)[0] == "required"
            or classify_weight_hadamard(gemv_wq)[0] == "required"
        ):
            return "norm_rot_quant"
        if imma_wq in _FP8_QUANTS:
            return "norm_quant_fp8"
        if imma_wq in _FP4_QUANTS and sm_num >= _FP4_MIN_SM:
            return "norm_quant_fp4"
        return "norm_quant"
    if (
        traits_rot != "none"
        or classify_weight_hadamard(imma_wq)[0] == "required"
        or classify_weight_hadamard(gemv_wq)[0] == "required"
    ):
        return "norm_rot_quant"
    if imma_wq in _FP8_QUANTS:
        return "norm_quant_fp8"
    if imma_wq in _FP4_QUANTS and sm_num >= _FP4_MIN_SM:
        return "norm_quant_fp4"
    return "norm_quant"


def _check_codec_sm_support(wq_name: str, sm_num: int, sm_norm: str) -> tuple[bool, str | None]:
    meta = _WEIGHT_CODECS.get(wq_name) or {}
    min_sm = int(meta.get("min_sm") or 61)
    if sm_num < min_sm:
        return False, f"weight_quant `{wq_name}` requires sm_{min_sm}+ (got {sm_norm})."
    if sm_num < _FP8_MIN_SM and wq_name in _FP8_QUANTS:
        return False, f"Trait `weight_quant={wq_name}` QMMA FP8 projection requires `sm_{_FP8_MIN_SM}+` (got `{sm_norm}`)."
    return True, None


def _tag_codec_spec(spec: dict[str, Any], wq_name: str) -> dict[str, Any]:
    meta = _WEIGHT_CODECS.get(wq_name)
    if meta is not None:
        spec["weight_codec"] = wq_name
        spec["codec_id"] = int(meta["codec_id"])
    return spec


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


def emit_fusion_bundle(
    *,
    out_dir: Path,
    sm: str | None = None,
    rung: str | None = None,
    fusion_level: str = "L1",
    model_traits: str | dict[str, str] | None = None,
    weight_quants: str | list[str] | tuple[str, ...] | None = None,
    sm_count: int | None = None,
    l2_mb: float | None = None,
    batch_size: int = 1,
    include_training: bool = False,
    include_vision: bool = False,
    include_collective: bool = False,
    include_requant: bool = False,
    profile: str | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Generate all kernels in a fusion bundle plus `bundle_manifest.json`."""
    from .codegen_tool import run_codegen

    bplan = plan_fusion_bundle(
        sm=sm,
        rung=rung,
        fusion_level=fusion_level,
        model_traits=model_traits,
        weight_quants=weight_quants,
        sm_count=sm_count,
        l2_mb=l2_mb,
        batch_size=batch_size,
        include_training=include_training,
        include_vision=include_vision,
        include_collective=include_collective,
        include_requant=include_requant,
        profile=profile,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[dict[str, Any]] = []
    all_passed = True
    for spec in bplan["kernels"]:
        role = str(spec["role"])
        k_path = out_dir / f"{role}.cu"
        cg_kw: dict[str, Any] = {
            "op": spec["op"],
            "sm": spec["sm"],
            "sm_count": sm_count,
            "l2_mb": l2_mb,
            "batch_size": batch_size,
            "out_path": k_path,
            "standalone": True,
            "verify": verify,
        }
        for key in ("quant", "epilogue", "out_epilogue", "io_dtype", "kv_pack", "page_tokens", "scale_fmt", "fast_exp", "split_kv", "split_k", "head_dim", "k_dim"):
            if key in spec:
                cg_kw[key] = spec[key]
        res = run_codegen(**cg_kw)
        all_passed = all_passed and bool(res.get("passed"))
        emitted.append({
            "role": role,
            "op": spec["op"],
            "kernel_name": res.get("kernel_name"),
            "path": str(k_path),
            "passed": bool(res.get("passed")),
        })

    manifest = {
        "kind": "codegen_bundle",
        "passed": all_passed,
        "sm": bplan["sm"],
        "rung": bplan["rung"],
        "fusion_level": bplan["fusion_level"],
        "profile": bplan.get("profile"),
        "model_traits": bplan["model_traits"],
        "kv_layer_policy": bplan.get("kv_layer_policy"),
        "autonomy": bplan["autonomy"],
        "warnings": bplan["warnings"],
        "notes": bplan["notes"],
        "out_dir": str(out_dir),
        "kernel_count": len(emitted),
        "kernels": emitted,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


from .codegen_bundle_graph import (  # noqa: E402, F401
    _base_compatible,
    _param_map_for_role,
    _ptr_base,
)
from .codegen_bundle_graph import build_pipeline_graph as _build_pipeline_graph_impl  # noqa: E402


def build_pipeline_graph(
    *,
    roles_spec: dict[str, dict[str, Any]],
    model_traits: dict[str, str] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Delegate pipeline graph construction to `codegen_bundle_graph.py` with `DEFAULT_MODEL_TRAITS`."""
    return _build_pipeline_graph_impl(
        roles_spec=roles_spec,
        model_traits=model_traits,
        profile=profile,
        default_traits=DEFAULT_MODEL_TRAITS,
    )
