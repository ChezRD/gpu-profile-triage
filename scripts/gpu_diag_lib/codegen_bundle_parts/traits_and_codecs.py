"""Model-capability multi-level fusion orchestrator (`--fusion-level L0|L1|L2`, `--model-traits`, `--emit-bundle`)."""
from __future__ import annotations

from typing import Any

from ..codegen_codec_registry import (
    classify_weight_hadamard,
)
from ..config_loader import (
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


