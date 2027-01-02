"""Canonical SSoT registry for weight codecs, KV-cache ladder (`k4v2..q8`, primary `k5v5`), Hadamard policies, and collision-free naming.

Separates four previously conflated axes:
  1. `codec_id`: pure mathematical storage format (`nvfp4`, `mxfp4`, `q4_k`, `k5v5`, `k4v3`, `q8`, ...).
  2. `layout`: memory layout (`aos`, `planar`, `flat_k16b`, `macro128`, `sp_2to4`, `paged_4k`).
  3. `hadamard_policy`: activation/KV rotation requirement (`required` | `recommended` | `optional` | `none`) + `hadamard_kind`.
  4. `op_mode` / `isa_backend`: op- and rung-specific kernel realization, with backwards-compatible alias resolution.
"""
from __future__ import annotations

from typing import Any

from .codegen_core import resolve_template_dir
from .config_loader import (
    load_codecs_cfg,
    load_profiles_and_perf_cfg,
    load_quant_catalog_cfg,
)

_CODECS_CFG = load_codecs_cfg()
_PROF_CFG = load_profiles_and_perf_cfg()
_QC_CFG = load_quant_catalog_cfg()

# Canonical KV-cache ladder ordered from lowest VRAM to reference accuracy (loaded from `config/codecs.toml`).
KV_CODEC_ORDER: tuple[str, ...] = tuple(str(x) for x in _CODECS_CFG["kv_codec_order"])


def _normalize_kv_codec(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    out["parent_storage"] = str(out.get("parent_storage") or "") or None
    out["supported_scale_fmts"] = tuple(str(s) for s in out.get("supported_scale_fmts") or ())
    out["accuracy_invariants"] = dict(out.get("accuracy_invariants") or {})
    out["op_modes"] = dict(out.get("op_modes") or {})
    return out


KV_CODEC_REGISTRY: dict[str, dict[str, Any]] = {
    cid: _normalize_kv_codec(_CODECS_CFG["kv_codecs"][cid])
    for cid in KV_CODEC_ORDER
}

KV_MODE_TO_CODEC: dict[str, str] = {
    str(k): str(v) for k, v in _CODECS_CFG["kv_mode_to_codec"].items()
}

_HAD_CFG = _CODECS_CFG["hadamard"]
HADAMARD_PRODUCER_MODES: frozenset[str] = frozenset(str(x) for x in _HAD_CFG["producer_modes"])
_HADAMARD_REQUIRED_EXACT: frozenset[str] = frozenset(str(x) for x in _HAD_CFG["required_exact"])
_HADAMARD_REQUIRED_PREFIXES: tuple[str, ...] = tuple(str(x) for x in _HAD_CFG["required_prefixes"])
_HADAMARD_RECOMMENDED_EXACT: frozenset[str] = frozenset(str(x) for x in _HAD_CFG["recommended_exact"])
_HADAMARD_RECOMMENDED_PREFIXES: tuple[str, ...] = tuple(str(x) for x in _HAD_CFG["recommended_prefixes"])
_HADAMARD_S4_RECOMMENDED: frozenset[str] = frozenset(str(x) for x in _HAD_CFG["s4_recommended"])
_HADAMARD_NONE_EXACT: frozenset[str] = frozenset(str(x) for x in _HAD_CFG["none_exact"])

_WEIGHT_MODE_TO_CODEC: dict[str, str] = {
    str(k): str(v) for k, v in _CODECS_CFG["weight_mode_to_codec"].items()
}
_IMMA_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _CODECS_CFG["aliases"]["imma"].items()}
_GEMV_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _CODECS_CFG["aliases"]["gemv"].items()}


def canonical_weight_codec_id(mode: str | None) -> str:
    """Strip layout/backend suffixes to return the canonical weight format identifier."""
    q = (mode or "int8").strip().lower()
    return _WEIGHT_MODE_TO_CODEC.get(q, q)


def infer_weight_layout(mode: str | None) -> str:
    """Return the canonical storage layout for a weight op-mode."""
    q = (mode or "int8").strip().lower()
    if q == "sp_2to4_s8":
        return "sp_2to4"
    if q.endswith("_planar"):
        return "planar"
    if q == "nvfp4_macro128":
        return "macro128"
    if q == "nvfp4_k16":
        return "k16"
    if q == "q8_0p":
        return "flat_k16b"
    return "aos"


def classify_weight_hadamard(mode: str | None) -> tuple[str, str]:
    """Return `(hadamard_policy, hadamard_kind)` for a weight format.

    Policies:
      - `required`: rotation is structurally baked into the weight lattice (EXL3/Trellis/FITQ/Dict/PQ/1-bit).
      - `recommended`: optional per-model, strongly recommended for sub-4b / FP4 / INT4 outlier accuracy.
      - `optional`: clean without rotation; FWHT can still be enabled for extra accuracy headroom.
      - `none`: unrotated passthrough or 2:4 structured sparsity.
    """
    q = (mode or "int8").strip().lower()
    if q in _HADAMARD_NONE_EXACT:
        return "none", "none"
    if q in _HADAMARD_REQUIRED_EXACT or q.startswith(_HADAMARD_REQUIRED_PREFIXES):
        return "required", "fwht128"
    if q in _HADAMARD_S4_RECOMMENDED:
        return "recommended", "fwht128_s4"
    if q in _HADAMARD_RECOMMENDED_EXACT or q.startswith(_HADAMARD_RECOMMENDED_PREFIXES):
        return "recommended", "fwht128"
    return "optional", "fwht128"


def resolve_quant_alias(op: str, quant: str | None, *, sm_num: int = 89) -> tuple[str | None, str | None]:
    """Resolve canonical weight/KV codec aliases to the op-specific mode string.

    Returns `(resolved_mode, alias_note)`. Preserves exact legacy mode names verbatim.
    """
    if quant is None:
        return None, None
    q = quant.strip().lower()
    if not q:
        return None, None

    if op == "attn_decode":
        if q in ("mla_decode", "swa_decode", "softcap_sinks", "dsa_sparse_attn"):
            return q, None
        cid = KV_MODE_TO_CODEC.get(q)
        if cid and cid in KV_CODEC_REGISTRY:
            target = KV_CODEC_REGISTRY[cid]["op_modes"].get("attn_decode")
            if target and target != q:
                return target, f"Resolved KV alias `{q}` -> `{target}` (canonical codec `{cid}`)."
        return q, None

    if op == "attn_verify":
        if q.endswith("_verify") or q in ("mla_decode", "swa_decode", "softcap_sinks", "bmma_prefilter", "retrieve_2stage", "dsa_indexer"):
            return q, None
        cid = KV_MODE_TO_CODEC.get(q)
        if cid and cid in KV_CODEC_REGISTRY:
            target = KV_CODEC_REGISTRY[cid]["op_modes"].get("attn_verify")
            if target and target != q:
                return target, f"Resolved KV alias `{q}` -> `{target}` (canonical codec `{cid}`)."
        return q, None

    if op == "imma":
        if q == "nvfp4":
            tgt = "nvfp4_qmma" if sm_num >= 89 else "nvfp4_k16"
            return tgt, f"Resolved weight alias `{q}` -> `{tgt}` on `imma` (sm_{sm_num})."
        if q in _IMMA_ALIASES:
            tgt = _IMMA_ALIASES[q]
            return tgt, f"Resolved weight alias `{q}` -> `{tgt}` on `imma` (sm_{sm_num})."
        return q, None

    if op == "gemv":
        if q in _GEMV_ALIASES:
            tgt = _GEMV_ALIASES[q]
            return tgt, f"Resolved weight alias `{q}` -> `{tgt}` on `gemv`."
        return q, None

    return q, None


def build_role_codec_contracts(plan: dict[str, Any]) -> dict[str, Any]:
    """Build structured `codec_id`, `weight_contract`, `kv_contract`, and `hadamard_contract` for `cg_bundle_v2`."""
    op = str(plan.get("op") or "")
    q = plan.get("quant")
    ep = plan.get("epilogue")
    out_ep = plan.get("out_epilogue")
    mode = str(q or ep or "")

    out: dict[str, Any] = {
        "codec_id": mode or op,
        "hadamard_producer": bool(
            (ep in HADAMARD_PRODUCER_MODES) or (out_ep in HADAMARD_PRODUCER_MODES)
        ),
        "graph_capture_safe": bool(
            op in ("gemv", "imma", "imma_s4", "norm_quant", "attn_decode", "attn_prefill", "attn_verify", "gdn_ssm", "moe_route", "moe_gemm", "lm_head_screen", "trellis_dp", "repack", "rung_isa", "sublayer_l2", "train_bwd", "train_opt", "embed", "sample", "spec_ctrl", "vision", "collective")
        ),
    }

    # 1. KV-cache producer / consumer / repack roles
    is_kv_role = (
        op in ("attn_decode", "attn_prefill", "attn_verify")
        or (op == "norm_quant" and ep == "qknorm_rope_kvstore")
        or (op == "repack" and q in ("k5v5_split", "tile_page4k"))
    )
    if is_kv_role:
        kv_mode = str(q or ep or "")
        cid = KV_MODE_TO_CODEC.get(kv_mode, "k5v5" if q == "k5v5_split" else "q8")
        spec = KV_CODEC_REGISTRY.get(cid, KV_CODEC_REGISTRY["q8"])
        head_dim = int(
            (plan.get("wave_plan") or {}).get("head_dim")
            or (plan.get("candidates") or [{}])[0].get("head_dim")
            or 128
        )
        role_dir = (
            "producer"
            if op == "norm_quant"
            else ("repack" if op == "repack" else ("prefill" if op == "attn_prefill" else "consumer"))
        )
        _quant_verify_i8_modes = (
            "q8_paged_verify",
            "k5v5_paged_verify",
            "k5v5_peel_hi4_verify",
            "k5v4_paged_verify",
            "k4v4_paged_verify",
            "k4v3_verify",
            "k4v2_verify",
            "k3v3_verify",
            "k5v5_imma_verify",
        )
        q_dtype = (
            "int8_packed"
            if (op == "attn_verify" and mode in _quant_verify_i8_modes)
            else ("fp32" if op == "attn_verify" else ("int8" if op == "attn_prefill" else "int8_packed"))
        )
        out["codec_id"] = cid
        out["kv_contract"] = {
            "role_kind": role_dir,
            "codec_id": cid,
            "tier": spec["tier"],
            "k_bits": spec["k_bits"],
            "v_bits": spec["v_bits"],
            "bits_per_el": spec["bits_per_el"],
            "split_plane": bool(spec["split_plane"]),
            "peelable": bool(spec["peelable"]),
            "parent_storage": spec["parent_storage"],
            "kv_pack": str(plan.get("kv_pack") or "planar"),
            "page_tokens": plan.get("page_tokens"),
            "scale_fmt": str(plan.get("scale_fmt") or spec["default_scale_fmt"]),
            "fast_exp": str(plan.get("fast_exp") or "hw_ex2"),
            "head_dim": head_dim,
            "q_dtype": q_dtype,
            "hadamard_policy": spec["hadamard_policy"],
            "hadamard_kind": spec["hadamard_kind"],
            "hadamard_axes": spec["hadamard_axes"],
            "accuracy_invariants": dict(spec["accuracy_invariants"]),
        }
        out["hadamard_contract"] = {
            "policy": spec["hadamard_policy"],
            "kind": spec["hadamard_kind"],
            "axes": spec["hadamard_axes"],
            "requires_external_hadamard": spec["hadamard_policy"] == "required",
        }
        return out

    # 2. Weight-quantized GEMV / IMMA / IMMA_S4 / MoE / Rung-ISA roles
    if op in ("gemv", "imma", "imma_s4", "rung_isa"):
        cid = canonical_weight_codec_id(mode)
        h_pol, h_kind = classify_weight_hadamard(mode)
        out["codec_id"] = cid
        out["weight_contract"] = {
            "codec_id": cid,
            "op_mode": mode,
            "layout": infer_weight_layout(mode),
            "hadamard_policy": h_pol,
            "hadamard_kind": h_kind,
        }
        out["hadamard_contract"] = {
            "policy": h_pol,
            "kind": h_kind,
            "axes": "act_in",
            "requires_external_hadamard": h_pol == "required",
        }
        return out

    out["hadamard_contract"] = {
        "policy": "none",
        "kind": "none",
        "axes": "none",
        "requires_external_hadamard": False,
    }
    return out


def build_codec_catalog_summary() -> dict[str, Any]:
    """Structured summary of the canonical KV ladder (`k4v2..q8`, primary `k5v5`) and Hadamard policies for `--catalog`."""
    return {
        "kv_primary_default": "k5v5",
        "kv_ladder": [KV_CODEC_REGISTRY[k] for k in KV_CODEC_ORDER],
        "hadamard_policies": {
            "required_examples": ["exl3_bytesum_*", "trellis_*", "fq0p5..fq6", "fitq_t*", "dict*", "vq2d*", "pq*", "k4v2", "k3v3"],
            "recommended_examples": ["w4a4", "w2a4", "w158a4", "nvfp4", "mxfp4", "int4_g128", "q2_k", "q3_k", "iq1..iq3", "k4v3", "k4v4"],
            "optional_examples": ["q4_0", "q4_k", "q5_k", "q6_k", "int8", "fp8_*", "k5v5", "k5v4", "q8"],
            "producers": sorted(HADAMARD_PRODUCER_MODES),
        },
        "canonical_naming_grammar": "k_<rung>_<op>_<codec>[_<geom>][_<pack_scale>][_<epilogue_io>][_<sched>][_v<N>][_reduce]",
    }


# Machine-readable engine kernel completeness contract enforced by `bundle-verify --profile`
# (loaded from `config/quant_catalog.toml`).
ENGINE_KERNEL_CONTRACT: tuple[dict[str, Any], ...] = tuple(
    {
        "capability": str(ent["capability"]),
        "tier": str(ent["tier"]),
        "status": str(ent["status"]),
        "ops": tuple(str(x) for x in ent["ops"]),
        "modes": tuple(str(x) for x in ent["modes"]),
        "required_kv_codecs": tuple(str(x) for x in ent["required_kv_codecs"]),
        "required_abi_fields": tuple(str(x) for x in ent["required_abi_fields"]),
        "target_rungs": tuple(str(x) for x in ent["target_rungs"]),
        "invariants": tuple(str(x) for x in ent["invariants"]),
    }
    for ent in _QC_CFG["engine_kernel_contract"]
)

# Profile completeness definitions enforced fail-closed by `gpu_diag.py bundle-verify --profile <name>`
# (loaded from `config/profiles_and_perf.toml`).
BUNDLE_PROFILE_REQUIREMENTS: dict[str, tuple[dict[str, Any], ...]] = {
    str(pname): tuple(
        {
            "cap": str(req["cap"]),
            "ops": tuple(str(o) for o in req["ops"]),
            "modes": tuple(str(m) for m in req["modes"]),
        }
        for req in reqs
    )
    for pname, reqs in _PROF_CFG["profile_requirements"].items()
}

CG_RING_ABI_VERSION = int(_QC_CFG["cg_ring_abi_version"])


def render_cg_ring_abi_h() -> str:
    """Render portable C11/C++20 POD ABI header `common/cg_ring_abi.h` (0 CUDA types, 64B cacheline-isolated).

    Shared across Rust (`#[repr(C, align(64))]`), C++20, Python (`ctypes`), and CUDA kernels for:
      1. Lock-free SPSC CPU <-> GPU command/response ring (`CgHostGpuRingHeader`, `CgRingCmdSlot`, `CgRingRespSlot`)
         driving single-launch detached autonomous `CUDA Graph WHILE + IF` loops (both inference and training).
      2. Lock-free VRAM / pinned-host MoE expert streaming ring (`CgMoeVramRingDesc`, `CgMoeVramRingSlot`)
         with per-slot `ready_seq` / `consumed_seq` acquire/release counters and zero `cudaEvent_t` handles.
    """
    return (resolve_template_dir("common_runtime") / "cg_ring_abi.h").read_text(encoding="utf-8")


# Silicon-proven architectural mechanics separated by layer (loaded from `config/quant_catalog.toml`).
LAYERED_PROVEN_MECHANICS: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(x) for x in v)
    for k, v in _QC_CFG["layered_proven_mechanics"].items()
}

def build_engine_contract_summary() -> dict[str, Any]:
    """Return structured engine kernel completeness contract + supported bundle verification profiles."""
    return {
        "capabilities": list(ENGINE_KERNEL_CONTRACT),
        "profiles": {
            pname: [req["cap"] for req in reqs]
            for pname, reqs in BUNDLE_PROFILE_REQUIREMENTS.items()
        },
        "layered_proven_mechanics": {k: list(v) for k, v in LAYERED_PROVEN_MECHANICS.items()},
    }


def classify_kv_layer(
    *,
    is_recurrent: bool = False,
    sliding_window: int = 0,
    seq_len: int = 4096,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    n_global_layers: int = 1,
    codec_id: str = "k5v5",
    has_indexer: bool = True,
) -> dict[str, Any]:
    """4-class KV layer auto-classifier (`RECURRENT | SWA | GLOBAL_INDEXED | GLOBAL_SURROGATE`) + 150 MiB ROI gate."""
    if codec_id not in KV_CODEC_REGISTRY:
        raise ValueError(f"Unknown KV codec `{codec_id}` (supported: {', '.join(KV_CODEC_ORDER)}).")
    spec = KV_CODEC_REGISTRY[codec_id]
    bpe = float(spec["bits_per_el"])
    eff_seq = min(int(seq_len), int(sliding_window)) if (sliding_window > 0) else int(seq_len)
    if is_recurrent:
        layer_class = "RECURRENT"
        vram_bytes = 0
        q8_bytes = 0
    else:
        layer_class = "SWA" if (sliding_window > 0) else ("GLOBAL_INDEXED" if has_indexer else "GLOBAL_SURROGATE")
        # Both K and V planes per element.
        vram_bytes = int(2.0 * eff_seq * n_kv_heads * head_dim * (bpe / 8.0))
        q8_bytes = int(2.0 * eff_seq * n_kv_heads * head_dim * (8.5 / 8.0))
    total_saved_bytes = max(0, q8_bytes - vram_bytes) * max(1, int(n_global_layers))
    roi_threshold_bytes = 150 * 1024 * 1024
    recommend_quant = (not is_recurrent) and (total_saved_bytes >= roi_threshold_bytes)
    return {
        "layer_class": layer_class,
        "codec_id": codec_id,
        "bits_per_el": bpe,
        "eff_seq_tokens": 0 if is_recurrent else eff_seq,
        "layer_vram_bytes": vram_bytes,
        "hybrid_saved_bytes": total_saved_bytes,
        "roi_threshold_bytes": roi_threshold_bytes,
        "recommend_kv_quant": recommend_quant,
        "reason": (
            "recurrent_state_no_kv"
            if is_recurrent
            else ("below_150mib_hybrid_roi_gate" if not recommend_quant else "meets_150mib_hybrid_roi_gate")
        ),
    }


def validate_kv_producer_math(
    codec_id: str,
    *,
    norm_match_k: bool = False,
    norm_match_v: bool = False,
    qjl_residual: bool = False,
    is_pure_rope: bool = True,
    post_rope_reloc: bool = False,
) -> dict[str, Any]:
    """Fail-closed math guard for sealed KV codecs (`Prop 1.1`, `Theorem 1.1`, and pure-RoPE relocation)."""
    norm_id = str(codec_id or "").strip().lower()
    if norm_id in KV_MODE_TO_CODEC:
        norm_id = KV_MODE_TO_CODEC[norm_id]
    if norm_id not in KV_CODEC_REGISTRY:
        raise ValueError(f"Unknown KV codec `{codec_id}` (supported: {', '.join(KV_CODEC_ORDER)}).")
    spec = KV_CODEC_REGISTRY[norm_id]
    kb = int(spec["k_bits"])
    vb = int(spec["v_bits"])
    # Prop 1.1: disable norm_match on any 2-bit axis to prevent variance amplification.
    if (kb == 2 and norm_match_k) or (vb == 2 and norm_match_v):
        raise ValueError(f"Prop 1.1 violation on `{norm_id}` (k_bits={kb}, v_bits={vb}): norm_match must be disabled on 2-bit axes.")
    # Theorem 1.1: QJL 1-bit residual sketch is strictly valid only for <= 3-bit K.
    if qjl_residual and kb > 3:
        raise ValueError(f"Theorem 1.1 violation on `{norm_id}` (k_bits={kb}): QJL 1-bit residual is restricted to <= 3-bit K.")
    # Uniform K5V5 post-RoPE relocation is strictly restricted to pure-RoPE attention layers.
    if post_rope_reloc and not is_pure_rope:
        raise ValueError(f"Post-RoPE relocation on `{norm_id}` is forbidden on non-pure-RoPE/NoPE/MLA layers.")
    if post_rope_reloc and norm_id != "k5v5":
        raise ValueError(f"Uniform post-RoPE relocation is defined for `k5v5` (got `{norm_id}`).")
    return {
        "codec_id": norm_id,
        "k_bits": kb,
        "v_bits": vb,
        "hadamard_policy": spec["hadamard_policy"],
        "requires_k_b1_ballot_sync": bool(post_rope_reloc or spec["accuracy_invariants"].get("k_b1_coarse_plane")),
        "valid": True,
    }
