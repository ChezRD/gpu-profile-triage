"""SSoT-driven requantization edge classifier and fail-closed `bundle-requant` CLI policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config_loader import load_abi_schema_cfg, load_codecs_cfg


def _resolve_codec(codecs_cfg: dict[str, Any], name_or_id: str | int) -> tuple[str, dict[str, Any], int]:
    wc = codecs_cfg["weight_codecs"]
    if isinstance(name_or_id, int) or (isinstance(name_or_id, str) and name_or_id.isdigit()):
        target_id = int(name_or_id)
        for cname, meta in wc.items():
            if int(meta["codec_id"]) == target_id:
                return str(cname), meta, target_id
        raise ValueError(f"Unknown codec_id `{target_id}` (not in config/codecs.toml).")
    cname = str(name_or_id)
    if cname not in wc:
        raise ValueError(f"Unknown codec `{cname}` (not in config/codecs.toml).")
    return cname, wc[cname], int(wc[cname]["codec_id"])


def _resolve_const(table: dict[str, int], raw: str | int, label: str) -> tuple[str, int]:
    if isinstance(raw, int) or (isinstance(raw, str) and raw.isdigit()):
        val = int(raw)
        for k, v in table.items():
            if int(v) == val:
                return str(k), val
        raise ValueError(f"Unknown {label} id `{val}`.")
    key = str(raw).upper()
    if key not in table:
        raise ValueError(f"Unknown {label} `{raw}` (expected one of {sorted(table.keys())}).")
    return key, int(table[key])


REPACK_FAST_PATH_SECTIONS: dict[str, tuple[str, ...]] = {
    "repack_tca_tbe_bf16": ("repack_tca_tbe_common", "repack_tca_tbe_bf16"),
    "repack_tca_tbe_fp8": ("repack_tca_tbe_common", "repack_tca_tbe_fp8"),
    "repack_idempotent_copy": ("repack_idempotent_copy",),
    "repack_zero_peel": ("repack_zero_peel",),
    "repack_flat_k16b": ("repack_flat_k16b",),
    "repack_ozaki2_soa": ("repack_absmax_helper", "repack_ozaki2_soa"),
    "repack_w8a8_g128_checked": ("repack_w8a8_g128_checked",),
}


def _select_fast_path_kernel(edge_name: str, src_name: str, dst_name: str) -> str | None:
    if edge_name == "ENTROPY_LOSSLESS":
        pair = {src_name, dst_name}
        if "bf16_tca_tbe" in pair:
            return "repack_tca_tbe_bf16"
        if "fp8_e4m3_tca_tbe" in pair:
            return "repack_tca_tbe_fp8"
        return None
    if edge_name == "LOSSLESS_REPACK":
        if src_name == dst_name:
            return "repack_idempotent_copy"
        if dst_name == "trit5" and src_name in {"tq1_0", "tq2_0"}:
            return "repack_zero_peel"
        return "repack_flat_k16b"
    if edge_name == "ZERO_REPACK_PEEL":
        return "repack_zero_peel"
    if edge_name == "NEAR_LOSSLESS_REPACK":
        if dst_name == "ozaki2_soa":
            return "repack_ozaki2_soa"
        if dst_name == "int8":
            return "repack_w8a8_g128_checked"
    return None


def classify_requant_edge(
    src_codec: str | int,
    dst_codec: str | int,
    src_basis: str | int | None = None,
    dst_basis: str | int | None = None,
    src_layout: str | int = "DEFAULT",
    dst_layout: str | int = "DEFAULT",
    *,
    svd_rank: int = 0,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """1:1 Python mirror of `cg_requant_classify` driven strictly by `config/codecs.toml` and `config/abi_schema.toml`."""
    if svd_rank < 0:
        raise ValueError(f"svd_rank must be >= 0, got {svd_rank}.")
    schema = load_abi_schema_cfg(config_dir)
    codecs_cfg = load_codecs_cfg(config_dir)
    rr = codecs_cfg["requant_rules"]
    consts = schema["constants"]
    basis_tbl = {str(k): int(v) for k, v in consts["basis"].items()}
    layout_tbl = {str(k): int(v) for k, v in consts["layout"].items()}
    edge_tbl = {str(k): int(v) for k, v in consts["edge"].items()}
    ef_tbl = {str(k): int(v) for k, v in consts["edge_flag"].items()}
    tier_order = [str(t) for t in rr["tier_order"]]
    tier_idx = {t: i for i, t in enumerate(tier_order)}

    src_name, src_meta, src_id = _resolve_codec(codecs_cfg, src_codec)
    dst_name, dst_meta, dst_id = _resolve_codec(codecs_cfg, dst_codec)

    s_basis_raw = src_meta.get("required_basis", "NONE") if src_basis is None else src_basis
    d_basis_raw = dst_meta.get("required_basis", "NONE") if dst_basis is None else dst_basis
    src_basis_name, src_basis_id = _resolve_const(basis_tbl, s_basis_raw, "basis")
    dst_basis_name, dst_basis_id = _resolve_const(basis_tbl, d_basis_raw, "basis")
    src_layout_name, src_layout_id = _resolve_const(layout_tbl, src_layout, "layout")
    dst_layout_name, dst_layout_id = _resolve_const(layout_tbl, dst_layout, "layout")

    s_tier = tier_idx[str(src_meta["tier"])]
    d_tier = tier_idx[str(dst_meta["tier"])]
    s_bpw = int(src_meta["bpw_x1000"])
    d_bpw = int(dst_meta["bpw_x1000"])
    s_blk = int(src_meta["block_elems"])
    d_blk = int(dst_meta["block_elems"])

    needs_inv_basis = int(src_basis_id != 0 and src_basis_id != dst_basis_id)
    needs_fwd_basis = int(dst_basis_id != 0 and src_basis_id != dst_basis_id)
    fast_eligible = int(needs_inv_basis == 0 and needs_fwd_basis == 0 and svd_rank == 0)

    two_pass_set = {str(c) for c in rr.get("two_pass_codecs", ())}
    needs_two_pass = int(svd_rank > 0 or dst_name in two_pass_set)
    needs_hessian = 0
    fast_path = 0
    edge_flags = 0
    flag_names: list[str] = []

    idem_name = str(rr.get("idempotent_same_basis_layout_flag", "IDEMPOTENT_COPY"))
    if src_id == dst_id and src_basis_id == dst_basis_id and src_layout_id == dst_layout_id:
        edge_flags |= ef_tbl[idem_name]
        flag_names.append(idem_name)
    if bool(rr.get("group_coarsen_is_lossy", True)) and s_tier >= 1 and s_blk > 1 and d_blk > s_blk:
        edge_flags |= ef_tbl["GROUP_COARSEN_LOSSY"]
        flag_names.append("GROUP_COARSEN_LOSSY")
    dq_src = {tier_idx[str(t)] for t in rr.get("double_quant_fp8_src_tiers", ())}
    dq_dst = {tier_idx[str(t)] for t in rr.get("double_quant_fp8_dst_tiers", ())}
    if s_tier in dq_src and d_tier in dq_dst:
        edge_flags |= ef_tbl["DOUBLE_QUANT_FP8"]
        flag_names.append("DOUBLE_QUANT_FP8")
    asym_pref = {tier_idx[str(t)] for t in rr.get("asym_preferred_tiers", ())}
    if d_tier in asym_pref:
        edge_flags |= ef_tbl["ASYM_PREFERRED"]
        flag_names.append("ASYM_PREFERRED")

    ent_pairs = {frozenset((str(a), str(b))) for a, b in rr.get("entropy_lossless_pairs", ())}
    rep_edges = {(str(a), str(b)) for a, b in rr.get("lossless_repack_edges", ())}
    peel_edges = {(str(a), str(b)) for a, b in rr.get("zero_repack_peel_edges", ())}
    near_edges = {(str(a), str(b)) for a, b in rr.get("near_lossless_repack_edges", ())}
    hess_pairs = {(tier_idx[str(a)], tier_idx[str(b)]) for a, b in rr.get("hessian_required_tier_pairs", ())}
    hess_bpw_lt = int(rr["hessian_required_bpw_lt_x1000"])
    safe_max_src = tier_idx[str(rr["safe_downquant_max_src_tier"])]

    if svd_rank == 0 and src_basis_id == dst_basis_id and frozenset((src_name, dst_name)) in ent_pairs:
        edge_name = "ENTROPY_LOSSLESS"
        fast_path = fast_eligible
        needs_two_pass = 0
    elif (src_id == dst_id and (src_basis_id == dst_basis_id or s_tier == 0)) or (
        src_basis_id == dst_basis_id and (src_name, dst_name) in rep_edges
    ):
        edge_name = "LOSSLESS_REPACK"
        fast_path = fast_eligible
        needs_two_pass = int(svd_rank > 0)
    elif src_basis_id == dst_basis_id and (src_name, dst_name) in peel_edges:
        edge_name = "ZERO_REPACK_PEEL"
        fast_path = fast_eligible
        needs_two_pass = int(svd_rank > 0)
    elif src_basis_id == dst_basis_id and (src_name, dst_name) in near_edges:
        edge_name = "NEAR_LOSSLESS_REPACK"
        fast_path = fast_eligible
        needs_two_pass = int(svd_rank > 0)
    elif d_tier < s_tier or (d_tier == s_tier and d_bpw > s_bpw):
        edge_name = "REDUNDANT_UPQUANT"
        fast_path = 0
    elif s_tier <= safe_max_src and s_tier < d_tier:
        edge_name = "SAFE_DOWNQUANT"
        if d_bpw < hess_bpw_lt or (s_tier, d_tier) in hess_pairs:
            needs_hessian = 1
    else:
        edge_name = "LOSSY_TRANSCODE"
        if d_bpw < hess_bpw_lt:
            needs_hessian = 1

    return {
        "src_codec": src_name,
        "dst_codec": dst_name,
        "src_codec_id": src_id,
        "dst_codec_id": dst_id,
        "src_tier": str(src_meta["tier"]),
        "dst_tier": str(dst_meta["tier"]),
        "src_basis": src_basis_name,
        "dst_basis": dst_basis_name,
        "src_layout": src_layout_name,
        "dst_layout": dst_layout_name,
        "svd_rank": int(svd_rank),
        "edge_class": edge_name,
        "edge_kind": edge_tbl[edge_name],
        "edge_flags": edge_flags,
        "edge_flag_names": flag_names,
        "needs_inv_basis": needs_inv_basis,
        "needs_fwd_basis": needs_fwd_basis,
        "needs_hessian": needs_hessian,
        "needs_two_pass_stats": needs_two_pass,
        "fast_path_available": fast_path,
        "fast_path_kernel": _select_fast_path_kernel(edge_name, src_name, dst_name) if fast_path else None,
        "near_lossless_min_sqnr_db": float(rr["near_lossless_min_sqnr_db"]),
    }


def evaluate_bundle_requant(
    src_codec: str | int,
    dst_codec: str | int,
    *,
    src_basis: str | int | None = None,
    dst_basis: str | int | None = None,
    src_layout: str | int = "DEFAULT",
    dst_layout: str | int = "DEFAULT",
    svd_rank: int = 0,
    allow_lossy: bool = False,
    allow_upquant: bool = False,
    hessian: str | Path | None = None,
    data_free: bool = False,
    preserve_scale_zp: bool = False,
    bit_exact_int8: bool = False,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Classify a requantization edge and enforce fail-closed policy flags for `gpu_diag.py bundle-requant`."""
    edge = classify_requant_edge(
        src_codec,
        dst_codec,
        src_basis=src_basis,
        dst_basis=dst_basis,
        src_layout=src_layout,
        dst_layout=dst_layout,
        svd_rank=svd_rank,
        config_dir=config_dir,
    )
    schema = load_abi_schema_cfg(config_dir)
    rf = {str(k): int(v) for k, v in schema["constants"]["requant_flag"].items()}
    requant_flags = 0
    if allow_lossy:
        requant_flags |= rf["ALLOW_LOSSY"]
    if allow_upquant:
        requant_flags |= rf["ALLOW_UPQUANT"]
    if data_free:
        requant_flags |= rf["DATA_FREE_NO_HESSIAN"]
    if preserve_scale_zp:
        requant_flags |= rf["PRESERVE_SCALE_ZP"]
    if bit_exact_int8:
        requant_flags |= rf["BIT_EXACT_INT8"]

    violations: list[str] = []
    if edge["edge_class"] == "LOSSY_TRANSCODE" and not allow_lossy:
        violations.append(
            f"LOSSY_TRANSCODE rejected for {edge['src_codec']} -> {edge['dst_codec']}: pass --allow-lossy to permit."
        )
    if edge["edge_class"] == "REDUNDANT_UPQUANT" and not allow_upquant:
        violations.append(
            f"REDUNDANT_UPQUANT rejected for {edge['src_codec']} -> {edge['dst_codec']}: pass --allow-upquant to permit."
        )
    if edge["needs_hessian"] == 1 and not hessian and not data_free:
        violations.append(
            f"Hessian required (needs_hessian=1) for {edge['src_codec']} -> {edge['dst_codec']}: pass --hessian <path> or --data-free."
        )

    return {
        "ok": len(violations) == 0,
        "rc": 0 if len(violations) == 0 else 2,
        "edge": edge,
        "requant_flags": requant_flags,
        "hessian_path": str(hessian) if hessian else None,
        "data_free": bool(data_free),
        "violations": violations,
    }
