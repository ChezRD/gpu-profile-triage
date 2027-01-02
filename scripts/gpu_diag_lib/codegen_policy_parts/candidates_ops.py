"""Config-driven non-IMMA candidate template builder (presets from `config/candidates.toml`)."""
from __future__ import annotations

from typing import Any

from ..config_loader import load_candidates_cfg
from .constants import (
    _EPI_MODE_MAP,
    _MOE_MODE_MAP,
    _QUANT_MODE_MAP,
    _TRELLIS_DP_MODE_MAP,
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_BIDIR_MODES,
    ATTN_VERIFY_PARITY_MAP,
    EXL3_FITQ2_VDICT_QUANTS,
    EXL3_QUANTS,
    EXT_GEMV_QUANTS,
    EXT_GEMV_SPECS,
    EXT_REPACK_MODES,
    GGUF_QUANTS,
    MODERN_GEMV_QUANTS,
    PARETO_R9_QUANTS,
)

_NI_CFG = load_candidates_cfg()["non_imma"]


def _presets(op_key: str, sub_key: str, **extra: Any) -> list[dict[str, Any]]:
    return [{**dict(row), **extra} for row in _NI_CFG[op_key][sub_key]]


def _build_gemv(q_norm: str | None, sm_num: int, io_norm: str, threads: int | None, warnings: list[str]) -> list[dict[str, Any]]:
    cfg = _NI_CFG["gemv"]
    q_mode = _QUANT_MODE_MAP["gemv"][q_norm or "q8_0p"]
    if q_norm in PARETO_R9_QUANTS:
        qs = str(q_norm)
        if qs in ("int6_g128_peel", "int7_g128_peel"):
            key = "int67_peel"
        elif qs.startswith("w8_w4_ksplit"):
            key = "w8_w4_ksplit"
        elif qs.startswith(("e8_nestquant_", "leech24_", "exl3_half_")):
            key = "e8_exl3"
        elif qs.startswith(("aqlm_", "vptq_")):
            key = "aqlm_vptq"
        else:
            key = "qtip_ik"
        row = dict(_NI_CFG["gemv_pareto_r9"][key])
        row["name"] = f"gemv_{qs}_{row['threads']}t"
        row["quant_mode"] = q_mode
        return [row]
    is_trellis = q_norm in cfg["trellis_quants"]
    is_ext = q_norm in EXT_GEMV_QUANTS
    is_phase2 = q_norm in MODERN_GEMV_QUANTS or q_norm in GGUF_QUANTS or q_norm in EXL3_FITQ2_VDICT_QUANTS
    if is_ext:
        def_bcast = EXT_GEMV_SPECS[str(q_norm)][3]
        if threads is not None:
            raw = _presets("gemv", "ext_user", threads=threads, broadcast_hdr=def_bcast, quant_mode=q_mode)
        else:
            raw = _presets("gemv", "ext_default", broadcast_hdr=def_bcast, quant_mode=q_mode)
    elif threads is not None:
        raw = []
        for row in cfg["user"]:
            rpw = int(row["phase2_rows"]) if (is_phase2 and "phase2_rows" in row) else int(row["rows_per_warp"])
            mr = int(row["gguf_regs"]) if (q_norm in GGUF_QUANTS and "gguf_regs" in row) else int(row["max_regs"])
            raw.append({"name": str(row["name"]), "threads": threads, "rows_per_warp": rpw, "max_regs": mr, "min_ctas": int(row["min_ctas"]), "quant_mode": q_mode})
    elif is_phase2:
        def_regs = 64 if (q_norm in MODERN_GEMV_QUANTS or q_norm in EXL3_FITQ2_VDICT_QUANTS) else 80
        raw = [
            {"name": str(row["name"]), "threads": int(row["threads"]), "rows_per_warp": int(row["rows_per_warp"]), "max_regs": (def_regs if row.get("use_def_regs") else int(row["max_regs"])), "min_ctas": int(row["min_ctas"]), "quant_mode": q_mode}
            for row in cfg["phase2"]
        ]
    elif q_norm == "int8_g64":
        raw = _presets("gemv", "int8_g64_user", threads=threads, quant_mode=q_mode) if threads is not None else _presets("gemv", "int8_g64_default", quant_mode=q_mode)
    elif is_trellis:
        raw = _presets("gemv", "trellis", quant_mode=q_mode)
    elif sm_num == 61:
        raw = _presets("gemv", "sm61", quant_mode=q_mode)
    else:
        raw = _presets("gemv", "default", quant_mode=q_mode)

    if sm_num == 61 and (is_phase2 or (threads is not None and not is_trellis)):
        warnings.append(
            "Pascal sm_61 note: emulated IMAD (3.15c) dominates over dp4a (1.27c); prefer 4-row activation reuse "
            "(`rows_per_warp=4`, <=64 regs) where supported."
        )
    sb_map = cfg["smem_barriers"]
    sb_key = (
        "int4_g128_i8"
        if (io_norm == "i8_ue8m7" and (q_norm in EXL3_FITQ2_VDICT_QUANTS or q_norm in ("int4_g128", "q4_0", "q8_0p", "int8_row")))
        else ("exl3_fp32" if q_norm in EXL3_QUANTS else (str(q_norm) if str(q_norm) in sb_map else "default"))
    )
    sb = sb_map[sb_key]
    if io_norm == "i8_ue8m7" and q_norm == "mxfp4_prmt" and threads is None:
        raw = [*_presets("gemv", "cta128_mxfp4_prmt", quant_mode=q_mode), *raw]
    elif io_norm == "i8_ue8m7" and q_norm in EXL3_FITQ2_VDICT_QUANTS and threads is None:
        raw.sort(key=lambda r: (0 if int(r["threads"]) == 256 else 1))
    elif io_norm == "i8_ue8m7" and q_norm in ("int4_g128", "int8_row", "q4_0", "q8_0p") and threads is None:
        raw = _presets("gemv", "cta128_i8_hi_occ", quant_mode=q_mode)
    for t in raw:
        warps = t["threads"] // 32
        t["static_smem_bytes"] = int(sb["base"]) + warps * int(sb["per_warp"])
        t["barriers"] = int(sb["barriers"])
        t["io_dtype"] = io_norm
        t["forbid_evict_first"] = False
        t["require_evict_first"] = (sm_num >= 80) and (q_norm not in GGUF_QUANTS)
    return raw


def _build_attn_prefill(q_norm: str | None, sm_num: int, head_dim: int | None, scale_norm: str, io_norm: str = "fp32") -> list[dict[str, Any]]:
    cfg = _NI_CFG["attn_prefill"]
    q_mode = _QUANT_MODE_MAP["attn_prefill"][q_norm or "flash_i8"]
    eff_hd = head_dim if head_dim is not None else 64
    if q_norm == "dp4a_flash_prefill":
        dp_smem = 2 * (4 if eff_hd == 512 else 8) * (eff_hd // 4) * 4
        return [
            {"name": f"dp4a_prefill_d{eff_hd}_{p['suffix']}", "threads": int(p["threads"]), "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]), "head_dim": eff_hd, "quant_mode": q_mode, "scale_fmt": scale_norm, "static_smem_bytes": dp_smem, "barriers": int(p["barriers"])}
            for p in cfg["dp4a_flash_prefill"]
        ]
    if q_norm in ATTN_PREFILL_BIDIR_MODES:
        k_ds = 16 if eff_hd == 64 else 33
        use_imma = sm_num >= 80
        pf_s_extra = (3072 if eff_hd >= 256 else 2048) if use_imma else 128
        smem = (16 if use_imma else 8) * k_ds * 4 + 2 * (16 if use_imma else 8) * 4 + pf_s_extra
        hi = eff_hd >= 256
        bidir_rows = cfg["bidir"] if use_imma else cfg.get("bidir_legacy", cfg["bidir"])
        return [
            {"name": f"prefill_bidir_d{eff_hd}_{p['suffix']}", "threads": int(p["threads"]), "max_regs": int(p["regs_hi" if hi else "regs_lo"]), "min_ctas": int(p["ctas_hi" if hi else "ctas_lo"]), "head_dim": eff_hd, "quant_mode": q_mode, "use_imma": use_imma, "static_smem_bytes": smem, "barriers": int(p["barriers"])}
            for p in bidir_rows
        ]
    if (q_norm or "flash_i8") == "flash_i8" and eff_hd == 64 and io_norm != "i8_ue8m7" and "flash_d64_topk" in cfg:
        return [
            {
                "name": f"flash_prefill_d{eff_hd}_{p['suffix']}",
                "threads": int(p["threads"]),
                "max_regs": int(p["max_regs"]),
                "min_ctas": int(p["min_ctas"]),
                "head_dim": eff_hd,
                "tile_kv": int(p["tile_kv"]),
                "quant_mode": q_mode,
                "io_dtype": io_norm,
                "static_smem_bytes": int(p["static_smem_bytes"]),
                "barriers": int(p["barriers"]),
            }
            for p in cfg["flash_d64_topk"]
        ]
    smem = 32 * ((eff_hd // 4) + 8) * 4 + eff_hd * 8 * 4 + 2 * 32 * 4
    hi = eff_hd >= 128
    fp = cfg["flash_primary"]
    out = [{"name": f"flash_prefill_d{eff_hd}_{fp['suffix']}", "threads": int(fp["threads"]), "max_regs": int(fp["regs_hi" if hi else "regs_lo"]), "min_ctas": int(fp["ctas_hi" if hi else "ctas_lo"]), "head_dim": eff_hd, "tile_kv": 32, "quant_mode": q_mode, "io_dtype": io_norm, "static_smem_bytes": smem, "barriers": int(fp["barriers"])}]
    if q_norm in cfg["flash_alt_quants"]:
        fa = cfg["flash_alt_ge128" if hi else "flash_alt_lt128"]
        out.append({"name": f"flash_prefill_d{eff_hd}_{fa['suffix']}", "threads": int(fa["threads"]), "max_regs": int(fa["max_regs"]), "min_ctas": int(fa["min_ctas"]), "head_dim": eff_hd, "tile_kv": 32, "quant_mode": q_mode, "io_dtype": io_norm, "static_smem_bytes": smem, "barriers": int(fa["barriers"])})
    return out


def _build_attn_verify(
    q_norm: str | None, sm_num: int, hd: int | None, ptok_norm: int | None, pack_norm: str,
    scale_norm: str, exp_norm: str, part_norm: str, threads: int | None, io_norm: str = "fp32",
) -> list[dict[str, Any]]:
    cfg = _NI_CFG["attn_verify"]
    q_mode = _QUANT_MODE_MAP["attn_verify"][q_norm or "k5v5_verify"]
    bmma_mode = (1 if (80 <= sm_num <= 89) else (2 if sm_num == 90 else 0)) if q_norm == "bmma_prefilter" else 0
    part_mode = {"fp32": 0, "i16_ue8m7": 1, "q15_16": 2}.get(part_norm, 0)
    if q_norm == "k5v5_imma_verify":
        v_hd = hd or 128
        le = v_hd <= 256
        return [
            {"name": f"verify_imma_d{v_hd}_{p['suffix']}", "threads": int(p["threads"]), "max_regs": int(p["regs_le256" if le else "regs_gt256"]), "min_ctas": int(p["ctas_le256" if le else "ctas_gt256"]), "quant_mode": q_mode, "bmma_mode": 0, "head_dim": v_hd, "page_tokens": ptok_norm or 32, "use_paged_4k": 1 if pack_norm == "paged_4k" else 0, "part_mode": part_mode, "kv_pack": pack_norm, "scale_fmt": scale_norm, "io_dtype": io_norm, "static_smem_bytes": int(p["static_smem_bytes"]), "barriers": int(p["barriers"])}
            for p in cfg["imma_verify"]
        ]
    if q_norm in ATTN_VERIFY_PARITY_MAP:
        v_hd = hd or 128
        le = v_hd <= 256
        pp = cfg["parity_primary"]
        common = {"quant_mode": q_mode, "bmma_mode": 0, "head_dim": v_hd, "page_tokens": ptok_norm or 32, "use_paged_4k": 1 if pack_norm == "paged_4k" else 0, "part_mode": part_mode, "kv_pack": pack_norm, "scale_fmt": scale_norm, "io_dtype": io_norm}
        out = [{"name": f"verify_parity_d{v_hd}_{pp['suffix']}", "threads": int(pp["threads"]), "max_regs": int(pp["regs_le256" if le else "regs_gt256"]), "min_ctas": int(pp["ctas_le256" if le else "ctas_gt256"]), "static_smem_bytes": int(pp["static_smem_bytes"]), "barriers": int(pp["barriers"]), **common}]
        if v_hd <= 128:
            for ex in cfg["parity_le128_extras"]:
                out.append({"name": f"verify_parity_d{v_hd}_{ex['suffix']}", "threads": int(ex["threads"]), "max_regs": int(ex["max_regs"]), "min_ctas": int(ex["min_ctas"]), "static_smem_bytes": int(ex["static_smem_bytes"]), "barriers": int(ex["barriers"]), **common})
        return out
    if q_norm in ATTN_MLA_SWA_MODES:
        ms_hd = hd if hd is not None else (512 if q_norm == "mla_decode" else 128)
        ms_th = threads if threads is not None else 128
        is_mla = q_norm == "mla_decode"
        max_ms_th = 512 if (is_mla and sm_num >= 80) else 256
        if ms_th > max_ms_th:
            raise ValueError(f"`attn_verify/{q_norm}` supports `--threads <= {max_ms_th}` (got {ms_th}).")
        if is_mla and sm_num >= 80 and "mla_imma" in cfg:
            raw_mla = list(cfg["mla_imma"])
            if sm_num >= 120:
                raw_mla = [p for p in raw_mla if int(p.get("threads", 256)) <= 128]
                if len(raw_mla) == 1:
                    r0 = dict(raw_mla[0])
                    r0["max_regs"] = max(208, int(r0["max_regs"]))
                    r1 = {**r0, "suffix": "_m16_1cta", "max_regs": 255, "min_ctas": 1}
                    raw_mla = [r0, r1]
            mla_rows = [p for p in raw_mla if threads is None or int(p.get("threads", ms_th)) == threads] or raw_mla
            return [
                {"name": f"{q_norm}_d{ms_hd}_{int(threads if threads is not None else p.get('threads', ms_th))}t{p['suffix']}", "threads": int(threads if threads is not None else p.get("threads", ms_th)), "head_dim": ms_hd, "page_tokens": 32, "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]), "exact_min_ctas": bool(p.get("exact_min_ctas", False)), "quant_mode": q_mode, "bmma_mode": 0, "static_smem_bytes": int(p["static_smem_bytes"]), "dyn_smem_bytes": int(p.get("dyn_smem_bytes", 0)), "barriers": int(p["barriers"]), "require_evict_first": True, "forbid_evict_first": False, "kv_pack": "planar", "scale_fmt": scale_norm, "fast_exp": exp_norm, "io_dtype": "fp32"}
                for p in mla_rows
            ]
        return [
            {"name": f"{q_norm}_d{ms_hd}_{ms_th}t{p['suffix']}", "threads": ms_th, "head_dim": ms_hd, "page_tokens": 32, "max_regs": int(p["mla_regs" if is_mla else "other_regs"]), "min_ctas": int(p["min_ctas"]), "quant_mode": q_mode, "bmma_mode": 0, "static_smem_bytes": int(p["static_smem_bytes"]), "barriers": int(p["barriers"]), "require_evict_first": sm_num >= 80, "forbid_evict_first": False, "kv_pack": "planar", "scale_fmt": scale_norm, "fast_exp": exp_norm, "io_dtype": "fp32"}
            for p in cfg["mla_swa"]
        ]
    if q_norm == "retrieve_2stage":
        return _presets("attn_verify", "retrieve_2stage", quant_mode=q_mode, bmma_mode=0, head_dim=hd or 128, page_tokens=ptok_norm or 32)
    if q_norm == "dsa_indexer":
        return _presets("attn_verify", "dsa_indexer_imma" if sm_num >= 80 else "dsa_indexer", quant_mode=q_mode, bmma_mode=0, head_dim=hd or 128)
    if q_norm == "q8_verify":
        return _presets("attn_verify", "q8_verify", quant_mode=q_mode, bmma_mode=0)
    return _presets("attn_verify", "default", quant_mode=q_mode, bmma_mode=bmma_mode)


def _build_norm_quant(
    q_norm: str | None, e_norm: str | None, k_dim: int | None, head_dim: int | None,
    pack_norm: str, ptok_norm: int | None, threads: int | None,
) -> list[dict[str, Any]]:
    cfg = _NI_CFG["norm_quant"]
    e_mode = _EPI_MODE_MAP[e_norm or "rmsnorm_quant"]
    if e_norm in ("qknorm_rope_kvstore", "qknorm_rope_q_quant", "k5v5_post_rope_reloc"):
        kv_ladder_on = (e_norm in ("k5v5_post_rope_reloc", "qknorm_rope_q_quant")) or (q_norm is not None)
        raw = _presets("norm_quant", "qknorm_ladder" if (e_norm == "qknorm_rope_kvstore" and kv_ladder_on) else "qknorm_plain", epi_mode=e_mode)
        if kv_ladder_on:
            for t in raw:
                t.update({"head_dim": int(k_dim or head_dim or 128), "page_tokens": int(ptok_norm or 32), "use_paged_4k": (1 if (e_norm != "qknorm_rope_q_quant" and pack_norm == "paged_4k") else 0), "fwht_mode": 0, "use_lloyd_max": 0})
    elif e_norm == "conv1d_silu_quant":
        raw = _presets("norm_quant", "conv1d_silu_quant", epi_mode=e_mode)
    elif e_norm in ("layernorm_quant", "residual_bias_cast"):
        th_n = threads if threads is not None else 128
        raw = [
            {"name": f"norm_{e_norm}_{th_n}t{p['suffix']}", "threads": th_n, "max_regs": int(p["max_regs"]), "min_ctas": int(p["ctas_le128" if th_n <= 128 else "ctas_gt128"]), "epi_mode": e_mode}
            for p in cfg["layernorm_residual"]
        ]
        if threads is None and "layernorm_residual_extra_256t" in cfg:
            ex2 = cfg["layernorm_residual_extra_256t"]
            raw.append({"name": f"norm_{e_norm}_{int(ex2['threads'])}t", "threads": int(ex2["threads"]), "max_regs": int(ex2["max_regs"]), "min_ctas": int(ex2["min_ctas"]), "epi_mode": e_mode})
    elif e_norm in ("rhad256_quant", "rowstats_regcache"):
        th_n = threads if threads is not None else 128
        pr, ex = cfg["rhad_rowstats_primary"], cfg["rhad_rowstats_extra"]
        raw = [
            {"name": f"norm_{e_norm}_{th_n}t", "threads": th_n, "max_regs": int(pr["max_regs"]), "min_ctas": int(pr["ctas_le128" if th_n <= 128 else "ctas_gt128"]), "epi_mode": e_mode},
            {"name": f"norm_{e_norm}{ex['suffix']}", "threads": int(ex["threads"]), "max_regs": int(ex["max_regs"]), "min_ctas": int(ex["min_ctas"]), "epi_mode": e_mode},
        ]
    elif threads is not None:
        raw = _presets("norm_quant", "user", threads=threads, epi_mode=e_mode)
    else:
        narrow = (k_dim is not None and k_dim <= 1024) or e_norm in cfg["narrow_epilogues"]
        raw = _presets("norm_quant", "narrow" if narrow else "wide", epi_mode=e_mode)

    sb_map = cfg["smem_barriers"]
    sb = sb_map[str(e_norm)] if str(e_norm) in sb_map else sb_map["default"]
    for t in raw:
        warps = t["threads"] // 32
        t["static_smem_bytes"] = warps * int(sb["per_warp_words"]) * 4 + int(sb.get("fixed_bytes", 0))
        t["barriers"] = int(sb["barriers"])
    return raw


def _build_attn_decode(
    q_norm: str | None, sm_num: int, head_dim: int | None, ptok_norm: int | None,
    pack_norm: str, scale_norm: str, exp_norm: str, io_norm: str, page_geo: dict[str, Any] | None, threads: int | None,
) -> list[dict[str, Any]]:
    cfg = _NI_CFG["attn_decode"]
    q_mode = _QUANT_MODE_MAP["attn_decode"][q_norm or "q8_kv"]
    hd = head_dim if head_dim is not None else (256 if q_norm == "bmma_1b_screen" else (512 if q_norm == "mla_decode" else 128))
    use_bmma_hw = (q_norm == "bmma_1b_screen") and (sm_num in (80, 86, 87, 88, 89)) and (hd in (256, 512))
    if q_norm in ATTN_MLA_SWA_MODES:
        ms_th = threads if threads is not None else 128
        is_mla = q_norm == "mla_decode"
        max_ms_th = 512 if (is_mla and sm_num >= 80) else 256
        if ms_th > max_ms_th:
            raise ValueError(f"`attn_decode/{q_norm}` supports `--threads <= {max_ms_th}` (got {ms_th}).")
        if is_mla and sm_num >= 80 and "mla_imma" in cfg:
            raw_mla = list(cfg["mla_imma"])
            if sm_num >= 120:
                raw_mla = [p for p in raw_mla if int(p.get("threads", 256)) <= 128]
                if len(raw_mla) == 1:
                    r0 = dict(raw_mla[0])
                    r0["max_regs"] = max(208, int(r0["max_regs"]))
                    r1 = {**r0, "suffix": "_m16_1cta", "max_regs": 255, "min_ctas": 1}
                    raw_mla = [r0, r1]
            mla_rows = [p for p in raw_mla if threads is None or int(p.get("threads", ms_th)) == threads] or raw_mla
            return [
                {"name": f"{q_norm}_d{hd}_{int(threads if threads is not None else p.get('threads', ms_th))}t{p['suffix']}", "threads": int(threads if threads is not None else p.get("threads", ms_th)), "head_dim": hd, "page_tokens": 32, "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]), "exact_min_ctas": bool(p.get("exact_min_ctas", False)), "quant_mode": q_mode, "static_smem_bytes": int(p["static_smem_bytes"]), "dyn_smem_bytes": int(p.get("dyn_smem_bytes", 0)), "barriers": int(p["barriers"]), "require_evict_first": True, "forbid_evict_first": False, "kv_pack": "planar", "scale_fmt": scale_norm, "fast_exp": exp_norm, "io_dtype": "fp32"}
                for p in mla_rows
            ]
        return [
            {"name": f"{q_norm}_d{hd}_{ms_th}t{p['suffix']}", "threads": ms_th, "head_dim": hd, "page_tokens": 32, "max_regs": int(p["mla_regs" if is_mla else "other_regs"]), "min_ctas": int(p["min_ctas"]), "quant_mode": q_mode, "static_smem_bytes": int(p["static_smem_bytes"]), "barriers": int(p["barriers"]), "require_evict_first": sm_num >= 80, "forbid_evict_first": False, "kv_pack": "planar", "scale_fmt": scale_norm, "fast_exp": exp_norm, "io_dtype": "fp32"}
            for p in cfg["mla_swa"]
        ]
    if q_norm == "bmma_1b_screen":
        return _presets("attn_decode", "bmma_1b_screen", threads=(threads if threads is not None else 128), head_dim=hd, page_tokens=32, bmma_hw=use_bmma_hw, quant_mode=q_mode, require_evict_first=(sm_num >= 80), forbid_evict_first=False)
    if q_norm == "dsa_sparse_attn":
        return _presets("attn_decode", "dsa_sparse_attn", head_dim=hd, page_tokens=32, quant_mode=q_mode, require_evict_first=(sm_num >= 80), forbid_evict_first=False, kv_pack="planar", scale_fmt="ue8m7", fast_exp="cody_waite", io_dtype="fp32")
    raw = _presets("attn_decode", "user", threads=threads, head_dim=hd, page_tokens=ptok_norm or 32, quant_mode=q_mode) if threads is not None else _presets("attn_decode", "default", head_dim=hd, page_tokens=ptok_norm or 32, quant_mode=q_mode)
    for t in raw:
        if t["threads"] > 256:
            raise ValueError(f"`attn_decode` supports `--threads <= 256` (got {t['threads']}) to keep 1D SMEM merge scratch <= 256 floats.")
        t.update({"require_evict_first": sm_num >= 80, "forbid_evict_first": False, "kv_pack": pack_norm, "scale_fmt": scale_norm, "fast_exp": exp_norm, "io_dtype": io_norm})
        if page_geo:
            t.update({"page_bytes": page_geo["page_bytes"], "page_used_bytes": page_geo["used_bytes"], "pad_waste_pct": page_geo["pad_waste_pct"]})
    return raw


def build_non_imma_templates(
    ctx: dict[str, Any],
    *,
    threads: int | None,
    k_dim: int | None,
    n_dim: int | None,
    m_dim: int | None,
    head_dim: int | None,
    group_m: int | None,
    split_k_mode: str,
    n_q_heads: int,
    states: int | None,
    steps: int | None,
    top_k: int | None,
) -> list[dict[str, Any]]:
    op_norm, sm_num, q_norm, e_norm = ctx["op_norm"], ctx["sm_num"], ctx["q_norm"], ctx["e_norm"]
    io_norm, pack_norm, ptok_norm = ctx["io_norm"], ctx["pack_norm"], ctx["ptok_norm"]
    scale_norm, exp_norm, page_geo, hd = ctx["scale_norm"], ctx["exp_norm"], ctx["page_geo"], ctx["hd"]
    eff_sm_count, warnings = ctx["eff_sm_count"], ctx["warnings"]

    if op_norm == "gemv":
        return _build_gemv(q_norm, sm_num, io_norm, threads, warnings)
    if op_norm == "repack":
        q_mode = _QUANT_MODE_MAP["repack"][q_norm or "flat_k16b"]
        key = q_norm if q_norm in ("flat_k16b", "q8_inplace_xpose") else ("ext" if q_norm in EXT_REPACK_MODES else "default")
        return _presets("repack", key, quant_mode=q_mode)
    if op_norm == "dequant_tile":
        q_mode = _QUANT_MODE_MAP["dequant_tile"][q_norm or "bf16"]
        return _presets("dequant_tile", "default", quant_mode=q_mode)
    if op_norm == "block_ldlq":
        q_mode = _QUANT_MODE_MAP["block_ldlq"][q_norm or "step_tile16"]
        return _presets("block_ldlq", "default", quant_mode=q_mode)
    if op_norm == "rung_isa":
        q_mode = _QUANT_MODE_MAP["rung_isa"][q_norm or "dp4a_4row"]
        key = str(q_norm) if str(q_norm) in _NI_CFG["rung_isa"] else "default"
        rows = _presets("rung_isa", key, quant_mode=q_mode)
        if q_norm in ("omma_sf_nvfp4", "omma_sf_mxfp4", "tcgen05_utcomma_fp4") and io_norm == "i8_ue8m7":
            for r in rows:
                r["io_dtype"] = io_norm
        return rows
    if op_norm == "attn_prefill":
        return _build_attn_prefill(q_norm, sm_num, head_dim, scale_norm, io_norm)
    if op_norm == "attn_verify":
        return _build_attn_verify(q_norm, sm_num, hd, ptok_norm, pack_norm, scale_norm, exp_norm, str(ctx.get("part_norm") or "fp32"), threads, io_norm)
    if op_norm == "gdn_ssm":
        cfg = _NI_CFG["gdn_ssm"]
        q_mode = _QUANT_MODE_MAP["gdn_ssm"][q_norm or "delta_decode"]
        gdn_dv = head_dim if head_dim is not None else 128
        gdn_th = 32 if (eff_sm_count is not None and n_q_heads < 2 * eff_sm_count and gdn_dv >= 128) else 64
        if q_norm in ("wy_chunk", "wy_chunk_ozaki2", "mamba2_ssd_chunk_scan", "kda_decode"):
            return _presets("gdn_ssm", str(q_norm), quant_mode=q_mode)
        if q_norm == "deferred_rollback":
            rb_k = "deferred_rollback_le64" if gdn_dv <= 64 else ("deferred_rollback_le128_sm100" if (gdn_dv <= 128 and sm_num >= 100) else ("deferred_rollback_le128_default" if gdn_dv <= 128 else "deferred_rollback_gt128"))
            rb = cfg[rb_k]
            rb_th = gdn_th if rb.get("use_gdn_th") else int(rb["threads"])
            rb_regs = int(rb["max_regs"])
            rb_ctas = int(rb["min_ctas"])
            out_rb = [{"name": f"gdn_rb_{rb_th}t", "threads": rb_th, "max_regs": rb_regs, "min_ctas": rb_ctas, "quant_mode": q_mode, "dk_group": int(rb["dk_group"]), "slots_per_thr": int(rb["slots_per_thr"]), "static_smem_bytes": 0, "barriers": 0}]
            if rb_regs <= 168:
                out_rb.append({"name": f"gdn_rb_{rb_th}t_wide", "threads": rb_th, "max_regs": min(240, rb_regs + 64), "min_ctas": max(1, rb_ctas - 1), "quant_mode": q_mode, "dk_group": int(rb["dk_group"]), "slots_per_thr": int(rb["slots_per_thr"]), "static_smem_bytes": 0, "barriers": 0})
            return out_rb
        dd = cfg["delta_decode_default"]
        out_dd = [{"name": f"gdn_dec_{gdn_th}t", "threads": gdn_th, "max_regs": int(dd["max_regs"]), "min_ctas": int(dd["min_ctas"]), "quant_mode": q_mode, "static_smem_bytes": int(dd["static_smem_bytes"]), "barriers": int(dd["barriers"])}]
        for ex_dd in cfg.get("delta_decode_extras", ()):
            if int(ex_dd["threads"]) != gdn_th:
                out_dd.append({**dict(ex_dd), "quant_mode": q_mode})
        return out_dd
    if op_norm == "moe_gemm":
        q_mode = _QUANT_MODE_MAP["moe_gemm"][q_norm or "resident_grouped"]
        key = str(q_norm) if q_norm in ("router_plan_last_cta", "moe_vram_ring_stream", "bucket_slots", "gather_basis_quant", "scatter_weighted") else ("resident_grouped_sm80" if (q_norm == "resident_grouped" and sm_num >= 80) else "default")
        return _presets("moe_gemm", key, quant_mode=q_mode)
    if op_norm == "train_bwd":
        q_mode = _QUANT_MODE_MAP["train_bwd"][q_norm or "ozaki2_crt_gemm"]
        key = str(q_norm) if str(q_norm) in _NI_CFG["train_bwd"] else "default"
        return _presets("train_bwd", key, quant_mode=q_mode)
    if op_norm == "train_opt":
        q_mode = _QUANT_MODE_MAP["train_opt"][q_norm or "adamw_fused"]
        return _presets("train_opt", "grad_norm_clip" if q_norm == "grad_norm_clip" else "default", quant_mode=q_mode)
    if op_norm == "sublayer_l2":
        q_mode = _QUANT_MODE_MAP["sublayer_l2"][q_norm or "cuda_graph_while"]
        key = str(q_norm) if str(q_norm) in _NI_CFG["sublayer_l2"] else "default"
        extra: dict[str, Any] = {"quant_mode": q_mode}
        if q_norm == "down_resadd_norm":
            extra["io_dtype"] = io_norm
        return _presets("sublayer_l2", key, **extra)
    if op_norm == "embed":
        cfg = _NI_CFG["embed"]
        q_mode = _QUANT_MODE_MAP["embed"][q_norm or "embed_quant_lookup"]
        if q_norm == "engram_lookup_gate":
            return _presets("embed", "engram_lookup_gate", quant_mode=q_mode, io_dtype="fp32")
        th_e = threads if threads is not None else int(cfg["default_threads"])
        out = [{"name": f"embed_{th_e}t", "threads": th_e, "max_regs": int(cfg["max_regs"]), "min_ctas": int(cfg["ctas_le128" if th_e <= 128 else "ctas_gt128"]), "quant_mode": q_mode, "static_smem_bytes": 0, "barriers": 0, "io_dtype": io_norm}]
        if threads is None:
            out.append({**dict(cfg["extra_default"]), "quant_mode": q_mode, "io_dtype": io_norm})
        return out
    if op_norm == "sample":
        cfg = _NI_CFG["sample"]
        q_mode = _QUANT_MODE_MAP["sample"][q_norm or "sample_topkp_minp"]
        if q_norm == "diffusion_unmask_step":
            return _presets("sample", "diffusion_unmask_step", quant_mode=q_mode)
        th_s = threads if threads is not None else int(cfg["default_threads"])
        out_s = [{"name": f"sample_{th_s}t", "threads": th_s, "max_regs": int(cfg["max_regs"]), "min_ctas": int(cfg["ctas_ge256" if th_s >= 256 else "ctas_lt256"]), "quant_mode": q_mode, "static_smem_bytes": (int(cfg["smem_per_warp_words"]) * (th_s // 32) + int(cfg["smem_fixed_words"])) * 4, "barriers": int(cfg["barriers"])}]
        if threads is None:
            for ex_s in cfg.get("extra_default", ()):
                ex_th = int(ex_s["threads"])
                out_s.append({"name": str(ex_s["name"]), "threads": ex_th, "max_regs": int(ex_s["max_regs"]), "min_ctas": int(ex_s["min_ctas"]), "quant_mode": q_mode, "static_smem_bytes": (int(cfg["smem_per_warp_words"]) * (ex_th // 32) + int(cfg["smem_fixed_words"])) * 4, "barriers": int(cfg["barriers"])})
        return out_s
    if op_norm == "spec_ctrl":
        return _presets("spec_ctrl", "default", quant_mode=_QUANT_MODE_MAP["spec_ctrl"][q_norm or "spec_accept_reject"])
    if op_norm == "vision":
        cfg = _NI_CFG["vision"]
        q_mode = _QUANT_MODE_MAP["vision"][q_norm or "patch_embed_conv"]
        th_v = threads if threads is not None else int(cfg["default_threads"])
        sp = cfg["patch_embed_conv" if q_norm == "patch_embed_conv" else "default"]
        out_v = [{"name": f"vision_{th_v}t", "threads": th_v, "max_regs": int(sp["max_regs"]), "min_ctas": int(sp["ctas_le128" if th_v <= 128 else "ctas_gt128"]), "quant_mode": q_mode, "static_smem_bytes": int(sp["static_smem_bytes"]), "barriers": int(sp["barriers"])}]
        if threads is None:
            ex_k = "extra_patch_embed" if q_norm == "patch_embed_conv" else "extra_default"
            if ex_k in cfg:
                out_v.append({**dict(cfg[ex_k]), "quant_mode": q_mode})
        return out_v
    if op_norm == "collective":
        cfg = _NI_CFG["collective"]
        q_mode = _QUANT_MODE_MAP["collective"][q_norm or "allreduce_1shot_2shot"]
        th_c = threads if threads is not None else int(cfg["default_threads"])
        sp = cfg["allreduce_1shot_2shot" if q_norm == "allreduce_1shot_2shot" else "default"]
        out_c = [{"name": f"coll_{th_c}t", "threads": th_c, "max_regs": int(cfg["max_regs"]), "min_ctas": int(cfg["ctas_le128" if th_c <= 128 else "ctas_gt128"]), "quant_mode": q_mode, "static_smem_bytes": int(sp["static_smem_bytes"]), "barriers": int(sp["barriers"])}]
        if threads is None and "extra_default" in cfg:
            out_c.append({**dict(cfg["extra_default"]), "quant_mode": q_mode, "static_smem_bytes": int(sp["static_smem_bytes"]), "barriers": int(sp["barriers"])})
        return out_c
    if op_norm == "norm_quant":
        return _build_norm_quant(q_norm, e_norm, k_dim, head_dim, pack_norm, ptok_norm, threads)
    if op_norm == "attn_decode":
        return _build_attn_decode(q_norm, sm_num, head_dim, ptok_norm, pack_norm, scale_norm, exp_norm, io_norm, page_geo, threads)
    if op_norm == "moe_route":
        m_mode = _MOE_MODE_MAP[e_norm or "topk_softmax"]
        tk_v = top_k if top_k is not None else 2
        if e_norm == "route_dedup_ballot":
            return _presets("moe_route", "route_dedup_ballot", top_k=tk_v, moe_mode=m_mode)
        if threads is not None:
            return _presets("moe_route", "user", threads=threads, top_k=tk_v, moe_mode=m_mode)
        return _presets("moe_route", "default", top_k=tk_v, moe_mode=m_mode)
    if op_norm == "lm_head_screen":
        q_mode = _QUANT_MODE_MAP["lm_head_screen"][q_norm or "q8_cert"]
        raw = _presets("lm_head_screen", "user", threads=threads, quant_mode=q_mode) if threads is not None else _presets("lm_head_screen", "default", quant_mode=q_mode)
        for t in raw:
            t["static_smem_bytes"] = (2 * (t["threads"] // 32) * 4) if q_norm == "q8_cert" else 0
            t["barriers"] = 1 if q_norm == "q8_cert" else 0
            t["require_evict_first"], t["forbid_evict_first"] = (sm_num >= 80), False
        return raw
    if op_norm == "trellis_dp":
        cfg = _NI_CFG["trellis_dp"]
        dp_mode = _TRELLIS_DP_MODE_MAP[e_norm or "prmt_fp32"]
        st_n = states if states is not None else int(cfg["default_states"])
        steps_n = steps if steps is not None else int(cfg["default_steps"])
        base_th = threads if threads is not None else max(64, st_n)
        smem = (2 * st_n + steps_n * st_n) * 4
        return [
            {"name": f"trellis_dp_s{st_n}_t{base_th}{p['suffix']}", "threads": base_th, "states": st_n, "branch": int(cfg["branch"]), "branch_bits": int(cfg["branch_bits"]), "steps": steps_n, "max_regs": int(p["max_regs"]), "min_ctas": int(p["ctas_le128" if base_th <= 128 else "ctas_gt128"]), "dp_mode": dp_mode, "static_smem_bytes": smem, "barriers": int(cfg["barriers"]), "sm_num": sm_num}
            for p in cfg["presets"]
        ]
    return []
