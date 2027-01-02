"""Config-driven IMMA / IMMA_S4 candidate template builder (presets from `config/candidates.toml`)."""
from __future__ import annotations

from typing import Any

from ..config_loader import load_candidates_cfg
from .constants import (
    _MAX_STATIC_SMEM_BYTES,
    _QUANT_MODE_MAP,
    _SWAPAB_SPEC,
    EXL3_FITQ2_VDICT_QUANTS,
    EXL3_QUANTS,
    GGUF_BLOCK_BYTES,
    GGUF_BLOCK_ELEMS,
    GGUF_QUANTS,
    IMMA_S4_SPECS,
    IMMA_SWAPAB_ONLY_QUANTS,
    MODERN_IMMA_QUANTS,
    PARETO_R9_QUANTS,
    PLANAR_IMMA_QUANTS,
)
from .helpers import closed_form_swizzle

_IMMA_CFG = load_candidates_cfg()["imma"]


def _copy_presets(key: str, **extra: Any) -> list[dict[str, Any]]:
    return [{**dict(row), **extra} for row in _IMMA_CFG[key]]


def _modern_smem_bytes(kind: str, bm_v: int) -> int:
    if kind == "row36":
        return bm_v * 36 * 4
    if kind == "fp8_sum20":
        return (bm_v + 64) * 20 * 4
    if kind == "nvfp4_qmma":
        return 2 * (bm_v * 4 * 16 + (64 + 8 * (64 + 12)) * 4) + 2 * 1024 * 4
    if kind == "fixed_512":
        return 8 * 16 * 4
    return bm_v * 20 * 4


def _build_imma_s4(
    q_norm: str | None,
    sm_num: int,
    oe_norm: str | None,
    io_norm: str,
    part_norm: str,
    split_k_mode: str,
    m_dim: int | None,
    group_m: int | None,
    anti_licm: bool,
    max_regs: int | None,
    min_ctas: int | None,
    include_regime_basis: bool,
) -> list[dict[str, Any]]:
    q_mode = _QUANT_MODE_MAP["imma_s4"][q_norm or "w4a4"]
    if sm_num == 75:
        return _copy_presets("imma_s4_sm75", quant_mode=q_mode)

    d = _IMMA_CFG["imma_s4_defaults"]
    bm_s, wm_s, wn_s, x_row_u4, w_u4, aux_w, max_stg, _note = IMMA_S4_SPECS[q_norm or "w4a4"]
    gm_eff = group_m if group_m is not None else int(d["default_group_m"])
    aux_b = (aux_w if aux_w > 0 else 1) * 4
    needs_staged_epi = (oe_norm != "plain") or (io_norm != "fp32") or (part_norm != "fp32")
    epi_b = (16 * 128 if needs_staged_epi else 1) * 4
    bn_d, bk_d, th_d, mr_d, mc_d = int(d["bn"]), int(d["bk"]), int(d["threads"]), int(d["max_regs"]), int(d["min_ctas"])

    def _s4_cand(name: str, bm_v: int, bn_v: int, stg: int, wm_v: int, wn_v: int, mr_v: int, mc_v: int, *, oe_v: str, io_v: str) -> dict[str, Any] | None:
        smem_b = stg * (bm_v * x_row_u4 + w_u4) * 16 + aux_b + epi_b
        if smem_b > _MAX_STATIC_SMEM_BYTES:
            return None
        return {
            "name": name, "engine": "imma_s4", "out_epilogue": oe_v, "io_dtype": io_v,
            "anti_licm": bool(anti_licm), "group_m": gm_eff,
            "bm": bm_v, "bn": bn_v, "bk": bk_d, "stages": stg,
            "warps_m": wm_v, "warps_n": wn_v, "threads": th_d,
            "max_regs": mr_v, "min_ctas": mc_v, "quant_mode": q_mode, "static_smem_bytes": smem_b,
        }

    oe_eff = oe_norm or "plain"
    cands: list[dict[str, Any]] = []
    for stg in ((3, 2) if max_stg >= 3 else (2,)):
        c = _s4_cand(f"imma_s4_{bm_s}x{bn_d}x{bk_d}_s{stg}_{th_d}t", bm_s, bn_d, stg, wm_s, wn_s, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm)
        if c:
            cands.append(c)

    if include_regime_basis:
        if q_norm == "w4a4_keeper":
            w_bm, w_wm, w_wn = int(d["wide_keeper_bm"]), int(d["wide_keeper_wm"]), int(d["wide_keeper_wn"])
        else:
            w_bm, w_wm, w_wn = bm_s, wm_s, wn_s
        c_wide = _s4_cand(
            f"imma_s4_{w_bm}x{bn_d}x{bk_d}_s2_{th_d}t_wide", w_bm, bn_d, 2, w_wm, w_wn,
            int(d["wide_max_regs"]), int(d["wide_min_ctas"]), oe_v=oe_eff, io_v=io_norm,
        )
        if c_wide:
            cands.append(c_wide)
        if max_stg < 3:
            c_s3 = _s4_cand(f"imma_s4_{bm_s}x{bn_d}x{bk_d}_s3_{th_d}t", bm_s, bn_d, 3, wm_s, wn_s, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm)
            if c_s3:
                cands.append(c_s3)
        if needs_staged_epi and oe_eff != "plain" and q_norm in d["mid_quants"]:
            m_bm = int(d["mid_bm"])
            c_mid = _s4_cand(f"imma_s4_{m_bm}x{bn_d}x{bk_d}_s2_{th_d}t", m_bm, bn_d, 2, int(d["mid_wm"]), int(d["mid_wn"]), mr_d, mc_d, oe_v=oe_eff, io_v=io_norm)
            if c_mid:
                cands.append(c_mid)

    tight_req = (max_regs is not None and max_regs <= int(d["compact_tight_regs"])) or (min_ctas is not None and min_ctas >= int(d["compact_tight_ctas"]))
    want_compact = (m_dim is not None and m_dim <= 64) or split_k_mode != "off" or tight_req
    if (want_compact or include_regime_basis) and oe_eff == "plain" and io_norm == "fp32" and q_norm in d["compact_quants"]:
        s4_reg = int(d["compact_tight_regs"]) if tight_req else mr_d
        s4_mc = int(d["compact_tight_ctas"]) if s4_reg == int(d["compact_tight_regs"]) else mc_d
        c_bn = int(d["compact_bn"])
        c_cmp = _s4_cand(
            f"imma_s4_{bm_s}x{c_bn}x{bk_d}_s2_{th_d}t" + (f"_{s4_reg}r" if s4_reg == int(d["compact_tight_regs"]) else ""),
            bm_s, c_bn, 2, int(d["compact_wm"]), int(d["compact_wn"]), s4_reg, s4_mc, oe_v="plain", io_v="fp32",
        )
        if c_cmp:
            cands.insert(0, c_cmp) if want_compact else cands.append(c_cmp)

    sw_shift, sw_mask = closed_form_swizzle(128 if x_row_u4 == 8 else 64)
    for t in cands:
        t["swizzle_shift"], t["swizzle_mask"] = sw_shift, sw_mask
        t["barriers"] = 3 if needs_staged_epi else 2
        t["forbid_evict_first"], t["require_evict_first"] = True, False
    return cands


def _build_planar_imma(
    q_norm: str, q_mode: int, sm_num: int, m_dim: int | None, group_m: int | None, split_k_mode: str,
) -> list[dict[str, Any]]:
    if split_k_mode == "streamk":
        raise ValueError(f"`--split-k streamk` is not supported on planar `imma/{q_norm}`.")
    gm_raw = group_m if group_m is not None else 1
    gm_p = 1 if gm_raw <= 1 else (1 << (gm_raw.bit_length() - 1))
    pd = _IMMA_CFG["planar_defaults"]
    base_common = {
        "engine": "planar_imma", "out_epilogue": "plain", "io_dtype": "fp32", "anti_licm": False,
        "bk": int(pd["bk"]), "stages": int(pd["stages"]), "quant_mode": q_mode,
        "swizzle_shift": int(pd["swizzle_shift"]), "swizzle_mask": int(pd["swizzle_mask"]),
        "barriers": int(pd["barriers"]), "forbid_evict_first": True, "require_evict_first": False,
    }
    if q_norm == "sp_2to4_s8":
        sp_cfg = _IMMA_CFG["planar_sp_2to4_s8"]
        gm_alt = 8 if gm_p != 8 else 1
        wb = int(sp_cfg["w_row_bytes"])
        rows = []
        for p in sp_cfg["presets"]:
            use_alt = bool(p.get("use_alt_gm"))
            nm = f"planar_sp_128x128_2x4_s2_g{gm_alt}" if use_alt else str(p["name"])
            gm_v = gm_alt if use_alt else gm_p
            rows.append({
                **base_common, "name": nm, "group_m": gm_v,
                "bm": int(p["bm"]), "bn": int(p["bn"]), "warps_m": int(p["warps_m"]), "warps_n": int(p["warps_n"]),
                "threads": int(p["threads"]), "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]),
                "static_smem_bytes": 2 * (int(p["bm"]) * 64 + int(p["bn"]) * wb),
            })
        if split_k_mode != "off":
            return [rows[3], rows[2], rows[0]]
        if m_dim is not None and m_dim <= 64:
            return [rows[2], rows[3], rows[0]]
        return rows
    if q_norm == "mxfp6_e2m3_planar":
        mx_cfg = _IMMA_CFG["planar_mxfp6_e2m3"]
        wb = int(mx_cfg["w_row_bytes"])
        return [
            {
                **base_common, "name": str(p["name"]), "group_m": gm_p,
                "lut_mode": int(p["lut_mode"]), "unroll_sb": (sm_num != 80),
                "bm": int(p["bm"]), "bn": int(p["bn"]), "warps_m": int(p["warps_m"]), "warps_n": int(p["warps_n"]),
                "threads": int(p["threads"]), "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]),
                "static_smem_bytes": 2 * (int(p["bm"]) * 64 + int(p["bn"]) * wb) + (int(mx_cfg["lut2_extra_bytes"]) if int(p["lut_mode"]) == 2 else int(mx_cfg["lut0_extra_bytes"])),
            }
            for p in mx_cfg["presets"]
        ]
    sim_cfg = _IMMA_CFG["planar_simple"][q_norm]
    wb = int(sim_cfg["w_row_bytes"])
    return [
        {
            **base_common, "name": str(p["name"]), "group_m": gm_p,
            "bm": int(p["bm"]), "bn": int(p["bn"]), "warps_m": int(p["warps_m"]), "warps_n": int(p["warps_n"]),
            "threads": int(p["threads"]), "max_regs": int(p["max_regs"]), "min_ctas": int(p["min_ctas"]),
            "static_smem_bytes": 2 * (int(p["bm"]) * 64 + int(p["bn"]) * wb),
        }
        for p in sim_cfg["presets"]
    ]


def _build_modern_or_gguf_imma(
    q_norm: str, q_mode: int, oe_norm: str | None, io_norm: str,
    m_dim: int | None, split_k_mode: str, max_regs: int | None, min_ctas: int | None, include_regime_basis: bool,
) -> list[dict[str, Any]]:
    if q_norm in MODERN_IMMA_QUANTS:
        sp = _IMMA_CFG["modern_specs"][q_norm]
        eng, tiled = str(sp["engine"]), bool(sp["tiled"])
        bm_v, bn_v, bk_v = int(sp["bm"]), int(sp["bn"]), int(sp["bk"])
        wm_v, wn_v, th_v, bar_v = int(sp["warps_m"]), int(sp["warps_n"]), int(sp["threads"]), int(sp["barriers"])
        sw_s, sw_m = int(sp["swizzle_shift"]), int(sp["swizzle_mask"])
        smem_v = _modern_smem_bytes(str(sp["smem_kind"]), bm_v)
        io_eff = io_norm if q_norm in ("nvfp4_k16", "fp8_e4m3_b128") else "fp32"
        is_modern_i8 = q_norm in ("nvfp4_k16", "fp8_e4m3_b128") and io_eff == "i8_ue8m7"
        smem_extra = 256 if is_modern_i8 else 0
        rc_seq = [128] if is_modern_i8 else sp["rc_list"]
        out = [
            {
                "name": f"{eng}_{bm_v}x{bn_v}x{bk_v}_{th_v}t_{rc}r" if tiled else f"{eng}_{th_v}t_{rc}r",
                "engine": eng, "out_epilogue": "plain", "io_dtype": io_eff,
                "bm": bm_v, "bn": bn_v, "bk": bk_v, "stages": 1,
                "warps_m": wm_v, "warps_n": wn_v, "threads": th_v,
                "max_regs": int(rc), "min_ctas": (4 if (tiled and int(rc) == 64) else (3 if int(rc) == 80 else 2)),
                "quant_mode": q_mode, "swizzle_shift": sw_s, "swizzle_mask": sw_m,
                "static_smem_bytes": smem_v + smem_extra, "barriers": bar_v, "forbid_evict_first": True, "require_evict_first": False,
            }
            for rc in rc_seq
        ]
        if include_regime_basis and tiled and int(sp["regime_alt_bm"]) > 0:
            alt_bm = int(sp["regime_alt_bm"])
            alt_rc = 128 if is_modern_i8 else int(sp["regime_alt_rc"])
            out.append({
                "name": f"{eng}_{alt_bm}x{bn_v}x{bk_v}_{th_v}t_{alt_rc}r",
                "engine": eng, "out_epilogue": "plain", "io_dtype": io_eff,
                "bm": alt_bm, "bn": bn_v, "bk": bk_v, "stages": 1,
                "warps_m": wm_v, "warps_n": wn_v, "threads": th_v,
                "max_regs": alt_rc, "min_ctas": (3 if alt_rc == 80 else 2), "quant_mode": q_mode,
                "swizzle_shift": sw_s, "swizzle_mask": sw_m,
                "static_smem_bytes": _modern_smem_bytes(str(sp["smem_kind"]), alt_bm) + smem_extra, "barriers": bar_v,
                "forbid_evict_first": True, "require_evict_first": False,
            })
            if bool(sp["regime_add_128"]):
                out.append({
                    "name": f"{eng}_128x{bn_v}x{bk_v}_{th_v}t_128r",
                    "engine": eng, "out_epilogue": "plain", "io_dtype": io_eff,
                    "bm": 128, "bn": bn_v, "bk": bk_v, "stages": 1,
                    "warps_m": wm_v, "warps_n": wn_v, "threads": th_v,
                    "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
                    "swizzle_shift": 0, "swizzle_mask": 0,
                    "static_smem_bytes": _modern_smem_bytes(str(sp["smem_kind"]), 128) + smem_extra, "barriers": bar_v,
                    "forbid_evict_first": True, "require_evict_first": False,
                })
        return out

    gd = _IMMA_CFG["gguf_defaults"]
    eng, bk_v, th_v, stg_v, bar_v = str(gd["engine"]), int(gd["bk"]), int(gd["threads"]), int(gd["stages"]), int(gd["barriers"])
    sw_s, sw_m = int(gd["swizzle_shift"]), int(gd["swizzle_mask"])
    gguf_staged = (oe_norm != "plain") or (io_norm != "fp32")
    bm_v = 32 if gguf_staged else 64
    bn_v = 128 if (gguf_staged or q_norm == "q3_k") else 64
    wm_v, wn_v = (1, 8) if gguf_staged else (2, 4)

    def _gguf_w_smem(cur_bm: int, cur_bn: int, cur_wm: int) -> int:
        if q_norm == "q4_k":
            return cur_bn * 36 * 4
        if q_norm == "tq2_0":
            return (cur_bn * 16 + 128) * 4
        if q_norm == "q3_k":
            return (2 * cur_bn * 28 + 2 * 8 * (cur_bm // cur_wm)) * 4
        if q_norm in gd["direct_stager_quants"]:
            kb_e, kb_b = int(GGUF_BLOCK_ELEMS[q_norm]), int(GGUF_BLOCK_BYTES[q_norm])
            st_b = kb_b * (64 // kb_e if kb_e < 64 else 1)
            st_w = ((st_b + 3) // 4 + 3) // 4 * 4
            if (st_w // 4) % 2 == 0:
                st_w += 4
            return cur_bn * st_w * 4
        return (cur_bn * 8 + 128) * 4

    smem_v = 2 * bm_v * 64 + (16 * 128 * 4 if gguf_staged else 4) + _gguf_w_smem(bm_v, bn_v, wm_v)
    rc_list = gd["q3_k_rc_list"] if q_norm == "q3_k" else gd["default_rc_list"]
    out = [
        {
            "name": f"{eng}_{bm_v}x{bn_v}x{bk_v}_{th_v}t_{int(rc)}r",
            "engine": eng, "out_epilogue": oe_norm, "io_dtype": io_norm,
            "bm": bm_v, "bn": bn_v, "bk": bk_v, "stages": stg_v,
            "warps_m": wm_v, "warps_n": wn_v, "threads": th_v,
            "max_regs": int(rc), "min_ctas": (3 if int(rc) == 80 else 2), "quant_mode": q_mode,
            "swizzle_shift": sw_s, "swizzle_mask": sw_m,
            "static_smem_bytes": smem_v, "barriers": bar_v, "forbid_evict_first": True, "require_evict_first": False,
        }
        for rc in rc_list
    ]
    if include_regime_basis and q_norm in gd["wide_regime_quants"] and not gguf_staged:
        out.append({
            "name": f"{eng}_64x128x{bk_v}_{th_v}t_128r",
            "engine": eng, "out_epilogue": oe_norm, "io_dtype": io_norm,
            "bm": 64, "bn": 128, "bk": bk_v, "stages": stg_v,
            "warps_m": 2, "warps_n": 4, "threads": th_v,
            "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
            "swizzle_shift": sw_s, "swizzle_mask": sw_m,
            "static_smem_bytes": 2 * 64 * 64 + 4 + _gguf_w_smem(64, 128, 2), "barriers": bar_v,
            "forbid_evict_first": True, "require_evict_first": False,
        })
    if include_regime_basis and gguf_staged:
        alt_bm, alt_bn, alt_wm, alt_wn = 64, 128, 2, 4
        alt_smem = 2 * alt_bm * 64 + 16 * 128 * 4 + _gguf_w_smem(alt_bm, alt_bn, alt_wm)
        if alt_smem > _MAX_STATIC_SMEM_BYTES:
            alt_bm, alt_bn, alt_wm, alt_wn = 64, 64, 2, 4
            alt_smem = 2 * alt_bm * 64 + 16 * 128 * 4 + _gguf_w_smem(alt_bm, alt_bn, alt_wm)
        if alt_smem <= _MAX_STATIC_SMEM_BYTES:
            out.append({
                "name": f"{eng}_{alt_bm}x{alt_bn}x{bk_v}_{th_v}t_128r",
                "engine": eng, "out_epilogue": oe_norm, "io_dtype": io_norm,
                "bm": alt_bm, "bn": alt_bn, "bk": bk_v, "stages": stg_v,
                "warps_m": alt_wm, "warps_n": alt_wn, "threads": th_v,
                "max_regs": 128, "min_ctas": 2, "quant_mode": q_mode,
                "swizzle_shift": sw_s, "swizzle_mask": sw_m,
                "static_smem_bytes": alt_smem, "barriers": bar_v,
                "forbid_evict_first": True, "require_evict_first": False,
            })
    if q_norm == "q3_k" and not gguf_staged:
        tight_q3 = (max_regs is not None and max_regs <= int(gd["compact_q3_tight_rc"])) or (min_ctas is not None and min_ctas >= 3)
        prefer_q3 = split_k_mode != "off" or (m_dim is not None and m_dim <= 64) or tight_q3
        if prefer_q3 or include_regime_basis:
            c_bm, c_bn = int(gd["compact_q3_bm"]), int(gd["compact_q3_bn"])
            q3_rc = int(gd["compact_q3_tight_rc"]) if tight_q3 else int(gd["compact_q3_default_rc"])
            q3_c = {
                "name": f"{eng}_{c_bm}x{c_bn}x{bk_v}_{th_v}t_{q3_rc}r",
                "engine": eng, "out_epilogue": oe_norm, "io_dtype": io_norm,
                "bm": c_bm, "bn": c_bn, "bk": bk_v, "stages": stg_v,
                "warps_m": 2, "warps_n": 4, "threads": th_v,
                "max_regs": q3_rc, "min_ctas": (3 if q3_rc == 80 else 2), "quant_mode": q_mode,
                "swizzle_shift": sw_s, "swizzle_mask": sw_m,
                "static_smem_bytes": 2 * c_bm * 64 + 4 + _gguf_w_smem(c_bm, c_bn, 2), "barriers": bar_v,
                "forbid_evict_first": True, "require_evict_first": False,
            }
            out.insert(0, q3_c) if prefer_q3 else out.append(q3_c)
    return out


def _build_pareto_r9_imma(q_norm: str, q_mode: int, include_regime_basis: bool = False) -> list[dict[str, Any]]:
    if q_norm in ("int6_g128_peel", "int7_g128_peel"):
        key = "int67_peel"
    elif q_norm.startswith("w8_w4_ksplit"):
        key = "w8_w4_ksplit"
    elif q_norm == "leech24_g24_2b":
        key = "leech24"
    elif q_norm.startswith(("e8_nestquant_", "exl3_half_")):
        key = "e8_exl3"
    elif q_norm.startswith(("aqlm_", "vptq_")):
        key = "aqlm_vptq"
    elif q_norm in ("iq1_kt", "iq2_kt", "iq3_kt", "iq4_kt", "iq3_nt", "iq4_nt", "formau1"):
        key = "ik_trellis"
    else:
        key = "qtip_trellis"
    row = dict(_IMMA_CFG["pareto_r9"][key])
    row["name"] = f"pareto_r9_{q_norm}_{row['bm']}x{row['bn']}x{row['bk']}_{row['threads']}t"
    row["quant_mode"] = q_mode
    out = [row]
    alt_tbl = _IMMA_CFG.get("pareto_r9_regime_alt") or {}
    if include_regime_basis and key in alt_tbl:
        alt = dict(alt_tbl[key])
        alt["name"] = f"pareto_r9_{q_norm}_{alt['bm']}x{alt['bn']}x{alt['bk']}_{alt['threads']}t_{alt['max_regs']}r"
        alt["quant_mode"] = q_mode
        out.append(alt)
    return out


def build_imma_templates(
    ctx: dict[str, Any],
    *,
    m_dim: int | None,
    n_dim: int | None,
    k_dim: int | None,
    group_m: int | None,
    anti_licm: bool,
    d_m_ptr: bool,
    max_regs: int | None,
    min_ctas: int | None,
    include_regime_basis: bool = False,
) -> list[dict[str, Any]]:
    op_norm, sm_norm, sm_num = ctx["op_norm"], ctx["sm_norm"], ctx["sm_num"]
    q_norm, oe_norm, io_norm = ctx["q_norm"], ctx["oe_norm"], ctx["io_norm"]
    part_norm, split_k_mode = ctx.get("part_norm", "fp32"), ctx["split_k_mode"]

    if op_norm == "imma_s4":
        return _build_imma_s4(q_norm, sm_num, oe_norm, io_norm, part_norm, split_k_mode, m_dim, group_m, anti_licm, max_regs, min_ctas, include_regime_basis)

    q_mode = _QUANT_MODE_MAP["imma"][q_norm or "int8"]
    if q_norm == "dp4a_tiled_gemm":
        return _copy_presets("dp4a_tiled_gemm", quant_mode=q_mode)
    if q_norm in PLANAR_IMMA_QUANTS:
        return _build_planar_imma(q_norm, q_mode, sm_num, m_dim, group_m, split_k_mode)
    if q_norm in PARETO_R9_QUANTS:
        return _build_pareto_r9_imma(str(q_norm), q_mode, include_regime_basis=include_regime_basis)
    if q_norm in MODERN_IMMA_QUANTS or q_norm in GGUF_QUANTS:
        if (split_k_mode != "off" or d_m_ptr) and q_norm not in GGUF_QUANTS:
            raise ValueError(f"`--split-k` / `--d-m-ptr` on `imma` require `sm_80+` with a SwapAB quant (`int8` or {', '.join(IMMA_SWAPAB_ONLY_QUANTS)}); got `{q_norm}` on `{sm_norm}`.")
        if part_norm != "fp32":
            raise ValueError(f"`--part-dtype {part_norm}` requires `sm_80+` SwapAB (`int8`, `IMMA_SWAPAB_ONLY_QUANTS`, or `EXL3_FITQ2_VDICT_QUANTS`; got `{q_norm}` on `{sm_norm}`).")
        if split_k_mode == "streamk":
            raise ValueError(f"`--split-k streamk` currently requires `sm_80+` SwapAB (`int8` or `IMMA_SWAPAB_ONLY_QUANTS` / `EXL3_FITQ2_VDICT_QUANTS`) with `--out-epilogue plain --io-dtype fp32` (got `{q_norm}`, `{oe_norm}`, `{io_norm}` on `{sm_norm}`).")
        return _build_modern_or_gguf_imma(q_norm, q_mode, oe_norm, io_norm, m_dim, split_k_mode, max_regs, min_ctas, include_regime_basis)

    use_swapab = sm_num >= 80 and (
        (q_norm in IMMA_SWAPAB_ONLY_QUANTS)
        or (q_norm in EXL3_FITQ2_VDICT_QUANTS)
        or (
            q_norm in ("q4_0", "q8_0p")
            and oe_norm == "plain"
        )
        or (
            q_norm == "int8"
            and (oe_norm != "plain" or io_norm != "fp32" or anti_licm or group_m is not None or split_k_mode != "off" or d_m_ptr or (m_dim is not None and m_dim >= 512 and n_dim is not None and n_dim >= 512))
        )
    )
    if (split_k_mode != "off" or d_m_ptr) and not use_swapab:
        raise ValueError(f"`--split-k` / `--d-m-ptr` on `imma` require `sm_80+` with a SwapAB quant (`int8` or {', '.join(IMMA_SWAPAB_ONLY_QUANTS)}); got `{q_norm}` on `{sm_norm}`.")
    if part_norm != "fp32" and (not use_swapab or q_norm not in _SWAPAB_SPEC):
        raise ValueError(f"`--part-dtype {part_norm}` requires `sm_80+` SwapAB (`int8`, `IMMA_SWAPAB_ONLY_QUANTS`, or `EXL3_FITQ2_VDICT_QUANTS`; got `{q_norm}` on `{sm_norm}`).")
    if split_k_mode == "streamk" and (not use_swapab or q_norm not in _SWAPAB_SPEC or (oe_norm or "plain") != "plain" or io_norm != "fp32"):
        raise ValueError(f"`--split-k streamk` currently requires `sm_80+` SwapAB (`int8` or `IMMA_SWAPAB_ONLY_QUANTS` / `EXL3_FITQ2_VDICT_QUANTS`) with `--out-epilogue plain --io-dtype fp32` (got `{q_norm}`, `{oe_norm}`, `{io_norm}` on `{sm_norm}`).")

    if use_swapab:
        sd = _IMMA_CFG["swapab_defaults"]
        bm_s, wm_s, wn_s, w_u4, aux_w = _SWAPAB_SPEC[q_norm or "int8"]
        gm_eff = group_m if group_m is not None else int(sd["default_group_m"])
        aux_b = aux_w * 4
        needs_staged_epi = (oe_norm != "plain") or (io_norm != "fp32") or (part_norm != "fp32")
        epi_b = (16 * 128 if needs_staged_epi else 0) * 4
        bn_d, bk_d, th_d, mr_d, mc_d = int(sd["bn"]), int(sd["bk"]), int(sd["threads"]), int(sd["max_regs"]), int(sd["min_ctas"])
        oe_eff = oe_norm or "plain"

        def _sw_cand(name: str, bm_v: int, bn_v: int, stg: int, wm_v: int, wn_v: int, mr_v: int, mc_v: int, *, oe_v: str, io_v: str, th_v: int = th_d, w_u4_v: int = w_u4) -> dict[str, Any] | None:
            x_b = stg * bm_v * 64
            extra_epi_b = 0 if (epi_b == 0 or x_b >= epi_b) else epi_b
            smem_b = stg * (bm_v * 4 + w_u4_v) * 16 + aux_b + extra_epi_b
            if smem_b > _MAX_STATIC_SMEM_BYTES:
                return None
            return {
                "name": name, "engine": "swapab", "out_epilogue": oe_v, "io_dtype": io_v,
                "anti_licm": bool(anti_licm), "group_m": gm_eff,
                "bm": bm_v, "bn": bn_v, "bk": bk_d, "stages": stg,
                "warps_m": wm_v, "warps_n": wn_v, "threads": th_v,
                "max_regs": mr_v, "min_ctas": mc_v, "quant_mode": q_mode, "static_smem_bytes": smem_b,
            }

        cands: list[dict[str, Any]] = []
        if q_norm in EXL3_QUANTS and oe_eff == "plain" and io_norm == "fp32" and part_norm == "fp32" and split_k_mode == "off":
            c4 = _sw_cand(
                f"swapab_{bm_s}x64x{bk_d}_s2_128t",
                bm_s, 64, 2, 1, 4, mr_d, 4, oe_v=oe_eff, io_v=io_norm, th_v=128, w_u4_v=w_u4 // 2,
            )
            if c4:
                cands.append(c4)
        stg_seq = (2, 3) if q_norm in EXL3_QUANTS else sd["stages_order"]
        for stg in stg_seq:
            c = _sw_cand(f"swapab_{bm_s}x{bn_d}x{bk_d}_s{int(stg)}_{th_d}t", bm_s, bn_d, int(stg), wm_s, wn_s, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm)
            if c:
                cands.append(c)

        tight_sw = (max_regs is not None and max_regs <= int(sd["compact_tight_regs"])) or (min_ctas is not None and min_ctas >= int(sd["compact_tight_ctas"]))
        want_compact = (m_dim is not None and m_dim <= 64) or split_k_mode != "off" or tight_sw
        if (want_compact or include_regime_basis) and oe_eff == "plain" and (io_norm == "fp32" or (split_k_mode != "off" and part_norm == "fp32")) and part_norm == "fp32" and q_norm in sd["compact_quants"]:
            t_reg = int(sd["compact_tight_regs"]) if (tight_sw or split_k_mode != "off" or q_norm == "int4_g128") else mr_d
            t_mc = int(sd["compact_tight_ctas"]) if t_reg == int(sd["compact_tight_regs"]) else mc_d
            c_bn = int(sd["compact_bn"])
            for stg in ((2, 3) if want_compact else (3, 2)):
                c = _sw_cand(
                    f"swapab_{bm_s}x{c_bn}x{bk_d}_s{stg}_{th_d}t" + (f"_{t_reg}r" if t_reg == int(sd["compact_tight_regs"]) else ""),
                    bm_s, c_bn, stg, int(sd["compact_wm"]), int(sd["compact_wn"]), t_reg, t_mc, oe_v="plain", io_v=io_norm,
                )
                if c:
                    cands.insert(0, c) if want_compact else cands.append(c)

        if include_regime_basis and part_norm == "fp32":
            if q_norm == "fq5" and oe_eff == "plain" and io_norm == "fp32":
                wf = sd["wide_fq5"]
                c = _sw_cand(f"swapab_{bm_s}x{bn_d}x{bk_d}_s2_{th_d}t_wide", bm_s, bn_d, 2, wm_s, wn_s, int(wf["max_regs"]), int(wf["min_ctas"]), oe_v="plain", io_v="fp32")
                if c:
                    cands.append(c)
            elif q_norm in ("int4_g128", "q4_0", "q8_0p"):
                wl, wm = sd["wide_int4_large"], sd["wide_int4_mid"]
                for nm_w, bmv, wmv, wnv, mrv, mcv in (
                    (f"swapab_{int(wl['bm'])}x{int(wl['bn'])}x{bk_d}_s2_{th_d}t_wide", int(wl["bm"]), int(wl["warps_m"]), int(wl["warps_n"]), int(wl["max_regs"]), int(wl["min_ctas"])),
                    (f"swapab_{bm_s}x{bn_d}x{bk_d}_s2_{th_d}t_wide", bm_s, wm_s, wn_s, int(wm["max_regs"]), int(wm["min_ctas"])),
                ):
                    c = _sw_cand(nm_w, bmv, bn_d, 2, wmv, wnv, mrv, mcv, oe_v=oe_eff, io_v=io_norm)
                    if c:
                        cands.append(c)
            elif q_norm == "int8" and io_norm != "fp32":
                c = _sw_cand(
                    f"swapab_64x{bn_d}x{bk_d}_s2_{th_d}t",
                    64, bn_d, 2, 1, 8, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm,
                )
                if c:
                    cands.append(c)
            elif q_norm == "trellis_2b" and oe_eff == "plain" and io_norm == "fp32":
                wt = sd["wide_trellis_2b"]
                c = _sw_cand(f"swapab_{bm_s}x{bn_d}x{bk_d}_s2_{th_d}t_wide", bm_s, bn_d, 2, wm_s, wn_s, int(wt["max_regs"]), int(wt["min_ctas"]), oe_v="plain", io_v="fp32")
                if c:
                    cands.append(c)
            elif q_norm in EXL3_FITQ2_VDICT_QUANTS:
                if bm_s == 128:
                    for nm_w, bmv, wmv, wnv, mrv, mcv in (
                        (f"swapab_64x{bn_d}x{bk_d}_s2_{th_d}t", 64, 2, 4, mr_d, mc_d),
                        (f"swapab_{bm_s}x{bn_d}x{bk_d}_s2_{th_d}t_wide", bm_s, wm_s, wn_s, 255, 1),
                    ):
                        c = _sw_cand(nm_w, bmv, bn_d, 2, wmv, wnv, mrv, mcv, oe_v=oe_eff, io_v=io_norm)
                        if c:
                            cands.append(c)
                else:
                    c = _sw_cand(
                        f"swapab_32x{bn_d}x{bk_d}_s2_{th_d}t",
                        32, bn_d, 2, 1, 8, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm,
                    )
                    if c:
                        cands.append(c)
            else:
                alt_bm = 64 if bm_s == 128 else 128
                alt_wm = 1 if (alt_bm == 64 and bn_d == 128) else 2
                alt_wn = (th_d // 32) // alt_wm
                c = _sw_cand(
                    f"swapab_{alt_bm}x{bn_d}x{bk_d}_s2_{th_d}t",
                    alt_bm, bn_d, 2, alt_wm, alt_wn, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm,
                )
                if c:
                    cands.append(c)
                if bn_d == 128:
                    c64 = _sw_cand(
                        f"swapab_64x64x{bk_d}_s2_{th_d}t",
                        64, 64, 2, 2, 4, mr_d, mc_d, oe_v=oe_eff, io_v=io_norm,
                    )
                    if c64:
                        cands.append(c64)

        if q_norm == "int8" and oe_eff == "plain" and io_norm == "fp32" and tight_sw:
            t80 = sd["int8_tight80"]
            c = _sw_cand(f"swapab_{bm_s}x{bn_d}x{bk_d}_s2_{th_d}t_80r", bm_s, bn_d, 2, wm_s, wn_s, int(t80["max_regs"]), int(t80["min_ctas"]), oe_v="plain", io_v="fp32")
            if c:
                cands.insert(0, c)

        for t in cands:
            sw_shift, sw_mask = closed_form_swizzle(t["bk"])
            t["swizzle_shift"], t["swizzle_mask"] = sw_shift, sw_mask
            t["barriers"] = 3 if needs_staged_epi else 2
            t["forbid_evict_first"], t["require_evict_first"] = True, False
        return cands

    if sm_num >= 80 and q_norm == "mxfp4":
        rows = _copy_presets("mxfp4_swapab", quant_mode=q_mode)
        if max_regs is not None and max_regs <= 80:
            return [rows[3], rows[1], rows[0], rows[2]]
        prefer_64 = (min_ctas is not None and min_ctas >= 3) or (m_dim is not None and m_dim <= 64)
        return [rows[1], rows[0], rows[2]] if prefer_64 else [rows[0], rows[2], rows[1]]

    if sm_num >= 80:
        rows = _copy_presets("classic_sm80", quant_mode=q_mode)
        if (m_dim is not None and m_dim <= 64) or split_k_mode != "off":
            rows.sort(key=lambda r: (0 if int(r["bn"]) == 64 else 1))
        elif (m_dim is not None and m_dim >= 512) and (n_dim is not None and n_dim >= 512) and (max_regs is None or max_regs >= 160) and (min_ctas is None or min_ctas <= 1):
            by_name = {r["name"]: r for r in rows}
            pref = [by_name[n] for n in ("imma_128x128x64_s3_256t", "imma_128x128x64_s2_256t_wide", "imma_128x128x64_s2_256t", "imma_128x64x64_s2_256t") if n in by_name]
            rows = pref + [r for r in rows if r not in pref]
    else:
        rows = _copy_presets("classic_sm75", quant_mode=q_mode)

    scale_words = 9 if q_norm in ("mxfp4", "mxfp8") else (17 if q_norm in ("q8_0p", "q4_0") else 0)
    for t in rows:
        sw_shift, sw_mask = closed_form_swizzle(t["bk"])
        t["swizzle_shift"], t["swizzle_mask"] = sw_shift, sw_mask
        t["static_smem_bytes"] = t["stages"] * (t["bm"] + t["bn"]) * t["bk"] + t["bn"] * scale_words * 4
        t["barriers"] = 2
        t["forbid_evict_first"], t["require_evict_first"] = True, False
    return [
        t for t in rows
        if t["static_smem_bytes"] <= 49152
        and not (scale_words > 0 and int(t["bm"]) == 128 and int(t["bn"]) == 128 and int(t["max_regs"]) <= 128)
    ] or rows
