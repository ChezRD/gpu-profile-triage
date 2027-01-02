"""Occupancy filtering, wave-balanced Split-KV/Split-K/Stream-K planning, and final policy dict assembly."""
from __future__ import annotations

from typing import Any

from ..codegen_codec_registry import build_role_codec_contracts
from ..codegen_regime_basis import classify_candidate_regime
from ..codegen_wave import (
    RUNG_SPECS,
    compute_l2_group_m,
    plan_cublaslt_fp8_layout,
    plan_split_k,
    plan_split_kv,
    rung_id_for_sm,
)
from ..ptxas_tool import _SM_HW_CAPS
from .constants import _SCALE_WORD_K
from .helpers import _align_up, default_kernel_name, rung_label
from .reg_budget import (
    estimate_occupancy_breakdown,
    estimate_tile_min_regs,
    exact_max_regs_for_launch_bounds,
    rung_legal_max_ctas,
    snap_reg_cap_universal,
)


def score_and_plan_wave(
    ctx: dict[str, Any],
    raw_templates: list[dict[str, Any]],
    *,
    batch_size: int,
    n_q_heads: int,
    n_kv_heads: int,
    split_size: int | None,
    batch_invariant: bool,
    d_m_ptr: bool,
    anti_licm: bool,
    mma_throughput: str | None,
    group_m: int | None,
    m_dim: int | None,
    n_dim: int | None,
    k_dim: int | None,
    head_dim: int | None,
    max_regs: int | None,
    threads: int | None,
    min_ctas: int | None,
    max_candidates: int,
) -> dict[str, Any]:
    op_norm = ctx['op_norm']
    sm_norm = ctx['sm_norm']
    sm_num = ctx['sm_num']
    caps_source = ctx['caps_source']
    hw_features = ctx['hw_features']
    max_regs_per_sm = ctx['max_regs_per_sm']
    max_warps_per_sm = ctx['max_warps_per_sm']
    max_ctas_per_sm = ctx['max_ctas_per_sm']
    max_smem_per_sm = ctx['max_smem_per_sm']
    reserved_smem_bytes = ctx['reserved_smem_bytes']
    smem_align_bytes = ctx['smem_align_bytes']
    max_barriers_per_sm = ctx['max_barriers_per_sm']
    max_smem_per_block = ctx['max_smem_per_block']
    smem_cap_bytes = ctx['smem_cap_bytes']
    eff_sm_count = ctx['eff_sm_count']
    eff_l2_mb = ctx['eff_l2_mb']
    eff_vram_gb = ctx['eff_vram_gb']
    geom_source = ctx['geom_source']
    split_kv_mode = ctx['split_kv_mode']
    split_k_mode = ctx['split_k_mode']
    q_norm = ctx['q_norm']
    e_norm = ctx['e_norm']
    oe_norm = ctx['oe_norm']
    io_norm = ctx['io_norm']
    part_norm = ctx.get('part_norm', 'fp32')
    pack_norm = ctx['pack_norm']
    ptok_norm = ctx['ptok_norm']
    scale_norm = ctx['scale_norm']
    exp_norm = ctx['exp_norm']
    hd = ctx['hd']
    warnings = ctx['warnings']
    # Filter & score candidates against exact SM hardware caps, universal 4-SMSP dead-zones,
    # SMEM<->Reg parity, Humming tile register floor, and cross-rung legal 2-arg __launch_bounds__.
    valid: list[dict[str, Any]] = []
    infeasible_fallback: list[dict[str, Any]] = []
    rejected_reasons: list[str] = []
    rung_id_eff = rung_id_for_sm(sm_num)
    rung_sms_all = tuple(RUNG_SPECS.get(rung_id_eff, {}).get("sms") or (sm_norm,))
    split_k_requested = (op_norm in ("imma", "imma_s4") and split_k_mode != "off")

    for cand in raw_templates:
        c = dict(cand)
        if threads is not None and c["threads"] != threads:
            rejected_reasons.append(f"{c['name']}: threads={c['threads']} != requested {threads}")
            continue

        # Exact SMEM accounting including per-CTA reserved SMEM (+1024 B on sm_80..sm_121a)
        smem_with_rsv = _align_up(c["static_smem_bytes"] + reserved_smem_bytes, smem_align_bytes)
        if c["static_smem_bytes"] > 0 and smem_with_rsv > smem_cap_bytes:
            rejected_reasons.append(
                f"{c['name']}: SMEM {c['static_smem_bytes']}B + {reserved_smem_bytes}B reserved = {smem_with_rsv}B > cap {smem_cap_bytes}B"
            )
            continue

        eff_reg = min(c["max_regs"], max_regs) if max_regs is not None else c["max_regs"]
        eff_reg, lb_reg_ctas, snap_warns = snap_reg_cap_universal(
            sm_norm,
            c["threads"],
            eff_reg,
            c["static_smem_bytes"],
            c.get("barriers"),
            max_regs,
            rung_archs=rung_sms_all,
            fallback_table=_SM_HW_CAPS,
        )
        for sw in snap_warns:
            if sw not in warnings:
                warnings.append(sw)
        c["max_regs"] = eff_reg

        # Closed-form Humming tile register lower bound (gates doomed spill configs + drops group_m near cliff)
        r_info = estimate_tile_min_regs(c, quant=q_norm, split_active=split_k_requested)
        if (
            r_info["applicable"]
            and group_m is None
            and int(c.get("group_m") or 1) > 1
            and (eff_reg - r_info["r_floor"]) <= 8
        ):
            c["group_m"] = 1
            r_info = estimate_tile_min_regs(c, quant=q_norm, split_active=split_k_requested)
            gm_note = (
                f"Tightened `group_m` -> 1 on `{c['name']}` (reg_floor={r_info['r_floor']}r near cap={eff_reg}r; saves 4 live regs)."
            )
            if gm_note not in warnings:
                warnings.append(gm_note)
        c["reg_floor"] = int(r_info["r_floor"])

        bd = estimate_occupancy_breakdown(
            sm_norm, c["max_regs"], c["static_smem_bytes"], c["threads"], c.get("barriers"), fallback_table=_SM_HW_CAPS
        )
        ctas = int(bd["ctas"])
        warps = int(bd["warps"])
        occ_pct = float(bd["occ_pct"])
        req_ctas = min_ctas if min_ctas is not None else c["min_ctas"]
        if ctas < req_ctas:
            if min_ctas is not None:
                rejected_reasons.append(
                    f"{c['name']}: achievable ctas/SM={ctas} (regs={c['max_regs']}, smem={smem_with_rsv}B) < requested min_ctas={min_ctas}"
                )
                continue
            req_ctas = max(1, ctas)

        # Always emit exact, cross-rung legal 2-arg __launch_bounds__(Policy::kThreads, Policy::kMinCtas)
        # so ptxas NEVER silently ignores -maxrregcount via 1-arg launch_bounds and standalone CMake builds
        # hit the exact target occupancy tier out of the box across every SM in the rung.
        legal_max_c = min(16, rung_legal_max_ctas(rung_sms_all, c["threads"], fallback_table=_SM_HW_CAPS))
        if c.get("exact_min_ctas") and min_ctas is None:
            c["min_ctas"] = max(1, min(legal_max_c, req_ctas))
            c["max_regs"] = min(int(cand["max_regs"]), int(c["max_regs"]))
        else:
            c["min_ctas"] = max(1, min(legal_max_c, max(req_ctas, lb_reg_ctas)))
        c["launch_bounds_implied_regs"] = exact_max_regs_for_launch_bounds(
            sm_norm, c["threads"], c["min_ctas"], fallback_table=_SM_HW_CAPS
        )
        c["use_1arg_launch_bounds"] = False
        c["effective_smem_bytes"] = smem_with_rsv if c["static_smem_bytes"] > 0 else 0
        c["reserved_smem_bytes"] = reserved_smem_bytes
        c["est_ctas_per_sm"] = ctas
        c["est_ctas_by_regs"] = int(bd["ctas_by_regs"])
        c["est_ctas_by_smem"] = int(bd["ctas_by_smem"])
        c["occ_limiting_factor"] = str(bd["limiting_factor"])
        c["reg_smem_imbalanced"] = bool(bd["reg_smem_imbalanced"])
        c["est_warps_per_sm"] = warps
        c["est_occupancy_pct"] = occ_pct

        if r_info["applicable"] and c["max_regs"] < int(r_info["r_floor"]):
            infeasible_fallback.append(c)
            rejected_reasons.append(
                f"{c['name']}: tile reg_floor={r_info['r_floor']}r > max_regs={c['max_regs']}r (shrink tile BN or raise --max-regs)"
            )
            continue
        valid.append(c)

    if not valid and infeasible_fallback:
        valid = infeasible_fallback
        w_inf = (
            f"REG_FLOOR_EXCEEDED: all `{op_norm}` candidates exceed `--max-regs {max_regs}` analytical floor "
            f"(min floor={min(x['reg_floor'] for x in valid)}r); expect register pressure/spills unless tile shrinks."
        )
        if w_inf not in warnings:
            warnings.append(w_inf)

    if not valid:
        detail = "; ".join(rejected_reasons[:4]) or "no hardware-legal candidate matched constraints"
        raise ValueError(
            f"No valid `{op_norm}` policy exists for `{sm_norm}` under given constraints ({detail}). "
            "Relax `--max-smem-kb`, `--min-ctas`, `--threads`, or `--max-regs`."
        )

    top_cand = valid[0]
    wave_plan: dict[str, Any] | None = None
    split_active = False
    if op_norm in ("attn_decode", "attn_verify"):
        is_scr = (op_norm == "attn_decode" and q_norm == "bmma_1b_screen")
        ptok_eff = int(ptok_norm or 32)
        wave_plan = plan_split_kv(
            batch_size=batch_size,
            n_kv_heads=n_kv_heads,
            n_q_heads=n_q_heads,
            seq_len=int(k_dim or 4096),
            page_tokens=ptok_eff,
            sm_count=eff_sm_count,
            ctas_per_sm=int(top_cand["est_ctas_per_sm"]),
            mode=split_kv_mode,
            batch_invariant=batch_invariant,
            split_size=split_size,
            is_screen_only=is_scr,
            vram_gb=eff_vram_gb,
            head_dim=int(hd or 128),
        )
        split_active = bool(wave_plan.get("enabled"))
        warnings.extend(wave_plan.get("warnings") or [])
    elif op_norm == "gdn_ssm":
        dim_v = int(head_dim if head_dim is not None else 128)
        dv_tile = int(top_cand["threads"])
        split_dv = (dim_v + dv_tile - 1) // dv_tile
        total_ctas = n_q_heads * split_dv if q_norm not in ("wy_chunk", "wy_chunk_ozaki2") else max(1, int(m_dim or 16))
        sm_waves = round(total_ctas / eff_sm_count, 3) if eff_sm_count else None
        wave_plan = {
            "enabled": split_dv > 1 and q_norm not in ("wy_chunk", "wy_chunk_ozaki2"),
            "mode": "split_dv" if q_norm not in ("wy_chunk", "wy_chunk_ozaki2") else "chunk_parallel_wy",
            "dv_tile": dv_tile,
            "dim_v": dim_v,
            "split_dv": split_dv if q_norm not in ("wy_chunk", "wy_chunk_ozaki2") else 1,
            "n_heads": n_q_heads,
            "ctas": total_ctas,
            "sm_count": eff_sm_count,
            "ctas_per_sm": int(top_cand["est_ctas_per_sm"]),
            "sm_waves": sm_waves,
            "reason": (
                f"split_dv={split_dv} ({dv_tile} cols/CTA -> {total_ctas} CTAs)"
                if q_norm not in ("wy_chunk", "wy_chunk_ozaki2")
                else "state-independent chunk-parallel WY solve (keep M=16 <= 48 KiB SMEM)"
            ),
            "warnings": [],
        }
    elif op_norm == "train_bwd" and q_norm == "fp8_bwd_2lvl":
        eff_m_d = int(m_dim or 64)
        eff_n_d = int(n_dim or 4096)
        eff_k_d = int(k_dim or 4096)
        wave_plan = plan_split_k(
            m_dim=eff_m_d,
            n_dim=eff_n_d,
            k_dim=eff_k_d,
            bm=32,
            bn=64,
            bk=32,
            sm_num=sm_num,
            scale_word_k=128,
            sm_count=eff_sm_count,
            ctas_per_sm=int(top_cand["est_ctas_per_sm"]),
            mode=split_k_mode,
            batch_invariant=batch_invariant,
            k_keeper_tail=0,
            vram_gb=eff_vram_gb,
        )
        split_active = bool(wave_plan.get("enabled"))
        warnings.extend(wave_plan.get("warnings") or [])
    elif op_norm == "imma_s4" or (op_norm == "imma" and top_cand.get("engine") in ("swapab", "gguf_imma", "planar_imma")):
        eff_m_d = int(m_dim or 64)
        eff_n_d = int(n_dim or 4096)
        eff_k_d = int(k_dim or 4096)
        scale_wk = _SCALE_WORD_K.get(q_norm or "", 0)
        keep_tail = 128 if q_norm == "w4a4_keeper" else 0
        is_planar = (top_cand.get("engine") == "planar_imma")
        bytes_b_map = {
            "sp_2to4_s8": 0.5625,
            "mxfp6_e2m3_planar": 0.78125,
            "mxint8_planar": 1.03125,
            "q4_1_planar": 0.625,
            "q2_0_planar": 0.28125,
            "nf4_planar": 0.53125,
        }
        bytes_b_val = bytes_b_map.get(
            q_norm or "",
            0.5 if (op_norm == "imma_s4" or q_norm in ("int4_g128", "lut16", "vq2d_dup8", "sym64_16b", "mxfp4_s3", "trellis_4b")) else (0.25 if q_norm in ("trellis_2b", "sym64_12b") else 1.0),
        )
        gm_auto, gm_reason = compute_l2_group_m(
            m_dim=eff_m_d,
            n_dim=eff_n_d,
            k_dim=eff_k_d,
            bm=int(top_cand["bm"]),
            bn=int(top_cand["bn"]),
            sm_count=eff_sm_count,
            l2_mb=eff_l2_mb,
            bytes_a=0.5 if op_norm == "imma_s4" else 1.0,
            bytes_b=bytes_b_val,
            fallback=int(top_cand.get("group_m", 8)),
        )
        if is_planar and gm_auto > 1:
            gm_auto = 1 << (gm_auto.bit_length() - 1)
        if group_m is None and eff_l2_mb is not None:
            for c_item in valid:
                # Never raise group_m back above 1 if reg_floor already tightened it near an occupancy cliff
                if int(c_item.get("reg_floor") or 0) > 0 and (int(c_item["max_regs"]) - int(c_item["reg_floor"])) <= 8:
                    c_item["group_m"] = 1
                else:
                    c_item["group_m"] = gm_auto
        wave_plan = plan_split_k(
            m_dim=eff_m_d,
            n_dim=eff_n_d,
            k_dim=eff_k_d,
            bm=int(top_cand["bm"]),
            bn=int(top_cand["bn"]),
            bk=int(top_cand["bk"]),
            sm_num=sm_num,
            scale_word_k=scale_wk,
            sm_count=eff_sm_count,
            ctas_per_sm=int(top_cand["est_ctas_per_sm"]),
            mode=split_k_mode,
            batch_invariant=batch_invariant,
            k_keeper_tail=keep_tail,
            vram_gb=eff_vram_gb,
            part_dtype=part_norm,
        )
        wave_plan["group_m"] = gm_auto if (group_m is None and eff_l2_mb is not None) else int(top_cand.get("group_m", 8))
        wave_plan["group_m_reason"] = gm_reason
        split_active = bool(wave_plan.get("enabled"))
        if split_active and split_k_mode != "streamk" and not is_planar and eff_n_d % 128 != 0:
            raise ValueError(
                f"Deterministic Split-K reduce requires `-N` to be a multiple of 128 (got {eff_n_d})."
            )
        warnings.extend(wave_plan.get("warnings") or [])

    plan_out = {
        "op": op_norm,
        "sm": sm_norm,
        "sm_num": sm_num,
        "rung": rung_label(sm_num),
        "rung_id": rung_id_for_sm(sm_num),
        "quant": q_norm,
        "epilogue": e_norm,
        "out_epilogue": oe_norm,
        "io_dtype": io_norm,
        "part_dtype": part_norm,
        "kv_pack": pack_norm,
        "page_tokens": ptok_norm,
        "scale_fmt": scale_norm,
        "fast_exp": exp_norm,
        "anti_licm": bool(anti_licm),
        "mma_throughput": (
            mma_throughput.strip().lower() if mma_throughput else ("auto" if op_norm in ("imma", "imma_s4", "rung_isa", "train_bwd") else "off")
        ),
        "split_kv_mode": str(split_kv_mode) if op_norm in ("attn_decode", "attn_verify") else None,
        "split_k_mode": str(split_k_mode) if op_norm in ("imma", "imma_s4", "train_bwd") else None,
        "split_active": split_active,
        "batch_invariant": bool(batch_invariant),
        "d_m_ptr": bool(d_m_ptr),
        "batch_size": batch_size,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "caps_source": caps_source,
        "hw_features": hw_features,
        "device_geom": {"sm_count": eff_sm_count, "l2_mb": eff_l2_mb, "vram_gb": eff_vram_gb, "source": geom_source},
        "wave_plan": wave_plan,
        "kernel_name": default_kernel_name(
            op_norm,
            sm_num,
            q_norm,
            e_norm,
            oe_norm,
            io_norm,
            pack_norm,
            split_active=split_active,
            head_dim=(hd if op_norm in ("attn_decode", "attn_prefill", "attn_verify") else None),
            scale_fmt=scale_norm,
            fast_exp=exp_norm,
            part_dtype=part_norm,
            split_k_mode=(str(split_k_mode) if op_norm in ("imma", "imma_s4", "train_bwd") else None),
            d_m_ptr=bool(d_m_ptr),
        ),
        "hw_caps": {
            "max_regs_per_sm": max_regs_per_sm,
            "max_warps_per_sm": max_warps_per_sm,
            "max_ctas_per_sm": max_ctas_per_sm,
            "max_smem_per_sm": max_smem_per_sm,
            "reserved_smem_bytes": reserved_smem_bytes,
            "smem_align_bytes": smem_align_bytes,
            "max_barriers_per_sm": max_barriers_per_sm,
            "max_smem_per_block": max_smem_per_block,
        },
        "warnings": warnings,
        "candidates": [
            {**c, "regime": classify_candidate_regime(c, split_k=int((wave_plan or {}).get("n_splits") or 1))}
            for c in valid[: max(1, max_candidates)]
        ],
    }
    plan_out["codec_contracts"] = build_role_codec_contracts(plan_out)
    if (op_norm == "imma" and q_norm in ("fp8_e4m3_b128", "fp8_e5m2_b128")) or (
        op_norm == "train_bwd" and q_norm == "fp8_bwd_2lvl"
    ):
        plan_out["fp8_cublaslt_layout"] = plan_cublaslt_fp8_layout(
            int(m_dim or 64), int(n_dim or 4096), int(k_dim or 4096), sm_num=sm_num
        )
    return plan_out
