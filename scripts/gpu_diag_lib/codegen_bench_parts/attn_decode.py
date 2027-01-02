from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_attn_decode(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import ATTN_MLA_SWA_MODES

    quant = str(plan["quant"])
    if quant in ATTN_MLA_SWA_MODES:
        from .attn_mla_swa import _bench_attn_mla_swa

        return _bench_attn_mla_swa(plan, cand, kname)
    hd = int(cand["head_dim"])
    threads = int(cand["threads"])
    seq_def = int(plan.get("k_dim") or 2048)
    if quant == "bmma_1b_screen":
        is_hw = 1 if cand.get("bmma_hw") else 0
        s_def = max(1, int((plan.get("wave_plan") or {}).get("n_splits") or 1))
        b_def = max(1, int(plan.get("batch_size") or 1))
        return load_bench_tmpl("bench_attn_decode.cu.tmpl", "attn_decode_bmma", P0=int(plan.get("n_q_heads") or 32), P1=int(plan.get("n_kv_heads") or 8), P2=seq_def, P3=s_def, P4=b_def, P5=hd, P6=is_hw, P7=threads, P8=kname, P9=kname, P10=kname)

    from ..codegen_policy import ATTN_KV_SPECS

    kb, vb, kp0, kp1, vp0, vp1, _bpe, _note = ATTN_KV_SPECS[quant]
    kv_pack = str(cand.get("kv_pack") or plan.get("kv_pack") or "planar")
    scale_fmt = str(cand.get("scale_fmt") or plan.get("scale_fmt") or ("f16" if quant in ("q8_kv", "k4v4_kv") else "ue8m7"))
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    ptok = int(cand.get("page_tokens") or plan.get("page_tokens") or 32)
    split_active = 1 if plan.get("split_active") else 0
    wp = plan.get("wave_plan") or {}
    s_def = max(1, int(wp.get("n_splits") or 4)) if split_active else 1
    ssz_def = int(wp.get("split_size_tok") or 0) if split_active else 0
    batch_inv_def = 1 if plan.get("batch_invariant") else 0
    b_def = max(1, int(plan.get("batch_size") or 1))
    nq_def = int(plan.get("n_q_heads") or 16)
    nkv_def = int(plan.get("n_kv_heads") or 4)
    is_paged = 1 if kv_pack == "paged_4k" else 0
    is_i8_io = 1 if io_dtype == "i8_ue8m7" else 0
    sf_id = {"f16": 0, "ue8m7": 1, "e8m0": 2, "ue5m3": 3}[scale_fmt]
    bits_map = {"8": 8, "5": 5, "4": 4, "4_peel": 14, "3": 3, "2": 2}
    kb_id, vb_id = bits_map[kb], bits_map[vb]
    has_lo = 1 if ((kp1 > 0 or vp1 > 0) and quant != "k5v5_peel_hi4") else 0
    qsc_arg = "dQscU16" if is_i8_io else "dQscF32"
    out_args = "dOutQ, dOutSc" if is_i8_io else "dOutF32"
    if split_active:
        if is_paged:
            call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dPages, dBT, dPartO, dPartM, dPartL, n_q, n_kv, S, pph, n_splits, split_size_tok, inv_sqrt_d); {kname}_reduce<<<grid_r, block>>>(dPartO, dPartM, dPartL, {out_args}, n_q, n_splits);"
        elif has_lo:
            call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dK0, dK1, dKsc, dV0, dV1, dVsc, dPartO, dPartM, dPartL, n_q, n_kv, S, n_splits, split_size_tok, inv_sqrt_d); {kname}_reduce<<<grid_r, block>>>(dPartO, dPartM, dPartL, {out_args}, n_q, n_splits);"
        else:
            call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dK0, dKsc, dV0, dVsc, dPartO, dPartM, dPartL, n_q, n_kv, S, n_splits, split_size_tok, inv_sqrt_d); {kname}_reduce<<<grid_r, block>>>(dPartO, dPartM, dPartL, {out_args}, n_q, n_splits);"
    elif is_paged:
        call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dPages, dBT, {out_args}, n_q, n_kv, S, pph, inv_sqrt_d);"
    elif has_lo:
        call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dK0, dK1, dKsc, dV0, dV1, dVsc, {out_args}, n_q, n_kv, S, inv_sqrt_d);"
    else:
        call_s = f"{kname}<<<grid, block>>>(dQ, {qsc_arg}, dK0, dKsc, dV0, dVsc, {out_args}, n_q, n_kv, S, inv_sqrt_d);"
    rel_tol = "2.5e-2" if is_i8_io else "2e-3"
    return load_bench_tmpl("bench_attn_decode.cu.tmpl", "attn_decode_kv", P0=nq_def, P1=nkv_def, P2=seq_def, P3=b_def, P4=s_def, P5=ssz_def, P6=batch_inv_def, P7=hd, P8=ptok, P9=kb_id, P10=vb_id, P11=sf_id, P12=is_paged, P13=is_i8_io, P14=split_active, P15=kp0, P16=kp1, P17=vp0, P18=vp1, P19=threads, P20=call_s, P21=call_s, P22=call_s, P23=call_s, P24=rel_tol, P25=quant, P26=kv_pack, P27=scale_fmt, P28=io_dtype, P29=call_s, P30=kname)
