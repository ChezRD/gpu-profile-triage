from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_attn_prefill_bidir(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan["quant"])
    hd = int(cand.get("head_dim") or plan.get("head_dim") or 128)
    th = int(cand["threads"])
    w_cta = th // 32
    b_mode = {"flash_bidir_varlen": 0, "flash_state_no_q": 1, "flash_state_all_q": 2}[q]
    return load_bench_tmpl("bench_attn_prefill_verify.cu.tmpl", "attn_prefill_bidir", P0=hd, P1=b_mode, P2=w_cta - 1, P3=w_cta, P4=th, P5=kname, P6=q)


def _bench_attn_retrieve_2stage(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    hd = int(cand.get("head_dim") or plan.get("head_dim") or 128)
    ptok = int(cand.get("page_tokens") or plan.get("page_tokens") or 32)
    th = int(cand["threads"])
    return load_bench_tmpl("bench_attn_prefill_verify.cu.tmpl", "attn_retrieve_2stage", P0=ptok, P1=hd, P2=kname, P3=th, P4=kname, P5=th)


def _bench_attn_verify_parity(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import ATTN_KV_SPECS, ATTN_VERIFY_PARITY_MAP

    q = str(plan["quant"])
    kv_id = ATTN_VERIFY_PARITY_MAP[q]
    kb, vb, kp0, kp1, vp0, vp1, _bpe, _note = ATTN_KV_SPECS[kv_id]
    kv_pack = str(cand.get("kv_pack") or plan.get("kv_pack") or "planar")
    scale_fmt = str(cand.get("scale_fmt") or plan.get("scale_fmt") or "ue8m7")
    part_dtype = str(plan.get("part_dtype") or "fp32")
    ptok = int(cand.get("page_tokens") or plan.get("page_tokens") or 32)
    hd = int(cand.get("head_dim") or plan.get("head_dim") or 128)
    th = int(cand["threads"])
    w_cta = th // 32
    is_imma = 1 if q == "k5v5_imma_verify" else 0
    is_paged = 1 if kv_pack == "paged_4k" else 0
    split_active = 1 if plan.get("split_active") else 0
    part_mode = {"fp32": 0, "i16_ue8m7": 1, "q15_16": 2}[part_dtype]
    sf_id = {"f16": 0, "ue8m7": 1, "e8m0": 2, "ue5m3": 3}[scale_fmt]
    bits_map = {"8": 8, "5": 5, "4": 4, "4_peel": 14, "3": 3, "2": 2}
    kb_id, vb_id = bits_map[kb], bits_map[vb]
    grid_s1 = (
        "dim3(HKV, n_sp, (T * (HQ / HKV) + 15) / 16)" if is_imma else "dim3(HKV, n_sp, 1)"
    )
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    is_i8 = io_dtype == "i8_ue8m7" and q in ("k5v5_paged_verify", "k5v5_imma_verify")
    if split_active:
        red_out = "dOutQ, dOutSc" if is_i8 else "dOut"
        launch_s = rf'''    {kname}<<<{grid_s1}, dim3({th})>>>(
        dQ, dQsc, dK0, dK1, dKsc, dV0, dV1, dVsc, dPages, dBT, dAct, dTm,
        dPartF, dPartI16, dPartSc, dPartQ16, dPartLse, dPartM, dPartL,
        T, HQ, HKV, S, HD, max_pages, pref, n_sp, split_sz, inv_s
    );
    CG_CK(cudaGetLastError());
    {kname}_reduce<<<dim3((HQ + {w_cta - 1}) / {w_cta}, T, 1), dim3({th})>>>(
        dPartF, dPartI16, dPartSc, dPartQ16, dPartM, dPartL, {red_out}, T, HQ, n_sp
    );
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());'''
    else:
        sgl_out = "dOutQ, dOutSc" if is_i8 else "dOut"
        launch_s = rf'''    {kname}<<<{grid_s1}, dim3({th})>>>(
        dQ, dQsc, dK0, dK1, dKsc, dV0, dV1, dVsc, dPages, dBT, dAct, dTm,
        {sgl_out}, T, HQ, HKV, S, HD, max_pages, pref, inv_s
    );
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());'''
    tol = "2.5e-3" if part_mode == 2 else ("1.5e-3" if part_mode == 1 else "5e-4")
    return load_bench_tmpl(
        "bench_attn_prefill_verify.cu.tmpl", "attn_verify_parity",
        P0=hd, P1=ptok, P2=kb_id, P3=vb_id, P4=sf_id, P5=is_paged, P6=split_active, P7=part_mode,
        P8=kp0, P9=kp1, P10=vp0, P11=vp1, P12=launch_s, P13=tol, P14=q, P15=kv_pack, P16=scale_fmt,
        P17=part_dtype, P18=1 if is_i8 else 0,
    )
