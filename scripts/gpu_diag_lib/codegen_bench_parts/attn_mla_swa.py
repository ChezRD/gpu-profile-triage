"""CPU FP64 parity, edge-case, `--plant-fault`, and timing harness for MLA, SWA ring, softcap, and sinks."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_attn_mla_swa(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import ATTN_KV_SPECS, ATTN_MLA_SWA_KV_MAP

    q = str(plan["quant"])
    hd = int(cand.get("head_dim") or (512 if q == "mla_decode" else 128))
    th = int(cand["threads"])
    scale_fmt = str(cand.get("scale_fmt") or plan.get("scale_fmt") or "ue8m7")
    sf_id = {"f16": 0, "ue8m7": 1, "e8m0": 2, "ue5m3": 3}[scale_fmt]
    split_active = 1 if plan.get("split_active") else 0
    is_mla = 1 if q == "mla_decode" else 0
    kv_id = ATTN_MLA_SWA_KV_MAP[q]
    kb, vb, kp0, kp1, vp0, vp1, _bpe, _note = ATTN_KV_SPECS[kv_id]
    bits_map = {"8": 8, "5": 5, "4": 4, "4_peel": 14, "3": 3, "2": 2}
    kb_id, vb_id = bits_map[kb], bits_map[vb]
    nq_def = int(plan.get("n_q_heads") or 8)
    if nq_def > 16:
        nq_def = 8
    nkv_def = int(plan.get("n_kv_heads") or 2)
    if nkv_def > nq_def or nq_def % nkv_def != 0:
        nkv_def = 2 if nq_def % 2 == 0 else 1

    common_sc = load_bench_tmpl("bench_attn_decode.cu.tmpl", "attn_mla_swa_common", P0=hd, P1=sf_id, P2=split_active)

    if is_mla:
        sm_str = str(plan.get("target_sm") or plan.get("sm") or "sm_89")
        sm_num = int(sm_str.replace("sm_", "").rstrip("af")) if sm_str.startswith("sm_") else 89
        bm_mla = (64 if th >= 256 else 16) if sm_num >= 80 else 1
        gx_expr = f"(n_q + {bm_mla - 1}) / {bm_mla}" if bm_mla > 1 else "n_q"
        dyn_smem = int(cand.get("dyn_smem_bytes") or 0)
        smem_set = (
            f"            static bool _mla_smem_ok = false; if (!_mla_smem_ok) {{ CG_CK(cudaFuncSetAttribute({kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, {dyn_smem})); _mla_smem_ok = true; }}\n"
            if dyn_smem > 0
            else ""
        )
        launch_cfg = f"dim3({gx_expr}, n_sp, n_tok), dim3({th}), {dyn_smem}" if dyn_smem > 0 else f"dim3({gx_expr}, n_sp, n_tok), dim3({th})"
        launch_cfg_1 = f"dim3({gx_expr}, 1, n_tok), dim3({th}), {dyn_smem}" if dyn_smem > 0 else f"dim3({gx_expr}, 1, n_tok), dim3({th})"
        launch_s = (
            rf'''            const int tps = (win_count > 0) ? ((win_count + n_sp - 1) / n_sp) : 1;
{smem_set}            {kname}<<<{launch_cfg}>>>(
                dQn, dQnSc, dQr, dQrSc, dC, dCSc, dKr, dKrSc, dPartO, dPartM, dPartL,
                n_tok, n_q, seq_cap, pos_end, win_len, n_sp, tps, inv_sqrt_d, softcap, use_sinks ? dSinks : nullptr
            );
            CG_CK(cudaGetLastError());
            {kname}_reduce<<<dim3(n_q, n_tok, 1), dim3({th})>>>(dPartO, dPartM, dPartL, dOut, n_q, n_sp);'''
            if split_active
            else rf'''{smem_set}            {kname}<<<{launch_cfg_1}>>>(
                dQn, dQnSc, dQr, dQrSc, dC, dCSc, dKr, dKrSc, dOut,
                n_tok, n_q, seq_cap, pos_end, win_len, inv_sqrt_d, softcap, use_sinks ? dSinks : nullptr
            );'''
        )
        return load_bench_tmpl("bench_attn_decode.cu.tmpl", "attn_mla_decode", P0=nq_def, P1=common_sc, P2=launch_s, P3=q, P4=q, P5=scale_fmt)

    launch_swa = (
        rf'''            const int tps = (win_count > 0) ? ((win_count + n_sp - 1) / n_sp) : 1;
            {kname}<<<dim3(n_q, n_sp, n_tok), dim3({th})>>>(
                dQ, dQSc, dK0, (K1W > 0) ? dK1 : nullptr, dKSc, dV0, (V1W > 0) ? dV1 : nullptr, dVSc,
                dPartO, dPartM, dPartL,
                n_tok, n_q, n_kv, kv_cap, pos_end, win_len, n_sp, tps, inv_sqrt_d, softcap, use_sinks ? dSinks : nullptr
            );
            CG_CK(cudaGetLastError());
            {kname}_reduce<<<dim3(n_q, n_tok, 1), dim3({th})>>>(dPartO, dPartM, dPartL, dOut, n_q, n_sp);'''
        if split_active
        else rf'''            {kname}<<<dim3(n_q, 1, n_tok), dim3({th})>>>(
                dQ, dQSc, dK0, (K1W > 0) ? dK1 : nullptr, dKSc, dV0, (V1W > 0) ? dV1 : nullptr, dVSc,
                dOut, n_tok, n_q, n_kv, kv_cap, pos_end, win_len, inv_sqrt_d, softcap, use_sinks ? dSinks : nullptr
            );'''
    )
    return load_bench_tmpl("bench_attn_decode.cu.tmpl", "attn_swa_softcap_decode", P0=nq_def, P1=nkv_def, P2=common_sc, P3=kb_id, P4=vb_id, P5=kp0, P6=kp1, P7=vp0, P8=vp1, P9=q, P10=launch_swa, P11=q, P12=q, P13=kv_id, P14=scale_fmt)
