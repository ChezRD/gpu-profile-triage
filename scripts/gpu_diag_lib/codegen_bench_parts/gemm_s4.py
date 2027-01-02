from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl
from .gemm_swapab import _bench_swapab_epilogue


def _bench_imma_s4(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    if cand.get("engine") == "imma_s4_sm75":
        th = int(cand["threads"])
        m_def = int(plan.get("m_dim") or 16)
        n_def = int(plan.get("n_dim") or 64)
        k_def = int(plan.get("k_dim") or 64)
        return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_s4_sm75", P0=m_def, P1=n_def, P2=k_def, P3=th, P4=kname)
    q = str(plan["quant"])
    oe = str(cand.get("out_epilogue") or plan.get("out_epilogue") or "plain")
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    bm, bn, threads = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
    m_def = int(plan.get("m_dim") or 2048)
    n_def = int(plan.get("n_dim") or 4096)
    k_def = int(plan.get("k_dim") or 4096)
    qid = {"w4a4": 0, "w2a4": 1, "w158a4": 2, "w158a8_dual": 3, "w4a4_keeper": 4}[q]
    if oe in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial"):
        return _bench_swapab_epilogue(plan, cand, kname, is_s4=True)
    oe_id = {"plain": 0, "fwht128_out": 1, "silu_i8out": 2, "resadd": 3}[oe]
    io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_dtype]
    split_active = 1 if plan.get("split_active") else 0
    use_dm_ptr = 1 if plan.get("d_m_ptr") else 0
    s_def = max(1, int((plan.get("wave_plan") or {}).get("n_splits") or 2)) if split_active else 1
    warps_cta = max(1, threads // 32)
    dm_call = ", dMPtr" if use_dm_ptr else ""
    k_args = "dXk, dWk, dSak, dSbk, dSa, dSb" if q == "w4a4_keeper" else "dSa, dSb"
    if oe == "silu_i8out":
        o_args = "dOutI8, dOutSc"
    elif io_dtype == "fp32":
        o_args = "dResF, dCf"
    elif io_dtype == "i16_ue8m7":
        o_args = "dResI16, dResSc, dOutI16, dOutSc"
    else:
        o_args = "dResI8, dResSc, dOutI8, dOutSc"
    if split_active:
        call_s = (
            f"{kname}<<<grid, {threads}, 0, st>>>(dX, dW, dAux, {k_args}, dPart, mix_scale, M, N, K, n_splits{dm_call}); "
            f"{kname}_reduce<<<grid_r, {threads}, 0, st>>>(dPart, {o_args}, mix_scale, M, N, n_splits{dm_call});"
        )
    else:
        call_s = f"{kname}<<<grid, {threads}, 0, st>>>(dX, dW, dAux, {k_args}, {o_args}, mix_scale, M, N, K{dm_call});"
    return load_bench_tmpl("bench_gemm.cu.tmpl", "imma_s4_core", P0=m_def, P1=n_def, P2=k_def, P3=s_def, P4=qid, P5=oe_id, P6=io_id, P7=split_active, P8=use_dm_ptr, P9=bn, P10=bn, P11=bm, P12=bm, P13=warps_cta, P14=warps_cta, P15=call_s, P16=call_s, P17=q, P18=oe, P19=io_dtype, P20=call_s, P21=call_s, P22=call_s, P23=kname)
