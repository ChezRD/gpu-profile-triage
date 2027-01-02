from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_gguf(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import GGUF_BLOCK_BYTES, GGUF_BLOCK_ELEMS, GGUF_QUANTS

    op = str(plan["op"])
    q = str(plan["quant"])
    qid = GGUF_QUANTS.index(q)
    be = GGUF_BLOCK_ELEMS[q]
    bb = GGUF_BLOCK_BYTES[q]
    threads = int(cand["threads"])
    bm = int(cand.get("bm") or 64)
    bn = int(cand.get("bn") or 64)
    oe = str(plan.get("out_epilogue") or "plain") if op == "imma" else "plain"
    io_dtype = str(plan.get("io_dtype") or "fp32") if op == "imma" else "fp32"
    io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_dtype]
    has_fwht = 1 if oe == "fwht128_out" else 0
    split_active = bool(op == "imma" and plan.get("split_active"))
    dm_ptr = bool(op == "imma" and plan.get("d_m_ptr"))
    m_def = int(plan.get("m_dim") or (bm if op == "imma" else 16))
    n_def = int(plan.get("n_dim") or (128 if (has_fwht or io_id or split_active) else (bn if op == "imma" else 64)))
    k_def = int(plan.get("k_dim") or max(256, be * 2))
    if op == "gemv":
        launch = f"{kname}<<<dim3((N+{threads//32}-1)/{threads//32}), dim3({threads})>>>(dW, dLut, dXf, dY, N, K);"
    elif split_active:
        dm_arg = ", dM" if dm_ptr else ""
        w_cta = threads // 32
        red_out = "nullptr, dY" if io_id == 0 else (f"nullptr, nullptr, reinterpret_cast<{'uint2' if io_id == 1 else 'uint32_t'}*>(dOutQ), dOutSc")
        launch = (
            f"int S = 2; {kname}<<<dim3((N+{bn-1})/{bn}, (M+{bm-1})/{bm}, S), dim3({threads})>>>(dXi8, dW, dLut, dSa, dPart, M, N, K, S{dm_arg});\n"
            f"    {kname}_reduce<<<dim3(((N/128)+{w_cta-1})/{w_cta}, M), dim3({threads})>>>(dPart, {red_out}, 1.0f, M, N, S{dm_arg});"
        )
    elif has_fwht or io_id or dm_ptr:
        dm_arg = ", dM" if dm_ptr else ""
        out_args = "nullptr, dY" if io_id == 0 else (f"nullptr, nullptr, reinterpret_cast<{'uint2' if io_id == 1 else 'uint32_t'}*>(dOutQ), dOutSc")
        launch = f"{kname}<<<dim3((N+{bn-1})/{bn}, (M+{bm-1})/{bm}), dim3({threads})>>>(dXi8, dW, dLut, dSa, {out_args}, 1.0f, M, N, K{dm_arg});"
    else:
        launch = f"{kname}<<<dim3((N+{bn-1})/{bn}, (M+{bm-1})/{bm}), dim3({threads})>>>(dXi8, dW, dLut, dSa, dY, M, N, K);"
    return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_gguf", P0=m_def, P1=n_def, P2=k_def, P3=qid, P4=be, P5=bb, P6=1 if op == 'gemv' else 0, P7=launch, P8=io_id, P9=has_fwht, P10=op, P11=q, P12=op, P13=q)


def _bench_exl3_fitq2(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    from ..codegen_policy import EXL3_BITS, EXL3_QUANTS, FITQ2_SPECS, VDICT_QUANTS

    op = str(plan["op"])
    q = str(plan["quant"])
    is_swapab = cand.get("engine") == "swapab"
    oe = str(plan.get("out_epilogue") or "plain")
    has_fwht = 1 if (is_swapab and oe == "fwht128_out") else 0
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32") if (is_swapab or op == "gemv") else "fp32"
    io_id = {"fp32": 0, "i16_ue8m7": 1, "i8_ue8m7": 2}[io_dtype]
    split_active = bool(is_swapab and plan.get("split_active"))
    dm_ptr = bool(is_swapab and plan.get("d_m_ptr"))
    threads = int(cand["threads"])
    bm = int(cand.get("bm") or 8)
    bn = int(cand.get("bn") or 16)
    m_def = int(plan.get("m_dim") or (bm if is_swapab else 32))
    n_def = int(plan.get("n_dim") or (bn if is_swapab else 128))
    k_def = int(plan.get("k_dim") or (512 if q == "plain8_g512" else 256))
    is_exl3 = q in EXL3_QUANTS
    is_fq = q in FITQ2_SPECS
    b_bits = EXL3_BITS[q] if is_exl3 else 0
    fam, vv, ll, ksc, wc, wf, fb, sc, dl, c256, uh, _bpw = FITQ2_SPECS[q] if is_fq else (0, 4, 32, 8, 16, 0, 0, 1, 0, 0, 0x3F800000, 0.0)
    dict_idx = VDICT_QUANTS.index(q) if q in VDICT_QUANTS else -1
    dict_words_64 = (3 if q == "dict8d_1p5b" else (6 if q == "dict4d_sym64_12b" else (16 if q in ("plain8_g32", "plain8_g512") else 8)))
    if op == "gemv":
        w_cta = threads // 32
        fq_rows_cta = (w_cta * 16) if (is_fq and wc <= 32 and wf == 0) else w_cta
        if is_exl3 or is_fq:
            if io_id == 2:
                launch = f"{kname}<<<dim3(static_cast<unsigned>(n_grp)), dim3({threads}), 0, st>>>(w_ptr, dRs, reinterpret_cast<const uint32_t*>(dXi8), dSa, dXSum, mode == 0 ? nullptr : dResQ, mode == 0 ? nullptr : dResSc, reinterpret_cast<uint32_t*>(dOutI8), dOutSc, mix, N, K);"
            else:
                launch = f"{kname}<<<dim3((N+{fq_rows_cta - 1})/{fq_rows_cta}), dim3({threads}), 0, st>>>(w_ptr, dRs, dXf, dY, N, K);"
        elif io_id == 2:
            launch = f"{kname}<<<dim3(static_cast<unsigned>(n_grp)), dim3({threads}), 0, st>>>(w_ptr, dLut, dGs, dRs, reinterpret_cast<const uint32_t*>(dXi8), dSa, mode == 0 ? nullptr : dResQ, mode == 0 ? nullptr : dResSc, reinterpret_cast<uint32_t*>(dOutI8), dOutSc, mix, N, K);"
        else:
            launch = f"{kname}<<<dim3((N+{w_cta - 1})/{w_cta}), dim3({threads}), 0, st>>>(w_ptr, dLut, dGs, dRs, dXf, dY, N, K);"
    elif is_swapab:
        dm_arg = ", dM" if dm_ptr else ""
        g_expr = f"dim3((N+{bn - 1})/{bn}, (M+{bm - 1})/{bm}, S)" if split_active else f"dim3((N+{bn - 1})/{bn}, (M+{bm - 1})/{bm})"
        w_cta = threads // 32
        if split_active:
            if io_id == 0:
                red_args = "nullptr, dY"
            elif io_id == 1:
                red_args = "nullptr, nullptr, reinterpret_cast<uint2*>(dOutI16), dOutSc"
            else:
                red_args = "nullptr, nullptr, reinterpret_cast<uint32_t*>(dOutI8), dOutSc"
            launch = (
                f"int S = 2; {kname}<<<{g_expr}, dim3({threads}), 0, st>>>(reinterpret_cast<const uint4*>(dXi8), w_ptr, dLut, dGs, dSa, dXSum, dRs, dPart, 1.0f, M, N, K, S{dm_arg});\n"
                f"        {kname}_reduce<<<dim3(((N/128)+{w_cta - 1})/{w_cta}, M), dim3({threads}), 0, st>>>(dPart, {red_args}, 1.0f, M, N, S{dm_arg});"
            )
        elif io_id == 0:
            launch = f"{kname}<<<{g_expr}, dim3({threads}), 0, st>>>(reinterpret_cast<const uint4*>(dXi8), w_ptr, dLut, dGs, dSa, dXSum, dRs, nullptr, dY, 1.0f, M, N, K{dm_arg});"
        elif io_id == 1:
            launch = f"{kname}<<<{g_expr}, dim3({threads}), 0, st>>>(reinterpret_cast<const uint4*>(dXi8), w_ptr, dLut, dGs, dSa, dXSum, dRs, nullptr, nullptr, reinterpret_cast<uint2*>(dOutI16), dOutSc, 1.0f, M, N, K{dm_arg});"
        else:
            launch = f"{kname}<<<{g_expr}, dim3({threads}), 0, st>>>(reinterpret_cast<const uint4*>(dXi8), w_ptr, dLut, dGs, dSa, dXSum, dRs, nullptr, nullptr, reinterpret_cast<uint32_t*>(dOutI8), dOutSc, 1.0f, M, N, K{dm_arg});"
    else:
        if is_exl3 or is_fq:
            launch = f"{kname}<<<dim3((N+15)/16, (M+7)/8), dim3(32), 0, st>>>(dXi8, w_ptr, dSa, dRs, dY, M, N, K);"
        else:
            launch = f"{kname}<<<dim3((N+15)/16, (M+7)/8), dim3(32), 0, st>>>(dXi8, w_ptr, dLut, dGs, dSa, dRs, dY, M, N, K);"
    return load_bench_tmpl("bench_exl3_fitq2.cu.tmpl", P0=m_def, P1=n_def, P2=k_def, P3=1 if op == 'gemv' else 0, P4=1 if is_exl3 else 0, P5=1 if is_fq else 0, P6=has_fwht, P7=io_id, P8=b_bits, P9=fam, P10=vv, P11=ll, P12=ksc, P13=wc, P14=wf, P15=fb, P16=sc, P17=dl, P18=c256, P19=dict_idx, P20=dict_words_64, P21=format(uh, "08X"), P22=launch, P23=op, P24=q, P25=op, P26=q)
