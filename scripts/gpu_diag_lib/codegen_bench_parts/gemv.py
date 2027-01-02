from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_gemv_dp4a_group(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    threads = int(cand["threads"])
    rpw = int(cand["rows_per_warp"])
    rows_per_cta = (threads // 32) * rpw
    n_def = int(plan.get("n_dim") or 256)
    k_def = int(plan.get("k_dim") or 256)
    qid = {"q8_0": 0, "q8_0p": 1, "q4_0": 2, "mxfp4": 3}[quant]
    return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_dp4a_group", P0=n_def, P1=k_def, P2=qid, P3=kname, P4=rows_per_cta, P5=rows_per_cta, P6=threads, P7=quant)


def _bench_gemv(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    threads = int(cand["threads"])
    rpw = int(cand["rows_per_warp"])
    rows_per_cta = (threads // 32) * rpw
    n_def = int(plan.get("n_dim") or 4096)
    k_def = int(plan.get("k_dim") or 4096)
    is_trellis = quant in ("trellis_2b", "trellis_4b", "trellis_8b_pair")
    q_map = {
        "int8_row": 0, "int8_g64": 1, "int4_g128": 2, "lut16": 3, "vq2d_dup4": 4,
        "sym64_12b": 5, "sym64_16b": 6, "mxfp4_s3": 7, "trellis_2b": 8,
        "trellis_4b": 9, "trellis_8b_pair": 10,
    }
    if quant in ("q8_0", "q8_0p", "q4_0", "mxfp4"):
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        if io_d == "i8_ue8m7" and quant in ("q4_0", "q8_0p"):
            q_i8_id = 1 if quant == "q8_0p" else 3
            return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_int4_g128_i8_ue8m7", P0=n_def, P1=k_def, P2=q_i8_id, P3=kname, P4=threads, P5=quant)
        return _bench_gemv_dp4a_group(plan, cand, kname)
    if quant not in q_map:
        raise ValueError(f"Unsupported gemv quant `{quant}` for bench harness")
    qid = q_map[quant]
    grid_expr = "(N + 15) / 16" if is_trellis else f"(N + {rows_per_cta} - 1) / {rows_per_cta}"
    if quant == "int8_row":
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        if io_d == "i8_ue8m7":
            return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_int4_g128_i8_ue8m7", P0=n_def, P1=k_def, P2=0, P3=kname, P4=threads, P5=quant)
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dSb, dX, dSa, dOut, N, K);"
    elif quant == "int8_g64":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), reinterpret_cast<const uint8_t*>(dAux[l]), dSb, dX, dSa, dOut, N, K);"
    elif quant == "int4_g128":
        io_d = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
        if io_d == "i8_ue8m7":
            return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_int4_g128_i8_ue8m7", P0=n_def, P1=k_def, P2=2, P3=kname, P4=threads, P5=quant)
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), reinterpret_cast<const uint16_t*>(dAux[l]), dX, dSa, dOut, N, K);"
    elif quant == "sym64_12b":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint2*>(dW[l]), reinterpret_cast<const uint32_t*>(dAux[l]), dLut, dSb, dX, dSa, dOut, N, K);"
    elif quant in ("lut16", "vq2d_dup4", "sym64_16b", "mxfp4_s3"):
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dLut, reinterpret_cast<const uint8_t*>(dAux[l]), dSb, dX, dSa, dOut, N, K);"
    else:
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dSb, dX, dSa, dXsum, dOut, N, K);"
    return load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_core", P0=n_def, P1=k_def, P2=qid, P3=grid_expr, P4=threads, P5=call_s, P6=call_s, P7=kname)


def _bench_trellis_dp(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    ep = str(plan["epilogue"])
    states = int(cand["states"])
    steps = int(cand["steps"])
    threads = int(cand["threads"])
    is_int = ep == "vabsdiff4_int"
    if is_int:
        return load_bench_tmpl("bench_gemv.cu.tmpl", "trellis_dp_prmt", P0=states, P1=steps, P2=kname, P3=threads, P4=kname, P5=threads, P6=kname)
    return load_bench_tmpl("bench_gemv.cu.tmpl", "trellis_dp_vabsdiff4", P0=states, P1=steps, P2=kname, P3=threads, P4=kname, P5=threads, P6=kname)


def _bench_lm_head_screen(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    th = int(cand["threads"])
    if quant == "q8_cert":
        rpc = int(cand["rows_per_cta"])
        return load_bench_tmpl("bench_gemv.cu.tmpl", "lm_head_q8_cert", P0=rpc - 1, P1=rpc, P2=kname, P3=th, P4=rpc, P5=rpc)
    return load_bench_tmpl("bench_gemv.cu.tmpl", "lm_head_bitplane", P0=th - 1, P1=th, P2=kname, P3=th)
