from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_rung_isa(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan["quant"])
    th = int(cand["threads"])
    w_cta = th // 32
    m_def = int(plan.get("m_dim") or (16 if q == "bmma_168256_and" else 4))
    n_def = int(plan.get("n_dim") or 64)
    k_def = int(plan.get("k_dim") or 256)
    if q == "bmma_168256_and":
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_dp4a_4row", P0=m_def, P1=n_def, P2=k_def, P3=th, P4=kname)
    if q in ("dp4a_4row", "transposed_imma_s8"):
        grid_expr = f"dim3(((N + 3) / 4 + {w_cta - 1}) / {w_cta}, M), dim3({th})" if q == "dp4a_4row" else f"dim3((N + 63) / 64, (M + 31) / 32), dim3({th})"
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_hmma_884", P0=m_def, P1=n_def, P2=k_def, P3=kname, P4=grid_expr, P5=q)
    if q in ("hmma_884", "imma_8816_s8"):
        grid_expr = f"dim3((N + 63) / 64, (M + 63) / 64), dim3({th})" if q == "hmma_884" else f"dim3((N + 63) / 64, (M + 31) / 32), dim3({th})"
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_imma_8816", P0=kname, P1=grid_expr, P2=q)
    if q == "imma_8832_s4":
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_imma_8832_s4", P0=kname, P1=th)
    if q == "bmma_88128_xor":
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_bmma_88128", P0=kname, P1=th)
    if q in ("wgmma_fp8_ws", "wgmma_s8_tma"):
        is_fp8 = 1 if q == "wgmma_fp8_ws" else 0
        rng_decl = "" if is_fp8 else "uint64_t rng = 0x90A01234ULL;\n    "
        init_expr = "0x38u" if is_fp8 else "static_cast<uint8_t>(static_cast<int8_t>((splitmix64(rng) % 7u) - 3))"
        call_args = "dX, dW" if is_fp8 else "reinterpret_cast<int8_t*>(dX), reinterpret_cast<int8_t*>(dW)"
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_bmma_168256", P0=rng_decl, P1=init_expr, P2=init_expr, P3=kname, P4=th, P5=call_args, P6=q)
    if q == "tcgen05_s8_tma":
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_wgmma", P0=kname, P1=th)
    if q in ("tcgen05_utcimma", "tcgen05_utcomma_fp4"):
        if q == "tcgen05_utcomma_fp4" and str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
            return load_bench_tmpl("bench_rung_isa.cu.tmpl", "rung_isa_tcgen05_i8", P0=kname, P1=th, P2=q)
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_tcgen05", P0=kname, P1=th, P2=q)
    if q in ("omma_sf_nvfp4", "omma_sf_mxfp4"):
        sf_hex = "0x38383838u" if q == "omma_sf_nvfp4" else "0x7F7F7F7Fu"
        if str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
            return load_bench_tmpl("bench_rung_isa.cu.tmpl", "rung_isa_omma_sf_i8", P0=kname, P1=th, P2=q, P3=sf_hex)
        return load_bench_tmpl("bench_gemm.cu.tmpl", "rung_isa_omma_sf", P0=sf_hex, P1=sf_hex, P2=kname, P3=th, P4=q)
    raise ValueError(f"Unsupported rung_isa quant `{q}` for bench harness")
