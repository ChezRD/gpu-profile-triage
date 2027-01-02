"""CPU FP64 parity + `--plant-fault` harness emitters for embed, sample, spec_ctrl, layernorm_quant, and residual_bias_cast."""
from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_embed(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    io_dtype = str(cand.get("io_dtype") or plan.get("io_dtype") or "fp32")
    threads = int(cand["threads"])
    d_def = max(256, int(plan.get("k_dim") or 256))
    if d_def % 256 != 0:
        d_def = ((d_def + 255) // 256) * 256
    out_decl = (
        "float* dY = nullptr; CG_CK(cudaMalloc(&dY, M * D * 4));"
        if io_dtype == "fp32"
        else (
            "uint2* dY = nullptr; CG_CK(cudaMalloc(&dY, M * (D / 4) * 8));"
            if io_dtype == "i16_ue8m7"
            else "uint32_t* dY = nullptr; CG_CK(cudaMalloc(&dY, M * (D / 4) * 4));"
        )
    )
    copy_back = (
        "std::vector<float> hYf(M * D); CG_CK(cudaMemcpy(hYf.data(), dY, M * D * 4, cudaMemcpyDeviceToHost)); if (pf) hYf[0] += 1.5f;"
        if io_dtype == "fp32"
        else (
            "std::vector<int16_t> hYq(M * D); std::vector<uint16_t> hYs(M * nGrp); "
            "CG_CK(cudaMemcpy(hYq.data(), dY, M * D * 2, cudaMemcpyDeviceToHost)); "
            "CG_CK(cudaMemcpy(hYs.data(), dSc, M * nGrp * 2, cudaMemcpyDeviceToHost)); if (pf) hYs[0] ^= 0x0400u;"
            if io_dtype == "i16_ue8m7"
            else "std::vector<int8_t> hYq(M * D); std::vector<uint16_t> hYs(M * nGrp); "
            "CG_CK(cudaMemcpy(hYq.data(), dY, M * D, cudaMemcpyDeviceToHost)); "
            "CG_CK(cudaMemcpy(hYs.data(), dSc, M * nGrp * 2, cudaMemcpyDeviceToHost)); if (pf) hYs[0] ^= 0x0400u;"
        )
    )
    got_expr = (
        "static_cast<double>(hYf[r * D + c])"
        if io_dtype == "fp32"
        else "static_cast<double>(hYq[r * D + c]) * static_cast<double>(ue8m7_f32_h(hYs[r * nGrp + (c / 128)]))"
    )
    tol = "1e-3" if io_dtype == "fp32" else ("2e-3" if io_dtype == "i16_ue8m7" else "2e-2")
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "embed_quant_lookup", P0=d_def, P1=out_decl, P2="4" if io_dtype == "fp32" else ("2" if io_dtype == "i16_ue8m7" else "1"), P3=kname, P4=threads, P5=copy_back, P6=got_expr, P7=tol, P8=io_dtype)


def _bench_sample(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    threads = int(cand["threads"])
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "sample_topkp_minp", P0=kname, P1=threads, P2=kname, P3=threads, P4=kname, P5=threads, P6=kname, P7=threads, P8=kname, P9=threads, P10=kname, P11=threads, P12=kname, P13=threads, P14=(10, 20, 30, 40), P15=(50, 60), P16=kname, P17=threads, P18=(10, 20, 30, 40), P19=(10, 20, 30), P20=kname, P21=threads, P22=(10, 20, 30), P23=kname, P24=threads, P25=kname, P26=threads, P27=kname, P28=threads)


def _bench_spec_ctrl(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    threads = int(cand["threads"])
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "spec_accept_reject", P0=kname, P1=threads, P2=kname, P3=threads)


def _bench_layernorm_quant(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    d_def = int(plan.get("k_dim") or 256)
    m_def = int(plan.get("m_dim") or 16)
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "layernorm_quant", P0=m_def, P1=d_def, P2=kname, P3=int(cand['threads']))


def _bench_residual_bias_cast(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    d_def = max(128, int(plan.get("k_dim") or 256))
    if d_def % 128 != 0:
        d_def = ((d_def + 127) // 128) * 128
    m_def = int(plan.get("m_dim") or 16)
    return load_bench_tmpl("bench_norm_epi.cu.tmpl", "residual_bias_cast", P0=m_def, P1=d_def, P2=kname, P3=int(cand['threads']), P4=kname, P5=int(cand['threads']))


def _bench_embed_sample_spec(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    op = str(plan["op"])
    if op == "embed":
        return _bench_embed(plan, cand, kname)
    if op == "sample":
        return _bench_sample(plan, cand, kname)
    if op == "spec_ctrl":
        return _bench_spec_ctrl(plan, cand, kname)
    raise ValueError(f"Unsupported op `{op}` for embed/sample/spec_ctrl bench harness")
