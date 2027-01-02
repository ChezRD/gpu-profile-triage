from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_repack(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    mode = str(plan["quant"])
    threads = int(cand["threads"])
    n_def = int(plan.get("n_dim") or 256)
    k_def = int(plan.get("k_dim") or (256 if mode == "q8_inplace_xpose" else 512))
    w_cta = max(1, threads // 32)
    head = rf'''
static inline double host_e4m3_f64(uint32_t b) {{
    uint32_t s = b & 0x80u, e = (b >> 3u) & 0xFu, m = b & 7u;
    if (e == 0u) return (s ? -1.0 : 1.0) * static_cast<double>(m) / 512.0;
    if (e == 15u && m == 7u) return 0.0;
    return (s ? -1.0 : 1.0) * std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
}}
int main(int argc, char** argv) {{
    int N = {n_def}, K = {k_def}, iters = 10;
    bool plant_fault = false;
    for (int i = 1; i < argc; ++i) {{
        if ((!std::strcmp(argv[i], "--n") || !std::strcmp(argv[i], "--N")) && i + 1 < argc) N = std::atoi(argv[++i]);
        else if ((!std::strcmp(argv[i], "--k") || !std::strcmp(argv[i], "--K")) && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    uint64_t rng = 0x2468ACE013579BDFULL;
    cudaEvent_t e0, e1; CG_CK(cudaEventCreate(&e0)); CG_CK(cudaEventCreate(&e1));
    float best_ms = 1e30f;
'''
    if mode == "flat_k16b":
        body = rf'''
    int k_u4 = K / 16;
    std::vector<uint4> hSrc(static_cast<size_t>(N) * k_u4), hDst(static_cast<size_t>(N) * k_u4);
    for (auto& v : hSrc) {{ v.x = splitmix64(rng); v.y = splitmix64(rng); v.z = splitmix64(rng); v.w = splitmix64(rng); }}
    uint4 *dSrc = nullptr, *dDst = nullptr;
    CG_CK(cudaMalloc(&dSrc, hSrc.size() * 16)); CG_CK(cudaMalloc(&dDst, hDst.size() * 16));
    CG_CK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size() * 16, cudaMemcpyHostToDevice));
    dim3 grid((k_u4 + 15) / 16, (N + 15) / 16), block({threads});
    for (int it = 0; it < iters; ++it) {{
        CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dSrc, dDst, N, k_u4);
        CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CG_CK(cudaEventElapsedTime(&ms, e0, e1)); best_ms = std::fmin(best_ms, ms);
    }}
    CG_CK(cudaMemcpy(hDst.data(), dDst, hDst.size() * 16, cudaMemcpyDeviceToHost));
    if (plant_fault) hDst[0].x ^= 1u;
    for (int n = 0; n < N; ++n) for (int k = 0; k < k_u4; ++k) {{
        uint4 a = hSrc[static_cast<size_t>(n) * k_u4 + k], b = hDst[static_cast<size_t>(k) * N + n];
        if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {{ std::fprintf(stderr, "PARITY: FAIL flat_k16b\n"); return plant_fault ? 2 : 1; }}
    }}
    std::printf("PARITY: PASS exact bit-for-bit flat_k16b\n");
'''
    elif mode == "w8a8_g128":
        body = load_bench_tmpl("bench_repack_quant.cu.tmpl", "repack_flat_k16b", P0=w_cta, P1=w_cta, P2=threads, P3=kname)
    elif mode == "ozaki2_soa":
        body = load_bench_tmpl("bench_repack_quant.cu.tmpl", "repack_w8a8_g128", P0=w_cta, P1=w_cta, P2=threads, P3=kname)
    elif mode == "k5v5_split":
        body = load_bench_tmpl("bench_repack_quant.cu.tmpl", "repack_ozaki2_soa", P0=w_cta, P1=w_cta, P2=threads, P3=kname)
    elif mode == "tile_page4k":
        body = load_bench_tmpl("bench_repack_quant.cu.tmpl", "repack_k5v5_split", P0=kname, P1=threads)
    else:
        body = rf'''
    std::vector<int8_t> hOrig(static_cast<size_t>(N) * N), hGot(static_cast<size_t>(N) * N);
    for (auto& x : hOrig) x = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 251u) - 125);
    uint32_t* dMat = nullptr;
    CG_CK(cudaMalloc(&dMat, hOrig.size()));
    CG_CK(cudaMemcpy(dMat, hOrig.data(), hOrig.size(), cudaMemcpyHostToDevice));
    dim3 grid(N / 32, N / 32), block({threads});
    CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dMat, N);
    CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1));
    CG_CK(cudaEventElapsedTime(&best_ms, e0, e1));
    CG_CK(cudaMemcpy(hGot.data(), dMat, hGot.size(), cudaMemcpyDeviceToHost));
    if (plant_fault) hGot[1] = static_cast<int8_t>(hGot[1] ^ 0x20);
    for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {{
        if (hGot[static_cast<size_t>(r) * N + c] != hOrig[static_cast<size_t>(c) * N + r]) {{ std::fprintf(stderr, "PARITY: FAIL q8_inplace_xpose\n"); return plant_fault ? 2 : 1; }}
    }}
    std::printf("PARITY: PASS exact bit-for-bit q8_inplace_xpose\n");
'''
    return head + body + rf'''
    std::printf("BENCH: {kname} N=%d K=%d | %.3f ms\n", N, K, best_ms);
    return 0;
}}
'''


def _bench_nvfp4_fp8(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    op = str(plan["op"])
    q = str(plan["quant"])
    threads = int(cand["threads"])
    m_def = int(plan.get("m_dim") or 32)
    n_def = int(plan.get("n_dim") or 256)
    k_def = int(plan.get("k_dim") or 512)
    mode_map = {
        ("gemv", "nvfp4"): 0, ("gemv", "mxfp8"): 1, ("gemv", "fp8_e4m3_b128"): 2, ("gemv", "fp8_e5m2_b128"): 3,
        ("imma", "nvfp4_k16"): 4, ("imma", "nvfp4_qmma"): 5, ("imma", "mxfp8"): 6,
        ("imma", "fp8_e4m3_b128"): 7, ("imma", "fp8_e5m2_b128"): 8,
        ("imma", "nvfp4_2limb_f16"): 9, ("imma", "nvfp4_macro128"): 10,
    }
    mid = mode_map[(op, q)]
    if (op, q) == ("imma", "fp8_e4m3_b128") and str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
        bm_fp8 = int(cand["bm"])
        launch = f"{kname}<<<dim3((N+127)/128, (M+{bm_fp8-1})/{bm_fp8}), dim3(256)>>>(reinterpret_cast<const uint32_t*>(dXe8), reinterpret_cast<const uint32_t*>(dW), dSa, dWsc, dRq, dRs, dOq, dOs, mix_sc, M, N, K);"
        return load_bench_tmpl("bench_repack_quant.cu.tmpl", "nvfp4_k16_i8_quant", P0=m_def, P1=n_def, P2=k_def, P3=launch, P4=2)
    if (op, q) == ("imma", "nvfp4_k16") and str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
        bm_nv = int(cand["bm"])
        launch = f"{kname}<<<dim3((N+127)/128, (M+{bm_nv-1})/{bm_nv}), dim3(256)>>>(dX, dW, dSa, dRq, dRs, dOq, dOs, mix_sc, t_sc, M, N, K);"
        return load_bench_tmpl("bench_repack_quant.cu.tmpl", "nvfp4_k16_i8_quant", P0=m_def, P1=n_def, P2=k_def, P3=launch, P4=0)
    if (op, q) == ("gemv", "nvfp4") and str(plan.get("io_dtype") or cand.get("io_dtype") or "fp32") == "i8_ue8m7":
        launch = f"{kname}<<<dim3(N/128), dim3({threads})>>>(dW, dXf, dRq, dRs, dOq, dOs, mix_sc, t_sc, N, K);"
        return load_bench_tmpl("bench_repack_quant.cu.tmpl", "nvfp4_k16_i8_quant", P0=1, P1=n_def, P2=k_def, P3=launch, P4=1)
    if mid == 0:
        launch = f"{kname}<<<dim3((N+{threads//32}-1)/{threads//32}), dim3({threads})>>>(dW, dXf, dY, t_sc, N, K);"
    elif mid in (1, 2, 3):
        launch = f"{kname}<<<dim3((N+{threads//32}-1)/{threads//32}), dim3({threads})>>>(reinterpret_cast<const uint32_t*>(dW), dSc, dXf, dY, N, K);"
    elif mid in (4, 10):
        launch = f"{kname}<<<dim3((N+63)/64, (M+31)/32), dim3(256)>>>(dXi8, dW, dSa, dY, t_sc, M, N, K);"
    elif mid == 9:
        launch = f"{kname}<<<dim3((N+15)/16, 1), dim3(256)>>>(dXm, dW, dY, t_sc, M, N, K);"
    elif mid == 5:
        launch = f"{kname}<<<dim3((N+63)/64, (M+127)/128), dim3(256)>>>(dXe8, dW, dSa, dY, t_sc, M, N, K);"
    else:
        launch = f"{kname}<<<dim3((N+63)/64, (M+31)/32), dim3(256)>>>(reinterpret_cast<const uint32_t*>(dXe8), reinterpret_cast<const uint32_t*>(dW), dSa, dSc, dY, M, N, K);"
    return load_bench_tmpl("bench_repack_quant.cu.tmpl", "nvfp4_fp8_quant", P0=m_def, P1=n_def, P2=k_def, P3=mid, P4=launch, P5=op, P6=q, P7=op, P8=q, P9=launch, P10=kname)
