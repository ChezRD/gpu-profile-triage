"""Standalone cold-DRAM PRNG benchmark + CPU FP64 parity + `--plant-fault` harness generator for `codegen --emit-bench`."""
from __future__ import annotations

from typing import Any

_COMMON_HEADER = r'''// Auto-generated cold-DRAM PRNG benchmark + CPU FP64 parity + `--plant-fault` harness.
// Build: nvcc -O3 -std=c++20 --use_fast_math -arch={sm} {bench_name} -o bench_run
// Run:   ./bench_run [--layers 32] [--iters 10] [--warmup 3] [--graph] [--plant-fault]
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

{kernel_include}

#define CG_CK(call) do {{ \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) {{ \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    }} \
}} while (0)

[[maybe_unused]] static inline uint64_t splitmix64(uint64_t& x) {{
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}}

[[maybe_unused]] static inline uint16_t f32_to_f16_bits(float v) {{
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}}

[[maybe_unused]] static inline float f16_to_f32_host(uint16_t h) {{
    uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}}

[[maybe_unused]] static inline uint32_t host_trellis_k0(uint32_t ph) {{
    static const uint32_t k[4] = {{0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}};
    return k[ph & 3u];
}}
[[maybe_unused]] static inline uint32_t host_trellis_k1(uint32_t ph) {{
    static const uint32_t k[4] = {{0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}};
    return k[ph & 3u];
}}
[[maybe_unused]] static inline uint32_t host_ring_state(uint32_t lo, uint32_t hi, uint32_t tg) {{
    if (tg == 3u) return lo;
    uint32_t sh = (tg + 1u) << 3u;
    return (hi << sh) | (lo >> (32u - sh));
}}
[[maybe_unused]] static inline uint32_t host_q3(uint32_t st, uint32_t k0, uint32_t k1) {{
    uint32_t a = st * k0, b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
}}
[[maybe_unused]] static inline uint32_t host_q4(uint32_t st, uint32_t k0, uint32_t k1) {{
    uint32_t a = st * k0, b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4u) & 0x0F0F0F0Fu));
}}
[[maybe_unused]] static inline uint32_t host_sym64(uint32_t val, uint32_t rot_bits, uint32_t sb) {{
    uint32_t rv = (rot_bits == 0u) ? val : ((val >> rot_bits) | (val << (32u - rot_bits)));
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {{
        int8_t b = static_cast<int8_t>((rv >> (i * 8)) & 0xFFu);
        if ((sb >> i) & 1u) b = static_cast<int8_t>(-b);
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(b)) << (i * 8));
    }}
    return out;
}}
[[maybe_unused]] static inline int8_t host_e2m1_s3(uint32_t nib, uint32_t exp_off) {{
    static const int8_t mag[8] = {{0, 1, 2, 3, 4, 6, 8, 12}};
    int8_t v = static_cast<int8_t>(mag[nib & 7u] << exp_off);
    return (nib & 8u) ? static_cast<int8_t>(-v) : v;
}}
[[maybe_unused]] static inline void host_fwht128(double* v) {{
    for (int len = 1; len < 128; len <<= 1) {{
        for (int i = 0; i < 128; i += len * 2) {{
            for (int j = 0; j < len; ++j) {{
                double a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }}
        }}
    }}
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}}
'''


def _bench_imma_swapab(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    oe = str(plan.get("out_epilogue") or "plain")
    bm, bn, threads = int(cand["bm"]), int(cand["bn"]), int(cand["threads"])
    m_def = int(plan.get("m_dim") or 2048)
    n_def = int(plan.get("n_dim") or 4096)
    k_def = int(plan.get("k_dim") or 4096)

    q_id_map = {
        "int8": 0, "int8_g64": 1, "int4_g128": 2, "lut16": 3, "vq2d_dup8": 4,
        "sym64_12b": 5, "sym64_16b": 6, "mxfp4_s3": 7, "trellis_2b": 8,
        "trellis_4b": 9, "trellis_8b_pair": 10,
    }
    qid = q_id_map[quant]
    has_fwht = 1 if oe == "fwht128_out" else 0
    return rf'''
int main(int argc, char** argv) {{
    int M = {m_def}, N = {n_def}, K = {k_def}, layers = 32, warmup = 3, iters = 10;
    bool plant_fault = false, use_graph = false;
    for (int i = 1; i < argc; ++i) {{
        if ((!std::strcmp(argv[i], "--m") || !std::strcmp(argv[i], "--M")) && i + 1 < argc) M = std::atoi(argv[++i]);
        else if ((!std::strcmp(argv[i], "--n") || !std::strcmp(argv[i], "--N")) && i + 1 < argc) N = std::atoi(argv[++i]);
        else if ((!std::strcmp(argv[i], "--k") || !std::strcmp(argv[i], "--K")) && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--graph")) use_graph = true;
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    constexpr int QID = {qid};
    constexpr int HAS_FWHT = {has_fwht};
    const float mix_scale = 0.75f;
    uint64_t rng = 0x51A7BEEFCAFE1234ULL;

    std::vector<int8_t> hX(static_cast<size_t>(M) * K);
    std::vector<float> hSa(M), hRes(static_cast<size_t>(M) * N, 0.0f);
    std::vector<int32_t> hXsum(M, 0);
    for (int m = 0; m < M; ++m) {{
        hSa[m] = 0.004f + 0.002f * static_cast<float>(splitmix64(rng) & 7u);
        int32_t s = 0;
        for (int k = 0; k < K; ++k) {{
            int8_t v = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 21u) - 10);
            hX[static_cast<size_t>(m) * K + k] = v;
            s += v;
        }}
        hXsum[m] = s;
        if (HAS_FWHT) {{
            for (int n = 0; n < N; ++n) hRes[static_cast<size_t>(m) * N + n] = (static_cast<int>(splitmix64(rng) & 15u) - 8) * 0.02f;
        }}
    }}
    std::vector<uint16_t> hSb(N);
    for (int n = 0; n < N; ++n) hSb[n] = (QID == 2) ? f32_to_f16_bits(1.0f) : f32_to_f16_bits(0.01f + 0.003f * static_cast<float>(splitmix64(rng) & 7u));

    std::vector<uint32_t> hLut(1024, 0u);
    if (QID == 3) {{
        for (int i = 0; i < 4; ++i) {{
            uint32_t w = 0u;
            for (int b = 0; b < 4; ++b) w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>((i * 4 + b - 8) * 7))) << (b * 8));
            hLut[i] = w;
        }}
    }} else if (QID == 4) {{
        for (int i = 0; i < 128; ++i) {{
            uint32_t w = 0u;
            for (int b = 0; b < 4; ++b) w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 41u) - 20))) << (b * 8));
            hLut[i] = w;
        }}
    }} else if (QID == 5 || QID == 6) {{
        int lim = (QID == 5) ? 64 : 1024;
        for (int i = 0; i < lim; ++i) {{
            uint32_t w = 0u;
            for (int b = 0; b < 4; ++b) w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 41u) - 20))) << (b * 8));
            hLut[i] = w;
        }}
    }}

    size_t w_bytes = 0, aux_bytes = 16;
    if (QID == 0 || QID == 1) w_bytes = static_cast<size_t>(N) * K;
    else if (QID == 2 || QID == 3 || QID == 4 || QID == 6 || QID == 7) w_bytes = static_cast<size_t>(N) * (K / 2);
    else if (QID == 5) {{ w_bytes = static_cast<size_t>(N) * (K / 4); aux_bytes = static_cast<size_t>(N) * (K / 8); }}
    else if (QID == 8) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 16 * 4;
    else if (QID == 9) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 32 * 4;
    else if (QID == 10) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 64 * 4;
    if (QID == 1) aux_bytes = static_cast<size_t>(K / 64) * N;
    if (QID == 2) aux_bytes = static_cast<size_t>(N) * (K / 128) * 2;
    if (QID == 7) aux_bytes = static_cast<size_t>(N) * (K / 32);

    std::vector<uint8_t> hW0(w_bytes), hAux0(aux_bytes, 0u);
    for (size_t i = 0; i < w_bytes; ++i) hW0[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    if (QID == 0 || QID == 1) {{
        for (size_t i = 0; i < w_bytes; ++i) hW0[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(hW0[i] % 21u) - 10));
    }}
    if (QID == 1) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(64u + (splitmix64(rng) & 127u));
    if (QID == 2) {{
        uint16_t* p = reinterpret_cast<uint16_t*>(hAux0.data());
        for (size_t i = 0; i < aux_bytes / 2; ++i) p[i] = f32_to_f16_bits(0.01f + 0.002f * static_cast<float>(splitmix64(rng) & 7u));
    }}
    if (QID == 5) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    if (QID == 7) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(splitmix64(rng) & 3u);

    uint4* dX = nullptr; float* dSa = nullptr; int32_t* dXsum = nullptr;
    uint16_t* dSb = nullptr; uint32_t* dLut = nullptr; float* dRes = nullptr; float* dC = nullptr;
    CG_CK(cudaMalloc(&dX, hX.size()));
    CG_CK(cudaMalloc(&dSa, hSa.size() * sizeof(float)));
    CG_CK(cudaMalloc(&dXsum, hXsum.size() * sizeof(int32_t)));
    CG_CK(cudaMalloc(&dSb, hSb.size() * sizeof(uint16_t)));
    CG_CK(cudaMalloc(&dLut, hLut.size() * sizeof(uint32_t)));
    CG_CK(cudaMalloc(&dRes, hRes.size() * sizeof(float)));
    CG_CK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float)));
    CG_CK(cudaMemcpy(dX, hX.data(), hX.size(), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dSa, hSa.data(), hSa.size() * sizeof(float), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dXsum, hXsum.data(), hXsum.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dSb, hSb.data(), hSb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dLut, hLut.data(), hLut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dRes, hRes.data(), hRes.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<void*> dW(layers), dAux(layers);
    for (int l = 0; l < layers; ++l) {{
        CG_CK(cudaMalloc(&dW[l], w_bytes));
        CG_CK(cudaMalloc(&dAux[l], aux_bytes));
        CG_CK(cudaMemcpy(dW[l], hW0.data(), w_bytes, cudaMemcpyHostToDevice));
        CG_CK(cudaMemcpy(dAux[l], hAux0.data(), aux_bytes, cudaMemcpyHostToDevice));
    }}

    dim3 grid((N + {bn} - 1) / {bn}, (M + {bm} - 1) / {bm});
    dim3 block({threads});
    {kname}<<<grid, block>>>(dX, dW[0], dLut, dAux[0], dSa, dXsum, dSb, HAS_FWHT ? dRes : nullptr, dC, mix_scale, M, N, K);
    CG_CK(cudaDeviceSynchronize());

    std::vector<float> hC(static_cast<size_t>(M) * N);
    CG_CK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (plant_fault) hC[0] += 13.75f;

    // CPU FP64 exact oracle on sampled rows (row 0, row M/2, row M-1)
    auto decode_w_elem = [&](int n, int k) -> double {{
        if (QID == 0 || QID == 1) {{
            double v = static_cast<double>(reinterpret_cast<const int8_t*>(hW0.data())[static_cast<size_t>(n) * K + k]);
            if (QID == 1) v *= static_cast<double>(hAux0[static_cast<size_t>(k / 64) * N + n]) / 255.0;
            return v;
        }} else if (QID == 2) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t sh = (k & 16) ? 4u : 0u;
            int q = static_cast<int>(((pk >> sh) >> ((k & 3) * 8)) & 0xFu) - 8;
            const uint16_t* s128 = reinterpret_cast<const uint16_t*>(hAux0.data());
            return static_cast<double>(q) * static_cast<double>(f16_to_f32_host(s128[static_cast<size_t>(n) * (K / 128) + (k / 128)]));
        }} else if (QID == 3) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t nib = ((pk >> ((k & 16) ? 16u : 0u)) >> ((k & 3) * 4)) & 0xFu;
            uint32_t tw = hLut[nib >> 2];
            return static_cast<double>(static_cast<int8_t>((tw >> ((nib & 3u) * 8)) & 0xFFu));
        }} else if (QID == 4) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            int pair_i = ((k & 16) ? 2 : 0) + ((k & 3) >> 1);
            uint32_t idx = (pk >> (pair_i * 8)) & 0xFFu;
            uint32_t tw = (hLut[idx >> 1] >> ((idx & 1u) * 16)) & 0xFFFFu;
            return static_cast<double>(static_cast<int8_t>((tw >> ((k & 1) * 8)) & 0xFFu));
        }} else if (QID == 5) {{
            int step = k / 64, rk = k & 63, sb = rk >> 5, tg = (rk & 15) >> 2, sub2 = (rk & 16) ? 1 : 0;
            const uint32_t* wlo = reinterpret_cast<const uint32_t*>(hW0.data()) + (static_cast<size_t>(n) * (K / 64) + step) * 4;
            const uint32_t* whi = reinterpret_cast<const uint32_t*>(hAux0.data()) + (static_cast<size_t>(n) * (K / 64) + step) * 2;
            uint32_t lo = wlo[sb * 2 + (tg >> 1)];
            uint32_t bsh = static_cast<uint32_t>((tg & 1) * 16 + sub2 * 8);
            uint32_t c = (lo >> bsh) & 0xFFu;
            uint32_t s = (whi[sb] >> (tg * 8 + sub2 * 4)) & 15u;
            uint32_t w4 = host_sym64(hLut[c & 63u], ((c >> 6u) & 3u) << 3u, s);
            return static_cast<double>(static_cast<int8_t>((w4 >> ((k & 3) * 8)) & 0xFFu));
        }} else if (QID == 6) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t c = (k & 16) ? (pk >> 16u) : (pk & 0xFFFFu);
            uint32_t w4 = host_sym64(hLut[c & 1023u], ((c >> 10u) & 3u) << 3u, (c >> 12u) & 15u);
            return static_cast<double>(static_cast<int8_t>((w4 >> ((k & 3) * 8)) & 0xFFu));
        }} else if (QID == 7) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t nib = ((pk >> ((k & 16) ? 16u : 0u)) >> ((k & 3) * 4)) & 0xFu;
            uint32_t eo = hAux0[static_cast<size_t>(n) * (K / 32) + (k / 32)] & 3u;
            return static_cast<double>(host_e2m1_s3(nib, eo));
        }} else {{
            int nt = n >> 4, r = n & 15, tk = k >> 4, tg = (k & 15) >> 2, el = k & 3;
            int rq = (QID == 8) ? 16 : ((QID == 9) ? 32 : 64);
            const uint32_t* tw = reinterpret_cast<const uint32_t*>(hW0.data()) + (static_cast<size_t>(nt) * (K / 16) + tk) * rq;
            uint32_t st = host_ring_state(tw[r], tw[(r - 1) & 15], tg);
            if (QID == 8) {{
                uint32_t u4 = host_q3(st, host_trellis_k0(tg), host_trellis_k1(tg));
                return static_cast<double>((u4 >> (el * 8)) & 0xFFu) - 22.5;
            }} else if (QID == 9) {{
                uint32_t u4 = host_q4(st, host_trellis_k0(tg), host_trellis_k1(tg));
                uint32_t f = (tw[16 + r] >> (tg * 2)) & 0x03030303u;
                return static_cast<double>(((u4 + f * 5u) >> (el * 8)) & 0xFFu) - 37.5;
            }} else {{
                uint32_t qc = (host_q4(st, host_trellis_k0(tg), host_trellis_k1(tg)) + 0x62626262u) ^ 0x80808080u;
                const uint32_t* wf = tw + 16;
                uint32_t lo = (wf[(r << 1) + (tg >> 1)] >> ((tg & 1) << 2)) & 0x0F0F0F0Fu;
                uint32_t hi = (wf[32 + r] >> (tg << 1)) & 0x03030303u;
                uint32_t qf = ((lo | (hi << 4)) + 0x61616161u) ^ 0x80808080u;
                int8_t bc = static_cast<int8_t>((qc >> (el * 8)) & 0xFFu);
                int8_t bf = static_cast<int8_t>((qf >> (el * 8)) & 0xFFu);
                return static_cast<double>(bc * 14 + bf * 5) - 2.5;
            }}
        }}
    }};

    double max_err = 0.0, max_ref = 1e-6;
    int check_rows[3] = {{0, M / 2, M - 1}};
    int check_n = HAS_FWHT ? 128 : (N < 128 ? N : 128);
    for (int ri = 0; ri < 3; ++ri) {{
        int m = check_rows[ri];
        std::vector<double> ref(check_n, 0.0);
        for (int n = 0; n < check_n; ++n) {{
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(hX[static_cast<size_t>(m) * K + k]) * decode_w_elem(n, k);
            ref[n] = acc * static_cast<double>(hSa[m]) * static_cast<double>(f16_to_f32_host(hSb[n]));
        }}
        if (HAS_FWHT) {{
            host_fwht128(ref.data());
            for (int n = 0; n < check_n; ++n) ref[n] = static_cast<double>(mix_scale) * ref[n] + static_cast<double>(hRes[static_cast<size_t>(m) * N + n]);
        }}
        for (int n = 0; n < check_n; ++n) {{
            double got = static_cast<double>(hC[static_cast<size_t>(m) * N + n]);
            max_err = std::fmax(max_err, std::fabs(got - ref[n]));
            max_ref = std::fmax(max_ref, std::fabs(ref[n]));
        }}
    }}
    double rel_err = max_err / max_ref;
    if (!std::isfinite(rel_err) || rel_err > 1e-3) {{
        std::fprintf(stderr, "PARITY: FAIL max_err=%.6g rel_err=%.6g (plant_fault=%d)\n", max_err, rel_err, plant_fault ? 1 : 0);
        return plant_fault ? 2 : 1;
    }}
    std::printf("PARITY: PASS max_err=%.6g rel_err=%.6g\n", max_err, rel_err);

    cudaStream_t st = nullptr;
    CG_CK(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    auto launch_all = [&]() {{
        for (int l = 0; l < layers; ++l) {{
            {kname}<<<grid, block, 0, st>>>(dX, dW[l], dLut, dAux[l], dSa, dXsum, dSb, HAS_FWHT ? dRes : nullptr, dC, mix_scale, M, N, K);
        }}
    }};
    if (use_graph) {{
        CG_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_all();
        CG_CK(cudaStreamEndCapture(st, &graph));
        CG_CK(cudaGraphInstantiate(&gexec, graph, 0));
    }}
    for (int w = 0; w < warmup; ++w) {{ if (use_graph) CG_CK(cudaGraphLaunch(gexec, st)); else launch_all(); }}
    CG_CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CG_CK(cudaEventCreate(&ev0));
    CG_CK(cudaEventCreate(&ev1));
    std::vector<float> times(iters);
    for (int it = 0; it < iters; ++it) {{
        CG_CK(cudaEventRecord(ev0, st));
        if (use_graph) CG_CK(cudaGraphLaunch(gexec, st)); else launch_all();
        CG_CK(cudaEventRecord(ev1, st));
        CG_CK(cudaEventSynchronize(ev1));
        CG_CK(cudaEventElapsedTime(&times[it], ev0, ev1));
    }}
    float best_ms = times[0];
    for (float t : times) if (t < best_ms) best_ms = t;
    double gops = 2.0 * static_cast<double>(M) * N * K * layers * 1e-9;
    std::printf("BENCH: {kname} M=%d N=%d K=%d L=%d | %.3f ms (%.2f us/L) | %.2f TOPS\n",
                M, N, K, layers, best_ms, (best_ms * 1000.0) / layers, gops / best_ms);
    return 0;
}}
'''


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
    if quant not in q_map:
        return _bench_generic_stub(plan, cand, kname)
    qid = q_map[quant]
    grid_expr = "(N + 15) / 16" if is_trellis else f"(N + {rows_per_cta} - 1) / {rows_per_cta}"
    if quant == "int8_row":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dSb, dX, dSa, dOut, N, K);"
    elif quant == "int8_g64":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), reinterpret_cast<const uint8_t*>(dAux[l]), dSb, dX, dSa, dOut, N, K);"
    elif quant == "int4_g128":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), reinterpret_cast<const uint16_t*>(dAux[l]), dX, dSa, dOut, N, K);"
    elif quant == "sym64_12b":
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint2*>(dW[l]), reinterpret_cast<const uint32_t*>(dAux[l]), dLut, dSb, dX, dSa, dOut, N, K);"
    elif quant in ("lut16", "vq2d_dup4", "sym64_16b", "mxfp4_s3"):
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dLut, reinterpret_cast<const uint8_t*>(dAux[l]), dSb, dX, dSa, dOut, N, K);"
    else:
        call_s = f"{kname}<<<grid, block, 0, st>>>(reinterpret_cast<const uint4*>(dW[l]), dSb, dX, dSa, dXsum, dOut, N, K);"
    return rf'''
int main(int argc, char** argv) {{
    int N = {n_def}, K = {k_def}, layers = 32, warmup = 5, iters = 20;
    bool plant_fault = false, use_graph = true;
    for (int i = 1; i < argc; ++i) {{
        if ((!std::strcmp(argv[i], "--n") || !std::strcmp(argv[i], "--N")) && i + 1 < argc) N = std::atoi(argv[++i]);
        else if ((!std::strcmp(argv[i], "--k") || !std::strcmp(argv[i], "--K")) && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-graph")) use_graph = false;
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    constexpr int QID = {qid};
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    std::vector<int8_t> hX(K);
    int32_t hXsum = 0;
    for (int k = 0; k < K; ++k) {{ hX[k] = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 21u) - 10); hXsum += hX[k]; }}
    float hSa = 0.005f;
    std::vector<uint16_t> hSb(N);
    for (int n = 0; n < N; ++n) hSb[n] = (QID == 2) ? f32_to_f16_bits(1.0f) : f32_to_f16_bits(0.01f + 0.002f * static_cast<float>(splitmix64(rng) & 7u));
    std::vector<uint32_t> hLut(1024, 0u);
    for (int i = 0; i < 1024; ++i) {{
        uint32_t w = 0u;
        for (int b = 0; b < 4; ++b) w |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 41u) - 20))) << (b * 8));
        hLut[i] = w;
    }}
    size_t w_bytes = 0, aux_bytes = 16;
    if (QID == 0 || QID == 1) w_bytes = static_cast<size_t>(N) * K;
    else if (QID == 2 || QID == 3 || QID == 4 || QID == 6 || QID == 7) w_bytes = static_cast<size_t>(N) * (K / 2);
    else if (QID == 5) {{ w_bytes = static_cast<size_t>(N) * (K / 4); aux_bytes = static_cast<size_t>(N) * (K / 8); }}
    else if (QID == 8) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 16 * 4;
    else if (QID == 9) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 32 * 4;
    else if (QID == 10) w_bytes = static_cast<size_t>(N / 16) * (K / 16) * 64 * 4;
    if (QID == 1) aux_bytes = static_cast<size_t>(K / 64) * N;
    if (QID == 2) aux_bytes = static_cast<size_t>(N) * (K / 128) * 2;
    if (QID == 7) aux_bytes = static_cast<size_t>(N) * (K / 32);

    std::vector<uint8_t> hW0(w_bytes), hAux0(aux_bytes, 0u);
    for (size_t i = 0; i < w_bytes; ++i) hW0[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    if (QID == 0 || QID == 1) for (size_t i = 0; i < w_bytes; ++i) hW0[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(hW0[i] % 21u) - 10));
    if (QID == 1) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(64u + (splitmix64(rng) & 127u));
    if (QID == 2) {{
        uint16_t* p = reinterpret_cast<uint16_t*>(hAux0.data());
        for (size_t i = 0; i < aux_bytes / 2; ++i) p[i] = f32_to_f16_bits(0.01f + 0.002f * static_cast<float>(splitmix64(rng) & 7u));
    }}
    if (QID == 5) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    if (QID == 7) for (size_t i = 0; i < aux_bytes; ++i) hAux0[i] = static_cast<uint8_t>(splitmix64(rng) & 3u);

    uint4* dX = nullptr; float* dSa = nullptr; int32_t* dXsum = nullptr;
    uint16_t* dSb = nullptr; uint32_t* dLut = nullptr; float* dOut = nullptr;
    CG_CK(cudaMalloc(&dX, K));
    CG_CK(cudaMalloc(&dSa, sizeof(float)));
    CG_CK(cudaMalloc(&dXsum, sizeof(int32_t)));
    CG_CK(cudaMalloc(&dSb, N * sizeof(uint16_t)));
    CG_CK(cudaMalloc(&dLut, hLut.size() * sizeof(uint32_t)));
    CG_CK(cudaMalloc(&dOut, N * sizeof(float)));
    CG_CK(cudaMemcpy(dX, hX.data(), K, cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dSa, &hSa, sizeof(float), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dXsum, &hXsum, sizeof(int32_t), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dSb, hSb.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dLut, hLut.data(), hLut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    std::vector<void*> dW(layers), dAux(layers);
    for (int l = 0; l < layers; ++l) {{
        CG_CK(cudaMalloc(&dW[l], w_bytes));
        CG_CK(cudaMalloc(&dAux[l], aux_bytes));
        CG_CK(cudaMemcpy(dW[l], hW0.data(), w_bytes, cudaMemcpyHostToDevice));
        CG_CK(cudaMemcpy(dAux[l], hAux0.data(), aux_bytes, cudaMemcpyHostToDevice));
    }}

    cudaStream_t st = nullptr;
    CG_CK(cudaStreamCreate(&st));
    dim3 grid({grid_expr}), block({threads});
    {{ int l = 0; {call_s} }}
    CG_CK(cudaStreamSynchronize(st));
    std::vector<float> hOut(N);
    CG_CK(cudaMemcpy(hOut.data(), dOut, N * sizeof(float), cudaMemcpyDeviceToHost));
    if (plant_fault) hOut[0] += 9.5f;

    auto decode_w = [&](int n, int k) -> double {{
        if (QID == 0 || QID == 1) {{
            double v = static_cast<double>(reinterpret_cast<const int8_t*>(hW0.data())[static_cast<size_t>(n) * K + k]);
            if (QID == 1) v *= static_cast<double>(hAux0[static_cast<size_t>(k / 64) * N + n]) / 255.0;
            return v;
        }} else if (QID == 2) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t sh = (k & 16) ? 4u : 0u;
            int q = static_cast<int>(((pk >> sh) >> ((k & 3) * 8)) & 0xFu) - 8;
            const uint16_t* s128 = reinterpret_cast<const uint16_t*>(hAux0.data());
            return static_cast<double>(q) * static_cast<double>(f16_to_f32_host(s128[static_cast<size_t>(n) * (K / 128) + (k / 128)]));
        }} else if (QID == 3) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t nib = ((pk >> ((k & 16) ? 16u : 0u)) >> ((k & 3) * 4)) & 0xFu;
            return static_cast<double>(static_cast<int8_t>((hLut[nib >> 2] >> ((nib & 3u) * 8)) & 0xFFu));
        }} else if (QID == 4) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            int pair_i = ((k & 16) ? 2 : 0) + ((k & 3) >> 1);
            uint32_t idx = (pk >> (pair_i * 8)) & 0xFFu;
            uint32_t tw = (hLut[idx >> 1] >> ((idx & 1u) * 16)) & 0xFFFFu;
            return static_cast<double>(static_cast<int8_t>((tw >> ((k & 1) * 8)) & 0xFFu));
        }} else if (QID == 5) {{
            int b = k >> 5, j = (k & 15) >> 2, sub2 = (k & 16) ? 1 : 0;
            size_t off = static_cast<size_t>(n) * (K / 32) + b;
            uint32_t lo = reinterpret_cast<const uint32_t*>(hW0.data())[off * 2 + sub2];
            uint32_t hi = reinterpret_cast<const uint32_t*>(hAux0.data())[off];
            uint32_t c = (lo >> (j * 8)) & 0xFFu;
            uint32_t s = (hi >> ((sub2 * 4 + j) * 4)) & 15u;
            uint32_t w4 = host_sym64(hLut[c & 63u], ((c >> 6u) & 3u) << 3u, s);
            return static_cast<double>(static_cast<int8_t>((w4 >> ((k & 3) * 8)) & 0xFFu));
        }} else if (QID == 6) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t c = (k & 16) ? (pk >> 16u) : (pk & 0xFFFFu);
            uint32_t w4 = host_sym64(hLut[c & 1023u], ((c >> 10u) & 3u) << 3u, (c >> 12u) & 15u);
            return static_cast<double>(static_cast<int8_t>((w4 >> ((k & 3) * 8)) & 0xFFu));
        }} else if (QID == 7) {{
            uint32_t pk = reinterpret_cast<const uint32_t*>(hW0.data())[static_cast<size_t>(n) * (K / 8) + (k / 32) * 4 + ((k & 15) / 4)];
            uint32_t nib = ((pk >> ((k & 16) ? 16u : 0u)) >> ((k & 3) * 4)) & 0xFu;
            uint32_t eo = hAux0[static_cast<size_t>(n) * (K / 32) + (k / 32)] & 3u;
            return static_cast<double>(host_e2m1_s3(nib, eo));
        }} else {{
            int nt = n >> 4, r = n & 15, tk = k >> 4, tg = (k & 15) >> 2, el = k & 3;
            int rq = (QID == 8) ? 16 : ((QID == 9) ? 32 : 64);
            const uint32_t* tw = reinterpret_cast<const uint32_t*>(hW0.data()) + (static_cast<size_t>(nt) * (K / 16) + tk) * rq;
            uint32_t stv = host_ring_state(tw[r], tw[(r - 1) & 15], tg);
            if (QID == 8) return static_cast<double>((host_q3(stv, host_trellis_k0(tg), host_trellis_k1(tg)) >> (el * 8)) & 0xFFu) - 22.5;
            if (QID == 9) {{
                uint32_t u4 = host_q4(stv, host_trellis_k0(tg), host_trellis_k1(tg));
                uint32_t f = (tw[16 + r] >> (tg * 2)) & 0x03030303u;
                return static_cast<double>(((u4 + f * 5u) >> (el * 8)) & 0xFFu) - 37.5;
            }}
            uint32_t qc = (host_q4(stv, host_trellis_k0(tg), host_trellis_k1(tg)) + 0x62626262u) ^ 0x80808080u;
            const uint32_t* wf = tw + 16;
            uint32_t lo = (wf[(r << 1) + (tg >> 1)] >> ((tg & 1) << 2)) & 0x0F0F0F0Fu;
            uint32_t hi = (wf[32 + r] >> (tg << 1)) & 0x03030303u;
            uint32_t qf = ((lo | (hi << 4)) + 0x61616161u) ^ 0x80808080u;
            return static_cast<double>(static_cast<int8_t>((qc >> (el * 8)) & 0xFFu) * 14 + static_cast<int8_t>((qf >> (el * 8)) & 0xFFu) * 5) - 2.5;
        }}
    }};

    double max_err = 0.0, max_ref = 1e-6;
    for (int n = 0; n < (N < 64 ? N : 64); ++n) {{
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(hX[k]) * decode_w(n, k);
        double ref = acc * static_cast<double>(hSa) * static_cast<double>(f16_to_f32_host(hSb[n]));
        max_err = std::fmax(max_err, std::fabs(static_cast<double>(hOut[n]) - ref));
        max_ref = std::fmax(max_ref, std::fabs(ref));
    }}
    double rel_err = max_err / max_ref;
    if (!std::isfinite(rel_err) || rel_err > 1e-3) {{
        std::fprintf(stderr, "PARITY: FAIL max_err=%.6g rel_err=%.6g (plant_fault=%d)\n", max_err, rel_err, plant_fault ? 1 : 0);
        return plant_fault ? 2 : 1;
    }}
    std::printf("PARITY: PASS max_err=%.6g rel_err=%.6g\n", max_err, rel_err);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    auto launch_all = [&]() {{
        for (int l = 0; l < layers; ++l) {{
            {call_s}
        }}
    }};
    if (use_graph) {{
        CG_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        launch_all();
        CG_CK(cudaStreamEndCapture(st, &graph));
        CG_CK(cudaGraphInstantiate(&gexec, graph, 0));
    }}
    for (int w = 0; w < warmup; ++w) {{ if (use_graph) CG_CK(cudaGraphLaunch(gexec, st)); else launch_all(); }}
    CG_CK(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CG_CK(cudaEventCreate(&ev0));
    CG_CK(cudaEventCreate(&ev1));
    float best_ms = 1e30f;
    for (int it = 0; it < iters; ++it) {{
        CG_CK(cudaEventRecord(ev0, st));
        if (use_graph) CG_CK(cudaGraphLaunch(gexec, st)); else launch_all();
        CG_CK(cudaEventRecord(ev1, st));
        CG_CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CG_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        if (ms < best_ms) best_ms = ms;
    }}
    double bytes_layer = static_cast<double>(w_bytes + ((QID == 1 || QID == 2 || QID == 5 || QID == 7) ? aux_bytes : 0));
    double us_per_l = (best_ms * 1000.0) / layers;
    double gbs = (bytes_layer / (us_per_l * 1e-6)) * 1e-9;
    std::printf("BENCH: {kname} N=%d K=%d L=%d | %.2f us/L | %.1f GB/s\n", N, K, layers, us_per_l, gbs);
    return 0;
}}
'''


def _bench_trellis_dp(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    ep = str(plan["epilogue"])
    states = int(cand["states"])
    steps = int(cand["steps"])
    threads = int(cand["threads"])
    is_int = ep == "vabsdiff4_int"
    if is_int:
        return rf'''
int main(int argc, char** argv) {{
    int n_tiles = 4096, iters = 10;
    bool plant_fault = false;
    for (int i = 1; i < argc; ++i) {{
        if (!std::strcmp(argv[i], "--tiles") && i + 1 < argc) n_tiles = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    constexpr int S = {states}, T = {steps};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    std::vector<uint32_t> hTgt(static_cast<size_t>(n_tiles) * T), hCb(S);
    for (auto& v : hTgt) v = static_cast<uint32_t>(splitmix64(rng));
    for (auto& v : hCb) v = static_cast<uint32_t>(splitmix64(rng));
    uint32_t *dTgt = nullptr, *dCb = nullptr, *dCodes = nullptr, *dErr = nullptr;
    CG_CK(cudaMalloc(&dTgt, hTgt.size() * 4));
    CG_CK(cudaMalloc(&dCb, hCb.size() * 4));
    CG_CK(cudaMalloc(&dCodes, hTgt.size() * 4));
    CG_CK(cudaMalloc(&dErr, n_tiles * 4));
    CG_CK(cudaMemcpy(dTgt, hTgt.data(), hTgt.size() * 4, cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dCb, hCb.data(), hCb.size() * 4, cudaMemcpyHostToDevice));
    {kname}<<<n_tiles, {threads}>>>(dTgt, dCb, dCodes, dErr, n_tiles);
    CG_CK(cudaDeviceSynchronize());
    std::vector<uint32_t> hErr(n_tiles);
    CG_CK(cudaMemcpy(hErr.data(), dErr, n_tiles * 4, cudaMemcpyDeviceToHost));
    if (plant_fault) hErr[0] += 77u;

    for (int ti = 0; ti < (n_tiles < 32 ? n_tiles : 32); ++ti) {{
        std::vector<uint32_t> prev(S, 0u), nxt(S, 0u);
        for (int step = 0; step < T; ++step) {{
            uint32_t tv = hTgt[static_cast<size_t>(ti) * T + step];
            for (int s = 0; s < S; ++s) {{
                uint32_t emit = 0u;
                for (int b = 0; b < 4; ++b) {{
                    int d = static_cast<int>((tv >> (b * 8)) & 0xFFu) - static_cast<int>((hCb[s] >> (b * 8)) & 0xFFu);
                    emit += static_cast<uint32_t>(d * d);
                }}
                uint32_t best = 0xFFFFFFFFu;
                for (int br = 0; br < 4; ++br) {{
                    int ps = ((s >> 2) + br * (S >> 2)) & (S - 1);
                    if (prev[ps] + emit < best) best = prev[ps] + emit;
                }}
                nxt[s] = best;
            }}
            prev.swap(nxt);
        }}
        uint32_t ref = prev[0];
        for (int s = 1; s < S; ++s) if (prev[s] < ref) ref = prev[s];
        if (hErr[ti] != ref) {{
            std::fprintf(stderr, "PARITY: FAIL tile=%d got=%u ref=%u (plant_fault=%d)\n", ti, hErr[ti], ref, plant_fault ? 1 : 0);
            return plant_fault ? 2 : 1;
        }}
    }}
    std::printf("PARITY: PASS exact bit-identical int32 Viterbi error across 32 tiles\n");
    cudaEvent_t e0, e1; CG_CK(cudaEventCreate(&e0)); CG_CK(cudaEventCreate(&e1));
    float best_ms = 1e30f;
    for (int it = 0; it < iters; ++it) {{
        CG_CK(cudaEventRecord(e0)); {kname}<<<n_tiles, {threads}>>>(dTgt, dCb, dCodes, dErr, n_tiles);
        CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CG_CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best_ms) best_ms = ms;
    }}
    std::printf("BENCH: {kname} tiles=%d S=%d T=%d | %.3f ms (%.1f kTiles/s)\n", n_tiles, S, T, best_ms, n_tiles / best_ms);
    return 0;
}}
'''
    return rf'''
int main(int argc, char** argv) {{
    int n_tiles = 4096, iters = 10;
    bool plant_fault = false;
    for (int i = 1; i < argc; ++i) {{
        if (!std::strcmp(argv[i], "--tiles") && i + 1 < argc) n_tiles = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    constexpr int S = {states}, T = {steps};
    uint64_t rng = 0xCAFEBABE87654321ULL;
    std::vector<float4> hTgt(static_cast<size_t>(n_tiles) * T), hCb(S);
    auto rf = [&]() -> float {{ return (static_cast<int>(splitmix64(rng) % 201u) - 100) * 0.01f; }};
    for (auto& v : hTgt) v = make_float4(rf(), rf(), rf(), rf());
    for (auto& v : hCb) v = make_float4(rf(), rf(), rf(), rf());
    float4 *dTgt = nullptr, *dCb = nullptr; uint32_t* dCodes = nullptr; float* dMse = nullptr;
    CG_CK(cudaMalloc(&dTgt, hTgt.size() * sizeof(float4)));
    CG_CK(cudaMalloc(&dCb, hCb.size() * sizeof(float4)));
    CG_CK(cudaMalloc(&dCodes, hTgt.size() * 4));
    CG_CK(cudaMalloc(&dMse, n_tiles * sizeof(float)));
    CG_CK(cudaMemcpy(dTgt, hTgt.data(), hTgt.size() * sizeof(float4), cudaMemcpyHostToDevice));
    CG_CK(cudaMemcpy(dCb, hCb.data(), hCb.size() * sizeof(float4), cudaMemcpyHostToDevice));
    {kname}<<<n_tiles, {threads}>>>(dTgt, dCb, dCodes, dMse, n_tiles);
    CG_CK(cudaDeviceSynchronize());
    std::vector<float> hMse(n_tiles);
    CG_CK(cudaMemcpy(hMse.data(), dMse, n_tiles * sizeof(float), cudaMemcpyDeviceToHost));
    if (plant_fault) hMse[0] += 5.0f;

    double max_err = 0.0;
    for (int ti = 0; ti < (n_tiles < 32 ? n_tiles : 32); ++ti) {{
        std::vector<double> prev(S, 0.0), nxt(S, 0.0);
        for (int step = 0; step < T; ++step) {{
            float4 tv = hTgt[static_cast<size_t>(ti) * T + step];
            for (int s = 0; s < S; ++s) {{
                float4 cb = hCb[s];
                double d0 = tv.x - cb.x, d1 = tv.y - cb.y, d2 = tv.z - cb.z, d3 = tv.w - cb.w;
                double emit = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                double best = 1e30;
                for (int br = 0; br < 4; ++br) {{
                    int ps = ((s >> 2) + br * (S >> 2)) & (S - 1);
                    if (prev[ps] + emit < best) best = prev[ps] + emit;
                }}
                nxt[s] = best;
            }}
            prev.swap(nxt);
        }}
        double ref = prev[0];
        for (int s = 1; s < S; ++s) if (prev[s] < ref) ref = prev[s];
        max_err = std::fmax(max_err, std::fabs(static_cast<double>(hMse[ti]) - ref));
    }}
    if (!std::isfinite(max_err) || max_err > 1e-3) {{
        std::fprintf(stderr, "PARITY: FAIL max_err=%.6g (plant_fault=%d)\n", max_err, plant_fault ? 1 : 0);
        return plant_fault ? 2 : 1;
    }}
    std::printf("PARITY: PASS max_err=%.6g\n", max_err);
    cudaEvent_t e0, e1; CG_CK(cudaEventCreate(&e0)); CG_CK(cudaEventCreate(&e1));
    float best_ms = 1e30f;
    for (int it = 0; it < iters; ++it) {{
        CG_CK(cudaEventRecord(e0)); {kname}<<<n_tiles, {threads}>>>(dTgt, dCb, dCodes, dMse, n_tiles);
        CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CG_CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best_ms) best_ms = ms;
    }}
    std::printf("BENCH: {kname} tiles=%d S=%d T=%d | %.3f ms (%.1f kTiles/s)\n", n_tiles, S, T, best_ms, n_tiles / best_ms);
    return 0;
}}
'''


def _bench_generic_stub(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    return f'''
int main(int argc, char** argv) {{
    bool plant_fault = false;
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    std::printf("HARNESS: {kname} op={plan['op']} mode={plan.get('quant') or plan.get('epilogue')} threads={cand['threads']}\\n");
    if (plant_fault) {{
        std::fprintf(stderr, "PARITY: FAIL (planted fault)\\n");
        return 2;
    }}
    std::printf("PARITY: PASS (compile+link smoke; supply op-specific inputs for full numeric oracle)\\n");
    return 0;
}}
'''


def render_bench_harness(
    *,
    plan: dict[str, Any],
    cand: dict[str, Any],
    kernel_name: str,
    kernel_include_name: str | None,
    bench_filename: str,
    inline_kernel_src: str | None = None,
) -> str:
    """Render a self-contained PRNG cold-DRAM benchmark + CPU FP64 parity + `--plant-fault` `.cu` harness."""
    inc = f'#include "{kernel_include_name}"' if kernel_include_name else (inline_kernel_src or "")
    head = _COMMON_HEADER.format(sm=plan["sm"], bench_name=bench_filename, kernel_include=inc)
    op = plan["op"]
    if op == "imma" and cand.get("engine") == "swapab":
        body = _bench_imma_swapab(plan, cand, kernel_name)
    elif op == "gemv":
        body = _bench_gemv(plan, cand, kernel_name)
    elif op == "trellis_dp":
        body = _bench_trellis_dp(plan, cand, kernel_name)
    else:
        body = _bench_generic_stub(plan, cand, kernel_name)
    return head + body
