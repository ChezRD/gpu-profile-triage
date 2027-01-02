"""Live RTX 4060 Ti FP64 parity, slab-offset, SASS byte-load, faial, and 4x sanitizer tests for `--op dequant_tile`."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.config_loader import (  # noqa: E402
    load_domains_and_naming_cfg,
    load_kernel_wiring_cfg,
    load_quant_catalog_cfg,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_LIVE_MODES: tuple[str, ...] = (
    "bf16", "fp16",
    "fp8_e4m3_b128", "mxfp8", "int8_row", "q8_0",
    "mxfp6_e2m3", "q6_k",
    "nvfp4", "mxfp4", "int4_g128", "q4_0", "q4_k",
    "fq0p5", "fq1", "fq2", "fq3", "fq4",
    "exl3_bytesum_4b", "dict4d_sym64_12b",
    "tq1_0", "trit5", "q1_0_g128",
)

_FAIAL_MODES: tuple[str, ...] = (
    "bf16", "fp8_e4m3_b128", "q8_0", "mxfp6_e2m3", "nvfp4", "mxfp4",
    "int4_g128", "fq2", "fq4", "exl3_bytesum_4b", "dict4d_sym64_12b", "q1_0_g128",
)

_DRIVER_HEAD = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
"""

_DRIVER_HELPERS = r"""
static uint64_t sm64(uint64_t& x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double h_bf16(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static double h_f16(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u, u = 0u;
    if (e == 0u) { if (m == 0u) u = s; else { e = 113u; while ((m & 1024u) == 0u) { m <<= 1; --e; } u = s | (e << 23) | ((m & 1023u) << 13); } }
    else if (e == 31u) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static uint16_t h_f32_to_f16(float f) {
    uint32_t u = 0u; std::memcpy(&u, &f, 4);
    uint16_t s = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}
static double h_e8m0(uint8_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 23;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static double h_e4m3(uint32_t b) {
    uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
    if (e == 15u && m == 7u) return 0.0;
    double v = (e == 0u) ? (static_cast<double>(m) / 512.0) : std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
    return s ? -v : v;
}
static double h_ue4m3(uint32_t b) { uint32_t c = b & 127u; return (c == 127u) ? 0.0 : h_e4m3(c); }
static double h_e2m1(uint32_t nib) {
    static const double t[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (nib & 8u) ? -t[nib & 7u] : t[nib & 7u];
}
static double h_e2m3(uint32_t c) {
    uint32_t s = (c >> 5) & 1u, e = (c >> 3) & 3u, m = c & 7u;
    double v = (e == 0u) ? (static_cast<double>(m) * 0.125) : std::ldexp(1.0 + static_cast<double>(m) * 0.125, static_cast<int>(e) - 1);
    return s ? -v : v;
}
static uint32_t h_exl3_hash(uint32_t x) { return x * 0x83DCD12Du; }
static uint32_t h_k0(uint32_t ph) { uint32_t i = ph & 3u; return i==0?0xA4B0A0D3u:(i==1?0x56A38BFBu:(i==2?0x67BC822Du:0xED744423u)); }
static uint32_t h_k1(uint32_t ph) { uint32_t i = ph & 3u; return i==0?0xCA260199u:(i==1?0xE0A3BAE7u:(i==2?0x30541CA5u:0x6764AA37u)); }
static uint32_t h_fitq_dec(int fam, uint32_t st, uint32_t ph, int qi) {
    if (fam == 0) { uint32_t a = st * h_k0(ph); return (a >> static_cast<uint32_t>(2 * qi)) & 0x03030303u; }
    if (fam == 1) {
        uint32_t a = st * h_k0(ph);
        uint32_t s = a - ((a >> 1u) & 0x55555555u);
        return (s >> static_cast<uint32_t>(2 * qi)) & 0x03030303u;
    }
    if (fam == 2) {
        uint32_t a = st * h_k0(ph);
        return (qi == 0) ? (a & 0x0F0F0F0Fu) : ((a >> 4u) & 0x0F0F0F0Fu);
    }
    uint32_t a = st * h_k0(ph), b = st * h_k1(ph);
    if (fam == 3) { uint32_t x = (qi == 0) ? a : b; return x - 15u * ((x >> 4u) & 0x0F0F0F0Fu); }
    if (fam == 4) return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4u) & 0x0F0F0F0Fu));
}
static double h_trit_step(uint8_t b, int step, double d) {
    uint32_t pow3[5] = {1u, 3u, 9u, 27u, 81u};
    uint32_t q = (static_cast<uint32_t>(b) * pow3[step]) & 0xFFu;
    uint32_t t = (q * 3u) >> 8u;
    return (static_cast<double>(t) - 1.0) * d;
}
static void h_q4k_sm(const uint8_t* sc, int j, uint8_t& s, uint8_t& m) {
    if (j < 4) { s = sc[j] & 63u; m = sc[j + 4] & 63u; }
    else { s = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}

template <typename LaunchFn, typename RefFn>
static int run_case(const char* name, int N, int K, const std::vector<uint8_t>& hw, const std::vector<uint8_t>& hsc,
                    const std::vector<uint8_t>& haux, const std::vector<uint32_t>& hlut, LaunchFn launch, RefFn ref_fn, int check_slab) {
    uint8_t *dw = nullptr, *dsc = nullptr, *daux = nullptr;
    uint32_t* dlut = nullptr;
    float4 *do_full = nullptr, *do_s0 = nullptr, *do_s1 = nullptr;
    cudaMalloc(&dw, hw.size()); cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    if (!hsc.empty()) { cudaMalloc(&dsc, hsc.size()); cudaMemcpy(dsc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice); }
    if (!haux.empty()) { cudaMalloc(&daux, haux.size()); cudaMemcpy(daux, haux.data(), haux.size(), cudaMemcpyHostToDevice); }
    if (!hlut.empty()) { cudaMalloc(&dlut, hlut.size() * 4); cudaMemcpy(dlut, hlut.data(), hlut.size() * 4, cudaMemcpyHostToDevice); }
    size_t f4_n = static_cast<size_t>(N) * (K / 4);
    cudaMalloc(&do_full, f4_n * 16);
    cudaMalloc(&do_s0, (f4_n / 2) * 16);
    cudaMalloc(&do_s1, (f4_n / 2) * 16);
    launch(dw, dsc, daux, dlut, do_full, 0, N, K);
    launch(dw, dsc, daux, dlut, do_s0, 0, N / 2, K);
    launch(dw, dsc, daux, dlut, do_s1, N / 2, N / 2, K);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { std::fprintf(stderr, "CUDA_ERR %s: %s\n", name, cudaGetErrorString(err)); return 1; }
    std::vector<float> full(static_cast<size_t>(N) * K), s0(static_cast<size_t>(N / 2) * K), s1(static_cast<size_t>(N / 2) * K);
    cudaMemcpy(full.data(), do_full, full.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s0.data(), do_s0, s0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s1.data(), do_s1, s1.size() * 4, cudaMemcpyDeviceToHost);
    int rc = 0;
    double max_err = 0.0;
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; ++k) {
            double e = std::fabs(static_cast<double>(full[static_cast<size_t>(r) * K + k]) - ref_fn(r, k));
            if (!std::isfinite(e) || e > max_err) max_err = e;
        }
    }
    if (!std::isfinite(max_err) || max_err > 1e-6) {
        std::fprintf(stderr, "PARITY_FAIL %s max_abs_err=%.3e\n", name, max_err);
        rc = 1;
    }
    if (check_slab) {
        if (std::memcmp(full.data(), s0.data(), s0.size() * 4) != 0 ||
            std::memcmp(full.data() + s0.size(), s1.data(), s1.size() * 4) != 0) {
            std::fprintf(stderr, "SLAB_FAIL %s 1-slab != 2-slab\n", name);
            rc = 1;
        }
    }
    std::printf("OK %-18s max_abs_err=%.3e slab_eq=%s\n", name, max_err, check_slab ? "BIT_EXACT" : "SKIP");
    cudaFree(dw); if (dsc) cudaFree(dsc); if (daux) cudaFree(daux); if (dlut) cudaFree(dlut);
    cudaFree(do_full); cudaFree(do_s0); cudaFree(do_s1);
    return rc;
}
"""


def _build_and_compile_driver(root: Path) -> Path:
    incs = []
    for mode in _LIVE_MODES:
        cu = root / f"{mode}.cu"
        res = run_codegen(op="dequant_tile", quant=mode, sm="sm_89", out_path=cu, verify=False)
        if not res["passed"]:
            raise AssertionError(f"codegen failed for {mode}: {res}")
        txt = cu.read_text(encoding="utf-8")
        txt = txt.replace("namespace gpu_triage_cg {", f"namespace dq_{mode} {{").replace("gpu_triage_cg::", f"dq_{mode}::")
        cu.write_text(txt, encoding="utf-8")
        incs.append(f'#include "{mode}.cu"')
    drv = root / "dq_driver.cu"
    body = r"""
int main(int argc, char** argv) {
    int check_slab = (argc >= 2 && std::strcmp(argv[1], "slab") == 0) ? 1 : 0;
    constexpr int N = 32, K = 256;
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    int rc = 0;
    std::vector<uint8_t> empty_u8;
    std::vector<uint32_t> empty_u32;

    // T0: bf16, fp16
    {
        std::vector<uint16_t> w(N * K);
        for (auto& v : w) v = static_cast<uint16_t>(0x3800u + (sm64(rng) & 0x0FFFu));
        std::vector<uint8_t> hw(w.size() * 2); std::memcpy(hw.data(), w.data(), hw.size());
        rc |= run_case("bf16", N, K, hw, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_bf16<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){ return h_bf16(w[r * K + k]); }, check_slab);
        rc |= run_case("fp16", N, K, hw, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fp16<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){ return h_f16(w[r * K + k]); }, check_slab);
    }
    // T1: fp8_e4m3_b128, mxfp8, int8_row, q8_0
    {
        std::vector<uint8_t> hw(N * K);
        for (auto& v : hw) { uint8_t b = static_cast<uint8_t>(sm64(rng) & 0xFFu); if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; v = b; }
        std::vector<float> sc128(N * (K / 128));
        for (auto& s : sc128) s = 0.03125f + 0.015625f * static_cast<float>(sm64(rng) & 3u);
        std::vector<uint8_t> hsc128(sc128.size() * 4); std::memcpy(hsc128.data(), sc128.data(), hsc128.size());
        rc |= run_case("fp8_e4m3_b128", N, K, hw, hsc128, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fp8_e4m3_b128<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){ return h_e4m3(hw[r * K + k]) * sc128[r * (K / 128) + (k / 128)]; }, check_slab);
        std::vector<uint8_t> sc32(N * (K / 32));
        for (auto& s : sc32) s = static_cast<uint8_t>(124u + (sm64(rng) & 7u));
        rc |= run_case("mxfp8", N, K, hw, sc32, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_mxfp8<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){ return h_e4m3(hw[r * K + k]) * h_e8m0(sc32[r * (K / 32) + (k / 32)]); }, check_slab);
        std::vector<float> rsc(N);
        for (auto& s : rsc) s = 0.02f + 0.01f * static_cast<float>(sm64(rng) & 7u);
        std::vector<uint8_t> hrsc(rsc.size() * 4); std::memcpy(hrsc.data(), rsc.data(), hrsc.size());
        rc |= run_case("int8_row", N, K, hw, hrsc, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_int8_row<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){ return static_cast<double>(static_cast<int8_t>(hw[r * K + k])) * rsc[r]; }, check_slab);
        std::vector<uint8_t> q8(N * (K / 32) * 34);
        for (int r = 0; r < N; ++r) for (int b = 0; b < K / 32; ++b) {
            uint8_t* bp = q8.data() + (r * (K / 32) + b) * 34;
            uint16_t dh = h_f32_to_f16(0.03f + 0.01f * ((r + b) & 7));
            std::memcpy(bp, &dh, 2);
            for (int i = 0; i < 32; ++i) bp[2 + i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        }
        rc |= run_case("q8_0", N, K, q8, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_q8_0<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = q8.data() + (r * (K / 32) + k / 32) * 34;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                return static_cast<double>(static_cast<int8_t>(bp[2 + (k & 31)])) * h_f16(dh);
            }, check_slab);
    }
    // T2: mxfp6_e2m3, q6_k
    {
        std::vector<uint8_t> w6(N * (K / 32) * 25);
        for (int r = 0; r < N; ++r) for (int b = 0; b < K / 32; ++b) {
            uint8_t* bp = w6.data() + (r * (K / 32) + b) * 25;
            bp[0] = static_cast<uint8_t>(124u + ((r + b) & 7));
            for (int i = 1; i < 25; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        }
        rc |= run_case("mxfp6_e2m3", N, K, w6, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_mxfp6_e2m3<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = w6.data() + (r * (K / 32) + k / 32) * 25;
                int e = k & 31, bp_off = e * 6, bi = 1 + (bp_off >> 3), bo = bp_off & 7;
                uint32_t v = bp[bi] | (bi + 1 < 25 ? (static_cast<uint32_t>(bp[bi + 1]) << 8) : 0u);
                return h_e2m3((v >> bo) & 63u) * h_e8m0(bp[0]);
            }, check_slab);
        std::vector<uint8_t> q6(N * (K / 256) * 210);
        for (int r = 0; r < N; ++r) {
            uint8_t* bp = q6.data() + r * 210;
            for (int i = 0; i < 208; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
            uint16_t dh = h_f32_to_f16(0.05f + 0.01f * (r & 3));
            std::memcpy(bp + 208, &dh, 2);
        }
        rc |= run_case("q6_k", N, K, q6, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_q6_k<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = q6.data() + r * 210;
                uint16_t dh; std::memcpy(&dh, bp + 208, 2);
                int n = k >> 7, rr = k & 127, qg = rr >> 5, l = rr & 31;
                int8_t sc = static_cast<int8_t>(bp[192 + (l >> 4) + qg * 2 + n * 8]);
                uint32_t ql = bp[n * 64 + (qg & 1) * 32 + l], qh = bp[128 + n * 32 + l];
                int q = static_cast<int>(((qg >= 2) ? (ql >> 4) : (ql & 15u)) | (((qh >> (qg * 2)) & 3u) << 4)) - 32;
                return h_f16(dh) * static_cast<double>(sc) * static_cast<double>(q);
            }, check_slab);
    }
    // T3: nvfp4, mxfp4, int4_g128, q4_0, q4_k
    {
        std::vector<uint8_t> nv(N * (K / 64) * 36);
        for (int r = 0; r < N; ++r) for (int b = 0; b < K / 64; ++b) {
            uint8_t* bp = nv.data() + (r * (K / 64) + b) * 36;
            for (int s = 0; s < 4; ++s) bp[s] = static_cast<uint8_t>(0x28u + ((r + b + s) & 15));
            for (int i = 4; i < 36; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        }
        float t_sc = 0.75f;
        std::vector<uint8_t> haux(4); std::memcpy(haux.data(), &t_sc, 4);
        rc |= run_case("nvfp4", N, K, nv, empty_u8, haux, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_nvfp4<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = nv.data() + (r * (K / 64) + k / 64) * 36;
                int s = (k & 63) >> 4, j = k & 15;
                uint8_t qbyte = bp[4 + s * 8 + (j & 7)];
                uint32_t nib = (j >= 8) ? (qbyte >> 4) : (qbyte & 15u);
                return h_e2m1(nib) * h_ue4m3(bp[s]) * t_sc;
            }, check_slab);
        std::vector<uint8_t> w4(N * (K / 2));
        for (auto& v : w4) v = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        std::vector<uint8_t> mx4_sc(N * (K / 32));
        for (auto& s : mx4_sc) s = static_cast<uint8_t>(124u + (sm64(rng) & 7u));
        rc |= run_case("mxfp4", N, K, w4, mx4_sc, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_mxfp4<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                uint8_t b = w4[r * (K / 2) + (k >> 1)];
                uint32_t nib = (k & 1) ? (b >> 4) : (b & 15u);
                return h_e2m1(nib) * h_e8m0(mx4_sc[r * (K / 32) + (k >> 5)]);
            }, check_slab);
        std::vector<uint16_t> gsc(N * (K / 128)), rsc16(N);
        for (auto& s : gsc) s = h_f32_to_f16(0.05f + 0.01f * (sm64(rng) & 7u));
        for (auto& s : rsc16) s = h_f32_to_f16(0.5f + 0.25f * (sm64(rng) & 3u));
        std::vector<uint8_t> hgsc(gsc.size() * 2), hrsc16(rsc16.size() * 2);
        std::memcpy(hgsc.data(), gsc.data(), hgsc.size()); std::memcpy(hrsc16.data(), rsc16.data(), hrsc16.size());
        rc |= run_case("int4_g128", N, K, w4, hgsc, hrsc16, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_int4_g128<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                int blk = k >> 5, in = k & 31;
                uint8_t qb = w4[(r * (K / 32) + blk) * 16 + (in & 15)];
                int q = static_cast<int>((in >= 16) ? (qb >> 4) : (qb & 15u)) - 8;
                return static_cast<double>(q) * h_f16(gsc[r * (K / 128) + (k >> 7)]) * h_f16(rsc16[r]);
            }, check_slab);
        std::vector<uint16_t> q4sc(N * (K / 32));
        for (auto& s : q4sc) s = h_f32_to_f16(0.04f + 0.01f * (sm64(rng) & 7u));
        std::vector<uint8_t> hq4sc(q4sc.size() * 2); std::memcpy(hq4sc.data(), q4sc.data(), hq4sc.size());
        rc |= run_case("q4_0", N, K, w4, hq4sc, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_q4_0<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                int blk = k >> 5, in = k & 31;
                uint8_t qb = w4[(r * (K / 32) + blk) * 16 + (in & 15)];
                int q = static_cast<int>((in >= 16) ? (qb >> 4) : (qb & 15u)) - 8;
                return static_cast<double>(q) * h_f16(q4sc[r * (K / 32) + blk]);
            }, check_slab);
        std::vector<uint8_t> q4k(N * 144);
        for (int r = 0; r < N; ++r) {
            uint8_t* bp = q4k.data() + r * 144;
            uint16_t d = h_f32_to_f16(0.04f + 0.01f * (r & 3)), dm = h_f32_to_f16(0.02f);
            std::memcpy(bp, &d, 2); std::memcpy(bp + 2, &dm, 2);
            for (int i = 4; i < 144; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        }
        rc |= run_case("q4_k", N, K, q4k, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_q4_k<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = q4k.data() + r * 144;
                uint16_t dh, dmh; std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
                int g = k >> 6, h = (k >> 5) & 1, l = k & 31;
                uint8_t sc, mn; h_q4k_sm(bp + 4, g * 2 + h, sc, mn);
                uint8_t qb = bp[16 + g * 32 + l];
                int q = static_cast<int>(h ? (qb >> 4) : (qb & 15u));
                return h_f16(dh) * sc * q - h_f16(dmh) * mn;
            }, check_slab);
    }
    // T4..T6 FITQ2: fq0p5, fq1, fq2, fq3, fq4
    {
        auto test_fq = [&](const char* nm, int fam, int vec, int bl, int ksc, int wc, int wf, int fb, int fs, int fd, int c256, uint32_t uhex, auto fn) {
            int tw = wc + wf, n_tn = N / 16, n_tk = K / 16;
            std::vector<uint32_t> wt(static_cast<size_t>(n_tn) * n_tk * tw);
            for (auto& u : wt) u = static_cast<uint32_t>(sm64(rng));
            std::vector<uint8_t> hw(wt.size() * 4); std::memcpy(hw.data(), wt.data(), hw.size());
            std::vector<float> rsc(N); for (int r = 0; r < N; ++r) rsc[r] = 0.05f + 0.01f * (r & 7);
            std::vector<uint8_t> hrsc(rsc.size() * 4); std::memcpy(hrsc.data(), rsc.data(), hrsc.size());
            float uf = 0.0f; std::memcpy(&uf, &uhex, 4);
            rc |= run_case(nm, N, K, hw, hrsc, empty_u8, empty_u32, fn,
                [&](int r, int k){
                    int tn = r >> 4, rin = r & 15, tk = k >> 4, kin = k & 15;
                    const uint32_t* tile = wt.data() + (tn * n_tk + tk) * tw;
                    int idx = rin * 16 + kin, step = idx / vec, qi = (idx - step * vec) >> 2;
                    uint32_t b_tot = wc * 32u;
                    uint32_t first = (static_cast<uint32_t>(step + 1) * ksc + (b_tot - bl)) % b_tot;
                    uint32_t wi = first >> 5, off = first & 31, wi1 = (wi + 1u == static_cast<uint32_t>(wc)) ? 0u : (wi + 1u);
                    uint64_t comb = (static_cast<uint64_t>(tile[wi]) << 32) | tile[wi1];
                    uint32_t st = static_cast<uint32_t>((comb >> (64u - off - bl)) & ((1ULL << bl) - 1ULL));
                    uint32_t cw = h_fitq_dec(fam, st, static_cast<uint32_t>(step) & 3u, qi);
                    if (fb > 0) {
                        uint32_t pw = 8u / fb, msk = ((1u << fb) - 1u) * 0x01010101u;
                        uint32_t fl = (tile[wc + step / pw] >> (fb * (step % pw))) & msk;
                        cw = static_cast<uint32_t>(fs) * cw + static_cast<uint32_t>(fd) * fl;
                    }
                    uint32_t bval = (cw >> ((k & 3) * 8)) & 0xFFu;
                    return (static_cast<double>(bval) - c256 / 256.0) * static_cast<double>(uf) * rsc[r];
                }, check_slab);
        };
        test_fq("fq0p5", 0, 16, 32, 8, 4, 0, 0, 1, 0, 384, 1061208050u,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fq0p5<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); });
        test_fq("fq1", 2, 8, 32, 8, 8, 0, 0, 1, 0, 1920, 1045861770u,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fq1<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); });
        test_fq("fq2", 4, 4, 32, 8, 16, 0, 0, 1, 0, 5760, 1040203824u,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fq2<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); });
        test_fq("fq3", 3, 4, 32, 8, 16, 8, 1, 1, 8, 4864, 1041801244u,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fq3<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); });
        test_fq("fq4", 4, 4, 32, 8, 16, 16, 2, 1, 4, 7296, 1039542991u,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_fq4<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); });
    }
    // T4/T5: exl3_bytesum_4b, dict4d_sym64_12b
    {
        std::vector<uint32_t> ex(N * (K / 32) * 4);
        for (auto& u : ex) u = static_cast<uint32_t>(sm64(rng));
        std::vector<uint8_t> hw(ex.size() * 4); std::memcpy(hw.data(), ex.data(), hw.size());
        std::vector<float> rsc(N); for (int r = 0; r < N; ++r) rsc[r] = 0.05f + 0.01f * (r & 7);
        std::vector<uint8_t> hrsc(rsc.size() * 4); std::memcpy(hrsc.data(), rsc.data(), hrsc.size());
        rc |= run_case("exl3_bytesum_4b", N, K, hw, hrsc, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_exl3_bytesum_4b<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                int ch = k >> 5, idx = k & 31;
                const uint32_t* cw = ex.data() + (r * (K / 32) + ch) * 4;
                uint32_t st = static_cast<uint32_t>((ch * 0x9E37u + 0x1357u) & 0xFFFFu), p = 0u;
                for (int i = 0; i <= idx; ++i) {
                    int bp = i * 4, wi = bp >> 5, bo = bp & 31;
                    uint32_t lo = cw[wi] >> bo;
                    uint32_t hi = (bo + 4 > 32) ? (cw[wi + 1] << (32 - bo)) : 0u;
                    st = ((st << 4) | ((lo | hi) & 15u)) & 0xFFFFu;
                    p = h_exl3_hash(st);
                }
                uint32_t bsum = (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + ((p >> 24) & 255u);
                uint32_t q8 = (bsum + 2u) >> 2u;
                double inv = 1.0 / 147.7;
                return rsc[r] * (4.0 * inv * static_cast<double>(q8) + (1024.0 * inv - 10.39));
            }, check_slab);
        std::vector<uint32_t> lut(64);
        for (int i = 0; i < 64; ++i) lut[i] = static_cast<uint32_t>(sm64(rng)) & 0x7F7F7F7Fu;
        std::vector<uint32_t> vd(N * (K / 32) * 3);
        for (auto& u : vd) u = static_cast<uint32_t>(sm64(rng));
        std::vector<uint8_t> hvd(vd.size() * 4); std::memcpy(hvd.data(), vd.data(), hvd.size());
        rc |= run_case("dict4d_sym64_12b", N, K, hvd, hrsc, empty_u8, lut,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_dict4d_sym64_12b<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                int g = k >> 5, tg = (k >> 3) & 3, half = (k >> 2) & 1, j = k & 3;
                const uint32_t* bp = vd.data() + (r * (K / 32) + g) * 3;
                uint32_t c_lo = ((tg & 2) ? bp[1] : bp[0]) >> ((tg & 1) * 16);
                uint32_t c8 = (half ? (c_lo >> 8) : c_lo) & 0xFFu;
                uint32_t sb4 = (bp[2] >> (half * 16 + tg * 4)) & 15u;
                uint32_t lv = lut[c8 & 63u];
                int rot = ((c8 >> 6) & 3u) * 8;
                lv = (lv >> rot) | (lv << (32 - rot));
                int8_t bv = static_cast<int8_t>((lv >> (j * 8)) & 0xFFu);
                int val = ((sb4 >> j) & 1u) ? -static_cast<int>(bv) : static_cast<int>(bv);
                return static_cast<double>(val) * rsc[r];
            }, check_slab);
    }
    // T5/T6: tq1_0, trit5, q1_0_g128
    {
        std::vector<uint8_t> tq1(N * 54);
        for (int r = 0; r < N; ++r) {
            uint8_t* bp = tq1.data() + r * 54;
            for (int i = 0; i < 52; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) % 243u);
            uint16_t dh = h_f32_to_f16(0.25f + 0.05f * (r & 3)); std::memcpy(bp + 52, &dh, 2);
        }
        rc |= run_case("tq1_0", N, K, tq1, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_tq1_0<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = tq1.data() + r * 54;
                uint16_t dh; std::memcpy(&dh, bp + 52, 2);
                uint8_t bv; int ns;
                if (k < 160) { ns = k >> 5; bv = bp[k & 31]; }
                else if (k < 240) { int rem = k - 160; ns = rem >> 4; bv = bp[32 + (rem & 15)]; }
                else { int rem = k - 240; ns = rem >> 2; bv = bp[48 + (rem & 3)]; }
                return h_trit_step(bv, ns, h_f16(dh));
            }, check_slab);
        std::vector<uint8_t> tr5(N * (K / 128) * 28);
        for (int r = 0; r < N; ++r) for (int b = 0; b < K / 128; ++b) {
            uint8_t* bp = tr5.data() + (r * (K / 128) + b) * 28;
            for (int i = 0; i < 26; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) % 243u);
            uint16_t dh = h_f32_to_f16(0.25f + 0.05f * ((r + b) & 3)); std::memcpy(bp + 26, &dh, 2);
        }
        rc |= run_case("trit5", N, K, tr5, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_trit5<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = tr5.data() + (r * (K / 128) + (k >> 7)) * 28;
                uint16_t dh; std::memcpy(&dh, bp + 26, 2);
                int idx = k & 127;
                int bi = (idx < 120) ? (idx / 5) : (24 + ((idx - 120) >> 2));
                int st = (idx < 120) ? (idx % 5) : ((idx - 120) & 3);
                return h_trit_step(bp[bi], st, h_f16(dh));
            }, check_slab);
        std::vector<uint8_t> q1(N * (K / 128) * 18);
        for (int r = 0; r < N; ++r) for (int b = 0; b < K / 128; ++b) {
            uint8_t* bp = q1.data() + (r * (K / 128) + b) * 18;
            uint16_t dh = h_f32_to_f16(0.5f + 0.25f * ((r + b) & 3)); std::memcpy(bp, &dh, 2);
            for (int i = 2; i < 18; ++i) bp[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
        }
        rc |= run_case("q1_0_g128", N, K, q1, empty_u8, empty_u8, empty_u32,
            [](auto* a, auto* b, auto* c, auto* d, auto* o, int ro, int sr, int kc){ k_r2b_dequant_q1_0_g128<<<sr, 128>>>(a,b,c,d,o,ro,sr,kc); },
            [&](int r, int k){
                const uint8_t* bp = q1.data() + (r * (K / 128) + (k >> 7)) * 18;
                uint16_t dh; std::memcpy(&dh, bp, 2);
                int idx = k & 127;
                return ((bp[2 + (idx >> 3)] >> (idx & 7)) & 1u) ? h_f16(dh) : -h_f16(dh);
            }, check_slab);
    }
    if (rc == 0) std::printf("DEQUANT_ALL_TIERS: PASS\n");
    return rc;
}
"""
    drv.write_text(_DRIVER_HEAD + "\n".join(incs) + "\n" + _DRIVER_HELPERS + "\n" + body, encoding="utf-8")
    exe = root / "dq_driver"
    nv = subprocess.run(
        ["nvcc", "-O2", "-std=c++20", *nvcc_arch_flags("sm_89"), f"-I{root}", str(drv), "-o", str(exe)],
        check=False, capture_output=True, text=True,
    )
    if nv.returncode != 0:
        raise AssertionError(f"nvcc compile failed (rc={nv.returncode}):\n{nv.stderr}")
    return exe


class DequantTileAllTiersTests(unittest.TestCase):
    _td: tempfile.TemporaryDirectory[str]
    _root: Path
    _exe: Path

    @classmethod
    def setUpClass(cls) -> None:
        if probe_live_cuda_device() is None:
            raise RuntimeError("Live CUDA GPU required for dequant_tile tests")
        if shutil.which("nvcc") is None:
            raise RuntimeError("nvcc required for dequant_tile tests")
        cls._td = tempfile.TemporaryDirectory(prefix="dq_all_tiers_")
        cls._root = Path(cls._td.name)
        cls._exe = _build_and_compile_driver(cls._root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_live_fp64_parity_all_tiers(self) -> None:
        r = subprocess.run([str(self._exe), "parity"], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertIn("DEQUANT_ALL_TIERS: PASS", r.stdout)

    def test_02_slab_offset_bit_exact_equality(self) -> None:
        r = subprocess.run([str(self._exe), "slab"], check=False, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        self.assertEqual(r.stdout.count("BIT_EXACT"), len(_LIVE_MODES))

    def test_03_static_gates_no_byte_loads_and_sanitize(self) -> None:
        for mode in _FAIAL_MODES:
            cu = self._root / f"gate_{mode}.cu"
            res = run_codegen(op="dequant_tile", quant=mode, sm="sm_89", out_path=cu, verify=False)
            self.assertTrue(res["passed"], f"codegen failed for {mode}")
            hyg = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "hygiene", str(cu), "--strict"],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(hyg.returncode, 0, f"hygiene failed for {mode}:\n{hyg.stdout}\n{hyg.stderr}")
            ptx = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(ptx.returncode, 0, f"ptxas failed for {mode}:\n{ptx.stdout}\n{ptx.stderr}")
            fai = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "faial", str(cu), "--mode", "all", "--strict-cost"],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(fai.returncode, 0, f"faial failed for {mode}:\n{fai.stdout}\n{fai.stderr}")
        sass = subprocess.run(["cuobjdump", "-sass", str(self._exe)], check=True, capture_output=True, text=True).stdout
        self.assertNotIn("LDG.E.U8", sass, "Forbidden byte-wide LDG.E.U8 found in dequant_tile SASS")
        self.assertNotIn("STG.E.U8", sass, "Forbidden byte-wide STG.E.U8 found in dequant_tile SASS")
        san = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"), "sanitize", "--", str(self._exe), "slab"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(san.returncode, 0, f"4x compute-sanitizer failed:\n{san.stdout}\n{san.stderr}")

    def test_04_config_wiring_and_all_fitq_registered(self) -> None:
        dn = load_domains_and_naming_cfg()
        qc = load_quant_catalog_cfg()
        kw = load_kernel_wiring_cfg()
        self.assertEqual(dn["op_domains"].get("dequant_tile"), "dequant")
        self.assertIn("dequant_tile", qc["supported_ops"])
        self.assertEqual(kw["op_default_cuh"].get("dequant_tile"), "skel_dequant_tile.cuh")
        modes = set(qc["modes"]["dequant_tile"])
        self.assertTrue(set(qc["fitq2_specs"].keys()).issubset(modes))
        for m in modes:
            self.assertIn(f"dequant_tile.{m}", kw["direct_routes"])


if __name__ == "__main__":
    unittest.main()
