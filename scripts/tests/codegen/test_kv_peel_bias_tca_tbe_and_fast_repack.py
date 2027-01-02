"""Live RTX 4060 Ti tests for KvBits4Peel midpoint fix, TCA-TBE, fast repack kernels, and bundle-requant CLI."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_SM89_PRIMS: tuple[str, ...] = (
    "ldg_ef_u32_sm80",
    "ldg_ef_u4_sm80",
    "i2f_magic",
    "e8m0_to_f32",
    "q4_swar_s8",
    "e4m3fn_decode",
    "warp_sum_f32",
    "warp_sum_i32",
    "warp_reduce_absmax_nan_u32_sm80",
    "quant_s8_cvt_helper",
    "pack_s8x4_sm80_helper",
    "quant_pack_sm80",
    "ue8m7_to_f32",
    "f32_to_ue8m7",
    "i2f_magic4_helper",
    "i8_unpack_zero_i2f",
)

_REPACK_SECTIONS: tuple[str, ...] = (
    "repack_w8a8_g128",
    "repack_w8a8_g128_checked",
    "repack_tca_tbe_common",
    "repack_tca_tbe_bf16",
    "repack_tca_tbe_fp8",
    "repack_idempotent_copy",
    "repack_zero_peel",
)


def _extract_tagged(path: Path, kind: str, tags: tuple[str, ...]) -> str:
    text = path.read_text(encoding="utf-8")
    out: list[str] = []
    for tag in tags:
        pat = re.compile(
            rf"// @{kind}:begin {re.escape(tag)}\n(.*?)// @{kind}:end {re.escape(tag)}",
            re.DOTALL,
        )
        m = pat.search(text)
        if m is None:
            raise AssertionError(f"Missing @{kind} tag `{tag}` in {path}")
        out.append(m.group(0))
    return "\n\n".join(out)


_FAST_REPACK_KERNELS_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include "r81b_extracted.cuh"

namespace gpu_triage_cg {

struct RepackPol128 {
    static constexpr int kThreads = 128;
};

extern "C" __global__ __launch_bounds__(128) void k_kv_peel_decode(
    const uint32_t* __restrict__ hi4_words,
    int32_t* __restrict__ out_mid_x2,
    float* __restrict__ out_scale_mul,
    int n_words
) {
    const int tid = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (tid >= n_words) return;
    AttnPlaneView pv{};
    pv.p0 = hi4_words;
    out_mid_x2[tid] = KvBits4Peel::decode(pv, tid);
    if (tid == 0) out_scale_mul[0] = KvBits4Peel::scale_mul();
}

extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_encode(
    const uint32_t* __restrict__ src_bf16_u32,
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ out_blk_words,
    int n_blocks
) {
    repack_tca_tbe_bf16_encode_impl<RepackPol128>(src_bf16_u32, dst_u32, blk_offsets_u32, out_blk_words, n_blocks);
}

extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_decode(
    const uint32_t* __restrict__ src_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ dst_bf16_u32,
    int n_blocks
) {
    repack_tca_tbe_bf16_decode_impl<RepackPol128>(src_u32, blk_offsets_u32, dst_bf16_u32, n_blocks);
}

extern "C" __global__ __launch_bounds__(128) void k_tca_fp8_encode(
    const uint32_t* __restrict__ src_fp8_u32,
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ out_blk_words,
    int n_blocks
) {
    repack_tca_tbe_fp8_encode_impl<RepackPol128>(src_fp8_u32, dst_u32, blk_offsets_u32, out_blk_words, n_blocks);
}

extern "C" __global__ __launch_bounds__(128) void k_tca_fp8_decode(
    const uint32_t* __restrict__ src_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ dst_fp8_u32,
    int n_blocks
) {
    repack_tca_tbe_fp8_decode_impl<RepackPol128>(src_u32, blk_offsets_u32, dst_fp8_u32, n_blocks);
}

extern "C" __global__ __launch_bounds__(128) void k_idempotent_copy(
    const uint4* __restrict__ src_u4,
    uint4* __restrict__ dst_u4,
    int n_bytes,
    const float* __restrict__ src_scales,
    float* __restrict__ dst_scales,
    const int32_t* __restrict__ src_zp,
    int32_t* __restrict__ dst_zp,
    int n_groups,
    int preserve_scale_zp
) {
    repack_idempotent_copy_impl<RepackPol128>(
        src_u4, dst_u4, static_cast<size_t>(n_bytes), src_scales, dst_scales, src_zp, dst_zp, n_groups, preserve_scale_zp
    );
}

extern "C" __global__ __launch_bounds__(128) void k_tq2_to_trit5(
    const uint32_t* __restrict__ src_tq2_u32,
    uint32_t* __restrict__ dst_trit5_u32,
    int n_groups_of_20
) {
    repack_tq2_to_trit5_impl<RepackPol128>(src_tq2_u32, dst_trit5_u32, n_groups_of_20);
}

extern "C" __global__ __launch_bounds__(128) void k_prog23_q3_to_q2(
    const uint4* __restrict__ src_q2_u4,
    uint4* __restrict__ dst_q2_u4,
    int n_u4
) {
    repack_prog23_q3_to_q2_impl<RepackPol128>(src_q2_u4, dst_q2_u4, static_cast<size_t>(n_u4));
}

extern "C" __global__ __launch_bounds__(128) void k_peel_int7_to_hi4(
    const uint32_t* __restrict__ src_u8_packed,
    uint32_t* __restrict__ dst_s8_mid_x2,
    int n_u32
) {
    repack_int_peel_mid_s8_impl<7, 4, RepackPol128>(src_u8_packed, dst_s8_mid_x2, n_u32);
}

extern "C" __global__ __launch_bounds__(128) void k_peel_int7_to_int6(
    const uint32_t* __restrict__ src_u8_packed,
    uint32_t* __restrict__ dst_s8_mid_x2,
    int n_u32
) {
    repack_int_peel_mid_s8_impl<7, 6, RepackPol128>(src_u8_packed, dst_s8_mid_x2, n_u32);
}

extern "C" __global__ __launch_bounds__(128) void k_peel_int6_to_hi4(
    const uint32_t* __restrict__ src_u8_packed,
    uint32_t* __restrict__ dst_s8_mid_x2,
    int n_u32
) {
    repack_int_peel_mid_s8_impl<6, 4, RepackPol128>(src_u8_packed, dst_s8_mid_x2, n_u32);
}

extern "C" __global__ __launch_bounds__(128) void k_w8a8_checked(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ src_scales,
    uint32_t* __restrict__ dst_i8_u32,
    uint16_t* __restrict__ dst_scales_ue8m7,
    float* __restrict__ out_sqnr_db,
    uint32_t* __restrict__ out_overflow_cnt,
    uint32_t* __restrict__ out_bit_exact_flag,
    int32_t* __restrict__ out_mult,
    int32_t* __restrict__ out_shift,
    int n_dim,
    int k_dim,
    int scale_mode
) {
    repack_w8a8_g128_checked_impl<RepackPol128>(
        src_fp8_u32, src_scales, dst_i8_u32, dst_scales_ue8m7,
        out_sqnr_db, out_overflow_cnt, out_bit_exact_flag, out_mult, out_shift,
        n_dim, k_dim, scale_mode
    );
}

}  // namespace gpu_triage_cg
"""

_FAST_REPACK_HOST_CU = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CU(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        return 1; \
    } \
} while (0)

namespace gpu_triage_cg {
extern "C" __global__ void k_kv_peel_decode(const uint32_t*, int32_t*, float*, int);
extern "C" __global__ void k_tca_bf16_encode(const uint32_t*, uint32_t*, const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_tca_bf16_decode(const uint32_t*, const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_tca_fp8_encode(const uint32_t*, uint32_t*, const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_tca_fp8_decode(const uint32_t*, const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_idempotent_copy(const uint4*, uint4*, int, const float*, float*, const int32_t*, int32_t*, int, int);
extern "C" __global__ void k_tq2_to_trit5(const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_prog23_q3_to_q2(const uint4*, uint4*, int);
extern "C" __global__ void k_peel_int7_to_hi4(const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_peel_int7_to_int6(const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_peel_int6_to_hi4(const uint32_t*, uint32_t*, int);
extern "C" __global__ void k_w8a8_checked(const uint32_t*, const void*, uint32_t*, uint16_t*, float*, uint32_t*, uint32_t*, int32_t*, int32_t*, int, int, int);
}  // namespace gpu_triage_cg

static uint64_t sm64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rand_gauss(uint64_t& s) {
    double u1 = (static_cast<double>(sm64(s) & 0xFFFFFFull) + 1.0) / 16777217.0;
    double u2 = static_cast<double>(sm64(s) & 0xFFFFFFull) / 16777216.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

static float host_e4m3_to_f32(uint8_t b) {
    int sgn = (b >> 7) & 1;
    int exp = (b >> 3) & 15;
    int man = b & 7;
    if (exp == 15 && man == 7) return NAN;
    double v = 0.0;
    if (exp == 0) v = static_cast<double>(man) * std::ldexp(1.0, -9);
    else v = (1.0 + static_cast<double>(man) / 8.0) * std::ldexp(1.0, exp - 7);
    return static_cast<float>(sgn ? -v : v);
}

static int test_kv_peel_bias() {
    constexpr int n_elems = 65536;
    constexpr int n_words = n_elems / 4;
    constexpr int n_hi4_u32 = n_elems / 8;
    std::vector<double> q5_ref(n_elems);
    std::vector<uint32_t> hi4(n_hi4_u32, 0u);
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (int i = 0; i < n_elems; ++i) {
        double g = rand_gauss(rng) * 4.5;
        int q5 = static_cast<int>(std::llround(g));
        if (q5 < -16) q5 = -16;
        if (q5 > 15) q5 = 15;
        q5_ref[i] = static_cast<double>(q5);
        int u5 = q5 + 16;
        int h = u5 >> 1;
        int wi = i >> 3;
        int sub = i & 7;
        // Exact KvBits5 hi4 layout: byte j holds low nibble=elem(8*w+j), high nibble=elem(8*w+4+j).
        int byte_j = sub & 3;
        int nib_sh = (sub >> 2) * 4;
        hi4[wi] |= (static_cast<uint32_t>(h) & 15u) << (byte_j * 8 + nib_sh);
    }
    uint32_t* d_hi4 = nullptr;
    int32_t* d_out = nullptr;
    float* d_sm = nullptr;
    CHECK_CU(cudaMalloc(&d_hi4, n_hi4_u32 * 4));
    CHECK_CU(cudaMalloc(&d_out, n_words * 4));
    CHECK_CU(cudaMalloc(&d_sm, 4));
    CHECK_CU(cudaMemcpy(d_hi4, hi4.data(), n_hi4_u32 * 4, cudaMemcpyHostToDevice));
    gpu_triage_cg::k_kv_peel_decode<<<(n_words + 127) / 128, 128>>>(d_hi4, d_out, d_sm, n_words);
    CHECK_CU(cudaGetLastError());
    std::vector<int32_t> out(n_words);
    float sm = 0.0f;
    CHECK_CU(cudaMemcpy(out.data(), d_out, n_words * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(&sm, d_sm, 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_hi4));
    CHECK_CU(cudaFree(d_out));
    CHECK_CU(cudaFree(d_sm));

    if (std::fabs(sm - 0.5f) > 1e-7f) {
        fprintf(stderr, "KvBits4Peel scale_mul=%f != 0.5f\n", sm);
        return 1;
    }
    double sig2 = 0.0, err2_new = 0.0, err2_old = 0.0, mean_new = 0.0, mean_old = 0.0;
    for (int w = 0; w < n_words; ++w) {
        uint32_t pk = static_cast<uint32_t>(out[w]);
        uint32_t hw = hi4[w >> 1];
        uint32_t sh = (w & 1) ? 4u : 0u;
        for (int j = 0; j < 4; ++j) {
            int idx = w * 4 + j;
            double r = q5_ref[idx];
            int8_t v_i8 = static_cast<int8_t>((pk >> (j * 8)) & 0xFFu);
            double v_new = static_cast<double>(v_i8) * static_cast<double>(sm);
            int h4 = static_cast<int>((hw >> (j * 8 + sh)) & 0xFu);
            double v_old = 2.0 * static_cast<double>(h4 - 8);
            double en = v_new - r;
            double eo = v_old - r;
            sig2 += r * r;
            err2_new += en * en;
            err2_old += eo * eo;
            mean_new += en;
            mean_old += eo;
        }
    }
    mean_new /= n_elems;
    mean_old /= n_elems;
    double sqnr_new = 10.0 * std::log10(sig2 / err2_new);
    double sqnr_old = 10.0 * std::log10(sig2 / err2_old);
    double gain = sqnr_new - sqnr_old;
    printf("KV_PEEL: mean_old=%.5f mean_new=%.5f sqnr_old=%.3f sqnr_new=%.3f gain=%.3fdB\n", mean_old, mean_new, sqnr_old, sqnr_new, gain);
    if (std::fabs(mean_new) > 0.02 || gain < 1.4) {
        fprintf(stderr, "KvBits4Peel bias/SQNR check failed\n");
        return 1;
    }
    return 0;
}

static int test_tca_bf16() {
    // 1) Exhaustive all 65,536 BF16 bit patterns (512 blocks of 128)
    constexpr int n_all_blk = 512;
    std::vector<uint32_t> src_all(n_all_blk * 64);
    for (int i = 0; i < n_all_blk * 128; ++i) {
        uint32_t h = static_cast<uint32_t>(i & 0xFFFF);
        if ((i & 1) == 0) src_all[i >> 1] = h;
        else src_all[i >> 1] |= h << 16;
    }
    // 2) Narrow-exponent LLM-like distribution (<= 6 exponents -> >= 26.6% compression)
    constexpr int n_llm_blk = 256;
    std::vector<uint32_t> src_llm(n_llm_blk * 64);
    uint64_t rng = 0xCAFEBABE12340001ull;
    for (int i = 0; i < n_llm_blk * 128; ++i) {
        uint32_t sgn = static_cast<uint32_t>(sm64(rng) & 1u) << 15u;
        uint32_t exp = 120u + static_cast<uint32_t>(sm64(rng) % 6u);
        uint32_t man = static_cast<uint32_t>(sm64(rng) & 0x7Fu);
        uint32_t h = sgn | (exp << 7u) | man;
        if ((i & 1) == 0) src_llm[i >> 1] = h;
        else src_llm[i >> 1] |= h << 16;
    }
    auto run_case = [](const std::vector<uint32_t>& src, int n_blk, bool check_compress, const char* lbl) -> int {
        uint32_t *d_src = nullptr, *d_bw = nullptr, *d_off = nullptr, *d_enc = nullptr, *d_dec = nullptr;
        CHECK_CU(cudaMalloc(&d_src, src.size() * 4));
        CHECK_CU(cudaMalloc(&d_bw, n_blk * 4));
        CHECK_CU(cudaMalloc(&d_off, n_blk * 4));
        CHECK_CU(cudaMalloc(&d_dec, src.size() * 4));
        CHECK_CU(cudaMemcpy(d_src, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
        int grid = (n_blk + 3) / 4;
        gpu_triage_cg::k_tca_bf16_encode<<<grid, 128>>>(d_src, nullptr, nullptr, d_bw, n_blk);
        CHECK_CU(cudaGetLastError());
        std::vector<uint32_t> bw(n_blk), off(n_blk);
        CHECK_CU(cudaMemcpy(bw.data(), d_bw, n_blk * 4, cudaMemcpyDeviceToHost));
        uint32_t tot_w = 0u;
        for (int b = 0; b < n_blk; ++b) { off[b] = tot_w; tot_w += bw[b]; }
        CHECK_CU(cudaMalloc(&d_enc, tot_w * 4));
        CHECK_CU(cudaMemcpy(d_off, off.data(), n_blk * 4, cudaMemcpyHostToDevice));
        gpu_triage_cg::k_tca_bf16_encode<<<grid, 128>>>(d_src, d_enc, d_off, nullptr, n_blk);
        gpu_triage_cg::k_tca_bf16_decode<<<grid, 128>>>(d_enc, d_off, d_dec, n_blk);
        CHECK_CU(cudaGetLastError());
        std::vector<uint32_t> dec(src.size());
        CHECK_CU(cudaMemcpy(dec.data(), d_dec, src.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaFree(d_src)); CHECK_CU(cudaFree(d_bw)); CHECK_CU(cudaFree(d_off)); CHECK_CU(cudaFree(d_enc)); CHECK_CU(cudaFree(d_dec));
        for (size_t i = 0; i < src.size(); ++i) {
            if (dec[i] != src[i]) {
                fprintf(stderr, "TCA_BF16 %s mismatch word %zu: got=0x%08x ref=0x%08x\n", lbl, i, dec[i], src[i]);
                return 1;
            }
        }
        double ratio = static_cast<double>(tot_w) / static_cast<double>(src.size());
        printf("TCA_BF16_%s: ratio=%.4f (saving=%.2f%%) bit_exact=PASS\n", lbl, ratio, (1.0 - ratio) * 100.0);
        if (check_compress && ratio > 0.80) {
            fprintf(stderr, "TCA_BF16 %s compression ratio %.4f > 0.80\n", lbl, ratio);
            return 1;
        }
        return 0;
    };
    return run_case(src_all, n_all_blk, false, "ALL65536") || run_case(src_llm, n_llm_blk, true, "LLM");
}

static int test_tca_fp8() {
    // 1) All 256 FP8 E4M3FN patterns across mixed blocks
    constexpr int n_all_blk = 16;
    std::vector<uint32_t> src_all(n_all_blk * 32);
    for (int i = 0; i < n_all_blk * 128; ++i) {
        uint8_t by = static_cast<uint8_t>((i + (i / 128) * 17) & 0xFF);
        src_all[i >> 2] |= static_cast<uint32_t>(by) << ((i & 3) * 8);
    }
    // 2) Narrow-exponent FP8 (<= 4 exponents -> 21.9% saving)
    constexpr int n_llm_blk = 128;
    std::vector<uint32_t> src_llm(n_llm_blk * 32, 0u);
    uint64_t rng = 0xDEADBEEF01020304ull;
    for (int i = 0; i < n_llm_blk * 128; ++i) {
        uint8_t sgn = static_cast<uint8_t>(sm64(rng) & 1u) << 7u;
        uint8_t exp = static_cast<uint8_t>(5u + (sm64(rng) & 3u));
        uint8_t man = static_cast<uint8_t>(sm64(rng) & 7u);
        uint8_t by = sgn | (exp << 3u) | man;
        src_llm[i >> 2] |= static_cast<uint32_t>(by) << ((i & 3) * 8);
    }
    auto run_case = [](const std::vector<uint32_t>& src, int n_blk, bool check_compress, const char* lbl) -> int {
        uint32_t *d_src = nullptr, *d_bw = nullptr, *d_off = nullptr, *d_enc = nullptr, *d_dec = nullptr;
        CHECK_CU(cudaMalloc(&d_src, src.size() * 4));
        CHECK_CU(cudaMalloc(&d_bw, n_blk * 4));
        CHECK_CU(cudaMalloc(&d_off, n_blk * 4));
        CHECK_CU(cudaMalloc(&d_dec, src.size() * 4));
        CHECK_CU(cudaMemcpy(d_src, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
        int grid = (n_blk + 3) / 4;
        gpu_triage_cg::k_tca_fp8_encode<<<grid, 128>>>(d_src, nullptr, nullptr, d_bw, n_blk);
        CHECK_CU(cudaGetLastError());
        std::vector<uint32_t> bw(n_blk), off(n_blk);
        CHECK_CU(cudaMemcpy(bw.data(), d_bw, n_blk * 4, cudaMemcpyDeviceToHost));
        uint32_t tot_w = 0u;
        for (int b = 0; b < n_blk; ++b) { off[b] = tot_w; tot_w += bw[b]; }
        CHECK_CU(cudaMalloc(&d_enc, tot_w * 4));
        CHECK_CU(cudaMemcpy(d_off, off.data(), n_blk * 4, cudaMemcpyHostToDevice));
        gpu_triage_cg::k_tca_fp8_encode<<<grid, 128>>>(d_src, d_enc, d_off, nullptr, n_blk);
        gpu_triage_cg::k_tca_fp8_decode<<<grid, 128>>>(d_enc, d_off, d_dec, n_blk);
        CHECK_CU(cudaGetLastError());
        std::vector<uint32_t> dec(src.size());
        CHECK_CU(cudaMemcpy(dec.data(), d_dec, src.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaFree(d_src)); CHECK_CU(cudaFree(d_bw)); CHECK_CU(cudaFree(d_off)); CHECK_CU(cudaFree(d_enc)); CHECK_CU(cudaFree(d_dec));
        for (size_t i = 0; i < src.size(); ++i) {
            if (dec[i] != src[i]) {
                fprintf(stderr, "TCA_FP8 %s mismatch word %zu: got=0x%08x ref=0x%08x\n", lbl, i, dec[i], src[i]);
                return 1;
            }
        }
        double ratio = static_cast<double>(tot_w) / static_cast<double>(src.size());
        printf("TCA_FP8_%s: ratio=%.4f (saving=%.2f%%) bit_exact=PASS\n", lbl, ratio, (1.0 - ratio) * 100.0);
        if (check_compress && ratio > 0.80) {
            fprintf(stderr, "TCA_FP8 %s compression ratio %.4f > 0.80\n", lbl, ratio);
            return 1;
        }
        return 0;
    };
    return run_case(src_all, n_all_blk, false, "ALL256") || run_case(src_llm, n_llm_blk, true, "LLM");
}

static int test_idempotent_and_zero_peel() {
    // 1) Idempotent copy with tail words + verbatim (scale, zp) preservation (qmax-qmin < 15!)
    constexpr int n_bytes = 256 * 16 + 12;
    constexpr int n_groups = 32;
    std::vector<uint8_t> src(n_bytes), dst(n_bytes, 0);
    std::vector<float> s_in(n_groups), s_out(n_groups, 0.0f);
    std::vector<int32_t> zp_in(n_groups), zp_out(n_groups, 0);
    uint64_t rng = 0x5555AAAA11112222ull;
    for (int i = 0; i < n_bytes; ++i) src[i] = static_cast<uint8_t>(sm64(rng) & 0xFFu);
    for (int g = 0; g < n_groups; ++g) { s_in[g] = 0.0123f * (g + 1); zp_in[g] = (g % 5) + 2; }
    uint8_t *d_s = nullptr, *d_d = nullptr;
    float *d_si = nullptr, *d_so = nullptr;
    int32_t *d_zi = nullptr, *d_zo = nullptr;
    CHECK_CU(cudaMalloc(&d_s, n_bytes)); CHECK_CU(cudaMalloc(&d_d, n_bytes));
    CHECK_CU(cudaMalloc(&d_si, n_groups * 4)); CHECK_CU(cudaMalloc(&d_so, n_groups * 4));
    CHECK_CU(cudaMalloc(&d_zi, n_groups * 4)); CHECK_CU(cudaMalloc(&d_zo, n_groups * 4));
    CHECK_CU(cudaMemcpy(d_s, src.data(), n_bytes, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_si, s_in.data(), n_groups * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_zi, zp_in.data(), n_groups * 4, cudaMemcpyHostToDevice));
    gpu_triage_cg::k_idempotent_copy<<<4, 128>>>(
        reinterpret_cast<const uint4*>(d_s), reinterpret_cast<uint4*>(d_d), n_bytes, d_si, d_so, d_zi, d_zo, n_groups, 1
    );
    CHECK_CU(cudaMemcpy(dst.data(), d_d, n_bytes, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(s_out.data(), d_so, n_groups * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(zp_out.data(), d_zo, n_groups * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_s)); CHECK_CU(cudaFree(d_d)); CHECK_CU(cudaFree(d_si)); CHECK_CU(cudaFree(d_so)); CHECK_CU(cudaFree(d_zi)); CHECK_CU(cudaFree(d_zo));
    if (std::memcmp(src.data(), dst.data(), n_bytes) != 0 ||
        std::memcmp(s_in.data(), s_out.data(), n_groups * 4) != 0 ||
        std::memcmp(zp_in.data(), zp_out.data(), n_groups * 4) != 0) {
        fprintf(stderr, "idempotent_copy mismatch\n");
        return 1;
    }

    // 2) prog23_q3 -> prog23_q2 exact copy
    constexpr int n_u4 = 64;
    std::vector<uint32_t> q2_s(n_u4 * 4), q2_d(n_u4 * 4, 0);
    for (size_t i = 0; i < q2_s.size(); ++i) q2_s[i] = static_cast<uint32_t>(sm64(rng));
    uint32_t *d_q2s = nullptr, *d_q2d = nullptr;
    CHECK_CU(cudaMalloc(&d_q2s, n_u4 * 16)); CHECK_CU(cudaMalloc(&d_q2d, n_u4 * 16));
    CHECK_CU(cudaMemcpy(d_q2s, q2_s.data(), n_u4 * 16, cudaMemcpyHostToDevice));
    gpu_triage_cg::k_prog23_q3_to_q2<<<1, 128>>>(reinterpret_cast<const uint4*>(d_q2s), reinterpret_cast<uint4*>(d_q2d), n_u4);
    CHECK_CU(cudaMemcpy(q2_d.data(), d_q2d, n_u4 * 16, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_q2s)); CHECK_CU(cudaFree(d_q2d));
    if (q2_s != q2_d) { fprintf(stderr, "prog23_q3_to_q2 mismatch\n"); return 1; }

    // 3) tq2_0 -> trit5 exact base-3 packing (4 groups of 20 trits = 20B -> 16B per chunk)
    constexpr int n_chunks = 64;
    std::vector<uint32_t> tq2(n_chunks * 5, 0u), trit5(n_chunks * 4, 0u);
    std::vector<uint8_t> trits_ref(n_chunks * 80);
    for (int c = 0; c < n_chunks; ++c) {
        for (int t = 0; t < 80; ++t) {
            uint32_t v = static_cast<uint32_t>(sm64(rng) % 3u);
            trits_ref[c * 80 + t] = static_cast<uint8_t>(v);
            int bp = t * 2;
            tq2[c * 5 + (bp >> 5)] |= v << (bp & 31);
        }
    }
    uint32_t *d_tq = nullptr, *d_t5 = nullptr;
    CHECK_CU(cudaMalloc(&d_tq, tq2.size() * 4)); CHECK_CU(cudaMalloc(&d_t5, trit5.size() * 4));
    CHECK_CU(cudaMemcpy(d_tq, tq2.data(), tq2.size() * 4, cudaMemcpyHostToDevice));
    gpu_triage_cg::k_tq2_to_trit5<<<1, 128>>>(d_tq, d_t5, n_chunks * 4);
    CHECK_CU(cudaMemcpy(trit5.data(), d_t5, trit5.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_tq)); CHECK_CU(cudaFree(d_t5));
    for (int c = 0; c < n_chunks; ++c) {
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t w = trit5[c * 4 + grp];
            for (int b = 0; b < 4; ++b) {
                uint32_t byte = (w >> (b * 8)) & 0xFFu;
                for (int t = 0; t < 5; ++t) {
                    uint8_t got = static_cast<uint8_t>(byte % 3u);
                    byte /= 3u;
                    uint8_t ref = trits_ref[c * 80 + grp * 20 + b * 5 + t];
                    if (got != ref) { fprintf(stderr, "tq2_to_trit5 mismatch\n"); return 1; }
                }
            }
        }
    }

    // 4) int7 -> int6 / int7 -> hi4 / int6 -> hi4 exact unbiased midpoint zero DC bias
    constexpr int n_u32 = 128;
    std::vector<uint32_t> i7(n_u32), i6(n_u32), out_74(n_u32), out_76(n_u32), out_64(n_u32);
    for (int w = 0; w < n_u32; ++w) {
        uint32_t w7 = 0u, w6 = 0u;
        for (int j = 0; j < 4; ++j) {
            int idx = w * 4 + j;
            w7 |= static_cast<uint32_t>(idx & 127) << (j * 8);
            w6 |= static_cast<uint32_t>(idx & 63) << (j * 8);
        }
        i7[w] = w7;
        i6[w] = w6;
    }
    uint32_t *d_i7 = nullptr, *d_i6 = nullptr, *d_74 = nullptr, *d_76 = nullptr, *d_64 = nullptr;
    CHECK_CU(cudaMalloc(&d_i7, n_u32 * 4)); CHECK_CU(cudaMalloc(&d_i6, n_u32 * 4));
    CHECK_CU(cudaMalloc(&d_74, n_u32 * 4)); CHECK_CU(cudaMalloc(&d_76, n_u32 * 4)); CHECK_CU(cudaMalloc(&d_64, n_u32 * 4));
    CHECK_CU(cudaMemcpy(d_i7, i7.data(), n_u32 * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_i6, i6.data(), n_u32 * 4, cudaMemcpyHostToDevice));
    gpu_triage_cg::k_peel_int7_to_hi4<<<1, 128>>>(d_i7, d_74, n_u32);
    gpu_triage_cg::k_peel_int7_to_int6<<<1, 128>>>(d_i7, d_76, n_u32);
    gpu_triage_cg::k_peel_int6_to_hi4<<<1, 128>>>(d_i6, d_64, n_u32);
    CHECK_CU(cudaMemcpy(out_74.data(), d_74, n_u32 * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(out_76.data(), d_76, n_u32 * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(out_64.data(), d_64, n_u32 * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_i7)); CHECK_CU(cudaFree(d_i6)); CHECK_CU(cudaFree(d_74)); CHECK_CU(cudaFree(d_76)); CHECK_CU(cudaFree(d_64));
    double m74 = 0.0, m76 = 0.0, m64 = 0.0;
    for (int w = 0; w < n_u32; ++w) {
        for (int j = 0; j < 4; ++j) {
            int s7 = static_cast<int>((i7[w] >> (j * 8)) & 127u) - 64;
            int s6 = static_cast<int>((i6[w] >> (j * 8)) & 63u) - 32;
            m74 += 0.5 * static_cast<double>(static_cast<int8_t>((out_74[w] >> (j * 8)) & 0xFFu)) - s7;
            m76 += 0.5 * static_cast<double>(static_cast<int8_t>((out_76[w] >> (j * 8)) & 0xFFu)) - s7;
            m64 += 0.5 * static_cast<double>(static_cast<int8_t>((out_64[w] >> (j * 8)) & 0xFFu)) - s6;
        }
    }
    if (std::fabs(m74) > 1e-9 || std::fabs(m76) > 1e-9 || std::fabs(m64) > 1e-9) {
        fprintf(stderr, "peel DC bias nonzero: m74=%g m76=%g m64=%g\n", m74, m76, m64);
        return 1;
    }
    printf("IDEMPOTENT_AND_ZERO_PEEL: PASS\n");
    return 0;
}

static int test_w8a8_checked() {
    // Mode 0 (FP32 per-128): grp0 exact {-127, 0, +127} -> bit_exact=1, ovf=0, sq=120, m=128, sh=7
    // Mode 1 (E8M0 per-32):  grp0 lossy {448, subnormals} -> bit_exact=0, finite sqnr
    //                        grp1 NaN injection (0x7F) -> overflow_cnt=1, bit_exact=0
    constexpr int n_grp_m1 = 2;
    std::vector<uint32_t> src0(32, 0u);
    std::vector<float> s0(1, 127.0f);
    for (int i = 0; i < 128; ++i) {
        uint8_t b = (i % 3 == 0) ? 0x38u : ((i % 3 == 1) ? 0xB8u : 0x00u);  // +1, -1, 0 -> +127, -127, 0
        src0[i >> 2] |= static_cast<uint32_t>(b) << ((i & 3) * 8);
    }
    std::vector<uint32_t> src1(n_grp_m1 * 32, 0u);
    std::vector<uint32_t> e8m0(n_grp_m1, 0x7F7F7F7Fu);  // scale=1.0 per 32 elems (mode=1)
    for (int i = 0; i < 128; ++i) {
        uint8_t b1 = (i == 0) ? 0x7Eu : static_cast<uint8_t>(1 + (i & 3));
        src1[0 * 32 + (i >> 2)] |= static_cast<uint32_t>(b1) << ((i & 3) * 8);
        uint8_t b2 = (i == 5) ? 0x7Fu : 0x38u;
        src1[1 * 32 + (i >> 2)] |= static_cast<uint32_t>(b2) << ((i & 3) * 8);
    }

    auto run_m = [](const std::vector<uint32_t>& src, const void* scales_h, size_t sc_bytes, int n_grp, int mode,
                    std::vector<uint32_t>& dst, std::vector<uint16_t>& sc, std::vector<float>& sq,
                    std::vector<uint32_t>& ovf, std::vector<uint32_t>& ex,
                    std::vector<int32_t>& mult, std::vector<int32_t>& shift) -> int {
        uint32_t *d_src = nullptr, *d_dst = nullptr, *d_ovf = nullptr, *d_ex = nullptr;
        void* d_sc_in = nullptr;
        uint16_t* d_sc = nullptr;
        float* d_sq = nullptr;
        int32_t *d_m = nullptr, *d_sh = nullptr;
        CHECK_CU(cudaMalloc(&d_src, src.size() * 4));
        CHECK_CU(cudaMalloc(&d_sc_in, sc_bytes));
        CHECK_CU(cudaMalloc(&d_dst, src.size() * 4));
        CHECK_CU(cudaMalloc(&d_sc, n_grp * 2));
        CHECK_CU(cudaMalloc(&d_sq, n_grp * 4));
        CHECK_CU(cudaMalloc(&d_ovf, n_grp * 4));
        CHECK_CU(cudaMalloc(&d_ex, n_grp * 4));
        CHECK_CU(cudaMalloc(&d_m, n_grp * 4));
        CHECK_CU(cudaMalloc(&d_sh, n_grp * 4));
        CHECK_CU(cudaMemcpy(d_src, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CU(cudaMemcpy(d_sc_in, scales_h, sc_bytes, cudaMemcpyHostToDevice));
        gpu_triage_cg::k_w8a8_checked<<<1, 128>>>(d_src, d_sc_in, d_dst, d_sc, d_sq, d_ovf, d_ex, d_m, d_sh, 1, n_grp * 128, mode);
        CHECK_CU(cudaGetLastError());
        dst.resize(src.size()); sc.resize(n_grp); sq.resize(n_grp);
        ovf.resize(n_grp); ex.resize(n_grp); mult.resize(n_grp); shift.resize(n_grp);
        CHECK_CU(cudaMemcpy(dst.data(), d_dst, dst.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(sc.data(), d_sc, n_grp * 2, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(sq.data(), d_sq, n_grp * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(ovf.data(), d_ovf, n_grp * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(ex.data(), d_ex, n_grp * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(mult.data(), d_m, n_grp * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaMemcpy(shift.data(), d_sh, n_grp * 4, cudaMemcpyDeviceToHost));
        CHECK_CU(cudaFree(d_src)); CHECK_CU(cudaFree(d_sc_in)); CHECK_CU(cudaFree(d_dst));
        CHECK_CU(cudaFree(d_sc)); CHECK_CU(cudaFree(d_sq)); CHECK_CU(cudaFree(d_ovf));
        CHECK_CU(cudaFree(d_ex)); CHECK_CU(cudaFree(d_m)); CHECK_CU(cudaFree(d_sh));
        return 0;
    };

    std::vector<uint32_t> dst0, ovf0, ex0, dst1, ovf1, ex1;
    std::vector<uint16_t> sc0, sc1;
    std::vector<float> sq0, sq1;
    std::vector<int32_t> m0, sh0, m1, sh1;
    if (run_m(src0, s0.data(), s0.size() * 4, 1, 0, dst0, sc0, sq0, ovf0, ex0, m0, sh0) != 0) return 1;
    if (run_m(src1, e8m0.data(), e8m0.size() * 4, n_grp_m1, 1, dst1, sc1, sq1, ovf1, ex1, m1, sh1) != 0) return 1;

    uint32_t sc0_bits = static_cast<uint32_t>(sc0[0]) << 16u;
    float sc0_f = 0.0f;
    std::memcpy(&sc0_f, &sc0_bits, 4);
    double cert_sc = std::ldexp(static_cast<double>(m0[0]), -sh0[0]);
    if (std::fabs(cert_sc - static_cast<double>(sc0_f)) > 1e-12) {
        fprintf(stderr, "w8a8 mult/shift mismatch: cert=%.12g sc0=%.12g\n", cert_sc, sc0_f);
        return 1;
    }
    if (ex0[0] != 1u || ovf0[0] != 0u || sq0[0] != 120.0f || m0[0] != 128 || sh0[0] != 7) {
        fprintf(stderr, "w8a8 mode0 exact fail: ex=%u ovf=%u sq=%f m=%d sh=%d\n", ex0[0], ovf0[0], sq0[0], m0[0], sh0[0]);
        return 1;
    }
    if (ex1[0] != 0u || !std::isfinite(sq1[0])) {
        fprintf(stderr, "w8a8 mode1 grp0 expected lossy exact=0 finite sqnr, got ex=%u sq=%f\n", ex1[0], sq1[0]);
        return 1;
    }
    if (ovf1[1] != 1u || ex1[1] != 0u) {
        fprintf(stderr, "w8a8 mode1 grp1 expected overflow=1 exact=0, got ovf=%u ex=%u\n", ovf1[1], ex1[1]);
        return 1;
    }
    // Verify exact reconstruction against host_e4m3_to_f32
    for (int i = 0; i < 128; ++i) {
        uint8_t b0 = static_cast<uint8_t>((src0[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
        int8_t q0 = static_cast<int8_t>((dst0[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
        if (static_cast<float>(q0) * sc0_f != host_e4m3_to_f32(b0) * s0[0]) {
            fprintf(stderr, "w8a8 mode0 recon mismatch at %d\n", i);
            return 1;
        }
    }
    printf("W8A8_CHECKED: m0_exact(ex=%u,ovf=%u,sq=%.1f,m=%d,sh=%d) m1_lossy(ex=%u,sq=%.2f) m1_nan(ex=%u,ovf=%u) PASS\n",
           ex0[0], ovf0[0], sq0[0], m0[0], sh0[0], ex1[0], sq1[0], ex1[1], ovf1[1]);
    return 0;
}

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "all";
    auto run = [&](const char* name) { return std::strcmp(mode, "all") == 0 || std::strcmp(mode, name) == 0; };
    if (run("kv_peel") && test_kv_peel_bias() != 0) return 1;
    if (run("tca_tbe") && (test_tca_bf16() != 0 || test_tca_fp8() != 0)) return 1;
    if (run("repack_w8a8") && (test_idempotent_and_zero_peel() != 0 || test_w8a8_checked() != 0)) return 1;
    printf("FAST_REPACK_OK(%s)\n", mode);
    return 0;
}
"""


class KvPeelBiasTcaTbeFastRepackTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _kern_cu: Path | None = None
    _exe: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            raise AssertionError(f"Requires live sm_89+ RTX 4060 Ti and nvcc (got dev={dev!r}, nvcc={nvcc!r})")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r81b_")
        root = Path(cls._tmp.name)
        inc_dir = SKILL_DIR / "templates" / "backends" / "cuda"
        prims = _extract_tagged(inc_dir / "arch_primitives.cuh", "prim", _SM89_PRIMS)
        peel_sec = _extract_tagged(inc_dir / "skel_attn_decode.cuh", "section", ("attn_bits_4_peel",))
        repack_secs = _extract_tagged(inc_dir / "skel_repack.cuh", "section", _REPACK_SECTIONS)
        extracted = (
            "#pragma once\n#include <cstdint>\n#include <cmath>\nnamespace gpu_triage_cg {\n"
            "struct AttnPlaneView { const uint32_t* p0; const uint32_t* p1; const void* scales; int row_stride_p0; int row_stride_p1; int row_stride_sc; };\n\n"
            f"{prims}\n\n{peel_sec}\n\n{repack_secs}\n"
            "}  // namespace gpu_triage_cg\n"
        )
        (root / "r81b_extracted.cuh").write_text(extracted, encoding="utf-8")
        kern_cu = root / "fast_repack_kernels.cu"
        host_cu = root / "fast_repack_host.cu"
        exe = root / "fast_repack_test"
        kern_cu.write_text(_FAST_REPACK_KERNELS_CU, encoding="utf-8")
        host_cu.write_text(_FAST_REPACK_HOST_CU, encoding="utf-8")
        cc = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(kern_cu), str(host_cu), "-o", str(exe)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        if cc.returncode != 0:
            raise AssertionError(f"nvcc failed:\n{cc.stderr}")
        cls._kern_cu = kern_cu
        cls._exe = exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def test_kv_peel_midpoint_bias_and_sqnr_gain(self) -> None:
        cfg = tomllib.loads((SKILL_DIR / "config" / "codecs.toml").read_text(encoding="utf-8"))
        sm = float(cfg["kv_codecs"]["k5v5_peel_hi4"]["accuracy_invariants"]["scale_multiplier"])
        self.assertEqual(sm, 0.5, f"Expected scale_multiplier=0.5, got {sm}")

        assert self._exe is not None and self._tmp is not None
        run = subprocess.run([str(self._exe), "kv_peel"], capture_output=True, text=True, check=False, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)
        self.assertIn("KV_PEEL:", run.stdout, run.stdout)
        self.assertIn("FAST_REPACK_OK(kv_peel)", run.stdout, run.stdout)

        for qname in ("k5v5_peel_hi4", "k4v4_kv"):
            out_cu = Path(self._tmp.name) / f"cg_{qname}.cu"
            cg = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--op", "attn_decode", "--quant", qname, "--sm", "sm_89", "-o", str(out_cu)],
                capture_output=True, text=True, check=False, timeout=90,
            )
            self.assertEqual(cg.returncode, 0, f"codegen {qname} failed:\n{cg.stdout}\n{cg.stderr}")
            self.assertIn("hygiene(pass=True,dead=0,clones=0)", cg.stdout, cg.stdout)

    def test_tca_tbe_bf16_fp8_bit_exact_and_compression(self) -> None:
        assert self._exe is not None
        run = subprocess.run([str(self._exe), "tca_tbe"], capture_output=True, text=True, check=False, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)
        for token in ("TCA_BF16_ALL65536:", "TCA_BF16_LLM:", "TCA_FP8_ALL256:", "TCA_FP8_LLM:", "FAST_REPACK_OK(tca_tbe)"):
            self.assertIn(token, run.stdout, run.stdout)

    def test_fast_repack_idempotent_peel_and_w8a8_checked(self) -> None:
        assert self._exe is not None
        run = subprocess.run([str(self._exe), "repack_w8a8"], capture_output=True, text=True, check=False, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)
        for token in ("IDEMPOTENT_AND_ZERO_PEEL: PASS", "W8A8_CHECKED:", "FAST_REPACK_OK(repack_w8a8)"):
            self.assertIn(token, run.stdout, run.stdout)

    def test_static_ptxas_hygiene_faial_and_four_tool_sanitize(self) -> None:
        assert self._kern_cu is not None and self._exe is not None and self._tmp is not None
        inc_dir = SKILL_DIR / "templates" / "backends" / "cuda"
        ptx = subprocess.run(
            [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(self._kern_cu), "--archs", "sm_89", "-I", str(self._tmp.name), "--max-regs", "64"],
            capture_output=True, text=True, check=False, timeout=90,
        )
        self.assertEqual(ptx.returncode, 0, ptx.stdout + "\n" + ptx.stderr)
        self.assertNotIn("FAIL", ptx.stdout, ptx.stdout)

        skel_p = inc_dir / "skel_repack.cuh"
        hyg = subprocess.run(
            [sys.executable, str(GPU_DIAG), "hygiene", str(skel_p), "--strict"],
            capture_output=True, text=True, check=False, timeout=60,
        )
        self.assertEqual(hyg.returncode, 0, hyg.stdout + "\n" + hyg.stderr)

        san = subprocess.run(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(self._exe)],
            capture_output=True, text=True, check=False, timeout=180,
        )
        self.assertEqual(san.returncode, 0, san.stdout + "\n" + san.stderr)

        faial_jobs = (
            ("k_kv_peel_decode", ["-p", "n_words=128"]),
            ("k_tca_bf16_encode", ["-p", "n_blocks=64"]),
            ("k_tca_bf16_decode", ["-p", "n_blocks=64"]),
            ("k_tca_fp8_encode", ["-p", "n_blocks=64"]),
            ("k_tca_fp8_decode", ["-p", "n_blocks=64"]),
            ("k_idempotent_copy", ["-p", "n_bytes=4096", "-p", "n_groups=32", "-p", "preserve_scale_zp=1"]),
            ("k_tq2_to_trit5", ["-p", "n_groups_of_20=256"]),
            ("k_prog23_q3_to_q2", ["-p", "n_u4=64"]),
            ("k_peel_int7_to_hi4", ["-p", "n_u32=128"]),
            ("k_peel_int7_to_int6", ["-p", "n_u32=128"]),
            ("k_peel_int6_to_hi4", ["-p", "n_u32=128"]),
            ("k_w8a8_checked", ["-p", "n_dim=1024", "-p", "k_dim=1024", "-p", "scale_mode=1"]),
        )
        for kname, kparams in faial_jobs:
            fai = subprocess.run(
                [
                    sys.executable, str(GPU_DIAG), "faial", str(self._kern_cu),
                    "--mode", "all", "--strict-cost", "-b", "128", "-I", str(self._tmp.name),
                    "--kernel", kname, *kparams,
                ],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertEqual(fai.returncode, 0, f"faial failed on {kname}:\n{fai.stdout}\n{fai.stderr}")

    def test_bundle_requant_cli_seven_classes_and_fail_closed_negatives(self) -> None:
        def _cli(*args: str) -> tuple[int, dict[str, object]]:
            r = subprocess.run(
                [sys.executable, str(GPU_DIAG), "bundle-requant", *args, "--json"],
                capture_output=True, text=True, check=False, timeout=30,
            )
            return r.returncode, json.loads(r.stdout)

        # Positive fast paths & classes
        rc, d = _cli("--src-codec", "bf16", "--dst-codec", "bf16_tca_tbe")
        self.assertEqual((rc, d["edge"]["edge_class"], d["edge"]["fast_path_kernel"]), (0, "ENTROPY_LOSSLESS", "repack_tca_tbe_bf16"))

        rc, d = _cli("--src-codec", "fp8_e4m3_b128", "--dst-codec", "fp8_e4m3_tca_tbe")
        self.assertEqual((rc, d["edge"]["edge_class"], d["edge"]["fast_path_kernel"]), (0, "ENTROPY_LOSSLESS", "repack_tca_tbe_fp8"))

        rc, d = _cli("--src-codec", "int4_g128", "--dst-codec", "int4_g128", "--src-layout", "FLAT_K16B", "--dst-layout", "FLAT_K16B", "--preserve-scale-zp")
        self.assertEqual((rc, d["edge"]["edge_class"], d["edge"]["fast_path_kernel"]), (0, "LOSSLESS_REPACK", "repack_idempotent_copy"))
        self.assertIn("IDEMPOTENT_COPY", d["edge"]["edge_flag_names"])

        rc, d = _cli("--src-codec", "prog23_q3", "--dst-codec", "prog23_q2")
        self.assertEqual((rc, d["edge"]["edge_class"], d["edge"]["fast_path_kernel"]), (0, "ZERO_REPACK_PEEL", "repack_zero_peel"))

        rc, d = _cli("--src-codec", "fp8_e4m3_b128", "--dst-codec", "int8", "--bit-exact-int8")
        self.assertEqual((rc, d["edge"]["edge_class"], d["edge"]["fast_path_kernel"]), (0, "NEAR_LOSSLESS_REPACK", "repack_w8a8_g128_checked"))

        # Fail-closed negatives
        rc, d = _cli("--src-codec", "fp8_e4m3_b128", "--dst-codec", "int4_g128")
        self.assertNotEqual(rc, 0)
        self.assertFalse(d["ok"])
        self.assertTrue(any("Hessian required" in v for v in d["violations"]))

        rc, d = _cli("--src-codec", "fp8_e4m3_b128", "--dst-codec", "int4_g128", "--data-free")
        self.assertEqual((rc, d["edge"]["edge_class"]), (0, "SAFE_DOWNQUANT"))

        rc, d = _cli("--src-codec", "q4_0", "--dst-codec", "int4_g128")
        self.assertNotEqual(rc, 0)
        self.assertEqual(d["edge"]["edge_class"], "LOSSY_TRANSCODE")
        self.assertIn("GROUP_COARSEN_LOSSY", d["edge"]["edge_flag_names"])
        self.assertTrue(any("--allow-lossy" in v for v in d["violations"]))

        rc, d = _cli("--src-codec", "q4_0", "--dst-codec", "int4_g128", "--allow-lossy")
        self.assertEqual(rc, 0)

        rc, d = _cli("--src-codec", "fq2", "--dst-codec", "fq4")
        self.assertNotEqual(rc, 0)
        self.assertEqual(d["edge"]["edge_class"], "REDUNDANT_UPQUANT")
        self.assertTrue(any("--allow-upquant" in v for v in d["violations"]))

        rc, d = _cli("--src-codec", "fq2", "--dst-codec", "fq4", "--allow-upquant")
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
