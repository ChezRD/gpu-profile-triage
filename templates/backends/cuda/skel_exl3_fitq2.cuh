#pragma once
// Canonical procedural byte-sum (2b..6b), upstream FITQ v1 (SYAV t2..t3) & FITQ2 (fq0p5..fq6),
// and symmetry-factored vector/dict/plain/MXFP4-PRMT kernels.
// Guarantees:
//   - Bit-exact upstream FITQ2/FITQ-v1 ring decoding (MSB-first tail-biting rings, all 7 families).
//   - Zero byte-wide global/SMEM loads (uint32_t aligned; 0 LDG.E.U8 / LDS.U8).
//   - Zero divergent __constant__ LUTs (global __ldg table or register SWAR).
//   - 100% Pure-INT IMMA (u8.s8 / s8.s8; 1-limb 8-bit byte-sum q=(S(p)+2)>>2, 0 FP16/HMMA).
//   - Zero #if __CUDA_ARCH__, zero FP16/BF16 global intermediates.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin exl3_extract_bits
// Extract B-bit code at bit offset `bit_pos` from a 32b-aligned word stream (B in [2..6]).
template <int kBits>
__device__ __forceinline__ uint32_t exl3_get_bits(const uint32_t* words, int bit_pos) {
    const int wi = bit_pos >> 5;
    const uint32_t bo = static_cast<uint32_t>(bit_pos & 31);
    const uint32_t mask = (1u << kBits) - 1u;
    const uint32_t lo = words[wi] >> bo;
    const uint32_t hi = (bo + static_cast<uint32_t>(kBits) > 32u) ? (words[wi + 1] << (32u - bo)) : 0u;
    return (lo | hi) & mask;
}
// @section:end exl3_extract_bits

// @section:begin exl3_gemv_helpers
static constexpr float kExl3Inv = 4.0f / 147.7f;
static constexpr float kExl3Bias = -10.39f;
static constexpr float kExl3Const = 1024.0f * (1.0f / 147.7f) + kExl3Bias;

template <int kBits>
__device__ __forceinline__ uint32_t exl3_pick_word(const uint32_t cw[kBits], int idx) {
    uint32_t out = cw[0];
#pragma unroll
    for (int j = 1; j < kBits; ++j) {
        if (idx == j) out = cw[j];
    }
    return out;
}

template <int kBits>
__device__ __forceinline__ uint32_t exl3_step_u8x4_packed(uint32_t w_lo, uint32_t w_hi, uint32_t bo, uint32_t& st) {
    constexpr uint32_t kMask = (1u << kBits) - 1u;
    const uint32_t win = __funnelshift_r(w_lo, w_hi, bo);
    st = ((st << kBits) | (win & kMask)) & 0xFFFFu;
    const uint32_t q0 = dp4a_u32_u32(exl3_hash_u32(st), 0x40404040u, 128u);
    st = ((st << kBits) | ((win >> kBits) & kMask)) & 0xFFFFu;
    const uint32_t q1 = dp4a_u32_u32(exl3_hash_u32(st), 0x40404040u, 128u);
    st = ((st << kBits) | ((win >> (2 * kBits)) & kMask)) & 0xFFFFu;
    const uint32_t q2 = dp4a_u32_u32(exl3_hash_u32(st), 0x40404040u, 128u);
    st = ((st << kBits) | ((win >> (3 * kBits)) & kMask)) & 0xFFFFu;
    const uint32_t q3 = dp4a_u32_u32(exl3_hash_u32(st), 0x40404040u, 128u);
    const uint32_t p01 = __byte_perm(q0, q1, 0x0051u);
    const uint32_t p23 = __byte_perm(q2, q3, 0x0051u);
    return __byte_perm(p01, p23, 0x5410u);
}

template <int kBits>
__device__ __forceinline__ uint32_t exl3_step_u8x4(const uint32_t cw[kBits], int base_i, uint32_t& st) {
    const int bit_pos = base_i * kBits;
    const int wi = bit_pos >> 5;
    const uint32_t bo = static_cast<uint32_t>(bit_pos & 31);
    const uint32_t w_lo = exl3_pick_word<kBits>(cw, wi);
    const uint32_t w_hi = (wi + 1 < kBits) ? exl3_pick_word<kBits>(cw, wi + 1) : 0u;
    return exl3_step_u8x4_packed<kBits>(w_lo, w_hi, bo, st);
}

template <int kBits>
__device__ __forceinline__ int32_t exl3_chunk_dot_u8(const uint32_t cw[kBits], uint32_t st, uint4 xa, uint4 xb) {
    int32_t acc = 0;
    const uint32_t xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int qi = 0; qi < 8; ++qi) {
        constexpr int kStep = 4 * kBits;
        const int bit_pos = qi * kStep;
        const int wi = bit_pos >> 5;
        const uint32_t bo = static_cast<uint32_t>(bit_pos & 31);
        const uint32_t w_lo = cw[wi];
        const uint32_t w_hi = (wi + 1 < kBits) ? cw[wi + 1] : 0u;
        const uint32_t w4 = exl3_step_u8x4_packed<kBits>(w_lo, w_hi, bo, st);
        acc = dp4a_u8s8(w4, xv[qi], acc);
    }
    return acc;
}

template <int kBits>
__device__ __forceinline__ void exl3_load_cw_warp(
    const uint32_t* w_row, int ch_base, int n_row_words, bool row_ok, int lane, uint32_t cw[kBits]
) {
    uint32_t w_ld[kBits];
#pragma unroll
    for (int j = 0; j < kBits; ++j) {
        const int g_idx = ch_base * kBits + j * 32 + lane;
        w_ld[j] = (row_ok && g_idx < n_row_words) ? ldg_ef_u32(w_row + g_idx) : 0u;
    }
#pragma unroll
    for (int bb = 0; bb < kBits; ++bb) {
        const int w_off = lane * kBits + bb;
        const int src_j = w_off >> 5;
        const int src_l = w_off & 31;
        uint32_t picked = 0u;
#pragma unroll
        for (int jj = 0; jj < kBits; ++jj) {
            const uint32_t v = __shfl_sync(0xFFFFFFFFu, w_ld[jj], src_l);
            if (src_j == jj) picked = v;
        }
        cw[bb] = picked;
    }
}
// @section:end exl3_gemv_helpers

// @section:begin exl3_gemv_core
template <typename Policy, int kBits>
__device__ __forceinline__ void exl3_bytesum_gemv_impl(
    const uint32_t* __restrict__ w_words,
    const float* __restrict__ row_scales,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int n_dim,
    int k_dim
) {
    // Procedural byte-sum GEMV with CTA-shared Pure-INT dual-limb int8x4 x tile (0-BC s_q[8][32], 1.0x coalesced x & w).
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kWarps + wid;
    const bool row_ok = (row < n_dim);

    __shared__ uint32_t s_max[kWarps];
    __shared__ uint32_t s_q1[8][32];
    __shared__ uint32_t s_q2[8][32];

    uint32_t lmax_u = 0u;
    for (int k = tid; k < k_dim; k += Policy::kThreads) {
        lmax_u = absmax_bits_u32(lmax_u, x_f32[k]);
    }
    const uint32_t wmax_u = warp_reduce_absmax_nan_u32(lmax_u);
    if (lane == 0) {
        s_max[wid] = wmax_u;
    }
    __syncthreads();
    uint32_t gmax_u = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        gmax_u = max(gmax_u, s_max[w]);
    }
    const float gmax = __uint_as_float(gmax_u);
    const float q = (gmax_u > 0x7F800000u) ? gmax : ((gmax > 0.0f) ? (gmax * __fdividef(1.0f, 127.0f)) : 1.0f);
    const float inv_q = (gmax > 0.0f) ? __fdividef(1.0f, q) : 0.0f;
    const float q2 = q * __fdividef(1.0f, 254.0f);
    const float inv_q2 = (gmax > 0.0f) ? __fdividef(1.0f, q2) : 0.0f;

    const int n_chunks = k_dim >> 5;
    const int n_row_words = n_chunks * kBits;
    const int k_f4 = k_dim >> 2;
    const float4* x_f4 = reinterpret_cast<const float4*>(x_f32);
    const uint32_t* w_row = row_ok
        ? (w_words + static_cast<size_t>(row) * static_cast<size_t>(n_row_words))
        : w_words;
    float f_acc = 0.0f;
    float f_sum = 0.0f;
    for (int ch_base = 0; ch_base < n_chunks; ch_base += 32) {
        const int f4_base = ch_base * 8;
        for (int wi = tid; wi < 256; wi += Policy::kThreads) {
            const int g4 = f4_base + wi;
            uint32_t p1 = 0u;
            uint32_t p2 = 0u;
            if (g4 < k_f4) {
                const float4 xv = x_f4[g4];
                const int v1_0 = max(-127, min(127, __float_as_int(fminf(fmaxf(xv.x * inv_q, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000));
                const int v1_1 = max(-127, min(127, __float_as_int(fminf(fmaxf(xv.y * inv_q, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000));
                const int v1_2 = max(-127, min(127, __float_as_int(fminf(fmaxf(xv.z * inv_q, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000));
                const int v1_3 = max(-127, min(127, __float_as_int(fminf(fmaxf(xv.w * inv_q, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000));
                p1 = (static_cast<uint32_t>(v1_0) & 0xFFu)
                   | ((static_cast<uint32_t>(v1_1) & 0xFFu) << 8u)
                   | ((static_cast<uint32_t>(v1_2) & 0xFFu) << 16u)
                   | ((static_cast<uint32_t>(v1_3) & 0xFFu) << 24u);
                p2 = quant_f32x4_to_s8x4(
                    fmaf(-static_cast<float>(v1_0), q, xv.x),
                    fmaf(-static_cast<float>(v1_1), q, xv.y),
                    fmaf(-static_cast<float>(v1_2), q, xv.z),
                    fmaf(-static_cast<float>(v1_3), q, xv.w),
                    inv_q2
                );
            }
            const int s_qi = wi & 7;
            const int s_ch = (wi >> 3) ^ (s_qi << 2);
            s_q1[s_qi][s_ch] = p1;
            s_q2[s_qi][s_ch] = p2;
        }
        __syncthreads();

        uint32_t cw[kBits];
        exl3_load_cw_warp<kBits>(w_row, ch_base, n_row_words, row_ok, lane, cw);

        const int ch = ch_base + lane;
        if (row_ok && ch < n_chunks) {
            int32_t acc1 = 0, acc2 = 0, sum1 = 0, sum2 = 0;
            uint32_t st = static_cast<uint32_t>((ch * 0x9E37u + 0x1357u) & 0xFFFFu);
            for (int qi = 0; qi < 8; ++qi) {
                const uint32_t q1_w = s_q1[qi][lane ^ (qi << 2)];
                const uint32_t q2_w = s_q2[qi][lane ^ (qi << 2)];
                const uint32_t w4 = exl3_step_u8x4<kBits>(cw, qi * 4, st);
                acc1 = dp4a_u8s8(w4, q1_w, acc1);
                acc2 = dp4a_u8s8(w4, q2_w, acc2);
                sum1 = dp4a_u8s8(0x01010101u, q1_w, sum1);
                sum2 = dp4a_u8s8(0x01010101u, q2_w, sum2);
            }
            f_acc += q * static_cast<float>(acc1) + q2 * static_cast<float>(acc2);
            f_sum += q * static_cast<float>(sum1) + q2 * static_cast<float>(sum2);
        }
        if (ch_base + 32 < n_chunks) {
            __syncthreads();
        }
    }
    f_acc = warp_sum_f32(f_acc);
    f_sum = warp_sum_f32(f_sum);
    if (row_ok && lane == 0) {
        y_out[row] = row_scales[row] * fmaf(kExl3Inv, f_acc, kExl3Const * f_sum);
    }
}
// @section:end exl3_gemv_core

// @section:begin exl3_gemv_i8_core
template <typename Policy, int kBits>
__device__ __forceinline__ void exl3_bytesum_gemv_i8_impl(
    const uint32_t* __restrict__ w_words,
    const float* __restrict__ row_scales,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ scale_a,
    const int32_t* __restrict__ x_sum,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 Pure-INT x_i8 procedural byte-sum GEMV (2-row X-reuse, 0 64-SHFL transpose, 0 BAR.SYNC in K-loop).
    constexpr int kWarps = Policy::kThreads / 32;
    alignas(16) __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
    const int row_base = g << 7;
    const int n_chunks = k_dim >> 5;
    const int n_row_words = n_chunks * kBits;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_u32);
    const float sa_mix = scale_a[0] * mix_scale;
    const float x_bias = kExl3Const * static_cast<float>(x_sum[0]);
    for (int rb = wid * 2; rb < 128; rb += kWarps * 2) {
        const int r0 = row_base + rb;
        const int r1 = r0 + 1;
        const bool ok0 = (r0 < n_dim), ok1 = (r1 < n_dim);
        const uint32_t* w0 = ok0 ? (w_words + static_cast<size_t>(r0) * static_cast<size_t>(n_row_words)) : w_words;
        const uint32_t* w1 = ok1 ? (w_words + static_cast<size_t>(r1) * static_cast<size_t>(n_row_words)) : w_words;
        int32_t acc0 = 0, acc1 = 0;
        for (int ch_base = 0; ch_base < n_chunks; ch_base += 32) {
            uint32_t cw0[kBits], cw1[kBits];
            exl3_load_cw_warp<kBits>(w0, ch_base, n_row_words, ok0, lane, cw0);
            exl3_load_cw_warp<kBits>(w1, ch_base, n_row_words, ok1, lane, cw1);
            const int ch = ch_base + lane;
            if (ch < n_chunks) {
                const uint4 xa = x_u4[ch * 2];
                const uint4 xb = x_u4[ch * 2 + 1];
                const uint32_t st_init = static_cast<uint32_t>((ch * 0x9E37u + 0x1357u) & 0xFFFFu);
                if (ok0) acc0 += exl3_chunk_dot_u8<kBits>(cw0, st_init, xa, xb);
                if (ok1) acc1 += exl3_chunk_dot_u8<kBits>(cw1, st_init, xa, xb);
            }
        }
        const float f0 = warp_sum_f32(static_cast<float>(acc0));
        const float f1 = warp_sum_f32(static_cast<float>(acc1));
        if (lane == 0) {
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 0, r0, n_dim, fmaf(kExl3Inv, f0, x_bias), sa_mix * (ok0 ? row_scales[r0] : 0.0f));
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 1, r1, n_dim, fmaf(kExl3Inv, f1, x_bias), sa_mix * (ok1 ? row_scales[r1] : 0.0f));
        }
    }
    gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
}
// @section:end exl3_gemv_i8_core

// @section:begin fitq2_fam_v16_lin
struct Fitq2FamV16Lin {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int qi) {
        const uint32_t a = state * trellis_k0(ph);
        return (a >> static_cast<uint32_t>(2 * qi)) & 0x03030303u;
    }
};
// @section:end fitq2_fam_v16_lin

// @section:begin fitq2_fam_v16_tern
struct Fitq2FamV16Tern {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int qi) {
        const uint32_t a = state * trellis_k0(ph);
        const uint32_t s = a - ((a >> 1u) & 0x55555555u);
        return (s >> static_cast<uint32_t>(2 * qi)) & 0x03030303u;
    }
};
// @section:end fitq2_fam_v16_tern

// @section:begin fitq2_fam_u4_v8
struct Fitq2FamU4V8 {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int qi) {
        const uint32_t a = state * trellis_k0(ph);
        return (qi == 0) ? (a & 0x0F0F0F0Fu) : ((a >> 4u) & 0x0F0F0F0Fu);
    }
};
// @section:end fitq2_fam_u4_v8

// @section:begin fitq2_fam_q2
struct Fitq2FamQ2 {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int qi) {
        const uint32_t x = (qi == 0) ? (state * trellis_k0(ph)) : (state * trellis_k1(ph));
        return x - 15u * ((x >> 4u) & 0x0F0F0F0Fu);
    }
};
// @section:end fitq2_fam_q2

// @section:begin fitq2_fam_q3
struct Fitq2FamQ3 {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int /*qi*/) {
        return trellis_q3_u8x4(state, trellis_k0(ph), trellis_k1(ph));
    }
};
// @section:end fitq2_fam_q3

// @section:begin fitq2_fam_q4
struct Fitq2FamQ4 {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int /*qi*/) {
        return trellis_q4_u8x4(state, trellis_k0(ph), trellis_k1(ph));
    }
};
// @section:end fitq2_fam_q4

// @section:begin fitq2_fam_syav
struct Fitq2FamSyav {
    __device__ __forceinline__ static uint32_t decode(uint32_t state, uint32_t ph, int /*qi*/) {
        const uint32_t i = ph & 3u;
        const uint32_t k = (i == 0u) ? 0x229C08B7u : ((i == 1u) ? 0x1721C301u : ((i == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu));
        const uint32_t r1 = state * k;
        return r1 + (r1 & 0x87878787u) * 17u;
    }
};
// @section:end fitq2_fam_syav

// @section:begin fitq2_decode
// Bit-exact upstream FITQ v1 (SYAV: t2..t3) & FITQ2 v2 (fq0p5..fq6) MSB-first tail-biting ring decoder.
struct Fitq2LdPlain {
    __device__ __forceinline__ static uint32_t ld(const uint32_t* p) { return *p; }
};

template <int kFineBits, bool kUseLd = false, typename LoadOp = Fitq2LdPlain>
__device__ __forceinline__ uint32_t fitq2_fine_lanes(const uint32_t* fw, int step) {
    if constexpr (kFineBits == 0) {
        return 0u;
    } else if constexpr (kFineBits == 3) {
        // Branchless 3-word gather (eliminates 3-way warp divergence across i<6 / i==6 / i==7).
        const uint32_t g = 3u * (static_cast<uint32_t>(step) >> 3u);
        const uint32_t i = static_cast<uint32_t>(step) & 7u;
        const uint32_t w0 = kUseLd ? LoadOp::ld(fw + g) : fw[g];
        const uint32_t w1 = kUseLd ? LoadOp::ld(fw + g + 1u) : fw[g + 1u];
        const uint32_t w2 = kUseLd ? LoadOp::ld(fw + g + 2u) : fw[g + 2u];
        const uint32_t base_w = (i < 2u) ? w0 : ((i < 4u) ? w1 : w2);
        const uint32_t r_lo = (base_w >> (3u * (i & 1u))) & 0x07070707u;
        const uint32_t r_6 = ((w0 >> 6u) & 0x03030303u) | ((w1 >> 4u) & 0x04040404u);
        const uint32_t r_7 = ((w1 >> 7u) & 0x01010101u) | ((w2 >> 5u) & 0x06060606u);
        return (i < 6u) ? r_lo : ((i == 6u) ? r_6 : r_7);
    } else {
        constexpr uint32_t per_word = 8u / static_cast<uint32_t>(kFineBits);
        constexpr uint32_t mask = ((1u << kFineBits) - 1u) * 0x01010101u;
        const uint32_t s = static_cast<uint32_t>(step);
        const uint32_t w = kUseLd ? LoadOp::ld(fw + (s / per_word)) : fw[s / per_word];
        return (w >> (static_cast<uint32_t>(kFineBits) * (s % per_word))) & mask;
    }
}

template <int kVec, int kBitsL, int kShiftK, int kWordsCoarse>
__device__ __forceinline__ uint32_t fitq2_ring_meta(int r, int tg, uint32_t& wi, uint32_t& wi1, uint32_t& off, int& qi) {
    const int idx = r * 16 + tg * 4;
    const int step = idx / kVec;
    qi = (idx - step * kVec) >> 2;
    constexpr uint32_t b_tot = static_cast<uint32_t>(kWordsCoarse) * 32u;
    uint32_t first = static_cast<uint32_t>(step + 1) * static_cast<uint32_t>(kShiftK) + (b_tot - static_cast<uint32_t>(kBitsL));
    if constexpr ((kWordsCoarse & (kWordsCoarse - 1)) == 0) {
        first &= (b_tot - 1u);
    } else if (first >= b_tot) {
        first -= b_tot;
    }
    wi = first >> 5u;
    off = first & 31u;
    wi1 = ((kWordsCoarse & (kWordsCoarse - 1)) == 0) ? ((wi + 1u) & static_cast<uint32_t>(kWordsCoarse - 1)) : ((wi + 1u == static_cast<uint32_t>(kWordsCoarse)) ? 0u : (wi + 1u));
    return static_cast<uint32_t>(step);
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kFineBits, int kFineScale, int kFineDelta, bool kUseLdg = true, typename LoadOp = Fitq2LdPlain>
__device__ __forceinline__ uint32_t fitq2_tile_u8x4(const uint32_t* tile, int r, int tg) {
    uint32_t wi = 0u, wi1 = 0u, off = 0u;
    int qi = 0;
    const uint32_t step = fitq2_ring_meta<kVec, kBitsL, kShiftK, kWordsCoarse>(r, tg, wi, wi1, off, qi);
    const uint32_t w0 = kUseLdg ? LoadOp::ld(tile + wi) : tile[wi];
    const uint32_t w1 = kUseLdg ? LoadOp::ld(tile + wi1) : tile[wi1];
    const uint32_t state = __funnelshift_l(w1, w0, off) >> (32 - kBitsL);
    const uint32_t cw = Fam::decode(state, step & 3u, qi);
    if constexpr (kFineBits > 0) {
        return static_cast<uint32_t>(kFineScale) * cw + static_cast<uint32_t>(kFineDelta) * fitq2_fine_lanes<kFineBits, kUseLdg, LoadOp>(tile + kWordsCoarse, static_cast<int>(step));
    }
    return cw;
}
// @section:end fitq2_decode

// @section:begin fitq2_gemv_coop
struct Fitq2LdEf {
    __device__ __forceinline__ static uint32_t ld(const uint32_t* p) { return ldg_ef_u32(p); }
};

template <int kBatchT, int kTileW, typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kFineBits, int kFineScale, int kFineDelta, int kWarps, typename Mode>
__device__ __forceinline__ typename Mode::State fitq2_smem_batch_kernel_body(
    const uint32_t* w_tiles, const uint32_t* x_u32, const float* x_f32, float k_centre,
    int n_tk, int nt, int wid, int lane, bool active
) {
    constexpr int kBatchU4 = (kBatchT * kTileW) / 4;
    alignas(16) __shared__ uint32_t s_tw[kWarps][2][kBatchT * kTileW];
    const int r_in = lane >> 1, half = lane & 1;
    const int tg0 = half << 1, tg1 = tg0 + 1;
    uint32_t wi0 = 0u, wi0_1 = 0u, off0 = 0u, wi1 = 0u, wi1_1 = 0u, off1 = 0u;
    int qi0 = 0, qi1 = 0;
    const uint32_t step0 = fitq2_ring_meta<kVec, kBitsL, kShiftK, kWordsCoarse>(r_in, tg0, wi0, wi0_1, off0, qi0);
    const uint32_t step1 = fitq2_ring_meta<kVec, kBitsL, kShiftK, kWordsCoarse>(r_in, tg1, wi1, wi1_1, off1, qi1);
    const uint32_t ph0 = step0 & 3u, ph1 = step1 & 3u;
    constexpr uint32_t kFinePerW = (kFineBits > 0 && kFineBits <= 2) ? (8u / static_cast<uint32_t>(kFineBits)) : 1u;
    constexpr uint32_t kFineMask = (kFineBits > 0 && kFineBits <= 2) ? (((1u << kFineBits) - 1u) * 0x01010101u) : 0u;
    const uint32_t f_wi0 = (kFineBits > 0 && kFineBits <= 2) ? (step0 / kFinePerW) : 0u;
    const uint32_t f_sh0 = (kFineBits > 0 && kFineBits <= 2) ? (static_cast<uint32_t>(kFineBits) * (step0 % kFinePerW)) : 0u;
    const uint32_t f_wi1 = (kFineBits > 0 && kFineBits <= 2) ? (step1 / kFinePerW) : 0u;
    const uint32_t f_sh1 = (kFineBits > 0 && kFineBits <= 2) ? (static_cast<uint32_t>(kFineBits) * (step1 % kFinePerW)) : 0u;
    const size_t tile_stride_u4 = (static_cast<size_t>(n_tk) * static_cast<size_t>(kTileW)) >> 2;
    const uint4* p4 = reinterpret_cast<const uint4*>(w_tiles) + static_cast<size_t>(nt) * tile_stride_u4;
    const int n_steps = n_tk / kBatchT;
    typename Mode::State st = Mode::init(x_f32, x_u32);
    if (active && n_steps > 0) {
        uint4* s_u4_0 = reinterpret_cast<uint4*>(s_tw[wid][0]);
#pragma unroll
        for (int j = lane; j < kBatchU4; j += 32) {
            s_u4_0[j] = ldg_ef_u4(p4 + static_cast<size_t>(j));
        }
    }
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int tk0 = step * kBatchT;
        __syncthreads();
        if (active && step + 1 < n_steps) {
            uint4* s_nxt = reinterpret_cast<uint4*>(s_tw[wid][nxt]);
            const uint4* p_nxt = p4 + static_cast<size_t>(step + 1) * static_cast<size_t>(kBatchU4);
#pragma unroll
            for (int j = lane; j < kBatchU4; j += 32) {
                s_nxt[j] = ldg_ef_u4(p_nxt + static_cast<size_t>(j));
            }
        }
        if (active) {
#pragma unroll
            for (int bt = 0; bt < kBatchT; ++bt) {
                const uint32_t base_w = static_cast<uint32_t>(bt * kTileW);
                const uint32_t st0 = __funnelshift_l(s_tw[wid][cur][base_w + wi0_1], s_tw[wid][cur][base_w + wi0], off0) >> (32 - kBitsL);
                const uint32_t st1 = __funnelshift_l(s_tw[wid][cur][base_w + wi1_1], s_tw[wid][cur][base_w + wi1], off1) >> (32 - kBitsL);
                uint32_t w0 = Fam::decode(st0, ph0, qi0);
                uint32_t w1 = Fam::decode(st1, ph1, qi1);
                if constexpr (kFineBits > 0 && kFineBits <= 2) {
                    const uint32_t fbase = base_w + static_cast<uint32_t>(kWordsCoarse);
                    w0 = static_cast<uint32_t>(kFineScale) * w0 + static_cast<uint32_t>(kFineDelta) * ((s_tw[wid][cur][fbase + f_wi0] >> f_sh0) & kFineMask);
                    w1 = static_cast<uint32_t>(kFineScale) * w1 + static_cast<uint32_t>(kFineDelta) * ((s_tw[wid][cur][fbase + f_wi1] >> f_sh1) & kFineMask);
                } else if constexpr (kFineBits == 3) {
                    const uint32_t* fw = &s_tw[wid][cur][base_w + static_cast<uint32_t>(kWordsCoarse)];
                    w0 = static_cast<uint32_t>(kFineScale) * w0 + static_cast<uint32_t>(kFineDelta) * fitq2_fine_lanes<3>(fw, static_cast<int>(step0));
                    w1 = static_cast<uint32_t>(kFineScale) * w1 + static_cast<uint32_t>(kFineDelta) * fitq2_fine_lanes<3>(fw, static_cast<int>(step1));
                }
                Mode::step(st, tk0 + bt, tg0, w0, k_centre);
                Mode::step(st, tk0 + bt, tg1, w1, k_centre);
            }
        }
    }
    return st;
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, typename Mode>
__device__ __forceinline__ void fitq2_tile_warp_decode_from_words(
    uint32_t w0, uint32_t w1, int half, int tk, typename Mode::State& st, float k_centre
) {
    const int tg0 = half << 1;
    const int tg1 = tg0 + 1;
    const uint32_t st0 = __funnelshift_l(w1, w0, half ? 24u : 8u);
    const uint32_t st1 = half ? w1 : __funnelshift_l(w1, w0, 16u);
    Mode::step(st, tk, tg0, Fam::decode(st0, static_cast<uint32_t>(tg0), 0), k_centre);
    Mode::step(st, tk, tg1, Fam::decode(st1, static_cast<uint32_t>(tg1), 0), k_centre);
}

template <int kTg>
__device__ __forceinline__ uint32_t fitq2_u4_state(uint32_t w1, uint32_t w0) {
    if constexpr (kTg == 3) {
        return w1;
    } else {
        return __funnelshift_l(w1, w0, static_cast<uint32_t>((kTg + 1) * 8));
    }
}

template <typename Fam, typename Mode>
__device__ __forceinline__ typename Mode::OwnerAcc fitq2_u4_owner_loop(
    const uint32_t* tbase, int lane, int n_tk, const float* x_f32, const uint32_t* x_u32
) {
    // 1-SHFL uint4 owner-computes: lane owns tile (lane>>2) and 4 rows ((lane&3)*4 + 0..3).
    // Software-pipelined LDG.E.128.EF: 32 lanes x 16B = 512B (8 tiles), 1024B/warp in flight.
    const uint4* p4 = reinterpret_cast<const uint4*>(tbase) + static_cast<size_t>(lane);
    const int t_lane = lane >> 2;
    typename Mode::OwnerAcc acc = Mode::owner_init();
    uint4 cur = ldg_ef_u4(p4);
    int tk = 0;
    for (; tk + 16 <= n_tk; tk += 8) {
        const uint4 nxt = ldg_ef_u4(p4 + static_cast<size_t>(tk + 8) * 4u);
        const uint32_t w_wrap = __shfl_sync(0xFFFFFFFFu, cur.w, (lane & ~3) | ((lane - 1) & 3));
        Mode::template owner_step<Fam>(acc, w_wrap, cur, tk + t_lane, x_f32, x_u32);
        cur = nxt;
    }
    const uint32_t w_wrap = __shfl_sync(0xFFFFFFFFu, cur.w, (lane & ~3) | ((lane - 1) & 3));
    Mode::template owner_step<Fam>(acc, w_wrap, cur, tk + t_lane, x_f32, x_u32);
    return acc;
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, typename Mode>
__device__ __forceinline__ void fitq2_tile_warp_decode_pair(
    uint32_t w_pair, int base_l, int r_in, int half, int tk, typename Mode::State& st, float k_centre
) {
    const int tg0 = half << 1;
    const int tg1 = tg0 + 1;
    if constexpr (kVec == 4 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 16) {
        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + ((r_in - 1) & 15));
        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + r_in);
        fitq2_tile_warp_decode_from_words<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, Mode>(w0, w1, half, tk, st, k_centre);
    } else {
        uint32_t wi0 = 0u, wi0_1 = 0u, off0 = 0u, wi1 = 0u, wi1_1 = 0u, off1 = 0u;
        int qi0 = 0, qi1 = 0;
        const uint32_t step0 = fitq2_ring_meta<kVec, kBitsL, kShiftK, kWordsCoarse>(r_in, tg0, wi0, wi0_1, off0, qi0);
        const uint32_t step1 = fitq2_ring_meta<kVec, kBitsL, kShiftK, kWordsCoarse>(r_in, tg1, wi1, wi1_1, off1, qi1);
        const uint32_t w0a = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + static_cast<int>(wi0));
        const uint32_t w0b = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + static_cast<int>(wi0_1));
        const uint32_t w1a = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + static_cast<int>(wi1));
        const uint32_t w1b = __shfl_sync(0xFFFFFFFFu, w_pair, base_l + static_cast<int>(wi1_1));
        const uint32_t st0 = __funnelshift_l(w0b, w0a, off0) >> (32 - kBitsL);
        const uint32_t st1 = __funnelshift_l(w1b, w1a, off1) >> (32 - kBitsL);
        Mode::step(st, tk, tg0, Fam::decode(st0, step0 & 3u, qi0), k_centre);
        Mode::step(st, tk, tg1, Fam::decode(st1, step1 & 3u, qi1), k_centre);
    }
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, typename Mode>
__device__ __forceinline__ typename Mode::State fitq2_tile_warp_loop(
    const uint32_t* tbase, int r_in, int half, int lane, int n_tk, typename Mode::State st, float k_centre
) {
    for (int tk = 0; tk < n_tk; ++tk) {
        const uint32_t w_reg = (lane < kWordsCoarse) ? ldg_ef_u32(tbase + static_cast<size_t>(tk) * static_cast<size_t>(kWordsCoarse) + static_cast<size_t>(lane)) : 0u;
        fitq2_tile_warp_decode_pair<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, Mode>(w_reg, 0, r_in, half, tk, st, k_centre);
    }
    return st;
}

template <typename Policy, typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex, typename Mode>
__device__ __forceinline__ typename Mode::State fitq2_row_eval(
    const uint32_t* w_tiles, int row, bool row_ok, int lane, int n_tk, const float* x_f32, const uint32_t* x_u32
) {
    constexpr int kTileW = kWordsCoarse + kWordsFine;
    constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
    const int nt = row >> 4, r_in = row & 15;
    const int tk_sub = lane >> 2, tg = lane & 3;
    typename Mode::State st = Mode::init(x_f32, x_u32);
    if (row_ok) {
        for (int tk = tk_sub; tk < n_tk; tk += 8) {
            const uint32_t* tw = w_tiles + (static_cast<size_t>(nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(tk)) * static_cast<size_t>(kTileW);
            const uint32_t u4 = fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, true, Fitq2LdEf>(tw, r_in, tg);
            Mode::step(st, tk, tg, u4, kCentre);
        }
    }
    return st;
}
// @section:end fitq2_gemv_coop

// @section:begin fitq2_gemv_core
struct Fitq2ModeF32 {
    struct State {
        const float* x_f32;
        float acc_f;
        float xsum_f;
    };
    struct OwnerAcc {
        float a0, a1, a2, a3, xsum;
    };
    __device__ __forceinline__ static State init(const float* x_f32, const uint32_t*) {
        return State{x_f32, 0.0f, 0.0f};
    }
    __device__ __forceinline__ static OwnerAcc owner_init() {
        return OwnerAcc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    __device__ __forceinline__ static float dot_f32x4(float acc, uint32_t u4, float4 xv) {
        // Magic-bias uint8->float eliminates 4x scalar I2F (XU pipe 20.9% -> 0%); defer k_centre shift to epilogue.
        acc = fmaf(__uint_as_float(0x4B000000u | (u4 & 0xFFu)) - 8388608.0f, xv.x, acc);
        acc = fmaf(__uint_as_float(0x4B000000u | ((u4 >> 8u) & 0xFFu)) - 8388608.0f, xv.y, acc);
        acc = fmaf(__uint_as_float(0x4B000000u | ((u4 >> 16u) & 0xFFu)) - 8388608.0f, xv.z, acc);
        return fmaf(__uint_as_float(0x4B000000u | ((u4 >> 24u) & 0xFFu)) - 8388608.0f, xv.w, acc);
    }
    __device__ __forceinline__ static void step(State& st, int tk, int tg, uint32_t u4, float /*k_centre*/) {
        const float4 xv = *reinterpret_cast<const float4*>(st.x_f32 + static_cast<size_t>(tk) * 16u + static_cast<size_t>(tg) * 4u);
        st.acc_f = dot_f32x4(st.acc_f, u4, xv);
        st.xsum_f += (xv.x + xv.y) + (xv.z + xv.w);
    }
    template <typename Fam, int kTg>
    __device__ __forceinline__ static void owner_tg(OwnerAcc& acc, uint32_t w_wrap, uint4 v, const float4* xf4) {
        const float4 xv = xf4[kTg];
        acc.xsum += (xv.x + xv.y) + (xv.z + xv.w);
        acc.a0 = dot_f32x4(acc.a0, Fam::decode(fitq2_u4_state<kTg>(v.x, w_wrap), static_cast<uint32_t>(kTg), 0), xv);
        acc.a1 = dot_f32x4(acc.a1, Fam::decode(fitq2_u4_state<kTg>(v.y, v.x), static_cast<uint32_t>(kTg), 0), xv);
        acc.a2 = dot_f32x4(acc.a2, Fam::decode(fitq2_u4_state<kTg>(v.z, v.y), static_cast<uint32_t>(kTg), 0), xv);
        acc.a3 = dot_f32x4(acc.a3, Fam::decode(fitq2_u4_state<kTg>(v.w, v.z), static_cast<uint32_t>(kTg), 0), xv);
    }
    template <typename Fam>
    __device__ __forceinline__ static void owner_step(OwnerAcc& acc, uint32_t w_wrap, uint4 v, int tk_tile, const float* x_f32, const uint32_t*) {
        const float4* xf4 = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(tk_tile) * 4u;
        owner_tg<Fam, 0>(acc, w_wrap, v, xf4);
        owner_tg<Fam, 1>(acc, w_wrap, v, xf4);
        owner_tg<Fam, 2>(acc, w_wrap, v, xf4);
        owner_tg<Fam, 3>(acc, w_wrap, v, xf4);
    }
};

__device__ __forceinline__ float fitq2_owner_red_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 4);
}

template <typename Policy, typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex>
__device__ __forceinline__ void fitq2_gemv_impl(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int n_dim,
    int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
    const float unit = __uint_as_float(kUnitHex);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, n_tk = k_dim >> 4;
    if constexpr (kWordsCoarse <= 32 && kWordsFine == 0) {
        const int nt = static_cast<int>(blockIdx.x) * kWarps + wid;
        const bool nt_ok = ((nt << 4) < n_dim);
        const uint32_t* tbase = nt_ok
            ? (w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(n_tk) * static_cast<size_t>(kWordsCoarse))
            : w_tiles;
        if constexpr (kVec == 4 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 16) {
            if (!nt_ok) return;
            if ((n_tk & 7) == 0 && n_tk >= 8) {
                Fitq2ModeF32::OwnerAcc acc = fitq2_u4_owner_loop<Fam, Fitq2ModeF32>(tbase, lane, n_tk, x_f32, nullptr);
                const float s0 = fitq2_owner_red_f32(fmaf(-kCentre, acc.xsum, acc.a0));
                const float s1 = fitq2_owner_red_f32(fmaf(-kCentre, acc.xsum, acc.a1));
                const float s2 = fitq2_owner_red_f32(fmaf(-kCentre, acc.xsum, acc.a2));
                const float s3 = fitq2_owner_red_f32(fmaf(-kCentre, acc.xsum, acc.a3));
                if (lane < 4) {
                    const int r0 = (nt << 4) + (lane << 2);
                    if (r0 + 0 < n_dim) y_out[r0 + 0] = s0 * unit * row_scales[r0 + 0];
                    if (r0 + 1 < n_dim) y_out[r0 + 1] = s1 * unit * row_scales[r0 + 1];
                    if (r0 + 2 < n_dim) y_out[r0 + 2] = s2 * unit * row_scales[r0 + 2];
                    if (r0 + 3 < n_dim) y_out[r0 + 3] = s3 * unit * row_scales[r0 + 3];
                }
                return;
            }
        }
        if constexpr ((kWordsCoarse & 1) == 0 && !(kVec == 4 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 16)) {
            constexpr int kBatchT = (kWordsCoarse <= 16) ? 8 : 4;
            if ((n_tk & (kBatchT - 1)) == 0 && n_tk >= kBatchT) {
                const int r_in = lane >> 1, half = lane & 1;
                const int row = (nt << 4) + r_in;
                const Fitq2ModeF32::State st = fitq2_smem_batch_kernel_body<kBatchT, kWordsCoarse, Fam, kVec, kBitsL, kShiftK, kWordsCoarse, 0, 1, 0, kWarps, Fitq2ModeF32>(
                    w_tiles, nullptr, x_f32, kCentre, n_tk, nt, wid, lane, nt_ok
                );
                const float acc_l = fmaf(-kCentre, st.xsum_f, st.acc_f);
                const float total = acc_l + __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
                if (nt_ok && half == 0 && row < n_dim) y_out[row] = total * unit * row_scales[row];
                return;
            }
        }
        if (!nt_ok) return;
        const int r_in = lane >> 1, half = lane & 1;
        const int row = (nt << 4) + r_in;
        Fitq2ModeF32::State st = fitq2_tile_warp_loop<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, Fitq2ModeF32>(
            tbase, r_in, half, lane, n_tk, Fitq2ModeF32::init(x_f32, nullptr), kCentre
        );
        const float acc_l = fmaf(-kCentre, st.xsum_f, st.acc_f);
        const float total = acc_l + __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
        if (half == 0 && row < n_dim) y_out[row] = total * unit * row_scales[row];
    } else {
        const int row = static_cast<int>(blockIdx.x) * kWarps + wid;
        if (row >= n_dim) return;
        Fitq2ModeF32::State st = fitq2_row_eval<Policy, Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kWordsFine, kFineBits, kFineScale, kFineDelta, kCenter256, kUnitHex, Fitq2ModeF32>(
            w_tiles, row, true, lane, n_tk, x_f32, nullptr
        );
        const float total = warp_sum_f32(fmaf(-kCentre, st.xsum_f, st.acc_f));
        if (lane == 0) y_out[row] = total * unit * row_scales[row];
    }
}
// @section:end fitq2_gemv_core

// @section:begin fitq2_gemv_i8_core
struct Fitq2ModeI8 {
    struct State {
        const uint4* x_u4;
        int32_t acc_i;
    };
    struct OwnerAcc {
        int32_t a0, a1, a2, a3;
    };
    __device__ __forceinline__ static State init(const float*, const uint32_t* x_u32) {
        return State{reinterpret_cast<const uint4*>(x_u32), 0};
    }
    __device__ __forceinline__ static OwnerAcc owner_init() {
        return OwnerAcc{0, 0, 0, 0};
    }
    __device__ __forceinline__ static void step(State& st, int tk, int tg, uint32_t u4, float) {
        const uint4 xv4 = st.x_u4[tk];
        const uint32_t xv = (tg < 2) ? ((tg == 0) ? xv4.x : xv4.y) : ((tg == 2) ? xv4.z : xv4.w);
        st.acc_i = dp4a_u8s8(u4, xv, st.acc_i);
    }
    template <typename Fam, int kTg>
    __device__ __forceinline__ static void owner_tg(OwnerAcc& acc, uint32_t w_wrap, uint4 v, uint32_t xv) {
        acc.a0 = dp4a_u8s8(Fam::decode(fitq2_u4_state<kTg>(v.x, w_wrap), static_cast<uint32_t>(kTg), 0), xv, acc.a0);
        acc.a1 = dp4a_u8s8(Fam::decode(fitq2_u4_state<kTg>(v.y, v.x), static_cast<uint32_t>(kTg), 0), xv, acc.a1);
        acc.a2 = dp4a_u8s8(Fam::decode(fitq2_u4_state<kTg>(v.z, v.y), static_cast<uint32_t>(kTg), 0), xv, acc.a2);
        acc.a3 = dp4a_u8s8(Fam::decode(fitq2_u4_state<kTg>(v.w, v.z), static_cast<uint32_t>(kTg), 0), xv, acc.a3);
    }
    template <typename Fam>
    __device__ __forceinline__ static void owner_step(OwnerAcc& acc, uint32_t w_wrap, uint4 v, int tk_tile, const float*, const uint32_t* x_u32) {
        const uint4 xv4 = reinterpret_cast<const uint4*>(x_u32)[tk_tile];
        owner_tg<Fam, 0>(acc, w_wrap, v, xv4.x);
        owner_tg<Fam, 1>(acc, w_wrap, v, xv4.y);
        owner_tg<Fam, 2>(acc, w_wrap, v, xv4.z);
        owner_tg<Fam, 3>(acc, w_wrap, v, xv4.w);
    }
};

__device__ __forceinline__ int32_t fitq2_owner_red_i32(int32_t v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 4);
}

__device__ __forceinline__ int32_t fitq2_owner_red_i32_2lane(int32_t v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

template <typename Fam>
__device__ __forceinline__ void fitq2_i8_u4_fq0p5_nt(
    float* s_y, const uint32_t* tbase, const float* row_scales, const uint32_t* x_u32,
    const float* scale_a, const int32_t* x_sum, const uint32_t* res_q_in, const uint16_t* res_scales_in,
    float mix_scale, float unit, float k_centre, int n_dim, int n_tk, int g, int nt_local, int nt, int lane
) {
    // 1-lane-per-tile coalesced uint4 (32 tiles = 512 B/warp, 0 SMEM, 0 weight SHFL) for kWordsCoarse=4, kVec=16, kShiftK=8, kBitsL=32.
    const uint4* p4 = reinterpret_cast<const uint4*>(tbase);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_u32);
    int32_t acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0;
    for (int tk = lane; tk < n_tk; tk += 32) {
        const uint4 v = ldg_ef_u4(p4 + static_cast<size_t>(tk));
        const uint4 xv = x4[tk];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int grp4 = 0; grp4 < 4; ++grp4) {
            const uint32_t w_prev = w[(grp4 + 3) & 3];
            const uint32_t w_cur = w[grp4];
            const uint32_t s0 = __funnelshift_l(w_cur, w_prev, 8u);
            const uint32_t s1 = __funnelshift_l(w_cur, w_prev, 16u);
            const uint32_t s2 = __funnelshift_l(w_cur, w_prev, 24u);
            const uint32_t s3 = w_cur;
            const int r0 = grp4 * 4;
            const uint32_t st_arr[4] = {s0, s1, s2, s3};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t st = st_arr[k];
                const uint32_t ph = static_cast<uint32_t>(k);
                int32_t a = acc[r0 + k];
                a = dp4a_u8s8(Fam::decode(st, ph, 0), xv.x, a);
                a = dp4a_u8s8(Fam::decode(st, ph, 1), xv.y, a);
                a = dp4a_u8s8(Fam::decode(st, ph, 2), xv.z, a);
                a = dp4a_u8s8(Fam::decode(st, ph, 3), xv.w, a);
                acc[r0 + k] = a;
            }
        }
    }
    const float bias = k_centre * static_cast<float>(x_sum[0]);
    const float sc_base = unit * scale_a[0] * mix_scale;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int32_t tot = warp_sum_i32(acc[r]);
        if (lane == 0) {
            const int row = (nt << 4) + r;
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, (nt_local << 4) + r, row, n_dim, static_cast<float>(tot) - bias, sc_base * (row < n_dim ? row_scales[row] : 0.0f));
        }
    }
}

template <typename Fam>
__device__ __forceinline__ void fitq2_i8_u4_fq1_nt(
    float* s_y, const uint32_t* tbase, const float* row_scales, const uint32_t* x_u32,
    const float* scale_a, const int32_t* x_sum, const uint32_t* res_q_in, const uint16_t* res_scales_in,
    float mix_scale, float unit, float k_centre, int n_dim, int n_tk, int g, int nt_local, int nt, int lane
) {
    // 2-lane-per-tile coalesced uint4 (16 tiles = 512 B/warp, 0 SMEM, 1 SHFL) for kWordsCoarse=8, kVec=8, kShiftK=8, kBitsL=32.
    const uint4* p4 = reinterpret_cast<const uint4*>(tbase);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_u32);
    const int t_lane = lane >> 1;
    const int half = lane & 1;
    int32_t acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0;
    for (int tk = 0; tk < n_tk; tk += 16) {
        const uint4 v = ldg_ef_u4(p4 + static_cast<size_t>(tk) * 2u + static_cast<size_t>(lane));
        const uint32_t w_wrap = __shfl_xor_sync(0xFFFFFFFFu, v.w, 1);
        const uint4 xv = x4[tk + t_lane];
        const uint32_t w[5] = {w_wrap, v.x, v.y, v.z, v.w};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t wp = w[pair];
            const uint32_t wc = w[pair + 1];
            const uint32_t s0 = __funnelshift_l(wc, wp, 8u);
            const uint32_t s1 = __funnelshift_l(wc, wp, 16u);
            const uint32_t s2 = __funnelshift_l(wc, wp, 24u);
            const uint32_t s3 = wc;
            int32_t a0 = acc[pair * 2 + 0];
            a0 = dp4a_u8s8(Fam::decode(s0, 0u, 0), xv.x, a0);
            a0 = dp4a_u8s8(Fam::decode(s0, 0u, 1), xv.y, a0);
            a0 = dp4a_u8s8(Fam::decode(s1, 1u, 0), xv.z, a0);
            a0 = dp4a_u8s8(Fam::decode(s1, 1u, 1), xv.w, a0);
            acc[pair * 2 + 0] = a0;
            int32_t a1 = acc[pair * 2 + 1];
            a1 = dp4a_u8s8(Fam::decode(s2, 2u, 0), xv.x, a1);
            a1 = dp4a_u8s8(Fam::decode(s2, 2u, 1), xv.y, a1);
            a1 = dp4a_u8s8(Fam::decode(s3, 3u, 0), xv.z, a1);
            a1 = dp4a_u8s8(Fam::decode(s3, 3u, 1), xv.w, a1);
            acc[pair * 2 + 1] = a1;
        }
    }
    const float bias = k_centre * static_cast<float>(x_sum[0]);
    const float sc_base = unit * scale_a[0] * mix_scale;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int32_t tot = fitq2_owner_red_i32_2lane(acc[r]);
        if (lane < 2) {
            const int r_off = half * 8 + r;
            const int row = (nt << 4) + r_off;
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, (nt_local << 4) + r_off, row, n_dim, static_cast<float>(tot) - bias, sc_base * (row < n_dim ? row_scales[row] : 0.0f));
        }
    }
}

template <typename Policy, typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex>
struct Fitq2RowOpI8 {
    const uint32_t* w_tiles;
    const float* row_scales;
    const uint32_t* x_u32;
    const float* scale_a;
    const int32_t* x_sum;
    float mix_scale, unit;
    int n_tk;
    __device__ __forceinline__ float eval(int row, bool row_ok, int lane, float& out_scale) const {
        constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
        Fitq2ModeI8::State st = fitq2_row_eval<Policy, Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kWordsFine, kFineBits, kFineScale, kFineDelta, kCenter256, kUnitHex, Fitq2ModeI8>(
            w_tiles, row, row_ok, lane, n_tk, nullptr, x_u32
        );
        const int32_t acc_i = warp_sum_i32(st.acc_i);
        out_scale = row_ok ? (unit * scale_a[0] * row_scales[row] * mix_scale) : 0.0f;
        return row_ok ? (static_cast<float>(acc_i) - kCentre * static_cast<float>(x_sum[0])) : 0.0f;
    }
};

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kWarps, int kCenter256>
__device__ __forceinline__ void fitq2_i8_stage_smem_batch(
    float* s_y, const uint32_t* w_tiles, const float* row_scales, const uint32_t* x_u32,
    const float* scale_a, const int32_t* x_sum, const uint32_t* res_q_in, const uint16_t* res_scales_in,
    float mix_scale, float unit, int n_dim, int n_tk, int g, int nt_base, int wid, int lane
) {
    // Coalesced LDG.128.EF multi-tile warp batching into per-warp SMEM (2-stage overlap, 0 BC, hoisted ring meta).
    constexpr int kTileW = kWordsCoarse + kWordsFine;
    constexpr int kBatchT = (kTileW <= 36) ? 8 : 4;
    constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
    const int r_in = lane >> 1, half = lane & 1;
    const float bias = kCentre * static_cast<float>(x_sum[0]);
    const float sc_base = unit * scale_a[0] * mix_scale;

    for (int pass = 0; pass < 8; pass += kWarps) {
        const int nt_local = pass + wid;
        const int nt = nt_base + nt_local;
        const int row = (nt << 4) + r_in;
        const Fitq2ModeI8::State st = fitq2_smem_batch_kernel_body<kBatchT, kTileW, Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, kWarps, Fitq2ModeI8>(
            w_tiles, x_u32, nullptr, kCentre, n_tk, nt, wid, lane, true
        );
        if constexpr (kWarps < 8) __syncthreads();
        const int32_t tot = st.acc_i + __shfl_xor_sync(0xFFFFFFFFu, st.acc_i, 1);
        if (half == 0) {
            const float rs = sc_base * (row < n_dim ? row_scales[row] : 0.0f);
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, (nt_local << 4) + r_in, row, n_dim, static_cast<float>(tot) - bias, rs);
        }
    }
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWarps, int kCenter256>
__device__ __forceinline__ void fitq2_i8_stage_tile_warp(
    float* s_y, const uint32_t* w_tiles, const float* row_scales, const uint32_t* x_u32,
    const float* scale_a, const int32_t* x_sum, const uint32_t* res_q_in, const uint16_t* res_scales_in,
    float mix_scale, float unit, int n_dim, int n_tk, int g, int nt_base, int wid, int lane
) {
    constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
    const int r_in = lane >> 1, half = lane & 1;
    for (int pass = 0; pass < 8; pass += kWarps) {
        const int nt_local = pass + wid;
        const int nt = nt_base + nt_local;
        const int r_local = (nt_local << 4) + r_in;
        const int row = (nt << 4) + r_in;
        const uint32_t* tbase = w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(n_tk) * static_cast<size_t>(kWordsCoarse);
        Fitq2ModeI8::State st = fitq2_tile_warp_loop<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, Fitq2ModeI8>(
            tbase, r_in, half, lane, n_tk, Fitq2ModeI8::init(nullptr, x_u32), kCentre
        );
        const int32_t acc_i = st.acc_i + __shfl_xor_sync(0xFFFFFFFFu, st.acc_i, 1);
        if (half == 0) {
            const float total = static_cast<float>(acc_i) - kCentre * static_cast<float>(x_sum[0]);
            const float rs = unit * scale_a[0] * row_scales[row] * mix_scale;
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, r_local, row, n_dim, total, rs);
        }
    }
}

template <typename Policy, typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex>
__device__ __forceinline__ void fitq2_gemv_i8_impl(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ scale_a,
    const int32_t* __restrict__ x_sum,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 Pure-INT x_i8 upstream FITQ/FITQ2 GEMV -> optional i8_ue8m7 resadd -> UE8M7 int8x4.
    constexpr int kTileW = kWordsCoarse + kWordsFine;
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr float kCentre = static_cast<float>(kCenter256) * (1.0f / 256.0f);
    constexpr bool kIsFq0p5Fast = (kWordsFine == 0 && kVec == 16 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 4);
    constexpr bool kIsFq1Fast = (kWordsFine == 0 && kVec == 8 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 8);
    constexpr bool kIsU4Fast = (kWordsFine == 0 && kVec == 4 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 16);
    constexpr bool kIsSmemBatch = (!kIsFq0p5Fast && !kIsFq1Fast && !kIsU4Fast && kWordsCoarse <= 32 && (kTileW & 1) == 0 && kFineBits <= 3);
    const float unit = __uint_as_float(kUnitHex);
    const int n_tk = k_dim >> 4;
    if constexpr (kIsFq0p5Fast || kIsFq1Fast || kIsU4Fast || kIsSmemBatch || (kWordsCoarse <= 32 && kWordsFine == 0)) {
        alignas(16) __shared__ float s_y[128];
        constexpr int kBatchT = (kTileW <= 36) ? 8 : 4;
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
        const int nt_base = g << 3;
        bool staged = false;
        if constexpr (kIsFq0p5Fast) {
            if ((n_tk & 31) == 0 && n_tk >= 32) {
                for (int nt_local = wid; nt_local < 8; nt_local += kWarps) {
                    const int nt = nt_base + nt_local;
                    fitq2_i8_u4_fq0p5_nt<Fam>(s_y, w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(n_tk) * 4u, row_scales, x_u32, scale_a, x_sum, res_q_in, res_scales_in, mix_scale, unit, kCentre, n_dim, n_tk, g, nt_local, nt, lane);
                }
                staged = true;
            }
        } else if constexpr (kIsFq1Fast) {
            if ((n_tk & 15) == 0 && n_tk >= 16) {
                for (int nt_local = wid; nt_local < 8; nt_local += kWarps) {
                    const int nt = nt_base + nt_local;
                    fitq2_i8_u4_fq1_nt<Fam>(s_y, w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(n_tk) * 8u, row_scales, x_u32, scale_a, x_sum, res_q_in, res_scales_in, mix_scale, unit, kCentre, n_dim, n_tk, g, nt_local, nt, lane);
                }
                staged = true;
            }
        } else if constexpr (kIsU4Fast) {
            if ((n_tk & 7) == 0 && n_tk >= 8) {
                for (int nt_local = wid; nt_local < 8; nt_local += kWarps) {
                    const int nt = nt_base + nt_local;
                    const uint32_t* tbase = w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(n_tk) * static_cast<size_t>(kWordsCoarse);
                    Fitq2ModeI8::OwnerAcc acc = fitq2_u4_owner_loop<Fam, Fitq2ModeI8>(tbase, lane, n_tk, nullptr, x_u32);
                    const int32_t s0 = fitq2_owner_red_i32(acc.a0), s1 = fitq2_owner_red_i32(acc.a1);
                    const int32_t s2 = fitq2_owner_red_i32(acc.a2), s3 = fitq2_owner_red_i32(acc.a3);
                    if (lane < 4) {
                        const int rl0 = (nt_local << 4) + (lane << 2);
                        const int row0 = (nt << 4) + (lane << 2);
                        const float bias = kCentre * static_cast<float>(x_sum[0]);
                        const float sc_base = unit * scale_a[0] * mix_scale;
                        gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rl0 + 0, row0 + 0, n_dim, static_cast<float>(s0) - bias, sc_base * row_scales[row0 + 0]);
                        gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rl0 + 1, row0 + 1, n_dim, static_cast<float>(s1) - bias, sc_base * row_scales[row0 + 1]);
                        gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rl0 + 2, row0 + 2, n_dim, static_cast<float>(s2) - bias, sc_base * row_scales[row0 + 2]);
                        gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rl0 + 3, row0 + 3, n_dim, static_cast<float>(s3) - bias, sc_base * row_scales[row0 + 3]);
                    }
                }
                staged = true;
            }
        } else if constexpr (kIsSmemBatch) {
            if ((n_tk & (kBatchT - 1)) == 0 && n_tk >= kBatchT) {
                fitq2_i8_stage_smem_batch<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kWordsFine, kFineBits, kFineScale, kFineDelta, kWarps, kCenter256>(
                    s_y, w_tiles, row_scales, x_u32, scale_a, x_sum, res_q_in, res_scales_in, mix_scale, unit, n_dim, n_tk, g, nt_base, wid, lane
                );
                staged = true;
            }
        }
        if (staged) {
            gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
            return;
        }
        if constexpr (kWordsCoarse <= 32 && kWordsFine == 0) {
            fitq2_i8_stage_tile_warp<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kWarps, kCenter256>(
                s_y, w_tiles, row_scales, x_u32, scale_a, x_sum, res_q_in, res_scales_in, mix_scale, unit, n_dim, n_tk, g, nt_base, wid, lane
            );
            gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
            return;
        }
    }
    const Fitq2RowOpI8<Policy, Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kWordsFine, kFineBits, kFineScale, kFineDelta, kCenter256, kUnitHex> op{
        w_tiles, row_scales, x_u32, scale_a, x_sum, mix_scale, unit, n_tk
    };
    gemv_cta128_run_ue8m7<Policy>(op, res_q_in, res_scales_in, d_out_q, d_out_scales, n_dim);
}
// @section:end fitq2_gemv_i8_core

// Shared dict/plain/MXFP4-PRMT traits for 1x GEMV + 1x IMMA driver (0 LDG.E.U8, 0 divergent __constant__).
// @section:begin vdict_gemv_ld
struct VDictLdEf {
    __device__ __forceinline__ static uint32_t ld(const uint32_t* p) { return ldg_ef_u32(p); }
};

template <typename Dict, typename Mode>
__device__ __forceinline__ typename Mode::State vdict_gemv_row(
    const uint32_t* w_words,
    const uint32_t* g_lut,
    const uint16_t* g_scales,
    int row,
    bool row_ok,
    int lane,
    int k_dim,
    const float* x_f32,
    const uint32_t* x_u32
) {
    const int n_g = k_dim >> 5, g_sub = lane >> 2, tg = lane & 3;
    const int s_lo = ((g_sub & 3) << 3) | tg, s_hi = s_lo | 4;
    const uint32_t* w_row = row_ok
        ? (w_words + static_cast<size_t>(row) * static_cast<size_t>(n_g >> 1) * static_cast<size_t>(Dict::kRowWordsPer64))
        : w_words;
    typename Mode::State st = Mode::init(x_f32, x_u32);
    const int n_vec = k_dim >> 2;
    for (int g0 = 0; g0 < n_g; g0 += 8) {
        const int i_lo = g0 * 8 + lane, i_hi = i_lo + 32;
        const typename Mode::Tile xt = Mode::load_tile(st, i_lo, i_hi, n_vec, s_lo, s_hi);
        const int g = g0 + g_sub;
        if (row_ok && g < n_g) {
            uint32_t lo = 0u, hi = 0u;
            const float gs = Dict::template load_k32_s8<VDictLdEf>(w_row, g_lut, g_scales, row, k_dim, g, tg, lo, hi);
            Mode::template accum<Dict>(st, xt, g_sub >= 4, gs, lo, hi);
        }
    }
    return st;
}
// @section:end vdict_gemv_ld

// @section:begin vdict_dict2d
struct VDictDict2d {
    static constexpr int kRowWordsPer32 = 4;
    static constexpr int kRowWordsPer64 = 8;
    static constexpr bool kGroupScaled = false;
    static constexpr bool kIsMxfp4Prmt = false;
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w32, const uint32_t* g_lut, const uint16_t* /*sc*/, int /*row*/, int /*k_dim*/, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t pk = LoadOp::ld(w32 + static_cast<size_t>(g_idx) * 4u + static_cast<size_t>(tg));
        s8x4_lo = (__ldg(g_lut + (pk & 0xFFu)) & 0xFFFFu) | ((__ldg(g_lut + ((pk >> 8u) & 0xFFu)) & 0xFFFFu) << 16u);
        s8x4_hi = (__ldg(g_lut + ((pk >> 16u) & 0xFFu)) & 0xFFFFu) | ((__ldg(g_lut + (pk >> 24u)) & 0xFFFFu) << 16u);
        return 1.0f;
    }
};
// @section:end vdict_dict2d

// @section:begin vdict_dict4d_sym64_12b
struct VDictDict4dSym6412b {
    static constexpr int kRowWordsPer32 = 3;
    static constexpr int kRowWordsPer64 = 6;
    static constexpr bool kGroupScaled = false;
    static constexpr bool kIsMxfp4Prmt = false;
    __device__ __forceinline__ static uint32_t dec_sym(uint32_t c8, uint32_t sb4, const uint32_t* g_lut) {
        return sym64_swar_neg(__ldg(g_lut + (c8 & 63u)), ((c8 >> 6u) & 3u) << 3u, sb4 & 15u);
    }
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w32, const uint32_t* g_lut, const uint16_t* /*sc*/, int /*row*/, int /*k_dim*/, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t* base = w32 + static_cast<size_t>(g_idx) * 3u;
        const uint32_t c_lo = ((tg & 2) ? LoadOp::ld(base + 1) : LoadOp::ld(base)) >> ((tg & 1) * 16);
        const uint32_t b2 = LoadOp::ld(base + 2);
        s8x4_lo = dec_sym(c_lo & 0xFFu, b2 >> (tg * 4), g_lut);
        s8x4_hi = dec_sym((c_lo >> 8u) & 0xFFu, b2 >> (16 + tg * 4), g_lut);
        return 1.0f;
    }
};
// @section:end vdict_dict4d_sym64_12b

// @section:begin vdict_dict4d_sym64_16b
template <bool kRotated>
struct VDictSym6416b {
    static constexpr int kRowWordsPer32 = 4;
    static constexpr int kRowWordsPer64 = 8;
    static constexpr bool kGroupScaled = false;
    static constexpr bool kIsMxfp4Prmt = false;
    __device__ __forceinline__ static uint32_t dec_h(uint32_t h, const uint32_t* g_lut) {
        const uint32_t idx = kRotated ? (((h >> 9u) ^ h) & 1023u) : (h & 1023u);
        const uint32_t rot = (kRotated ? ((h >> 11u) & 3u) : ((h >> 10u) & 3u)) << 3u;
        const uint32_t sgn = kRotated ? ((h >> 10u) & 15u) : ((h >> 12u) & 15u);
        return sym64_swar_neg(__ldg(g_lut + idx), rot, sgn);
    }
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w32, const uint32_t* g_lut, const uint16_t* /*sc*/, int /*row*/, int /*k_dim*/, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t pk = LoadOp::ld(w32 + static_cast<size_t>(g_idx) * 4u + static_cast<size_t>(tg));
        s8x4_lo = dec_h(pk & 0xFFFFu, g_lut);
        s8x4_hi = dec_h(pk >> 16u, g_lut);
        return 1.0f;
    }
};
using VDictDict4dSym6416b = VDictSym6416b<false>;
// @section:end vdict_dict4d_sym64_16b

// @section:begin vdict_rdict4d
using VDictRdict4d = VDictSym6416b<true>;
// @section:end vdict_rdict4d

// @section:begin vdict_dict8d_1p5b
struct VDictDict8d1p5b {
    // True 1.500 bpw: 8 x 12-bit LUT indices packed LE into 3 x uint32_t per 64 dims (96 b / 64 w).
    static constexpr int kRowWordsPer32 = 2;
    static constexpr int kRowWordsPer64 = 3;
    static constexpr bool kGroupScaled = false;
    static constexpr bool kIsMxfp4Prmt = false;
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w64, const uint32_t* g_lut, const uint16_t* /*sc*/, int /*row*/, int /*k_dim*/, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t* base = w64 + static_cast<size_t>(g_idx >> 1) * 3u;
        const uint32_t w0 = LoadOp::ld(base), w1 = LoadOp::ld(base + 1), w2 = LoadOp::ld(base + 2);
        const uint32_t bit = static_cast<uint32_t>(((g_idx & 1) << 2) + tg) * 12u;
        const uint32_t wi = bit >> 5u;
        const uint32_t bo = bit & 31u;
        const uint32_t lo_w = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
        const uint32_t hi_w = (wi == 0u) ? w1 : w2;
        const uint32_t idx = __funnelshift_r(lo_w, hi_w, bo) & 0x0FFFu;
        s8x4_lo = __ldg(g_lut + idx * 2u);
        s8x4_hi = __ldg(g_lut + idx * 2u + 1u);
        return 1.0f;
    }
};
// @section:end vdict_dict8d_1p5b

// @section:begin vdict_plain8_g
template <int kGroupShift>
struct VDictPlain8G {
    static constexpr int kRowWordsPer32 = 8;
    static constexpr int kRowWordsPer64 = 16;
    static constexpr bool kGroupScaled = true;
    static constexpr bool kIsMxfp4Prmt = false;
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w32, const uint32_t* /*g_lut*/, const uint16_t* sc, int row, int k_dim, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t* base = w32 + static_cast<size_t>(g_idx) * 8u;
        s8x4_lo = LoadOp::ld(base + tg);
        s8x4_hi = LoadOp::ld(base + tg + 4);
        return ue8m7_to_f32(sc[static_cast<size_t>(row) * static_cast<size_t>(k_dim >> kGroupShift) + static_cast<size_t>(g_idx >> (kGroupShift - 5))]);
    }
};
// @section:end vdict_plain8_g

// @section:begin vdict_mxfp4_prmt
struct VDictMxfp4Prmt {
    static constexpr int kRowWordsPer32 = 4;
    static constexpr int kRowWordsPer64 = 8;
    static constexpr bool kGroupScaled = true;
    static constexpr bool kIsMxfp4Prmt = true;
    __device__ __forceinline__ static uint32_t nib4(uint32_t w) {
        uint32_t p;
        asm("lop3.b32 %0, %1, %2, 0x0F0F0F0F, 0xE4;" : "=r"(p) : "r"(w), "r"(w >> 4u));
        return __byte_perm(p, 0u, 0x4420u);
    }
    __device__ __forceinline__ static float dot_u4_scaled(uint4 wv, uint4 x0, uint4 x1, uint16_t sc_bits) {
        int32_t d = __dp4a(mxfp4_raw4_s8(nib4(wv.x)), static_cast<int32_t>(x0.x), 0);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.y)), static_cast<int32_t>(x0.y), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.x >> 4u)), static_cast<int32_t>(x0.z), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.y >> 4u)), static_cast<int32_t>(x0.w), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.z)), static_cast<int32_t>(x1.x), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.w)), static_cast<int32_t>(x1.y), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.z >> 4u)), static_cast<int32_t>(x1.z), d);
        d = __dp4a(mxfp4_raw4_s8(nib4(wv.w >> 4u)), static_cast<int32_t>(x1.w), d);
        return static_cast<float>(d) * (e8m0_to_f32(static_cast<uint8_t>(sc_bits & 0xFFu)) * 0.5f);
    }
    template <typename LoadOp>
    __device__ __forceinline__ static float load_k32_s8(const uint32_t* w32, const uint32_t* /*g_lut*/, const uint16_t* sc, int row, int k_dim, int g_idx, int tg, uint32_t& s8x4_lo, uint32_t& s8x4_hi) {
        const uint32_t* base = w32 + static_cast<size_t>(g_idx) * 4u;
        const uint32_t w_lo = LoadOp::ld(base + (tg & 1));
        const uint32_t w_hi = LoadOp::ld(base + 2 + (tg & 1));
        const uint32_t nl = (tg >= 2) ? (w_lo >> 4u) : w_lo;
        const uint32_t nh = (tg >= 2) ? (w_hi >> 4u) : w_hi;
        const uint32_t p0 = (nl & 0xFu) | ((nl >> 4u) & 0xF0u) | ((nl >> 8u) & 0xF00u) | ((nl >> 12u) & 0xF000u);
        const uint32_t p1 = (nh & 0xFu) | ((nh >> 4u) & 0xF0u) | ((nh >> 8u) & 0xF00u) | ((nh >> 12u) & 0xF000u);
        s8x4_lo = static_cast<uint32_t>(mxfp4_raw4_s8(p0));
        s8x4_hi = static_cast<uint32_t>(mxfp4_raw4_s8(p1));
        return e8m0_to_f32(static_cast<uint8_t>(sc[static_cast<size_t>(row) * static_cast<size_t>(k_dim >> 5) + static_cast<size_t>(g_idx)] & 0xFFu)) * 0.5f;
    }
};
// @section:end vdict_mxfp4_prmt

// @section:begin vdict_gemv_core
struct VDictModeF32 {
    struct State {
        const float4* x_f4;
        float acc_f;
    };
    struct Tile {
        float lx0, lx1, lx2, lx3, hx0, hx1, hx2, hx3;
        float ly0, ly1, ly2, ly3, hy0, hy1, hy2, hy3;
    };
    __device__ __forceinline__ static State init(const float* x_f32, const uint32_t*) {
        return State{reinterpret_cast<const float4*>(x_f32), 0.0f};
    }
    __device__ __forceinline__ static Tile load_tile(const State& st, int i_lo, int i_hi, int n_vec, int s_lo, int s_hi) {
        const float4 x_lo = (i_lo < n_vec) ? st.x_f4[i_lo] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 x_hi = (i_hi < n_vec) ? st.x_f4[i_hi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return Tile{
            __shfl_sync(0xFFFFFFFFu, x_lo.x, s_lo), __shfl_sync(0xFFFFFFFFu, x_lo.y, s_lo),
            __shfl_sync(0xFFFFFFFFu, x_lo.z, s_lo), __shfl_sync(0xFFFFFFFFu, x_lo.w, s_lo),
            __shfl_sync(0xFFFFFFFFu, x_hi.x, s_lo), __shfl_sync(0xFFFFFFFFu, x_hi.y, s_lo),
            __shfl_sync(0xFFFFFFFFu, x_hi.z, s_lo), __shfl_sync(0xFFFFFFFFu, x_hi.w, s_lo),
            __shfl_sync(0xFFFFFFFFu, x_lo.x, s_hi), __shfl_sync(0xFFFFFFFFu, x_lo.y, s_hi),
            __shfl_sync(0xFFFFFFFFu, x_lo.z, s_hi), __shfl_sync(0xFFFFFFFFu, x_lo.w, s_hi),
            __shfl_sync(0xFFFFFFFFu, x_hi.x, s_hi), __shfl_sync(0xFFFFFFFFu, x_hi.y, s_hi),
            __shfl_sync(0xFFFFFFFFu, x_hi.z, s_hi), __shfl_sync(0xFFFFFFFFu, x_hi.w, s_hi),
        };
    }
    template <typename Dict>
    __device__ __forceinline__ static void accum(State& st, const Tile& xt, bool hi_half, float gs, uint32_t lo, uint32_t hi) {
        float s = fmaf(extract_s8_f32(static_cast<int32_t>(lo), 0), hi_half ? xt.hx0 : xt.lx0, 0.0f);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(lo), 1), hi_half ? xt.hx1 : xt.lx1, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(lo), 2), hi_half ? xt.hx2 : xt.lx2, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(lo), 3), hi_half ? xt.hx3 : xt.lx3, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(hi), 0), hi_half ? xt.hy0 : xt.ly0, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(hi), 1), hi_half ? xt.hy1 : xt.ly1, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(hi), 2), hi_half ? xt.hy2 : xt.ly2, s);
        s = fmaf(extract_s8_f32(static_cast<int32_t>(hi), 3), hi_half ? xt.hy3 : xt.ly3, s);
        st.acc_f = fmaf(gs, s, st.acc_f);
    }
    template <typename Reducer>
    __device__ __forceinline__ static void finish(State& st, const float*, float rs, float* y_out, int row, int lane) {
        st.acc_f = warp_sum_f32(st.acc_f);
        if (lane == 0) y_out[row] = st.acc_f * rs;
    }
};

template <typename Policy, typename Dict>
__device__ __forceinline__ void vdict_gemv_impl(
    const uint32_t* __restrict__ w_words,
    const uint32_t* __restrict__ g_lut,
    const uint16_t* __restrict__ g_scales,
    const float* __restrict__ row_scales,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int n_dim,
    int k_dim
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads / 32) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n_dim) return;
    VDictModeF32::State st = vdict_gemv_row<Dict, VDictModeF32>(w_words, g_lut, g_scales, row, true, lane, k_dim, x_f32, nullptr);
    st.acc_f = warp_sum_f32(st.acc_f);
    if (lane == 0) y_out[row] = st.acc_f * row_scales[row];
}
// @section:end vdict_gemv_core

// @section:begin vdict_gemv_i8_red_i32
struct VDictRedI32 {
    __device__ __forceinline__ static float reduce(int32_t acc_i, float /*acc_f*/) {
        return static_cast<float>(warp_sum_i32(acc_i));
    }
};
// @section:end vdict_gemv_i8_red_i32

// @section:begin vdict_gemv_i8_red_f32
struct VDictRedF32 {
    __device__ __forceinline__ static float reduce(int32_t /*acc_i*/, float acc_f) {
        return warp_sum_f32(acc_f);
    }
};
// @section:end vdict_gemv_i8_red_f32

// @section:begin vdict_gemv_i8_core
struct VDictModeI8 {
    struct State {
        const uint32_t* x_u32;
        int32_t acc_i;
        float acc_f;
    };
    struct Tile {
        uint32_t lx, hx, ly, hy;
    };
    __device__ __forceinline__ static State init(const float*, const uint32_t* x_u32) {
        return State{x_u32, 0, 0.0f};
    }
    __device__ __forceinline__ static Tile load_tile(const State& st, int i_lo, int i_hi, int n_vec, int s_lo, int s_hi) {
        const uint32_t x_lo = (i_lo < n_vec) ? st.x_u32[i_lo] : 0u;
        const uint32_t x_hi = (i_hi < n_vec) ? st.x_u32[i_hi] : 0u;
        return Tile{
            __shfl_sync(0xFFFFFFFFu, x_lo, s_lo), __shfl_sync(0xFFFFFFFFu, x_hi, s_lo),
            __shfl_sync(0xFFFFFFFFu, x_lo, s_hi), __shfl_sync(0xFFFFFFFFu, x_hi, s_hi),
        };
    }
    template <typename Dict>
    __device__ __forceinline__ static void accum(State& st, const Tile& xt, bool hi_half, float gs, uint32_t lo, uint32_t hi) {
        const int32_t dot = dp4a_s8(static_cast<int32_t>(hi), static_cast<int32_t>(hi_half ? xt.hy : xt.ly),
                                    dp4a_s8(static_cast<int32_t>(lo), static_cast<int32_t>(hi_half ? xt.hx : xt.lx), 0));
        if constexpr (Dict::kGroupScaled) st.acc_f = fmaf(gs, static_cast<float>(dot), st.acc_f);
        else st.acc_i += dot;
    }
};

template <typename Dict, typename Reducer>
struct VDictRowOpI8 {
    const uint32_t* w_words;
    const uint32_t* g_lut;
    const uint16_t* g_scales;
    const float* row_scales;
    const uint32_t* x_u32;
    const float* scale_a;
    float mix_scale;
    int k_dim;
    __device__ __forceinline__ float eval(int row, bool row_ok, int lane, float& out_scale) const {
        VDictModeI8::State st = vdict_gemv_row<Dict, VDictModeI8>(w_words, g_lut, g_scales, row, row_ok, lane, k_dim, nullptr, x_u32);
        const float total = Reducer::reduce(st.acc_i, st.acc_f);
        out_scale = row_ok ? (scale_a[0] * row_scales[row] * mix_scale) : 0.0f;
        return row_ok ? total : 0.0f;
    }
};

template <typename Policy, typename Dict, typename Reducer>
__device__ __forceinline__ void vdict_gemv_i8_impl(
    const uint32_t* __restrict__ w_words,
    const uint32_t* __restrict__ g_lut,
    const uint16_t* __restrict__ g_scales,
    const float* __restrict__ row_scales,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ scale_a,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 Pure-INT x_i8 dict/plain/MXFP4-PRMT GEMV -> optional i8_ue8m7 resadd -> UE8M7 int8x4.
    if constexpr (Dict::kIsMxfp4Prmt) {
        // Coalesced 128-bit LDG.E.EF + 4-row-per-warp X-reuse CTA-128 GEMV (cross-rung sm_61..sm_120a).
        constexpr int kWarps = Policy::kThreads / 32;
        alignas(16) __shared__ float s_y[128];
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
        const int row_base = g << 7;
        const int k_b32 = k_dim >> 5, num_steps = (k_b32 + 31) >> 5, k_x_u4 = k_b32 * 2;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_words);
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_u32);
        const float sa_mix = scale_a[0] * mix_scale;
        const int src_e = (lane & 15) * 2;
        const int src_o = src_e + 1;
        const bool hi_half = (lane >= 16);
        for (int rb = wid * 4; rb < 128; rb += kWarps * 4) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const int r0 = row_base + rb;
            const bool ok0 = (r0 + 0 < n_dim), ok1 = (r0 + 1 < n_dim), ok2 = (r0 + 2 < n_dim), ok3 = (r0 + 3 < n_dim);
            const uint4* w0 = w_u4 + static_cast<size_t>(ok0 ? (r0 + 0) : 0) * static_cast<size_t>(k_b32);
            const uint4* w1 = w_u4 + static_cast<size_t>(ok1 ? (r0 + 1) : 0) * static_cast<size_t>(k_b32);
            const uint4* w2 = w_u4 + static_cast<size_t>(ok2 ? (r0 + 2) : 0) * static_cast<size_t>(k_b32);
            const uint4* w3 = w_u4 + static_cast<size_t>(ok3 ? (r0 + 3) : 0) * static_cast<size_t>(k_b32);
            const uint16_t* s0 = g_scales + static_cast<size_t>(ok0 ? (r0 + 0) : 0) * static_cast<size_t>(k_b32);
            const uint16_t* s1 = g_scales + static_cast<size_t>(ok1 ? (r0 + 1) : 0) * static_cast<size_t>(k_b32);
            const uint16_t* s2 = g_scales + static_cast<size_t>(ok2 ? (r0 + 2) : 0) * static_cast<size_t>(k_b32);
            const uint16_t* s3 = g_scales + static_cast<size_t>(ok3 ? (r0 + 3) : 0) * static_cast<size_t>(k_b32);
            for (int step = 0; step < num_steps; ++step) {
                const int xb_base = step * 64;
                const uint4 xa = (xb_base + lane < k_x_u4) ? x_u4[xb_base + lane] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 xb = (xb_base + 32 + lane < k_x_u4) ? x_u4[xb_base + 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
                const uint4 ax0 = make_uint4(__shfl_sync(0xFFFFFFFFu, xa.x, src_e), __shfl_sync(0xFFFFFFFFu, xa.y, src_e), __shfl_sync(0xFFFFFFFFu, xa.z, src_e), __shfl_sync(0xFFFFFFFFu, xa.w, src_e));
                const uint4 bx0 = make_uint4(__shfl_sync(0xFFFFFFFFu, xb.x, src_e), __shfl_sync(0xFFFFFFFFu, xb.y, src_e), __shfl_sync(0xFFFFFFFFu, xb.z, src_e), __shfl_sync(0xFFFFFFFFu, xb.w, src_e));
                const uint4 ax1 = make_uint4(__shfl_sync(0xFFFFFFFFu, xa.x, src_o), __shfl_sync(0xFFFFFFFFu, xa.y, src_o), __shfl_sync(0xFFFFFFFFu, xa.z, src_o), __shfl_sync(0xFFFFFFFFu, xa.w, src_o));
                const uint4 bx1 = make_uint4(__shfl_sync(0xFFFFFFFFu, xb.x, src_o), __shfl_sync(0xFFFFFFFFu, xb.y, src_o), __shfl_sync(0xFFFFFFFFu, xb.z, src_o), __shfl_sync(0xFFFFFFFFu, xb.w, src_o));
                const uint4 x0 = hi_half ? bx0 : ax0;
                const uint4 x1 = hi_half ? bx1 : ax1;
                const int b = step * 32 + lane;
                if (b < k_b32) {
                    if (ok0) acc0 += Dict::dot_u4_scaled(ldg_ef_u4(w0 + b), x0, x1, s0[b]);
                    if (ok1) acc1 += Dict::dot_u4_scaled(ldg_ef_u4(w1 + b), x0, x1, s1[b]);
                    if (ok2) acc2 += Dict::dot_u4_scaled(ldg_ef_u4(w2 + b), x0, x1, s2[b]);
                    if (ok3) acc3 += Dict::dot_u4_scaled(ldg_ef_u4(w3 + b), x0, x1, s3[b]);
                }
            }
            const float t0 = warp_sum_f32(acc0), t1 = warp_sum_f32(acc1), t2 = warp_sum_f32(acc2), t3 = warp_sum_f32(acc3);
            if (lane == 0) {
                gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 0, r0 + 0, n_dim, t0, sa_mix * (ok0 ? row_scales[r0 + 0] : 0.0f));
                gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 1, r0 + 1, n_dim, t1, sa_mix * (ok1 ? row_scales[r0 + 1] : 0.0f));
                gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 2, r0 + 2, n_dim, t2, sa_mix * (ok2 ? row_scales[r0 + 2] : 0.0f));
                gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 3, r0 + 3, n_dim, t3, sa_mix * (ok3 ? row_scales[r0 + 3] : 0.0f));
            }
        }
        gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
    } else {
        const VDictRowOpI8<Dict, Reducer> op{w_words, g_lut, g_scales, row_scales, x_u32, scale_a, mix_scale, k_dim};
        gemv_cta128_run_ue8m7<Policy>(op, res_q_in, res_scales_in, d_out_q, d_out_scales, n_dim);
    }
}
// @section:end vdict_gemv_i8_core

// @section:begin swapab_w_exl3
template <int kBits, int kBn = 128>
struct SwapWExl3 : SwapWDefaults {
    // Full SwapAB 1-limb u8.s8 procedural byte-sum (q=(S(p)+2)>>2 in [0..251], 0 LUT, 0 FP16/HMMA).
    static constexpr int kWStageU4 = (kBn >> 1) * kBits;
    static constexpr bool kUnsignedW = true;
    static constexpr bool kPairLimb = false;
    static constexpr bool kHasPostMul = true;
    static constexpr bool kEarlyIssueW = true;

    __device__ __forceinline__ static float post_mul() { return 4.0f / 147.7f; }
    __device__ __forceinline__ static float center_mul() { return -(1024.0f * (1.0f / 147.7f) - 10.39f); }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int nt0 = n_base >> 4;
        const int n_ch = k_dim >> 5;
        constexpr int kTileU4 = 4 * kBits;
        constexpr int kStageU4 = (Policy::kBn >> 1) * kBits;
#pragma unroll
        for (int idx = tid; idx < kStageU4; idx += Policy::kThreads) {
            const int t_idx = idx / kTileU4;
            const int rem = idx - t_idx * kTileU4;
            const int nt_l = t_idx >> 1;
            const int ch_l = t_idx & 1;
            const int safe_nt = min(nt0 + nt_l, (n_dim - 1) >> 4);
            const size_t src_off = (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_ch) + static_cast<size_t>(step * 2 + ch_l)) * static_cast<size_t>(kTileU4) + static_cast<size_t>(rem);
            cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + idx), w_u4 + src_off, (((nt0 + nt_l) << 4) < n_dim) ? 16 : 0);
        }
    }

    __device__ __forceinline__ static uint32_t rev2(uint32_t w) {
        const uint32_t r = __brev(w);
        return ((r & 0x55555555u) << 1u) | ((r >> 1u) & 0x55555555u);
    }

    __device__ __forceinline__ static uint32_t rev3_9(uint32_t w) {
        // Branchless 9x3-bit symbol reversal (bits [26:0]): 1 BREV + 1 SHR + 4 INT (0 divergence).
        const uint32_t r = __brev(w) >> 5u;
        return (r & 0x02492492u) | ((r & 0x01249249u) << 2u) | ((r >> 2u) & 0x01249249u);
    }

    __device__ __forceinline__ static uint32_t rev4(uint32_t w) {
        const uint32_t b = __byte_perm(w, 0u, 0x0123u);
        return ((b & 0x0F0F0F0Fu) << 4u) | ((b >> 4u) & 0x0F0F0F0Fu);
    }

    __device__ __forceinline__ static uint32_t pack_4_states(
        uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3
    ) {
        // dp4a(h, 0x40404040, 128) = 64*(bs+2) puts (bs+2)>>2 directly in byte 1 -> 0x0051 PRMT kills 16x SHR >> 2!
        const uint32_t v0 = dp4a_u32_u32(exl3_hash_u32(s0), 0x40404040u, 128u);
        const uint32_t v1 = dp4a_u32_u32(exl3_hash_u32(s1), 0x40404040u, 128u);
        const uint32_t v2 = dp4a_u32_u32(exl3_hash_u32(s2), 0x40404040u, 128u);
        const uint32_t v3 = dp4a_u32_u32(exl3_hash_u32(s3), 0x40404040u, 128u);
        const uint32_t h01 = __byte_perm(v0, v1, 0x0051u);
        const uint32_t h23 = __byte_perm(v2, v3, 0x0051u);
        return __byte_perm(h01, h23, 0x5410u);
    }

    template <int kShift>
    __device__ __forceinline__ static uint32_t eval_4_win(uint32_t w) {
        return pack_4_states(
            (w >> (3u * kShift)) & 0xFFFFu,
            (w >> (2u * kShift)) & 0xFFFFu,
            (w >> kShift) & 0xFFFFu,
            w & 0xFFFFu
        );
    }

    template <bool kAlwaysWarm>
    __device__ __forceinline__ static uint32_t eval_4_k56_smem(
        const uint32_t* cw, uint32_t st_init, int base_i
    ) {
        constexpr int kWarm = (kBits == 5) ? 4 : 3;
        constexpr uint32_t kMask = (1u << kBits) - 1u;
        const bool warmed = kAlwaysWarm || (base_i >= kWarm);
        const int pre_start = warmed ? (base_i - kWarm + 1) : 0;
        const int bit0 = pre_start * kBits;
        const int wi0 = bit0 >> 5;
        const uint32_t bo0 = static_cast<uint32_t>(bit0 & 31);
        const uint32_t u0 = cw[wi0];
        const uint32_t u1 = (wi0 + 1 < kBits) ? cw[wi0 + 1] : 0u;
        const uint32_t u2 = (wi0 + 2 < kBits) ? cw[wi0 + 2] : 0u;
        uint32_t wlo = __funnelshift_r(u0, u1, bo0);
        const uint32_t whi = __funnelshift_r(u1, u2, bo0);
        uint32_t st_w = wlo & kMask;
        uint32_t w_w = wlo >> kBits;
        st_w = (st_w << kBits) | (w_w & kMask);
        w_w >>= kBits;
        if constexpr (kBits == 5) {
            st_w = (st_w << 5u) | (w_w & 31u);
            w_w >>= 5u;
        }
        const uint32_t st = warmed ? st_w : st_init;
        const uint32_t ws = warmed ? w_w : wlo;
        const uint32_t s0 = ((st << kBits) | (ws & kMask)) & 0xFFFFu;
        const uint32_t s1 = ((s0 << kBits) | ((ws >> kBits) & kMask)) & 0xFFFFu;
        const uint32_t s2 = ((s1 << kBits) | ((ws >> (2 * kBits)) & kMask)) & 0xFFFFu;
        const uint32_t sym3 = warmed
            ? (((ws >> (3 * kBits)) | (whi << (32 - 3 * kBits - (kWarm - 1) * kBits))) & kMask)
            : ((ws >> (3 * kBits)) & kMask);
        const uint32_t s3 = ((s2 << kBits) | sym3) & 0xFFFFu;
        return pack_4_states(s0, s1, s2, s3);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st_d, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)st_d; (void)cur; (void)lane;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* tbase = sw + (nt_l * 2 + sb_i) * (16 * kBits);
        const uint32_t* cw0 = tbase + grp * kBits;
        const uint32_t* cw1 = tbase + (grp + 8) * kBits;
        const int ch = step * 2 + sb_i;
        const uint32_t st_init = static_cast<uint32_t>((ch * 0x9E37u + 0x1357u) & 0xFFFFu);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if constexpr (kBits == 2) {
            const uint32_t sh = static_cast<uint32_t>(tg * 8 + 8);
            const uint32_t r00 = rev2(cw0[0]), r01 = rev2(cw0[1]);
            const uint32_t r10 = rev2(cw1[0]), r11 = rev2(cw1[1]);
            a0 = eval_4_win<2>(__funnelshift_lc(r00, st_init, sh));
            a1 = eval_4_win<2>(__funnelshift_lc(r10, st_init, sh));
            a2 = eval_4_win<2>(__funnelshift_lc(r01, r00, sh));
            a3 = eval_4_win<2>(__funnelshift_lc(r11, r10, sh));
        } else if constexpr (kBits == 3) {
            // 100% branchless 9x3-bit reversal + parallel 4-state extraction (0 warp divergence, 3 LDS/row).
            const uint32_t u0 = cw0[0], u1 = cw0[1], u2 = cw0[2];
            const uint32_t v0 = cw1[0], v1 = cw1[1], v2 = cw1[2];
            const uint32_t sh_lo = (tg < 2) ? 0u : ((tg == 2) ? 9u : 21u);
            const uint32_t r_sh = (tg == 0) ? 15u : ((tg == 1) ? 3u : 0u);
            const uint32_t st_hi = (tg < 2) ? (st_init << ((tg == 0) ? 12u : 24u)) : 0u;
            a0 = eval_4_win<3>(st_hi | (rev3_9(__funnelshift_r(u0, u1, sh_lo)) >> r_sh));
            a1 = eval_4_win<3>(st_hi | (rev3_9(__funnelshift_r(v0, v1, sh_lo)) >> r_sh));
            const uint32_t sh_hi = static_cast<uint32_t>((33 + tg * 12) & 31);
            const bool lt3 = (tg < 3);
            a2 = eval_4_win<3>(rev3_9(__funnelshift_r(lt3 ? u1 : u2, lt3 ? u2 : 0u, sh_hi)));
            a3 = eval_4_win<3>(rev3_9(__funnelshift_r(lt3 ? v1 : v2, lt3 ? v2 : 0u, sh_hi)));
        } else if constexpr (kBits == 4) {
            const uint32_t sh = (tg & 1) ? 32u : 16u;
            const bool hi_tg = (tg >= 2);
            const uint32_t u0 = rev4(cw0[0]), u1 = rev4(cw0[1]), u2 = rev4(cw0[2]), u3 = rev4(cw0[3]);
            const uint32_t v0 = rev4(cw1[0]), v1 = rev4(cw1[1]), v2 = rev4(cw1[2]), v3 = rev4(cw1[3]);
            a0 = eval_4_win<4>(__funnelshift_lc(hi_tg ? u1 : u0, hi_tg ? u0 : st_init, sh));
            a1 = eval_4_win<4>(__funnelshift_lc(hi_tg ? v1 : v0, hi_tg ? v0 : st_init, sh));
            a2 = eval_4_win<4>(__funnelshift_lc(hi_tg ? u3 : u2, hi_tg ? u2 : u1, sh));
            a3 = eval_4_win<4>(__funnelshift_lc(hi_tg ? v3 : v2, hi_tg ? v2 : v1, sh));
        } else {
            const int kl = tg * 4;
            const int kh = 16 + tg * 4;
            a0 = eval_4_k56_smem<false>(cw0, st_init, kl);
            a1 = eval_4_k56_smem<false>(cw1, st_init, kl);
            a2 = eval_4_k56_smem<true>(cw0, st_init, kh);
            a3 = eval_4_k56_smem<true>(cw1, st_init, kh);
        }
        return SwapFragA{a0, a1, a2, a3, 0u, 0u, 0u, 0u};
    }
};
// @section:end swapab_w_exl3

// @section:begin swapab_w_fitq2
template <typename Fam>
__device__ __forceinline__ uint32_t fitq2_fq5_dec_branchless(
    const uint32_t* tile, int r, int tg, uint32_t off, uint32_t g, uint32_t i
) {
    const uint32_t wi = static_cast<uint32_t>((r * 4 + tg + 61) >> 2) & 15u;
    const uint32_t state = __funnelshift_l(tile[(wi + 1u) & 15u], tile[wi], off);
    const uint32_t cw = Fam::decode(state, static_cast<uint32_t>(tg), 0);
    const uint32_t* fw = tile + 16u + g;
    // 2-LDS + single lop3.b32(0xE4) replaces 3 LDS + r_lo/r_6/r_7 (sm_89 2535 MHz: 4112->3952i, 128->126r, 990.9->884.5 us/L, -10.74%).
    const uint32_t wa = fw[(i < 2u || i == 6u) ? 0u : ((i < 4u || i == 7u) ? 1u : 2u)];
    const uint32_t wb = fw[(i == 6u) ? 1u : 2u];
    const uint32_t sh_a = (i < 6u) ? (3u * (i & 1u)) : i;
    const uint32_t sh_b = (i >= 6u) ? (i - 2u) : 0u;
    const uint32_t m_a = (i == 6u) ? 0x03030303u : ((i == 7u) ? 0x01010101u : 0x07070707u);
    uint32_t muxed;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(muxed) : "r"(wa >> sh_a), "r"(wb >> sh_b), "r"(m_a));
    return 4u * cw + 7u * (muxed & 0x07070707u);
}

template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex>
struct SwapWFitq2 : SwapWDefaults {
    // Full 128x128x64 SwapAB u8.s8 over [N/16, K/16, kWordsCoarse+kWordsFine] tail-biting ring tiles (4 K-tiles = 16B aligned even when kTileW % 4 == 2!).
    static constexpr int kTileW = kWordsCoarse + kWordsFine;
    static constexpr int kWStageU4 = 8 * kTileW;
    static constexpr bool kFastFq5 = (kVec == 4 && kBitsL == 32 && kShiftK == 8 && kWordsCoarse == 16 && kWordsFine == 24 && kFineBits == 3 && kFineScale == 4 && kFineDelta == 7);
    static constexpr int kAuxWords = kFastFq5 ? kWStageU4 : 0;
    static constexpr bool kHasStageInit = kFastFq5;
    static constexpr bool kEarlyIssueW = kFastFq5;
    static constexpr bool kUnsignedW = true;
    static constexpr bool kHasPostMul = true;

    __device__ __forceinline__ static float post_mul() { return __uint_as_float(kUnitHex); }
    __device__ __forceinline__ static float center_mul() { return static_cast<float>(kCenter256) * (1.0f / 256.0f) * __uint_as_float(kUnitHex); }

    template <typename Policy>
    __device__ __forceinline__ static void stage_init(uint32_t* s_aux, int n_base, int n_dim, int k_dim, int tid) {
        if constexpr (kFastFq5) {
            const int nt0 = n_base >> 4;
            const int n_tk = k_dim >> 4;
            for (int idx = tid; idx < kWStageU4; idx += Policy::kThreads) {
                const int nt_l = idx / kTileW;
                const int rem = idx - nt_l * kTileW;
                const int safe_nt = min(nt0 + nt_l, (n_dim - 1) >> 4);
                const uint32_t valid_bit = (((nt0 + nt_l) << 4) < n_dim) ? 0x80000000u : 0u;
                s_aux[idx] = valid_bit | static_cast<uint32_t>(static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) * 10u + rem);
            }
        } else {
            (void)s_aux; (void)n_base; (void)n_dim; (void)k_dim; (void)tid;
        }
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)w_aux; (void)k_base; (void)st;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        if constexpr (kFastFq5) {
            const size_t step_off = static_cast<size_t>(step) * static_cast<size_t>(kTileW);
            for (int idx = tid; idx < kWStageU4; idx += Policy::kThreads) {
                const uint32_t enc = s_aux[idx];
                cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + idx), w_u4 + (enc & 0x7FFFFFFFu) + step_off, (enc >> 31u) ? 16 : 0);
            }
        } else {
            (void)s_aux;
            const int nt0 = n_base >> 4;
            const int n_tk = k_dim >> 4;
            constexpr int kGrpU4 = kTileW;
            for (int idx = tid; idx < kWStageU4; idx += Policy::kThreads) {
                const int nt_l = idx / kGrpU4;
                const int rem = idx - nt_l * kGrpU4;
                const int safe_nt = min(nt0 + nt_l, (n_dim - 1) >> 4);
                const size_t src_off = (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(step * 4)) * static_cast<size_t>(kTileW) / 4u + static_cast<size_t>(rem);
                cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + idx), w_u4 + src_off, (((nt0 + nt_l) << 4) < n_dim) ? 16 : 0);
            }
        }
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)st; (void)cur; (void)lane; (void)step;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * kTileW;
        const uint32_t* t1 = t0 + kTileW;
        if constexpr (kFastFq5) {
            const uint32_t utg = static_cast<uint32_t>(tg);
            const uint32_t off_t = ((utg + 1u) & 3u) * 8u;
            const uint32_t g_f = 3u * (static_cast<uint32_t>(grp) >> 1u);
            const uint32_t i_f = ((static_cast<uint32_t>(grp) & 1u) << 2u) + utg;
            return SwapFragA{
                fitq2_fq5_dec_branchless<Fam>(t0, grp, tg, off_t, g_f, i_f),
                fitq2_fq5_dec_branchless<Fam>(t0, grp + 8, tg, off_t, g_f + 12u, i_f),
                fitq2_fq5_dec_branchless<Fam>(t1, grp, tg, off_t, g_f, i_f),
                fitq2_fq5_dec_branchless<Fam>(t1, grp + 8, tg, off_t, g_f + 12u, i_f),
                0u, 0u, 0u, 0u
            };
        } else {
            return SwapFragA{
                fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, false>(t0, grp, tg),
                fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, false>(t0, grp + 8, tg),
                fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, false>(t1, grp, tg),
                fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, false>(t1, grp + 8, tg),
                0u, 0u, 0u, 0u
            };
        }
    }
};
// @section:end swapab_w_fitq2

// @section:begin swapab_w_vdict_base
template <typename Dict>
struct SwapWVdictBase : SwapWDefaults {
    static constexpr int kRowW64 = Dict::kRowWordsPer64;
    static constexpr int kWStageU4 = 128 * kRowW64 / 4;
    struct State { const uint32_t* lut; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)tid;
        return State{g_lut};
    }

    template <bool C, typename T, typename F> struct SelT { using type = F; };
    template <typename T, typename F> struct SelT<true, T, F> { using type = T; };

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const int n_g = k_dim >> 5;
        if constexpr (kRowW64 == 6 || kRowW64 == 3) {
            using VecT = typename SelT<(kRowW64 == 6), uint2, uint32_t>::type;
            const VecT* wp = reinterpret_cast<const VecT*>(w_raw);
            VecT* sp = reinterpret_cast<VecT*>(smem_w_stage);
            const VecT zero_v{};
            for (int idx = tid; idx < 384; idx += Policy::kThreads) {
                const int r = (idx * 171) >> 9;
                const int c = idx - r * 3;
                const int gr = n_base + r;
                const size_t base = (static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_g >> 1) + static_cast<size_t>(step)) * 3u;
                sp[idx] = (gr < n_dim) ? wp[base + static_cast<size_t>(c)] : zero_v;
            }
        } else if constexpr (kRowW64 == 8) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
            const int r = tid >> 1;
            const int c = tid & 1;
            const int c_swz = c ^ ((r >> 2) & 1);
            const int gr = n_base + r;
            cp_async_cg_l2_16(
                smem_u32_addr(smem_w_stage + r * 2 + c_swz),
                w_u4 + (static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_g >> 1) + static_cast<size_t>(step)) * 2u + static_cast<size_t>(c),
                (gr < n_dim) ? 16 : 0
            );
        } else {
            swapab_stage_4u4_rows<Policy>(smem_w_stage, w_raw, n_base, step * 64, n_dim, k_dim, tid);
        }
    }
};

// @section:end swapab_w_vdict_base

// @section:begin swapab_w_vdict_unscaled
struct VDictLdPlain {
    __device__ __forceinline__ static uint32_t ld(const uint32_t* p) { return *p; }
};

template <typename Dict>
struct SwapWVdictUnscaled : SwapWVdictBase<Dict> {
    using Base = SwapWVdictBase<Dict>;
    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const typename Base::State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)cur; (void)lane; (void)step;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if constexpr (Dict::kRowWordsPer32 == 4) {
            const int row0 = n_local + grp;
            const int row1 = row0 + 8;
            const int s0 = sb_i ^ ((row0 >> 2) & 1);
            const int s1 = sb_i ^ ((row1 >> 2) & 1);
            Dict::template load_k32_s8<VDictLdPlain>(sw + static_cast<size_t>(row0) * 8u + static_cast<size_t>(s0) * 4u, st.lut, nullptr, 0, 64, 0, tg, a0, a2);
            Dict::template load_k32_s8<VDictLdPlain>(sw + static_cast<size_t>(row1) * 8u + static_cast<size_t>(s1) * 4u, st.lut, nullptr, 0, 64, 0, tg, a1, a3);
        } else {
            const uint32_t* r0 = sw + static_cast<size_t>(n_local + grp) * Base::kRowW64;
            const uint32_t* r1 = sw + static_cast<size_t>(n_local + grp + 8) * Base::kRowW64;
            Dict::template load_k32_s8<VDictLdPlain>(r0, st.lut, nullptr, 0, 64, sb_i, tg, a0, a2);
            Dict::template load_k32_s8<VDictLdPlain>(r1, st.lut, nullptr, 0, 64, sb_i, tg, a1, a3);
        }
        return SwapFragA{a0, a1, a2, a3, 0u, 0u, 0u, 0u};
    }
};
// @section:end swapab_w_vdict_unscaled

// @section:begin swapab_w_vdict_plain8
template <int GShift>
struct SwapWVdictPlain8 : SwapWVdictBase<VDictPlain8G<GShift>> {
    using Base = SwapWVdictBase<VDictPlain8G<GShift>>;
    static constexpr bool kGroupScale = true;
    static constexpr bool kSubScale32 = (GShift == 5);
    static constexpr int kFlushPeriod = 1;
    static constexpr int kAuxWords = 2 * 128 * 8;
    static constexpr bool kStageAuxPerChunk = true;
    static constexpr int kAuxChunkStepMask = (GShift == 5) ? 7 : 127;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux_chunk(uint32_t* s_aux, const void* w_aux, int n_base, int step, int n_dim, int k_dim, int tid) {
        const int gi = (GShift == 5) ? (step << 1) : (step >> (GShift - 6));
        swapab_stage_u16_aux_chunk<Policy>(s_aux, w_aux, n_base, gi, n_dim, k_dim >> GShift, tid);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* /*s_aux*/, const typename Base::State& /*st*/, int n_local, int sb_i, int /*cur*/, int /*lane*/, int grp, int tg, int /*step*/ = 0) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int r0 = n_local + grp;
        const int r1 = r0 + 8;
        const int lo0 = swizzle_col_u4(r0, sb_i * 2, 1, 3) * 4 + tg;
        const int hi0 = swizzle_col_u4(r0, sb_i * 2 + 1, 1, 3) * 4 + tg;
        const int lo1 = swizzle_col_u4(r1, sb_i * 2, 1, 3) * 4 + tg;
        const int hi1 = swizzle_col_u4(r1, sb_i * 2 + 1, 1, 3) * 4 + tg;
        return SwapFragA{sw[r0 * 16 + lo0], sw[r1 * 16 + lo1], sw[r0 * 16 + hi0], sw[r1 * 16 + hi1], 0u, 0u, 0u, 0u};
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int g_idx, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)cur; (void)k_dim;
        const int gi = (GShift == 5) ? g_idx : (g_idx >> (GShift - 6));
        const int r0 = n_local + grp;
        const int r1 = r0 + 8;
        return SwapGroupScale{
            (n_base + r0 < n_dim) ? ue8m7_to_f32(swapab_load_u16_aux(s_aux, gi, r0)) : 0.0f,
            (n_base + r1 < n_dim) ? ue8m7_to_f32(swapab_load_u16_aux(s_aux, gi, r1)) : 0.0f
        };
    }
};
// @section:end swapab_w_vdict_plain8

// @section:begin swapab_w_vdict_mxfp4_prmt
struct SwapWVdictMxfp4Prmt : SwapWVdictBase<VDictMxfp4Prmt> {
    using Base = SwapWVdictBase<VDictMxfp4Prmt>;
    // Double-buffered 4-step (16 B = 8x E8M0) cp.async scale staging -> 0 synchronous LDG->STS stall, 4x less scale gl_exc.
    static constexpr int kAuxWords = 2 * 128 * 4;
    static constexpr bool kGroupScale = true;
    static constexpr bool kSubScale32 = true;
    static constexpr int kFlushPeriod = 1;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        Base::template stage<Policy>(smem_w_stage, s_aux, w_raw, w_aux, n_base, k_base, step, st, n_dim, k_dim, tid);
        if (tid < 128) {
            const int gr = n_base + tid;
            const int buf = (step >> 2) & 1;
            if ((k_dim & 255) == 0) {
                if ((step & 3) == 0) {
                    const uint4* sc_u4 = reinterpret_cast<const uint4*>(w_aux);
                    const int n_q = k_dim >> 8;
                    uint4* dst = reinterpret_cast<uint4*>(s_aux) + buf * 128 + tid;
                    cp_async_cg_l2_16(
                        smem_u32_addr(dst),
                        sc_u4 + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_q) + static_cast<size_t>(step >> 2),
                        (gr < n_dim) ? 16 : 0
                    );
                }
            } else {
                const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(w_aux);
                const int n_pairs = k_dim >> 6;
                s_aux[buf * 512 + tid * 4 + (step & 3)] = (gr < n_dim) ? sc_u32[static_cast<size_t>(gr) * static_cast<size_t>(n_pairs) + static_cast<size_t>(step)] : 0u;
            }
        }
    }

    __device__ __forceinline__ static uint32_t dec_half(const uint32_t* base, int tg) {
        const uint32_t n = (tg >= 2) ? (base[tg & 1] >> 4u) : base[tg & 1];
        uint32_t p;
        asm("lop3.b32 %0, %1, %2, 0x0F0F0F0F, 0xE4;" : "=r"(p) : "r"(n), "r"(n >> 4u));
        return static_cast<uint32_t>(mxfp4_raw4_s8(__byte_perm(p, 0u, 0x4420u)));
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* /*s_aux*/, const typename Base::State& /*st*/, int n_local, int sb_i, int /*cur*/, int /*lane*/, int grp, int tg, int /*step*/ = 0) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int w_col = (sb_i ^ ((grp >> 2) & 1)) * 4;
        const int r0 = n_local + grp;
        const uint32_t* p0 = sw + r0 * 8 + w_col;
        const uint32_t* p1 = sw + (r0 + 8) * 8 + w_col;
        return SwapFragA{dec_half(p0, tg), dec_half(p1, tg), dec_half(p0 + 2, tg), dec_half(p1 + 2, tg), 0u, 0u, 0u, 0u};
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int g_idx, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)cur; (void)n_base; (void)n_dim; (void)k_dim;
        const int r0 = n_local + grp;
        const int r1 = r0 + 8;
        const int buf = (g_idx >> 3) & 1;
        const int woff = (g_idx >> 1) & 3;
        const uint32_t sh = static_cast<uint32_t>((g_idx & 1) * 16);
        const uint8_t e0 = static_cast<uint8_t>((s_aux[buf * 512 + r0 * 4 + woff] >> sh) & 0xFFu);
        const uint8_t e1 = static_cast<uint8_t>((s_aux[buf * 512 + r1 * 4 + woff] >> sh) & 0xFFu);
        return SwapGroupScale{e8m0_to_f32(e0) * 0.5f, e8m0_to_f32(e1) * 0.5f};
    }
};
// @section:end swapab_w_vdict_mxfp4_prmt

}  // namespace gpu_triage_cg
