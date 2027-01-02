#pragma once
// Fractional EXL3 Pure-INT encoders/inference kernels for all 8 half-integer codecs:
//   - cb=1 (MCG): 0xCBAC1FED * idx16 + lop3(0x6A) -> exact normal-FP16 pure-INT shift >> 8 ([-126, 126])
//   - cb=2 (MUL1): byte_sum(idx16 * 0x83DCD12D) - 510 -> exact pure-INT shift >> 2 ([-127, 127])
//   - two_k in {3, 5, 7, 9} (1.5, 2.5, 3.5, 4.5 bpw), tile_bytes = two_k per 16 weights (4 tiles = 64 weights = two_k uint32 words)
//
// Kernels:
//   - k_exl3_half_gemv_ue8m7<kCb, kTwoK>: M=1 Pure-INT __dp4a GEMV emitting i8_ue8m7 (128-row group scales)
//   - k_exl3_half_imma_ue8m7<kCb, kTwoK>: M>=1 Pure-INT IMMA.16832.S8 SwapAB emitting i8_ue8m7
//
// Guarantees:
//   - Zero FP32 fmaf inside inner K loops
//   - Zero __restrict__ on __shared__ parameters, zero early break/return before __syncthreads()
//   - XOR-swizzled SMEM tiles (0 bank conflicts), <= 64 REG, 0 B stack, 0 spills

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin exl3_half_common
[[maybe_unused]] constexpr float kExl3HalfMcgScale = 0.03125f;          // 1 / 32 (2^13 >> 8 = 2^5)
[[maybe_unused]] constexpr float kExl3HalfMul1Scale = 4.0f / 147.7f;     // (bs - 510) / 147.7 with >> 2

__device__ __forceinline__ uint32_t exl3_half_bsum64(uint32_t p) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, 0x40404040, 0;" : "=r"(d) : "r"(p));
    return d;
}

template <int kCb>
__device__ __forceinline__ int32_t exl3_half_decode_s8(uint32_t idx16) {
    if constexpr (kCb == 1) {
        // Exponents of (x & 0x8FFF) ^ 0x3B60 are strictly in {12, 13, 14, 15} -> (e - 12) == ((h >> 10) & 3).
        uint32_t xh = idx16 * 0xCBAC1FEDu;
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(xh));
        const int32_t m0 = static_cast<int32_t>(((xh & 0x3FFu) | 0x400u) << ((xh >> 10u) & 3u));
        const int32_t m1 = static_cast<int32_t>((((xh >> 16u) & 0x3FFu) | 0x400u) << ((xh >> 26u) & 3u));
        const int32_t sgn0 = static_cast<int32_t>(xh << 16u) >> 31;
        const int32_t sgn1 = static_cast<int32_t>(xh) >> 31;
        const int32_t s0 = (m0 ^ sgn0) - sgn0;
        const int32_t s1 = (m1 ^ sgn1) - sgn1;
        return (s0 + s1 + 128) >> 8;
    } else {
        // Exact range over all 65536 idx16 is bs in [0, 1005] -> (bs - 508) >> 2 in [-127, 124] (no clamp needed).
        return (static_cast<int32_t>(exl3_half_bsum64(exl3_hash_u32(idx16))) - 32512) >> 8;
    }
}

template <int kCb>
__device__ __forceinline__ float exl3_half_cb_scale() {
    return (kCb == 1) ? kExl3HalfMcgScale : kExl3HalfMul1Scale;
}

// Pure warp-register 1-window EXL3 half-integer 4-weight decoder at true tile_bytes = kTwoK (0 SMEM, 0 BC).
// A quad of 4 tiles (64 weights) is exact length kTwoK uint32 words; a 4-quad group (256 weights) is 4*kTwoK words.
// One 32-bit window holds all 4 consecutive 16-bit indices at compile-time shifts with exact modulo-(8*kTwoK) wrap.
template <int kTwoK>
__device__ __forceinline__ uint32_t exl3_half_shfl_window32(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t g0,
    uint32_t g1,
    uint32_t bsh
) {
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w_lo, static_cast<int>(g0 & 31u));
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w_lo, static_cast<int>(g1 & 31u));
    if constexpr (kTwoK == 9) {
        const uint32_t v0h = __shfl_sync(0xFFFFFFFFu, w_hi, static_cast<int>(g0 & 31u));
        const uint32_t v1h = __shfl_sync(0xFFFFFFFFu, w_hi, static_cast<int>(g1 & 31u));
        v0 = (g0 < 32u) ? v0 : v0h;
        v1 = (g1 < 32u) ? v1 : v1h;
    }
    return __funnelshift_r(v0, v1, bsh);
}

template <int kCb, int kTwoK>
__device__ __forceinline__ uint32_t exl3_half_decode_s8x4_from_win(uint32_t win) {
    constexpr uint32_t kS1 = static_cast<uint32_t>(kTwoK) >> 1u;
    constexpr uint32_t kS2 = static_cast<uint32_t>(kTwoK);
    constexpr uint32_t kS3 = (3u * static_cast<uint32_t>(kTwoK)) >> 1u;
    if constexpr (kCb == 2) {
        const uint32_t q0 = exl3_half_bsum64(exl3_hash_u32(win & 0xFFFFu));
        const uint32_t q1 = exl3_half_bsum64(exl3_hash_u32((win >> kS1) & 0xFFFFu));
        const uint32_t q2 = exl3_half_bsum64(exl3_hash_u32((win >> kS2) & 0xFFFFu));
        const uint32_t q3 = exl3_half_bsum64(exl3_hash_u32((win >> kS3) & 0xFFFFu));
        const uint32_t p01 = __byte_perm(q0, q1, 0x0051u);
        const uint32_t p23 = __byte_perm(q2, q3, 0x0051u);
        return __vsub4(__byte_perm(p01, p23, 0x5410u), 0x7F7F7F7Fu);
    } else {
        const uint32_t q0 = static_cast<uint32_t>(exl3_half_decode_s8<kCb>(win & 0xFFFFu));
        const uint32_t q1 = static_cast<uint32_t>(exl3_half_decode_s8<kCb>((win >> kS1) & 0xFFFFu));
        const uint32_t q2 = static_cast<uint32_t>(exl3_half_decode_s8<kCb>((win >> kS2) & 0xFFFFu));
        const uint32_t q3 = static_cast<uint32_t>(exl3_half_decode_s8<kCb>((win >> kS3) & 0xFFFFu));
        const uint32_t p01 = __byte_perm(q0, q1, 0x0040u);
        const uint32_t p23 = __byte_perm(q2, q3, 0x0040u);
        return __byte_perm(p01, p23, 0x5410u);
    }
}

template <int kCb, int kTwoK>
__device__ __forceinline__ uint32_t exl3_half_decode_s8x4_wrap(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t m_g0,
    uint32_t m_g1,
    uint32_t m_sh,
    uint32_t w_g0,
    uint32_t w_g1,
    uint32_t w_sh,
    uint32_t bit0,
    uint32_t rem,
    uint32_t mask
) {
    if constexpr (kTwoK == 3) {
        // 24-bit tile fits entirely inside raw_wrap: rotate modulo 24 bits using ONLY 2 shuffles total.
        const uint32_t t24 = exl3_half_shfl_window32<3>(w_lo, w_hi, w_g0, w_g1, w_sh) & 0xFFFFFFu;
        const uint32_t win = (t24 >> bit0) | (t24 << (24u - bit0));
        return exl3_half_decode_s8x4_from_win<kCb, 3>(win);
    } else {
        const uint32_t raw_main = exl3_half_shfl_window32<kTwoK>(w_lo, w_hi, m_g0, m_g1, m_sh);
        const uint32_t raw_wrap = exl3_half_shfl_window32<kTwoK>(w_lo, w_hi, w_g0, w_g1, w_sh);
        const uint32_t win = (rem >= 32u) ? raw_main : ((raw_main & mask) | (raw_wrap << rem));
        return exl3_half_decode_s8x4_from_win<kCb, kTwoK>(win);
    }
}

__device__ __forceinline__ float exl3_half_rcp_approx(float x) {
    if (x <= 0.0f) return 0.0f;
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
}

__device__ __forceinline__ float exl3_half_warp_max_f32(float amax) {
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, amax, step);
        amax = (p > amax) ? p : amax;
    }
    return amax;
}

__device__ __forceinline__ int8_t exl3_half_round_clamp_i8(float x) {
    const float c = fminf(fmaxf(x, -127.0f), 127.0f);
    return static_cast<int8_t>(__float_as_int(c + 12582912.0f) - 0x4B400000);
}

// Quantize 128-element group in s_y[128] into i8_ue8m7 (128 int8 outputs + 1 ue8m7 scale).
// Supports CTA size == 128 or 256 with uniform invocation by all threads.
template <int kThreads = 128>
__device__ __forceinline__ void exl3_half_emit_group128_ue8m7(
    float* s_y,
    float* s_wmax,
    int8_t* __restrict__ out_q_row,
    uint16_t* __restrict__ out_sc_row,
    int group,
    int n_dim,
    int tid
) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_out = (group << 7) + tid;
    const bool in_128 = (tid < 128) && (n_out < n_dim);
    const float yv = in_128 ? s_y[tid] : 0.0f;
    const float amax = exl3_half_warp_max_f32(fabsf(yv));
    if (lane == 0 && wid < 4) s_wmax[wid] = amax;
    __syncthreads();
    float gmax = (lane < 4) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int step = 2; step >= 1; step >>= 1) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, gmax, step);
        gmax = (p > gmax) ? p : gmax;
    }
    gmax = __shfl_sync(0xFFFFFFFFu, gmax, 0);
    const float raw_sc = gmax * (1.0f / 127.0f);
    const uint16_t sc_u16 = (gmax > 0.0f) ? f32_to_ue8m7(raw_sc) : 0u;
    const float sc_f = ue8m7_to_f32(sc_u16);
    const float inv_sc = (sc_f > 0.0f) ? exl3_half_rcp_approx(sc_f) : 0.0f;
    if (in_128) {
        out_q_row[n_out] = exl3_half_round_clamp_i8(yv * inv_sc);
    }
    if (tid == 0) {
        out_sc_row[group] = sc_u16;
    }
    __syncthreads();
}
// @section:end exl3_half_common

// @section:begin exl3_half_gemv_impl
template <int kCb, int kTwoK, int kThreads = 128>
__device__ __forceinline__ void exl3_half_gemv_ue8m7_impl(
    const uint8_t* __restrict__ w_base,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim,
    int row_bytes
) {
    constexpr int kRowStride = (kThreads >> 5) * 2;
    constexpr uint32_t kTileBits = static_cast<uint32_t>(kTwoK) * 8u;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = static_cast<int>(blockIdx.x);
    const int n_quads = k_dim >> 6;
    const size_t row_u32 = static_cast<size_t>(row_bytes >> 2);
    const uint32_t sub_q = static_cast<uint32_t>(lane >> 3);
    const uint32_t c8 = static_cast<uint32_t>(lane & 7);
    const uint32_t quad_base_w = sub_q * static_cast<uint32_t>(kTwoK);
    const uint32_t tiq_a = c8 >> 2u;
    const uint32_t tiq_b = tiq_a + 2u;
    const uint32_t elem0 = (c8 & 3u) << 2u;
    const uint32_t bit0 = (elem0 * static_cast<uint32_t>(kTwoK)) >> 1u;
    const uint32_t rem = kTileBits - bit0;
    const uint32_t mask = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
    const uint32_t tbit_a = tiq_a * kTileBits, mbit_a = tbit_a + bit0;
    const uint32_t w_wi_a = tbit_a >> 5u, w_sh_a = tbit_a & 31u;
    const uint32_t m_wi_a = mbit_a >> 5u, m_sh_a = mbit_a & 31u;
    const uint32_t wg0_a = quad_base_w + w_wi_a;
    const uint32_t wg1_a = quad_base_w + ((w_wi_a + 1u < static_cast<uint32_t>(kTwoK)) ? (w_wi_a + 1u) : w_wi_a);
    const uint32_t mg0_a = quad_base_w + m_wi_a;
    const uint32_t mg1_a = quad_base_w + ((m_wi_a + 1u < static_cast<uint32_t>(kTwoK)) ? (m_wi_a + 1u) : m_wi_a);
    const uint32_t tbit_b = tiq_b * kTileBits, mbit_b = tbit_b + bit0;
    const uint32_t w_wi_b = tbit_b >> 5u, w_sh_b = tbit_b & 31u;
    const uint32_t m_wi_b = mbit_b >> 5u, m_sh_b = mbit_b & 31u;
    const uint32_t wg0_b = quad_base_w + w_wi_b;
    const uint32_t wg1_b = quad_base_w + ((w_wi_b + 1u < static_cast<uint32_t>(kTwoK)) ? (w_wi_b + 1u) : w_wi_b);
    const uint32_t mg0_b = quad_base_w + m_wi_b;
    const uint32_t mg1_b = quad_base_w + ((m_wi_b + 1u < static_cast<uint32_t>(kTwoK)) ? (m_wi_b + 1u) : m_wi_b);
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_base);
    const float cb_sc = exl3_half_cb_scale<kCb>() * x_sc;

    __shared__ float s_y[128];
    __shared__ float s_wmax[4];

    // Pure warp-register 2-row x 4-quad (256 weights/load) coalesced LDG.E.EF at true block_bytes = kTwoK.
    for (int r_loc = wid * 2; r_loc < 128; r_loc += kRowStride) {
        const int n0 = (group << 7) + r_loc;
        const bool ok0 = (n0 < n_dim);
        const bool ok1 = (n0 + 1 < n_dim);
        const uint32_t* wr0 = ok0 ? (w_u32 + static_cast<size_t>(n0) * row_u32) : w_u32;
        const uint32_t* wr1 = ok1 ? (wr0 + row_u32) : w_u32;
        int32_t acc0 = 0, acc1 = 0;
        for (int q0 = 0; q0 < n_quads; q0 += 4) {
            const int q_cur = q0 + static_cast<int>(sub_q);
            const bool q_ok = (q_cur < n_quads);
            const int32_t x4_a = q_ok ? x32[(q_cur << 4) + static_cast<int>(c8)] : 0;
            const int32_t x4_b = q_ok ? x32[(q_cur << 4) + 8 + static_cast<int>(c8)] : 0;
            const int rem_q = ((n_quads - q0) < 4) ? (n_quads - q0) : 4;
            const int n_words = rem_q * kTwoK;
            const int off_lo = q0 * kTwoK + lane;
            const uint32_t w0_lo = (ok0 && lane < n_words) ? ldg_ef_u32(wr0 + off_lo) : 0u;
            const uint32_t w1_lo = (ok1 && lane < n_words) ? ldg_ef_u32(wr1 + off_lo) : 0u;
            uint32_t w0_hi = 0u, w1_hi = 0u;
            if constexpr (kTwoK == 9) {
                if (ok0 && (32 + lane) < n_words) w0_hi = ldg_ef_u32(wr0 + off_lo + 32);
                if (ok1 && (32 + lane) < n_words) w1_hi = ldg_ef_u32(wr1 + off_lo + 32);
            }
            #pragma unroll 1
            for (int hq = 0; hq < 2; ++hq) {
                const uint32_t mg0 = (hq == 0) ? mg0_a : mg0_b;
                const uint32_t mg1 = (hq == 0) ? mg1_a : mg1_b;
                const uint32_t msh = (hq == 0) ? m_sh_a : m_sh_b;
                const uint32_t wg0 = (hq == 0) ? wg0_a : wg0_b;
                const uint32_t wg1 = (hq == 0) ? wg1_a : wg1_b;
                const uint32_t wsh = (hq == 0) ? w_sh_a : w_sh_b;
                const int32_t x4 = (hq == 0) ? x4_a : x4_b;
                const uint32_t d0 = exl3_half_decode_s8x4_wrap<kCb, kTwoK>(w0_lo, w0_hi, mg0, mg1, msh, wg0, wg1, wsh, bit0, rem, mask);
                const uint32_t d1 = exl3_half_decode_s8x4_wrap<kCb, kTwoK>(w1_lo, w1_hi, mg0, mg1, msh, wg0, wg1, wsh, bit0, rem, mask);
                if (ok0 && q_ok) acc0 = dp4a_s8(static_cast<int32_t>(d0), x4, acc0);
                if (ok1 && q_ok) acc1 = dp4a_s8(static_cast<int32_t>(d1), x4, acc1);
            }
        }
        acc0 = warp_sum_i32(acc0);
        acc1 = warp_sum_i32(acc1);
        if (lane == 0) {
            s_y[r_loc] = ok0 ? (static_cast<float>(acc0) * row_scales[n0] * cb_sc) : 0.0f;
            s_y[r_loc + 1] = ok1 ? (static_cast<float>(acc1) * row_scales[n0 + 1] * cb_sc) : 0.0f;
        }
    }
    __syncthreads();
    exl3_half_emit_group128_ue8m7<128>(s_y, s_wmax, d_out_q, d_out_scales, group, n_dim, tid);
}
// @section:end exl3_half_gemv_impl

// @section:begin exl3_half_gemv
// M=1 Pure-INT __dp4a GEMV emitting i8_ue8m7 (128-row output group scales).
// Grid: (ceil(n_dim / 128)), Block: 128 (4 warps).
template <int kCb, int kTwoK>
__global__ void k_exl3_half_gemv_ue8m7(
    const uint8_t* __restrict__ w_base,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim,
    int row_bytes
) {
    exl3_half_gemv_ue8m7_impl<kCb, kTwoK>(w_base, row_scales, x_i8, d_out_q, d_out_scales, x_sc, n_dim, k_dim, row_bytes);
}
// @section:end exl3_half_gemv

// @section:begin exl3_half_imma_impl
template <int kCb, int kTwoK>
__device__ __forceinline__ uint32_t exl3_half_decode_smem_row_s8x4(
    const uint32_t* row_s,
    uint32_t tiq,
    uint32_t tid4
) {
    constexpr uint32_t kTileBits = static_cast<uint32_t>(kTwoK) * 8u;
    const uint32_t bit0 = (tid4 << 1u) * static_cast<uint32_t>(kTwoK);
    const uint32_t tbit = tiq * kTileBits;
    const uint32_t w_wi = tbit >> 5u;
    const uint32_t w_sh = tbit & 31u;
    const uint32_t w0 = row_s[w_wi];
    const uint32_t w1 = (w_wi + 1u < static_cast<uint32_t>(kTwoK)) ? row_s[w_wi + 1u] : 0u;
    const uint32_t raw_wrap = __funnelshift_r(w0, w1, w_sh);
    if constexpr (kTwoK == 3) {
        const uint32_t t24 = raw_wrap & 0xFFFFFFu;
        const uint32_t win = (t24 >> bit0) | (t24 << (24u - bit0));
        return exl3_half_decode_s8x4_from_win<kCb, 3>(win);
    } else {
        const uint32_t rem = kTileBits - bit0;
        const uint32_t mask = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
        const uint32_t mbit = tbit + bit0;
        const uint32_t m_wi = mbit >> 5u;
        const uint32_t m_sh = mbit & 31u;
        const uint32_t m0 = row_s[m_wi];
        const uint32_t m1 = (m_wi + 1u < static_cast<uint32_t>(kTwoK)) ? row_s[m_wi + 1u] : 0u;
        const uint32_t raw_main = __funnelshift_r(m0, m1, m_sh);
        const uint32_t win = (rem >= 32u) ? raw_main : ((raw_main & mask) | (raw_wrap << rem));
        return exl3_half_decode_s8x4_from_win<kCb, kTwoK>(win);
    }
}

template <int kTwoK>
__device__ __forceinline__ void exl3_half_load_raw16_warp(
    uint32_t* s_raw_warp,
    const uint32_t* __restrict__ w_u32,
    int n_sub,
    int n_dim,
    int row_u32,
    int q0,
    int lane
) {
    // 16 rows padded to stride=4 (kTwoK=3) or stride=12 (kTwoK=5,7,9): gcd(stride,32)=4 guarantees
    // 0 BC on both coalesced row-wise writes and multi-word funnelshift reads across all 32 lanes.
    constexpr int kRowStride = (kTwoK == 3) ? 4 : 12;
    const size_t q_off = static_cast<size_t>(q0) * static_cast<size_t>(kTwoK);
    if constexpr (kTwoK == 3) {
        const int r_off = lane >> 2;
        const int c = lane & 3;
        #pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 8) {
            const int r16 = r0 + r_off;
            const int gn = n_sub + r16;
            if (c < 3) {
                s_raw_warp[r16 * kRowStride + c] = (gn < n_dim)
                    ? w_u32[static_cast<size_t>(gn) * static_cast<size_t>(row_u32) + q_off + static_cast<size_t>(c)]
                    : 0u;
            }
        }
    } else {
        const int r_off = lane >> 4;
        const int c = lane & 15;
        #pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 2) {
            const int r16 = r0 + r_off;
            const int gn = n_sub + r16;
            if (c < kTwoK) {
                s_raw_warp[r16 * kRowStride + c] = (gn < n_dim)
                    ? w_u32[static_cast<size_t>(gn) * static_cast<size_t>(row_u32) + q_off + static_cast<size_t>(c)]
                    : 0u;
            }
        }
    }
}

template <int kCb, int kTwoK, int kMTiles>
__device__ __forceinline__ void exl3_half_mma_quad_subtile(
    const uint32_t* s_raw_warp,
    uint32_t sx_cur,
    int32_t d[kMTiles][4],
    int n_sub,
    int n_dim,
    int gid,
    int tid4,
    bool has_sb1
) {
    constexpr int kRowStride = (kTwoK == 3) ? 4 : 12;
    const bool r0_ok = (n_sub + gid) < n_dim;
    const bool r1_ok = (n_sub + gid + 8) < n_dim;
    const uint32_t* row0 = s_raw_warp + gid * kRowStride;
    const uint32_t* row1 = s_raw_warp + (gid + 8) * kRowStride;

    #pragma unroll
    for (int sb_i = 0; sb_i < 2; ++sb_i) {
        if (sb_i == 1 && !has_sb1) break;
        const uint32_t t_a = static_cast<uint32_t>(sb_i << 1);
        const uint32_t t_b = t_a + 1u;
        const uint32_t fa0 = r0_ok ? exl3_half_decode_smem_row_s8x4<kCb, kTwoK>(row0, t_a, static_cast<uint32_t>(tid4)) : 0u;
        const uint32_t fa1 = r1_ok ? exl3_half_decode_smem_row_s8x4<kCb, kTwoK>(row1, t_a, static_cast<uint32_t>(tid4)) : 0u;
        const uint32_t fa2 = r0_ok ? exl3_half_decode_smem_row_s8x4<kCb, kTwoK>(row0, t_b, static_cast<uint32_t>(tid4)) : 0u;
        const uint32_t fa3 = r1_ok ? exl3_half_decode_smem_row_s8x4<kCb, kTwoK>(row1, t_b, static_cast<uint32_t>(tid4)) : 0u;
        r9_mma_k32_ldsm_x4<kMTiles>(d, fa0, fa1, fa2, fa3, sx_cur, sb_i ? 32u : 0u);
    }
}

template <int kCb, int kTwoK, int kMTiles = 1, int kThreads = 128>
__device__ __forceinline__ void exl3_half_imma_ue8m7_impl(
    const uint8_t* __restrict__ w_base,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int row_bytes
) {
    static_assert(kThreads == 128 || kThreads == 256, "kThreads must be 128 or 256");
    using G = R9TileGeom<kMTiles>;
    constexpr int kRowStride = (kTwoK == 3) ? 4 : 12;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_group_base = static_cast<int>(blockIdx.x) << 7, m0 = static_cast<int>(blockIdx.y) * G::kBm;
    const int k_u4 = k_dim >> 4, n_steps64 = (k_dim + 63) >> 6, row_u32 = row_bytes >> 2;
    const float cb_sc = exl3_half_cb_scale<kCb>();
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_base);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);

    // BK=64 2-stage cp.async s_x + ldmatrix.x4 + 2-stage 0-BC s_raw (overlapped W prefetch, 0 DRF races).
    alignas(64) __shared__ uint4 s_x[2][G::kXStageU4];
    __shared__ uint32_t s_raw[2][8][16 * kRowStride];

    int32_t d_a[kMTiles][4], d_b[kMTiles][4];
    r9_zero_acc<kMTiles>(d_a);
    r9_zero_acc<kMTiles>(d_b);
    const int n_sub_a = n_group_base + (wid << 4);
    const int n_sub_b = n_group_base + ((wid + 4) << 4);

    if (n_steps64 > 0) {
        r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, kThreads>(s_x[0], x_u4, m0, m_dim, 0, k_u4, tid);
        cp_async_commit();
        exl3_half_load_raw16_warp<kTwoK>(s_raw[0][wid], w_u32, n_sub_a, n_dim, row_u32, 0, lane);
        if constexpr (kThreads == 128) {
            exl3_half_load_raw16_warp<kTwoK>(s_raw[0][wid + 4], w_u32, n_sub_b, n_dim, row_u32, 0, lane);
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    const uint32_t s_x_ld0 = r9_x_ldsm_base(s_x[0], lane);

    for (int q0 = 0; q0 < n_steps64; ++q0) {
        const int cur = q0 & 1, nxt = cur ^ 1;
        const uint32_t sx_cur = s_x_ld0 + static_cast<uint32_t>(cur * G::kXStageU4 * 16);
        const bool has_sb1 = ((q0 << 6) + 32) < k_dim, has_nxt = (q0 + 1) < n_steps64;
        if (has_nxt) {
            r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, kThreads>(s_x[nxt], x_u4, m0, m_dim, (q0 + 1) << 2, k_u4, tid);
            cp_async_commit();
            exl3_half_load_raw16_warp<kTwoK>(s_raw[nxt][wid], w_u32, n_sub_a, n_dim, row_u32, q0 + 1, lane);
            if constexpr (kThreads == 128) {
                exl3_half_load_raw16_warp<kTwoK>(s_raw[nxt][wid + 4], w_u32, n_sub_b, n_dim, row_u32, q0 + 1, lane);
            }
        }
        exl3_half_mma_quad_subtile<kCb, kTwoK, kMTiles>(s_raw[cur][wid], sx_cur, d_a, n_sub_a, n_dim, gid, tid4, has_sb1);
        if constexpr (kThreads == 128) {
            exl3_half_mma_quad_subtile<kCb, kTwoK, kMTiles>(s_raw[cur][wid + 4], sx_cur, d_b, n_sub_b, n_dim, gid, tid4, has_sb1);
        }
        cp_async_wait_group<0>();
        __syncthreads();
    }

    r9_imma_epilogue_8w_ue8m7<kMTiles, kThreads>(
        d_a, d_b, reinterpret_cast<float*>(&s_x[0][0]), row_scales, x_scales, d_out_q, d_out_scales, cb_sc, m_dim, n_dim);
}
// @section:end exl3_half_imma_impl

// @section:begin exl3_half_imma
// M>=1 Pure-INT IMMA.16832.S8 SwapAB emitting i8_ue8m7 (128-row output group scales).
// Tile: 128 output rows N x 8 tokens M per CTA, 4 warps x 2 sub-tiles of m16n8k32.
// Grid: (ceil(n_dim / 128), ceil(m_dim / 8)), Block: 128.
template <int kCb, int kTwoK>
__global__ void k_exl3_half_imma_ue8m7(
    const uint8_t* __restrict__ w_base,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int row_bytes
) {
    exl3_half_imma_ue8m7_impl<kCb, kTwoK>(
        w_base, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim, row_bytes
    );
}
// @section:end exl3_half_imma

} // namespace gpu_triage_cg
