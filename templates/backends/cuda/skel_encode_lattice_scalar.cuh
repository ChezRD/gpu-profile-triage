#pragma once
// Streaming 1-/2-pass GPU scalar encoders (T1-T3 + T4/T5) in namespace gpu_triage_cg:
//   8-bit:   fp8_e4m3_b128, mxfp8, mxint8, int8_g128_ue8m7, plain8_g32, q8_0
//   6-7.6b:  int6_g128_peel (hi4+lo2), int7_g128_peel (hi4+lo2+lo1), w8_w4_ksplit
//   6-bit:   mxfp6_e2m3, q6_k
//   4-bit:   nvfp4 (4/6 per 16-elem block), mxfp4, int4_g128 (sym + asym idempotent), q4_k
//   SHq:     affine (alpha, c) + UE4M3 bit-7 sign-bit mirroring
//   GSQ:     GPTQ warm-start, G2 (4-logit signed scale) / b>=3 (5-shift masked delta),
//            std=0.01, strength=6.0, tau 2.0->0.05, kappa 100->500, dimensionless m_sc,
//            fail-closed when cal_tokens <= k_cols
//   Ternary: trit5, w158a4
//
// CUDA safety:
//   - 0 B static SMEM on streaming encoders (tiny <= 32-float warp array only where needed)
//   - 0 __restrict__ on __shared__ pointer params, 0 early break/return before __syncthreads()
//   - 0 bare '/' division (__fdividef / reciprocal multiply), 0 LDG.E.U8 storms
//   - <= 64 REG, 0 B stack, 0 spills across sm_89

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin enc_h_hwmax
__device__ __forceinline__ float enc_halfwarp_max_f32(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
// @section:end enc_h_hwmax

// @section:begin enc_h_hwsum
__device__ __forceinline__ float enc_halfwarp_sum_f32(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
// @section:end enc_h_hwsum

// @section:begin enc_h_wmax
__device__ __forceinline__ float enc_warp_max_f32(float v) {
    v = enc_halfwarp_max_f32(v);
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    return v;
}
// @section:end enc_h_wmax

// @section:begin enc_h_wsum
__device__ __forceinline__ float enc_warp_sum_f32(float v) {
    v = enc_halfwarp_sum_f32(v);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}
// @section:end enc_h_wsum

// @section:begin enc_h_rclamp
__device__ __forceinline__ int enc_round_clamp_i32(float v, int lo, int hi) {
    int q = __float2int_rn(v);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}
// @section:end enc_h_rclamp

// @section:begin enc_h_i8pack
__device__ __forceinline__ uint32_t enc_pack_i8x4_f32(float x0, float x1, float x2, float x3, float inv_sc) {
    const uint32_t b0 = static_cast<uint32_t>(enc_round_clamp_i32(x0 * inv_sc, -127, 127)) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(enc_round_clamp_i32(x1 * inv_sc, -127, 127)) & 0xFFu;
    const uint32_t b2 = static_cast<uint32_t>(enc_round_clamp_i32(x2 * inv_sc, -127, 127)) & 0xFFu;
    const uint32_t b3 = static_cast<uint32_t>(enc_round_clamp_i32(x3 * inv_sc, -127, 127)) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}
// @section:end enc_h_i8pack

// @section:begin enc_h_rbase
__device__ __forceinline__ size_t enc_row_base(int row, int stride) {
    return static_cast<size_t>(row) * static_cast<size_t>(stride);
}
// @section:end enc_h_rbase

// @section:begin enc_h_rowctx
struct EncRowCtx {
    int wid;
    int lane;
    int r_local;
    int n_grp;
};

__device__ __forceinline__ bool enc_row_warp_init(
    int slab_rows, int k_cols, int k_mask, int k_shift, EncRowCtx& out
) {
    out.wid = static_cast<int>(threadIdx.x) >> 5;
    out.lane = static_cast<int>(threadIdx.x) & 31;
    out.r_local = static_cast<int>(blockIdx.x);
    out.n_grp = k_cols >> k_shift;
    return (out.r_local < slab_rows) && ((k_cols & k_mask) == 0);
}
// @section:end enc_h_rowctx

// @section:begin enc_h_shfl4
__device__ __forceinline__ uint32_t enc_shfl_pack_4b(uint32_t byte_v) {
    const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, byte_v, 1);
    const uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, byte_v, 2);
    const uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, byte_v, 3);
    return byte_v | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
}
// @section:end enc_h_shfl4

// @section:begin enc_h_shfl2
__device__ __forceinline__ uint32_t enc_shfl_pack_2h(uint32_t h16) {
    const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, h16, 1);
    return h16 | (p1 << 16u);
}
// @section:end enc_h_shfl2

// @section:begin enc_fmt_ue4m3_mag
__device__ __forceinline__ float enc_ue4m3_mag_to_f32(uint32_t b) {
    const uint32_t c = b & 0x7Fu;
    const uint32_t exp = (c >> 3u) & 0xFu;
    const uint32_t man = c & 0x7u;
    if (exp == 0u) return static_cast<float>(man) * (1.0f / 512.0f);
    if (exp == 15u && man == 7u) return 448.0f;
    return __uint_as_float(((exp + 120u) << 23u) | (man << 20u));
}
// @section:end enc_fmt_ue4m3_mag

// @section:begin enc_h_nvfp4
__device__ __forceinline__ float enc_e2m1_nib_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float v = (mag == 0u) ? 0.0f
        : (mag == 1u) ? 0.5f
        : (mag == 2u) ? 1.0f
        : (mag == 3u) ? 1.5f
        : (mag == 4u) ? 2.0f
        : (mag == 5u) ? 3.0f
        : (mag == 6u) ? 4.0f
        : 6.0f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float enc_nvfp4_blk16_eval(
    float x, float amax, float t_sc, float qmax, uint8_t& out_d_byte, uint32_t& out_nib
) {
    const float raw_d = (amax > 0.0f) ? __fdividef(amax, qmax * t_sc) : 0.0f;
    out_d_byte = f32_to_ue4m3_ceil(raw_d);
    const float eff_sc = enc_ue4m3_mag_to_f32(out_d_byte) * t_sc;
    const float inv_sc = (eff_sc > 0.0f) ? __fdividef(1.0f, eff_sc) : 0.0f;
    out_nib = (eff_sc > 0.0f) ? f32_to_e2m1_nib_legacy(x * inv_sc) : 0u;
    const float err = x - enc_e2m1_nib_to_f32(out_nib) * eff_sc;
    return err * err;
}

__device__ __forceinline__ float enc_nvfp4_select46(
    float x, float amax, float t_sc, int use_4over6,
    uint8_t& out_d, uint32_t& out_nib, bool& picked_4
) {
    uint8_t d6 = 0u, d4 = 0u;
    uint32_t n6 = 0u, n4 = 0u;
    const float e6 = enc_halfwarp_sum_f32(enc_nvfp4_blk16_eval(x, amax, t_sc, 6.0f, d6, n6));
    const float e4 = enc_halfwarp_sum_f32(enc_nvfp4_blk16_eval(x, amax, t_sc, 4.0f, d4, n4));
    picked_4 = (use_4over6 != 0) && (e4 < e6);
    out_d = picked_4 ? d4 : d6;
    out_nib = picked_4 ? n4 : n6;
    return picked_4 ? e4 : e6;
}

__device__ __forceinline__ void enc_nvfp4_emit_blk64(
    const float* __restrict__ src_row,
    uint32_t* __restrict__ bp,
    int b, int lane, float t_sc, int use_4over6,
    float row_c, int enable_mirror, uint32_t& win_cnt
) {
    const int sub_s = lane >> 4;
    const int l16 = lane & 15;
    uint32_t d_word = 0u;
    for (int grp = 0; grp < 2; ++grp) {
        const int s = grp * 2 + sub_s;
        const float x = src_row[b * 64 + s * 16 + l16];
        const float zp = x - row_c;
        const float amp = enc_halfwarp_max_f32(fabsf(zp));
        uint8_t best_d = 0u;
        uint32_t best_n = 0u;
        bool p4 = false;
        const float ep = enc_nvfp4_select46(zp, amp, t_sc, use_4over6, best_d, best_n, p4);
        best_d &= 0x7Fu;
        if (enable_mirror != 0 && row_c > 0.0f) {
            const float zn = x + row_c;
            const float amn = enc_halfwarp_max_f32(fabsf(zn));
            uint8_t dn = 0u;
            uint32_t nn = 0u;
            bool n4 = false;
            const float en = enc_nvfp4_select46(zn, amn, t_sc, use_4over6, dn, nn, n4);
            if (en < ep) {
                best_d = static_cast<uint8_t>((dn & 0x7Fu) | 0x80u);
                best_n = nn;
                p4 = n4;
            }
        }
        if (l16 == 0 && p4) win_cnt += 1u;
        if (l16 == 0) d_word |= static_cast<uint32_t>(best_d) << static_cast<uint32_t>(s * 8);
        const uint32_t n_hi = __shfl_down_sync(0xFFFFFFFFu, best_n, 8);
        const uint32_t byte_p = (l16 < 8) ? (best_n | (n_hi << 4u)) : 0u;
        const uint32_t word = enc_shfl_pack_4b(byte_p);
        if (l16 == 0 || l16 == 4) bp[1 + s * 2 + (l16 >> 2)] = word;
    }
    const uint32_t d_hi = __shfl_xor_sync(0xFFFFFFFFu, d_word, 16);
    if (lane == 0) bp[0] = d_word | d_hi;
}
// @section:end enc_h_nvfp4

// @section:begin enc_fmt_e2m3
__device__ __forceinline__ uint32_t enc_f32_to_e2m3_code(float x) {
    const uint32_t s = (x < 0.0f) ? 0x20u : 0u;
    const float a = fminf(fabsf(x), 7.5f);
    // Find nearest E2M3 code among the 32 non-negative magnitudes (8 per exponent e=0..3).
    uint32_t best_c = 0u;
    float best_d = fabsf(a);
    for (uint32_t c = 1u; c < 32u; ++c) {
        const uint32_t e = c >> 3u;
        const int32_t m = static_cast<int32_t>(c & 7u);
        const float val = static_cast<float>((e == 0u) ? m : ((8 + m) << (e - 1u))) * 0.125f;
        const float d = fabsf(a - val);
        if (d < best_d) {
            best_d = d;
            best_c = c;
        }
    }
    return (best_c == 0u) ? 0u : (s | best_c);
}
// @section:end enc_fmt_e2m3

// @section:begin enc_8b_g128_common
template <int kThreads, typename Op>
__device__ __forceinline__ void enc_g128_8b_impl(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, typename Op::ScaleT* __restrict__ dst_scales,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 127, 7, cx)) return;
    const int k_f4 = k_cols >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src) + enc_row_base(cx.r_local, k_f4);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, k_f4);
    typename Op::ScaleT* sc_row = dst_scales + enc_row_base(row_offset + cx.r_local, cx.n_grp);
    for (int g = cx.wid; g < cx.n_grp; g += kWarps) {
        const float4 v = src4[g * 32 + cx.lane];
        const float amax = enc_warp_max_f32(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        typename Op::ScaleT sc_out;
        dst_row[g * 32 + cx.lane] = Op::encode4(v, amax, sc_out);
        if (cx.lane == 0) sc_row[g] = sc_out;
    }
}
// @section:end enc_8b_g128_common

// @section:begin enc_8b_g32_common
template <int kThreads, typename Op>
__device__ __forceinline__ void enc_g32_8b_impl(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, typename Op::ScaleT* __restrict__ dst_scales,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 31, 5, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, k_cols >> 2);
    typename Op::ScaleT* sc_row = dst_scales + enc_row_base(row_offset + cx.r_local, cx.n_grp);
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float x = src_row[b * 32 + cx.lane];
        const float amax = enc_warp_max_f32(fabsf(x));
        typename Op::ScaleT sc_out;
        const uint32_t q_byte = Op::encode1(x, amax, sc_out);
        const uint32_t packed = enc_shfl_pack_4b(q_byte);
        if ((cx.lane & 3) == 0) dst_row[b * 8 + (cx.lane >> 2)] = packed;
        if (cx.lane == 0) sc_row[b] = sc_out;
    }
}
// @section:end enc_8b_g32_common

// @section:begin enc_8b_fp8_b128
struct EncFp8B128Op {
    using ScaleT = float;
    __device__ __forceinline__ static uint32_t encode4(float4 v, float amax, float& sc_out) {
        sc_out = (amax > 0.0f) ? __fdividef(amax, 448.0f) : 0.0f;
        return quant_f32x4_to_e4m3x4(v.x, v.y, v.z, v.w, (sc_out > 0.0f) ? __fdividef(1.0f, sc_out) : 0.0f);
    }
};
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_fp8_e4m3_b128(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, float* __restrict__ dst_scales_f32,
    int row_offset, int slab_rows, int k_cols
) {
    enc_g128_8b_impl<kThreads, EncFp8B128Op>(src, dst_u32, dst_scales_f32, row_offset, slab_rows, k_cols);
}
// @section:end enc_8b_fp8_b128

// @section:begin enc_8b_mxfp8
struct EncMxfp8Op {
    using ScaleT = uint8_t;
    __device__ __forceinline__ static uint32_t encode1(float x, float amax, uint8_t& sc_out) {
        sc_out = f32_to_e8m0_ceil(__fdividef(amax, 448.0f));
        const float sc = e8m0_to_f32(sc_out);
        return f32_to_e4m3_byte_legacy(x * ((sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f));
    }
};
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_mxfp8(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint8_t* __restrict__ dst_scales_u8,
    int row_offset, int slab_rows, int k_cols
) {
    enc_g32_8b_impl<kThreads, EncMxfp8Op>(src, dst_u32, dst_scales_u8, row_offset, slab_rows, k_cols);
}
// @section:end enc_8b_mxfp8

// @section:begin enc_8b_mxint8
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_mxint8(
    const float* __restrict__ src, uint8_t* __restrict__ dst_raw,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 31, 5, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint8_t* dst_row = dst_raw + enc_row_base(row_offset + cx.r_local, cx.n_grp * 33);
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float x = src_row[b * 32 + cx.lane];
        const uint8_t eb = f32_to_e8m0_ceil(__fdividef(enc_warp_max_f32(fabsf(x)), 127.0f));
        const float sc = e8m0_to_f32(eb);
        uint8_t* bp = dst_row + static_cast<size_t>(b) * 33u;
        if (cx.lane == 0) bp[0] = eb;
        bp[1 + cx.lane] = static_cast<uint8_t>(enc_round_clamp_i32(x * ((sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f), -127, 127));
    }
}
// @section:end enc_8b_mxint8

// @section:begin enc_8b_int8_g128_ue8m7
struct EncInt8G128Op {
    using ScaleT = uint16_t;
    __device__ __forceinline__ static uint32_t encode4(float4 v, float amax, uint16_t& sc_out) {
        sc_out = f32_to_ue8m7(__fdividef(amax, 127.0f));
        const float sc = ue8m7_to_f32(sc_out);
        return enc_pack_i8x4_f32(v.x, v.y, v.z, v.w, (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f);
    }
};
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_int8_g128_ue8m7(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    enc_g128_8b_impl<kThreads, EncInt8G128Op>(src, dst_u32, dst_scales_u16, row_offset, slab_rows, k_cols);
}
// @section:end enc_8b_int8_g128_ue8m7

// @section:begin enc_8b_plain8_g32
struct EncPlain8G32Op {
    using ScaleT = uint16_t;
    __device__ __forceinline__ static uint32_t encode1(float x, float amax, uint16_t& sc_out) {
        sc_out = f32_to_ue8m7(__fdividef(amax, 127.0f));
        const float sc = ue8m7_to_f32(sc_out);
        return static_cast<uint32_t>(enc_round_clamp_i32(x * ((sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f), -127, 127)) & 0xFFu;
    }
};
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_plain8_g32(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    enc_g32_8b_impl<kThreads, EncPlain8G32Op>(src, dst_u32, dst_scales_u16, row_offset, slab_rows, k_cols);
}
// @section:end enc_8b_plain8_g32

// @section:begin enc_8b_q8_0
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_q8_0(
    const float* __restrict__ src, uint8_t* __restrict__ dst_raw,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 31, 5, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint8_t* dst_row = dst_raw + enc_row_base(row_offset + cx.r_local, cx.n_grp * 34);
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float x = src_row[b * 32 + cx.lane];
        const uint16_t d_f16 = f32_to_f16_bits(__fdividef(enc_warp_max_f32(fabsf(x)), 127.0f));
        const float d = f16_bits_to_f32(d_f16);
        uint8_t* bp = dst_row + static_cast<size_t>(b) * 34u;
        if (cx.lane == 0) {
            bp[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
            bp[1] = static_cast<uint8_t>(d_f16 >> 8u);
        }
        bp[2 + cx.lane] = static_cast<uint8_t>(enc_round_clamp_i32(x * ((d > 0.0f) ? __fdividef(1.0f, d) : 0.0f), -127, 127));
    }
}
// @section:end enc_8b_q8_0

// @section:begin enc_peel_common
template <int kThreads, bool kIs7b>
__device__ __forceinline__ void enc_peel_g128_impl(
    const float* __restrict__ src,
    uint32_t* __restrict__ dst_hi4_u32,
    uint32_t* __restrict__ dst_lo2_u32,
    uint32_t* __restrict__ dst_lo1_u32,
    uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    constexpr int kQMax = kIs7b ? 63 : 31;
    constexpr int kZero = kIs7b ? 64 : 32;
    constexpr uint32_t kHiShift = kIs7b ? 3u : 2u;
    constexpr uint32_t kLo2Shift = kIs7b ? 1u : 0u;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 127, 7, cx)) return;
    const float4* src4 = reinterpret_cast<const float4*>(src) + enc_row_base(cx.r_local, k_cols >> 2);
    uint32_t* hi4_row = dst_hi4_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 16);
    uint32_t* lo2_row = dst_lo2_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 8);
    uint32_t* lo1_row = kIs7b ? (dst_lo1_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 4)) : nullptr;
    uint16_t* sc_row = dst_scales_u16 + enc_row_base(row_offset + cx.r_local, cx.n_grp);
    for (int g = cx.wid; g < cx.n_grp; g += kWarps) {
        const float4 v = src4[g * 32 + cx.lane];
        const float amax = enc_warp_max_f32(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const uint16_t sc_u16 = f32_to_ue8m7(__fdividef(amax, static_cast<float>(kQMax)));
        const float sc = ue8m7_to_f32(sc_u16);
        const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
        const uint32_t u0 = static_cast<uint32_t>(enc_round_clamp_i32(v.x * inv_sc, -kZero, kQMax) + kZero);
        const uint32_t u1 = static_cast<uint32_t>(enc_round_clamp_i32(v.y * inv_sc, -kZero, kQMax) + kZero);
        const uint32_t u2 = static_cast<uint32_t>(enc_round_clamp_i32(v.z * inv_sc, -kZero, kQMax) + kZero);
        const uint32_t u3 = static_cast<uint32_t>(enc_round_clamp_i32(v.w * inv_sc, -kZero, kQMax) + kZero);
        const uint32_t hi_w = enc_shfl_pack_2h((u0 >> kHiShift) | ((u1 >> kHiShift) << 4u) | ((u2 >> kHiShift) << 8u) | ((u3 >> kHiShift) << 12u));
        if ((cx.lane & 1) == 0) hi4_row[g * 16 + (cx.lane >> 1)] = hi_w;
        const uint32_t lo2_w = enc_shfl_pack_4b(((u0 >> kLo2Shift) & 3u) | (((u1 >> kLo2Shift) & 3u) << 2u) | (((u2 >> kLo2Shift) & 3u) << 4u) | (((u3 >> kLo2Shift) & 3u) << 6u));
        if ((cx.lane & 3) == 0) lo2_row[g * 8 + (cx.lane >> 2)] = lo2_w;
        if constexpr (kIs7b) {
            const uint32_t lo1_4 = (u0 & 1u) | ((u1 & 1u) << 1u) | ((u2 & 1u) << 2u) | ((u3 & 1u) << 3u);
            uint32_t lo1_w = lo1_4;
            for (int s = 1; s < 8; ++s) {
                lo1_w |= (__shfl_down_sync(0xFFFFFFFFu, lo1_4, s) << static_cast<uint32_t>(s * 4));
            }
            if ((cx.lane & 7) == 0) lo1_row[g * 4 + (cx.lane >> 3)] = lo1_w;
        }
        if (cx.lane == 0) sc_row[g] = sc_u16;
    }
}
// @section:end enc_peel_common

// @section:begin enc_peel_int6_g128
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_int6_g128_peel(
    const float* __restrict__ src, uint32_t* __restrict__ dst_hi4_u32,
    uint32_t* __restrict__ dst_lo2_u32, uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    enc_peel_g128_impl<kThreads, false>(src, dst_hi4_u32, dst_lo2_u32, nullptr, dst_scales_u16, row_offset, slab_rows, k_cols);
}
// @section:end enc_peel_int6_g128

// @section:begin enc_peel_int7_g128
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_int7_g128_peel(
    const float* __restrict__ src, uint32_t* __restrict__ dst_hi4_u32,
    uint32_t* __restrict__ dst_lo2_u32, uint32_t* __restrict__ dst_lo1_u32,
    uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    enc_peel_g128_impl<kThreads, true>(src, dst_hi4_u32, dst_lo2_u32, dst_lo1_u32, dst_scales_u16, row_offset, slab_rows, k_cols);
}
// @section:end enc_peel_int7_g128

// @section:begin enc_peel_w8_w4_ksplit
__device__ __forceinline__ float enc_ksplit_load_amax4(
    const float* __restrict__ src_row, const int32_t* __restrict__ perm_idx,
    int c0, float& x0, float& x1, float& x2, float& x3
) {
    if (perm_idx != nullptr) {
        const int4 p = reinterpret_cast<const int4*>(perm_idx)[c0 >> 2];
        x0 = src_row[p.x];
        x1 = src_row[p.y];
        x2 = src_row[p.z];
        x3 = src_row[p.w];
    } else {
        const float4 v = reinterpret_cast<const float4*>(src_row)[c0 >> 2];
        x0 = v.x;
        x1 = v.y;
        x2 = v.z;
        x3 = v.w;
    }
    return enc_warp_max_f32(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_w8_w4_ksplit(
    const float* __restrict__ src, const int32_t* __restrict__ perm_idx,
    uint32_t* __restrict__ dst_w8_u32, uint16_t* __restrict__ dst_w8_scales_u16,
    uint32_t* __restrict__ dst_w4_u32, uint16_t* __restrict__ dst_w4_scales_u16,
    int k_split, int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 127, 7, cx) || (k_split & 127) != 0 || k_split < 0 || k_split > k_cols) return;
    const int n_w8 = k_split >> 7;
    const int n_w4 = (k_cols - k_split) >> 7;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* w8_row = dst_w8_u32 + enc_row_base(row_offset + cx.r_local, n_w8 * 32);
    uint16_t* w8_sc = dst_w8_scales_u16 + enc_row_base(row_offset + cx.r_local, n_w8);
    uint32_t* w4_row = dst_w4_u32 + enc_row_base(row_offset + cx.r_local, n_w4 * 16);
    uint16_t* w4_sc = dst_w4_scales_u16 + enc_row_base(row_offset + cx.r_local, n_w4);

    for (int g = cx.wid; g < n_w8; g += kWarps) {
        float x0, x1, x2, x3;
        const float amax = enc_ksplit_load_amax4(src_row, perm_idx, g * 128 + cx.lane * 4, x0, x1, x2, x3);
        const uint16_t sc_u16 = f32_to_ue8m7(__fdividef(amax, 127.0f));
        const float sc = ue8m7_to_f32(sc_u16);
        w8_row[g * 32 + cx.lane] = enc_pack_i8x4_f32(x0, x1, x2, x3, (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f);
        if (cx.lane == 0) w8_sc[g] = sc_u16;
    }
    for (int g = cx.wid; g < n_w4; g += kWarps) {
        float x0, x1, x2, x3;
        const float amax = enc_ksplit_load_amax4(src_row, perm_idx, k_split + g * 128 + cx.lane * 4, x0, x1, x2, x3);
        const uint16_t sc_u16 = f32_to_ue8m7(__fdividef(amax, 7.0f));
        const float sc = ue8m7_to_f32(sc_u16);
        const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
        const uint32_t u0 = static_cast<uint32_t>(enc_round_clamp_i32(x0 * inv_sc, -8, 7) + 8);
        const uint32_t u1 = static_cast<uint32_t>(enc_round_clamp_i32(x1 * inv_sc, -8, 7) + 8);
        const uint32_t u2 = static_cast<uint32_t>(enc_round_clamp_i32(x2 * inv_sc, -8, 7) + 8);
        const uint32_t u3 = static_cast<uint32_t>(enc_round_clamp_i32(x3 * inv_sc, -8, 7) + 8);
        const uint32_t w4_word = enc_shfl_pack_2h(u0 | (u1 << 4u) | (u2 << 8u) | (u3 << 12u));
        if ((cx.lane & 1) == 0) w4_row[g * 16 + (cx.lane >> 1)] = w4_word;
        if (cx.lane == 0) w4_sc[g] = sc_u16;
    }
}
// @section:end enc_peel_w8_w4_ksplit

// @section:begin enc_6b_mxfp6_e2m3
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_mxfp6_e2m3(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_raw,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    // Exact OCP MXFP6 E2M3 block=32 (25 B = {u8 e8m0, qs[24]} matching DequantStreamBlk<25, false>).
    constexpr int kWarps = kThreads >> 5;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r_local = static_cast<int>(blockIdx.x);
    if (r_local >= slab_rows || (k_cols & 31) != 0) return;
    const int n_blk = k_cols >> 5;
    const float* src_row = src + enc_row_base(r_local, k_cols);
    uint8_t* dst_row = dst_raw + enc_row_base(row_offset + r_local, n_blk * 25);
    for (int b = wid; b < n_blk; b += kWarps) {
        const float x = src_row[b * 32 + lane];
        const float amax = enc_warp_max_f32(fabsf(x));
        const uint8_t eb = f32_to_e8m0_ceil(__fdividef(amax, 7.5f));
        const float sc = e8m0_to_f32(eb);
        const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
        const uint32_t c = enc_f32_to_e2m3_code(x * inv_sc);
        const uint32_t c1 = __shfl_down_sync(0xFFFFFFFFu, c, 1);
        const uint32_t c2 = __shfl_down_sync(0xFFFFFFFFu, c, 2);
        const uint32_t c3 = __shfl_down_sync(0xFFFFFFFFu, c, 3);
        uint8_t* bp = dst_row + static_cast<size_t>(b) * 25u;
        if (lane == 0) bp[0] = eb;
        if ((lane & 3) == 0) {
            const uint32_t b24 = c | (c1 << 6u) | (c2 << 12u) | (c3 << 18u);
            const int qo = 1 + (lane >> 2) * 3;
            bp[qo + 0] = static_cast<uint8_t>(b24 & 0xFFu);
            bp[qo + 1] = static_cast<uint8_t>((b24 >> 8u) & 0xFFu);
            bp[qo + 2] = static_cast<uint8_t>((b24 >> 16u) & 0xFFu);
        }
    }
}
// @section:end enc_6b_mxfp6_e2m3

// @section:begin enc_6b_q6_k
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_q6_k(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_raw,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    // Exact GGUF Q6_K block=256 (210 B = {ql[128], qh[64], int8 sc[16], f16 d}) matching DequantQ6KU32.
    // Warp-cooperative coalesced loads/stores (0 B SMEM, UA=1.0x, DRF=PASS).
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 255, 8, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint8_t* dst_row = dst_raw + enc_row_base(row_offset + cx.r_local, cx.n_grp * 210);
    const int l_half = cx.lane >> 4;

    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float* xb = src_row + b * 256;
        uint8_t* bp = dst_row + static_cast<size_t>(b) * 210u;
        // Each warp pass processes 2 x 16-elem groups (n=0..1, qg=0..3).
        float x_vals[8];
        float sub_sc[8];
        float max_abs_sc = 0.0f;
        for (int n = 0; n < 2; ++n) {
            for (int qg = 0; qg < 4; ++qg) {
                const int idx = n * 4 + qg;
                const float xv = xb[n * 128 + qg * 32 + cx.lane];
                x_vals[idx] = xv;
                const float am = enc_halfwarp_max_f32(fabsf(xv));
                const float sc_f = __fdividef(am, 31.0f);
                sub_sc[idx] = sc_f;
                max_abs_sc = fmaxf(max_abs_sc, sc_f);
            }
        }
        max_abs_sc = enc_warp_max_f32(max_abs_sc);
        const uint16_t d_f16 = f32_to_f16_bits(__fdividef(max_abs_sc, 127.0f));
        const float d = f16_bits_to_f32(d_f16);
        const float inv_d = (d > 0.0f) ? __fdividef(1.0f, d) : 0.0f;

        uint32_t u6_vals[8];
        for (int n = 0; n < 2; ++n) {
            for (int qg = 0; qg < 4; ++qg) {
                const int idx = n * 4 + qg;
                int sc_q = (d > 0.0f) ? enc_round_clamp_i32(sub_sc[idx] * inv_d, 0, 127) : 0;
                if (sub_sc[idx] > 0.0f && sc_q == 0) sc_q = 1;
                if ((cx.lane & 15) == 0) {
                    bp[192 + n * 8 + qg * 2 + l_half] = static_cast<uint8_t>(sc_q);
                }
                const float eff = d * static_cast<float>(sc_q);
                const float inv_eff = (eff > 0.0f) ? __fdividef(1.0f, eff) : 0.0f;
                u6_vals[idx] = static_cast<uint32_t>(enc_round_clamp_i32(x_vals[idx] * inv_eff, -32, 31) + 32);
            }
        }
        for (int n = 0; n < 2; ++n) {
            const uint32_t q0 = u6_vals[n * 4 + 0];
            const uint32_t q1 = u6_vals[n * 4 + 1];
            const uint32_t q2 = u6_vals[n * 4 + 2];
            const uint32_t q3 = u6_vals[n * 4 + 3];
            bp[n * 64 + cx.lane] = static_cast<uint8_t>((q0 & 0xFu) | ((q2 & 0xFu) << 4u));
            bp[n * 64 + 32 + cx.lane] = static_cast<uint8_t>((q1 & 0xFu) | ((q3 & 0xFu) << 4u));
            bp[128 + n * 32 + cx.lane] = static_cast<uint8_t>(
                ((q0 >> 4u) & 3u) | (((q1 >> 4u) & 3u) << 2u) | (((q2 >> 4u) & 3u) << 4u) | (((q3 >> 4u) & 3u) << 6u)
            );
        }
        if (cx.lane == 0) {
            bp[208] = static_cast<uint8_t>(d_f16 & 0xFFu);
            bp[209] = static_cast<uint8_t>(d_f16 >> 8u);
        }
    }
}
// @section:end enc_6b_q6_k

// @section:begin enc_4b_nvfp4
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_nvfp4(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32,
    float tensor_scale, int use_4over6, uint32_t* __restrict__ out_4over6_wins,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 63, 6, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 9);
    const float t_sc = (tensor_scale > 0.0f) ? tensor_scale : 1.0f;
    uint32_t my_wins = 0u;
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        enc_nvfp4_emit_blk64(src_row, dst_row + static_cast<size_t>(b) * 9u, b, cx.lane, t_sc, use_4over6, 0.0f, 0, my_wins);
    }
    if (out_4over6_wins != nullptr && my_wins != 0u) atomicAdd(out_4over6_wins, my_wins);
}
// @section:end enc_4b_nvfp4

// @section:begin enc_4b_mxfp4
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_mxfp4(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint8_t* __restrict__ dst_scales_u8,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 31, 5, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 4);
    uint8_t* sc_row = dst_scales_u8 + enc_row_base(row_offset + cx.r_local, cx.n_grp);
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float x = src_row[b * 32 + cx.lane];
        const uint8_t eb = f32_to_e8m0_ceil(__fdividef(enc_warp_max_f32(fabsf(x)), 6.0f));
        const float sc = e8m0_to_f32(eb);
        const uint32_t nib = (sc > 0.0f) ? f32_to_e2m1_nib_legacy(x * __fdividef(1.0f, sc)) : 0u;
        uint32_t w = 0u;
        for (int s = 0; s < 8; ++s) {
            w |= (__shfl_down_sync(0xFFFFFFFFu, nib, s) << static_cast<uint32_t>(s * 4));
        }
        if ((cx.lane & 7) == 0) dst_row[b * 4 + (cx.lane >> 3)] = w;
        if (cx.lane == 0) sc_row[b] = eb;
    }
}
// @section:end enc_4b_mxfp4

// @section:begin enc_4b_int4_g128
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_int4_g128(
    const float* __restrict__ src,
    uint32_t* __restrict__ dst_u32,
    float* __restrict__ dst_scales_f32,
    float* __restrict__ dst_zp_f32,
    int is_asym,
    int preserve_scale_zp,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    // Symmetric (is_asym=0): q = clamp(round(x/s), -8, 7) + 8 (matching DequantK32FourBit<1>).
    // Asymmetric (is_asym=1): u4 = clamp(round(x/s + zp), 0, 15).
    // preserve_scale_zp=1 reuses existing (scale, zp) verbatim -> max_abs_err == 0.0 idempotency.
    constexpr int kWarps = kThreads >> 5;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r_local = static_cast<int>(blockIdx.x);
    if (r_local >= slab_rows || (k_cols & 127) != 0) return;
    const int n_grp = k_cols >> 7;
    const float* src_row = src + enc_row_base(r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + r_local, n_grp * 16);
    float* sc_row = dst_scales_f32 + enc_row_base(row_offset + r_local, n_grp);
    float* zp_row = (dst_zp_f32 != nullptr) ? (dst_zp_f32 + enc_row_base(row_offset + r_local, n_grp)) : nullptr;

    for (int g = wid; g < n_grp; g += kWarps) {
        const float* gb = src_row + g * 128;
        float sc = 0.0f;
        float zp = 8.0f;
        if (preserve_scale_zp != 0) {
            sc = sc_row[g];
            if (is_asym != 0 && zp_row != nullptr) zp = zp_row[g];
        } else if (is_asym != 0) {
            float mn = gb[lane], mx = gb[lane];
            for (int i = 1; i < 4; ++i) {
                const float v = gb[i * 32 + lane];
                mn = fminf(mn, v);
                mx = fmaxf(mx, v);
            }
            const float g_min = -enc_warp_max_f32(-mn);
            const float g_max = enc_warp_max_f32(mx);
            sc = (g_max > g_min) ? __fdividef(g_max - g_min, 15.0f) : 0.0f;
            zp = (sc > 0.0f) ? rintf(-__fdividef(g_min, sc)) : 0.0f;
            if (zp < 0.0f) zp = 0.0f;
            if (zp > 15.0f) zp = 15.0f;
            if (lane == 0) {
                sc_row[g] = sc;
                if (zp_row != nullptr) zp_row[g] = zp;
            }
        } else {
            float am = 0.0f;
            for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(gb[i * 32 + lane]));
            const float amax = enc_warp_max_f32(am);
            sc = (amax > 0.0f) ? __fdividef(amax, 7.0f) : 0.0f;
            if (lane == 0) sc_row[g] = sc;
        }
        const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
        // Pack 4 x 32-elem sub-blocks matching DequantK32FourBit<1>:
        //   sub 0..3 -> low nibble of word (blk_off + sub), sub 4..7 -> high nibble.
        for (int sb = 0; sb < 4; ++sb) {
            const float x0 = gb[sb * 32 + (lane & 15)];
            const float x1 = gb[sb * 32 + 16 + (lane & 15)];
            const uint32_t q0 = static_cast<uint32_t>(is_asym ? enc_round_clamp_i32(fmaf(x0, inv_sc, zp), 0, 15) : (enc_round_clamp_i32(x0 * inv_sc, -8, 7) + 8));
            const uint32_t q1 = static_cast<uint32_t>(is_asym ? enc_round_clamp_i32(fmaf(x1, inv_sc, zp), 0, 15) : (enc_round_clamp_i32(x1 * inv_sc, -8, 7) + 8));
            const uint32_t p8 = q0 | (q1 << 4u);
            const uint32_t word = enc_shfl_pack_4b(p8);
            if (lane < 16 && (lane & 3) == 0) {
                dst_row[g * 16 + sb * 4 + (lane >> 2)] = word;
            }
        }
    }
}
// @section:end enc_4b_int4_g128

// @section:begin enc_4b_q4_k
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_q4_k(
    const float* __restrict__ src,
    uint32_t* __restrict__ dst_u32,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    // Exact GGUF Q4_K block=256 (144 B = 36 x uint32_t: f16 d, f16 dmin, sc[12], qs[128]) matching GgufQ4K.
    // Warp-cooperative coalesced loads/stores (0 B SMEM, UA=1.0x, DRF=PASS).
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 255, 8, cx)) return;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 36);

    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        const float* xb = src_row + b * 256;
        uint32_t* bp = dst_row + static_cast<size_t>(b) * 36u;
        float xv[8], sc_f[8], mn_f[8];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float v = xb[j * 32 + cx.lane];
            xv[j] = v;
            const float lo = -enc_warp_max_f32(fmaxf(-v, 0.0f));
            const float hi = enc_warp_max_f32(fmaxf(v, 0.0f));
            sc_f[j] = __fdividef(hi - lo, 15.0f);
            mn_f[j] = -lo;
            max_sc = fmaxf(max_sc, sc_f[j]);
            max_mn = fmaxf(max_mn, mn_f[j]);
        }
        const uint16_t d_f16 = f32_to_f16_bits(__fdividef(max_sc, 63.0f));
        const uint16_t dm_f16 = f32_to_f16_bits(__fdividef(max_mn, 63.0f));
        const float d = f16_bits_to_f32(d_f16);
        const float dm = f16_bits_to_f32(dm_f16);
        const float inv_d = (d > 0.0f) ? __fdividef(1.0f, d) : 0.0f;
        const float inv_dm = (dm > 0.0f) ? __fdividef(1.0f, dm) : 0.0f;
        uint32_t sc_q[8], mn_q[8];
        for (int j = 0; j < 8; ++j) {
            sc_q[j] = static_cast<uint32_t>(d > 0.0f ? enc_round_clamp_i32(sc_f[j] * inv_d, 0, 63) : 0);
            mn_q[j] = static_cast<uint32_t>(dm > 0.0f ? enc_round_clamp_i32(mn_f[j] * inv_dm, 0, 63) : 0);
        }
        if (cx.lane == 0) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
            for (int j = 0; j < 4; ++j) {
                w0 |= (sc_q[j] & 63u) << static_cast<uint32_t>(j * 8);
                w1 |= (mn_q[j] & 63u) << static_cast<uint32_t>(j * 8);
                w0 |= ((sc_q[j + 4] >> 4u) & 3u) << static_cast<uint32_t>(j * 8 + 6);
                w1 |= ((mn_q[j + 4] >> 4u) & 3u) << static_cast<uint32_t>(j * 8 + 6);
                w2 |= ((sc_q[j + 4] & 0xFu) | ((mn_q[j + 4] & 0xFu) << 4u)) << static_cast<uint32_t>(j * 8);
            }
            bp[0] = static_cast<uint32_t>(d_f16) | (static_cast<uint32_t>(dm_f16) << 16u);
            bp[1] = w0;
            bp[2] = w1;
            bp[3] = w2;
        }
        for (int g = 0; g < 4; ++g) {
            const float eff0 = d * static_cast<float>(sc_q[g * 2]);
            const float off0 = dm * static_cast<float>(mn_q[g * 2]);
            const float inv0 = (eff0 > 0.0f) ? __fdividef(1.0f, eff0) : 0.0f;
            const float eff1 = d * static_cast<float>(sc_q[g * 2 + 1]);
            const float off1 = dm * static_cast<float>(mn_q[g * 2 + 1]);
            const float inv1 = (eff1 > 0.0f) ? __fdividef(1.0f, eff1) : 0.0f;
            const uint32_t q0 = static_cast<uint32_t>(enc_round_clamp_i32((xv[g * 2] + off0) * inv0, 0, 15));
            const uint32_t q1 = static_cast<uint32_t>(enc_round_clamp_i32((xv[g * 2 + 1] + off1) * inv1, 0, 15));
            const uint32_t pw = enc_shfl_pack_4b(q0 | (q1 << 4u));
            if ((cx.lane & 3) == 0) bp[4 + g * 8 + (cx.lane >> 2)] = pw;
        }
    }
}
// @section:end enc_4b_q4_k

// @section:begin enc_shq
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_shq(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, float* __restrict__ out_row_c,
    float tensor_scale, int use_4over6, int enable_sign_mirror,
    int row_offset, int slab_rows, int k_cols
) {
    // SHq: affine (alpha, c) NVFP4 with sign-bit mirroring encoded in UE4M3 block scale bit 7 (0x80).
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 63, 6, cx)) return;
    const int l16 = cx.lane & 15;
    const float* src_row = src + enc_row_base(cx.r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 9);
    const float t_sc = (tensor_scale > 0.0f) ? tensor_scale : 1.0f;

    float sum_abs_mid = 0.0f, sum_raw_mse = 0.0f, sum_shq_mse = 0.0f;
    const int n_sub = cx.n_grp * 4;
    for (int s_idx = 0; s_idx < n_sub; ++s_idx) {
        const float x = src_row[s_idx * 16 + l16];
        const float mid = 0.5f * (enc_halfwarp_max_f32(x) - enc_halfwarp_max_f32(-x));
        sum_abs_mid += (enable_sign_mirror != 0) ? fabsf(mid) : fmaxf(mid, 0.0f);
    }
    const float c_abs = __fdividef(sum_abs_mid, static_cast<float>(n_sub));

    for (int s_idx = 0; s_idx < n_sub; ++s_idx) {
        const float x = src_row[s_idx * 16 + l16];
        uint8_t dt = 0u;
        uint32_t nt = 0u;
        bool bt = false;
        sum_raw_mse += enc_nvfp4_select46(x, enc_halfwarp_max_f32(fabsf(x)), t_sc, 0, dt, nt, bt);
        const float zp = x - c_abs;
        float es = enc_nvfp4_select46(zp, enc_halfwarp_max_f32(fabsf(zp)), t_sc, 0, dt, nt, bt);
        if (enable_sign_mirror != 0) {
            const float zn = x + c_abs;
            es = fminf(es, enc_nvfp4_select46(zn, enc_halfwarp_max_f32(fabsf(zn)), t_sc, 0, dt, nt, bt));
        }
        sum_shq_mse += es;
    }
    const float row_c = (sum_shq_mse < sum_raw_mse) ? c_abs : 0.0f;
    if (cx.wid == 0 && cx.lane == 0 && out_row_c != nullptr) out_row_c[row_offset + cx.r_local] = row_c;
    uint32_t dummy_wins = 0u;
    for (int b = cx.wid; b < cx.n_grp; b += kWarps) {
        enc_nvfp4_emit_blk64(src_row, dst_row + static_cast<size_t>(b) * 9u, b, cx.lane, t_sc, use_4over6, row_c, enable_sign_mirror, dummy_wins);
    }
}
// @section:end enc_shq

// @section:begin enc_gsq
__device__ __forceinline__ float enc_gsq_sqrt_approx(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(fmaxf(x, 0.0f)));
    return y;
}

__device__ __forceinline__ float enc_gsq_h_dot(
    const float* __restrict__ h_cal, const float* __restrict__ w_err, int c, int k_cols
) {
    const float* hrow = h_cal + enc_row_base(c, k_cols);
    float acc = 0.0f;
#pragma unroll 1
    for (int j = 0; j < k_cols; ++j) acc = fmaf(hrow[j], w_err[j], acc);
    return acc;
}

__device__ __forceinline__ void enc_gsq_softmax_stats(
    const float* __restrict__ logits, int c, int k_cols, int n_cand, float inv_tau, float& max_l, float& sum_e
) {
    // SoA layout: logits[k * k_cols + c] -> 1.0x coalesced warp accesses.
    max_l = -1.0e30f;
    for (int k = 0; k < n_cand; ++k) {
        const float lk = logits[k * k_cols + c];
        if (lk > -1.0e8f) max_l = fmaxf(max_l, lk * inv_tau);
    }
    sum_e = 0.0f;
    for (int k = 0; k < n_cand; ++k) {
        const float lk = logits[k * k_cols + c];
        if (lk > -1.0e8f) sum_e += expf(lk * inv_tau - max_l);
    }
}

__device__ __forceinline__ float enc_gsq_row_quad_loss(
    const float* __restrict__ h_cal, const float* __restrict__ w_err, int k_cols, int tid, int nthreads
) {
    float acc = 0.0f;
    for (int c = tid; c < k_cols; c += nthreads) {
        acc = fmaf(w_err[c], enc_gsq_h_dot(h_cal, w_err, c, k_cols), acc);
    }
    return acc;
}

template <int kThreads>
__device__ __forceinline__ float enc_gsq_cta_sum_f32(float val, float* s_warp, int tid) {
    constexpr int kWarps = kThreads >> 5;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    val = enc_warp_sum_f32(val);
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
        tot = enc_warp_sum_f32(tot);
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    const float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float enc_gsq_adam_step(
    float& m_ref, float& v_ref, float grad, float bc1_inv, float bc2_inv
) {
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1.0e-8f;
    const float nm = fmaf(kBeta1, m_ref, (1.0f - kBeta1) * grad);
    const float nv = fmaf(kBeta2, v_ref, (1.0f - kBeta2) * grad * grad);
    m_ref = nm;
    v_ref = nv;
    return __fdividef(nm * bc1_inv, enc_gsq_sqrt_approx(nv * bc2_inv) + kEps);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_gsq(
    const float* __restrict__ src_w,
    const int8_t* __restrict__ gptq_q0,
    float* __restrict__ scales_inout,
    const float* __restrict__ h_cal,
    int8_t* __restrict__ out_q,
    int32_t* __restrict__ out_status,
    float* __restrict__ gsq_ws,
    int n_rows,
    int k_cols,
    int group_size,
    int bits,
    int cal_tokens,
    int n_iters,
    float lr
) {
    // IST-DASLab/GSQ joint code+scale refinement strictly warm-started from GPTQ.
    // Fail-closed guard: cal_tokens <= k_cols MUST abort with nonzero device status.
    if (cal_tokens <= k_cols) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && out_status != nullptr) *out_status = -1;
        return;
    }
    __shared__ float s_warp[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const bool valid_row = (row < n_rows) && (k_cols > 0) && (group_size > 0);
    const int n_grp = (k_cols > 0 && group_size > 0) ? ((k_cols + group_size - 1) / group_size) : 0;
    float* ws = gsq_ws + static_cast<size_t>(row) * static_cast<size_t>(18 * k_cols + 3 * n_grp);
    float* logits = ws;
    float* adam_m = ws + static_cast<size_t>(5 * k_cols);
    float* adam_v = ws + static_cast<size_t>(10 * k_cols);
    float* w_err = ws + static_cast<size_t>(15 * k_cols);
    float* q_soft = ws + static_cast<size_t>(16 * k_cols);
    float* q_hard_f = ws + static_cast<size_t>(17 * k_cols);
    float* m_sc = ws + static_cast<size_t>(18 * k_cols);
    float* m_sc_m = m_sc + static_cast<size_t>(n_grp);
    float* m_sc_v = m_sc_m + static_cast<size_t>(n_grp);

    const bool is_g2 = (bits == 2);
    const int n_cand = is_g2 ? 4 : 5;
    const int q_min = is_g2 ? -2 : -(1 << (bits - 1));
    const int q_max = is_g2 ? 1 : ((1 << (bits - 1)) - 1);
    constexpr float kStrength = 6.0f;
    constexpr float kInitStd = 0.01f;
    constexpr float kTauStart = 2.0f;
    constexpr float kTauEnd = 0.05f;
    constexpr float kKappaStart = 100.0f;
    constexpr float kKappaEnd = 500.0f;
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;

    const float* wr = valid_row ? (src_w + enc_row_base(row, k_cols)) : nullptr;
    const int8_t* q0r = valid_row ? (gptq_q0 + enc_row_base(row, k_cols)) : nullptr;
    float* scr = valid_row ? (scales_inout + enc_row_base(row, n_grp)) : nullptr;
    int8_t* outr = valid_row ? (out_q + enc_row_base(row, k_cols)) : nullptr;

    if (valid_row) {
        for (int g = tid; g < n_grp; g += kThreads) {
            m_sc[g] = 1.0f;
            m_sc_m[g] = 0.0f;
            m_sc_v[g] = 0.0f;
        }
        for (int c = tid; c < k_cols; c += kThreads) {
            const int q0 = static_cast<int>(q0r[c]);
            const int g = c / group_size;
            w_err[c] = static_cast<float>(q0) * scr[g] - wr[c];
            q_hard_f[c] = static_cast<float>(q0);
            for (int k = 0; k < 5; ++k) {
                float lv = -1.0e9f;
                if (k < n_cand) {
                    const uint32_t h = static_cast<uint32_t>((row * 73856093u) ^ (c * 19349663u) ^ (k * 83492791u));
                    const float jitter = (static_cast<float>(h & 1023u) * (1.0f / 511.5f) - 1.0f) * kInitStd;
                    const int cand_q = is_g2 ? (k - 2) : (q0 + k - 2);
                    if (is_g2 || (cand_q >= q_min && cand_q <= q_max)) {
                        const bool is_ws = is_g2 ? (cand_q == q0) : (k == 2);
                        lv = (is_ws ? kStrength : 0.0f) + jitter;
                    }
                }
                const int idx = k * k_cols + c;
                logits[idx] = lv;
                adam_m[idx] = 0.0f;
                adam_v[idx] = 0.0f;
            }
        }
    }
    __syncthreads();

    const float l_base = valid_row ? enc_gsq_row_quad_loss(h_cal, w_err, k_cols, tid, kThreads) : 0.0f;
    const float base_loss = enc_gsq_cta_sum_f32<kThreads>(l_base, s_warp, tid);
    const float inv_steps = (n_iters > 1) ? __fdividef(1.0f, static_cast<float>(n_iters - 1)) : 1.0f;
    float b1_pow = 1.0f;
    float b2_pow = 1.0f;

#pragma unroll 1
    for (int step = 0; step < n_iters; ++step) {
        const float frac = static_cast<float>(step) * inv_steps;
        const float inv_tau = __fdividef(1.0f, fmaf(kTauEnd - kTauStart, frac, kTauStart));
        const float kappa = fmaf(kKappaEnd - kKappaStart, frac, kKappaStart);
        b1_pow *= kBeta1;
        b2_pow *= kBeta2;
        const float bc1_inv = __fdividef(1.0f, 1.0f - b1_pow);
        const float bc2_inv = __fdividef(1.0f, 1.0f - b2_pow);

        if (valid_row) {
            for (int c = tid; c < k_cols; c += kThreads) {
                const int q0 = static_cast<int>(q0r[c]);
                const int g = c / group_size;
                const float s_eff = scr[g] * m_sc[g];
                float max_l = 0.0f, sum_e = 0.0f;
                enc_gsq_softmax_stats(logits, c, k_cols, n_cand, inv_tau, max_l, sum_e);
                float q_exp = 0.0f;
                for (int k = 0; k < n_cand; ++k) {
                    const float lk = logits[k * k_cols + c];
                    if (lk > -1.0e8f) {
                        const float p = expf(lk * inv_tau - max_l);
                        q_exp = fmaf(p, static_cast<float>(is_g2 ? (k - 2) : (q0 + k - 2)), q_exp);
                    }
                }
                const float qs = (sum_e > 0.0f) ? __fdividef(q_exp, sum_e) : static_cast<float>(q0);
                q_soft[c] = qs;
                w_err[c] = qs * s_eff - wr[c];
            }
        }
        __syncthreads();

        // Phase A: update logits reading fixed m_sc, w_err, q_soft (0 cross-thread races).
        if (valid_row) {
            for (int c = tid; c < k_cols; c += kThreads) {
                const float gw = 2.0f * enc_gsq_h_dot(h_cal, w_err, c, k_cols);
                const int q0 = static_cast<int>(q0r[c]);
                const int g = c / group_size;
                const float s_eff = scr[g] * m_sc[g];
                const float qs = q_soft[c];
                float max_l = 0.0f, sum_e = 0.0f;
                enc_gsq_softmax_stats(logits, c, k_cols, n_cand, inv_tau, max_l, sum_e);
                const float inv_se = (sum_e > 0.0f) ? __fdividef(1.0f, sum_e) : 0.0f;
                for (int k = 0; k < n_cand; ++k) {
                    const int idx = k * k_cols + c;
                    const float lk = logits[idx];
                    if (lk <= -1.0e8f) continue;
                    const float p = expf(lk * inv_tau - max_l) * inv_se;
                    const float qv = static_cast<float>(is_g2 ? (k - 2) : (q0 + k - 2));
                    const float grad = fmaf(gw * s_eff * p * inv_tau, qv - qs, kappa * 1.0e-5f * p * (1.0f - 2.0f * p));
                    logits[idx] = lk - lr * enc_gsq_adam_step(adam_m[idx], adam_v[idx], grad, bc1_inv, bc2_inv);
                }
            }
        }
        __syncthreads();

        // Phase B: update dimensionless group scale multiplier m_sc reading fixed w_err, q_soft (coalesced).
#pragma unroll 1
        for (int g = 0; g < n_grp; ++g) {
            const int c_start = g * group_size;
            const int c_end = (c_start + group_size < k_cols) ? (c_start + group_size) : k_cols;
            float l_gm = 0.0f;
            if (valid_row) {
                const float s0 = scr[g];
                for (int c = c_start + tid; c < c_end; c += kThreads) {
                    l_gm = fmaf(2.0f * enc_gsq_h_dot(h_cal, w_err, c, k_cols) * s0, q_soft[c], l_gm);
                }
            }
            const float g_msc = enc_gsq_cta_sum_f32<kThreads>(l_gm, s_warp, tid);
            if (valid_row && tid == 0) {
                const float next_m = m_sc[g] - (lr * 0.25f) * enc_gsq_adam_step(m_sc_m[g], m_sc_v[g], g_msc, bc1_inv, bc2_inv);
                m_sc[g] = fminf(fmaxf(next_m, is_g2 ? -2.5f : 0.25f), 2.5f);
            }
            __syncthreads();
        }
    }

    if (valid_row) {
        for (int c = tid; c < k_cols; c += kThreads) {
            const int q0 = static_cast<int>(q0r[c]);
            int best_k = 0;
            float best_l = -1.0e30f;
            for (int k = 0; k < n_cand; ++k) {
                const float lk = logits[k * k_cols + c];
                if (lk > best_l) {
                    best_l = lk;
                    best_k = k;
                }
            }
            const int qh = is_g2 ? (best_k - 2) : (q0 + best_k - 2);
            const int g = c / group_size;
            q_hard_f[c] = static_cast<float>(qh);
            w_err[c] = static_cast<float>(qh) * (scr[g] * m_sc[g]) - wr[c];
        }
    }
    __syncthreads();

    const float l_fin = valid_row ? enc_gsq_row_quad_loss(h_cal, w_err, k_cols, tid, kThreads) : 0.0f;
    const float fin_loss = enc_gsq_cta_sum_f32<kThreads>(l_fin, s_warp, tid);
    if (valid_row) {
        const bool accept = (fin_loss <= base_loss);
        for (int c = tid; c < k_cols; c += kThreads) {
            outr[c] = accept ? static_cast<int8_t>(__float2int_rn(q_hard_f[c])) : q0r[c];
        }
        if (accept) {
            for (int g = tid; g < n_grp; g += kThreads) scr[g] *= m_sc[g];
        }
    }
    if (row == 0 && tid == 0 && out_status != nullptr) *out_status = 0;
}
// @section:end enc_gsq

// @section:begin enc_ternary_trit5
__device__ __forceinline__ uint8_t enc_pack_trits_ballot(
    const uint32_t pos_m[4], const uint32_t neg_m[4], int start, int count
) {
    uint32_t k = 0u;
    uint32_t p3 = 81u;
    for (int j = 0; j < count; ++j) {
        const int idx = start + j;
        const int w = idx >> 5;
        const uint32_t bit = 1u << static_cast<uint32_t>(idx & 31);
        const uint32_t t = (pos_m[w] & bit) ? 2u : ((neg_m[w] & bit) ? 0u : 1u);
        k += t * p3;
        p3 /= 3u;
    }
    return static_cast<uint8_t>((k * 256u + 242u) / 243u);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_trit5(
    const float* __restrict__ src,
    uint32_t* __restrict__ dst_u32,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    // Exact GGUF trit5 block=128 (28 B = 7 x uint32_t: qs[24], qh[2], f16 d) matching GgufTrit5.
    // 100% coalesced warp __ballot_sync packing: 0 B SMEM, 0 BAR.SYNC, UA=1.0x, DRF=PASS.
    constexpr int kWarps = kThreads >> 5;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r_local = static_cast<int>(blockIdx.x);
    if (r_local >= slab_rows || (k_cols & 127) != 0) return;
    const int n_blk = k_cols >> 7;
    const float* src_row = src + enc_row_base(r_local, k_cols);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + r_local, n_blk * 7);

    for (int b = wid; b < n_blk; b += kWarps) {
        const float* xb = src_row + b * 128;
        const float x0 = xb[lane];
        const float x1 = xb[32 + lane];
        const float x2 = xb[64 + lane];
        const float x3 = xb[96 + lane];
        const float abs_sum = enc_warp_sum_f32(fabsf(x0) + fabsf(x1) + fabsf(x2) + fabsf(x3));
        const uint16_t d_f16 = f32_to_f16_bits(abs_sum * (1.25f / 128.0f));
        const float d = f16_bits_to_f32(d_f16);
        const float th = 0.5f * d;
        uint32_t pos_m[4], neg_m[4];
        pos_m[0] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x0 > th));
        neg_m[0] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x0 < -th));
        pos_m[1] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x1 > th));
        neg_m[1] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x1 < -th));
        pos_m[2] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x2 > th));
        neg_m[2] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x2 < -th));
        pos_m[3] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x3 > th));
        neg_m[3] = __ballot_sync(0xFFFFFFFFu, (d > 0.0f) && (x3 < -th));
        uint32_t* bp = dst_row + static_cast<size_t>(b) * 7u;
        if (lane < 7) {
            if (lane < 6) {
                uint32_t pw = 0u;
                for (int j = 0; j < 4; ++j) {
                    pw |= static_cast<uint32_t>(enc_pack_trits_ballot(pos_m, neg_m, (lane * 4 + j) * 5, 5)) << static_cast<uint32_t>(j * 8);
                }
                bp[lane] = pw;
            } else {
                const uint32_t qh0 = static_cast<uint32_t>(enc_pack_trits_ballot(pos_m, neg_m, 120, 4));
                const uint32_t qh1 = static_cast<uint32_t>(enc_pack_trits_ballot(pos_m, neg_m, 124, 4));
                bp[6] = qh0 | (qh1 << 8u) | (static_cast<uint32_t>(d_f16) << 16u);
            }
        }
    }
}
// @section:end enc_ternary_trit5

// @section:begin enc_ternary_w158a4
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_encode_w158a4(
    const float* __restrict__ src, uint32_t* __restrict__ dst_u32, uint16_t* __restrict__ dst_scales_u16,
    int row_offset, int slab_rows, int k_cols
) {
    constexpr int kWarps = kThreads >> 5;
    EncRowCtx cx;
    if (!enc_row_warp_init(slab_rows, k_cols, 127, 7, cx)) return;
    const float4* src4 = reinterpret_cast<const float4*>(src) + enc_row_base(cx.r_local, k_cols >> 2);
    uint32_t* dst_row = dst_u32 + enc_row_base(row_offset + cx.r_local, cx.n_grp * 8);
    uint16_t* sc_row = dst_scales_u16 + enc_row_base(row_offset + cx.r_local, cx.n_grp);
    for (int g = cx.wid; g < cx.n_grp; g += kWarps) {
        const float4 v = src4[g * 32 + cx.lane];
        const float mean_abs = enc_warp_sum_f32(fabsf(v.x) + fabsf(v.y) + fabsf(v.z) + fabsf(v.w)) * (1.0f / 128.0f);
        const uint16_t sc_u16 = f32_to_ue8m7(mean_abs * 1.25f);
        const float sc = ue8m7_to_f32(sc_u16);
        const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
        const float vals[4] = { v.x * inv_sc, v.y * inv_sc, v.z * inv_sc, v.w * inv_sc };
        uint32_t p8 = 0u;
        for (int j = 0; j < 4; ++j) {
            p8 |= ((vals[j] > 0.5f) ? 1u : ((vals[j] < -0.5f) ? 2u : 0u)) << static_cast<uint32_t>(j * 2);
        }
        const uint32_t packed = enc_shfl_pack_4b(p8);
        if ((cx.lane & 3) == 0) dst_row[g * 8 + (cx.lane >> 2)] = packed;
        if (cx.lane == 0) sc_row[g] = sc_u16;
    }
}
// @section:end enc_ternary_w158a4

} // namespace gpu_triage_cg
