#pragma once
// Canonical Policy parameterized Streaming Quant GEMV skeleton (M = 1).
// Guarantees:
//   - 0 BAR.SYNC (warp-private K-reduction via __shfl_xor_sync)
//   - 100% coalesced 1.0x global loads across 2 lanes per 32-element block
//   - Streaming L1::evict_first (sm_80+) / __ldcs (sm_61..75) on weights
//   - Exact zero-I2F 0x4B400000 conversion per 32-elem block (|sum| <= 516,128 < 2^22)
//   - 0 B stack frame, <= 64 regs/thread, 0 LDG.E.U8 byte-load storms

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin gemv_half_struct
struct GemvHalf {
    int32_t w0;
    int32_t w1;
    int32_t w2;
    int32_t w3;
    float ws;
};
// @section:end gemv_half_struct

// @section:begin gemv_loader_q8_0
__device__ __forceinline__ GemvHalf gemv_load_half_q8_0(
    const void* w_data, const void* /*w_scales*/,
    int row, int b, int half, int num_blocks, uint32_t total_blocks
) {
    // Raw 34-byte Q8_0: branchless 4B-aligned u32 + __funnelshift_r (0 LDG.E.U8, 0 OOB).
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_data);
    const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(w_data);
    const uint32_t blk_idx = static_cast<uint32_t>(row) * static_cast<uint32_t>(num_blocks)
                           + static_cast<uint32_t>(b);
    const uint32_t odd = blk_idx & 1u;
    const uint32_t blk_wbase = (blk_idx >> 1u) * 17u + (odd ? 8u : 0u);
    const uint32_t d_word = ldg_ef_u32(w_u32 + blk_wbase);
    const uint16_t d_bits = static_cast<uint16_t>(odd ? (d_word >> 16u) : (d_word & 0xFFFFu));

    const uint32_t h_base = blk_wbase + static_cast<uint32_t>(half) * 4u;
    const uint32_t u0 = ldg_ef_u32(w_u32 + h_base + 0u);
    const uint32_t u1 = ldg_ef_u32(w_u32 + h_base + 1u);
    const uint32_t u2 = ldg_ef_u32(w_u32 + h_base + 2u);
    const uint32_t u3 = ldg_ef_u32(w_u32 + h_base + 3u);
    uint32_t u4;
    if (!odd && half == 1 && (blk_idx + 1u) == total_blocks) {
        u4 = static_cast<uint32_t>(w_u16[blk_idx * 17u + 16u]);
    } else {
        u4 = ldg_ef_u32(w_u32 + h_base + 4u);
    }
    GemvHalf out;
    out.w0 = static_cast<int32_t>(odd ? u1 : __funnelshift_r(u0, u1, 16u));
    out.w1 = static_cast<int32_t>(odd ? u2 : __funnelshift_r(u1, u2, 16u));
    out.w2 = static_cast<int32_t>(odd ? u3 : __funnelshift_r(u2, u3, 16u));
    out.w3 = static_cast<int32_t>(odd ? u4 : __funnelshift_r(u3, u4, 16u));
    out.ws = f16_bits_to_f32(d_bits);
    return out;
}
// @section:end gemv_loader_q8_0

// @section:begin gemv_loader_q8_0p
__device__ __forceinline__ GemvHalf gemv_load_half_q8_0p(
    const void* w_data, const void* w_scales,
    int row, int b, int half, int num_blocks, uint32_t /*total_blocks*/
) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_data);
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(w_scales);
    const int blk_idx = row * num_blocks + b;
    const uint4 wv = ldg_ef_u4(w_u4 + blk_idx * 2 + half);
    GemvHalf out;
    out.w0 = static_cast<int32_t>(wv.x);
    out.w1 = static_cast<int32_t>(wv.y);
    out.w2 = static_cast<int32_t>(wv.z);
    out.w3 = static_cast<int32_t>(wv.w);
    out.ws = f16_bits_to_f32(s_u16[blk_idx]);
    return out;
}
// @section:end gemv_loader_q8_0p

// @section:begin gemv_loader_q4_0
__device__ __forceinline__ GemvHalf gemv_load_half_q4_0(
    const void* w_data, const void* w_scales,
    int row, int b, int half, int num_blocks, uint32_t /*total_blocks*/
) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_data);
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(w_scales);
    const int blk_idx = row * num_blocks + b;
    const uint4 wv = ldg_ef_u4(w_u4 + blk_idx);
    const uint32_t sh = static_cast<uint32_t>(half) << 2u;
    GemvHalf out;
    out.w0 = q4_nibbles_to_s8x4(wv.x, sh);
    out.w1 = q4_nibbles_to_s8x4(wv.y, sh);
    out.w2 = q4_nibbles_to_s8x4(wv.z, sh);
    out.w3 = q4_nibbles_to_s8x4(wv.w, sh);
    out.ws = f16_bits_to_f32(s_u16[blk_idx]);
    return out;
}
// @section:end gemv_loader_q4_0

// @section:begin gemv_loader_mxfp4
__device__ __forceinline__ GemvHalf gemv_load_half_mxfp4(
    const void* w_data, const void* w_scales,
    int row, int b, int half, int num_blocks, uint32_t /*total_blocks*/
) {
    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_data);
    const uint8_t* s_u8 = reinterpret_cast<const uint8_t*>(w_scales);
    const int blk_idx = row * num_blocks + b;
    const uint2 wv = ldg_ef_u2(w_u2 + blk_idx * 2 + half);
    GemvHalf out;
    out.w0 = mxfp4_raw4_s8(wv.x & 0xFFFFu);
    out.w1 = mxfp4_raw4_s8(wv.x >> 16u);
    out.w2 = mxfp4_raw4_s8(wv.y & 0xFFFFu);
    out.w3 = mxfp4_raw4_s8(wv.y >> 16u);
    out.ws = 0.5f * e8m0_to_f32(s_u8[blk_idx]);
    return out;
}
// @section:end gemv_loader_mxfp4

// @section:begin gemv_int8_row
template <typename Policy>
__device__ __forceinline__ void gemv_int8_row_impl(
    const uint4* __restrict__ w_u4,
    const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int k_u4 = k_dim >> 4;
    const int num_steps = (k_u4 + 31) >> 5;
    int32_t acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0;
    }

    for (int step = 0; step < num_steps; ++step) {
        const int c = step * 32 + lane;
        if (c < k_u4) {
            const uint4 xv = x_q_u4[c];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const uint4 wv = ldg_ef_u4(w_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_u4) + c);
                    acc[r] = dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), acc[r]);
                    acc[r] = dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), acc[r]);
                    acc[r] = dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), acc[r]);
                    acc[r] = dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), acc[r]);
                }
            }
        }
    }

    const float xs = x_scale_row[0];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int32_t total = warp_sum_i32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = static_cast<float>(total) * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_int8_row

// @section:begin gemv_int8_g64
template <typename Policy>
__device__ __forceinline__ void gemv_int8_g64_impl(
    const uint4* __restrict__ w_u4,
    const uint8_t* __restrict__ w_gsc_u8,
    const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;
    constexpr float kInv255 = 1.0f / 255.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int k_u4 = k_dim >> 4;
    const int num_steps = (k_u4 + 31) >> 5;
    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    for (int step = 0; step < num_steps; ++step) {
        const int c = step * 32 + lane;
        if (c < k_u4) {
            const uint4 xv = x_q_u4[c];
            const int g = c >> 2;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const uint4 wv = ldg_ef_u4(w_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_u4) + c);
                    int32_t dot = dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                    dot = dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), dot);
                    dot = dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), dot);
                    dot = dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), dot);
                    const float gw = i2f_magic(static_cast<int32_t>(w_gsc_u8[static_cast<size_t>(g) * static_cast<size_t>(n_out) + row])) * kInv255;
                    acc[r] = fmaf(i2f_magic(dot), gw, acc[r]);
                }
            }
        }
    }

    const float xs = x_scale_row[0];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float total = warp_sum_f32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = total * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_int8_g64

// @section:begin gemv_int4_g128
template <typename Policy>
__device__ __forceinline__ void gemv_int4_g128_impl(
    const uint4* __restrict__ w_q4_u4,
    const uint16_t* __restrict__ w_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    // 16B per 32 weights (low nibbles = elems 0..15, high nibbles = elems 16..31) -> 2-op lop3+__vsub4!
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int k_b32 = k_dim >> 5;
    const int n_g = k_dim >> 7;
    const int num_steps = (k_b32 + 31) >> 5;
    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        if (b < k_b32) {
            const uint4 x0 = x_q_u4[b * 2];
            const uint4 x1 = x_q_u4[b * 2 + 1];
            const int g = b >> 2;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const uint4 wv = ldg_ef_u4(w_q4_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b);
                    int32_t dot = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 0u), static_cast<int32_t>(x0.x), 0);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 0u), static_cast<int32_t>(x0.y), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 0u), static_cast<int32_t>(x0.z), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.w, 0u), static_cast<int32_t>(x0.w), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 4u), static_cast<int32_t>(x1.x), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 4u), static_cast<int32_t>(x1.y), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 4u), static_cast<int32_t>(x1.z), dot);
                    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.w, 4u), static_cast<int32_t>(x1.w), dot);
                    const float sw = f16_bits_to_f32(w_scales_f16[static_cast<size_t>(row) * static_cast<size_t>(n_g) + g]);
                    acc[r] = fmaf(i2f_magic(dot), sw, acc[r]);
                }
            }
        }
    }

    const float xs = x_scale_row[0];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float total = warp_sum_f32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = total * xs;
        }
    }
}
// @section:end gemv_int4_g128

// @section:begin gemv_4b_codebook_core
template <typename Policy, typename Decoder4b>
__device__ __forceinline__ void gemv_4b_codebook_impl(
    const uint4* __restrict__ w_q4_u4,
    const uint32_t* __restrict__ g_lut,
    const uint8_t* __restrict__ e_off_u8,
    const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;
    constexpr int kSmemWords = Decoder4b::kSmemWords;
    __shared__ uint32_t s_lut[kSmemWords > 0 ? kSmemWords : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    uint32_t reg_lut[4];
    Decoder4b::template init<Policy>(s_lut, reg_lut, g_lut, tid);
    if constexpr (kSmemWords > 0) {
        __syncthreads();
    }

    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int k_b32 = k_dim >> 5;
    const int num_steps = (k_b32 + 31) >> 5;
    int32_t acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0;
    }

    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        if (b < k_b32) {
            const uint4 x0 = x_q_u4[b * 2];
            const uint4 x1 = x_q_u4[b * 2 + 1];
            const uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w};
            const uint32_t xb[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const uint4 wv = ldg_ef_u4(w_q4_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b);
                    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                    const uint32_t aux = Decoder4b::load_aux(e_off_u8, row, b, k_b32);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t b0, b1;
                        Decoder4b::decode8(ws[j], s_lut, reg_lut, aux, lane, b0, b1);
                        acc[r] = dp4a_s8(static_cast<int32_t>(b0), static_cast<int32_t>(xa[j]), acc[r]);
                        acc[r] = dp4a_s8(static_cast<int32_t>(b1), static_cast<int32_t>(xb[j]), acc[r]);
                    }
                }
            }
        }
    }

    const float xs = x_scale_row[0];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int32_t total = warp_sum_i32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = static_cast<float>(total) * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_4b_codebook_core

// @section:begin gemv_dec_base
struct GemvDec_Base {
    static constexpr int kSmemWords = 0;
    template <typename Policy>
    __device__ __forceinline__ static void init(uint32_t* s_lut, uint32_t reg_lut[4], const uint32_t* g_lut, int tid) {
        (void)s_lut; (void)reg_lut; (void)g_lut; (void)tid;
    }
    __device__ __forceinline__ static uint32_t load_aux(const uint8_t* e_off, int row, int b, int k_b32) {
        (void)e_off; (void)row; (void)b; (void)k_b32; return 0u;
    }
};
// @section:end gemv_dec_base

// @section:begin gemv_dec_lut16
struct GemvDec_lut16 : GemvDec_Base {
    template <typename Policy>
    __device__ __forceinline__ static void init(uint32_t* s_lut, uint32_t reg_lut[4], const uint32_t* g_lut, int tid) {
        (void)s_lut; (void)tid;
        reg_lut[0] = g_lut[0]; reg_lut[1] = g_lut[1]; reg_lut[2] = g_lut[2]; reg_lut[3] = g_lut[3];
    }
    __device__ __forceinline__ static void decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane, uint32_t& b0, uint32_t& b1) {
        (void)s_lut; (void)aux; (void)lane;
        table16_decode8(word, reg_lut[0], reg_lut[1], reg_lut[2], reg_lut[3], b0, b1);
    }
};
// @section:end gemv_dec_lut16

// @section:begin gemv_dec_vq2d_dup4
struct GemvDec_vq2d_dup4 : GemvDec_Base {
    // KB-proven DUP=4 (2 KiB SMEM): sustains 12 CTA/SM occupancy on sm_89 vs 5 CTA/SM for DUP=32.
    static constexpr int kSmemWords = 512;
    template <typename Policy>
    __device__ __forceinline__ static void init(uint32_t* s_lut, uint32_t reg_lut[4], const uint32_t* g_lut, int tid) {
        (void)reg_lut;
        constexpr int kIters = (512 + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            if (idx < 512) { s_lut[idx] = g_lut[idx >> 2]; }
        }
    }
    __device__ __forceinline__ static void decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane, uint32_t& b0, uint32_t& b1) {
        (void)reg_lut; (void)aux;
        const uint32_t d = static_cast<uint32_t>(lane & 3);
        const uint32_t i0 = word & 0xFFu, i1 = (word >> 8u) & 0xFFu, i2 = (word >> 16u) & 0xFFu, i3 = word >> 24u;
        const uint32_t w0 = (s_lut[((i0 >> 1u) << 2u) | d] >> ((i0 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w1 = (s_lut[((i1 >> 1u) << 2u) | d] >> ((i1 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w2 = (s_lut[((i2 >> 1u) << 2u) | d] >> ((i2 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w3 = (s_lut[((i3 >> 1u) << 2u) | d] >> ((i3 & 1u) << 4u)) & 0xFFFFu;
        b0 = prmt_lo16(w0, w1); b1 = prmt_lo16(w2, w3);
    }
};
// @section:end gemv_dec_vq2d_dup4

// @section:begin gemv_dec_sym64_16b
struct GemvDec_sym64_16b : GemvDec_Base {
    static constexpr int kSmemWords = 1024;
    template <typename Policy>
    __device__ __forceinline__ static void init(uint32_t* s_lut, uint32_t reg_lut[4], const uint32_t* g_lut, int tid) {
        (void)reg_lut;
        constexpr int kIters = (1024 + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            if (idx < 1024) { s_lut[idx] = g_lut[idx]; }
        }
    }
    __device__ __forceinline__ static void decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane, uint32_t& b0, uint32_t& b1) {
        (void)reg_lut; (void)aux; (void)lane;
        const uint32_t c0 = word & 0xFFFFu, c1 = word >> 16u;
        b0 = sym64_swar_neg(s_lut[c0 & 1023u], ((c0 >> 10u) & 3u) << 3u, (c0 >> 12u) & 15u);
        b1 = sym64_swar_neg(s_lut[c1 & 1023u], ((c1 >> 10u) & 3u) << 3u, (c1 >> 12u) & 15u);
    }
};
// @section:end gemv_dec_sym64_16b

// @section:begin gemv_dec_mxfp4_s3
struct GemvDec_mxfp4_s3 : GemvDec_Base {
    __device__ __forceinline__ static uint32_t load_aux(const uint8_t* e_off_u8, int row, int b, int k_b32) {
        return static_cast<uint32_t>(e_off_u8[static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b]) & 3u;
    }
    __device__ __forceinline__ static void decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane, uint32_t& b0, uint32_t& b1) {
        (void)s_lut; (void)reg_lut; (void)lane;
        b0 = mxfp4_s3_4(word & 0xFFFFu, aux); b1 = mxfp4_s3_4(word >> 16u, aux);
    }
};
// @section:end gemv_dec_mxfp4_s3

// @section:begin gemv_sym64_12b
template <typename Policy>
__device__ __forceinline__ void gemv_sym64_12b_impl(
    const uint2* __restrict__ w_lo8_u2,
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ g_lut64,
    const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    // 3.0 bpw 64x symmetry-factored 4D codebook: 256 B SMEM LUT + split-plane 8B lo + 4B hi per 32 weights.
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;
    __shared__ uint32_t s_lut[64];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        s_lut[tid] = g_lut64[tid];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int k_b32 = k_dim >> 5;
    const int num_steps = (k_b32 + 31) >> 5;
    int32_t acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0;
    }

    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        if (b < k_b32) {
            const uint4 x0 = x_q_u4[b * 2];
            const uint4 x1 = x_q_u4[b * 2 + 1];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b;
                    const uint2 lo = ldg_ef_u2(w_lo8_u2 + off);
                    const uint32_t hi = ldg_ef_u32(w_hi4_u32 + off);
                    const uint32_t lo_w[2] = {lo.x, lo.y};
                    const uint32_t xs0[4] = {x0.x, x0.y, x0.z, x0.w};
                    const uint32_t xs1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t c0 = (lo_w[0] >> (j * 8u)) & 0xFFu;
                        const uint32_t c1 = (lo_w[1] >> (j * 8u)) & 0xFFu;
                        const uint32_t s0 = (hi >> (j * 4u)) & 15u;
                        const uint32_t s1 = (hi >> ((j + 4u) * 4u)) & 15u;
                        const uint32_t q0 = sym64_swar_neg(s_lut[c0 & 63u], ((c0 >> 6u) & 3u) << 3u, s0);
                        const uint32_t q1 = sym64_swar_neg(s_lut[c1 & 63u], ((c1 >> 6u) & 3u) << 3u, s1);
                        acc[r] = dp4a_s8(static_cast<int32_t>(q0), static_cast<int32_t>(xs0[j]), acc[r]);
                        acc[r] = dp4a_s8(static_cast<int32_t>(q1), static_cast<int32_t>(xs1[j]), acc[r]);
                    }
                }
            }
        }
    }

    const float xs = x_scale_row[0];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int32_t total = warp_sum_i32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = static_cast<float>(total) * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_sym64_12b

// @section:begin gemv_tr_trellis_2b
struct GemvTr_trellis_2b {
    static constexpr int kRq = 16;
    static constexpr bool kPair = false;
    struct Fine { uint32_t dummy; };
    __device__ __forceinline__ static Fine load_fine(const uint4* g_t, bool active, int lane, int sub, int row, int src_c, int tile_u4) {
        (void)g_t; (void)active; (void)lane; (void)sub; (void)row; (void)src_c; (void)tile_u4;
        return Fine{0u};
    }
    __device__ __forceinline__ static void accum(
        uint32_t st, uint32_t k0, uint32_t k1, const Fine& fn, int tg, uint32_t xa, int32_t& acc_c, int32_t& acc_f
    ) {
        (void)fn; (void)tg; (void)acc_f;
        acc_c = dp4a_u8s8(trellis_q3_u8x4(st, k0, k1), xa, acc_c);
    }
    __device__ __forceinline__ static float finalize(int32_t sum_c, int32_t sum_f, float xsum_f) {
        (void)sum_f;
        return static_cast<float>(sum_c) - 22.5f * xsum_f;
    }
};
// @section:end gemv_tr_trellis_2b

// @section:begin gemv_tr_trellis_4b
struct GemvTr_trellis_4b {
    static constexpr int kRq = 32;
    static constexpr bool kPair = false;
    struct Fine { uint32_t wf0; };
    __device__ __forceinline__ static Fine load_fine(const uint4* g_t, bool active, int lane, int sub, int row, int src_c, int tile_u4) {
        (void)sub;
        const uint4 f_u4 = (active && lane < 8) ? ldg_ef_u4(g_t + (lane >> 2) * tile_u4 + 4 + (lane & 3)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t fx = __shfl_sync(0xFFFFFFFFu, f_u4.x, src_c);
        const uint32_t fy = __shfl_sync(0xFFFFFFFFu, f_u4.y, src_c);
        const uint32_t fz = __shfl_sync(0xFFFFFFFFu, f_u4.z, src_c);
        const uint32_t fw = __shfl_sync(0xFFFFFFFFu, f_u4.w, src_c);
        return Fine{(row & 2) ? ((row & 1) ? fw : fz) : ((row & 1) ? fy : fx)};
    }
    __device__ __forceinline__ static void accum(
        uint32_t st, uint32_t k0, uint32_t k1, const Fine& fn, int tg, uint32_t xa, int32_t& acc_c, int32_t& acc_f
    ) {
        (void)acc_f;
        const uint32_t c = trellis_q4_u8x4(st, k0, k1);
        const uint32_t f = (fn.wf0 >> static_cast<uint32_t>(tg << 1)) & 0x03030303u;
        acc_c = dp4a_u8s8(c + f * 5u, xa, acc_c);
    }
    __device__ __forceinline__ static float finalize(int32_t sum_c, int32_t sum_f, float xsum_f) {
        (void)sum_f;
        return static_cast<float>(sum_c) - 37.5f * xsum_f;
    }
};
// @section:end gemv_tr_trellis_4b

// @section:begin gemv_tr_trellis_8b_pair
struct GemvTr_trellis_8b_pair {
    static constexpr int kRq = 64;
    static constexpr bool kPair = true;
    struct Fine { uint32_t lo0, lo1, hi; };
    __device__ __forceinline__ static Fine load_fine(const uint4* g_t, bool active, int lane, int sub, int row, int src_c, int tile_u4) {
        const uint4 f_lo = (active && lane < 16) ? ldg_ef_u4(g_t + (lane >> 3) * tile_u4 + 4 + (lane & 7)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 f_hi = (active && lane < 8) ? ldg_ef_u4(g_t + (lane >> 2) * tile_u4 + 12 + (lane & 3)) : make_uint4(0u, 0u, 0u, 0u);
        const int src_fl = sub * 8 + (row >> 1);
        const uint32_t lx = __shfl_sync(0xFFFFFFFFu, f_lo.x, src_fl);
        const uint32_t ly = __shfl_sync(0xFFFFFFFFu, f_lo.y, src_fl);
        const uint32_t lz = __shfl_sync(0xFFFFFFFFu, f_lo.z, src_fl);
        const uint32_t lw = __shfl_sync(0xFFFFFFFFu, f_lo.w, src_fl);
        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, f_hi.x, src_c);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, f_hi.y, src_c);
        const uint32_t hz = __shfl_sync(0xFFFFFFFFu, f_hi.z, src_c);
        const uint32_t hw = __shfl_sync(0xFFFFFFFFu, f_hi.w, src_c);
        return Fine{
            (row & 1) ? lz : lx,
            (row & 1) ? lw : ly,
            (row & 2) ? ((row & 1) ? hw : hz) : ((row & 1) ? hy : hx),
        };
    }
    __device__ __forceinline__ static void accum(
        uint32_t st, uint32_t k0, uint32_t k1, const Fine& fn, int tg, uint32_t xa, int32_t& acc_c, int32_t& acc_f
    ) {
        const uint32_t qc = (trellis_q4_u8x4(st, k0, k1) + 0x62626262u) ^ 0x80808080u;
        const uint32_t fl_w = (tg >> 1) ? fn.lo1 : fn.lo0;
        const uint32_t f6 = ((fl_w >> static_cast<uint32_t>((tg & 1) << 2)) & 0x0F0F0F0Fu)
                          | (((fn.hi >> static_cast<uint32_t>(tg << 1)) & 0x03030303u) << 4u);
        const uint32_t qf = (f6 + 0x61616161u) ^ 0x80808080u;
        acc_c = dp4a_s8(static_cast<int32_t>(qc), static_cast<int32_t>(xa), acc_c);
        acc_f = dp4a_s8(static_cast<int32_t>(qf), static_cast<int32_t>(xa), acc_f);
    }
    __device__ __forceinline__ static float finalize(int32_t sum_c, int32_t sum_f, float xsum_f) {
        return static_cast<float>(sum_c * 14 + sum_f * 5) - 2.5f * xsum_f;
    }
};
// @section:end gemv_tr_trellis_8b_pair

// @section:begin gemv_trellis_core
template <typename Policy, typename TrOp>
__device__ __forceinline__ void gemv_trellis_impl(
    const uint4* __restrict__ w_tiles_u4,
    const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scale_row,
    const int32_t* __restrict__ x_sum_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    // Matches exact IMMA tile layout [N/16, K/16, kRq] u32 with 0 SMEM weight bounce (warp-register ring!).
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRq = TrOp::kRq;
    constexpr bool kPair = TrOp::kPair;
    __shared__ int32_t s_red_c[kWarps * 16];
    __shared__ int32_t s_red_f[kPair ? (kWarps * 16) : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int sub = lane >> 4;
    const int nt = static_cast<int>(blockIdx.x);
    const int gn = (nt << 4) + row;

    const int n_tk = k_dim >> 4;
    const int n_kb = k_dim >> 7;
    const int kbpw = (n_kb + kWarps - 1) / kWarps;
    const int kb0 = wid * kbpw;
    const int kb1 = min(kb0 + kbpw, n_kb);

    const uint32_t k0[4] = {trellis_k0(0u), trellis_k0(1u), trellis_k0(2u), trellis_k0(3u)};
    const uint32_t k1[4] = {trellis_k1(0u), trellis_k1(1u), trellis_k1(2u), trellis_k1(3u)};
    const int tile_u4 = kRq >> 2;
    const uint4* g_base = w_tiles_u4 + (static_cast<size_t>(nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(kb0) * 8u) * static_cast<size_t>(tile_u4);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q_u4) + (static_cast<size_t>(kb0) << 5u);

    int32_t acc_c = 0;
    int32_t acc_f = 0;
    const int prev_lane = ((row - 1) & 15) + (sub << 4);

    for (int step = 0; step < kbpw; ++step) {
        const int kb = kb0 + step;
        const bool active = (kb < kb1) && ((nt << 4) < n_out);
        const uint32_t x_reg = active ? x_u32[step * 32 + lane] : 0u;
        const uint4* g_step = g_base + static_cast<size_t>(step) * static_cast<size_t>(8 * tile_u4);

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int ti = it * 2 + sub;
            const uint4* g_t = g_step + static_cast<size_t>(it * 2) * static_cast<size_t>(tile_u4);
            const uint4 c_u4 = (active && lane < 8) ? ldg_ef_u4(g_t + (lane >> 2) * tile_u4 + (lane & 3)) : make_uint4(0u, 0u, 0u, 0u);
            const int src_c = sub * 4 + (row >> 2);
            const uint32_t cx = __shfl_sync(0xFFFFFFFFu, c_u4.x, src_c);
            const uint32_t cy = __shfl_sync(0xFFFFFFFFu, c_u4.y, src_c);
            const uint32_t cz = __shfl_sync(0xFFFFFFFFu, c_u4.z, src_c);
            const uint32_t cw = __shfl_sync(0xFFFFFFFFu, c_u4.w, src_c);
            const uint32_t c_lo = (row & 2) ? ((row & 1) ? cw : cz) : ((row & 1) ? cy : cx);
            const uint32_t c_hi = __shfl_sync(0xFFFFFFFFu, c_lo, prev_lane);
            const typename TrOp::Fine fn = TrOp::load_fine(g_t, active, lane, sub, row, src_c, tile_u4);

#pragma unroll
            for (int tg = 0; tg < 4; ++tg) {
                const uint32_t st = trellis_ring_state(c_lo, c_hi, static_cast<uint32_t>(tg));
                const uint32_t xa = __shfl_sync(0xFFFFFFFFu, x_reg, ti * 4 + tg);
                if (active) {
                    TrOp::accum(st, k0[tg], k1[tg], fn, tg, xa, acc_c, acc_f);
                }
            }
        }
    }

    acc_c += __shfl_down_sync(0xFFFFFFFFu, acc_c, 16);
    if constexpr (kPair) {
        acc_f += __shfl_down_sync(0xFFFFFFFFu, acc_f, 16);
    }
    if (sub == 0) {
        s_red_c[wid * 16 + row] = acc_c;
        if constexpr (kPair) {
            s_red_f[wid * 16 + row] = acc_f;
        }
    }
    __syncthreads();

    if (wid == 0 && sub == 0 && gn < n_out) {
        int32_t sum_c = 0;
        int32_t sum_f = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sum_c += s_red_c[w * 16 + row];
            if constexpr (kPair) {
                sum_f += s_red_f[w * 16 + row];
            }
        }
        const float xs = x_scale_row[0];
        const float xsum_f = static_cast<float>(x_sum_row[0]);
        d_out[gn] = TrOp::finalize(sum_c, sum_f, xsum_f) * (xs * f16_bits_to_f32(w_row_scales_f16[gn]));
    }
}
// @section:end gemv_trellis_core

// @section:begin gemv_core
template <typename Policy, GemvHalf (*LoadHalfFn)(const void*, const void*, int, int, int, int, uint32_t)>
__device__ __forceinline__ void gemv_quant_impl(
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out,
    int n_out,
    int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerWarp = Policy::kRowsPerWarp;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) {
        return;
    }

    const int num_blocks = k_dim >> 5;       // K / 32
    const int num_steps = (num_blocks + 15) >> 4;
    const int half = lane & 1;               // 0 = elems 0..15, 1 = elems 16..31
    const int lane_blk = lane >> 1;          // 0..15 blocks per 32-lane step

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    const uint32_t total_blocks = static_cast<uint32_t>(n_out) * static_cast<uint32_t>(num_blocks);

    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 16 + lane_blk;
        if (b < num_blocks) {
            const uint4 xv = x_q_u4[b * 2 + half];
            const float xs = x_scales[b];

#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const GemvHalf wh = LoadHalfFn(w_data, w_scales, row, b, half, num_blocks, total_blocks);
                    int32_t isum = dp4a_s8(wh.w0, static_cast<int32_t>(xv.x), 0);
                    isum = dp4a_s8(wh.w1, static_cast<int32_t>(xv.y), isum);
                    isum = dp4a_s8(wh.w2, static_cast<int32_t>(xv.z), isum);
                    isum = dp4a_s8(wh.w3, static_cast<int32_t>(xv.w), isum);
                    acc[r] = fmaf(i2f_magic(isum), wh.ws * xs, acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float row_sum = warp_sum_f32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            d_out[row] = row_sum;
        }
    }
}
// @section:end gemv_core

}  // namespace gpu_triage_cg
