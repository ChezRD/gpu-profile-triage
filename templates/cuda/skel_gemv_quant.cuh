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
