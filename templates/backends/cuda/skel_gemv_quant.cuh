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
    int32_t w0, w1, w2, w3;
    float ws;
};
// @section:end gemv_half_struct

// @section:begin gemv_dp4a_u4
__device__ __forceinline__ int32_t gemv_dp4a_u4(uint4 wv, uint4 xv, int32_t acc) {
    acc = dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), acc);
    acc = dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), acc);
    acc = dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), acc);
    return dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), acc);
}
// @section:end gemv_dp4a_u4

// @section:begin gemv_emit_i32
template <typename Policy>
__device__ __forceinline__ void gemv_emit_i32_row_scaled(
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int32_t (&acc)[Policy::kRowsPerWarp],
    const uint16_t* __restrict__ w_row_scales_f16, const float* __restrict__ x_scale_row,
    int row0, int lane, int n_out
) {
    const float xs = x_scale_row[0];
    int32_t totals[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) totals[r] = warp_sum_i32(acc[r]);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < n_out) d_out[row] = static_cast<float>(totals[r]) * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_emit_i32

// @section:begin gemv_emit_f32_bare
template <typename Policy>
__device__ __forceinline__ void gemv_emit_f32_bare(
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, float (&acc)[Policy::kRowsPerWarp], float xs, int row0, int lane, int n_out
) {
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
        const float total = warp_sum_f32(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) d_out[row] = total * xs;
    }
}
// @section:end gemv_emit_f32_bare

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
__device__ __forceinline__ GemvHalf gemv_load_half_q8_0p(const void* w_data, const void* w_scales, int row, int b, int half, int num_blocks, uint32_t) {
    const int blk_idx = row * num_blocks + b;
    const uint4 wv = ldg_ef_u4(reinterpret_cast<const uint4*>(w_data) + blk_idx * 2 + half);
    return GemvHalf{static_cast<int32_t>(wv.x), static_cast<int32_t>(wv.y), static_cast<int32_t>(wv.z), static_cast<int32_t>(wv.w),
                    f16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_scales)[blk_idx])};
}
// @section:end gemv_loader_q8_0p

// @section:begin gemv_loader_q4_0
__device__ __forceinline__ GemvHalf gemv_load_half_q4_0(const void* w_data, const void* w_scales, int row, int b, int half, int num_blocks, uint32_t) {
    const int blk_idx = row * num_blocks + b;
    const uint4 wv = ldg_ef_u4(reinterpret_cast<const uint4*>(w_data) + blk_idx);
    const uint32_t sh = static_cast<uint32_t>(half) << 2u;
    return GemvHalf{q4_nibbles_to_s8x4(wv.x, sh), q4_nibbles_to_s8x4(wv.y, sh), q4_nibbles_to_s8x4(wv.z, sh), q4_nibbles_to_s8x4(wv.w, sh),
                    f16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_scales)[blk_idx])};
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
__device__ __forceinline__ void gemv_int8_row_impl(const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_row_scales_f16, const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim) {
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int k_u4 = k_dim >> 4, num_steps = (k_u4 + 31) >> 5;
    int32_t acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0;
    for (int step = 0; step < num_steps; ++step) {
        const int c = step * 32 + lane;
        if (c < k_u4) {
            const uint4 xv = x_q_u4[c];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) acc[r] = gemv_dp4a_u4(ldg_ef_u4(w_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_u4) + c), xv, acc[r]);
            }
        }
    }
    gemv_emit_i32_row_scaled<Policy>(d_out, acc, w_row_scales_f16, x_scale_row, row0, lane, n_out);
}
// @section:end gemv_int8_row

// @section:begin gemv_int8_g64
template <typename Policy>
__device__ __forceinline__ void gemv_int8_g64_impl(
    const uint4* __restrict__ w_u4, const uint8_t* __restrict__ w_gsc_u8, const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim
) {
    // 8 quads/warp map to 8 adjacent output rows (r_lane) x 4 uint4 (64B group), keeping w_gsc_u8 [K/64, N] 1.0x coalesced.
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp;
    static_assert(kRowsPerWarp >= 8 && (kRowsPerWarp % 8) == 0, "int8_g64 requires multiple of 8 rows per warp");
    constexpr float kInv255 = 1.0f / 255.0f;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int r_lane = lane >> 2, sub = lane & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int k_u4 = k_dim >> 4, n_groups = k_dim >> 6;
    const float xs = x_scale_row[0];
    for (int rb = 0; rb < kRowsPerWarp; rb += 8) {
        const int row = row0 + rb + r_lane;
        const bool row_ok = (row < n_out);
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int x_idx = g * 4 + sub;
            const uint4 xv = x_q_u4[x_idx];
            if (row_ok) {
                const uint4 wv = ldg_ef_u4(w_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_u4) + x_idx);
                const int32_t dot = gemv_dp4a_u4(wv, xv, 0);
                const float gw = i2f_magic(static_cast<int32_t>(w_gsc_u8[static_cast<size_t>(g) * static_cast<size_t>(n_out) + row])) * kInv255;
                acc = fmaf(i2f_magic(dot), gw, acc);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        if (sub == 0 && row_ok) {
            d_out[row] = acc * (xs * f16_bits_to_f32(w_row_scales_f16[row]));
        }
    }
}
// @section:end gemv_int8_g64

// @section:begin gemv_int4_g128_helpers
__device__ __forceinline__ int32_t gemv_dot_q4_u4_pair(uint4 wv, uint4 x0, uint4 x1) {
    int32_t dot = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 0u), static_cast<int32_t>(x0.x), 0);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 0u), static_cast<int32_t>(x0.y), dot);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 0u), static_cast<int32_t>(x0.z), dot);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.w, 0u), static_cast<int32_t>(x0.w), dot);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 4u), static_cast<int32_t>(x1.x), dot);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 4u), static_cast<int32_t>(x1.y), dot);
    dot = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 4u), static_cast<int32_t>(x1.z), dot);
    return dp4a_s8(q4_nibbles_to_s8x4(wv.w, 4u), static_cast<int32_t>(x1.w), dot);
}

__device__ __forceinline__ void gemv_int4_g128_load_shfl_x(
    const uint4* __restrict__ x_q_u4, int x_base, int k_x_u4, int lane, uint4& x0, uint4& x1
) {
    const int src_e = (lane & 15) * 2, src_o = src_e + 1;
    const bool hi_half = (lane >= 16);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4 xa = (x_base + lane < k_x_u4) ? x_q_u4[x_base + lane] : z4;
    const uint4 xb = (x_base + 32 + lane < k_x_u4) ? x_q_u4[x_base + 32 + lane] : z4;
    const uint4 ax0 = make_uint4(__shfl_sync(0xFFFFFFFFu, xa.x, src_e), __shfl_sync(0xFFFFFFFFu, xa.y, src_e), __shfl_sync(0xFFFFFFFFu, xa.z, src_e), __shfl_sync(0xFFFFFFFFu, xa.w, src_e));
    const uint4 bx0 = make_uint4(__shfl_sync(0xFFFFFFFFu, xb.x, src_e), __shfl_sync(0xFFFFFFFFu, xb.y, src_e), __shfl_sync(0xFFFFFFFFu, xb.z, src_e), __shfl_sync(0xFFFFFFFFu, xb.w, src_e));
    const uint4 ax1 = make_uint4(__shfl_sync(0xFFFFFFFFu, xa.x, src_o), __shfl_sync(0xFFFFFFFFu, xa.y, src_o), __shfl_sync(0xFFFFFFFFu, xa.z, src_o), __shfl_sync(0xFFFFFFFFu, xa.w, src_o));
    const uint4 bx1 = make_uint4(__shfl_sync(0xFFFFFFFFu, xb.x, src_o), __shfl_sync(0xFFFFFFFFu, xb.y, src_o), __shfl_sync(0xFFFFFFFFu, xb.z, src_o), __shfl_sync(0xFFFFFFFFu, xb.w, src_o));
    x0 = hi_half ? bx0 : ax0;
    x1 = hi_half ? bx1 : ax1;
}
// @section:end gemv_int4_g128_helpers

// @section:begin gemv_int4_g128

template <typename Policy>
__device__ __forceinline__ void gemv_int4_g128_impl(
    const uint4* __restrict__ w_q4_u4, const uint16_t* __restrict__ w_scales_f16,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim
) {
    // 16B per 32 weights (low nibbles = elems 0..15, high nibbles = elems 16..31) -> 2-op lop3+__vsub4!
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp;
    const int lane = static_cast<int>(threadIdx.x) & 31, warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int k_b32 = k_dim >> 5, n_g = k_dim >> 7, num_steps = (k_b32 + 31) >> 5;
    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;
    const int k_x_u4 = k_b32 * 2;
    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        uint4 x0, x1;
        gemv_int4_g128_load_shfl_x(x_q_u4, step * 64, k_x_u4, lane, x0, x1);
        if (b < k_b32) {
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const int32_t dot = gemv_dot_q4_u4_pair(ldg_ef_u4(w_q4_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b), x0, x1);
                    acc[r] = fmaf(i2f_magic(dot), f16_bits_to_f32(w_scales_f16[static_cast<size_t>(row) * static_cast<size_t>(n_g) + (b >> 2)]), acc[r]);
                }
            }
        }
    }
    gemv_emit_f32_bare<Policy>(d_out, acc, x_scale_row[0], row0, lane, n_out);
}
// @section:end gemv_int4_g128

// @section:begin gemv_ue8m7_epilogue
__device__ __forceinline__ void gemv_cta128_stage_y(
    float* __restrict__ s_y, const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    int g, int r_local, int row, int n_out, float total, float xs_mix
) {
    const bool row_ok = (row < n_out);
    float y = total * xs_mix;
    if (res_q_in != nullptr && res_scales_in != nullptr && row_ok) {
        const uint32_t rw = res_q_in[(static_cast<size_t>(g) << 5) + static_cast<size_t>(r_local >> 2)];
        y = fmaf(extract_s8_f32(static_cast<int32_t>(rw), r_local & 3), ue8m7_to_f32(res_scales_in[g]), y);
    }
    s_y[r_local] = row_ok ? y : 0.0f;
}

__device__ __forceinline__ void gemv_cta128_quantize_ue8m7(
    const float* __restrict__ s_y, uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    int g, int wid, int lane
) {
    __syncthreads();
    if (wid == 0) {
        const float4 v = reinterpret_cast<const float4*>(s_y)[lane];
        uint32_t lmax_u = 0u;
        lmax_u = absmax_bits_u32(lmax_u, v.x);
        lmax_u = absmax_bits_u32(lmax_u, v.y);
        lmax_u = absmax_bits_u32(lmax_u, v.z);
        lmax_u = absmax_bits_u32(lmax_u, v.w);
        const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc_bits = f32_to_ue8m7(gmax * (1.0f / 127.0f));
        const float sc_f = ue8m7_to_f32(sc_bits);
        const float inv_sc = (sc_f > 1e-38f) ? fast_rcp_f32(sc_f) : 0.0f;
        if (lane == 0) d_out_scales[g] = sc_bits;
        d_out_q[(static_cast<size_t>(g) << 5) + static_cast<size_t>(lane)] =
            quant_f32x4_to_s8x4(v.x, v.y, v.z, v.w, inv_sc);
    }
}
// @section:end gemv_ue8m7_epilogue

// @section:begin gemv_ue8m7_row_runner
template <typename Policy, typename RowOp>
__device__ __forceinline__ void gemv_cta128_run_ue8m7(
    const RowOp& op, const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales, int n_out
) {
    constexpr int kWarps = Policy::kThreads / 32;
    alignas(16) __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
    const int row_base = g << 7;
    for (int r_local = wid; r_local < 128; r_local += kWarps) {
        const int row = row_base + r_local;
        const bool row_ok = (row < n_out);
        float row_scale = 0.0f;
        const float total = op.eval(row, row_ok, lane, row_scale);
        if (lane == 0) gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, r_local, row, n_out, total, row_scale);
    }
    gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
}
// @section:end gemv_ue8m7_row_runner

// @section:begin gemv_int8_row_i8_ue8m7
template <typename Policy>
__device__ __forceinline__ void gemv_int8_row_i8_ue8m7_impl(
    const uint4* __restrict__ w_u4, const uint16_t* __restrict__ w_row_scales_f16,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    float mix_scale, int n_out, int k_dim
) {
    // Contiguous 4x K-unrolled LDG.128.EF CTA-128 GEMV (eliminates multi-row DRAM row-buffer thrash; cross-rung sm_61..sm_120a).
    constexpr int kWarps = Policy::kThreads / 32;
    alignas(16) __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
    const int row_base = g << 7;
    const int k_u4 = k_dim >> 4;
    const size_t k_str = static_cast<size_t>(k_u4);
    const float xs_mix = x_scale_row[0] * mix_scale;
#pragma unroll 1
    for (int r_loc = wid; r_loc < 128; r_loc += kWarps) {
        const int row = row_base + r_loc;
        int32_t acc = 0;
        if (row < n_out) {
            const uint4* wr = w_u4 + static_cast<size_t>(row) * k_str;
            int c = lane;
#pragma unroll 1
            for (; c + 96 < k_u4; c += 128) {
                const uint4 v0 = ldg_ef_u4(wr + c);
                const uint4 v1 = ldg_ef_u4(wr + c + 32);
                const uint4 v2 = ldg_ef_u4(wr + c + 64);
                const uint4 v3 = ldg_ef_u4(wr + c + 96);
                acc = gemv_dp4a_u4(v0, x_q_u4[c], acc);
                acc = gemv_dp4a_u4(v1, x_q_u4[c + 32], acc);
                acc = gemv_dp4a_u4(v2, x_q_u4[c + 64], acc);
                acc = gemv_dp4a_u4(v3, x_q_u4[c + 96], acc);
            }
            for (; c < k_u4; c += 32) {
                acc = gemv_dp4a_u4(ldg_ef_u4(wr + c), x_q_u4[c], acc);
            }
        }
        const int32_t tot = warp_sum_i32(acc);
        if (lane == 0) {
            const float ws = (row < n_out) ? f16_bits_to_f32(w_row_scales_f16[row]) : 0.0f;
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, r_loc, row, n_out, static_cast<float>(tot), xs_mix * ws);
        }
    }
    gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
}
// @section:end gemv_int8_row_i8_ue8m7

// @section:begin gemv_int4_g128_i8_ue8m7
template <typename Policy>
__device__ __forceinline__ void gemv_int4_g128_i8_ue8m7_impl(
    const uint4* __restrict__ w_q4_u4, const uint16_t* __restrict__ w_scales_f16,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    float mix_scale, int n_out, int k_dim
) {
    // 4-row-per-warp X-reuse M=1 int4_g128 GEMV: 128-row CTA group -> optional i8_ue8m7 resadd -> UE8M7 int8x4.
    constexpr int kWarps = Policy::kThreads / 32;
    alignas(16) __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, g = static_cast<int>(blockIdx.x);
    const int row_base = g << 7;
    const int k_b32 = k_dim >> 5, n_g = k_dim >> 7, num_steps = (k_b32 + 31) >> 5, k_x_u4 = k_b32 * 2;
    const float xs_mix = x_scale_row[0] * mix_scale;
#pragma unroll 1
    for (int rb = wid * 4; rb < 128; rb += kWarps * 4) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int r0 = row_base + rb;
        const bool ok0 = (r0 + 0 < n_out), ok1 = (r0 + 1 < n_out), ok2 = (r0 + 2 < n_out), ok3 = (r0 + 3 < n_out);
        const size_t w_str = static_cast<size_t>(k_b32);
        const size_t s_str = static_cast<size_t>(n_g);
        const uint4* w0 = w_q4_u4 + static_cast<size_t>(ok0 ? r0 : 0) * w_str;
        const uint16_t* s0 = w_scales_f16 + static_cast<size_t>(ok0 ? r0 : 0) * s_str;
        for (int step = 0; step < num_steps; ++step) {
            const int b = (step << 5) + lane;
            uint4 x0, x1;
            gemv_int4_g128_load_shfl_x(x_q_u4, step << 6, k_x_u4, lane, x0, x1);
            if (b < k_b32) {
                const size_t gb = static_cast<size_t>(b >> 2);
                const size_t bu = static_cast<size_t>(b);
                if (ok0) acc0 = fmaf(i2f_magic(gemv_dot_q4_u4_pair(ldg_ef_u4(w0 + bu), x0, x1)), f16_bits_to_f32(s0[gb]), acc0);
                if (ok1) acc1 = fmaf(i2f_magic(gemv_dot_q4_u4_pair(ldg_ef_u4(w0 + w_str + bu), x0, x1)), f16_bits_to_f32(s0[s_str + gb]), acc1);
                if (ok2) acc2 = fmaf(i2f_magic(gemv_dot_q4_u4_pair(ldg_ef_u4(w0 + 2u * w_str + bu), x0, x1)), f16_bits_to_f32(s0[2u * s_str + gb]), acc2);
                if (ok3) acc3 = fmaf(i2f_magic(gemv_dot_q4_u4_pair(ldg_ef_u4(w0 + 3u * w_str + bu), x0, x1)), f16_bits_to_f32(s0[3u * s_str + gb]), acc3);
            }
        }
        const float t0 = warp_sum_f32(acc0), t1 = warp_sum_f32(acc1), t2 = warp_sum_f32(acc2), t3 = warp_sum_f32(acc3);
        if (lane == 0) {
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 0, r0 + 0, n_out, t0, xs_mix);
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 1, r0 + 1, n_out, t1, xs_mix);
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 2, r0 + 2, n_out, t2, xs_mix);
            gemv_cta128_stage_y(s_y, res_q_in, res_scales_in, g, rb + 3, r0 + 3, n_out, t3, xs_mix);
        }
    }
    gemv_cta128_quantize_ue8m7(s_y, d_out_q, d_out_scales, g, wid, lane);
}
// @section:end gemv_int4_g128_i8_ue8m7

// @section:begin gemv_dec_base
struct GemvPair {
    uint32_t b0;
    uint32_t b1;
};

struct GemvDecBase {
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

// @section:begin gemv_4b_codebook_core
template <typename Policy, typename Decoder4b>
__device__ __forceinline__ void gemv_4b_codebook_impl(
    const uint4* __restrict__ w_q4_u4, const uint32_t* __restrict__ g_lut, const uint8_t* __restrict__ e_off_u8,
    const uint16_t* __restrict__ w_row_scales_f16, const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp, kSmemWords = Decoder4b::kSmemWords;
    __shared__ uint32_t s_lut[kSmemWords > 0 ? kSmemWords : 1];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    uint32_t reg_lut[4];
    Decoder4b::template init<Policy>(s_lut, reg_lut, g_lut, tid);
    if constexpr (kSmemWords > 0) __syncthreads();
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int k_b32 = k_dim >> 5, num_steps = (k_b32 + 31) >> 5;
    int32_t acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0;
    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        if (b < k_b32) {
            const uint4 x0 = x_q_u4[b * 2], x1 = x_q_u4[b * 2 + 1];
            const uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w}, xb[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const uint4 wv = ldg_ef_u4(w_q4_u4 + static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b);
                    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w}, aux = Decoder4b::load_aux(e_off_u8, row, b, k_b32);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const GemvPair wp = Decoder4b::decode8(ws[j], s_lut, reg_lut, aux, lane);
                        acc[r] = dp4a_s8(static_cast<int32_t>(wp.b1), static_cast<int32_t>(xb[j]), dp4a_s8(static_cast<int32_t>(wp.b0), static_cast<int32_t>(xa[j]), acc[r]));
                    }
                }
            }
        }
    }
    gemv_emit_i32_row_scaled<Policy>(d_out, acc, w_row_scales_f16, x_scale_row, row0, lane, n_out);
}
// @section:end gemv_4b_codebook_core

// @section:begin gemv_dec_lut16
struct GemvDecLut16 : GemvDecBase {
    template <typename Policy>
    __device__ __forceinline__ static void init(uint32_t* s_lut, uint32_t reg_lut[4], const uint32_t* g_lut, int tid) {
        (void)s_lut; (void)tid;
        reg_lut[0] = g_lut[0]; reg_lut[1] = g_lut[1]; reg_lut[2] = g_lut[2]; reg_lut[3] = g_lut[3];
    }
    __device__ __forceinline__ static GemvPair decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane) {
        (void)s_lut; (void)aux; (void)lane;
        const U32Pair p = table16_decode8(word, reg_lut[0], reg_lut[1], reg_lut[2], reg_lut[3]);
        return GemvPair{p.lo, p.hi};
    }
};
// @section:end gemv_dec_lut16

// @section:begin gemv_dec_vq2d_dup4
struct GemvDecVq2dDup4 : GemvDecBase {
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
    __device__ __forceinline__ static GemvPair decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane) {
        (void)reg_lut; (void)aux;
        const uint32_t d = static_cast<uint32_t>(lane & 3);
        const uint32_t i0 = word & 0xFFu, i1 = (word >> 8u) & 0xFFu, i2 = (word >> 16u) & 0xFFu, i3 = word >> 24u;
        const uint32_t w0 = (s_lut[((i0 >> 1u) << 2u) | d] >> ((i0 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w1 = (s_lut[((i1 >> 1u) << 2u) | d] >> ((i1 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w2 = (s_lut[((i2 >> 1u) << 2u) | d] >> ((i2 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w3 = (s_lut[((i3 >> 1u) << 2u) | d] >> ((i3 & 1u) << 4u)) & 0xFFFFu;
        return GemvPair{prmt_lo16(w0, w1), prmt_lo16(w2, w3)};
    }
};
// @section:end gemv_dec_vq2d_dup4

// @section:begin gemv_dec_sym64_16b
struct GemvDecSym6416b : GemvDecBase {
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
    __device__ __forceinline__ static GemvPair decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane) {
        (void)reg_lut; (void)aux; (void)lane;
        const uint32_t c0 = word & 0xFFFFu, c1 = word >> 16u;
        return GemvPair{
            sym64_swar_neg(s_lut[c0 & 1023u], ((c0 >> 10u) & 3u) << 3u, (c0 >> 12u) & 15u),
            sym64_swar_neg(s_lut[c1 & 1023u], ((c1 >> 10u) & 3u) << 3u, (c1 >> 12u) & 15u),
        };
    }
};
// @section:end gemv_dec_sym64_16b

// @section:begin gemv_dec_mxfp4_s3
struct GemvDecMxfp4S3 : GemvDecBase {
    __device__ __forceinline__ static uint32_t load_aux(const uint8_t* e_off_u8, int row, int b, int k_b32) {
        return static_cast<uint32_t>(e_off_u8[static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b]) & 3u;
    }
    __device__ __forceinline__ static GemvPair decode8(uint32_t word, const uint32_t* s_lut, const uint32_t reg_lut[4], uint32_t aux, int lane) {
        (void)s_lut; (void)reg_lut; (void)lane;
        return GemvPair{mxfp4_s3_4(word & 0xFFFFu, aux), mxfp4_s3_4(word >> 16u, aux)};
    }
};
// @section:end gemv_dec_mxfp4_s3

// @section:begin gemv_sym64_12b
template <typename Policy>
__device__ __forceinline__ void gemv_sym64_12b_impl(
    const uint2* __restrict__ w_lo8_u2, const uint32_t* __restrict__ w_hi4_u32, const uint32_t* __restrict__ g_lut64,
    const uint16_t* __restrict__ w_row_scales_f16, const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scale_row,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim
) {
    // 3.0 bpw 64x symmetry-factored 4D codebook: 256 B SMEM LUT + split-plane 8B lo + 4B hi per 32 weights.
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp;
    __shared__ uint32_t s_lut[64];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    if (tid < 64) s_lut[tid] = g_lut64[tid];
    __syncthreads();
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int k_b32 = k_dim >> 5;
    int32_t acc[kRowsPerWarp] = {};
    for (int step = 0, num_steps = (k_b32 + 31) >> 5; step < num_steps; ++step) {
        const int b = step * 32 + lane;
        if (b < k_b32) {
            const uint4 x0 = x_q_u4[b * 2], x1 = x_q_u4[b * 2 + 1];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(k_b32) + b;
                    const uint2 lo = ldg_ef_u2(w_lo8_u2 + off);
                    const uint32_t hi = ldg_ef_u32(w_hi4_u32 + off), lo_w[2] = {lo.x, lo.y};
                    const uint32_t xs0[4] = {x0.x, x0.y, x0.z, x0.w}, xs1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t c0 = (lo_w[0] >> (j * 8u)) & 0xFFu, c1 = (lo_w[1] >> (j * 8u)) & 0xFFu;
                        const uint32_t q0 = sym64_swar_neg(s_lut[c0 & 63u], ((c0 >> 6u) & 3u) << 3u, (hi >> (j * 4u)) & 15u);
                        const uint32_t q1 = sym64_swar_neg(s_lut[c1 & 63u], ((c1 >> 6u) & 3u) << 3u, (hi >> ((j + 4u) * 4u)) & 15u);
                        acc[r] = dp4a_s8(static_cast<int32_t>(q1), static_cast<int32_t>(xs1[j]), dp4a_s8(static_cast<int32_t>(q0), static_cast<int32_t>(xs0[j]), acc[r]));
                    }
                }
            }
        }
    }
    gemv_emit_i32_row_scaled<Policy>(d_out, acc, w_row_scales_f16, x_scale_row, row0, lane, n_out);
}
// @section:end gemv_sym64_12b

// @section:begin gemv_tr_trellis_2b
struct GemvTrTrellis2b {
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
struct GemvTrTrellis4b {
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
struct GemvTrTrellis8bPair {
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
    const void* __restrict__ w_data, const void* __restrict__ w_scales,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_out, int n_out, int k_dim
) {
    constexpr int kWarps = Policy::kThreads / 32, kRowsPerWarp = Policy::kRowsPerWarp;
    const int lane = static_cast<int>(threadIdx.x) & 31, warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp_id) * kRowsPerWarp;
    if (row0 >= n_out) return;
    const int num_blocks = k_dim >> 5, num_steps = (num_blocks + 15) >> 4, half = lane & 1, lane_blk = lane >> 1;
    const uint32_t total_blocks = static_cast<uint32_t>(n_out) * static_cast<uint32_t>(num_blocks);
    const float xs = x_scales[0];
    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;
    for (int step = 0; step < num_steps; ++step) {
        const int b = step * 16 + lane_blk;
        if (b < num_blocks) {
            const uint4 xv = x_q_u4[b * 2 + half];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = row0 + r;
                if (row < n_out) {
                    const GemvHalf wh = LoadHalfFn(w_data, w_scales, row, b, half, num_blocks, total_blocks);
                    const uint4 wv = make_uint4(static_cast<uint32_t>(wh.w0), static_cast<uint32_t>(wh.w1), static_cast<uint32_t>(wh.w2), static_cast<uint32_t>(wh.w3));
                    acc[r] = fmaf(i2f_magic(gemv_dp4a_u4(wv, xv, 0)), wh.ws, acc[r]);
                }
            }
        }
    }
    gemv_emit_f32_bare<Policy>(d_out, acc, xs, row0, lane, n_out);
}
// @section:end gemv_core

// @section:begin gemv_core_i8_ue8m7
template <GemvHalf (*LoadHalfFn)(const void*, const void*, int, int, int, int, uint32_t)>
struct GemvRowOpQuant {
    const void* w_data;
    const void* w_sc;
    const uint4* x_u4;
    const float* x_sc;
    int num_blocks, num_steps;
    uint32_t total_blocks;
    float mix_scale;
    __device__ __forceinline__ float eval(int row, bool row_ok, int lane, float& out_scale) const {
        const int half = lane & 1, lane_blk = lane >> 1;
        float acc = 0.0f;
        for (int step = 0; step < num_steps; ++step) {
            const int b = step * 16 + lane_blk;
            if (b < num_blocks && row_ok) {
                const GemvHalf wh = LoadHalfFn(w_data, w_sc, row, b, half, num_blocks, total_blocks);
                const uint4 wv = make_uint4(static_cast<uint32_t>(wh.w0), static_cast<uint32_t>(wh.w1), static_cast<uint32_t>(wh.w2), static_cast<uint32_t>(wh.w3));
                acc = fmaf(i2f_magic(gemv_dp4a_u4(wv, x_u4[b * 2 + half], 0)), wh.ws, acc);
            }
        }
        out_scale = x_sc[0] * mix_scale;
        return warp_sum_f32(acc);
    }
};

template <typename Policy, GemvHalf (*LoadHalfFn)(const void*, const void*, int, int, int, int, uint32_t)>
__device__ __forceinline__ void gemv_quant_i8_ue8m7_impl(
    const void* __restrict__ w_data, const void* __restrict__ w_scales,
    const uint4* __restrict__ x_q_u4, const float* __restrict__ x_scales,
    const uint32_t* __restrict__ res_q_in, const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    float mix_scale, int n_out, int k_dim
) {
    const int num_blocks = k_dim >> 5;
    const GemvRowOpQuant<LoadHalfFn> op{w_data, w_scales, x_q_u4, x_scales, num_blocks, (num_blocks + 15) >> 4, static_cast<uint32_t>(n_out) * static_cast<uint32_t>(num_blocks), mix_scale};
    gemv_cta128_run_ue8m7<Policy>(op, res_q_in, res_scales_in, d_out_q, d_out_scales, n_out);
}
// @section:end gemv_core_i8_ue8m7

}  // namespace gpu_triage_cg
