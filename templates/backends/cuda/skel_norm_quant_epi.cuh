#pragma once
// Canonical Policy + EpiOp parameterized Fused Norm/Activation + Symmetric INT8 Quantization skeleton.
// Guarantees:
//   - Zero FP16/BF16 global or SMEM intermediates (writes packed int8x4 uint32_t + 1D float scale)
//   - Zero scalar F2I on VQ_MUFU (+12582912.0f magic bias + cvt.pack.sat.s8.s32.b32 on sm_80+)
//   - Zero byte-wide SMEM accesses (tiny <=64B float warp-reduction scratch only)
//   - Exact 128-point in-register warp-shuffle FWHT (0 SMEM, 0 extra BAR.SYNC)
//   - CTA-uniform __syncthreads() discipline (zero early returns before barriers)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin epi_accum_sq
__device__ __forceinline__ float epi_accum_sq4(float4 xv, float& sum_sq) {
    sum_sq = fmaf(xv.x, xv.x, sum_sq);
    sum_sq = fmaf(xv.y, xv.y, sum_sq);
    sum_sq = fmaf(xv.z, xv.z, sum_sq);
    sum_sq = fmaf(xv.w, xv.w, sum_sq);
    return sum_sq;
}
// @section:end epi_accum_sq

// @section:begin epi_op_helpers
template <typename EpiOp>
__device__ __forceinline__ float4 epi_eval_vec_from_row(
    const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq
) {
    const float4 xv = active ? x_row[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return EpiOp::eval_val(xv, w_row, idx, lane, active, sum_sq);
}
// @section:end epi_op_helpers

// @section:begin epi_max_reduce
template <int kWarps>
__device__ __forceinline__ float epi_cta_absmax_f32(uint32_t* s_max, uint32_t local_max_u, int wid, int lane) {
    const uint32_t wmax_u = warp_reduce_absmax_nan_u32(local_max_u);
    if (lane == 0) s_max[wid] = wmax_u;
    __syncthreads();
    uint32_t cta_max_u = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) cta_max_u = max(cta_max_u, s_max[w]);
    return __uint_as_float(cta_max_u);
}

// @section:end epi_max_reduce

// @section:begin epi_sum_i32_reduce
template <int kWarps>
__device__ __forceinline__ void epi_cta_sum_i32(int32_t* s_sum, int32_t* y_sum, int row, int32_t local_sum, int tid, int wid, int lane) {
    const int32_t wsum = warp_sum_i32(local_sum);
    if (lane == 0) s_sum[wid] = wsum;
    __syncthreads();
    if (tid == 0) {
        int32_t cta_sum = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) cta_sum += s_sum[w];
        if (y_sum != nullptr) {
            y_sum[row] = cta_sum;
        }
    }
}
// @section:end epi_sum_i32_reduce

// @section:begin epi_absmax_f4
__device__ __forceinline__ uint32_t absmax_f4_u32(uint32_t cur, float4 v) {
    cur = absmax_bits_u32(cur, v.x);
    cur = absmax_bits_u32(cur, v.y);
    cur = absmax_bits_u32(cur, v.z);
    return absmax_bits_u32(cur, v.w);
}
// @section:end epi_absmax_f4

// @section:begin epi_rmsnorm_quant
struct EpiOpRmsnormQuant {
    static constexpr bool kNeedsRms = true;
    static constexpr bool kRowIndexedW = false;
    __device__ __forceinline__ static float reduce_sum(float v) { return warp_sum_f32(v); }
    __device__ __forceinline__ static float4 eval_val(float4 xv, const float4* w_row, int idx, int /*lane*/, bool active, float& sum_sq) {
        if (!active) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 wv = w_row[idx];
        epi_accum_sq4(xv, sum_sq);
        return make_float4(xv.x * wv.x, xv.y * wv.y, xv.z * wv.z, xv.w * wv.w);
    }
    __device__ __forceinline__ static float4 eval_vec(const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq) {
        return epi_eval_vec_from_row<EpiOpRmsnormQuant>(x_row, w_row, idx, lane, active, sum_sq);
    }
};
// @section:end epi_rmsnorm_quant

// @section:begin epi_fp8_fp4_helpers
template <typename InCodec>
__device__ __forceinline__ float4 epi_load_rmsnorm_vec(
    const void* x_in, const uint16_t* x_scales, const float4* gamma,
    int row, int idx, int vec_n, bool active, float& sum_sq
) {
    if (!active) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 xv = InCodec::load_vec(x_in, x_scales, row, idx, vec_n);
    return EpiOpRmsnormQuant::eval_val(xv, gamma, idx, 0, true, sum_sq);
}

template <typename Policy, typename InCodec, typename FpOutOp>
__device__ __forceinline__ void rmsnorm_quant_fp_impl(
    const void* __restrict__ x_in,
    const uint16_t* __restrict__ x_scales,
    const float4* __restrict__ gamma,
    uint32_t* __restrict__ y_q_u32,
    void* __restrict__ y_scale_out,
    int n_rows,
    int d_dim,
    float eps
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2, num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    __shared__ float s_sum[kWarps];
    __shared__ uint32_t s_max[FpOutOp::kRowAbsmax ? kWarps : 1];

    float local_sum = 0.0f;
    uint32_t local_max_u = 0u;
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        const bool active = (i < vec_n);
        const float4 val = epi_load_rmsnorm_vec<InCodec>(x_in, x_scales, gamma, row, i, vec_n, active, local_sum);
        if constexpr (FpOutOp::kRowAbsmax) {
            if (active) local_max_u = absmax_f4_u32(local_max_u, val);
        }
    }
    const float wsum = warp_sum_f32(local_sum);
    if (lane == 0) s_sum[warp_id] = wsum;
    float cta_max = 0.0f;
    if constexpr (FpOutOp::kRowAbsmax) {
        cta_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    } else {
        __syncthreads();
    }
    float cta_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) cta_sum += s_sum[w];
    const float inv_rms = rsqrtf(cta_sum * __fdividef(1.0f, static_cast<float>(d_dim)) + eps);
    const float row_mul = FpOutOp::init_row(y_scale_out, row, tid, cta_max, inv_rms);
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(FpOutOp::row_words(d_dim));
    uint32_t* sc_row = FpOutOp::scale_row(y_scale_out, row, d_dim);

    float dummy_sum = 0.0f;
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        const bool active = (i < vec_n);
        const float4 val = epi_load_rmsnorm_vec<InCodec>(x_in, x_scales, gamma, row, i, vec_n, active, dummy_sum);
        FpOutOp::store_vec(val, y_row, sc_row, i, lane, active, row_mul);
    }
}
// @section:end epi_fp8_fp4_helpers

// @section:begin epi_rmsnorm_quant_fp8
struct EpiOutFp8 {
    static constexpr bool kRowAbsmax = true;
    __device__ __forceinline__ static int row_words(int d_dim) { return d_dim >> 2; }
    __device__ __forceinline__ static uint32_t* scale_row(void*, int, int) { return nullptr; }
    __device__ __forceinline__ static float init_row(void* y_sc, int row, int tid, float cta_max, float inv_rms) {
        const float absmax = cta_max * inv_rms;
        const float eff_scale = absmax * __fdividef(1.0f, 448.0f);
        const float inv_scale = (absmax > 1e-30f) ? __fdividef(448.0f, absmax) : 0.0f;
        if (tid == 0) reinterpret_cast<float*>(y_sc)[row] = eff_scale;
        return inv_rms * inv_scale;
    }
    __device__ __forceinline__ static void store_vec(
        float4 val, uint32_t* y_row, uint32_t*, int i, int, bool active, float quant_mul
    ) {
        if (active) y_row[i] = quant_f32x4_to_e4m3x4(val.x, val.y, val.z, val.w, quant_mul);
    }
};

template <typename Policy, typename InCodec>
__device__ __forceinline__ void rmsnorm_quant_fp8_impl(
    const void* __restrict__ x_in,
    const uint16_t* __restrict__ x_scales,
    const float4* __restrict__ gamma,
    uint32_t* __restrict__ y_e4m3_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row FP8 scale vector [M] paired with packed E4M3FNx4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    float eps
) {
    rmsnorm_quant_fp_impl<Policy, InCodec, EpiOutFp8>(x_in, x_scales, gamma, y_e4m3_u32, y_scale, n_rows, d_dim, eps);
}
// @section:end epi_rmsnorm_quant_fp8

// @section:begin epi_rmsnorm_quant_fp4
struct EpiOutFp4 {
    static constexpr bool kRowAbsmax = false;
    __device__ __forceinline__ static int row_words(int d_dim) { return d_dim >> 3; }
    __device__ __forceinline__ static uint32_t* scale_row(void* y_sc, int row, int d_dim) {
        return reinterpret_cast<uint32_t*>(y_sc) + static_cast<size_t>(row) * static_cast<size_t>(d_dim >> 6);
    }
    __device__ __forceinline__ static float init_row(void*, int, int, float, float inv_rms) { return inv_rms; }
    __device__ __forceinline__ static void store_vec(
        float4 val, uint32_t* y_fp4_row, uint32_t* y_sc_row, int i, int lane, bool active, float inv_rms
    ) {
        const float v0 = val.x * inv_rms, v1 = val.y * inv_rms, v2 = val.z * inv_rms, v3 = val.w * inv_rms;
        uint32_t blk_u = active ? absmax_f4_u32(0u, make_float4(v0, v1, v2, v3)) : 0u;
        // 4 consecutive lanes x 4 floats = 16-elem NVFP4 block (full-warp mask per BAN-10).
        blk_u = max(blk_u, __shfl_xor_sync(0xFFFFFFFFu, blk_u, 1));
        blk_u = max(blk_u, __shfl_xor_sync(0xFFFFFFFFu, blk_u, 2));
        const uint8_t sc_u8 = f32_to_ue4m3_ceil(__uint_as_float(blk_u) * 0.16666667f);
        const float sc_f = e4m3fn_byte_to_f32(static_cast<uint32_t>(sc_u8));
        const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
        const uint32_t q16 = quant_f32x4_to_e2m1x4_lo16(v0, v1, v2, v3, inv_sc);
        const uint32_t q16_partner = __shfl_xor_sync(0xFFFFFFFFu, q16, 1);
        if ((lane & 1) == 0 && active) y_fp4_row[i >> 1] = q16 | (q16_partner << 16u);
        const uint32_t s_lane = static_cast<uint32_t>(sc_u8) << static_cast<uint32_t>((lane & 12) << 1u);
        uint32_t sc_pack = ((lane & 3) == 0) ? s_lane : 0u;
        sc_pack |= __shfl_xor_sync(0xFFFFFFFFu, sc_pack, 4);
        sc_pack |= __shfl_xor_sync(0xFFFFFFFFu, sc_pack, 8);
        if ((lane & 15) == 0 && active) y_sc_row[i >> 4] = sc_pack;
    }
};

template <typename Policy, typename InCodec>
__device__ __forceinline__ void rmsnorm_quant_fp4_impl(
    const void* __restrict__ x_in,
    const uint16_t* __restrict__ x_scales,
    const float4* __restrict__ gamma,
    uint32_t* __restrict__ y_fp4_u32,
    uint32_t* __restrict__ y_scales_ue4m3,
    int n_rows,
    int d_dim,
    float eps
) {
    rmsnorm_quant_fp_impl<Policy, InCodec, EpiOutFp4>(x_in, x_scales, gamma, y_fp4_u32, y_scales_ue4m3, n_rows, d_dim, eps);
}
// @section:end epi_rmsnorm_quant_fp4

// @section:begin epi_rmsnorm_fwht_quant
struct EpiOpRmsnormFwhtQuant {
    static constexpr bool kNeedsRms = true;
    static constexpr bool kRowIndexedW = false;
    __device__ __forceinline__ static float reduce_sum(float v) { return warp_sum_f32(v); }
    __device__ __forceinline__ static float4 eval_val(float4 xv, const float4* w_row, int idx, int lane, bool active, float& sum_sq) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 wv = w_row[idx];
            epi_accum_sq4(xv, sum_sq);
            v0 = xv.x * wv.x; v1 = xv.y * wv.y; v2 = xv.z * wv.z; v3 = xv.w * wv.w;
        }
        fwht128_warp_inplace(v0, v1, v2, v3, lane);
        return make_float4(v0, v1, v2, v3);
    }
    __device__ __forceinline__ static float4 eval_vec(const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq) {
        return epi_eval_vec_from_row<EpiOpRmsnormFwhtQuant>(x_row, w_row, idx, lane, active, sum_sq);
    }
};
// @section:end epi_rmsnorm_fwht_quant

// @section:begin epi_swiglu_quant
struct EpiOpSwigluQuant {
    static constexpr bool kNeedsRms = false;
    static constexpr bool kRowIndexedW = true;
    __device__ __forceinline__ static float reduce_sum(float /*v*/) { return 0.0f; }
    __device__ __forceinline__ static float4 eval_val(float4 gv, const float4* w_row, int idx, int /*lane*/, bool active, float& /*sum_sq*/) {
        if (!active) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 uv = w_row[idx];
        return make_float4(fast_silu_f32(gv.x) * uv.x, fast_silu_f32(gv.y) * uv.y, fast_silu_f32(gv.z) * uv.z, fast_silu_f32(gv.w) * uv.w);
    }
    __device__ __forceinline__ static float4 eval_vec(const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq) {
        return epi_eval_vec_from_row<EpiOpSwigluQuant>(x_row, w_row, idx, lane, active, sum_sq);
    }
};
// @section:end epi_swiglu_quant

// @section:begin epi_silu_quant
struct EpiOpSiluQuant {
    static constexpr bool kNeedsRms = false;
    static constexpr bool kRowIndexedW = false;
    __device__ __forceinline__ static float reduce_sum(float /*v*/) { return 0.0f; }
    __device__ __forceinline__ static float4 eval_val(float4 xv, const float4* /*w_row*/, int /*idx*/, int /*lane*/, bool active, float& /*sum_sq*/) {
        if (!active) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return make_float4(fast_silu_f32(xv.x), fast_silu_f32(xv.y), fast_silu_f32(xv.z), fast_silu_f32(xv.w));
    }
    __device__ __forceinline__ static float4 eval_vec(const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq) {
        return epi_eval_vec_from_row<EpiOpSiluQuant>(x_row, w_row, idx, lane, active, sum_sq);
    }
};
// @section:end epi_silu_quant

// @section:begin epi_core
template <typename Policy, typename EpiOp, typename InCodec>
__device__ __forceinline__ void norm_quant_epi_impl(
    const void* __restrict__ x_in,
    const uint16_t* __restrict__ x_scales,
    const float4* __restrict__ w_or_up,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    float eps
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2, num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    const float4* w_row = EpiOp::kRowIndexedW
        ? (w_or_up + static_cast<size_t>(row) * static_cast<size_t>(vec_n))
        : w_or_up;
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);

    __shared__ float s_sum[kWarps];
    __shared__ uint32_t s_max[kWarps];

    float local_sum = 0.0f;
    uint32_t local_max_u = 0u;

    // Pass 1: thread-uniform loop counter for exact Faial UA modeling and full-warp FWHT_128.
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        const bool active = (i < vec_n);
        const float4 xv = active ? InCodec::load_vec(x_in, x_scales, row, i, vec_n) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 val = EpiOp::eval_val(xv, w_row, i, lane, active, local_sum);
        if (active) local_max_u = absmax_f4_u32(local_max_u, val);
    }

    if constexpr (EpiOp::kNeedsRms) {
        const float wsum = EpiOp::reduce_sum(local_sum);
        if (lane == 0) s_sum[warp_id] = wsum;
    }
    const float cta_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    float cta_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if constexpr (EpiOp::kNeedsRms) cta_sum += s_sum[w];
    }

    float eff_scale = 0.0f;
    float quant_mul = 0.0f;
    if constexpr (EpiOp::kNeedsRms) {
        const float inv_rms = rsqrtf(cta_sum * __fdividef(1.0f, static_cast<float>(d_dim)) + eps);
        const float absmax = cta_max * inv_rms;
        eff_scale = absmax * __fdividef(1.0f, 127.0f);
        const float inv_scale = (absmax > 1e-30f) ? __fdividef(127.0f, absmax) : 0.0f;
        quant_mul = inv_rms * inv_scale;
    } else {
        eff_scale = cta_max * __fdividef(1.0f, 127.0f);
        quant_mul = (cta_max > 1e-30f) ? __fdividef(127.0f, cta_max) : 0.0f;
    }

    if (tid == 0) {
        y_scale[row] = eff_scale;
    }

    // Pass 2: quantize and store packed int8x4 via coalesced STG.32 (zero F2I).
    float dummy_sum = 0.0f;
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        const bool active = (i < vec_n);
        const float4 xv = active ? InCodec::load_vec(x_in, x_scales, row, i, vec_n) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 val = EpiOp::eval_val(xv, w_row, i, lane, active, dummy_sum);
        if (active) {
            y_row[i] = quant_f32x4_to_s8x4(val.x, val.y, val.z, val.w, quant_mul);
        }
    }
}
// @section:end epi_core

// @section:begin epi_in_fp32
struct NormInFp32 {
    __device__ __forceinline__ static float4 load_vec(
        const void* x_data, const uint16_t* /*x_scales*/, int row, int idx, int vec_n
    ) {
        const float4* x_row = reinterpret_cast<const float4*>(x_data) + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
        return x_row[idx];
    }
};
// @section:end epi_in_fp32

// @section:begin epi_in_i16_ue8m7
struct NormInI16Ue8m7 {
    // Pure-INT 15-bit residual input (2.016 B/el: packed int16x4 + UE8M7 scale per 128-group; 0 I2F!).
    __device__ __forceinline__ static float4 load_vec(
        const void* x_data, const uint16_t* x_scales, int row, int idx, int vec_n
    ) {
        const uint2* x_row = reinterpret_cast<const uint2*>(x_data) + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
        const int n_grp = (vec_n + 31) >> 5;
        const float sc = ue8m7_to_f32(x_scales[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + (idx >> 5)]);
        return dequant_i16x4_to_f32x4(x_row[idx], sc);
    }
};
// @section:end epi_in_i16_ue8m7

// @section:begin epi_in_i8_ue8m7
struct NormInI8Ue8m7 {
    // Pure-INT 7-bit low-VRAM residual input (1.016 B/el: packed int8x4 + UE8M7 scale per 128-group; 0 I2F!).
    __device__ __forceinline__ static float4 load_vec(
        const void* x_data, const uint16_t* x_scales, int row, int idx, int vec_n
    ) {
        const uint32_t* x_row = reinterpret_cast<const uint32_t*>(x_data) + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
        const int n_grp = (vec_n + 31) >> 5;
        const float sc = ue8m7_to_f32(x_scales[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + (idx >> 5)]);
        return dequant_i8x4_to_f32x4(x_row[idx], sc);
    }
};
// @section:end epi_in_i8_ue8m7

// @section:begin epi_fwht128_shared
template <typename InCodec>
__device__ __forceinline__ float4 load_fwht128_vec(
    const void* x_data, const uint16_t* x_scales, int row, int idx, int vec_n, int lane
) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (idx < vec_n) {
        const float4 xv = InCodec::load_vec(x_data, x_scales, row, idx, vec_n);
        v0 = xv.x; v1 = xv.y; v2 = xv.z; v3 = xv.w;
    }
    fwht128_warp_inplace(v0, v1, v2, v3, lane);
    return make_float4(v0, v1, v2, v3);
}

template <typename Policy, typename InCodec, typename OutOp>
__device__ __forceinline__ void fwht128_quant_1pass_exec(
    const void* __restrict__ x_in, const uint16_t* __restrict__ x_scales,
    uint32_t* __restrict__ y_q_u32, float* __restrict__ y_scale, int32_t* __restrict__ y_sum,
    int n_rows, int d_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kMaxCache = 8;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2, num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(OutOp::row_words(d_dim));
    __shared__ uint32_t s_max[kWarps];
    __shared__ int32_t s_sum[OutOp::kNeedSum ? kWarps : 1];

    float4 cache[kMaxCache];
    uint32_t local_max_u = 0u;
    const bool cached = (num_iters <= kMaxCache);
    if (cached) {
#pragma unroll
        for (int it = 0; it < kMaxCache; ++it) {
            const int idx = it * Policy::kThreads + tid;
            if (it < num_iters) {
                cache[it] = load_fwht128_vec<InCodec>(x_in, x_scales, row, idx, vec_n, lane);
                if (idx < vec_n) local_max_u = absmax_f4_u32(local_max_u, cache[it]);
            }
        }
    } else {
        for (int it = 0; it < num_iters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            const float4 fv = load_fwht128_vec<InCodec>(x_in, x_scales, row, idx, vec_n, lane);
            if (idx < vec_n) local_max_u = absmax_f4_u32(local_max_u, fv);
        }
    }
    const float cta_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    const float inv_scale = (cta_max > 1e-30f) ? __fdividef(OutOp::kQMax, cta_max) : 0.0f;
    if (tid == 0) y_scale[row] = cta_max * __fdividef(1.0f, OutOp::kQMax);
    int32_t local_sum = 0;
    if (cached) {
#pragma unroll
        for (int it = 0; it < kMaxCache; ++it) {
            if (it < num_iters) OutOp::template emit<kWarps>(y_row, it, it * Policy::kThreads + tid, warp_id, lane, d_dim, cache[it], inv_scale, local_sum);
        }
    } else {
        for (int it = 0; it < num_iters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            OutOp::template emit<kWarps>(y_row, it, idx, warp_id, lane, d_dim, load_fwht128_vec<InCodec>(x_in, x_scales, row, idx, vec_n, lane), inv_scale, local_sum);
        }
    }
    OutOp::template finish_sum<kWarps>(s_sum, y_sum, row, local_sum, tid, warp_id, lane);
}
// @section:end epi_fwht128_shared

// @section:begin epi_fwht128_quant
struct FwhtOutS8 {
    static constexpr bool kNeedSum = true;
    static constexpr float kQMax = 127.0f;
    __device__ __forceinline__ static int row_words(int d_dim) { return d_dim >> 2; }
    template <int kWarps>
    __device__ __forceinline__ static void emit(uint32_t* y_row, int /*it*/, int idx, int /*wid*/, int /*lane*/, int d_dim, float4 fv, float inv_scale, int32_t& local_sum) {
        if (idx < (d_dim >> 2)) y_row[idx] = quant_f32x4_to_s8x4_sum(fv.x, fv.y, fv.z, fv.w, inv_scale, local_sum);
    }
    template <int kWarps>
    __device__ __forceinline__ static void finish_sum(int32_t* s_sum, int32_t* y_sum, int row, int32_t local_sum, int tid, int wid, int lane) {
        epi_cta_sum_i32<kWarps>(s_sum, y_sum, row, local_sum, tid, wid, lane);
    }
};

template <typename Policy, typename InCodec>
__device__ __forceinline__ void fwht128_quant_1pass_impl(
    const void* __restrict__ x_in, const uint16_t* __restrict__ x_scales,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale, int32_t* __restrict__ y_sum, int n_rows, int d_dim
) {
    fwht128_quant_1pass_exec<Policy, InCodec, FwhtOutS8>(x_in, x_scales, y_q_u32, y_scale, y_sum, n_rows, d_dim);
}
// @section:end epi_fwht128_quant

// @section:begin epi_fwht128_quant_s4
struct FwhtOutS4 {
    static constexpr bool kNeedSum = false;
    static constexpr float kQMax = 7.0f;
    __device__ __forceinline__ static int row_words(int d_dim) { return d_dim >> 3; }
    template <int kWarps>
    __device__ __forceinline__ static void emit(uint32_t* y_row, int it, int /*idx*/, int wid, int lane, int d_dim, float4 fv, float inv_scale, int32_t& /*local_sum*/) {
        const uint32_t q16 = quant_f32x4_to_s4x4_lo16(fv.x, fv.y, fv.z, fv.w, inv_scale);
        const int src_lo = (lane & 15) * 2;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, q16, src_lo);
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, q16, src_lo + 1);
        const int out_idx = (it * kWarps + wid) * 16 + lane;
        if (lane < 16 && out_idx < (d_dim >> 3)) y_row[out_idx] = lo | (hi << 16u);
    }
    template <int kWarps>
    __device__ __forceinline__ static void finish_sum(int32_t*, int32_t*, int, int32_t, int, int, int) {}
};

template <typename Policy, typename InCodec>
__device__ __forceinline__ void fwht128_quant_s4_1pass_impl(
    const void* __restrict__ x_in, const uint16_t* __restrict__ x_scales,
    uint32_t* __restrict__ y_s4_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed s4x8 output; 4*M bytes)
    float* __restrict__ y_scale, int n_rows, int d_dim
) {
    fwht128_quant_1pass_exec<Policy, InCodec, FwhtOutS4>(x_in, x_scales, y_s4_u32, y_scale, nullptr, n_rows, d_dim);
}
// @section:end epi_fwht128_quant_s4

// @section:begin epi_kronecker_fwht_quant
__device__ __forceinline__ float4 kron_mix_row(
    const float4* x_row, const float* q_mat, int r_out, int kron_m, int vec_n, int lane
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = 0; c < kron_m; ++c) {
        const float qv = (r_out < kron_m) ? q_mat[r_out * kron_m + c] : 0.0f;
        const int idx = c * 32 + lane;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (idx < vec_n) {
            const float4 xv = x_row[idx];
            v0 = xv.x; v1 = xv.y; v2 = xv.z; v3 = xv.w;
        }
        fwht128_warp_inplace(v0, v1, v2, v3, lane);
        a0 = fmaf(qv, v0, a0);
        a1 = fmaf(qv, v1, a1);
        a2 = fmaf(qv, v2, a2);
        a3 = fmaf(qv, v3, a3);
    }
    return make_float4(a0, a1, a2, a3);
}

__device__ __forceinline__ void store_kron_q(
    uint32_t* y_row, float4 fv, int r_out, int kron_m, int vec_n, int lane, float inv_scale
) {
    const int out_idx = r_out * 32 + lane;
    if (r_out < kron_m && out_idx < vec_n) {
        y_row[out_idx] = quant_f32x4_to_s8x4(fv.x, fv.y, fv.z, fv.w, inv_scale);
    }
}

template <typename Policy>
__device__ __forceinline__ void kronecker_fwht_quant_impl(
    const float4* __restrict__ x_in,
    const float* __restrict__ q_mat,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    int kron_m
) {
    // Orthogonal Kronecker rotation Q_m (x) FWHT_128 for non-power-of-2 dims D = kron_m * 128 (e.g. 768, 1280, 2304, 3072).
    // Zero-padding free; uses REDUX.MAX + magic-bias + cvt.pack.sat.s8 (0 F2I, 0 pack PRMT).
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kMaxOut = 6;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2;
    const float4* x_row = x_in + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);

    __shared__ uint32_t s_max[kWarps];

    const int out_iters = (kron_m + kWarps - 1) / kWarps;
    float4 h_buf[kMaxOut];
    uint32_t local_max_u = 0u;
    auto accum_max = [&](int r_out, float4 fv) {
        if (r_out < kron_m) local_max_u = absmax_f4_u32(local_max_u, fv);
    };

    if (out_iters <= kMaxOut) {
#pragma unroll
        for (int oi = 0; oi < kMaxOut; ++oi) {
            if (oi < out_iters) {
                const int r_out = oi * kWarps + warp_id;
                h_buf[oi] = kron_mix_row(x_row, q_mat, r_out, kron_m, vec_n, lane);
                accum_max(r_out, h_buf[oi]);
            }
        }
    } else {
        for (int oi = 0; oi < out_iters; ++oi) {
            const int r_out = oi * kWarps + warp_id;
            accum_max(r_out, kron_mix_row(x_row, q_mat, r_out, kron_m, vec_n, lane));
        }
    }

    const float cta_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    const float inv_scale = (cta_max > 1e-30f) ? __fdividef(127.0f, cta_max) : 0.0f;
    if (tid == 0) {
        y_scale[row] = cta_max * __fdividef(1.0f, 127.0f);
    }

    if (out_iters <= kMaxOut) {
#pragma unroll
        for (int oi = 0; oi < kMaxOut; ++oi) {
            if (oi < out_iters) store_kron_q(y_row, h_buf[oi], oi * kWarps + warp_id, kron_m, vec_n, lane, inv_scale);
        }
    } else {
        for (int oi = 0; oi < out_iters; ++oi) {
            const int r_out = oi * kWarps + warp_id;
            store_kron_q(y_row, kron_mix_row(x_row, q_mat, r_out, kron_m, vec_n, lane), r_out, kron_m, vec_n, lane, inv_scale);
        }
    }
}
// @section:end epi_kronecker_fwht_quant

// @section:begin epi_flatquant_kron_quant
__device__ __forceinline__ float flatquant_kron_eval_elem(
    const float* x_row,
    const float* p_l,
    const float* p_r,
    int l,
    int r,
    int p_l_dim,
    int p_r_dim
) {
    float acc = 0.0f;
    const float* pl_row = p_l + static_cast<size_t>(l) * static_cast<size_t>(p_l_dim);
    const float* pr_row = p_r + static_cast<size_t>(r) * static_cast<size_t>(p_r_dim);
    for (int i = 0; i < p_l_dim; ++i) {
        const float* xi = x_row + static_cast<size_t>(i) * static_cast<size_t>(p_r_dim);
        float inner = 0.0f;
        for (int j = 0; j < p_r_dim; ++j) {
            inner = fmaf(xi[j], pr_row[j], inner);
        }
        acc = fmaf(pl_row[i], inner, acc);
    }
    return acc;
}

__device__ __forceinline__ float4 flatquant_kron_eval_f4(
    const float* x_row,
    const float* p_l,
    const float* p_r,
    int col0,
    int p_l_dim,
    int p_r_dim
) {
    const int l0 = col0 / p_r_dim;
    const int r0 = col0 - l0 * p_r_dim;
    if (r0 + 3 < p_r_dim) {
        // Fast path: all 4 consecutive outputs share Kronecker row l0 (1x x_row & p_l load for 4 cols).
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const float* pl_row = p_l + static_cast<size_t>(l0) * static_cast<size_t>(p_l_dim);
        const float* pr0 = p_r + static_cast<size_t>(r0) * static_cast<size_t>(p_r_dim);
        const float* pr1 = pr0 + p_r_dim;
        const float* pr2 = pr1 + p_r_dim;
        const float* pr3 = pr2 + p_r_dim;
        for (int i = 0; i < p_l_dim; ++i) {
            const float pl_li = pl_row[i];
            const float* xi = x_row + static_cast<size_t>(i) * static_cast<size_t>(p_r_dim);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int j = 0; j < p_r_dim; ++j) {
                const float xv = xi[j];
                t0 = fmaf(xv, pr0[j], t0);
                t1 = fmaf(xv, pr1[j], t1);
                t2 = fmaf(xv, pr2[j], t2);
                t3 = fmaf(xv, pr3[j], t3);
            }
            a0 = fmaf(pl_li, t0, a0);
            a1 = fmaf(pl_li, t1, a1);
            a2 = fmaf(pl_li, t2, a2);
            a3 = fmaf(pl_li, t3, a3);
        }
        return make_float4(a0, a1, a2, a3);
    }
    const int l1 = (col0 + 1) / p_r_dim;
    const int l2 = (col0 + 2) / p_r_dim;
    const int l3 = (col0 + 3) / p_r_dim;
    return make_float4(
        flatquant_kron_eval_elem(x_row, p_l, p_r, l0, r0, p_l_dim, p_r_dim),
        flatquant_kron_eval_elem(x_row, p_l, p_r, l1, (col0 + 1) - l1 * p_r_dim, p_l_dim, p_r_dim),
        flatquant_kron_eval_elem(x_row, p_l, p_r, l2, (col0 + 2) - l2 * p_r_dim, p_l_dim, p_r_dim),
        flatquant_kron_eval_elem(x_row, p_l, p_r, l3, (col0 + 3) - l3 * p_r_dim, p_l_dim, p_r_dim)
    );
}

template <typename Policy, bool kStore>
__device__ __forceinline__ uint32_t flatquant_kron_scan_iter(
    const float* x_row,
    const float* p_l,
    const float* p_r,
    uint32_t* y_row,
    int vec_n,
    int num_iters,
    int p_l_dim,
    int p_r_dim,
    int tid,
    float inv_scale
) {
    uint32_t local_max_u = 0u;
    for (int it = 0; it < num_iters; ++it) {
        const int vidx = it * Policy::kThreads + tid;
        if (vidx < vec_n) {
            const float4 fv = flatquant_kron_eval_f4(x_row, p_l, p_r, vidx << 2, p_l_dim, p_r_dim);
            if constexpr (kStore) {
                y_row[vidx] = quant_f32x4_to_s8x4(fv.x, fv.y, fv.z, fv.w, inv_scale);
            } else {
                local_max_u = absmax_f4_u32(local_max_u, fv);
            }
        }
    }
    return local_max_u;
}

template <typename Policy>
__device__ __forceinline__ void flatquant_kron_quant_impl(
    const float* __restrict__ x_in,
    const float* __restrict__ basis_ptr,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    int p_l_dim,
    int p_r_dim
) {
    // Learned invertible Kronecker transform matching skel_basis_transform.cuh 1:1:
    //   basis_ptr = [P_L (p_l_dim*p_l_dim f32), P_R (p_r_dim*p_r_dim f32)]
    //   Y = P_L @ X_mat @ P_R^T where X_mat is [p_l_dim, p_r_dim] and p_l_dim * p_r_dim == d_dim.
    // All checks below are CTA-uniform (no partial-CTA return before __syncthreads()).
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    if (basis_ptr == nullptr || p_l_dim <= 0 || p_r_dim <= 0 || (d_dim & 3) != 0 || p_l_dim * p_r_dim != d_dim) {
        if (tid == 0) {
            y_scale[row] = 0.0f;
        }
        return;
    }

    const int vec_n = d_dim >> 2;
    const int num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    const float* x_row = x_in + static_cast<size_t>(row) * static_cast<size_t>(d_dim);
    const float* p_l = basis_ptr;
    const float* p_r = basis_ptr + static_cast<size_t>(p_l_dim) * static_cast<size_t>(p_l_dim);
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);

    __shared__ uint32_t s_max[kWarps];

    uint32_t local_max_u = 0u;
    float4 y_cache = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (num_iters == 1) {
        if (tid < vec_n) {
            y_cache = flatquant_kron_eval_f4(x_row, p_l, p_r, tid << 2, p_l_dim, p_r_dim);
            local_max_u = absmax_f4_u32(local_max_u, y_cache);
        }
    } else {
        local_max_u = flatquant_kron_scan_iter<Policy, false>(
            x_row, p_l, p_r, y_row, vec_n, num_iters, p_l_dim, p_r_dim, tid, 0.0f
        );
    }

    const float row_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    const float sc_inv = (row_max > 1e-30f) ? __fdividef(127.0f, row_max) : 0.0f;
    if (tid == 0) {
        y_scale[row] = row_max * (1.0f / 127.0f);
    }

    if (num_iters == 1) {
        if (tid < vec_n) {
            y_row[tid] = quant_f32x4_to_s8x4(y_cache.x, y_cache.y, y_cache.z, y_cache.w, sc_inv);
        }
    } else {
        (void)flatquant_kron_scan_iter<Policy, true>(
            x_row, p_l, p_r, y_row, vec_n, num_iters, p_l_dim, p_r_dim, tid, sc_inv
        );
    }
}
// @section:end epi_flatquant_kron_quant

// @section:begin epi_qknorm_rope_kvstore
template <typename Policy>
__device__ __forceinline__ void qknorm_rope_kvstore_impl(
    const float4* __restrict__ x_in,
    const float4* __restrict__ gamma,
    const float4* __restrict__ k_mean,
    const int32_t* __restrict__ pos,
    uint32_t* __restrict__ kv_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-head quantization scale vector [M] paired with packed int8x4 KV; 4*M bytes)
    float* __restrict__ kv_scale,
    int n_rows,
    int head_dim,
    float eps,
    double neg_two_log2_theta_over_d
) {
    // 1-warp-per-head fused [optional k_mean removal] + RMSNorm + inline FP64-Horner zero-spill RoPE + Pure-INT8 KV store.
    // 0 SMEM, 0 BAR.SYNC, 0 libm calls, 0 FP16/FP32 KV materialization; handles head_dim in {64, 128, 256, 512}.
    static_assert(Policy::kThreads == 32, "qknorm_rope_kvstore uses 1 warp (32t) per head");
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) {
        return;
    }
    const int vec_n = head_dim >> 2;
    const int vec_half = vec_n >> 1;
    const int half_d = head_dim >> 1;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    const float4* x_row = x_in + row_off;
    uint32_t* y_row = kv_q_u32 + row_off;
    const double p_d = static_cast<double>(pos[row]);

    // Pass 1: register-cached load (max 2 vec4 pairs per lane for D<=512) + optional k_mean removal + sum_sq.
    constexpr int kMaxIt = 2;
    float4 c0[kMaxIt], c1[kMaxIt];
    float sum_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        const int i = it * 32 + lane;
        if (i < vec_half) {
            float4 a = x_row[i];
            float4 b = x_row[i + vec_half];
            if (k_mean) {
                const float4 ma = k_mean[i];
                const float4 mb = k_mean[i + vec_half];
                a.x -= ma.x; a.y -= ma.y; a.z -= ma.z; a.w -= ma.w;
                b.x -= mb.x; b.y -= mb.y; b.z -= mb.z; b.w -= mb.w;
            }
            const float4 ga = gamma[i];
            const float4 gb = gamma[i + vec_half];
            sum_sq = fmaf(a.x, a.x, sum_sq);
            sum_sq = fmaf(a.y, a.y, sum_sq);
            sum_sq = fmaf(a.z, a.z, sum_sq);
            sum_sq = fmaf(a.w, a.w, sum_sq);
            sum_sq = fmaf(b.x, b.x, sum_sq);
            sum_sq = fmaf(b.y, b.y, sum_sq);
            sum_sq = fmaf(b.z, b.z, sum_sq);
            sum_sq = fmaf(b.w, b.w, sum_sq);
            c0[it] = make_float4(a.x * ga.x, a.y * ga.y, a.z * ga.z, a.w * ga.w);
            c1[it] = make_float4(b.x * gb.x, b.y * gb.y, b.z * gb.z, b.w * gb.w);
        }
    }
    const float sum_x = warp_sum_f32(sum_sq) * fast_rcp_f32(static_cast<float>(head_dim)) + eps;
    const int half_xi = __float_as_int(sum_x);
    float inv_rms = __int_as_float(0x5F375A86 - (half_xi >> 1));
    inv_rms *= fmaf(-0.5f * sum_x, inv_rms * inv_rms, 1.5f);
    inv_rms *= fmaf(-0.5f * sum_x, inv_rms * inv_rms, 1.5f);

    // Apply norm + zero-FP64 double-float Horner RoPE via recurrence and find warp absmax.
    const RopeDf32 p_df = rope_df_from_f64(p_d);
    const RopeDf32 log_step = rope_df_from_f64(neg_two_log2_theta_over_d);
    const RopeDf32 step_f = rope_exp2_df32(log_step);
    uint32_t lmax_u = 0u;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        const int i = it * 32 + lane;
        if (i < vec_half) {
            const int p0 = i << 2;
            const float x0[4] = {c0[it].x * inv_rms, c0[it].y * inv_rms, c0[it].z * inv_rms, c0[it].w * inv_rms};
            const float x1[4] = {c1[it].x * inv_rms, c1[it].y * inv_rms, c1[it].z * inv_rms, c1[it].w * inv_rms};
            float r0[4], r1[4];
            RopeDf32 inv_f = rope_exp2_df32(rope_df_mul(rope_df_from_i32(p0), log_step));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rope_rot_cw_pair_df32(p_df, inv_f, x0[j], x1[j], r0[j], r1[j]);
                lmax_u = absmax_bits_u32(lmax_u, r0[j]);
                lmax_u = absmax_bits_u32(lmax_u, r1[j]);
                inv_f = rope_df_mul(inv_f, step_f);
            }
            rope_store_rot4(c0[it], c1[it], r0, r1);
        }
    }
    const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
    const float inv_sc = (gmax > 1e-30f) ? (127.0f * fast_rcp_f32(gmax)) : 0.0f;
    if (lane == 0) {
        kv_scale[row] = gmax * (1.0f / 127.0f);
    }
    (void)half_d;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        const int i = it * 32 + lane;
        if (i < vec_half) {
            y_row[i] = quant_f32x4_to_s8x4(c0[it].x, c0[it].y, c0[it].z, c0[it].w, inv_sc);
            y_row[i + vec_half] = quant_f32x4_to_s8x4(c1[it].x, c1[it].y, c1[it].z, c1[it].w, inv_sc);
        }
    }
}
// @section:end epi_qknorm_rope_kvstore

// @section:begin epi_cta_sum_absmax
struct EpiSumMax {
    float sum;
    float absmax;
};

template <int kWarps>
__device__ __forceinline__ EpiSumMax epi_cta_sum_absmax_f32(
    float s_sum[kWarps], uint32_t s_max[kWarps], float lsum, uint32_t lmax_u, int wid, int lane
) {
    const float wsum = warp_sum_f32(lsum);
    const uint32_t wmax_u = warp_reduce_absmax_nan_u32(lmax_u);
    if (lane == 0) {
        s_sum[wid] = wsum;
        s_max[wid] = wmax_u;
    }
    __syncthreads();
    float cta_sum = 0.0f;
    uint32_t cta_max_u = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_sum += s_sum[w];
        cta_max_u = max(cta_max_u, s_max[w]);
    }
    return EpiSumMax{cta_sum, __uint_as_float(cta_max_u)};
}
// @section:end epi_cta_sum_absmax

// @section:begin epi_conv1d_silu_quant
template <typename Policy>
__device__ __forceinline__ void conv1d_silu_quant_impl(
    const float* __restrict__ x_in,
    // FP32_BOUNDARY(reason=training_state, proof=Rolling depthwise Conv1D state [M, K_conv-1, D] updated WAR-safe per channel; 4*M*(K-1)*D bytes)
    float* __restrict__ conv_state,
    const float* __restrict__ w_conv,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    int k_conv,
    float eps
) {
    // Fused depthwise Conv1D (WAR-safe rolling state update per owned channel) -> SiLU (tanh.approx) -> L2-Norm -> INT8 quant.
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int hist = k_conv - 1, vec_n = d_dim >> 2, num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    const size_t x_off = static_cast<size_t>(row) * static_cast<size_t>(d_dim);
    const size_t s_off = static_cast<size_t>(row) * static_cast<size_t>(hist) * static_cast<size_t>(d_dim);
    __shared__ float s_sum[kWarps];
    __shared__ uint32_t s_max[kWarps];

    const float4* x_f4 = reinterpret_cast<const float4*>(x_in + x_off);
    float4* state_f4 = reinterpret_cast<float4*>(conv_state + s_off);
    auto eval_silu4 = [&](int vi, bool update_state) -> float4 {
        const int c0 = vi << 2;
        const float4 xv = x_f4[vi];
        const size_t w0 = static_cast<size_t>(c0) * static_cast<size_t>(k_conv);
        const size_t ws = static_cast<size_t>(k_conv);
        float a0 = xv.x * w_conv[w0 + 0u * ws + hist];
        float a1 = xv.y * w_conv[w0 + 1u * ws + hist];
        float a2 = xv.z * w_conv[w0 + 2u * ws + hist];
        float a3 = xv.w * w_conv[w0 + 3u * ws + hist];
#pragma unroll 1
        for (int t = 0; t < hist; ++t) {
            const float4 hv = state_f4[static_cast<size_t>(t) * static_cast<size_t>(vec_n) + static_cast<size_t>(vi)];
            a0 = fmaf(hv.x, w_conv[w0 + 0u * ws + t], a0);
            a1 = fmaf(hv.y, w_conv[w0 + 1u * ws + t], a1);
            a2 = fmaf(hv.z, w_conv[w0 + 2u * ws + t], a2);
            a3 = fmaf(hv.w, w_conv[w0 + 3u * ws + t], a3);
        }
        if (update_state) {
            // Vectorized forward shift t <- t+1 on thread-owned float4 channel is WAR-safe with 0 B local stack.
#pragma unroll 1
            for (int t = 0; t + 1 < hist; ++t) {
                const float4 nv = state_f4[static_cast<size_t>(t + 1) * static_cast<size_t>(vec_n) + static_cast<size_t>(vi)];
                state_f4[static_cast<size_t>(t) * static_cast<size_t>(vec_n) + static_cast<size_t>(vi)] = nv;
            }
            if (hist > 0) {
                state_f4[static_cast<size_t>(hist - 1) * static_cast<size_t>(vec_n) + static_cast<size_t>(vi)] = xv;
            }
        }
        return make_float4(fast_silu_f32(a0), fast_silu_f32(a1), fast_silu_f32(a2), fast_silu_f32(a3));
    };

    float lsum = 0.0f;
    uint32_t lmax_u = 0u;
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 v = eval_silu4(vi, false);
            lsum = fmaf(v.x, v.x, lsum);
            lsum = fmaf(v.y, v.y, lsum);
            lsum = fmaf(v.z, v.z, lsum);
            lsum = fmaf(v.w, v.w, lsum);
            lmax_u = absmax_bits_u32(lmax_u, v.x);
            lmax_u = absmax_bits_u32(lmax_u, v.y);
            lmax_u = absmax_bits_u32(lmax_u, v.z);
            lmax_u = absmax_bits_u32(lmax_u, v.w);
        }
    }
    const EpiSumMax sm = epi_cta_sum_absmax_f32<kWarps>(s_sum, s_max, lsum, lmax_u, wid, lane);
    const float cta_sum = sm.sum;
    const float cta_max = sm.absmax;
    const float inv_l2 = rsqrtf(cta_sum + eps);
    const float absmax = cta_max * inv_l2;
    const float inv_sc = (absmax > 1e-30f) ? (127.0f * fast_rcp_f32(absmax)) : 0.0f;
    const float quant_mul = inv_l2 * inv_sc;
    if (tid == 0) {
        y_scale[row] = absmax * (1.0f / 127.0f);
    }
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 v = eval_silu4(vi, true);
            y_row[vi] = quant_f32x4_to_s8x4(v.x, v.y, v.z, v.w, quant_mul);
        }
    }
}
// @section:end epi_conv1d_silu_quant

// @section:begin epi_layernorm_quant
__device__ __forceinline__ float4 ln_affine_val(
    float4 xv, const float4* gamma, const float4* beta, int vi, float mean, float inv_std
) {
    const float4 gv = gamma[vi];
    const float4 bv = (beta != nullptr) ? beta[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return make_float4(
        fmaf((xv.x - mean) * inv_std, gv.x, bv.x),
        fmaf((xv.y - mean) * inv_std, gv.y, bv.y),
        fmaf((xv.z - mean) * inv_std, gv.z, bv.z),
        fmaf((xv.w - mean) * inv_std, gv.w, bv.w)
    );
}

template <typename Policy, typename InCodec>
__device__ __forceinline__ void layernorm_quant_impl(
    const void* __restrict__ x_in,
    const uint16_t* __restrict__ x_scales,
    const float4* __restrict__ gamma,
    const float4* __restrict__ beta,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    float eps
) {
    // Classic 2-pass LayerNorm (mean + centered variance, cancels catastrophic mean>>std drift)
    // followed by symmetric INT8 pack (0 F2I via +12582912.0f magic bias + cvt.pack.sat.s8).
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2, num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    __shared__ float s_sum[kWarps];
    __shared__ float s_sum_var[kWarps];
    __shared__ uint32_t s_max[kWarps];

    float lsum = 0.0f;
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 xv = InCodec::load_vec(x_in, x_scales, row, vi, vec_n);
            lsum += (xv.x + xv.y) + (xv.z + xv.w);
        }
    }
    const float wsum = warp_sum_f32(lsum);
    if (lane == 0) {
        s_sum[wid] = wsum;
    }
    __syncthreads();
    float cta_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_sum += s_sum[w];
    }
    const float inv_d = fast_rcp_f32(static_cast<float>(d_dim));
    const float mean = cta_sum * inv_d;

    float lvar = 0.0f;
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 xv = InCodec::load_vec(x_in, x_scales, row, vi, vec_n);
            const float dx = xv.x - mean;
            const float dy = xv.y - mean;
            const float dz = xv.z - mean;
            const float dw = xv.w - mean;
            lvar = fmaf(dx, dx, lvar);
            lvar = fmaf(dy, dy, lvar);
            lvar = fmaf(dz, dz, lvar);
            lvar = fmaf(dw, dw, lvar);
        }
    }
    const float wvar = warp_sum_f32(lvar);
    if (lane == 0) {
        s_sum_var[wid] = wvar;
    }
    __syncthreads();
    float cta_var = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_var += s_sum_var[w];
    }
    const float inv_std = rsqrtf(cta_var * inv_d + eps);

    uint32_t lmax_u = 0u;
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 xv = InCodec::load_vec(x_in, x_scales, row, vi, vec_n);
            const float4 yv = ln_affine_val(xv, gamma, beta, vi, mean, inv_std);
            lmax_u = absmax_bits_u32(lmax_u, yv.x);
            lmax_u = absmax_bits_u32(lmax_u, yv.y);
            lmax_u = absmax_bits_u32(lmax_u, yv.z);
            lmax_u = absmax_bits_u32(lmax_u, yv.w);
        }
    }
    const float cta_max = epi_cta_absmax_f32<kWarps>(s_max, lmax_u, wid, lane);
    const float inv_sc = (cta_max > 1e-30f) ? (127.0f * fast_rcp_f32(cta_max)) : 0.0f;
    if (tid == 0) {
        y_scale[row] = cta_max * (1.0f / 127.0f);
    }
    for (int it = 0; it < num_iters; ++it) {
        const int vi = it * Policy::kThreads + tid;
        if (vi < vec_n) {
            const float4 xv = InCodec::load_vec(x_in, x_scales, row, vi, vec_n);
            const float4 yv = ln_affine_val(xv, gamma, beta, vi, mean, inv_std);
            y_row[vi] = quant_f32x4_to_s8x4(yv.x, yv.y, yv.z, yv.w, inv_sc);
        }
    }
}
// @section:end epi_layernorm_quant

// @section:begin epi_residual_bias_cast
// Pre-scaled block-32 metadata hoisting `-8 * xsum * xd` once out of inner warp loops.
struct BlockQ81Pre {
    float d;
    float neg8_xsum_xd;
    uint32_t qs[8];
};

__device__ __forceinline__ float2 make_block_q8_1_pre(int32_t xsum, float xd) {
    return make_float2(xd, -8.0f * static_cast<float>(xsum) * xd);
}

__device__ __forceinline__ float pow2_i32_exact(int shift) {
    const int s = (shift < -126) ? -126 : ((shift > 127) ? 127 : shift);
    return __uint_as_float(static_cast<uint32_t>(s + 127) << 23u);
}

__device__ __forceinline__ int32_t q_delta_magic(float v, float inv_pow2) {
    return __float_as_int(fminf(fmaxf(v * inv_pow2, -2097152.0f), 2097152.0f) + 12582912.0f) - 0x4B400000;
}

template <typename Policy>
__device__ __forceinline__ void residual_bias_cast_impl(
    const float4* __restrict__ x_in,
    const float4* __restrict__ bias,
    int32_t* __restrict__ d_h,
    int8_t* __restrict__ d_h_shift,
    uint32_t* __restrict__ y_q_u32,
    uint16_t* __restrict__ y_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional 1D per-32-block BlockQ81Pre (xd, -8*xsum*xd) metadata; 8*M*(D/32) bytes)
    float2* __restrict__ y_q8_1_dm,
    int n_rows,
    int d_dim
) {
    // Fused residual + optional bias + Pure-INT32 block-exponent residual stream (int32_t d_h[M,H] +
    // int8_t d_h_shift[M], associative IADD with 10-bit headroom) + packed int8x4/UE8M7 cast
    // + optional pre-scaled BlockQ81Pre (-8*xsum*xd) metadata per 32-element block.
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2, n_grp128 = vec_n >> 5, n_blk32 = vec_n >> 3;
    const int total_steps = ((vec_n + Policy::kThreads - 1) / Policy::kThreads) * Policy::kThreads;
    const float4* x_row = x_in + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    int4* h_row = reinterpret_cast<int4*>(d_h) + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    __shared__ uint32_t s_max_d[kWarps];
    __shared__ uint32_t s_hmax[kWarps];
    __shared__ int32_t s_old_shift;

    // Pass 1: find row absmax of incoming (x + bias) and existing int32 residual d_h.
    if (tid == 0) {
        s_old_shift = static_cast<int32_t>(d_h_shift[row]);
    }
    uint32_t l_dmax_u = 0u;
    uint32_t l_hmax = 0u;
    auto uabs_i32 = [](int32_t v) -> uint32_t {
        const uint32_t u = static_cast<uint32_t>(v);
        return (v < 0) ? (0u - u) : u;
    };
    for (int base = 0; base < total_steps; base += Policy::kThreads) {
        const int vi = base + tid;
        if (vi < vec_n) {
            const float4 xv = x_row[vi];
            const float4 bv = (bias != nullptr) ? bias[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float dx = xv.x + bv.x;
            const float dy = xv.y + bv.y;
            const float dz = xv.z + bv.z;
            const float dw = xv.w + bv.w;
            l_dmax_u = absmax_bits_u32(l_dmax_u, dx);
            l_dmax_u = absmax_bits_u32(l_dmax_u, dy);
            l_dmax_u = absmax_bits_u32(l_dmax_u, dz);
            l_dmax_u = absmax_bits_u32(l_dmax_u, dw);
            const int4 hv = h_row[vi];
            l_hmax = max(l_hmax, max(max(uabs_i32(hv.x), uabs_i32(hv.y)), max(uabs_i32(hv.z), uabs_i32(hv.w))));
        }
    }
    const uint32_t wd_u = warp_reduce_absmax_nan_u32(l_dmax_u);
    uint32_t wh = l_hmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wh = max(wh, __shfl_xor_sync(0xFFFFFFFFu, wh, off));
    }
    if (lane == 0) {
        s_max_d[wid] = wd_u;
        s_hmax[wid] = wh;
    }
    __syncthreads();

    uint32_t cta_dmax_u = 0u;
    uint32_t cta_hmax = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_dmax_u = max(cta_dmax_u, s_max_d[w]);
        cta_hmax = max(cta_hmax, s_hmax[w]);
    }
    const float cta_dmax = __uint_as_float(cta_dmax_u);
    const int old_shift = static_cast<int>(s_old_shift);
    const int exp_d = (cta_dmax > 1e-30f)
        ? (static_cast<int>((__float_as_uint(cta_dmax) >> 23u) & 0xFFu) - 127)
        : 0;
    const int s_delta_raw = (cta_dmax > 1e-30f) ? (exp_d - 20) : 0;
    const int s_delta = (s_delta_raw < -64) ? -64 : ((s_delta_raw > 64) ? 64 : s_delta_raw);
    int new_shift = (cta_hmax == 0u) ? s_delta : ((old_shift > s_delta) ? old_shift : s_delta);
    const int rshift0 = (new_shift > old_shift) ? (new_shift - old_shift) : 0;
    const uint32_t h_scaled_max = (rshift0 >= 32) ? 0u : (cta_hmax >> rshift0);
    if (h_scaled_max > 0x1FFFFFFFu) {
        new_shift = (new_shift < 64) ? (new_shift + 1) : 64;
    }
    const int rshift = (new_shift > old_shift) ? (new_shift - old_shift) : 0;
    const float inv_pow2 = pow2_i32_exact(-new_shift);
    const float pow2_new = pow2_i32_exact(new_shift);
    if (tid == 0) {
        d_h_shift[row] = static_cast<int8_t>(new_shift);
    }

    // Pass 2: associative int32 IADD update + 1-warp-per-128-group UE8M7 cast + BlockQ81Pre.
    for (int base = 0; base < total_steps; base += Policy::kThreads) {
        const int vi = base + tid;
        const bool valid = (vi < vec_n);
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t lmax_u = 0u;
        if (valid) {
            const float4 xv = x_row[vi];
            const float4 bv = (bias != nullptr) ? bias[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int4 hv = h_row[vi];
            const int32_t ox = (rshift >= 31) ? 0 : (hv.x >> rshift);
            const int32_t oy = (rshift >= 31) ? 0 : (hv.y >> rshift);
            const int32_t oz = (rshift >= 31) ? 0 : (hv.z >> rshift);
            const int32_t ow = (rshift >= 31) ? 0 : (hv.w >> rshift);
            const int32_t nx = ox + q_delta_magic(xv.x + bv.x, inv_pow2);
            const int32_t ny = oy + q_delta_magic(xv.y + bv.y, inv_pow2);
            const int32_t nz = oz + q_delta_magic(xv.z + bv.z, inv_pow2);
            const int32_t nw = ow + q_delta_magic(xv.w + bv.w, inv_pow2);
            h_row[vi] = make_int4(nx, ny, nz, nw);
            fv = make_float4(
                static_cast<float>(nx) * pow2_new,
                static_cast<float>(ny) * pow2_new,
                static_cast<float>(nz) * pow2_new,
                static_cast<float>(nw) * pow2_new
            );
            lmax_u = absmax_bits_u32(lmax_u, fv.x);
            lmax_u = absmax_bits_u32(lmax_u, fv.y);
            lmax_u = absmax_bits_u32(lmax_u, fv.z);
            lmax_u = absmax_bits_u32(lmax_u, fv.w);
        }
        const float gmax128 = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc128 = f32_to_ue8m7(gmax128 * (1.0f / 127.0f));
        const float sc128_f = ue8m7_to_f32(sc128);
        const float inv_sc128 = (sc128_f > 1e-38f) ? fast_rcp_f32(sc128_f) : 0.0f;
        const int grp128 = vi >> 5;
        if (lane == 0 && grp128 < n_grp128) {
            y_scales[static_cast<size_t>(row) * static_cast<size_t>(n_grp128) + static_cast<size_t>(grp128)] = sc128;
        }
        if (valid) {
            int32_t dummy_sum = 0;
            y_row[vi] = quant_f32x4_to_s8x4_sum(fv.x, fv.y, fv.z, fv.w, inv_sc128, dummy_sum);
        }
        if (y_q8_1_dm != nullptr) {
            uint32_t bmax_u = lmax_u;
            bmax_u = max(bmax_u, __shfl_xor_sync(0xFFFFFFFFu, bmax_u, 4));
            bmax_u = max(bmax_u, __shfl_xor_sync(0xFFFFFFFFu, bmax_u, 2));
            bmax_u = max(bmax_u, __shfl_xor_sync(0xFFFFFFFFu, bmax_u, 1));
            const float bmax = __uint_as_float(bmax_u);
            const float xd = bmax * (1.0f / 127.0f);
            const float inv_xd = (bmax > 1e-30f) ? (127.0f * fast_rcp_f32(bmax)) : 0.0f;
            int32_t lsum = 0;
            if (valid) {
                (void)quant_f32x4_to_s8x4_sum(fv.x, fv.y, fv.z, fv.w, inv_xd, lsum);
            }
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 4);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
            const int blk32 = vi >> 3;
            if ((lane & 7) == 0 && blk32 < n_blk32) {
                y_q8_1_dm[static_cast<size_t>(row) * static_cast<size_t>(n_blk32) + static_cast<size_t>(blk32)] =
                    make_block_q8_1_pre(lsum, xd);
            }
        }
    }
}
// @section:end epi_residual_bias_cast

// @section:begin epi_rhad256_quant
template <typename Policy>
__device__ __forceinline__ void rhad256_quant_reg_impl(
    const float4* __restrict__ x_in,
    uint2* __restrict__ y_q_u2,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-256-block quantization scale vector [n_rows]; 4*n_rows bytes)
    float* __restrict__ y_scale,
    int n_rows
) {
    // Pure-register randomized Hadamard-256 (0 B SMEM, 0 barriers, <=32 regs, NaN-safe REDUX.MAX).
    // 1 warp processes one 256-element block (8 floats/lane -> bent sign + 8-stage FP32 butterfly -> packed int8x8).
    // Keeping butterflies & *0.0625f in FP32 (with mx > 1e-12f) avoids the half2 WHT *0.0625h subnormal collapse
    // (0x0001..0x000a loses 8/10 rows in half2 unless FP32-prescaled when mx < 1e-2f).
    const int lane = static_cast<int>(threadIdx.x) & 31, warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + warp_id;
    if (row >= n_rows) return;

    const float4* src = x_in + static_cast<size_t>(row) * 64u;
    const float4 a = src[lane * 2 + 0];
    const float4 b = src[lane * 2 + 1];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};

    constexpr uint64_t kBentSign = 0x8777788878887888ULL;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int bit = (lane * 2 + (i >> 2)) & 63;
        if ((kBentSign >> bit) & 1ULL) {
            v[i] = -v[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float x = v[i], y = v[i + 1];
        v[i] = x + y;
        v[i + 1] = x - y;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float x0 = v[i], x1 = v[i + 1], y0 = v[i + 2], y1 = v[i + 3];
        v[i] = x0 + y0;
        v[i + 2] = x0 - y0;
        v[i + 1] = x1 + y1;
        v[i + 3] = x1 - y1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = v[i], y = v[i + 4];
        v[i] = x + y;
        v[i + 4] = x - y;
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float sign = (lane & s) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = fmaf(sign, v[i], peer);
        }
    }

    constexpr float kInvSqrt256 = 0.0625f;
    uint32_t um = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= kInvSqrt256;
        um = absmax_bits_u32(um, v[i]);
    }
    um = warp_reduce_absmax_nan_u32(um);
    const float mx = __uint_as_float(um);
    const float inv_s = (mx > 1e-12f) ? __fdividef(127.0f, mx) : 0.0f;
    const uint32_t p0 = quant_f32x4_to_s8x4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t p1 = quant_f32x4_to_s8x4(v[4], v[5], v[6], v[7], inv_s);
    uint2* dst = y_q_u2 + static_cast<size_t>(row) * 32u;
    dst[lane] = make_uint2(p0, p1);
    if (lane == 0) {
        y_scale[row] = mx * __fdividef(1.0f, 127.0f);
    }
}
// @section:end epi_rhad256_quant

// @section:begin epi_rowstats_regcache
__device__ __forceinline__ float rowstats_sum_u4_f16(uint4 u) {
    const float x0 = f16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
    const float x1 = f16_bits_to_f32(static_cast<uint16_t>(u.x >> 16u));
    const float x2 = f16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
    const float x3 = f16_bits_to_f32(static_cast<uint16_t>(u.y >> 16u));
    const float x4 = f16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
    const float x5 = f16_bits_to_f32(static_cast<uint16_t>(u.z >> 16u));
    const float x6 = f16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
    const float x7 = f16_bits_to_f32(static_cast<uint16_t>(u.w >> 16u));
    return ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
}

__device__ __forceinline__ float rowstats_var_u4_f16(uint4 u, float mu) {
    const float d0 = f16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)) - mu;
    const float d1 = f16_bits_to_f32(static_cast<uint16_t>(u.x >> 16u)) - mu;
    const float d2 = f16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)) - mu;
    const float d3 = f16_bits_to_f32(static_cast<uint16_t>(u.y >> 16u)) - mu;
    const float d4 = f16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu)) - mu;
    const float d5 = f16_bits_to_f32(static_cast<uint16_t>(u.z >> 16u)) - mu;
    const float d6 = f16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu)) - mu;
    const float d7 = f16_bits_to_f32(static_cast<uint16_t>(u.w >> 16u)) - mu;
    return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
}

template <typename Policy>
__device__ __forceinline__ void rowstats_regcache_impl(
    const uint4* __restrict__ x_f16_u4,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row mean vector [n_rows] output; 4*n_rows bytes)
    float* __restrict__ out_mean,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row inverse-std vector [n_rows] output; 4*n_rows bytes)
    float* __restrict__ out_inv_std,
    int n_rows,
    int c_dim,
    float eps
) {
    // 1-pass uint4 scalar register-cached row mean + inv_std for C <= 512 (C % 8 == 0, 0 B SMEM, 0 barriers, <=32 regs).
    const int lane = static_cast<int>(threadIdx.x) & 31, warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + warp_id;
    if (row >= n_rows) return;

    const int n_vec = c_dim >> 3;  // 8 uint16 FP16 elements per uint4
    const uint4* src = x_f16_u4 + static_cast<size_t>(row) * static_cast<size_t>(n_vec);
    const bool has0 = (lane < n_vec);
    const bool has1 = ((lane + 32) < n_vec);
    const uint4 v0 = has0 ? src[lane] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 v1 = has1 ? src[lane + 32] : make_uint4(0u, 0u, 0u, 0u);

    const float s0 = has0 ? rowstats_sum_u4_f16(v0) : 0.0f;
    const float s1 = has1 ? rowstats_sum_u4_f16(v1) : 0.0f;
    const float sum = warp_sum_f32(s0 + s1);
    const float inv_c = __fdividef(1.0f, static_cast<float>(c_dim));
    const float mu = sum * inv_c;

    const float q0 = has0 ? rowstats_var_u4_f16(v0, mu) : 0.0f;
    const float q1 = has1 ? rowstats_var_u4_f16(v1, mu) : 0.0f;
    const float var = warp_sum_f32(q0 + q1);
    if (lane == 0) {
        out_mean[row] = mu;
        out_inv_std[row] = rsqrtf(var * inv_c + eps);
    }
}
// @section:end epi_rowstats_regcache

// @section:begin epi_ue8m7_to_row_i8
__device__ __forceinline__ float4 ue8m7_row_load_f4(
    const uint32_t* x_row, const uint16_t* s_row, int idx
) {
    return dequant_i8x4_to_f32x4(x_row[idx], ue8m7_to_f32(s_row[idx >> 5]));
}

template <typename Policy>
__device__ __forceinline__ void ue8m7_to_row_i8_impl(
    const uint32_t* __restrict__ x_q_in,
    const uint16_t* __restrict__ x_scales_in,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int32_t* __restrict__ y_sum,
    int n_rows,
    int d_dim
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int vec_n = d_dim >> 2;
    const int n_grp = (vec_n + 31) >> 5;
    const int num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    const uint32_t* x_row = x_q_in + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    const uint16_t* s_row = x_scales_in + static_cast<size_t>(row) * static_cast<size_t>(n_grp);
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);

    __shared__ uint32_t s_max[kWarps];
    __shared__ int32_t s_sum[kWarps];

    uint32_t local_max_u = 0u;
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        if (i < vec_n) local_max_u = absmax_f4_u32(local_max_u, ue8m7_row_load_f4(x_row, s_row, i));
    }
    const float cta_max = epi_cta_absmax_f32<kWarps>(s_max, local_max_u, warp_id, lane);
    const float eff_scale = cta_max * __fdividef(1.0f, 127.0f);
    const float inv_scale = (cta_max > 1e-30f) ? __fdividef(127.0f, cta_max) : 0.0f;
    if (tid == 0) y_scale[row] = eff_scale;

    int32_t local_sum = 0;
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        if (i < vec_n) {
            const float4 xv = ue8m7_row_load_f4(x_row, s_row, i);
            y_row[i] = quant_f32x4_to_s8x4_sum(xv.x, xv.y, xv.z, xv.w, inv_scale, local_sum);
        }
    }
    if (y_sum != nullptr) {
        epi_cta_sum_i32<kWarps>(s_sum, y_sum, row, local_sum, tid, warp_id, lane);
    }
}
// @section:end epi_ue8m7_to_row_i8

}  // namespace gpu_triage_cg
