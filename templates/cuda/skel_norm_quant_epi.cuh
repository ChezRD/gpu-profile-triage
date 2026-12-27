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

// @section:begin epi_rmsnorm_quant
struct EpiOp_rmsnorm_quant {
    static constexpr bool kNeedsRms = true;
    static constexpr bool kRowIndexedW = false;

    __device__ __forceinline__ static float reduce_sum(float v) {
        return warp_sum_f32(v);
    }

    __device__ __forceinline__ static float4 eval_vec(
        const float4* x_row, const float4* w_row, int idx, int /*lane*/, bool active, float& sum_sq
    ) {
        if (!active) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const float4 xv = x_row[idx];
        const float4 wv = w_row[idx];
        sum_sq = fmaf(xv.x, xv.x, sum_sq);
        sum_sq = fmaf(xv.y, xv.y, sum_sq);
        sum_sq = fmaf(xv.z, xv.z, sum_sq);
        sum_sq = fmaf(xv.w, xv.w, sum_sq);
        return make_float4(xv.x * wv.x, xv.y * wv.y, xv.z * wv.z, xv.w * wv.w);
    }
};
// @section:end epi_rmsnorm_quant

// @section:begin epi_rmsnorm_fwht_quant
struct EpiOp_rmsnorm_fwht_quant {
    static constexpr bool kNeedsRms = true;
    static constexpr bool kRowIndexedW = false;

    __device__ __forceinline__ static float reduce_sum(float v) {
        return warp_sum_f32(v);
    }

    __device__ __forceinline__ static float4 eval_vec(
        const float4* x_row, const float4* w_row, int idx, int lane, bool active, float& sum_sq
    ) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const float4 xv = x_row[idx];
            const float4 wv = w_row[idx];
            sum_sq = fmaf(xv.x, xv.x, sum_sq);
            sum_sq = fmaf(xv.y, xv.y, sum_sq);
            sum_sq = fmaf(xv.z, xv.z, sum_sq);
            sum_sq = fmaf(xv.w, xv.w, sum_sq);
            v0 = xv.x * wv.x;
            v1 = xv.y * wv.y;
            v2 = xv.z * wv.z;
            v3 = xv.w * wv.w;
        }
        fwht128_warp_inplace(v0, v1, v2, v3, lane);
        return make_float4(v0, v1, v2, v3);
    }
};
// @section:end epi_rmsnorm_fwht_quant

// @section:begin epi_swiglu_quant
struct EpiOp_swiglu_quant {
    static constexpr bool kNeedsRms = false;
    static constexpr bool kRowIndexedW = true;

    __device__ __forceinline__ static float reduce_sum(float /*v*/) {
        return 0.0f;
    }

    __device__ __forceinline__ static float4 eval_vec(
        const float4* x_row, const float4* w_row, int idx, int /*lane*/, bool active, float& /*sum_sq*/
    ) {
        if (!active) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const float4 gv = x_row[idx];
        const float4 uv = w_row[idx];
        return make_float4(
            fast_silu_f32(gv.x) * uv.x,
            fast_silu_f32(gv.y) * uv.y,
            fast_silu_f32(gv.z) * uv.z,
            fast_silu_f32(gv.w) * uv.w
        );
    }
};
// @section:end epi_swiglu_quant

// @section:begin epi_silu_quant
struct EpiOp_silu_quant {
    static constexpr bool kNeedsRms = false;
    static constexpr bool kRowIndexedW = false;

    __device__ __forceinline__ static float reduce_sum(float /*v*/) {
        return 0.0f;
    }

    __device__ __forceinline__ static float4 eval_vec(
        const float4* x_row, const float4* /*w_row*/, int idx, int /*lane*/, bool active, float& /*sum_sq*/
    ) {
        if (!active) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const float4 xv = x_row[idx];
        return make_float4(
            fast_silu_f32(xv.x),
            fast_silu_f32(xv.y),
            fast_silu_f32(xv.z),
            fast_silu_f32(xv.w)
        );
    }
};
// @section:end epi_silu_quant

// @section:begin epi_core
template <typename Policy, typename EpiOp>
__device__ __forceinline__ void norm_quant_epi_impl(
    const float4* __restrict__ x_in,
    const float4* __restrict__ w_or_up,
    uint32_t* __restrict__ y_q_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ y_scale,
    int n_rows,
    int d_dim,
    float eps
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) {
        return;
    }

    const int vec_n = d_dim >> 2;  // D / 4
    const int num_iters = (vec_n + Policy::kThreads - 1) / Policy::kThreads;
    const float4* x_row = x_in + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
    const float4* w_row = EpiOp::kRowIndexedW
        ? (w_or_up + static_cast<size_t>(row) * static_cast<size_t>(vec_n))
        : w_or_up;
    uint32_t* y_row = y_q_u32 + static_cast<size_t>(row) * static_cast<size_t>(vec_n);

    __shared__ float s_sum[kWarps];
    __shared__ float s_max[kWarps];

    float local_sum = 0.0f;
    float local_max = 0.0f;

    // Pass 1: thread-uniform loop counter for exact Faial UA modeling and full-warp FWHT_128.
    for (int iter = 0; iter < num_iters; ++iter) {
        const int i = iter * Policy::kThreads + tid;
        const bool active = (i < vec_n);
        const float4 val = EpiOp::eval_vec(x_row, w_row, i, lane, active, local_sum);
        if (active) {
            local_max = fmaxf(local_max, fabsf(val.x));
            local_max = fmaxf(local_max, fabsf(val.y));
            local_max = fmaxf(local_max, fabsf(val.z));
            local_max = fmaxf(local_max, fabsf(val.w));
        }
    }

    if constexpr (EpiOp::kNeedsRms) {
        const float wsum = EpiOp::reduce_sum(local_sum);
        if (lane == 0) {
            s_sum[warp_id] = wsum;
        }
    }
    const float wmax = warp_max_nonneg_f32(local_max);
    if (lane == 0) {
        s_max[warp_id] = wmax;
    }
    __syncthreads();

    float cta_sum = 0.0f;
    float cta_max = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if constexpr (EpiOp::kNeedsRms) {
            cta_sum += s_sum[w];
        }
        cta_max = fmaxf(cta_max, s_max[w]);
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
        const float4 val = EpiOp::eval_vec(x_row, w_row, i, lane, active, dummy_sum);
        if (active) {
            y_row[i] = quant_f32x4_to_s8x4(val.x, val.y, val.z, val.w, quant_mul);
        }
    }
}
// @section:end epi_core

}  // namespace gpu_triage_cg
