#pragma once
// Canonical Policy parameterized Certified LM-Head Screen & Exact Bound-and-Recheck Argmax skeleton.
// Guarantees:
//   - `q8_cert`: exact Cauchy-Schwarz upper-bound pruning (`w_bound[v] * x_norm < seed_best` skips full K-loop),
//     followed by exact Q8_0P dp4a + 0-I2F 0x4B400000 dot product and deterministic per-CTA argmax (0 float atomics)
//   - `bitplane_screen`: 4-bit MSB coarse vocab score + residual Cauchy-Schwarz bound emitting packed uint32_t
//     candidate bitmask via `__ballot_sync` (0 atomics, 0 SMEM, 0 BAR.SYNC, 1.0x coalesced stores)
//   - 0 B stack frame, <= 64 regs/thread, 0 BC proven by faial

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin lm_head_q8_cert
template <typename Policy>
__device__ __forceinline__ void lm_head_q8_cert_impl(
    const uint4* __restrict__ w_q_u4,
    const uint16_t* __restrict__ w_scales_f16,
    const float* __restrict__ w_row_bound,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scales,
    const float* __restrict__ seed_best_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-CTA best vocab logit [gridDim.x] for deterministic stage-2 argmax; 4*G bytes)
    float* __restrict__ out_cta_val,
    int32_t* __restrict__ out_cta_idx,
    int vocab_size,
    int k_dim,
    float x_norm
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kRowsPerCta = Policy::kRowsPerCta;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int row_base = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int num_blocks = k_dim >> 5;
    const int num_steps = (num_blocks + 15) >> 4;
    const int half = lane & 1;
    const int lane_blk = lane >> 1;

    const float seed_best = seed_best_ptr[0];
    float best_val = -1e30f;
    int32_t best_idx = vocab_size;

    const int row_iters = (kRowsPerCta + kWarps - 1) / kWarps;
    for (int ri = 0; ri < row_iters; ++ri) {
        const int v = row_base + ri * kWarps + warp_id;
        if (v < vocab_size) {
            const float ub = w_row_bound[v] * x_norm;
            if (ub >= seed_best && ub >= best_val) {
                float acc = 0.0f;
                for (int step = 0; step < num_steps; ++step) {
                    const int b = step * 16 + lane_blk;
                    if (b < num_blocks) {
                        const uint4 xv = x_q_u4[b * 2 + half];
                        const float xs = x_scales[b];
                        const int blk_idx = v * num_blocks + b;
                        const uint4 wv = ldg_ef_u4(w_q_u4 + blk_idx * 2 + half);
                        const float ws = f16_bits_to_f32(w_scales_f16[blk_idx]);
                        int32_t isum = dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(xv.x), 0);
                        isum = dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(xv.y), isum);
                        isum = dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(xv.z), isum);
                        isum = dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(xv.w), isum);
                        acc = fmaf(i2f_magic(isum), ws * xs, acc);
                    }
                }
                const float score = warp_sum_f32(acc);
                if (score > best_val || (score == best_val && v < best_idx)) {
                    best_val = score;
                    best_idx = v;
                }
            }
        }
    }

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    if (lane == 0) {
        s_val[warp_id] = best_val;
        s_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float cta_v = -1e30f;
        int32_t cta_i = vocab_size;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float wv = s_val[w];
            const int32_t wi = s_idx[w];
            if (wv > cta_v || (wv == cta_v && wi < cta_i)) {
                cta_v = wv;
                cta_i = wi;
            }
        }
        out_cta_val[blockIdx.x] = cta_v;
        out_cta_idx[blockIdx.x] = cta_i;
    }
}
// @section:end lm_head_q8_cert

// @section:begin lm_head_bitplane_screen
template <typename Policy>
__device__ __forceinline__ void lm_head_bitplane_screen_impl(
    const uint4* __restrict__ w_msb4_u4,
    const uint16_t* __restrict__ w_scales_f16,
    const float* __restrict__ w_resid_bound,
    const uint4* __restrict__ x_q_u4,
    const float* __restrict__ x_scales,
    const float* __restrict__ seed_best_ptr,
    uint32_t* __restrict__ out_keep_bits,
    int vocab_size,
    int k_dim,
    float x_norm
) {
    // 1 warp processes 32 vocab rows concurrently via packed 4-bit MSB coarse weights + residual Cauchy-Schwarz bound.
    // Zero SMEM, zero BAR.SYNC, zero atomics: writes 1 uint32_t candidate bitmask per 32 vocab rows.
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int warp_idx = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int v = warp_idx * 32 + lane;
    const int num_blocks = k_dim >> 5;
    const float seed_best = seed_best_ptr[0];

    bool keep = false;
    if (v < vocab_size) {
        float score_hi = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            // FlatK16B [K/32, V] layout: stride-1 coalesced uint4 loads across 32 lanes + warp-uniform x broadcast.
            const size_t flat_idx = static_cast<size_t>(b) * static_cast<size_t>(vocab_size) + static_cast<size_t>(v);
            const uint4 wv = ldg_ef_u4(w_msb4_u4 + flat_idx);
            const uint4 xv0 = x_q_u4[b * 2 + 0];
            const uint4 xv1 = x_q_u4[b * 2 + 1];
            const float sc = f16_bits_to_f32(w_scales_f16[flat_idx]) * x_scales[b];
            int32_t isum = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 0u), static_cast<int32_t>(xv0.x), 0);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 0u), static_cast<int32_t>(xv0.y), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 0u), static_cast<int32_t>(xv0.z), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.w, 0u), static_cast<int32_t>(xv0.w), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.x, 4u), static_cast<int32_t>(xv1.x), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.y, 4u), static_cast<int32_t>(xv1.y), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.z, 4u), static_cast<int32_t>(xv1.z), isum);
            isum = dp4a_s8(q4_nibbles_to_s8x4(wv.w, 4u), static_cast<int32_t>(xv1.w), isum);
            score_hi = fmaf(i2f_magic(isum), sc, score_hi);
        }
        const float upper_bound = fmaf(w_resid_bound[v], x_norm, score_hi);
        keep = (upper_bound >= seed_best);
    }

    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (lane == 0 && (warp_idx * 32) < vocab_size) {
        out_keep_bits[warp_idx] = mask;
    }
}
// @section:end lm_head_bitplane_screen

}  // namespace gpu_triage_cg
