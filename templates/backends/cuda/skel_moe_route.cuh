#pragma once
// Canonical Policy parameterized MoE Top-K Router & Lock-Free 2-Ballot Dedup skeleton.
// Guarantees:
//   - 0 BAR.SYNC and 0 B SMEM (100% warp-register collectives -> 0 BC, DRF=PASS)
//   - Deterministic tie-breaking by lowest expert ID across all warps
//   - Supports topk_softmax, topk_sigmoid (single-MUFU tanh.approx), and lock-free 2-ballot dedup
//   - 0 B stack frame, <= 64 regs/thread

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin moe_topk_shared
template <typename Policy, typename ScoreOp>
__device__ __forceinline__ void moe_route_topk_exec(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_zero_weight,
    int n_tokens,
    int n_experts,
    int n_compute_experts
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kTopK = Policy::kTopK;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp_id = tid >> 5;
    const int tok = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    if (tok >= n_tokens) return;
    const float* row = logits + static_cast<size_t>(tok) * static_cast<size_t>(n_experts);
    const int e_iters = (n_experts + 31) >> 5;
    int32_t sel_id[kTopK];
    float sel_v[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best_s = -1e30f;
        float best_raw = 0.0f;
        int32_t best_e = n_experts;
        for (int it = 0; it < e_iters; ++it) {
            const int e = it * 32 + lane;
            if (e < n_experts) {
                bool taken = false;
#pragma unroll
                for (int p = 0; p < k; ++p) {
                    if (sel_id[p] == e) taken = true;
                }
                if (!taken) {
                    const float raw_v = ScoreOp::score(row[e]);
                    const float sel_s = router_bias ? (raw_v + router_bias[e]) : raw_v;
                    if (sel_s > best_s || (sel_s == best_s && e < best_e)) {
                        best_s = sel_s;
                        best_raw = raw_v;
                        best_e = e;
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            const float oraw = __shfl_xor_sync(0xFFFFFFFFu, best_raw, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_raw = oraw;
                best_e = oe;
            }
        }
        sel_id[k] = best_e;
        sel_v[k] = best_raw;
    }
    if (lane == 0) {
        ScoreOp::template store<kTopK>(
            out_ids + static_cast<size_t>(tok) * kTopK,
            out_weights + static_cast<size_t>(tok) * kTopK,
            out_zero_weight ? (out_zero_weight + tok) : nullptr,
            sel_id,
            sel_v,
            n_compute_experts
        );
    }
}
// @section:end moe_topk_shared

// @section:begin moe_topk_softmax
struct MoeScoreSoftmax {
    __device__ __forceinline__ static float score(float x) { return x; }
    template <int kTopK>
    __device__ __forceinline__ static void store(
        int32_t* ids_row, float* w_row, float*, const int32_t sel_id[kTopK], const float sel_v[kTopK], int
    ) {
        const float row_max = sel_v[0];
        float sel_w[kTopK], topk_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            sel_w[k] = fast_exp_cody_waite(sel_v[k] - row_max);
            topk_sum += sel_w[k];
        }
        const float renorm = (topk_sum > 1e-30f) ? __fdividef(1.0f, topk_sum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            ids_row[k] = sel_id[k];
            w_row[k] = sel_w[k] * renorm;
        }
    }
};

template <typename Policy>
__device__ __forceinline__ void moe_route_topk_softmax_impl(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D/compact MoE top-K router weights [n_tokens, kTopK] consumed by dispatch; 4*T*K bytes)
    float* __restrict__ out_weights, int n_tokens, int n_experts
) {
    moe_route_topk_exec<Policy, MoeScoreSoftmax>(logits, nullptr, out_ids, out_weights, nullptr, n_tokens, n_experts, n_experts);
}
// @section:end moe_topk_softmax

// @section:begin moe_score_sigmoid
struct MoeScoreSigmoid {
    __device__ __forceinline__ static float score(float x) { return fast_sigmoid_f32(x); }
    template <int kTopK>
    __device__ __forceinline__ static void store(
        int32_t* ids_row, float* w_row, float* zero_dst, const int32_t sel_id[kTopK], const float sel_v[kTopK], int n_compute_experts
    ) {
        float topk_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) topk_sum += sel_v[k];
        const float renorm = (topk_sum > 1e-30f) ? __fdividef(1.0f, topk_sum) : 0.0f;
        float zero_w = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const float wk = sel_v[k] * renorm;
            if (sel_id[k] >= n_compute_experts) {
                ids_row[k] = -1;
                w_row[k] = 0.0f;
                zero_w += wk;
            } else {
                ids_row[k] = sel_id[k];
                w_row[k] = wk;
            }
        }
        if (zero_dst) zero_dst[0] = zero_w;
    }
};
// @section:end moe_score_sigmoid

// @section:begin moe_topk_sigmoid
template <typename Policy>
__device__ __forceinline__ void moe_route_topk_sigmoid_impl(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D/compact MoE top-K router weights [n_tokens, kTopK] consumed by dispatch; 4*T*K bytes)
    float* __restrict__ out_weights, int n_tokens, int n_experts
) {
    moe_route_topk_exec<Policy, MoeScoreSigmoid>(logits, nullptr, out_ids, out_weights, nullptr, n_tokens, n_experts, n_experts);
}
// @section:end moe_topk_sigmoid

// @section:begin moe_topk_bias_zero_expert
template <typename Policy>
__device__ __forceinline__ void moe_route_topk_bias_zero_expert_impl(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ out_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=MoE top-K router weights [n_tokens, kTopK] with unbiased sigmoid renormalization; 4*T*K bytes)
    float* __restrict__ out_weights,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D Zero-Computation Expert accumulated identity pass-through weight [n_tokens]; 4*T bytes)
    float* __restrict__ out_zero_weight,
    int n_tokens,
    int n_total_experts,
    int n_compute_experts
) {
    // DeepSeek aux-loss-free bias routing + LongCat-Flash Zero-Computation Experts (id >= n_compute_experts -> -1 skip).
    moe_route_topk_exec<Policy, MoeScoreSigmoid>(
        logits, router_bias, out_ids, out_weights, out_zero_weight, n_tokens, n_total_experts, n_compute_experts
    );
}
// @section:end moe_topk_bias_zero_expert

// @section:begin moe_route_dedup_ballot
template <typename Policy>
__device__ __forceinline__ void moe_route_dedup_ballot_impl(
    const int32_t* __restrict__ route_ids,
    int32_t* __restrict__ unique_experts,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ unique_count,
    int n_routes
) {
    // Single-warp lock-free 2-ballot deduplication for small decode/spec batches (n_routes <= 32).
    // Zero SMEM, zero BAR.SYNC, zero global atomics: exact order-preserving unique expert list + multiplicity.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (static_cast<int>(blockIdx.x) != 0 || static_cast<int>(threadIdx.x) >= 32) {
        return;
    }

    const bool valid = (lane < n_routes);
    const int32_t my_e = valid ? route_ids[lane] : -1;
    uint32_t first_mask = 0u;
    int32_t my_count = 0;

    // Warp-uniform ballot scan over all 32 lanes (never calls __ballot_sync inside divergent branch).
#pragma unroll
    for (int src = 0; src < 32; ++src) {
        const int32_t cand = __shfl_sync(0xFFFFFFFFu, my_e, src);
        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, valid && cand >= 0 && my_e == cand);
        if (eq_mask != 0u) {
            const int leader = __ffs(static_cast<int>(eq_mask)) - 1;
            if (leader == src) {
                first_mask |= (1u << src);
                if (lane == src) {
                    my_count = __popc(eq_mask);
                }
            }
        }
    }

    // Single-writer lane-0 compaction (0 SMEM, 0 atomics, formally DRF-provable without __popc scatter).
    int n_uniq = 0;
#pragma unroll
    for (int src = 0; src < 32; ++src) {
        const int32_t e_s = __shfl_sync(0xFFFFFFFFu, my_e, src);
        const int32_t c_s = __shfl_sync(0xFFFFFFFFu, my_count, src);
        if (lane == 0 && (((first_mask >> src) & 1u) != 0u)) {
            unique_experts[n_uniq] = e_s;
            expert_counts[n_uniq] = c_s;
            ++n_uniq;
        }
    }
    if (lane == 0) {
        unique_count[0] = n_uniq;
    }
}
// @section:end moe_route_dedup_ballot

}  // namespace gpu_triage_cg
