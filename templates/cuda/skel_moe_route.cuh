#pragma once
// Canonical Policy parameterized MoE Top-K Router & Lock-Free 2-Ballot Dedup skeleton.
// Guarantees:
//   - 0 BAR.SYNC and 0 B SMEM (100% warp-register collectives -> 0 BC, DRF=PASS)
//   - Deterministic tie-breaking by lowest expert ID across all warps
//   - Supports topk_softmax, topk_sigmoid (single-MUFU tanh.approx), and lock-free 2-ballot dedup
//   - 0 B stack frame, <= 64 regs/thread

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin moe_topk_softmax
template <typename Policy>
__device__ __forceinline__ void moe_route_topk_softmax_impl(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D/compact MoE top-K router weights [n_tokens, kTopK] consumed by dispatch; 4*T*K bytes)
    float* __restrict__ out_weights,
    int n_tokens,
    int n_experts
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kTopK = Policy::kTopK;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int tok = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    if (tok >= n_tokens) {
        return;
    }

    const float* row = logits + static_cast<size_t>(tok) * static_cast<size_t>(n_experts);
    const int e_iters = (n_experts + 31) >> 5;

    float lmax = -1e30f;
    for (int it = 0; it < e_iters; ++it) {
        const int e = it * 32 + lane;
        if (e < n_experts) {
            lmax = fmaxf(lmax, row[e]);
        }
    }
    const float row_max = warp_max_f32(lmax);

    float lsum = 0.0f;
    for (int it = 0; it < e_iters; ++it) {
        const int e = it * 32 + lane;
        if (e < n_experts) {
            lsum += __expf(row[e] - row_max);
        }
    }
    const float inv_sum = __fdividef(1.0f, warp_sum_f32(lsum) + 1e-30f);

    int32_t sel_id[kTopK];
    float sel_w[kTopK];
    float topk_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best_v = -1e30f;
        int32_t best_e = n_experts;
        for (int it = 0; it < e_iters; ++it) {
            const int e = it * 32 + lane;
            if (e < n_experts) {
                bool taken = false;
#pragma unroll
                for (int p = 0; p < k; ++p) {
                    if (sel_id[p] == e) {
                        taken = true;
                    }
                }
                if (!taken) {
                    const float pval = __expf(row[e] - row_max) * inv_sum;
                    if (pval > best_v || (pval == best_v && e < best_e)) {
                        best_v = pval;
                        best_e = e;
                    }
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        sel_id[k] = best_e;
        sel_w[k] = best_v;
        topk_sum += best_v;
    }

    const float renorm = (topk_sum > 1e-30f) ? __fdividef(1.0f, topk_sum) : 0.0f;
    if (lane == 0) {
        int32_t* ids_row = out_ids + static_cast<size_t>(tok) * kTopK;
        float* w_row = out_weights + static_cast<size_t>(tok) * kTopK;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            ids_row[k] = sel_id[k];
            w_row[k] = sel_w[k] * renorm;
        }
    }
}
// @section:end moe_topk_softmax

// @section:begin moe_topk_sigmoid
template <typename Policy>
__device__ __forceinline__ void moe_route_topk_sigmoid_impl(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D/compact MoE top-K router weights [n_tokens, kTopK] consumed by dispatch; 4*T*K bytes)
    float* __restrict__ out_weights,
    int n_tokens,
    int n_experts
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kTopK = Policy::kTopK;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int tok = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    if (tok >= n_tokens) {
        return;
    }

    const float* row = logits + static_cast<size_t>(tok) * static_cast<size_t>(n_experts);
    const int e_iters = (n_experts + 31) >> 5;

    int32_t sel_id[kTopK];
    float sel_w[kTopK];
    float topk_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float best_v = -1e30f;
        int32_t best_e = n_experts;
        for (int it = 0; it < e_iters; ++it) {
            const int e = it * 32 + lane;
            if (e < n_experts) {
                bool taken = false;
#pragma unroll
                for (int p = 0; p < k; ++p) {
                    if (sel_id[p] == e) {
                        taken = true;
                    }
                }
                if (!taken) {
                    const float pval = fast_sigmoid_f32(row[e]);
                    if (pval > best_v || (pval == best_v && e < best_e)) {
                        best_v = pval;
                        best_e = e;
                    }
                }
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        sel_id[k] = best_e;
        sel_w[k] = best_v;
        topk_sum += best_v;
    }

    const float renorm = (topk_sum > 1e-30f) ? __fdividef(1.0f, topk_sum) : 0.0f;
    if (lane == 0) {
        int32_t* ids_row = out_ids + static_cast<size_t>(tok) * kTopK;
        float* w_row = out_weights + static_cast<size_t>(tok) * kTopK;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            ids_row[k] = sel_id[k];
            w_row[k] = sel_w[k] * renorm;
        }
    }
}
// @section:end moe_topk_sigmoid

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
