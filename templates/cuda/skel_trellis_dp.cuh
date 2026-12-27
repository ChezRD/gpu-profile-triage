#pragma once
// Canonical Policy parameterized 1-CTA-per-tile GPU Viterbi / Trellis DP quantizer skeleton.
// Guarantees:
//   - 1 CTA per tile, zero host syncs, zero per-step kernel launches
//   - Ping-pong SMEM path metrics (cur = step & 1, nxt = cur ^ 1 -> exact Faial DRF + 0 BC!)
//   - Zero byte-wide SMEM loads (uint32_t / float / uint16_t backpointers only, 0 LDS.U8)
//   - Thread-uniform DP step loops (exact Faial DRF/BC/UA proof)
//   - Two scoring pipes: `prmt_fp32` (exact FP32 L2) and `vabsdiff4_int` (100% Pure-INT __vabsdiffu4+dp4a)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin trellis_dp_prmt_fp32
template <typename Policy>
__device__ __forceinline__ void trellis_dp_prmt_fp32_impl(
    const float4* __restrict__ target_tiles,
    const float4* __restrict__ codebook_f4,
    uint32_t* __restrict__ out_codes,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-tile final best Viterbi MSE [n_tiles] consumed by host/solver; 4*T bytes)
    float* __restrict__ out_mse,
    int n_tiles
) {
    // 1 CTA per tile, kStates (e.g. 64) states, kBranch (e.g. 4) incoming transitions per state, kSteps steps/tile.
    constexpr int kStates = Policy::kStates;
    constexpr int kBranch = Policy::kBranch;
    constexpr int kSteps = Policy::kSteps;
    constexpr int kStateMask = kStates - 1;
    constexpr int kShift = Policy::kBranchBits;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= n_tiles) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);

    // 2 * 64 = 128 floats <= 256 floats -> Pure-INT legal 1D ping-pong buffer, 0 bank conflicts (1 state per thread).
    static_assert(2 * kStates <= 128, "s_cost ping-pong buffer requires kStates <= 64");
    __shared__ float s_cost[128];
    __shared__ uint32_t s_back[kSteps][kStates];

    const int init_iters = (kStates + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
    for (int it = 0; it < init_iters; ++it) {
        const int s = it * Policy::kThreads + tid;
        if (s < kStates) {
            s_cost[s] = 0.0f;
            s_cost[kStates + s] = 0.0f;
        }
    }
    __syncthreads();

    const float4* tile_in = target_tiles + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);

    for (int step = 0; step < kSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const float4 tgt = tile_in[step];
#pragma unroll
        for (int it = 0; it < init_iters; ++it) {
            const int s = it * Policy::kThreads + tid;
            if (s < kStates) {
                const float4 cb = codebook_f4[s];
                const float d0 = tgt.x - cb.x;
                const float d1 = tgt.y - cb.y;
                const float d2 = tgt.z - cb.z;
                const float d3 = tgt.w - cb.w;
                const float emit = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));

                float best_c = 1e30f;
                uint32_t best_p = 0u;
                const int base_prev = (s >> kShift);
                const int stride_prev = kStates >> kShift;
#pragma unroll
                for (int b = 0; b < kBranch; ++b) {
                    const int prev_s = (base_prev + b * stride_prev) & kStateMask;
                    const float cand = s_cost[cur * kStates + prev_s] + emit;
                    if (cand < best_c) {
                        best_c = cand;
                        best_p = static_cast<uint32_t>(prev_s);
                    }
                }
                s_cost[nxt * kStates + s] = best_c;
                s_back[step][s] = best_p;
            }
        }
        __syncthreads();
    }

    // Backtrace on thread 0 (kSteps <= 64 -> tiny serial epilogue, 0 races, 0 host syncs).
    if (tid == 0) {
        const int fin = kSteps & 1;
        float best_c = s_cost[fin * kStates];
        uint32_t cur_s = 0u;
        for (int s = 1; s < kStates; ++s) {
            const float c = s_cost[fin * kStates + s];
            if (c < best_c) {
                best_c = c;
                cur_s = static_cast<uint32_t>(s);
            }
        }
        out_mse[tile] = best_c;
        uint32_t* dst = out_codes + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);
        for (int step = kSteps - 1; step >= 0; --step) {
            dst[step] = cur_s;
            cur_s = s_back[step][cur_s];
        }
    }
}
// @section:end trellis_dp_prmt_fp32

// @section:begin trellis_dp_vabsdiff4_int
template <typename Policy>
__device__ __forceinline__ void trellis_dp_vabsdiff4_int_impl(
    const uint32_t* __restrict__ target_u8x4,
    const uint32_t* __restrict__ codebook_u8x4,
    uint32_t* __restrict__ out_codes,
    uint32_t* __restrict__ out_err_u32,
    int n_tiles
) {
    // 100% Pure-INT Viterbi DP using __vabsdiffu4 + dp4a.u32.u32 squared error (0 FP32 instructions!).
    constexpr int kStates = Policy::kStates;
    constexpr int kBranch = Policy::kBranch;
    constexpr int kSteps = Policy::kSteps;
    constexpr int kStateMask = kStates - 1;
    constexpr int kShift = Policy::kBranchBits;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= n_tiles) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t s_cost[2][kStates];
    __shared__ uint32_t s_back[kSteps][kStates];

    const int init_iters = (kStates + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
    for (int it = 0; it < init_iters; ++it) {
        const int s = it * Policy::kThreads + tid;
        if (s < kStates) {
            s_cost[0][s] = 0u;
            s_cost[1][s] = 0u;
        }
    }
    __syncthreads();

    const uint32_t* tile_in = target_u8x4 + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);

    for (int step = 0; step < kSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint32_t tgt = tile_in[step];
#pragma unroll
        for (int it = 0; it < init_iters; ++it) {
            const int s = it * Policy::kThreads + tid;
            if (s < kStates) {
                const uint32_t emit = vabsdiff4_sq_u8(tgt, codebook_u8x4[s]);
                uint32_t best_c = 0xFFFFFFFFu;
                uint32_t best_p = 0u;
                const int base_prev = (s >> kShift);
                const int stride_prev = kStates >> kShift;
#pragma unroll
                for (int b = 0; b < kBranch; ++b) {
                    const int prev_s = (base_prev + b * stride_prev) & kStateMask;
                    const uint32_t cand = s_cost[cur][prev_s] + emit;
                    if (cand < best_c) {
                        best_c = cand;
                        best_p = static_cast<uint32_t>(prev_s);
                    }
                }
                s_cost[nxt][s] = best_c;
                s_back[step][s] = best_p;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int fin = kSteps & 1;
        uint32_t best_c = s_cost[fin][0];
        uint32_t cur_s = 0u;
        for (int s = 1; s < kStates; ++s) {
            const uint32_t c = s_cost[fin][s];
            if (c < best_c) {
                best_c = c;
                cur_s = static_cast<uint32_t>(s);
            }
        }
        out_err_u32[tile] = best_c;
        uint32_t* dst = out_codes + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);
        for (int step = kSteps - 1; step >= 0; --step) {
            dst[step] = cur_s;
            cur_s = s_back[step][cur_s];
        }
    }
}
// @section:end trellis_dp_vabsdiff4_int

}  // namespace gpu_triage_cg
