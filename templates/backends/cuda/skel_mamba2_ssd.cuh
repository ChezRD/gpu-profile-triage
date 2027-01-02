#pragma once
// Mamba-2 Structured State-Space Duality (SSD) chunk scan (zero arch guards, zero SMEM float tiles, zero ATOM/RED).
// Each warp owns one d_head coordinate across chunks with d_state <= 128 held in 4 compile-time registers (0 B stack).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin mamba2_ssd_chunk_scan
// Chunked SSD recurrence over tiles of up to 16 tokens:
//   - Parallel warp inclusive scan computes intra-tile log-decay G[t] = sum_{u=0..t} dt_log_a[u].
//   - Inter-chunk contribution exp(G[t]) * dot(C_t, h_in) and intra-chunk contribution dot(C_t, h_intra_t)
//     are accumulated with a single chunk-state transition h_out = exp(G[end]) * h_in + h_intra_end.
//   - Runtime fail-closed on d_state > 128 (writes quiet NaN instead of silent stale output).
template <typename Policy>
__device__ __forceinline__ void mamba2_ssd_chunk_scan_impl(
    const float* __restrict__ x_in,
    const float* __restrict__ b_in,
    const float* __restrict__ c_in,
    const float* __restrict__ dt_log_a,
    const float* __restrict__ state_in,
    // FP32_BOUNDARY(reason=host_boundary, proof=Mamba-2 SSD chunk scan output [B, n_chunks, C, H, D_h] in FP32; 0 ATOM/RED)
    float* __restrict__ y_out,
    // FP32_BOUNDARY(reason=training_state, proof=Optional final SSD recurrent state [B, H, D_h, D_s] in FP32)
    float* __restrict__ state_out,
    // FP32_BOUNDARY(reason=training_state, proof=Optional per-chunk incoming state snapshots [B, n_chunks, H, D_h, D_s])
    float* __restrict__ chunk_states_out,
    int batch,
    int n_chunks,
    int chunk_size,
    int n_heads,
    int d_head,
    int d_state
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kSubTile = 16;
    const int bh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dh = static_cast<int>(blockIdx.y) * kWarps + wid;
    if (bh >= batch * n_heads || dh >= d_head || n_chunks <= 0 || chunk_size <= 0 || d_state <= 0) {
        return;
    }
    const int b = bh / n_heads;
    const int h = bh - b * n_heads;
    const size_t st_base = (static_cast<size_t>(bh) * static_cast<size_t>(d_head) + static_cast<size_t>(dh)) * static_cast<size_t>(d_state);

    if (d_state > 128) {
        const float qnan = __int_as_float(0x7fc00000);
        if (lane == 0) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const size_t seq_base = (static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch)) * static_cast<size_t>(chunk_size);
                for (int t = 0; t < chunk_size; ++t) {
                    const size_t th = (seq_base + static_cast<size_t>(t)) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
                    y_out[th * static_cast<size_t>(d_head) + static_cast<size_t>(dh)] = qnan;
                }
            }
        }
        if (state_out != nullptr) {
            for (int ds = lane; ds < d_state; ds += 32) {
                state_out[st_base + static_cast<size_t>(ds)] = qnan;
            }
        }
        if (chunk_states_out != nullptr) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const size_t cs_base = ((static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch)) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(d_head) * static_cast<size_t>(d_state)
                                     + static_cast<size_t>(dh) * static_cast<size_t>(d_state);
                for (int ds = lane; ds < d_state; ds += 32) {
                    chunk_states_out[cs_base + static_cast<size_t>(ds)] = qnan;
                }
            }
        }
        return;
    }

    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (state_in != nullptr) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ds = lane + k * 32;
            if (ds < d_state) {
                s_reg[k] = state_in[st_base + static_cast<size_t>(ds)];
            }
        }
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        if (chunk_states_out != nullptr) {
            const size_t cs_base = ((static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch)) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(d_head) * static_cast<size_t>(d_state)
                                 + static_cast<size_t>(dh) * static_cast<size_t>(d_state);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ds = lane + k * 32;
                if (ds < d_state) {
                    chunk_states_out[cs_base + static_cast<size_t>(ds)] = s_reg[k];
                }
            }
        }
        const size_t seq_base = (static_cast<size_t>(b) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch)) * static_cast<size_t>(chunk_size);
        for (int t0 = 0; t0 < chunk_size; t0 += kSubTile) {
            const int t_len = min(kSubTile, chunk_size - t0);
            float a_lane = 0.0f;
            float x_lane = 0.0f;
            // Warp-uniform token loads avoid strided 8x sector over-fetch; prefix scan and exp2 run in parallel across lanes.
            for (int u = 0; u < t_len; ++u) {
                const size_t th_u = (seq_base + static_cast<size_t>(t0 + u)) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
                const float a_u = dt_log_a[th_u];
                const float x_u = x_in[th_u * static_cast<size_t>(d_head) + static_cast<size_t>(dh)];
                if (lane == u) {
                    a_lane = a_u;
                    x_lane = x_u;
                }
            }
            float g_lane = a_lane;
#pragma unroll
            for (int off = 1; off < kSubTile; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFu, g_lane, off);
                if (lane >= off) {
                    g_lane += prev;
                }
            }
            const float dec_lane = (lane < t_len) ? fast_exp_cody_waite(a_lane) : 0.0f;
            const float exp_g_lane = (lane < t_len) ? fast_exp_cody_waite(g_lane) : 0.0f;

            float s_intra[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int u = 0; u < t_len; ++u) {
                const float dec_u = __shfl_sync(0xFFFFFFFFu, dec_lane, u);
                const float exp_g_u = __shfl_sync(0xFFFFFFFFu, exp_g_lane, u);
                const float x_u = __shfl_sync(0xFFFFFFFFu, x_lane, u);
                const size_t th = (seq_base + static_cast<size_t>(t0 + u)) * static_cast<size_t>(n_heads) + static_cast<size_t>(h);
                const size_t bc_base = th * static_cast<size_t>(d_state);
                float y_inter_part = 0.0f;
                float y_intra_part = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int ds = lane + k * 32;
                    if (ds < d_state) {
                        const float b_v = b_in[bc_base + static_cast<size_t>(ds)];
                        const float c_v = c_in[bc_base + static_cast<size_t>(ds)];
                        const float si = fmaf(dec_u, s_intra[k], b_v * x_u);
                        s_intra[k] = si;
                        y_inter_part = fmaf(c_v, s_reg[k], y_inter_part);
                        y_intra_part = fmaf(c_v, si, y_intra_part);
                    }
                }
                const float y_u = warp_sum_f32(fmaf(exp_g_u, y_inter_part, y_intra_part));
                if (lane == 0) {
                    y_out[th * static_cast<size_t>(d_head) + static_cast<size_t>(dh)] = y_u;
                }
            }
            const float exp_g_end = __shfl_sync(0xFFFFFFFFu, exp_g_lane, t_len - 1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_reg[k] = fmaf(exp_g_end, s_reg[k], s_intra[k]);
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int ds = lane + k * 32;
            if (ds < d_state) {
                state_out[st_base + static_cast<size_t>(ds)] = s_reg[k];
            }
        }
    }
}
// @section:end mamba2_ssd_chunk_scan

}  // namespace gpu_triage_cg
