#pragma once
// Linear-attention / Gated DeltaNet (GDN) / SSM2 kernels:
//   - delta_decode: single-step rank-1 delta rule with exact fmaf pinning.
//   - wy_chunk: gate-factored log-depth Binary Block Inversion (I + L')^-1 (O(log C) barriers, +1 SMEM pad).
//   - deferred_rollback: non-mutating speculative T=2..16 verify (reads S_base, writes S_tmp, 0 snapshots).
// Zero #if __CUDA_ARCH__, zero FP16/BF16 global intermediates, exact replay parity.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin gdn_delta_shared
struct GdnGateNone {
    __device__ __forceinline__ static float apply(float y, const float*, int) { return y; }
};

template <typename Policy, bool kVecAlpha, typename GateOp>
__device__ __forceinline__ void gdn_delta_rule_exec(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ decay_alpha,
    const float* __restrict__ beta_in,
    const float* __restrict__ out_gate_logits,
    float* __restrict__ state_s,
    float* __restrict__ out_y,
    int n_heads,
    int dim
) {
    const int h = static_cast<int>(blockIdx.x);
    const int dv = static_cast<int>(blockIdx.y) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (h >= n_heads || dv >= dim) return;
    const float beta = beta_in[h];
    const int h_off = h * dim;
    // Coalesced [H, D_k, D_v] state layout: adjacent dv threads access adjacent floats (4.0 sectors/access).
    float* s_head = state_s + static_cast<size_t>(h) * static_cast<size_t>(dim) * static_cast<size_t>(dim);

    float pred = 0.0f;
    for (int dk = 0; dk < dim; ++dk) {
        const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv);
        const float alpha_dk = kVecAlpha ? decay_alpha[h_off + dk] : decay_alpha[h];
        const float sv = s_head[idx] * alpha_dk;
        s_head[idx] = sv;
        pred = fmaf(sv, k_in[h_off + dk], pred);
    }
    const float err = (v_in[h_off + dv] - pred) * beta;
    float y = 0.0f;
    for (int dk = 0; dk < dim; ++dk) {
        const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv);
        const float nv = fmaf(err, k_in[h_off + dk], s_head[idx]);
        s_head[idx] = nv;
        y = fmaf(nv, q_in[h_off + dk], y);
    }
    out_y[h_off + dv] = GateOp::apply(y, out_gate_logits, h_off + dv);
}
// @section:end gdn_delta_shared

// @section:begin gdn_delta_decode
template <typename Policy>
__device__ __forceinline__ void gdn_delta_decode_impl(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ decay_alpha,
    const float* __restrict__ beta_in,
    // FP32_BOUNDARY(reason=training_state, proof=Recurrent GDN state matrix [H, D, D] updated in FP32 to prevent multi-step drift; 4*H*D*D bytes)
    float* __restrict__ state_s,
    // FP32_BOUNDARY(reason=host_boundary, proof=GDN decode FP32 output [H, D] consumed by host/residual; 4*H*D bytes)
    float* __restrict__ out_y,
    int n_heads,
    int dim
) {
    gdn_delta_rule_exec<Policy, false, GdnGateNone>(q_in, k_in, v_in, decay_alpha, beta_in, nullptr, state_s, out_y, n_heads, dim);
}
// @section:end gdn_delta_decode

// @section:begin gdn_kda_decode
struct GdnGateSigmoid {
    __device__ __forceinline__ static float apply(float y, const float* g, int idx) {
        return g ? (y * fast_sigmoid_f32(g[idx])) : y;
    }
};

template <typename Policy>
__device__ __forceinline__ void gdn_kda_decode_impl(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ decay_alpha_vec,
    const float* __restrict__ beta_in,
    const float* __restrict__ out_gate_logits,
    // FP32_BOUNDARY(reason=training_state, proof=Kimi Delta Attention channel-wise recurrent state [H, D, D] in FP32; 4*H*D*D bytes)
    float* __restrict__ state_s,
    // FP32_BOUNDARY(reason=host_boundary, proof=KDA decode FP32 output [H, D] consumed by residual/W_o; 4*H*D bytes)
    float* __restrict__ out_y,
    int n_heads,
    int dim
) {
    gdn_delta_rule_exec<Policy, true, GdnGateSigmoid>(q_in, k_in, v_in, decay_alpha_vec, beta_in, out_gate_logits, state_s, out_y, n_heads, dim);
}
// @section:end gdn_kda_decode

// @section:begin gdn_wy_apply_v
template <int kChunkSize, int kThreads, typename MatT>
__device__ __forceinline__ void gdn_wy_apply_v(
    const MatT s_mat[kChunkSize][kChunkSize],
    float mat_scale,
    const float* __restrict__ bc,
    const float* __restrict__ v_chunk,
    float* __restrict__ u_out,
    int ch,
    int dim_v,
    int split_dv,
    int tid
) {
    if (!v_chunk || !u_out || dim_v <= 0) {
        return;
    }
    const int n_sp = max(1, split_dv);
    const int sp = static_cast<int>(blockIdx.y);
    if (sp >= n_sp) {
        return;
    }
    const int dv_per = (dim_v + n_sp - 1) / n_sp;
    const int dv0 = sp * dv_per;
    const int dv1 = min(dim_v, dv0 + dv_per);
    const float* vc = v_chunk + static_cast<size_t>(ch) * kChunkSize * dim_v;
    float* uc = u_out + static_cast<size_t>(ch) * kChunkSize * dim_v;
    for (int dv = dv0 + tid; dv < dv1; dv += kThreads) {
        for (int r = 0; r < kChunkSize; ++r) {
            float acc = 0.0f;
            for (int k = 0; k <= r; ++k) {
                acc = fmaf(static_cast<float>(s_mat[r][k]) * mat_scale, bc[k] * vc[k * dim_v + dv], acc);
            }
            uc[r * dim_v + dv] = acc;
        }
    }
}
template <bool Neg, int kChunkSize, int kThreads, typename MatT, typename DotOp>
__device__ __forceinline__ void gdn_wy_cross_pass_exec(MatT dst[kChunkSize][kChunkSize], const MatT lhs[kChunkSize][kChunkSize], const MatT rhs[kChunkSize][kChunkSize], int blk, int tid) {
    for (int idx = tid; idx < kChunkSize * kChunkSize; idx += kThreads) {
        const int r = idx >> 4, c = idx & 15, g_base = r & ~((blk << 1) - 1);
        if (r >= g_base + blk && r < g_base + 2 * blk && c >= g_base && c < g_base + blk) {
            const int k0 = Neg ? (g_base + blk) : g_base;
            dst[r][c] = DotOp::eval(lhs, rhs, r, c, k0, blk, Neg);
        }
    }
}

template <typename Policy, int kChunkSize, typename MatT, typename DotOp>
__device__ __forceinline__ void gdn_wy_invert_and_apply(
    MatT s_mat[kChunkSize][kChunkSize], MatT s_tmp[kChunkSize][kChunkSize], float mat_scale, const float* __restrict__ bc,
    float* __restrict__ inv_out, const float* __restrict__ v_chunk, float* __restrict__ u_out,
    int ch, int dim_v, int split_dv, int tid
) {
    for (int blk = 1; blk < kChunkSize; blk <<= 1) {
        gdn_wy_cross_pass_exec<false, kChunkSize, Policy::kThreads, MatT, DotOp>(s_tmp, s_mat, s_mat, blk, tid);
        __syncthreads();
        gdn_wy_cross_pass_exec<true, kChunkSize, Policy::kThreads, MatT, DotOp>(s_mat, s_mat, s_tmp, blk, tid);
        __syncthreads();
    }
    if (blockIdx.y == 0u) {
        float* out_c = inv_out + static_cast<size_t>(ch) * kChunkSize * kChunkSize;
        for (int idx = tid; idx < kChunkSize * kChunkSize; idx += Policy::kThreads) {
            out_c[idx] = static_cast<float>(s_mat[idx >> 4][idx & 15]) * mat_scale;
        }
    }
    gdn_wy_apply_v<kChunkSize, Policy::kThreads>(s_mat, mat_scale, bc, v_chunk, u_out, ch, dim_v, split_dv, tid);
}

template <typename Policy, typename Mode>
__device__ __forceinline__ void gdn_wy_chunk_exec(
    const float* __restrict__ k_chunk, const float* __restrict__ beta_chunk,
    // FP32_BOUNDARY(reason=host_boundary, proof=Inverted lower-triangular WY matrix [n_chunks, 16, 16] in FP32; 1024 B/chunk)
    float* __restrict__ inv_out, int n_chunks, int dim, const float* __restrict__ v_chunk = nullptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional WY value output U = T * diag(beta) * V [n_chunks, 16, D_v] in FP32)
    float* __restrict__ u_out = nullptr, int dim_v = 0, int split_dv = 1
) {
    constexpr int C = 16;
    __shared__ typename Mode::MatT s_mat[C][C];
    __shared__ typename Mode::MatT s_tmp[C][C];
    const int ch = static_cast<int>(blockIdx.x);
    if (ch >= n_chunks) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const float* kc = k_chunk + static_cast<size_t>(ch) * C * dim;
    const float* bc = beta_chunk + static_cast<size_t>(ch) * C;
    Mode::template fill<Policy>(s_mat, kc, bc, dim, tid, wid, lane);
    __syncthreads();
    gdn_wy_invert_and_apply<Policy, C, typename Mode::MatT, typename Mode::DotOp>(
        s_mat, s_tmp, Mode::kMatScale, bc, inv_out, v_chunk, u_out, ch, dim_v, split_dv, tid);
}
// @section:end gdn_wy_apply_v

// @section:begin gdn_wy_chunk
// Gate-factored log-depth Binary Block Inversion of (I + StrictLower(beta * K * K^T))^-1 on C=16 chunks.
struct GdnWyDotF32 {
    __device__ __forceinline__ static float eval(const float lhs[16][16], const float rhs[16][16], int r, int c, int k0, int blk, bool neg) {
        float acc = 0.0f;
        for (int kk = 0; kk < blk; ++kk) {
            const int k = k0 + kk;
            acc = fmaf(neg ? -lhs[r][k] : lhs[r][k], rhs[k][c], acc);
        }
        return acc;
    }
};

struct GdnWyModeF32 {
    // OZAKI_FP32_BOUNDARY(reason=wy_recurrence, proof=16x16 triangular WY matrix + cross-block scratch in SMEM (2x1024 B, 0 BC verified via faial-bc); 2*log2(16)=8 barriers vs 30 sequential)
    using MatT = float;
    using DotOp = GdnWyDotF32;
    static constexpr float kMatScale = 1.0f;
    template <typename Policy>
    __device__ __forceinline__ static void fill(
        float s_mat[16][16], const float* kc, const float* bc, int dim, int tid, int wid, int lane
    ) {
        (void)tid;
        constexpr int C = 16;
        constexpr int kWarps = Policy::kThreads / 32;
        for (int idx = wid; idx < C * C; idx += kWarps) {
            const int r = idx >> 4, c = idx & 15;
            float dot = 0.0f;
            if (r > c) {
                for (int d = lane; d < dim; d += 32) dot = fmaf(kc[r * dim + d], kc[c * dim + d], dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) s_mat[r][c] = (r == c) ? 1.0f : ((r > c) ? (bc[r] * dot) : 0.0f);
        }
    }
};
// @section:end gdn_wy_chunk

// @section:begin gdn_wy_chunk_ozaki2
// Pure-INT INT32 Q10.21 + 2-limb INT8 Ozaki-2 dp4a Tree-WY Binary Block Inversion on C=16 chunks.
// Zero OZAKI_FP32_BOUNDARY SMEM annotations, zero FP64, zero IMAD.WIDE (11+10-bit exact split multiply).
struct GdnWyDotQ21 {
    __device__ __forceinline__ static int32_t eval(const int32_t lhs[16][16], const int32_t rhs[16][16], int r, int c, int k0, int blk, bool neg) {
        int32_t acc_hi = 0, acc_mid = 0, acc_lo = 0;
        for (int kk = 0; kk < blk; ++kk) {
            const int k = k0 + kk;
            const int32_t lv = neg ? -lhs[r][k] : lhs[r][k], rv = rhs[k][c];
            const int32_t lh = lv >> 11, ll = lv & 2047, rh = rv >> 11, rl = rv & 2047;
            acc_hi += lh * rh; acc_mid += lh * rl + ll * rh; acc_lo += ll * rl;
        }
        return (acc_hi << 1) + ((acc_mid + (acc_lo >> 11) + 512) >> 10);
    }
};

struct GdnWyModeOzaki2 {
    using MatT = int32_t;
    using DotOp = GdnWyDotQ21;
    static constexpr float kMatScale = 4.76837158203125e-7f;
    template <typename Policy>
    __device__ __forceinline__ static void fill(
        int32_t s_mat[16][16], const float* kc, const float* bc, int dim, int tid, int wid, int lane
    ) {
        constexpr int C = 16;
        constexpr int32_t kQOne = 1 << 21;
        constexpr float kQScale = 2097152.0f;
        __shared__ float s_max[C];
        __shared__ int32_t s_kh[8][17];
        __shared__ int32_t s_kl[8][17];
        constexpr int kWarps = Policy::kThreads / 32;

    for (int r = wid; r < C; r += kWarps) {
        uint32_t mx_u = 0u;
        for (int d = lane; d < dim; d += 32) {
            mx_u = absmax_bits_u32(mx_u, kc[r * dim + d]);
        }
        const float mx = __uint_as_float(warp_reduce_absmax_nan_u32(mx_u));
        if (lane == 0) {
            s_max[r] = mx;
        }
    }
    __syncthreads();

    constexpr int kTiles = (C * C + Policy::kThreads - 1) / Policy::kThreads;
    int32_t dp_hh[kTiles], dp_hl[kTiles], dp_lh[kTiles], dp_ll[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        dp_hh[t] = 0; dp_hl[t] = 0; dp_lh[t] = 0; dp_ll[t] = 0;
    }
    for (int d0 = 0; d0 < dim; d0 += 32) {
        const int g_d = d0 + lane;
        for (int r = wid; r < C; r += kWarps) {
            const float mr = s_max[r];
            int32_t hr = 0, lr = 0;
            if (mr > 0.0f && g_d < dim) {
                const float inv_r = 8192.0f * fast_rcp_f32(mr);
                const int32_t qr = __float_as_int(fminf(fmaxf(kc[r * dim + g_d] * inv_r, -8192.0f), 8192.0f) + 12582912.0f) - 0x4B400000;
                hr = (qr + 64) >> 7;
                lr = qr - (hr << 7);
            }
            const uint32_t sh = static_cast<uint32_t>((lane & 3) * 8);
            uint32_t ph = (static_cast<uint32_t>(hr) & 0xFFu) << sh;
            uint32_t pl = (static_cast<uint32_t>(lr) & 0xFFu) << sh;
            ph |= __shfl_xor_sync(0xFFFFFFFFu, ph, 1);
            ph |= __shfl_xor_sync(0xFFFFFFFFu, ph, 2);
            pl |= __shfl_xor_sync(0xFFFFFFFFu, pl, 1);
            pl |= __shfl_xor_sync(0xFFFFFFFFu, pl, 2);
            if ((lane & 3) == 0) {
                const int q = lane >> 2;
                s_kh[q][r] = static_cast<int32_t>(ph);
                s_kl[q][r] = static_cast<int32_t>(pl);
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const int idx = t * Policy::kThreads + tid;
            const int r = idx >> 4, c = idx & 15;
            if (idx < C * C && r > c) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int32_t rh = s_kh[q][r], rl = s_kl[q][r];
                    const int32_t ch_w = s_kh[q][c], cl_w = s_kl[q][c];
                    dp_hh[t] = dp4a_s8(rh, ch_w, dp_hh[t]);
                    dp_hl[t] = dp4a_s8(rh, cl_w, dp_hl[t]);
                    dp_lh[t] = dp4a_s8(rl, ch_w, dp_lh[t]);
                    dp_ll[t] = dp4a_s8(rl, cl_w, dp_ll[t]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        const int idx = t * Policy::kThreads + tid;
        if (idx >= C * C) {
            continue;
        }
        const int r = idx >> 4, c = idx & 15;
        int32_t qv = 0;
        if (r == c) {
            qv = kQOne;
        } else if (r > c) {
            const float mr = s_max[r];
            const float mc = s_max[c];
            if (mr > 0.0f && mc > 0.0f) {
                const float dot_i = static_cast<float>(dp_hh[t]) * 16384.0f
                                  + static_cast<float>(dp_hl[t] + dp_lh[t]) * 128.0f
                                  + static_cast<float>(dp_ll[t]);
                const float val = bc[r] * dot_i * (mr * mc * (1.0f / 67108864.0f));
                // Q10.21 range [-8, 8] -> [-16777216, 16777216] exceeds 0x4B400000 safe range (+-4194303), so __float2int_rn is required.
                qv = __float2int_rn(fminf(fmaxf(val, -8.0f), 8.0f) * kQScale);
            }
        }
        s_mat[r][c] = qv;
    }
    }
};
// @section:end gdn_wy_chunk_ozaki2

// @section:begin gdn_deferred_rollback
// Non-mutating speculative GDN verify (T=2..16): reads S_base, writes S_tmp + out[T], 0 snapshots.
// kDkGroup=1 (D<=64) keeps exact 1-thread fmaf replay order; kDkGroup in {4,8,16} scales to D<=512 with 0 B stack.
template <typename Policy>
__device__ __forceinline__ void gdn_deferred_rollback_impl(
    const float* __restrict__ q_seq,
    const float* __restrict__ k_seq,
    const float* __restrict__ v_seq,
    const float* __restrict__ alpha_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ state_base,
    // FP32_BOUNDARY(reason=training_state, proof=Scratch speculative GDN state [H, D, D]; committed S_base stays immutable until accept)
    float* __restrict__ state_tmp,
    // FP32_BOUNDARY(reason=host_boundary, proof=Speculative verify FP32 outputs [T, H, D]; 4*T*H*D bytes)
    float* __restrict__ out_seq,
    int n_tok,
    int commit_k,
    int n_heads,
    int dim
) {
    constexpr int kDkGroup = Policy::kDkGroup;
    constexpr int kSlots = Policy::kSlotsPerThr;
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kDkGroup == 1) {
        const int dv = static_cast<int>(blockIdx.y) * Policy::kThreads + tid;
        if (h >= n_heads || dv >= dim) {
            return;
        }
        float s_reg[kSlots];
        const int d_use = min(kSlots, dim);
        const size_t h_off_s = static_cast<size_t>(h) * static_cast<size_t>(dim) * static_cast<size_t>(dim);
        const float* sb = state_base + h_off_s;
        float* st = state_tmp + h_off_s;
        for (int dk = 0; dk < d_use; ++dk) {
            s_reg[dk] = sb[static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv)];
        }
        for (int t = 0; t < n_tok; ++t) {
            const int th = t * n_heads + h;
            const float alpha = alpha_seq[th];
            const float beta = beta_seq[th];
            const int off = th * dim;
            float pred = 0.0f;
            for (int dk = 0; dk < d_use; ++dk) {
                s_reg[dk] *= alpha;
                pred = fmaf(s_reg[dk], k_seq[off + dk], pred);
            }
            const float err = (v_seq[off + dv] - pred) * beta;
            float y = 0.0f;
            for (int dk = 0; dk < d_use; ++dk) {
                s_reg[dk] = fmaf(err, k_seq[off + dk], s_reg[dk]);
                y = fmaf(s_reg[dk], q_seq[off + dk], y);
            }
            out_seq[off + dv] = y;
            if (t + 1 == commit_k) {
                for (int dk = 0; dk < d_use; ++dk) {
                    st[static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv)] = s_reg[dk];
                }
            }
        }
        if (commit_k == 0) {
            for (int dk = 0; dk < d_use; ++dk) {
                const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv);
                st[idx] = sb[idx];
            }
        }
        return;
    }
    // Coalesced multi-lane column split for D in (64..512]: cols_per_warp consecutive dv lanes share dk_base.
    constexpr int kColsPerWarp = 32 / kDkGroup;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp_lane = lane / kColsPerWarp;
    const int col_in_w = lane & (kColsPerWarp - 1);
    constexpr int kWarps = Policy::kThreads / 32;
    const int dv = (static_cast<int>(blockIdx.y) * kWarps + wid) * kColsPerWarp + col_in_w;
    const bool valid_dv = (h < n_heads && dv < dim);
    const int h_c = min(h, max(0, n_heads - 1));
    const int dk_base = grp_lane * kSlots;
    float s_reg[kSlots];
    const size_t h_off_s = static_cast<size_t>(h_c) * static_cast<size_t>(dim) * static_cast<size_t>(dim);
    const float* sb = state_base + h_off_s;
    float* st = state_tmp + h_off_s;
#pragma unroll
    for (int i = 0; i < kSlots; ++i) {
        const int dk = dk_base + i;
        s_reg[i] = (valid_dv && dk < dim) ? sb[static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv)] : 0.0f;
    }
    for (int t = 0; t < n_tok; ++t) {
        const int th = t * n_heads + h_c;
        const float alpha = (h < n_heads) ? alpha_seq[th] : 0.0f;
        const float beta = (h < n_heads) ? beta_seq[th] : 0.0f;
        const int off = th * dim;
        // Coalesced 1.0x warp load of k_seq/q_seq across 32-float chunks + __shfl_sync (0 SMEM, 0 BAR.SYNC).
        constexpr int kPerCh = 32 / kSlots;
        constexpr int kChunks32 = (kDkGroup + kPerCh - 1) / kPerCh;
        const int my_ch = grp_lane / kPerCh;
        const int half_off = (grp_lane & (kPerCh - 1)) * kSlots;
        float pred = 0.0f;
#pragma unroll 1
        for (int ch = 0; ch < kChunks32; ++ch) {
            const int d_ld = ch * 32 + lane;
            const float kv = (h < n_heads && d_ld < dim) ? k_seq[off + d_ld] : 0.0f;
            if constexpr (kSlots <= 32) {
#pragma unroll
                for (int i = 0; i < kSlots; ++i) {
                    const float kj = __shfl_sync(0xFFFFFFFFu, kv, half_off + i);
                    if (my_ch == ch) {
                        s_reg[i] *= alpha;
                        if (valid_dv && (dk_base + i) < dim) {
                            pred = fmaf(s_reg[i], kj, pred);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int step = kColsPerWarp; step < 32; step <<= 1) {
            pred += __shfl_xor_sync(0xFFFFFFFFu, pred, step);
        }
        const float err = valid_dv ? ((v_seq[off + dv] - pred) * beta) : 0.0f;
        float y = 0.0f;
#pragma unroll 1
        for (int ch = 0; ch < kChunks32; ++ch) {
            const int d_ld = ch * 32 + lane;
            const float kv = (h < n_heads && d_ld < dim) ? k_seq[off + d_ld] : 0.0f;
            const float qv = (h < n_heads && d_ld < dim) ? q_seq[off + d_ld] : 0.0f;
            if constexpr (kSlots <= 32) {
#pragma unroll
                for (int i = 0; i < kSlots; ++i) {
                    const float kj = __shfl_sync(0xFFFFFFFFu, kv, half_off + i);
                    const float qj = __shfl_sync(0xFFFFFFFFu, qv, half_off + i);
                    if (my_ch == ch && valid_dv && (dk_base + i) < dim) {
                        s_reg[i] = fmaf(err, kj, s_reg[i]);
                        y = fmaf(s_reg[i], qj, y);
                    }
                }
            }
        }
#pragma unroll
        for (int step = kColsPerWarp; step < 32; step <<= 1) {
            y += __shfl_xor_sync(0xFFFFFFFFu, y, step);
        }
        if (valid_dv && grp_lane == 0) {
            out_seq[off + dv] = y;
        }
        if (valid_dv && t + 1 == commit_k) {
#pragma unroll
            for (int i = 0; i < kSlots; ++i) {
                const int dk = dk_base + i;
                if (dk < dim) {
                    st[static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv)] = s_reg[i];
                }
            }
        }
    }
    if (valid_dv && commit_k == 0) {
#pragma unroll
        for (int i = 0; i < kSlots; ++i) {
            const int dk = dk_base + i;
            if (dk < dim) {
                const size_t idx = static_cast<size_t>(dk) * static_cast<size_t>(dim) + static_cast<size_t>(dv);
                st[idx] = sb[idx];
            }
        }
    }
}
// @section:end gdn_deferred_rollback

}  // namespace gpu_triage_cg
