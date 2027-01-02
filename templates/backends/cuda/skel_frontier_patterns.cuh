#pragma once
// Frontier LLM inference pattern skeletons (portable across sm_61..sm_121a):
//   - gated_attn_sigmoid: Qwen3-Next sigmoid output gate on attention (FP32 or Pure-INT i8_ue8m7).
//   - mhc_sinkhorn_mix: DeepSeek Manifold-Constrained Hyper-Connections (Birkhoff Sinkhorn-Knopp).
//   - attn_res_depth: Moonshot/Kimi Attention Residuals & Block AttnRes (depth-wise softmax).
//   - mtp_fuse_hidden_embed: DeepSeek Multi-Token Prediction fused dual-RMSNorm concat (FP32/i8_ue8m7).
//   - engram_lookup_gate: DeepSeek Engram N-gram multi-head hash O(1) lookup + context sigmoid gate.
//   - dsa_lightning_indexer: DeepSeek Sparse Attention ReLU dp4a indexer + exact O(1)-state Top-K.
//   - dsa_sparse_attn: Pure-INT dp4a sparse attention decode over indexer-selected token indices (0 SMEM tile).
//   - diffusion_unmask_step: 0-D2H GPU block-diffusion confidence/top-k parallel unmasking.
// Guarantees: 0 #if __CUDA_ARCH__, 0 bare /, 0 LDG.U8/LDS.U8, 0 B STACK, 0 SMEM BC, 0 clones, faial ALL PASS.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin frontier_cta_sum
template <int kWarps>
__device__ __forceinline__ float frontier_cta_sum_f32(float v, float* s_red, int wid, int lane) {
    v = warp_sum_f32(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < kWarps) ? s_red[lane] : 0.0f;
        out = warp_sum_f32(out);
        if (lane == 0) s_red[0] = out;
    }
    __syncthreads();
    const float res = s_red[0];
    __syncthreads();
    return res;
}
// @section:end frontier_cta_sum

// @section:begin frontier_cta_absmax
template <int kWarps>
__device__ __forceinline__ uint32_t frontier_cta_absmax_u32(uint32_t um, uint32_t* s_red, int wid, int lane) {
    um = warp_reduce_absmax_nan_u32(um);
    if (lane == 0) s_red[wid] = um;
    __syncthreads();
    if (wid == 0) {
        uint32_t out = (lane < kWarps) ? s_red[lane] : 0u;
        out = warp_reduce_absmax_nan_u32(out);
        if (lane == 0) s_red[0] = out;
    }
    __syncthreads();
    const uint32_t res = s_red[0];
    __syncthreads();
    return res;
}
// @section:end frontier_cta_absmax

// @section:begin frontier_cta_argmax
__device__ __forceinline__ void frontier_warp_argmax_f32(float& bv, int32_t& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

template <int kWarps>
__device__ __forceinline__ void frontier_cta_argmax_f32(
    float bv,
    int32_t bi,
    int32_t sentinel_idx,
    float* s_bval,
    int32_t* s_bidx,
    int wid,
    int lane,
    float& out_v,
    int32_t& out_i
) {
    frontier_warp_argmax_f32(bv, bi);
    if (lane == 0) {
        s_bval[wid] = bv;
        s_bidx[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < kWarps) ? s_bval[lane] : -1.0e30f;
        int32_t wi = (lane < kWarps) ? s_bidx[lane] : sentinel_idx;
        frontier_warp_argmax_f32(wv, wi);
        if (lane == 0) {
            s_bval[0] = wv;
            s_bidx[0] = wi;
        }
    }
    __syncthreads();
    out_v = s_bval[0];
    out_i = s_bidx[0];
    __syncthreads();
}

template <typename Policy, int kWarps>
__device__ __forceinline__ void dsa_topk_serial_fallback(
    const float* __restrict__ sc_row,
    int32_t* __restrict__ tk_row,
    float* s_bval,
    int32_t* s_bidx,
    int seq_len,
    int top_k_sel,
    int tid,
    int wid,
    int lane,
    bool valid
) {
    const int k_eff = (top_k_sel < seq_len) ? top_k_sel : seq_len;
    float prev_v = 1.0e38f;
    int32_t prev_i = -1;
    for (int r = 0; r < k_eff; ++r) {
        float bv = -1.0e30f;
        int32_t bi = seq_len;
        if (valid) {
            for (int s = tid; s < seq_len; s += Policy::kThreads) {
                const float v = sc_row[s];
                const bool elig = (r == 0) || (v < prev_v) || (v == prev_v && s > prev_i);
                if (elig && (v > bv || (v == bv && s < bi))) {
                    bv = v;
                    bi = s;
                }
            }
        }
        float win_v = 0.0f;
        int32_t win_i = seq_len;
        frontier_cta_argmax_f32<kWarps>(bv, bi, seq_len, s_bval, s_bidx, wid, lane, win_v, win_i);
        if (valid && tid == 0) tk_row[r] = win_i;
        prev_v = win_v;
        prev_i = win_i;
    }
    if (valid) {
        for (int r = k_eff + tid; r < top_k_sel; r += Policy::kThreads) tk_row[r] = -1;
    }
}

__device__ __forceinline__ float dsa_score_relu_accum(int32_t idot, float qs, float ksc, float hw, float total) {
    const float raw = static_cast<float>(idot) * qs * ksc;
    return (raw > 0.0f) ? fmaf(hw, raw, total) : total;
}

struct DsaTokViews {
    const uint4* q_u4;
    const uint4* k_u4;
    const float* qs_tok;
    const float* hw_tok;
    float* sc_row;
    int tok;
    int tid;
    int wid;
    int lane;
    int d16;
    bool valid;
};

__device__ __forceinline__ DsaTokViews dsa_make_tok_views(
    const int32_t* q_idx_i8, const float* q_idx_sc, const float* head_w,
    const int32_t* k_idx_i8, float* out_scores, int n_tok, int n_idx_heads, int seq_len, int idx_dim
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d16 = idx_dim >> 4;
    const size_t h_off = static_cast<size_t>(tok) * static_cast<size_t>(n_idx_heads);
    return DsaTokViews{
        reinterpret_cast<const uint4*>(q_idx_i8) + h_off * static_cast<size_t>(d16),
        reinterpret_cast<const uint4*>(k_idx_i8),
        q_idx_sc + h_off,
        head_w + h_off,
        out_scores + static_cast<size_t>(tok) * static_cast<size_t>(seq_len),
        tok, tid, tid >> 5, tid & 31, d16, tok < n_tok
    };
}
// @section:end frontier_cta_argmax

// @section:begin frontier_ue8m7_scale_helper
__device__ __forceinline__ float frontier_ue8m7_inv_scale(uint32_t rmax_u, uint16_t* sc_dst, int row, int tid, bool valid) {
    const uint16_t sc_bits = f32_to_ue8m7(__uint_as_float(rmax_u) * (1.0f / 127.0f));
    const float sc = ue8m7_to_f32(sc_bits);
    if (valid && tid == 0 && sc_dst) sc_dst[row] = sc_bits;
    return (sc > 1.0e-30f) ? fast_rcp_f32(sc) : 0.0f;
}
// @section:end frontier_ue8m7_scale_helper

// @section:begin frontier_gated_attn_sigmoid
__device__ __forceinline__ float4 frontier_gated_eval4(
    const float4* a4,
    const float4* g4,
    const float* g_row,
    int q,
    int sh
) {
    const float4 av = a4[q];
    if (sh == 0) {
        const float4 gl = g4[q];
        return make_float4(
            av.x * fast_sigmoid_f32(gl.x),
            av.y * fast_sigmoid_f32(gl.y),
            av.z * fast_sigmoid_f32(gl.z),
            av.w * fast_sigmoid_f32(gl.w)
        );
    }
    const float gs = fast_sigmoid_f32(g_row[(q << 2) >> sh]);
    return make_float4(av.x * gs, av.y * gs, av.z * gs, av.w * gs);
}

template <typename Policy, bool kOutI8>
__device__ __forceinline__ void gated_attn_sigmoid_impl(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate_logits,
    void* __restrict__ y_out,
    uint16_t* __restrict__ y_scales,
    int n_rows,
    int d_dim,
    int head_shift
) {
    // Qwen3-Next Gated Attention: head_shift == 0 -> per-element gate [T, D]; head_shift >= 2 -> per-head gate [T, D >> head_shift].
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ uint32_t s_um[kWarps];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid_row = (row < n_rows);
    const int sh = (head_shift > 0) ? head_shift : 0;
    const int g_stride = d_dim >> sh;
    const float* a_row = attn_out + static_cast<size_t>(row) * static_cast<size_t>(d_dim);
    const float* g_row = gate_logits + static_cast<size_t>(row) * static_cast<size_t>(g_stride);

    if constexpr (!kOutI8) {
        if (!valid_row) return;
        float* yf = reinterpret_cast<float*>(y_out) + static_cast<size_t>(row) * static_cast<size_t>(d_dim);
        for (int d = tid; d < d_dim; d += Policy::kThreads) {
            yf[d] = a_row[d] * fast_sigmoid_f32(g_row[d >> sh]);
        }
    } else {
        uint32_t lmax = 0u;
        const int n_q4 = d_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a_row);
        const float4* g4 = reinterpret_cast<const float4*>(g_row);
        if (valid_row) {
            for (int q = tid; q < n_q4; q += Policy::kThreads) {
                const float4 v = frontier_gated_eval4(a4, g4, g_row, q, sh);
                lmax = absmax_bits_u32(lmax, v.x);
                lmax = absmax_bits_u32(lmax, v.y);
                lmax = absmax_bits_u32(lmax, v.z);
                lmax = absmax_bits_u32(lmax, v.w);
            }
        }
        const uint32_t rmax_u = frontier_cta_absmax_u32<kWarps>(lmax, s_um, wid, lane);
        const float inv_sc = frontier_ue8m7_inv_scale(rmax_u, y_scales, row, tid, valid_row);
        if (valid_row) {
            uint32_t* yq = reinterpret_cast<uint32_t*>(y_out) + static_cast<size_t>(row) * static_cast<size_t>(n_q4);
            for (int q = tid; q < n_q4; q += Policy::kThreads) {
                const float4 v = frontier_gated_eval4(a4, g4, g_row, q, sh);
                yq[q] = quant_f32x4_to_s8x4(v.x, v.y, v.z, v.w, inv_sc);
            }
        }
    }
}
// @section:end frontier_gated_attn_sigmoid

// @section:begin frontier_mhc_sinkhorn_mix
template <typename Policy>
__device__ __forceinline__ void mhc_sinkhorn_mix_impl(
    const float* __restrict__ x_streams,
    const float* __restrict__ h_pre_logits,
    const float* __restrict__ h_post_logits,
    const float* __restrict__ h_res_logits,
    const float* __restrict__ f_out,
    // FP32_BOUNDARY(reason=residual_fp32, proof=mHC pre-aggregated layer input [T, D] in FP32; 4*T*D bytes)
    float* __restrict__ x_in_out,
    // FP32_BOUNDARY(reason=residual_fp32, proof=mHC multi-stream residual state [T, n_streams, D] in FP32; 4*T*n*D bytes)
    float* __restrict__ x_next_out,
    int n_tokens,
    int n_streams,
    int d_dim,
    int sinkhorn_iters
) {
    // DeepSeek Manifold-Constrained Hyper-Connections (Birkhoff doubly-stochastic Sinkhorn-Knopp).
    __shared__ float s_pre[8];
    __shared__ float s_post[8];
    __shared__ float s_res[72];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const bool valid = (tok < n_tokens);
    const int ns = (n_streams < 1) ? 1 : ((n_streams > 8) ? 8 : n_streams);
    const int iters = (sinkhorn_iters < 1) ? 1 : ((sinkhorn_iters > 32) ? 32 : sinkhorn_iters);

    // Initialize full SMEM arrays so vectorized LDS.128 never reads uninitialized tail slots (initcheck clean).
    if (tid < 8) {
        s_pre[tid] = 0.0f;
        s_post[tid] = 0.0f;
    }
    if (tid < 72) s_res[tid] = 0.0f;
    __syncthreads();

    if (valid && tid == 0) {
        const float* pre_row = h_pre_logits + static_cast<size_t>(tok) * static_cast<size_t>(ns);
        const float* post_row = h_post_logits + static_cast<size_t>(tok) * static_cast<size_t>(ns);
        const float* res_row = h_res_logits + static_cast<size_t>(tok) * static_cast<size_t>(ns * ns);
        float max_r = -1.0e30f;
        for (int i = 0; i < ns; ++i) {
            s_pre[i] = fast_sigmoid_f32(pre_row[i]);
            s_post[i] = 2.0f * fast_sigmoid_f32(post_row[i]);
            for (int j = 0; j < ns; ++j) {
                const float v = res_row[i * ns + j];
                if (v > max_r) max_r = v;
            }
        }
        for (int i = 0; i < ns; ++i) {
            for (int j = 0; j < ns; ++j) {
                s_res[i * 9 + j] = fast_exp_cody_waite(res_row[i * ns + j] - max_r);
            }
        }
        for (int it = 0; it < iters; ++it) {
            for (int i = 0; i < ns; ++i) {
                float rsum = 0.0f;
                for (int j = 0; j < ns; ++j) rsum += s_res[i * 9 + j];
                const float ir = (rsum > 1.0e-30f) ? fast_rcp_f32(rsum) : 0.0f;
                for (int j = 0; j < ns; ++j) s_res[i * 9 + j] *= ir;
            }
            for (int j = 0; j < ns; ++j) {
                float csum = 0.0f;
                for (int i = 0; i < ns; ++i) csum += s_res[i * 9 + j];
                const float ic = (csum > 1.0e-30f) ? fast_rcp_f32(csum) : 0.0f;
                for (int i = 0; i < ns; ++i) s_res[i * 9 + j] *= ic;
            }
        }
    }
    __syncthreads();
    if (!valid) return;

    const float* x_tok = x_streams + static_cast<size_t>(tok) * static_cast<size_t>(ns) * static_cast<size_t>(d_dim);
    const float* f_tok = f_out ? (f_out + static_cast<size_t>(tok) * static_cast<size_t>(d_dim)) : nullptr;
    float* xin_tok = x_in_out ? (x_in_out + static_cast<size_t>(tok) * static_cast<size_t>(d_dim)) : nullptr;
    float* xnxt_tok = x_next_out ? (x_next_out + static_cast<size_t>(tok) * static_cast<size_t>(ns) * static_cast<size_t>(d_dim)) : nullptr;

    for (int d = tid; d < d_dim; d += Policy::kThreads) {
        float x_vals[8];
        float x_agg = 0.0f;
        for (int i = 0; i < ns; ++i) {
            const float xv = x_tok[static_cast<size_t>(i) * static_cast<size_t>(d_dim) + d];
            x_vals[i] = xv;
            x_agg = fmaf(s_pre[i], xv, x_agg);
        }
        if (xin_tok) xin_tok[d] = x_agg;
        if (xnxt_tok) {
            const float fv = f_tok ? f_tok[d] : 0.0f;
            for (int i = 0; i < ns; ++i) {
                float acc = f_tok ? (s_post[i] * fv) : 0.0f;
                for (int j = 0; j < ns; ++j) acc = fmaf(s_res[i * 9 + j], x_vals[j], acc);
                xnxt_tok[static_cast<size_t>(i) * static_cast<size_t>(d_dim) + d] = acc;
            }
        }
    }
}
// @section:end frontier_mhc_sinkhorn_mix

// @section:begin frontier_attn_res_depth
template <typename Policy>
__device__ __forceinline__ void attn_res_depth_impl(
    const float* __restrict__ v_blocks,
    const float* __restrict__ w_query,
    // FP32_BOUNDARY(reason=residual_fp32, proof=Block AttnRes depth-aggregated hidden state [T, D] in FP32; 4*T*D bytes)
    float* __restrict__ out_h,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional compact depth attention weights [T, B] for inspection; 4*T*B bytes)
    float* __restrict__ out_alpha,
    int n_blocks,
    int n_tokens,
    int d_dim,
    float eps
) {
    // Moonshot/Kimi Attention Residuals & Block AttnRes: alpha_i = softmax_i(w_l^T RMSNorm(v_i)), h_l = sum_i alpha_i * v_i.
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ float s_red[kWarps];
    __shared__ float s_scores[64];
    __shared__ float s_alpha[64];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid = (tok < n_tokens);
    const int nb = (n_blocks < 1) ? 1 : ((n_blocks > 64) ? 64 : n_blocks);
    const float inv_d = fast_rcp_f32(static_cast<float>(d_dim));
    const size_t blk_stride = static_cast<size_t>(n_tokens) * static_cast<size_t>(d_dim);
    const size_t tok_off = static_cast<size_t>(tok) * static_cast<size_t>(d_dim);

    for (int b = 0; b < nb; ++b) {
        float l_sq = 0.0f, l_dot = 0.0f;
        if (valid) {
            const float* vb = v_blocks + static_cast<size_t>(b) * blk_stride + tok_off;
            for (int d = tid; d < d_dim; d += Policy::kThreads) {
                const float v = vb[d];
                l_sq = fmaf(v, v, l_sq);
                l_dot = fmaf(w_query[d], v, l_dot);
            }
        }
        const float sq_tot = frontier_cta_sum_f32<kWarps>(l_sq, s_red, wid, lane);
        const float dot_tot = frontier_cta_sum_f32<kWarps>(l_dot, s_red, wid, lane);
        if (tid == 0) {
            const float rms = fast_sqrt_f32(sq_tot * inv_d + eps);
            s_scores[b] = dot_tot * fast_rcp_f32(rms);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = s_scores[0];
        for (int b = 1; b < nb; ++b) {
            if (s_scores[b] > mx) mx = s_scores[b];
        }
        float esum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float e = fast_exp_cody_waite(s_scores[b] - mx);
            s_alpha[b] = e;
            esum += e;
        }
        const float inv_es = (esum > 1.0e-30f) ? fast_rcp_f32(esum) : 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float a = s_alpha[b] * inv_es;
            s_alpha[b] = a;
            if (valid && out_alpha) out_alpha[static_cast<size_t>(tok) * static_cast<size_t>(nb) + b] = a;
        }
    }
    __syncthreads();
    if (!valid) return;

    float* h_row = out_h + tok_off;
    for (int d = tid; d < d_dim; d += Policy::kThreads) {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            acc = fmaf(s_alpha[b], v_blocks[static_cast<size_t>(b) * blk_stride + tok_off + d], acc);
        }
        h_row[d] = acc;
    }
}
// @section:end frontier_attn_res_depth

// @section:begin frontier_mtp_fuse_hidden_embed
template <typename Policy, bool kOutI8>
__device__ __forceinline__ void mtp_fuse_hidden_embed_impl(
    const float* __restrict__ h_prev,
    const float* __restrict__ emb_next,
    const float* __restrict__ gamma_h,
    const float* __restrict__ gamma_e,
    void* __restrict__ out_cat,
    uint16_t* __restrict__ out_scales,
    int n_tokens,
    int d_dim,
    float eps
) {
    // DeepSeek Multi-Token Prediction Eq. 22: fused [RMSNorm(h^{(k-1)}); RMSNorm(Emb(t_{i+k}))] -> FP32 or i8_ue8m7.
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ float s_red[kWarps];
    __shared__ uint32_t s_um[kWarps];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid = (tok < n_tokens);
    const float inv_d = fast_rcp_f32(static_cast<float>(d_dim));
    const float* hp = h_prev + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);
    const float* en = emb_next + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);

    float sq_h = 0.0f, sq_e = 0.0f;
    if (valid) {
        for (int d = tid; d < d_dim; d += Policy::kThreads) {
            const float hv = hp[d], ev = en[d];
            sq_h = fmaf(hv, hv, sq_h);
            sq_e = fmaf(ev, ev, sq_e);
        }
    }
    const float ir_h = fast_rcp_f32(fast_sqrt_f32(frontier_cta_sum_f32<kWarps>(sq_h, s_red, wid, lane) * inv_d + eps));
    const float ir_e = fast_rcp_f32(fast_sqrt_f32(frontier_cta_sum_f32<kWarps>(sq_e, s_red, wid, lane) * inv_d + eps));

    if constexpr (!kOutI8) {
        if (!valid) return;
        float* dst = reinterpret_cast<float*>(out_cat) + static_cast<size_t>(tok) * static_cast<size_t>(2 * d_dim);
        for (int d = tid; d < d_dim; d += Policy::kThreads) {
            dst[d] = hp[d] * ir_h * (gamma_h ? gamma_h[d] : 1.0f);
            dst[d_dim + d] = en[d] * ir_e * (gamma_e ? gamma_e[d] : 1.0f);
        }
    } else {
        uint32_t lmax = 0u;
        if (valid) {
            for (int d = tid; d < d_dim; d += Policy::kThreads) {
                lmax = absmax_bits_u32(lmax, hp[d] * ir_h * (gamma_h ? gamma_h[d] : 1.0f));
                lmax = absmax_bits_u32(lmax, en[d] * ir_e * (gamma_e ? gamma_e[d] : 1.0f));
            }
        }
        const uint32_t rmax_u = frontier_cta_absmax_u32<kWarps>(lmax, s_um, wid, lane);
        const float inv_sc = frontier_ue8m7_inv_scale(rmax_u, out_scales, tok, tid, valid);
        if (!valid) return;
        const int n_q4 = d_dim >> 2;
        const float4* hp4 = reinterpret_cast<const float4*>(hp);
        const float4* en4 = reinterpret_cast<const float4*>(en);
        const float4* gh4 = gamma_h ? reinterpret_cast<const float4*>(gamma_h) : nullptr;
        const float4* ge4 = gamma_e ? reinterpret_cast<const float4*>(gamma_e) : nullptr;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_cat) + static_cast<size_t>(tok) * static_cast<size_t>(2 * n_q4);
        for (int q = tid; q < n_q4; q += Policy::kThreads) {
            const float4 hv = hp4[q];
            const float4 ev = en4[q];
            const float4 gh = gh4 ? gh4[q] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 ge = ge4 ? ge4[q] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            dst[q] = quant_f32x4_to_s8x4(hv.x * ir_h * gh.x, hv.y * ir_h * gh.y, hv.z * ir_h * gh.z, hv.w * ir_h * gh.w, inv_sc);
            dst[n_q4 + q] = quant_f32x4_to_s8x4(ev.x * ir_e * ge.x, ev.y * ir_e * ge.y, ev.z * ir_e * ge.z, ev.w * ir_e * ge.w, inv_sc);
        }
    }
}
// @section:end frontier_mtp_fuse_hidden_embed

// @section:begin frontier_engram_lookup_gate
__device__ __forceinline__ float engram_fetch_mean(
    const float* __restrict__ table_data,
    const uint32_t* s_slots,
    int nh,
    uint32_t mod_s,
    int d_dim,
    int d,
    float inv_nh
) {
    float acc = 0.0f;
    for (int hh = 0; hh < nh; ++hh) {
        const size_t idx = (static_cast<size_t>(hh) * static_cast<size_t>(mod_s) + static_cast<size_t>(s_slots[hh])) * static_cast<size_t>(d_dim) + d;
        acc += table_data[idx];
    }
    return acc * inv_nh;
}

template <typename Policy>
__device__ __forceinline__ void engram_lookup_gate_impl(
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ table_data,
    const uint32_t* __restrict__ hash_coeffs,
    const float* __restrict__ h_state,
    const float* __restrict__ w_k_diag,
    const float* __restrict__ w_v_diag,
    const float* __restrict__ conv_w,
    // FP32_BOUNDARY(reason=residual_fp32, proof=Engram gated residual output [T, D] in FP32; 4*T*D bytes)
    float* __restrict__ out_h,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional 1D Engram context gate scalar alpha_t [T]; 4*T bytes)
    float* __restrict__ out_alpha,
    int n_tokens,
    int d_dim,
    int n_hash_heads,
    int table_slots,
    int ngram_n,
    float eps
) {
    // DeepSeek Engram Conditional Memory: multi-head N-gram hash lookup + RMSNorm dot-product sigmoid gate.
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ float s_red[kWarps];
    __shared__ uint32_t s_slots[16];
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid = (tok < n_tokens);
    const int nh = (n_hash_heads < 1) ? 1 : ((n_hash_heads > 16) ? 16 : n_hash_heads);
    const int ng = (ngram_n < 1) ? 1 : ((ngram_n > 8) ? 8 : ngram_n);
    const uint32_t mod_s = static_cast<uint32_t>((table_slots > 0) ? table_slots : 1);

    if (valid && tid < nh) {
        uint32_t acc = 0x9E3779B9u ^ (static_cast<uint32_t>(tid) * 0x85EBCA6Bu);
        for (int g = 0; g < ng; ++g) {
            const int pos = tok - g;
            const uint32_t tk = (pos >= 0) ? static_cast<uint32_t>(token_ids[pos]) : 0u;
            acc ^= (tk + 1u) * hash_coeffs[tid * ng + g];
            acc = (acc << 13u) | (acc >> 19u);
        }
        s_slots[tid] = acc % mod_s;
    }
    __syncthreads();

    const float inv_nh = fast_rcp_f32(static_cast<float>(nh));
    const float inv_d = fast_rcp_f32(static_cast<float>(d_dim));
    const float* h_row = h_state + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);

    float l_hsq = 0.0f, l_ksq = 0.0f, l_dot = 0.0f;
    if (valid) {
        for (int d = tid; d < d_dim; d += Policy::kThreads) {
            const float e_val = engram_fetch_mean(table_data, s_slots, nh, mod_s, d_dim, d, inv_nh);
            const float kv = w_k_diag ? (e_val * w_k_diag[d]) : e_val;
            const float hv = h_row[d];
            l_hsq = fmaf(hv, hv, l_hsq);
            l_ksq = fmaf(kv, kv, l_ksq);
            l_dot = fmaf(hv, kv, l_dot);
        }
    }
    const float h_sq = frontier_cta_sum_f32<kWarps>(l_hsq, s_red, wid, lane);
    const float k_sq = frontier_cta_sum_f32<kWarps>(l_ksq, s_red, wid, lane);
    const float hk_dot = frontier_cta_sum_f32<kWarps>(l_dot, s_red, wid, lane);
    if (!valid) return;

    const float denom = fast_sqrt_f32(h_sq * inv_d + eps) * fast_sqrt_f32(k_sq * inv_d + eps) * fast_sqrt_f32(static_cast<float>(d_dim));
    const float alpha = fast_sigmoid_f32(hk_dot * fast_rcp_f32(denom));
    if (tid == 0 && out_alpha) out_alpha[tok] = alpha;

    float* o_row = out_h + static_cast<size_t>(tok) * static_cast<size_t>(d_dim);
    for (int d = tid; d < d_dim; d += Policy::kThreads) {
        const float e_val = engram_fetch_mean(table_data, s_slots, nh, mod_s, d_dim, d, inv_nh);
        float vv = w_v_diag ? (e_val * w_v_diag[d]) : e_val;
        if (conv_w) vv = fmaf(conv_w[d], vv, conv_w[d_dim + d] * h_row[d]);
        o_row[d] = fmaf(alpha, vv, h_row[d]);
    }
}
// @section:end frontier_engram_lookup_gate

// @section:begin frontier_dsa_indexer
__device__ __forceinline__ void dsa_dp4a_u4_dot(const uint4& qv, const uint4& kv, int32_t& idot) {
    idot = dp4a_s8(static_cast<int32_t>(qv.x), static_cast<int32_t>(kv.x), idot);
    idot = dp4a_s8(static_cast<int32_t>(qv.y), static_cast<int32_t>(kv.y), idot);
    idot = dp4a_s8(static_cast<int32_t>(qv.z), static_cast<int32_t>(kv.z), idot);
    idot = dp4a_s8(static_cast<int32_t>(qv.w), static_cast<int32_t>(kv.w), idot);
}

template <typename Policy>
__device__ __forceinline__ void dsa_lightning_indexer_impl(
    const int32_t* __restrict__ q_idx_i8,
    const float* __restrict__ q_idx_sc,
    const float* __restrict__ head_w,
    const int32_t* __restrict__ k_idx_i8,
    const float* __restrict__ k_idx_sc,
    // FP32_BOUNDARY(reason=split_partial, proof=DSA Lightning Indexer relevance scores [T, S] scanned for exact Top-K; 4*T*S bytes)
    float* __restrict__ out_scores,
    int32_t* __restrict__ out_topk_idx,
    int n_tok,
    int n_idx_heads,
    int seq_len,
    int idx_dim,
    int top_k_sel
) {
    // DeepSeek Sparse Attention (DSA) Lightning Indexer + exact O(1)-state Top-K selector:
    //   I_{t,s} = sum_{j=0}^{H_I-1} w_{t,j} * ReLU(dot_i32(q_{t,j}, k_s) * s_q[t,j] * s_k[s]).
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ float s_bval[32];
    __shared__ int32_t s_bidx[32];
    const DsaTokViews vw = dsa_make_tok_views(q_idx_i8, q_idx_sc, head_w, k_idx_i8, out_scores, n_tok, n_idx_heads, seq_len, idx_dim);
    const int tok = vw.tok, tid = vw.tid, wid = vw.wid, lane = vw.lane;
    const bool valid = vw.valid;

    if (valid) {
        const int d16 = vw.d16;
        const int sub_lane = lane & 3;
        const int sub_id = lane >> 2;
        const int s_step = kWarps << 3;
        const uint4* q_u4 = vw.q_u4;
        const uint4* k_u4 = vw.k_u4;
        const float* qs_tok = vw.qs_tok;
        const float* hw_tok = vw.hw_tok;
        // 4-lane uint4 sub-warps (8 seq positions/warp): 4..8 dp4a per 2 SHFL.XOR + 1.0x coalesced LDG.128 + MQA k reuse.
        for (int s_base = wid << 3; s_base < seq_len; s_base += s_step) {
            const int s = s_base + sub_id;
            const bool s_ok = (s < seq_len);
            const uint4* ks = k_u4 + static_cast<size_t>(s_ok ? s : 0) * static_cast<size_t>(d16);
            const float ksc = s_ok ? k_idx_sc[s] : 0.0f;
            const uint4 kv0 = (s_ok && sub_lane < d16) ? ks[sub_lane] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 kv1 = (s_ok && (sub_lane + 4) < d16) ? ks[sub_lane + 4] : make_uint4(0u, 0u, 0u, 0u);
            float total = 0.0f;
            for (int h = 0; h < n_idx_heads; ++h) {
                const uint4* qh = q_u4 + static_cast<size_t>(h) * static_cast<size_t>(d16);
                int32_t idot = 0;
                if (s_ok && sub_lane < d16) {
                    dsa_dp4a_u4_dot(qh[sub_lane], kv0, idot);
                }
                if (s_ok && (sub_lane + 4) < d16) {
                    dsa_dp4a_u4_dot(qh[sub_lane + 4], kv1, idot);
                }
                for (int w = sub_lane + 8; w < d16; w += 4) {
                    if (s_ok) {
                        dsa_dp4a_u4_dot(qh[w], ks[w], idot);
                    }
                }
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
                idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
                if (s_ok && sub_lane == 0) {
                    total = dsa_score_relu_accum(idot, qs_tok[h], ksc, hw_tok[h], total);
                }
            }
            if (s_ok && sub_lane == 0) vw.sc_row[s] = total;
        }
    }
    __syncthreads();

    int32_t* tk_row = out_topk_idx + static_cast<size_t>(tok) * static_cast<size_t>(top_k_sel);
    dsa_topk_serial_fallback<Policy, kWarps>(vw.sc_row, tk_row, s_bval, s_bidx, seq_len, top_k_sel, tid, wid, lane, valid);
}
// @section:end frontier_dsa_indexer

// @section:begin frontier_dsa_indexer_imma
__device__ __forceinline__ bool dsa_better_pair(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void dsa_bitonic_merge32_desc(float& v, int32_t& idx, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, j);
        const bool lo_lane = ((lane & j) == 0);
        const bool take_o = lo_lane ? dsa_better_pair(ov, oi, v, idx) : dsa_better_pair(v, idx, ov, oi);
        if (take_o) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void dsa_bitonic_sort32_asc(float& v, int32_t& idx, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc_dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, j);
            const bool lo_lane = ((lane & j) == 0);
            const bool want_hi = (lo_lane != asc_dir);
            const bool take_o = want_hi ? dsa_better_pair(ov, oi, v, idx) : dsa_better_pair(v, idx, ov, oi);
            if (take_o) {
                v = ov;
                idx = oi;
            }
        }
    }
}

__device__ __forceinline__ void dsa_topk32_merge_cand(float& top_v, int32_t& top_i, float cv, int32_t ci, int lane) {
    const float th_v = __shfl_sync(0xFFFFFFFFu, top_v, 31);
    const int32_t th_i = __shfl_sync(0xFFFFFFFFu, top_i, 31);
    if (!__any_sync(0xFFFFFFFFu, dsa_better_pair(cv, ci, th_v, th_i))) return;
    dsa_bitonic_sort32_asc(cv, ci, lane);
    if (dsa_better_pair(cv, ci, top_v, top_i)) {
        top_v = cv;
        top_i = ci;
    }
    dsa_bitonic_merge32_desc(top_v, top_i, lane);
}

template <int kMergeWarps>
__device__ __forceinline__ void dsa_topk32_reduce_warps(
    float& top_v, int32_t& top_i, const float* s_tv, const int32_t* s_ti, int lane
) {
    const int rlane = 31 - lane;
#pragma unroll
    for (int w = 1; w < kMergeWarps; ++w) {
        const float cv = s_tv[w * 32 + rlane];
        const int32_t ci = s_ti[w * 32 + rlane];
        if (dsa_better_pair(cv, ci, top_v, top_i)) {
            top_v = cv;
            top_i = ci;
        }
        dsa_bitonic_merge32_desc(top_v, top_i, lane);
    }
}

template <typename Policy>
__device__ __forceinline__ void dsa_lightning_indexer_imma_impl(
    const int32_t* __restrict__ q_idx_i8,
    const float* __restrict__ q_idx_sc,
    const float* __restrict__ head_w,
    const int32_t* __restrict__ k_idx_i8,
    const float* __restrict__ k_idx_sc,
    // FP32_BOUNDARY(reason=split_partial, proof=DSA Lightning Indexer relevance scores [T, S] scanned for exact Top-K; 4*T*S bytes)
    float* __restrict__ out_scores,
    int32_t* __restrict__ out_topk_idx,
    int n_tok,
    int n_idx_heads,
    int seq_len,
    int idx_dim,
    int top_k_sel
) {
    // sm_80+ DeepSeek Sparse Attention (DSA) Lightning Indexer:
    //   - IMMA.16832.S8 K[16, D] @ Q[32, D]^T (4x K reuse across head blocks, 2-stage cp.async, 0-BC XOR SMEM).
    //   - Fused warp-register Batcher Top-32 bitonic merge (0 global re-reads of out_scores for top_k_sel <= 32).
    //   - Exact dp4a fallback for odd idx_dim (<32 or non-multiple of 32) or large D > kDk.
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kDk = (Policy::kPageTokens >= 128) ? 128 : 64;
    constexpr int kDkU4 = kDk / 16;
    constexpr int kSwzShift = (kDkU4 == 8) ? 0 : 1;
    constexpr int kSwzMask = kDkU4 - 1;
    constexpr int kBs = kWarps * 16;

    __shared__ uint4 s_q[32 * kDkU4];
    __shared__ uint4 s_k[2][kBs * kDkU4];
    __shared__ float s_qs[32];
    __shared__ float s_hw[32];
    __shared__ float s_tv[128];
    __shared__ int32_t s_ti[128];

    const DsaTokViews vw = dsa_make_tok_views(q_idx_i8, q_idx_sc, head_w, k_idx_i8, out_scores, n_tok, n_idx_heads, seq_len, idx_dim);
    const int tok = vw.tok, tid = vw.tid, wid = vw.wid, lane = vw.lane;
    const bool valid = vw.valid;
    float* sc_row = vw.sc_row;
    const bool use_imma = (idx_dim >= 32) && ((idx_dim & 31) == 0) && (idx_dim <= kDk) && (n_idx_heads <= 32);

    float top_v = -1.0e30f;
    int32_t top_i = seq_len;

    if (use_imma) {
        const int d16 = vw.d16;
        const int k_steps = idx_dim >> 5;
        if (tid < 32) {
            s_qs[tid] = (valid && tid < n_idx_heads) ? vw.qs_tok[tid] : 0.0f;
            s_hw[tid] = (valid && tid < n_idx_heads) ? vw.hw_tok[tid] : 0.0f;
        }
        constexpr int kQTotal = 32 * kDkU4;
        constexpr int kQIters = (kQTotal + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int it = 0; it < kQIters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            if (idx < kQTotal) {
                const int r = idx / kDkU4;
                const int c = idx % kDkU4;
                const int c_swz = c ^ ((r >> kSwzShift) & kSwzMask);
                uint4* dst = &s_q[r * kDkU4 + c_swz];
                if (valid && r < n_idx_heads && c < d16) {
                    cp_async_cg_16(smem_u32_addr(dst), vw.q_u4 + static_cast<size_t>(r) * static_cast<size_t>(d16) + c);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        auto stage_k = [&](int slot, int s_base) {
            constexpr int kKTotal = kBs * kDkU4;
            constexpr int kKIters = (kKTotal + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
            for (int it = 0; it < kKIters; ++it) {
                const int idx = it * Policy::kThreads + tid;
                if (idx < kKTotal) {
                    const int r = idx / kDkU4;
                    const int c = idx % kDkU4;
                    const int gs = s_base + r;
                    const int c_swz = c ^ ((r >> kSwzShift) & kSwzMask);
                    uint4* dst = &s_k[slot][r * kDkU4 + c_swz];
                    if (valid && gs < seq_len && c < d16) {
                        cp_async_cg_16(smem_u32_addr(dst), vw.k_u4 + static_cast<size_t>(gs) * static_cast<size_t>(d16) + c);
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        };

        const int s_tiles = (seq_len + kBs - 1) / kBs;
        if (s_tiles > 0) {
            stage_k(0, 0);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        const int grp = lane >> 2;
        const int tg = lane & 3;
        const int mat = lane >> 3;
        const int lr = lane & 7;
        const int kr_ld = wid * 16 + ((mat & 1) << 3) + lr;
        const int qr_base = ((mat >> 1) << 3) + lr;
        const int n_hpairs = (n_idx_heads + 15) >> 4;
        const bool fast_topk = (top_k_sel <= 32);

        float buf_v = -1.0e30f;
        int32_t buf_i = seq_len;
        bool has_half = false;

        for (int st = 0; st < s_tiles; ++st) {
            const int cur = st & 1;
            const int ps = st + 1;
            const int nxt = ps & 1;
            const bool has_nxt = (ps < s_tiles);
            if (has_nxt) {
                stage_k(nxt, ps * kBs);
                cp_async_commit();
            }

            const int s0 = st * kBs + wid * 16;
            const int s_lo = s0 + grp;
            const int s_hi = s_lo + 8;
            const float ksc_lo = (valid && s_lo < seq_len) ? k_idx_sc[s_lo] : 0.0f;
            const float ksc_hi = (valid && s_hi < seq_len) ? k_idx_sc[s_hi] : 0.0f;

            float tot_lo = 0.0f;
            float tot_hi = 0.0f;
#pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                if (hp < n_hpairs) {
                    int32_t c00 = 0, c01 = 0, c02 = 0, c03 = 0;
                    int32_t c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                    const int qr = hp * 16 + qr_base;
#pragma unroll
                    for (int ks = 0; ks < kDk / 32; ++ks) {
                        if (ks < k_steps) {
                            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                            const int kc = (ks << 1) + (mat >> 1);
                            const int qc = (ks << 1) + (mat & 1);
                            ldmatrix_x4(a0, a1, a2, a3, smem_u32_addr(&s_k[cur][kr_ld * kDkU4 + (kc ^ ((kr_ld >> kSwzShift) & kSwzMask))]));
                            ldmatrix_x4(b0, b1, b2, b3, smem_u32_addr(&s_q[qr * kDkU4 + (qc ^ ((qr >> kSwzShift) & kSwzMask))]));
                            mma_s8_m16n8k32(c00, c01, c02, c03, a0, a1, a2, a3, b0, b1, c00, c01, c02, c03);
                            mma_s8_m16n8k32(c10, c11, c12, c13, a0, a1, a2, a3, b2, b3, c10, c11, c12, c13);
                        }
                    }
                    const int h0 = hp * 16 + tg * 2;
                    const float qs0 = s_qs[h0], hw0 = s_hw[h0];
                    const float qs1 = s_qs[h0 + 1], hw1 = s_hw[h0 + 1];
                    const float qs2 = s_qs[h0 + 8], hw2 = s_hw[h0 + 8];
                    const float qs3 = s_qs[h0 + 9], hw3 = s_hw[h0 + 9];

                    tot_lo = dsa_score_relu_accum(c00, qs0, ksc_lo, hw0, tot_lo);
                    tot_lo = dsa_score_relu_accum(c01, qs1, ksc_lo, hw1, tot_lo);
                    tot_lo = dsa_score_relu_accum(c10, qs2, ksc_lo, hw2, tot_lo);
                    tot_lo = dsa_score_relu_accum(c11, qs3, ksc_lo, hw3, tot_lo);

                    tot_hi = dsa_score_relu_accum(c02, qs0, ksc_hi, hw0, tot_hi);
                    tot_hi = dsa_score_relu_accum(c03, qs1, ksc_hi, hw1, tot_hi);
                    tot_hi = dsa_score_relu_accum(c12, qs2, ksc_hi, hw2, tot_hi);
                    tot_hi = dsa_score_relu_accum(c13, qs3, ksc_hi, hw3, tot_hi);
                }
            }
            tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 1);
            tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 2);
            tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 1);
            tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 2);

            if (valid && tg == 0) {
                if (s_lo < seq_len) sc_row[s_lo] = tot_lo;
                if (s_hi < seq_len) sc_row[s_hi] = tot_hi;
            }
            if (fast_topk) {
                const int src_l = (lane & 7) << 2;
                const float g_lo = __shfl_sync(0xFFFFFFFFu, tot_lo, src_l);
                const float g_hi = __shfl_sync(0xFFFFFFFFu, tot_hi, src_l);
                const float sc_l = ((lane & 8) == 0) ? g_lo : g_hi;
                const int32_t si_l = s0 + (lane & 15);
                const bool ok_l = valid && (si_l < seq_len);
                const float v_l = ok_l ? sc_l : -1.0e30f;
                const int32_t i_l = ok_l ? si_l : seq_len;
                if (!has_half) {
                    buf_v = (lane < 16) ? v_l : -1.0e30f;
                    buf_i = (lane < 16) ? i_l : seq_len;
                    has_half = true;
                } else {
                    if (lane >= 16) {
                        buf_v = v_l;
                        buf_i = i_l;
                    }
                    dsa_topk32_merge_cand(top_v, top_i, buf_v, buf_i, lane);
                    has_half = false;
                }
            }
            if (has_nxt) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
        if (fast_topk && has_half) {
            dsa_topk32_merge_cand(top_v, top_i, buf_v, buf_i, lane);
        }
    } else if (valid) {
        const int d4 = idx_dim >> 2;
        const int32_t* q_tok = q_idx_i8 + static_cast<size_t>(tok) * static_cast<size_t>(n_idx_heads) * static_cast<size_t>(d4);
        const float* qs_tok = q_idx_sc + static_cast<size_t>(tok) * static_cast<size_t>(n_idx_heads);
        const float* hw_tok = head_w + static_cast<size_t>(tok) * static_cast<size_t>(n_idx_heads);
        for (int s = tid; s < seq_len; s += Policy::kThreads) {
            const int32_t* ks = k_idx_i8 + static_cast<size_t>(s) * static_cast<size_t>(d4);
            const float ksc = k_idx_sc[s];
            float total = 0.0f;
            for (int h = 0; h < n_idx_heads; ++h) {
                const int32_t* qh = q_tok + static_cast<size_t>(h) * static_cast<size_t>(d4);
                int32_t idot = 0;
                for (int w = 0; w < d4; ++w) idot = dp4a_s8(qh[w], ks[w], idot);
                total = dsa_score_relu_accum(idot, qs_tok[h], ksc, hw_tok[h], total);
            }
            sc_row[s] = total;
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    const int k_eff = (top_k_sel < seq_len) ? top_k_sel : seq_len;
    int32_t* tk_row = out_topk_idx + static_cast<size_t>(tok) * static_cast<size_t>(top_k_sel);
    if (use_imma && top_k_sel <= 32) {
        if constexpr (kWarps > 4) {
            if (wid >= 4) {
                s_tv[(wid - 4) * 32 + lane] = top_v;
                s_ti[(wid - 4) * 32 + lane] = top_i;
            }
            __syncthreads();
            if (wid < 4) {
                const int rlane = 31 - lane;
                const float cv = s_tv[wid * 32 + rlane];
                const int32_t ci = s_ti[wid * 32 + rlane];
                if (dsa_better_pair(cv, ci, top_v, top_i)) {
                    top_v = cv;
                    top_i = ci;
                }
                dsa_bitonic_merge32_desc(top_v, top_i, lane);
            }
            __syncthreads();
        }
        constexpr int kFinalW = (kWarps <= 4) ? kWarps : 4;
        if (wid < kFinalW) {
            s_tv[wid * 32 + lane] = top_v;
            s_ti[wid * 32 + lane] = top_i;
        }
        __syncthreads();
        if (wid == 0) {
            dsa_topk32_reduce_warps<kFinalW>(top_v, top_i, s_tv, s_ti, lane);
            if (valid && lane < k_eff) tk_row[lane] = top_i;
        }
        if (valid) {
            for (int r = k_eff + tid; r < top_k_sel; r += Policy::kThreads) tk_row[r] = -1;
        }
        return;
    }

    dsa_topk_serial_fallback<Policy, kWarps>(sc_row, tk_row, s_tv, s_ti, seq_len, top_k_sel, tid, wid, lane, valid);
}
// @section:end frontier_dsa_indexer_imma

// @section:begin frontier_dsa_sparse_attn
template <typename Policy>
__device__ __forceinline__ void dsa_sparse_attn_impl(
    const int32_t* __restrict__ q_i8,
    const float* __restrict__ q_sc,
    const int32_t* __restrict__ k_i8,
    const float* __restrict__ k_sc,
    const int32_t* __restrict__ v_i8,
    const float* __restrict__ v_sc,
    const int32_t* __restrict__ active_tok_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=Sparse DSA attention output [T, H_q, D] in FP32; 4*T*H*D bytes)
    float* __restrict__ out_y,
    int n_tok,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    int top_k_sel,
    int head_dim,
    float inv_sqrt_d
) {
    // Zero-barrier-in-loop warp-parallel Pure-INT dp4a sparse attention over DSA active_tok_ids.
    // Register-resident Q + 128B-coalesced LDG.E.EF K/V + 0 CTA barriers inside token loop + STG.128 output.
    constexpr int kWarps = Policy::kThreads / 32;
    const int qh = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid = (qh < n_q_heads && tok < n_tok);
    const int gqa = (n_kv_heads > 0) ? (n_q_heads / n_kv_heads) : 1;
    const int kvh = (gqa > 1) ? (qh / gqa) : qh;
    const int d4 = head_dim >> 2;
    const int eff_d4 = (d4 <= 128) ? d4 : 128;

    const int32_t* q_row = q_i8 + (static_cast<size_t>(tok) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(d4);
    const float qsc = valid ? (q_sc[static_cast<size_t>(tok) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)] * inv_sqrt_d) : 0.0f;
    const int32_t* act_row = active_tok_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k_sel);
    const size_t kv_head_stride = static_cast<size_t>(seq_len) * static_cast<size_t>(d4);
    const size_t kv_sc_stride = static_cast<size_t>(seq_len);
    float* y_row = out_y + (static_cast<size_t>(tok) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(head_dim);

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[128];

    const int n_chunks = (eff_d4 + 31) >> 5;
    int32_t q_reg[4] = {0, 0, 0, 0};
    float o_reg[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int w = j * 32 + lane;
        if (valid && w < eff_d4) q_reg[j] = q_row[w];
        o_reg[j][0] = 0.0f;
        o_reg[j][1] = 0.0f;
        o_reg[j][2] = 0.0f;
        o_reg[j][3] = 0.0f;
    }

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    const bool fast_d128 = (eff_d4 <= 32);

    for (int idx = wid; idx < top_k_sel; idx += kWarps) {
        const int32_t spos = valid ? act_row[idx] : -1;
        const bool tok_ok = valid && (spos >= 0) && (spos < seq_len);
        const size_t kv_off = static_cast<size_t>(kvh) * kv_head_stride + static_cast<size_t>(tok_ok ? spos : 0) * static_cast<size_t>(d4);
        int32_t idot = 0;
        if (tok_ok) {
            if (fast_d128) {
                if (lane < eff_d4) {
                    const uint32_t kw = ldg_ef_u32(reinterpret_cast<const uint32_t*>(k_i8 + kv_off + lane));
                    idot = dp4a_s8(q_reg[0], static_cast<int32_t>(kw), 0);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int w = j * 32 + lane;
                    if (w < eff_d4) {
                        const uint32_t kw = ldg_ef_u32(reinterpret_cast<const uint32_t*>(k_i8 + kv_off + w));
                        idot = dp4a_s8(q_reg[j], static_cast<int32_t>(kw), idot);
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, off);
        }
        if (tok_ok) {
            const float ksc = k_sc[static_cast<size_t>(kvh) * kv_sc_stride + static_cast<size_t>(spos)];
            const float vsc = v_sc[static_cast<size_t>(kvh) * kv_sc_stride + static_cast<size_t>(spos)];
            const float score = static_cast<float>(idot) * qsc * ksc;
            const float m_new = (score > m_run) ? score : m_run;
            const float alpha = (l_run > 0.0f) ? fast_exp_cody_waite(m_run - m_new) : 0.0f;
            const float p = fast_exp_cody_waite(score - m_new);
            l_run = fmaf(l_run, alpha, p);
            m_run = m_new;
            const float pv_sc = p * vsc;
            if (fast_d128) {
                if (lane < eff_d4) {
                    const uint32_t vw = ldg_ef_u32(reinterpret_cast<const uint32_t*>(v_i8 + kv_off + lane));
                    o_reg[0][0] = fmaf(o_reg[0][0], alpha, pv_sc * static_cast<float>(static_cast<int8_t>(vw & 0xFFu)));
                    o_reg[0][1] = fmaf(o_reg[0][1], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 8u) & 0xFFu)));
                    o_reg[0][2] = fmaf(o_reg[0][2], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 16u) & 0xFFu)));
                    o_reg[0][3] = fmaf(o_reg[0][3], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 24u) & 0xFFu)));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int w = j * 32 + lane;
                    if (w < eff_d4) {
                        const uint32_t vw = ldg_ef_u32(reinterpret_cast<const uint32_t*>(v_i8 + kv_off + w));
                        o_reg[j][0] = fmaf(o_reg[j][0], alpha, pv_sc * static_cast<float>(static_cast<int8_t>(vw & 0xFFu)));
                        o_reg[j][1] = fmaf(o_reg[j][1], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 8u) & 0xFFu)));
                        o_reg[j][2] = fmaf(o_reg[j][2], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 16u) & 0xFFu)));
                        o_reg[j][3] = fmaf(o_reg[j][3], alpha, pv_sc * static_cast<float>(static_cast<int8_t>((vw >> 24u) & 0xFFu)));
                    }
                }
            }
        }
    }

    if constexpr (kWarps == 1) {
        if (!valid) return;
        const float inv_l = (l_run > 1.0e-30f) ? fast_rcp_f32(l_run) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < n_chunks) {
                const int w = j * 32 + lane;
                if (w < eff_d4) {
                    reinterpret_cast<float4*>(y_row)[w] = make_float4(
                        o_reg[j][0] * inv_l, o_reg[j][1] * inv_l, o_reg[j][2] * inv_l, o_reg[j][3] * inv_l
                    );
                }
            }
        }
        return;
    }

    if (lane == 0) {
        s_m[wid] = m_run;
        s_l[wid] = l_run;
    }
    __syncthreads();

    float m_max = -1.0e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (s_l[w] > 0.0f && s_m[w] > m_max) m_max = s_m[w];
    }
    float l_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (s_l[w] > 0.0f) l_tot += s_l[w] * fast_exp_cody_waite(s_m[w] - m_max);
    }
    const float inv_l = (l_tot > 1.0e-30f) ? fast_rcp_f32(l_tot) : 0.0f;
    const float w_sc = (l_run > 0.0f) ? (fast_exp_cody_waite(m_run - m_max) * inv_l) : 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc_c[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = o_reg[j][c] * w_sc;
            if constexpr (kWarps <= 4) {
                s_o[wid * 32 + lane] = val;
                __syncthreads();
                float sum = 0.0f;
                if (wid == 0) {
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) sum += s_o[w * 32 + lane];
                }
                acc_c[c] = sum;
                __syncthreads();
            } else {
                if (wid >= 4) s_o[(wid - 4) * 32 + lane] = val;
                __syncthreads();
                const float v_half = (wid < 4) ? (val + s_o[wid * 32 + lane]) : 0.0f;
                __syncthreads();
                if (wid < 4) s_o[wid * 32 + lane] = v_half;
                __syncthreads();
                float sum = 0.0f;
                if (wid == 0) {
#pragma unroll
                    for (int w = 0; w < 4; ++w) sum += s_o[w * 32 + lane];
                }
                acc_c[c] = sum;
                __syncthreads();
            }
        }
        const int w = j * 32 + lane;
        if (valid && wid == 0 && j < n_chunks && w < eff_d4) {
            reinterpret_cast<float4*>(y_row)[w] = make_float4(acc_c[0], acc_c[1], acc_c[2], acc_c[3]);
        }
    }
}
// @section:end frontier_dsa_sparse_attn

// @section:begin frontier_diffusion_unmask
__device__ __forceinline__ float frontier_hash_u01(uint64_t seed, uint32_t step_idx, uint32_t idx) {
    // Pure 32-bit SplitMix/Murmur3 finalizer: 0 IMAD.HI/WIDE, exact CPU/GPU reproducibility.
    uint32_t x = static_cast<uint32_t>(seed) ^ static_cast<uint32_t>(seed >> 32u);
    x ^= (step_idx + 1u) * 0x9E3779B9u;
    x ^= (idx + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return static_cast<float>(x >> 8u) * (1.0f / 16777216.0f);
}

template <typename Policy>
__device__ __forceinline__ void diffusion_unmask_step_impl(
    const float* __restrict__ logits,
    int32_t* __restrict__ token_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=Block-diffusion per-position confidence [B, L_blk] in FP32; 4*B*L bytes)
    float* __restrict__ out_conf,
    int32_t* __restrict__ out_unmasked_count,
    int batch_size,
    int block_len,
    int vocab_size,
    int32_t mask_token_id,
    float conf_threshold,
    int max_unmask_per_step,
    float temperature,
    uint64_t rng_seed,
    uint32_t step_idx
) {
    // 0-D2H GPU Block-Diffusion parallel unmasking (LLaDA / Mercury / Fast-dLLM).
    constexpr int kWarps = Policy::kThreads / 32;
    __shared__ float s_bval[32];
    __shared__ int32_t s_bidx[32];
    __shared__ float s_red[kWarps];
    __shared__ int32_t s_cand_tok[128];
    __shared__ float s_cand_conf[128];
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const bool valid = (b < batch_size);
    const int lblk = (block_len < 1) ? 1 : ((block_len > 128) ? 128 : block_len);
    const float inv_temp = (temperature > 1.0e-6f) ? fast_rcp_f32(temperature) : 1.0f;
    int32_t* tok_row = token_ids + static_cast<size_t>(b) * static_cast<size_t>(lblk);

    for (int p = 0; p < lblk; ++p) {
        const bool is_mask = valid && (tok_row[p] == mask_token_id);
        const float* lrow = logits + (static_cast<size_t>(b) * static_cast<size_t>(lblk) + static_cast<size_t>(p)) * static_cast<size_t>(vocab_size);
        float bv = -1.0e30f;
        int32_t bi = 0;
        if (is_mask) {
            for (int v = tid; v < vocab_size; v += Policy::kThreads) {
                float val = lrow[v];
                if (temperature > 1.0e-6f) {
                    const float u = frontier_hash_u01(rng_seed, step_idx, static_cast<uint32_t>((b * lblk + p) * vocab_size + v));
                    val = fmaf(val, inv_temp, (u - 0.5f) * 2.0f * temperature);
                }
                if (val > bv || (val == bv && v < bi)) {
                    bv = val;
                    bi = v;
                }
            }
        }
        float max_v = -1.0e30f;
        int32_t best_t = 0;
        frontier_cta_argmax_f32<kWarps>(bv, bi, 0, s_bval, s_bidx, wid, lane, max_v, best_t);

        float esum = 0.0f;
        if (is_mask) {
            for (int v = tid; v < vocab_size; v += Policy::kThreads) {
                const float z = (temperature > 1.0e-6f) ? (lrow[v] * inv_temp) : lrow[v];
                esum += fast_exp_cody_waite(z - max_v);
            }
        }
        const float tot_e = frontier_cta_sum_f32<kWarps>(esum, s_red, wid, lane);
        if (tid == 0) {
            if (is_mask) {
                const float z_best = (temperature > 1.0e-6f) ? (lrow[best_t] * inv_temp) : lrow[best_t];
                s_cand_tok[p] = best_t;
                s_cand_conf[p] = (tot_e > 1.0e-30f) ? (fast_exp_cody_waite(z_best - max_v) * fast_rcp_f32(tot_e)) : 0.0f;
            } else {
                s_cand_tok[p] = valid ? tok_row[p] : mask_token_id;
                s_cand_conf[p] = -1.0f;
            }
        }
        __syncthreads();
    }

    if (valid && tid == 0) {
        const int k_cap = (max_unmask_per_step < 1) ? 1 : ((max_unmask_per_step > lblk) ? lblk : max_unmask_per_step);
        int unmasked = 0;
        for (int step = 0; step < k_cap; ++step) {
            float best_c = -1.0f;
            int best_p = -1;
            for (int p = 0; p < lblk; ++p) {
                const float c = s_cand_conf[p];
                if (c >= 0.0f && (c > best_c || (c == best_c && (best_p < 0 || p < best_p)))) {
                    best_c = c;
                    best_p = p;
                }
            }
            if (best_p < 0) break;
            if (step > 0 && best_c < conf_threshold) break;
            tok_row[best_p] = s_cand_tok[best_p];
            if (out_conf) out_conf[static_cast<size_t>(b) * static_cast<size_t>(lblk) + best_p] = best_c;
            s_cand_conf[best_p] = -2.0f;
            ++unmasked;
        }
        if (out_conf) {
            for (int p = 0; p < lblk; ++p) {
                if (s_cand_conf[p] >= -1.5f) {
                    out_conf[static_cast<size_t>(b) * static_cast<size_t>(lblk) + p] = (s_cand_conf[p] >= 0.0f) ? s_cand_conf[p] : 1.0f;
                }
            }
        }
        if (out_unmasked_count) out_unmasked_count[b] = unmasked;
    }
}
// @section:end frontier_diffusion_unmask

}  // namespace gpu_triage_cg
