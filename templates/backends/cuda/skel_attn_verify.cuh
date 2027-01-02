#pragma once
// Multi-token T=2..24 speculative/tree-masked attention verify over quantized KV
// (q8, k5v5, k5v4, k4v4) + optional BMMA 1-bit coarse prefilter and integrated Split-KV.
// Zero #if __CUDA_ARCH__, zero FP16/BF16 KV buffers, zero ATOM/RED instructions.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_verify_bmma_helpers
__device__ __forceinline__ uint32_t verify_pack_k_sign_word(
    const uint32_t* __restrict__ kh_row,
    int word_idx,
    int head_dim
) {
    const int base_d = word_idx * 32;
    if (base_d >= head_dim) {
        return 0u;
    }
    uint32_t bits = 0u;
#pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
        const int d_w = base_d + w_i * 8;
        if (d_w < head_dim) {
            const uint32_t w = kh_row[word_idx * 4 + w_i];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (d_w + j < head_dim && ((w >> (j * 4)) & 0xFu) >= 8u) {
                    bits |= (1u << (w_i * 8 + j));
                }
            }
        }
    }
    return bits;
}

__device__ __forceinline__ uint32_t verify_pack_q_sign_word_global(
    const float* __restrict__ q_row,
    int word_idx,
    int head_dim
) {
    const int base_d = word_idx * 32;
    if (base_d >= head_dim) {
        return 0u;
    }
    uint32_t bits = 0u;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int d = base_d + j;
        if (d < head_dim && q_row[d] >= 0.0f) {
            bits |= (1u << j);
        }
    }
    return bits;
}

template <typename BmmaOp>
__device__ __forceinline__ uint32_t verify_bmma_screen8_exec(
    const float* __restrict__ q_row, const uint32_t* __restrict__ k_hi4,
    int kv_h, int kv_len, int t_base, int t_end, int d_nib, int d_bit, int head_dim, int lane
) {
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int tok_s = t_base + grp;
    const bool tok_ok = (tok_s < t_end && tok_s < kv_len);
    const uint32_t* kh_s = tok_ok ? (k_hi4 + (static_cast<size_t>(kv_h) * static_cast<size_t>(kv_len) + static_cast<size_t>(tok_s)) * static_cast<size_t>(d_nib)) : nullptr;
    int32_t acc0 = 0, acc1 = 0;
    for (int bs = 0; bs < d_bit; bs += 8) {
        const int w0 = bs + tg;
        const int w1 = w0 + 4;
        const uint32_t a0 = verify_pack_q_sign_word_global(q_row, w0, head_dim);
        const uint32_t a2 = verify_pack_q_sign_word_global(q_row, w1, head_dim);
        const uint32_t b0 = tok_ok ? verify_pack_k_sign_word(kh_s, w0, head_dim) : 0u;
        const uint32_t b1 = tok_ok ? verify_pack_k_sign_word(kh_s, w1, head_dim) : 0u;
        BmmaOp::step(a0, a2, b0, b1, w0, w1, head_dim, acc0, acc1);
    }
    uint32_t km = 0u;
    if (grp == 0) {
        if (BmmaOp::hit(acc0, head_dim)) km |= (1u << (tg * 2));
        if (BmmaOp::hit(acc1, head_dim)) km |= (1u << (tg * 2 + 1));
    }
    return __shfl_sync(0xFFFFFFFFu, km, 0) | __shfl_sync(0xFFFFFFFFu, km, 1)
         | __shfl_sync(0xFFFFFFFFu, km, 2) | __shfl_sync(0xFFFFFFFFu, km, 3);
}

template <typename BmmaOp>
struct VerifyBmmaScreen {
    static constexpr bool kActive = true;
    __device__ __forceinline__ static uint32_t screen8(
        const float* __restrict__ q_row, const uint32_t* __restrict__ k_hi4,
        int kv_h, int kv_len, int t_base, int t_end, int d_nib, int d_bit, int head_dim, int lane
    ) {
        return verify_bmma_screen8_exec<BmmaOp>(q_row, k_hi4, kv_h, kv_len, t_base, t_end, d_nib, d_bit, head_dim, lane);
    }
};
// @section:end attn_verify_bmma_helpers

// @section:begin attn_verify_bmma_swar
struct VerifyBmmaSwar {
    static constexpr bool kActive = false;
    __device__ __forceinline__ static uint32_t screen8(
        const float*, const uint32_t*, int, int, int, int, int, int, int, int
    ) { return 0xFFu; }
};
// @section:end attn_verify_bmma_swar

// @section:begin attn_verify_bmma_xor
struct VerifyBmmaXorOp {
    __device__ __forceinline__ static void step(
        uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, int, int, int, int32_t& acc0, int32_t& acc1
    ) {
        const BmmaD4 d = bmma_m16n8k256_xor_popc(a0, 0u, a2, 0u, b0, b1);
        acc0 += d.d0;
        acc1 += d.d1;
    }
    __device__ __forceinline__ static bool hit(int32_t acc, int head_dim) {
        return (head_dim - acc) * 4 >= head_dim;
    }
};

using VerifyBmmaXor = VerifyBmmaScreen<VerifyBmmaXorOp>;
// @section:end attn_verify_bmma_xor

// @section:begin attn_verify_bmma_and
struct VerifyBmmaAndOp {
    __device__ __forceinline__ static void step(
        uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, int w0, int w1, int head_dim, int32_t& acc0, int32_t& acc1
    ) {
        const uint32_t vm0 = (w0 * 32 >= head_dim) ? 0u : ((w0 * 32 + 32 <= head_dim) ? 0xFFFFFFFFu : ((1u << (head_dim - w0 * 32)) - 1u));
        const uint32_t vm1 = (w1 * 32 >= head_dim) ? 0u : ((w1 * 32 + 32 <= head_dim) ? 0xFFFFFFFFu : ((1u << (head_dim - w1 * 32)) - 1u));
        const BmmaAndD4 d_hi = bmma_m16n8k256_and_popc(a0, 0u, a2, 0u, b0, b1);
        const BmmaAndD4 d_lo = bmma_m16n8k256_and_popc((~a0) & vm0, 0u, (~a2) & vm1, 0u, (~b0) & vm0, (~b1) & vm1);
        acc0 += d_hi.d0 + d_lo.d0;
        acc1 += d_hi.d1 + d_lo.d1;
    }
    __device__ __forceinline__ static bool hit(int32_t acc, int head_dim) {
        return acc * 4 >= head_dim;
    }
};

using VerifyBmmaAnd = VerifyBmmaScreen<VerifyBmmaAndOp>;
// @section:end attn_verify_bmma_and

// @section:begin attn_verify_core
struct AttnVerifyTileAcc {
    float m_run;
    float l_run;
    float o[4];
};

__device__ __forceinline__ AttnVerifyTileAcc attn_verify_acc_init() {
    return AttnVerifyTileAcc{-1.0e30f, 0.0f, {0.0f, 0.0f, 0.0f, 0.0f}};
}

__device__ __forceinline__ void attn_verify_load_q_cached(
    const float* __restrict__ q_row,
    float q_reg[8],
    int head_dim,
    int lane,
    int d_base
) {
    // Coalesced global load of up to 256 query floats + register shuffle to lane-strided dn*8+[0..7] layout (1.0x global UA, 0 SMEM).
    const int src_m = lane >> 2;
    const int src_base = (lane & 3) << 3;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        q_reg[k] = 0.0f;
    }
    for (int m = 0; m < 8; ++m) {
        const int d = d_base + m * 32 + lane;
        const float qc = (d < head_dim) ? q_row[d] : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sv = __shfl_sync(0xFFFFFFFFu, qc, src_base | k);
            if (src_m == m) {
                q_reg[k] = sv;
            }
        }
    }
}

__device__ __forceinline__ void attn_verify_load_q4_cached(
    const float* __restrict__ q_row,
    float q_reg[4],
    int head_dim,
    int lane,
    int d_base
) {
    // Coalesced global load of up to 128 query floats + warp shuffle to lane-strided dw*4+[0..3] layout (1.0x global UA, 0 SMEM).
    const int src_m = lane >> 3;
    const int src_base = (lane & 7) << 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        q_reg[k] = 0.0f;
    }
    for (int m = 0; m < 4; ++m) {
        const int d = d_base + m * 32 + lane;
        const float qc = (d < head_dim) ? q_row[d] : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float sv = __shfl_sync(0xFFFFFFFFu, qc, src_base | k);
            if (src_m == m) {
                q_reg[k] = sv;
            }
        }
    }
}

__device__ __forceinline__ float verify_dot_s8x8_reg(const float q_reg[8], int32_t even_s8, int32_t odd_s8, float acc) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = fmaf(q_reg[j * 2], static_cast<float>(static_cast<int8_t>((static_cast<uint32_t>(even_s8) >> (j * 8)) & 0xFFu)), acc);
        acc = fmaf(q_reg[j * 2 + 1], static_cast<float>(static_cast<int8_t>((static_cast<uint32_t>(odd_s8) >> (j * 8)) & 0xFFu)), acc);
    }
    return acc;
}

template <int KvMode>
__device__ __forceinline__ float verify_qk_nib_dot(
    const uint32_t* __restrict__ kh,
    const uint32_t* __restrict__ kl,
    int dn,
    int d_nib,
    const float q_reg[8],
    float dot
) {
    if (dn >= d_nib) {
        return dot;
    }
    const uint32_t w = kh[dn];
    int32_t even_s8 = 0;
    int32_t odd_s8 = 0;
    if constexpr (KvMode == 1 || KvMode == 2 || KvMode == 4) {
        const uint32_t b = (kl[dn >> 2] >> ((dn & 3) * 8)) & 0xFFu;
        const uint32_t b_even = (b & 1u) | ((b >> 1u) & 2u) | ((b >> 2u) & 4u) | ((b >> 3u) & 8u);
        const uint32_t b_odd = ((b >> 1u) & 1u) | ((b >> 2u) & 2u) | ((b >> 3u) & 4u) | ((b >> 4u) & 8u);
        even_s8 = q5_hi4_lo1_to_s8x4(w, 0u, b_even);
        odd_s8 = q5_hi4_lo1_to_s8x4(w, 4u, b_odd);
    } else {
        even_s8 = q4_nibbles_to_s8x4(w, 0u);
        odd_s8 = q4_nibbles_to_s8x4(w, 4u);
    }
    return verify_dot_s8x8_reg(q_reg, even_s8, odd_s8, dot);
}

__device__ __forceinline__ void attn_verify_store_o_tile(
    float* __restrict__ dst_row,
    const AttnVerifyTileAcc& acc,
    int d_tile,
    int head_dim,
    int lane
) {
    const float inv_l = (acc.l_run > 0.0f) ? fast_rcp_f32(acc.l_run) : 0.0f;
#pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
        const int d_elem = d_tile + ds * 32 + lane;
        if (d_elem < head_dim) {
            dst_row[d_elem] = acc.o[ds] * inv_l;
        }
    }
}

__device__ __forceinline__ void attn_verify_online_scale(
    AttnVerifyTileAcc& acc,
    float& alpha,
    float& beta,
    float ms,
    float ls
) {
    const float m_new = fmaxf(acc.m_run, ms);
    alpha = (acc.l_run > 0.0f) ? fast_exp_cody_waite(acc.m_run - m_new) : 0.0f;
    beta = ls * fast_exp_cody_waite(ms - m_new);
    acc.l_run = fmaf(acc.l_run, alpha, beta);
    acc.m_run = m_new;
}

template <typename Policy, int KvMode, bool SplitOut, typename BmmaOp>
__device__ __forceinline__ void attn_verify_range_impl(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ k_hi4,
    const uint32_t* __restrict__ k_lo1,
    const uint16_t* __restrict__ k_sc,
    const uint32_t* __restrict__ v_hi4,
    const uint32_t* __restrict__ v_lo1,
    const uint16_t* __restrict__ v_sc,
    const uint32_t* __restrict__ tree_mask,
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention verify FP32 output [T, H_q, D] consumed by host/epilogue; 4*T*H*D bytes)
    float* __restrict__ out_f32,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV Stage-1 partial O [S, T, H_q, D] consumed once by Stage-2 deterministic reduce)
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_h,
    int tok,
    size_t ml_idx,
    int t_start,
    int t_end,
    int n_tok,
    int n_q_heads,
    int n_kv_heads,
    int kv_len,
    int head_dim,
    float inv_sqrt_d
) {
    // KvMode: 0=q8, 1=k5v5, 2=k5v4, 3=k4v4, 4=bmma_prefilter (scores 1b key sign plane + exact K5V5).
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kv_denom = max(1, n_kv_heads);
    int gqa = 1;
    for (int g = 2; g <= 64; ++g) {
        if (g * kv_denom <= n_q_heads) {
            gqa = g;
        }
    }
    int kv_h = 0;
    if (gqa == 1) {
        kv_h = q_h;
    } else if ((gqa & (gqa - 1)) == 0) {
        int sh = 0;
#pragma unroll 1
        for (int b = gqa; b > 1; b >>= 1) ++sh;
        kv_h = q_h >> sh;
    } else {
        int acc = gqa;
#pragma unroll 1
        while (acc <= q_h) { acc += gqa; ++kv_h; }
    }
    const int q_off = (tok * n_q_heads + q_h) * head_dim;
    const uint32_t tmask = tree_mask[tok];
    const int d_words = head_dim >> 2;
    const int d_nib = head_dim >> 3;
    const int d_bit = head_dim >> 5;
    const int prefix_len = max(0, kv_len - n_tok);

    const float logit_scale = inv_sqrt_d;
    float q_reg0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (KvMode == 0) {
        attn_verify_load_q4_cached(q_f32 + q_off, q_reg0, head_dim, lane, 0);
    } else {
        attn_verify_load_q_cached(q_f32 + q_off, q_reg0, head_dim, lane, 0);
    }
    for (int d_tile = 0; d_tile < head_dim; d_tile += 128) {
        AttnVerifyTileAcc acc = attn_verify_acc_init();
        uint32_t bmma_keep = 0xFFu;
        int bmma_t0 = -1000;

        for (int t = t_start; t < t_end; ++t) {
            // KvMode==4: 1-bit sign coarse Hamming screen before exact K5V5 (keeps sink[0..3] and local window).
            // BmmaOp: VerifyBmmaXor (sm_80..89), VerifyBmmaAnd (sm_90a), VerifyBmmaSwar (fallback).
            if constexpr (KvMode == 4 && BmmaOp::kActive) {
                if ((t - t_start) % 8 == 0) {
                    bmma_t0 = t;
                    bmma_keep = BmmaOp::screen8(
                        q_f32 + q_off, k_hi4, kv_h, kv_len, t, t_end, d_nib, d_bit, head_dim, lane
                    );
                }
            }
            if (t >= prefix_len) {
                const int dt = t - prefix_len;
                if (dt >= 32 || ((tmask >> dt) & 1u) == 0u) {
                    continue;
                }
            }
            const int kv_row = kv_h * kv_len + t;
            if constexpr (KvMode == 4) {
                if (t >= 4 && t + 4 < prefix_len) {
                    if constexpr (BmmaOp::kActive) {
                        if (((bmma_keep >> (t - bmma_t0)) & 1u) == 0u) {
                            continue;
                        }
                    } else {
                        const uint32_t* kh_s = k_hi4 + static_cast<size_t>(kv_row) * static_cast<size_t>(d_nib);
                        int match_b = 0;
                        for (int q_blk = 0; q_blk < d_nib; q_blk += 32) {
                            const int dn = q_blk + lane;
                            uint32_t q_s = 0u, k_s = 0u;
                            if (q_blk == 0) {
                                if (dn < d_nib) {
                                    const uint32_t w = kh_s[dn];
#pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        q_s |= (q_reg0[j] >= 0.0f ? 1u : 0u) << j;
                                        k_s |= (((w >> (j * 4)) & 0xFu) >= 8u ? 1u : 0u) << j;
                                    }
                                    match_b += __popc(~(q_s ^ k_s) & 0xFFu);
                                }
                            } else {
                                float q_hi[8];
                                attn_verify_load_q_cached(q_f32 + q_off, q_hi, head_dim, lane, q_blk * 8);
                                if (dn < d_nib) {
                                    const uint32_t w = kh_s[dn];
#pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        q_s |= (q_hi[j] >= 0.0f ? 1u : 0u) << j;
                                        k_s |= (((w >> (j * 4)) & 0xFu) >= 8u ? 1u : 0u) << j;
                                    }
                                    match_b += __popc(~(q_s ^ k_s) & 0xFFu);
                                }
                            }
                        }
                        match_b = __shfl_sync(0xFFFFFFFFu, warp_sum_i32(match_b), 0);
                        if (match_b * 4 < head_dim) {
                            continue;
                        }
                    }
                }
            }
            const float ks = ue8m7_to_f32(k_sc[kv_row]);
            const float vs = ue8m7_to_f32(v_sc[kv_row]);

            // Compute Q.K dot product across head_dim using packed integer KV words (0 byte-wide LDG, 0 stride-8 q_f32 loads).
            float dot = 0.0f;
            if constexpr (KvMode == 0) {
                const uint32_t* kw = k_hi4 + static_cast<size_t>(kv_row) * static_cast<size_t>(d_words);
                for (int q_blk = 0; q_blk < d_words; q_blk += 32) {
                    const int dw = q_blk + lane;
                    float q_vals[4];
                    if (q_blk == 0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) q_vals[j] = q_reg0[j];
                    } else {
                        attn_verify_load_q4_cached(q_f32 + q_off, q_vals, head_dim, lane, q_blk * 4);
                    }
                    if (dw < d_words) {
                        const uint32_t w4 = kw[dw];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            dot = fmaf(q_vals[j], static_cast<float>(static_cast<int8_t>((w4 >> (j * 8)) & 0xFFu)), dot);
                        }
                    }
                }
            } else {
                const uint32_t* kh = k_hi4 + static_cast<size_t>(kv_row) * static_cast<size_t>(d_nib);
                const uint32_t* kl = (KvMode == 1 || KvMode == 2 || KvMode == 4)
                    ? (k_lo1 + static_cast<size_t>(kv_row) * static_cast<size_t>(d_bit))
                    : nullptr;
                for (int q_blk = 0; q_blk < d_nib; q_blk += 32) {
                    const int dn = q_blk + lane;
                    if (q_blk == 0) {
                        dot = verify_qk_nib_dot<KvMode>(kh, kl, dn, d_nib, q_reg0, dot);
                    } else {
                        float q_hi[8];
                        attn_verify_load_q_cached(q_f32 + q_off, q_hi, head_dim, lane, q_blk * 8);
                        dot = verify_qk_nib_dot<KvMode>(kh, kl, dn, d_nib, q_hi, dot);
                    }
                }
            }
            dot = warp_sum_f32(dot) * ks * logit_scale;

            float alpha = 0.0f, beta = 0.0f;
            attn_verify_online_scale(acc, alpha, beta, dot, 1.0f);
            const float p = beta;

#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                const int d_elem = d_tile + ds * 32 + lane;
                if (d_elem < head_dim) {
                    float vv = 0.0f;
                    if constexpr (KvMode == 0) {
                        const uint32_t vw = v_hi4[static_cast<size_t>(kv_row) * static_cast<size_t>(d_words) + (d_elem >> 2)];
                        vv = static_cast<float>(static_cast<int8_t>((vw >> ((d_elem & 3) * 8)) & 0xFFu)) * vs;
                    } else if constexpr (KvMode == 1 || KvMode == 4) {
                        const uint32_t vw = v_hi4[static_cast<size_t>(kv_row) * static_cast<size_t>(d_nib) + (d_elem >> 3)];
                        const uint32_t vb = (v_lo1[static_cast<size_t>(kv_row) * static_cast<size_t>(d_bit) + (d_elem >> 5)] >> (d_elem & 31)) & 1u;
                        const int q5 = static_cast<int>(((vw >> ((d_elem & 7) * 4)) & 0xFu) << 1u) | static_cast<int>(vb);
                        vv = static_cast<float>(q5 - 16) * vs;
                    } else {
                        const uint32_t vw = v_hi4[static_cast<size_t>(kv_row) * static_cast<size_t>(d_nib) + (d_elem >> 3)];
                        vv = static_cast<float>(static_cast<int>((vw >> ((d_elem & 7) * 4)) & 0xFu) - 8) * vs;
                    }
                    acc.o[ds] = fmaf(p, vv, acc.o[ds] * alpha);
                }
            }
        }
        if constexpr (SplitOut) {
            if (d_tile == 0 && lane == 0) {
                part_m[ml_idx] = (acc.l_run > 0.0f) ? acc.m_run : -1.0e30f;
                part_l[ml_idx] = acc.l_run;
            }
            attn_verify_store_o_tile(part_o + ml_idx * static_cast<size_t>(head_dim), acc, d_tile, head_dim, lane);
        } else {
            attn_verify_store_o_tile(out_f32 + q_off, acc, d_tile, head_dim, lane);
        }
    }
}
// @section:end attn_verify_core

// @section:begin attn_verify_splitkv
template <typename Policy, int KvMode, typename BmmaOp>
__device__ __forceinline__ void attn_verify_split_stage1_impl(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ k_hi4,
    const uint32_t* __restrict__ k_lo1,
    const uint16_t* __restrict__ k_sc,
    const uint32_t* __restrict__ v_hi4,
    const uint32_t* __restrict__ v_lo1,
    const uint16_t* __restrict__ v_sc,
    const uint32_t* __restrict__ tree_mask,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV Stage-1 partial O [S, T, H_q, D] consumed once by Stage-2 deterministic reduce)
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_tok,
    int n_q_heads,
    int n_kv_heads,
    int kv_len,
    int head_dim,
    int n_splits,
    int split_size_tok,
    float inv_sqrt_d
) {
    // Deterministic 2-stage Split-KV Stage 1 for multi-token verify (0 ATOM/RED, zero-overhead mask handling).
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int q_h = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid;
    const int tok = static_cast<int>(blockIdx.y);
    const int split_idx = static_cast<int>(blockIdx.z);
    if (q_h >= n_q_heads || tok >= n_tok || split_idx >= n_splits) {
        return;
    }
    const size_t ml_idx = (static_cast<size_t>(split_idx) * static_cast<size_t>(n_tok) + static_cast<size_t>(tok)) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
    const int tok_per_split = max(1, split_size_tok);
    const int t_start = split_idx * tok_per_split;
    const int t_end = min(kv_len, t_start + tok_per_split);
    attn_verify_range_impl<Policy, KvMode, true, BmmaOp>(
        q_f32, k_hi4, k_lo1, k_sc, v_hi4, v_lo1, v_sc, tree_mask,
        nullptr, part_o, part_m, part_l,
        q_h, tok, ml_idx, t_start, t_end, n_tok, n_q_heads, n_kv_heads, kv_len, head_dim, inv_sqrt_d
    );
}

template <typename Policy>
__device__ __forceinline__ void attn_verify_split_reduce_impl(
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV Stage-1 partial O [S, T, H_q, D] consumed once by Stage-2 deterministic reduce)
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention verify FP32 output [T, H_q, D] consumed by host/epilogue; 4*T*H*D bytes)
    float* __restrict__ out_f32,
    int n_tok,
    int n_q_heads,
    int head_dim,
    int n_splits
) {
    // Deterministic online-softmax merge over split=0..n_splits-1 (0 ATOM/RED, fixed order).
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_h = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (q_h >= n_q_heads || tok >= n_tok) {
        return;
    }
    const int q_off = (tok * n_q_heads + q_h) * head_dim;
    const size_t stride_s = static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads);
    const size_t bh = static_cast<size_t>(tok) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
    for (int d_tile = 0; d_tile < head_dim; d_tile += 128) {
        AttnVerifyTileAcc acc = attn_verify_acc_init();
        for (int s = 0; s < n_splits; ++s) {
            const size_t ml_idx = static_cast<size_t>(s) * stride_s + bh;
            const float ls = part_l[ml_idx];
            if (ls > 0.0f) {
                float alpha = 0.0f, beta = 0.0f;
                attn_verify_online_scale(acc, alpha, beta, part_m[ml_idx], ls);
                const float* po = part_o + ml_idx * static_cast<size_t>(head_dim);
#pragma unroll
                for (int ds = 0; ds < 4; ++ds) {
                    const int d_elem = d_tile + ds * 32 + lane;
                    if (d_elem < head_dim) {
                        acc.o[ds] = fmaf(po[d_elem], beta, acc.o[ds] * alpha);
                    }
                }
            }
        }
        attn_verify_store_o_tile(out_f32 + q_off, acc, d_tile, head_dim, lane);
    }
}
// @section:end attn_verify_splitkv

}  // namespace gpu_triage_cg
