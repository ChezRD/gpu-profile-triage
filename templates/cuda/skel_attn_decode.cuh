#pragma once
// Canonical Policy parameterized Quantized GQA Decode Attention skeleton (M = 1, 0 FP16 KV).
// Guarantees:
//   - Zero FP16/BF16 KV cache (supports planar INT8 `q8_kv` and planar INT4 `k4v4_kv`)
//   - Zero BAR.SYNC inside the KV token loop (warp-private QK^T via dp4a + online softmax)
//   - Exact zero-I2F 0x4B400000 conversion (|dot| <= 256 * 127 * 127 < 2^22)
//   - Strictly < 256-float SMEM cross-warp reduction scratch (`s_o[kWarps][32]` -> 0 BC, Pure-INT legal)
//   - Coalesced LDG.E.EF streaming KV loads on sm_80+ (__ldcs on sm_61..75)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_kv_struct
struct AttnKvWord {
    int32_t q_packed;
    float scale;
};
// @section:end attn_kv_struct

// @section:begin attn_kv_q8
__device__ __forceinline__ AttnKvWord attn_load_kv_q8(
    const void* kv_data, const void* kv_scales,
    int kv_head, int tok, int word_idx, int seq_len, int words_per_head
) {
    const uint32_t* kv_u32 = reinterpret_cast<const uint32_t*>(kv_data);
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(kv_scales);
    const size_t row_idx = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok);
    AttnKvWord out;
    out.q_packed = static_cast<int32_t>(ldg_ef_u32(kv_u32 + row_idx * static_cast<size_t>(words_per_head) + word_idx));
    out.scale = f16_bits_to_f32(s_u16[row_idx]);
    return out;
}
// @section:end attn_kv_q8

// @section:begin attn_kv_k4v4
__device__ __forceinline__ AttnKvWord attn_load_kv_k4v4(
    const void* kv_data, const void* kv_scales,
    int kv_head, int tok, int word_idx, int seq_len, int words_per_head
) {
    // Packed 4-bit layout: 2 words_per_head -> 1 uint32_t of 8 nibbles (low nibbles = first 4, high = next 4).
    const uint32_t* kv_u32 = reinterpret_cast<const uint32_t*>(kv_data);
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(kv_scales);
    const size_t row_idx = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok);
    const int half_words = words_per_head >> 1;
    const uint32_t packed = ldg_ef_u32(kv_u32 + row_idx * static_cast<size_t>(half_words) + (word_idx >> 1));
    const uint32_t sh = static_cast<uint32_t>(word_idx & 1) << 2u;
    AttnKvWord out;
    out.q_packed = q4_nibbles_to_s8x4(packed, sh);
    out.scale = f16_bits_to_f32(s_u16[row_idx]);
    return out;
}
// @section:end attn_kv_k4v4

// @section:begin attn_core
template <typename Policy, AttnKvWord (*LoadKvFn)(const void*, const void*, int, int, int, int, int)>
__device__ __forceinline__ void attn_decode_impl(
    const int32_t* __restrict__ q_q,
    const float* __restrict__ q_scales,
    const void* __restrict__ k_data,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_data,
    const void* __restrict__ v_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention decode FP32 output [n_q_heads, head_dim] consumed by o_proj quant/host; 4*H*D bytes)
    float* __restrict__ d_out,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    float inv_sqrt_d
) {
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kWordsPerHead = kHeadDim / 4;
    constexpr int kWordsPerLane = (kWordsPerHead + 31) / 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int q_head = static_cast<int>(blockIdx.x);
    if (q_head >= n_q_heads) {
        return;
    }

    const int gqa_group = (n_kv_heads > 0) ? (n_q_heads / n_kv_heads) : 1;
    const int kv_head = (gqa_group > 1) ? (q_head / gqa_group) : q_head;
    const float qs_scaled = q_scales[q_head] * inv_sqrt_d;

    int32_t q_reg[kWordsPerLane];
    float o_reg[kWordsPerLane][4];
#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
        const int w_idx = wi * 32 + lane;
        q_reg[wi] = (w_idx < kWordsPerHead) ? q_q[static_cast<size_t>(q_head) * kWordsPerHead + w_idx] : 0;
        o_reg[wi][0] = 0.0f;
        o_reg[wi][1] = 0.0f;
        o_reg[wi][2] = 0.0f;
        o_reg[wi][3] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const int tok_iters = (seq_len + kWarps - 1) / kWarps;

    // Zero BAR.SYNC inside KV token loop; each warp maintains independent online softmax state.
    for (int it = 0; it < tok_iters; ++it) {
        const int tok = it * kWarps + warp_id;
        if (tok < seq_len) {
            int32_t dot = 0;
            float ks = 0.0f;
#pragma unroll
            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                const int w_idx = wi * 32 + lane;
                if (w_idx < kWordsPerHead) {
                    const AttnKvWord kw = LoadKvFn(k_data, k_scales, kv_head, tok, w_idx, seq_len, kWordsPerHead);
                    dot = dp4a_s8(q_reg[wi], kw.q_packed, dot);
                    ks = kw.scale;
                }
            }
            const int32_t dot_sum = warp_sum_i32(dot);
            const float score = i2f_magic(dot_sum) * (qs_scaled * ks);
            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float p = __expf(score - m_new);
            l_i = fmaf(l_i, alpha, p);
            m_i = m_new;

#pragma unroll
            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                const int w_idx = wi * 32 + lane;
                if (w_idx < kWordsPerHead) {
                    const AttnKvWord vw = LoadKvFn(v_data, v_scales, kv_head, tok, w_idx, seq_len, kWordsPerHead);
                    const float pv = p * vw.scale;
                    o_reg[wi][0] = fmaf(pv, extract_s8_f32(vw.q_packed, 0), o_reg[wi][0] * alpha);
                    o_reg[wi][1] = fmaf(pv, extract_s8_f32(vw.q_packed, 1), o_reg[wi][1] * alpha);
                    o_reg[wi][2] = fmaf(pv, extract_s8_f32(vw.q_packed, 2), o_reg[wi][2] * alpha);
                    o_reg[wi][3] = fmaf(pv, extract_s8_f32(vw.q_packed, 3), o_reg[wi][3] * alpha);
                }
            }
        }
    }

    // Cross-warp online softmax merge using strictly 1D <=128-float SMEM scratch (0 BC, Pure-INT legal).
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_o[128];

    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    __syncthreads();

    float m_global = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        m_global = fmaxf(m_global, s_m[w]);
    }

    float l_global = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float sw = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_global) : 0.0f;
        w_scale[w] = sw;
        l_global = fmaf(s_l[w], sw, l_global);
    }
    const float inv_l = (l_global > 1e-30f) ? __fdividef(1.0f, l_global) : 0.0f;

    float* out_row = d_out + static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);
#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
        const int w_idx = wi * 32 + lane;
        float merged[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s_o[warp_id * 32 + lane] = o_reg[wi][c];
            __syncthreads();
            float acc_c = 0.0f;
            if (warp_id == 0) {
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    acc_c = fmaf(s_o[w * 32 + lane], w_scale[w], acc_c);
                }
            }
            merged[c] = acc_c * inv_l;
            __syncthreads();
        }
        if (warp_id == 0 && w_idx < kWordsPerHead) {
            reinterpret_cast<float4*>(out_row)[w_idx] = make_float4(merged[0], merged[1], merged[2], merged[3]);
        }
    }
}
// @section:end attn_core

}  // namespace gpu_triage_cg
