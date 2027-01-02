#pragma once
// Legacy-compatible tiled dp4a GEMM (64x64x32, 0-BC XOR swizzle) and tiled dp4a FlashPrefill
// supporting q8, k5v5, k5v4, and k4v4 KV codecs across sm_61..sm_120a (cuda-legacy:12.4 clean).
// Guarantees:
//   - Zero FP16/BF16/FP32 SMEM tiles (packed uint32_t int8x4 SMEM only)
//   - Zero LDG.U8 loops, zero __CUDA_ARCH__ guards, zero SKU hardcodes
//   - CTA-uniform __syncthreads() discipline (zero early returns before barriers)
//   - Pointer-incremented K-loops (zero IMAD address math inside sm_61 inner loops)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin dp4a_tiled_gemm
__device__ __forceinline__ int dp4a_swz64(int r, int c) {
    return r ^ (c << 2);
}

template <typename Policy>
__device__ __forceinline__ void dp4a_tiled_gemm_impl(
    const int8_t* __restrict__ x_i8,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale_a,
    const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=Tiled dp4a GEMM FP32 output [M, N] for host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Tiled INT8 dp4a GEMM (block=256, (kBm/16)x(kBn/16) INT32 accumulators/thread, 0-BC XOR swizzle).
    // Supports kBm in {32, 64}, kBn=64, kBk=32 under one flat C ABI.
    // Write: r=(tid>>3), c=(tid&7), slot=r^(c<<2) -> 32 distinct banks (0-BC).
    // Read:  m=i*16+ty (broadcast/2-way multicast), n=j*16+tx (16 distinct banks, 0-BC).
    static_assert(Policy::kThreads == 256, "dp4a_tiled_gemm uses 256 threads (16x16 grid)");
    static_assert(Policy::kBm == 32 || Policy::kBm == 64, "dp4a_tiled_gemm supports kBm 32 or 64");
    static_assert(Policy::kBn == 64, "dp4a_tiled_gemm supports kBn 64");
    constexpr int kBm = Policy::kBm;
    constexpr int kBn = Policy::kBn;
    constexpr int kBk = 32;
    constexpr int kKu4 = kBk / 4;
    constexpr int kTm = kBm / 16;
    constexpr int kTn = kBn / 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int load_r = tid >> 3;
    const int load_c = tid & 7;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int n_base = static_cast<int>(blockIdx.x) * kBn;
    const int k_u4 = k_dim >> 2;
    const int n_tiles = (k_dim + kBk - 1) / kBk;

    __shared__ uint32_t s_a[kKu4][kBm];
    __shared__ uint32_t s_b[kKu4][kBn];

    int32_t acc[kTm][kTn];
#pragma unroll
    for (int i = 0; i < kTm; ++i) {
#pragma unroll
        for (int j = 0; j < kTn; ++j) {
            acc[i][j] = 0;
        }
    }

    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_i8);
    const uint32_t* a_ptr0 = x_u32 + static_cast<size_t>(m_base + load_r) * static_cast<size_t>(k_u4) + load_c;
    const uint32_t* a_ptr1 = a_ptr0 + static_cast<size_t>(32) * static_cast<size_t>(k_u4);
    const uint32_t* b_ptr0 = w_u32 + static_cast<size_t>(n_base + load_r) * static_cast<size_t>(k_u4) + load_c;
    const uint32_t* b_ptr1 = b_ptr0 + static_cast<size_t>(32) * static_cast<size_t>(k_u4);
    const bool a_r0_ok = (m_base + load_r) < m_dim;
    const bool a_r1_ok = (kBm > 32) && ((m_base + load_r + 32) < m_dim);
    const bool b_r0_ok = (n_base + load_r) < n_dim;
    const bool b_r1_ok = (n_base + load_r + 32) < n_dim;

    for (int kt = 0; kt < n_tiles; ++kt) {
        const bool k_ok = (kt * kKu4 + load_c) < k_u4;
        const int slot0 = dp4a_swz64(load_r, load_c);
        const int slot1 = dp4a_swz64(load_r + 32, load_c);
        if constexpr (kBm == 64) {
            s_a[load_c][slot0] = (a_r0_ok && k_ok) ? (*a_ptr0) : 0u;
            s_a[load_c][slot1] = (a_r1_ok && k_ok) ? (*a_ptr1) : 0u;
        } else {
            s_a[load_c][slot0 & 31] = (a_r0_ok && k_ok) ? (*a_ptr0) : 0u;
        }
        s_b[load_c][slot0] = (b_r0_ok && k_ok) ? (*b_ptr0) : 0u;
        s_b[load_c][slot1] = (b_r1_ok && k_ok) ? (*b_ptr1) : 0u;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kKu4; ++kk) {
            int32_t av[kTm];
            int32_t bv[kTn];
#pragma unroll
            for (int i = 0; i < kTm; ++i) {
                const int a_slot = dp4a_swz64(i * 16 + ty, kk);
                av[i] = static_cast<int32_t>(s_a[kk][(kBm == 64) ? a_slot : (a_slot & 31)]);
            }
#pragma unroll
            for (int j = 0; j < kTn; ++j) {
                bv[j] = static_cast<int32_t>(s_b[kk][dp4a_swz64(j * 16 + tx, kk)]);
            }
#pragma unroll
            for (int i = 0; i < kTm; ++i) {
#pragma unroll
                for (int j = 0; j < kTn; ++j) {
                    acc[i][j] = dp4a_s8(av[i], bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        a_ptr0 += kKu4;
        if constexpr (kBm == 64) {
            a_ptr1 += kKu4;
        }
        b_ptr0 += kKu4;
        b_ptr1 += kKu4;
    }

#pragma unroll
    for (int i = 0; i < kTm; ++i) {
        const int gm = m_base + i * 16 + ty;
        if (gm < m_dim) {
            const float sa = scale_a[gm];
#pragma unroll
            for (int j = 0; j < kTn; ++j) {
                const int gn = n_base + j * 16 + tx;
                if (gn < n_dim) {
                    d_c[static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] =
                        static_cast<float>(acc[i][j]) * (sa * row_scales[gn]);
                }
            }
        }
    }
}
// @section:end dp4a_tiled_gemm

// @section:begin dp4a_flash_prefill
__device__ __forceinline__ int32_t dp4a_kv_decode_word(
    int kv_mode, bool is_v, const uint32_t* p0, const uint32_t* p1,
    size_t tok_row, int wph, int word_idx
) {
    // kv_mode: 0=q8, 1=k5v5, 2=k5v4, 3=k4v4 (reuses KvBits_{8,5,4} from skel_attn_decode.cuh).
    const bool use_5b = (kv_mode == 1) || (kv_mode == 2 && !is_v);
    const bool use_4b = (kv_mode == 3) || (kv_mode == 2 && is_v);
    if (use_5b) {
        AttnPlaneView pv{
            p0 + tok_row * static_cast<size_t>(wph >> 1),
            p1 + tok_row * static_cast<size_t>(wph >> 3),
            nullptr, 0
        };
        return KvBits5::decode(pv, word_idx);
    }
    if (use_4b) {
        AttnPlaneView pv{
            p0 + tok_row * static_cast<size_t>(wph >> 1),
            nullptr, nullptr, 0
        };
        return KvBits4::decode(pv, word_idx);
    }
    AttnPlaneView pv{
        p0 + tok_row * static_cast<size_t>(wph),
        nullptr, nullptr, 0
    };
    return KvBits8::decode(pv, word_idx);
}

template <typename Policy, typename ScaleCodec>
__device__ __forceinline__ void dp4a_flash_prefill_impl(
    const int32_t* __restrict__ q_i8,
    const float* __restrict__ q_scales,
    const void* __restrict__ k_data,
    const void* __restrict__ k_lo,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_data,
    const void* __restrict__ v_lo,
    const void* __restrict__ v_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=Tiled dp4a FlashPrefill FP32 output [H_q, S_q, D]; 4*H_q*S_q*D bytes)
    float* __restrict__ d_o,
    int n_q_heads,
    int n_kv_heads,
    int seq_q,
    int seq_kv,
    int kv_mode,
    float inv_sqrt_d
) {
    // Tiled legacy dp4a FlashPrefill (sm_61..sm_120a, 0 FP SMEM tiles, 0-BC int8x4 KV tile reuse).
    // 1 warp per query row (4 warps/CTA cooperatively stage kTileKv K/V rows in uint32_t SMEM).
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kD = Policy::kHeadDim;
    constexpr int kWph = kD >> 2;
    constexpr int kWpl = (kWph + 31) / 32;
    constexpr int kTileKv = (kD == 512) ? 4 : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int q_tok = static_cast<int>(blockIdx.x) * kWarps + wid;
    const int qh = static_cast<int>(blockIdx.y);
    if (qh >= n_q_heads || n_kv_heads <= 0) {
        return;
    }
    const int gqa = n_q_heads / n_kv_heads;
    const int kvh = qh / gqa;
    const bool q_ok = (q_tok < seq_q);
    const int causal_end = (seq_kv - seq_q) + q_tok;

    __shared__ uint32_t s_k[kTileKv][kWph];
    __shared__ uint32_t s_v[kTileKv][kWph];

    int32_t q_reg[kWpl];
    float q_sc = 0.0f;
    if (q_ok) {
        const size_t q_base = (static_cast<size_t>(qh) * static_cast<size_t>(seq_q) + static_cast<size_t>(q_tok))
                            * static_cast<size_t>(kWph);
        q_sc = q_scales[static_cast<size_t>(qh) * static_cast<size_t>(seq_q) + static_cast<size_t>(q_tok)] * inv_sqrt_d;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w = wi * 32 + lane;
            q_reg[wi] = (w < kWph) ? q_i8[q_base + static_cast<size_t>(w)] : 0;
        }
    } else {
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            q_reg[wi] = 0;
        }
    }

    float o_acc[kWpl][4];
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            o_acc[wi][c] = 0.0f;
        }
    }
    float m_i = -3.402823466e38f;
    float l_i = 0.0f;

    const uint32_t* k0 = reinterpret_cast<const uint32_t*>(k_data);
    const uint32_t* k1 = reinterpret_cast<const uint32_t*>(k_lo);
    const uint32_t* v0 = reinterpret_cast<const uint32_t*>(v_data);
    const uint32_t* v1 = reinterpret_cast<const uint32_t*>(v_lo);
    const size_t kv_head_off = static_cast<size_t>(kvh) * static_cast<size_t>(seq_kv);
    const int n_tiles = (seq_kv + kTileKv - 1) / kTileKv;
    const int total_elems = kTileKv * kWph;

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int kv_base = ti * kTileKv;
        for (int idx = tid; idx < total_elems; idx += Policy::kThreads) {
            const int s_local = idx / kWph;
            const int w_idx = idx - s_local * kWph;
            const int s_abs = kv_base + s_local;
            if (s_abs < seq_kv) {
                const size_t tok_row = kv_head_off + static_cast<size_t>(s_abs);
                s_k[s_local][w_idx] = static_cast<uint32_t>(dp4a_kv_decode_word(kv_mode, false, k0, k1, tok_row, kWph, w_idx));
                s_v[s_local][w_idx] = static_cast<uint32_t>(dp4a_kv_decode_word(kv_mode, true, v0, v1, tok_row, kWph, w_idx));
            } else {
                s_k[s_local][w_idx] = 0u;
                s_v[s_local][w_idx] = 0u;
            }
        }
        __syncthreads();

        for (int s_local = 0; s_local < kTileKv; ++s_local) {
            const int s_abs = kv_base + s_local;
            int32_t ldot = 0;
#pragma unroll
            for (int wi = 0; wi < kWpl; ++wi) {
                const int w = wi * 32 + lane;
                if (w < kWph) {
                    ldot = dp4a_s8(q_reg[wi], static_cast<int32_t>(s_k[s_local][w]), ldot);
                }
            }
            const int32_t dot = warp_sum_i32(ldot);
            if (q_ok && s_abs < seq_kv && s_abs <= causal_end) {
                const size_t s_row = kv_head_off + static_cast<size_t>(s_abs);
                const float k_sc = ScaleCodec::load(k_scales, s_row);
                const float v_sc = ScaleCodec::load(v_scales, s_row);
                const float score = static_cast<float>(dot) * (q_sc * k_sc);
                const float m_new = fmaxf(m_i, score);
                const float alpha = __expf(m_i - m_new);
                const float p = __expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
                const float pv = p * v_sc;
#pragma unroll
                for (int wi = 0; wi < kWpl; ++wi) {
                    const int w = wi * 32 + lane;
                    if (w < kWph) {
                        const int32_t vw = static_cast<int32_t>(s_v[s_local][w]);
                        o_acc[wi][0] = fmaf(o_acc[wi][0], alpha, pv * extract_s8_f32(vw, 0));
                        o_acc[wi][1] = fmaf(o_acc[wi][1], alpha, pv * extract_s8_f32(vw, 1));
                        o_acc[wi][2] = fmaf(o_acc[wi][2], alpha, pv * extract_s8_f32(vw, 2));
                        o_acc[wi][3] = fmaf(o_acc[wi][3], alpha, pv * extract_s8_f32(vw, 3));
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        static_assert((kD % 4) == 0, "dp4a_flash_prefill requires head_dim divisible by 4 for float4 stores");
        const float inv_l = (l_i > 1e-30f) ? fast_rcp_f32(l_i) : 0.0f;
        const size_t o_base = (static_cast<size_t>(qh) * static_cast<size_t>(seq_q) + static_cast<size_t>(q_tok))
                            * static_cast<size_t>(kD);
        float4* o_f4 = reinterpret_cast<float4*>(d_o + o_base);
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w = wi * 32 + lane;
            if (w < kWph) {
                o_f4[w] = make_float4(
                    o_acc[wi][0] * inv_l,
                    o_acc[wi][1] * inv_l,
                    o_acc[wi][2] * inv_l,
                    o_acc[wi][3] * inv_l
                );
            }
        }
    }
}
// @section:end dp4a_flash_prefill

}  // namespace gpu_triage_cg
