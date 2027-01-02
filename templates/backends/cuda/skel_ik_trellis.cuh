#pragma once
// Pure-INT ik_llama trellis decoders (256-elem superblocks, 7 codecs, IDs 111..117 in config/codecs.toml):
//   kVariant == 0: iq1_kt  (40B/256 = 8B sub-scales + 32B 1b linear trellis)
//   kVariant == 1: iq2_kt  (72B/256 = 8B sub-scales + 64B 2b XOR-coupled linear trellis)
//   kVariant == 2: iq3_kt  (104B/256 = 8B sub-scales + 96B 3b linear trellis)
//   kVariant == 3: iq4_kt  (136B/256 = 8B sub-scales + 128B 4b linear trellis)
//   kVariant == 4: iq3_nt  (104B/256 = 8B sub-scales + 96B 3b non-linear normal trellis via prmt.b32)
//   kVariant == 5: iq4_nt  (136B/256 = 8B sub-scales + 128B 4b non-linear normal trellis via prmt.b32)
//   kVariant == 6: formau1 (132B/256 = 4B sub-scales + 128B [16,11,4] SECDED extended-Hamming trellis)
//
// Invariants:
//   - Zero CUDA_ARCH guards, zero __restrict__ on SMEM params, zero SMEM float tiles >= 256 elems
//   - Zero FFMA inside inner K-loops (exact integer sub-block scale folding via IMAD)
//   - Strictly 32-bit aligned LDG.E.32 loads (0 LDG.E.U8), zero oversized static __constant__ tables
//   - <= 64 REG, 0 B stack, 0 spills, 0 bank conflicts, CTA-uniform __syncthreads()

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin ik_trellis_common
struct IkAcc4 {
    int32_t d0;
    int32_t d1;
    int32_t d2;
    int32_t d3;
};

template <int kVariant>
__host__ __device__ constexpr int ik_block_words() {
    return (kVariant == 0) ? 10
        : (kVariant == 1) ? 18
        : (kVariant == 2 || kVariant == 4) ? 26
        : (kVariant == 3 || kVariant == 5) ? 34
        : 33;
}

template <int kVariant>
__host__ __device__ constexpr int ik_sb_words() {
    return (kVariant == 0) ? 1
        : (kVariant == 1) ? 2
        : (kVariant == 2 || kVariant == 4) ? 3
        : 4;
}

template <int kVariant>
__device__ __forceinline__ int32_t ik_sub_scale_val(uint32_t hdr, int sb) {
    if constexpr (kVariant == 6) {
        return static_cast<int32_t>((hdr >> (static_cast<uint32_t>(sb) * 4u)) & 0x0Fu) + 1;
    } else {
        return static_cast<int32_t>((hdr >> (static_cast<uint32_t>(sb & 3) * 8u)) & 0x0Fu) + 1;
    }
}

__device__ __forceinline__ uint32_t ik_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t ik_extract_bits12_regs(uint32_t r0, uint32_t r1, uint32_t r2, int g) {
    const uint32_t bit_off = static_cast<uint32_t>(g) * 12u;
    const uint32_t w_idx = bit_off >> 5u;
    const uint32_t w_sh = bit_off & 31u;
    const uint32_t w0 = (w_idx == 0u) ? r0 : ((w_idx == 1u) ? r1 : r2);
    const uint32_t w1 = (w_idx == 0u) ? r1 : ((w_idx == 1u) ? r2 : 0u);
    const uint32_t merged = (w_sh == 0u) ? w0 : ((w0 >> w_sh) | (w1 << (32u - w_sh)));
    return merged & 0x0FFFu;
}

__device__ __forceinline__ uint32_t ik_hamming16_11_4_syndrome(uint32_t cw16) {
    const uint32_t s0 = static_cast<uint32_t>(__popc(cw16 & 0x5555u) & 1);
    const uint32_t s1 = static_cast<uint32_t>(__popc(cw16 & 0x6666u) & 1);
    const uint32_t s2 = static_cast<uint32_t>(__popc(cw16 & 0x7878u) & 1);
    const uint32_t s3 = static_cast<uint32_t>(__popc(cw16 & 0x7F80u) & 1);
    const uint32_t ov = static_cast<uint32_t>(__popc(cw16 & 0xFFFFu) & 1);
    return (s0 << 1u) | (s1 << 2u) | (s2 << 3u) | (s3 << 4u) | ov;
}

__device__ __forceinline__ uint32_t ik_decode_nt3_s8x4(uint32_t bits12) {
    uint32_t m_sel = 0u;
    uint32_t s_mask = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = (bits12 >> (static_cast<uint32_t>(i) * 3u)) & 7u;
        const uint32_t is_neg = (u < 4u) ? 1u : 0u;
        const uint32_t mi = is_neg ? (3u - (u & 3u)) : (u & 3u);
        m_sel |= mi << (static_cast<uint32_t>(i) * 4u);
        s_mask |= (0u - is_neg) & (0xFFu << (static_cast<uint32_t>(i) * 8u));
    }
    const uint32_t mag = ik_prmt_b32(0x160D0702u, 0u, m_sel);
    return __vsub4(mag ^ s_mask, s_mask);
}

__device__ __forceinline__ uint32_t ik_decode_nt4_s8x4(uint32_t bits16) {
    uint32_t m_sel = 0u;
    uint32_t s_mask = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = (bits16 >> (static_cast<uint32_t>(i) * 4u)) & 0xFu;
        const uint32_t is_neg = (u < 8u) ? 1u : 0u;
        const uint32_t mi = is_neg ? (7u - (u & 7u)) : (u & 7u);
        m_sel |= mi << (static_cast<uint32_t>(i) * 4u);
        s_mask |= (0u - is_neg) & (0xFFu << (static_cast<uint32_t>(i) * 8u));
    }
    const uint32_t mag = ik_prmt_b32(0x0A070401u, 0x2018120Eu, m_sel);
    return __vsub4(mag ^ s_mask, s_mask);
}

template <int kVariant>
__device__ __forceinline__ uint32_t ik_decode_sb_words(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int sb, int g) {
    if constexpr (kVariant == 0) {
        const uint32_t nib = (p0 >> (static_cast<uint32_t>(g) * 4u)) & 0xFu;
        const uint32_t b4 = (nib * 0x00204081u) & 0x01010101u;
        return __vsub4(b4 << 1u, 0x01010101u);
    } else if constexpr (kVariant == 1) {
        const uint32_t w = ((g >> 2) == 0) ? p0 : p1;
        const uint32_t b_sh = static_cast<uint32_t>(g & 3) * 8u;
        const uint32_t raw = (w >> b_sh) & 0xFFu;
        const uint32_t prev = ((g & 3) == 0)
            ? (static_cast<uint32_t>(sb) & 3u)
            : ((w >> (b_sh - 2u)) & 3u);
        const uint32_t u0 = (raw & 3u) ^ prev;
        const uint32_t u1 = ((raw >> 2u) & 3u) ^ u0;
        const uint32_t u2 = ((raw >> 4u) & 3u) ^ u1;
        const uint32_t u3 = ((raw >> 6u) & 3u) ^ u2;
        const uint32_t u2x4 = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
        return __vsub4(u2x4 << 1u, 0x03030303u);
    } else if constexpr (kVariant == 2) {
        const uint32_t b12 = ik_extract_bits12_regs(p0, p1, p2, g);
        const uint32_t u3x4 = (b12 & 7u) | (((b12 >> 3u) & 7u) << 8u)
                            | (((b12 >> 6u) & 7u) << 16u) | (((b12 >> 9u) & 7u) << 24u);
        return __vsub4(u3x4 << 1u, 0x07070707u);
    } else if constexpr (kVariant == 3) {
        const int half = g >> 1;
        const uint32_t w = (half < 2) ? ((half == 0) ? p0 : p1) : ((half == 2) ? p2 : p3);
        const uint32_t h16 = (w >> (static_cast<uint32_t>(g & 1) * 16u)) & 0xFFFFu;
        const uint32_t u4x4 = (h16 & 0xFu) | (((h16 >> 4u) & 0xFu) << 8u)
                            | (((h16 >> 8u) & 0xFu) << 16u) | (((h16 >> 12u) & 0xFu) << 24u);
        return __vsub4(u4x4 << 1u, 0x0F0F0F0Fu);
    } else if constexpr (kVariant == 4) {
        return ik_decode_nt3_s8x4(ik_extract_bits12_regs(p0, p1, p2, g));
    } else if constexpr (kVariant == 5) {
        const int half = g >> 1;
        const uint32_t w = (half < 2) ? ((half == 0) ? p0 : p1) : ((half == 2) ? p2 : p3);
        const uint32_t h16 = (w >> (static_cast<uint32_t>(g & 1) * 16u)) & 0xFFFFu;
        return ik_decode_nt4_s8x4(h16);
    } else {
        const int sub4 = g & 3;
        const uint32_t w0 = ((g >> 2) == 0) ? p0 : p2;
        const uint32_t w1 = ((g >> 2) == 0) ? p1 : p3;
        const uint32_t cw16 = w0 & 0xFFFFu;
        const uint32_t syn5 = ik_hamming16_11_4_syndrome(cw16);
        const uint32_t corrupt = (syn5 != 0u) ? ((syn5 | (syn5 << 5u) | (syn5 << 10u)) & 0xFFFFu) : 0u;
        const uint32_t eff16 = cw16 ^ corrupt;
        const uint32_t s_nib = (eff16 >> (static_cast<uint32_t>(sub4) * 4u)) & 0xFu;
        const uint32_t h_nib = (w0 >> (16u + static_cast<uint32_t>(sub4) * 4u)) & 0xFu;
        const uint32_t lo2 = (w1 >> (static_cast<uint32_t>(sub4) * 8u)) & 0xFFu;
        const uint32_t hi4 = (h_nib * 0x00204081u) & 0x01010101u;
        const uint32_t m0 = (((hi4 >> 0u) & 1u) << 2u) | ((lo2 >> 0u) & 3u);
        const uint32_t m1 = (((hi4 >> 8u) & 1u) << 2u) | ((lo2 >> 2u) & 3u);
        const uint32_t m2 = (((hi4 >> 16u) & 1u) << 2u) | ((lo2 >> 4u) & 3u);
        const uint32_t m3 = (((hi4 >> 24u) & 1u) << 2u) | ((lo2 >> 6u) & 3u);
        const uint32_t mag = ((m0 | (m1 << 8u) | (m2 << 16u) | (m3 << 24u)) << 1u) | 0x01010101u;
        const uint32_t s_b = (s_nib * 0x00204081u) & 0x01010101u;
        const uint32_t lane_mask = ((s_b & 1u) ? 0xFFu : 0u)
                                 | ((s_b & 0x100u) ? 0xFF00u : 0u)
                                 | ((s_b & 0x10000u) ? 0xFF0000u : 0u)
                                 | ((s_b & 0x1000000u) ? 0xFF000000u : 0u);
        return __vsub4(mag ^ lane_mask, lane_mask);
    }
}

__device__ __forceinline__ int8_t ik_round_clamp_i8(float v) {
    const float cl = fminf(fmaxf(v, -127.0f), 127.0f);
    return static_cast<int8_t>(__float_as_int(cl + 12582912.0f) - 0x4B400000);
}

__device__ __forceinline__ void ik_emit_group128_ue8m7(
    float* s_vals,
    float* s_reduce8,
    int8_t* __restrict__ dst_q,
    uint16_t* __restrict__ dst_sc,
    int grp_idx,
    int n_dim,
    int tid
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int col = (grp_idx << 7) + static_cast<int>(threadIdx.x);
    const bool ok = (static_cast<int>(threadIdx.x) < 128) && (col < n_dim);
    const float x = ok ? s_vals[threadIdx.x] : 0.0f;
    float am = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    if (lane == 0 && wid < 4) {
        s_reduce8[wid] = am;
    }
    __syncthreads();

    float g_max = (lane < 4) ? s_reduce8[lane] : 0.0f;
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    }
    g_max = __shfl_sync(0xFFFFFFFFu, g_max, 0);

    const uint16_t sc_u16 = (g_max > 0.0f) ? f32_to_ue8m7(__fdividef(g_max, 127.0f)) : 0u;
    const float sc_f = ue8m7_to_f32(sc_u16);
    const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
    if (ok) {
        dst_q[col] = ik_round_clamp_i8(x * inv_sc);
    }
    if (threadIdx.x == 0u) {
        dst_sc[grp_idx] = sc_u16;
    }
    (void)tid;
    (void)wid;
    __syncthreads();
}
// @section:end ik_trellis_common

// @section:begin ik_trellis_gemv_impl
template <int kVariant>
__device__ __forceinline__ uint32_t ik_shfl_word(uint32_t r0, uint32_t r1, int idx) {
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, r0, idx & 31);
    if constexpr (kVariant == 3 || kVariant == 5 || kVariant == 6) {
        const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, r1, idx & 31);
        return (idx < 32) ? v0 : v1;
    } else {
        return v0;
    }
}

struct IkLaunchCtx {
    int tid;
    int wid;
    int lane;
    int grp_idx;
    int n_blocks_k;
    size_t row_stride;
};

template <int kVariant>
__device__ __forceinline__ IkLaunchCtx ik_make_ctx(int k_dim) {
    IkLaunchCtx c;
    c.tid = static_cast<int>(threadIdx.x);
    c.wid = c.tid >> 5;
    c.lane = c.tid & 31;
    c.grp_idx = static_cast<int>(blockIdx.x);
    c.n_blocks_k = k_dim >> 8;
    c.row_stride = static_cast<size_t>(c.n_blocks_k) * static_cast<size_t>(ik_block_words<kVariant>());
    return c;
}

template <int kVariant, int kThreads = 256>
__device__ __forceinline__ void ik_trellis_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w_blocks,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim
) {
    constexpr int kWords = ik_block_words<kVariant>();
    constexpr int kSbW = ik_sb_words<kVariant>();
    constexpr int kRowsPerWarp = 128 / (kThreads >> 5);
    static_assert((kRowsPerWarp & 1) == 0 && kRowsPerWarp >= 2, "ik_trellis_gemv requires even kRowsPerWarp");
    const IkLaunchCtx ctx = ik_make_ctx<kVariant>(k_dim);
    const int g = ctx.lane & 7;
    const int sb0 = ctx.lane >> 3;
    const int sb1 = sb0 + 4;
    const int hdr0 = (kVariant == 6) ? 0 : (sb0 >> 2);
    const int hdr1 = (kVariant == 6) ? 0 : (sb1 >> 2);
    const int base0 = (kVariant == 6) ? (1 + (sb0 << 2)) : (2 + sb0 * kSbW);
    const int base1 = (kVariant == 6) ? (1 + (sb1 << 2)) : (2 + sb1 * kSbW);
    const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8);

    __shared__ float s_vals[128];
    __shared__ float s_reduce8[8];

    // 2 rows/warp simultaneously with X-reuse + coalesced warp-wide LDG.E.EF block load + shfl broadcast.
    for (int rr = 0; rr < kRowsPerWarp; rr += 2) {
        const int gn0 = (ctx.grp_idx << 7) + ctx.wid * kRowsPerWarp + rr;
        const int gn1 = gn0 + 1;
        const bool act0 = (gn0 < n_dim);
        const bool act1 = (gn1 < n_dim);
        const uint32_t* rp0 = act0 ? (w_blocks + static_cast<size_t>(gn0) * ctx.row_stride) : w_blocks;
        const uint32_t* rp1 = act1 ? (w_blocks + static_cast<size_t>(gn1) * ctx.row_stride) : w_blocks;
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        for (int blk = 0; blk < ctx.n_blocks_k; ++blk) {
            const size_t boff = static_cast<size_t>(blk) * static_cast<size_t>(kWords);
            const int32_t x0 = x_u32[(blk << 6) + (sb0 << 3) + g];
            const int32_t x1 = x_u32[(blk << 6) + (sb1 << 3) + g];

            uint32_t a0 = (act0 && ctx.lane < kWords) ? ldg_ef_u32(rp0 + boff + ctx.lane) : 0u;
            uint32_t a1 = 0u;
            if constexpr (kWords > 32) {
                if (act0 && ctx.lane < (kWords - 32)) a1 = ldg_ef_u32(rp0 + boff + 32 + ctx.lane);
            }
            const int32_t w00 = static_cast<int32_t>(ik_decode_sb_words<kVariant>(
                ik_shfl_word<kVariant>(a0, a1, base0),
                (kSbW > 1) ? ik_shfl_word<kVariant>(a0, a1, base0 + 1) : 0u,
                (kSbW > 2) ? ik_shfl_word<kVariant>(a0, a1, base0 + 2) : 0u,
                (kSbW > 3) ? ik_shfl_word<kVariant>(a0, a1, base0 + 3) : 0u, sb0, g));
            const int32_t sc00 = ik_sub_scale_val<kVariant>(ik_shfl_word<kVariant>(a0, a1, hdr0), sb0);
            acc0 += dp4a_s8(w00, x0, 0) * sc00;
            const int32_t w01 = static_cast<int32_t>(ik_decode_sb_words<kVariant>(
                ik_shfl_word<kVariant>(a0, a1, base1),
                (kSbW > 1) ? ik_shfl_word<kVariant>(a0, a1, base1 + 1) : 0u,
                (kSbW > 2) ? ik_shfl_word<kVariant>(a0, a1, base1 + 2) : 0u,
                (kSbW > 3) ? ik_shfl_word<kVariant>(a0, a1, base1 + 3) : 0u, sb1, g));
            const int32_t sc01 = ik_sub_scale_val<kVariant>(ik_shfl_word<kVariant>(a0, a1, hdr1), sb1);
            acc0 += dp4a_s8(w01, x1, 0) * sc01;

            uint32_t b0 = (act1 && ctx.lane < kWords) ? ldg_ef_u32(rp1 + boff + ctx.lane) : 0u;
            uint32_t b1 = 0u;
            if constexpr (kWords > 32) {
                if (act1 && ctx.lane < (kWords - 32)) b1 = ldg_ef_u32(rp1 + boff + 32 + ctx.lane);
            }
            const int32_t w10 = static_cast<int32_t>(ik_decode_sb_words<kVariant>(
                ik_shfl_word<kVariant>(b0, b1, base0),
                (kSbW > 1) ? ik_shfl_word<kVariant>(b0, b1, base0 + 1) : 0u,
                (kSbW > 2) ? ik_shfl_word<kVariant>(b0, b1, base0 + 2) : 0u,
                (kSbW > 3) ? ik_shfl_word<kVariant>(b0, b1, base0 + 3) : 0u, sb0, g));
            const int32_t sc10 = ik_sub_scale_val<kVariant>(ik_shfl_word<kVariant>(b0, b1, hdr0), sb0);
            acc1 += dp4a_s8(w10, x0, 0) * sc10;
            const int32_t w11 = static_cast<int32_t>(ik_decode_sb_words<kVariant>(
                ik_shfl_word<kVariant>(b0, b1, base1),
                (kSbW > 1) ? ik_shfl_word<kVariant>(b0, b1, base1 + 1) : 0u,
                (kSbW > 2) ? ik_shfl_word<kVariant>(b0, b1, base1 + 2) : 0u,
                (kSbW > 3) ? ik_shfl_word<kVariant>(b0, b1, base1 + 3) : 0u, sb1, g));
            const int32_t sc11 = ik_sub_scale_val<kVariant>(ik_shfl_word<kVariant>(b0, b1, hdr1), sb1);
            acc1 += dp4a_s8(w11, x1, 0) * sc11;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        }
        if ((threadIdx.x & 31u) == 0u) {
            const int w_off = (static_cast<int>(threadIdx.x >> 5) * kRowsPerWarp) + rr;
            s_vals[w_off] = act0 ? (static_cast<float>(acc0) * row_scales[gn0] * x_sc) : 0.0f;
            s_vals[w_off + 1] = act1 ? (static_cast<float>(acc1) * row_scales[gn1] * x_sc) : 0.0f;
        }
    }
    __syncthreads();
    ik_emit_group128_ue8m7(s_vals, s_reduce8, d_out_q, d_out_scales, ctx.grp_idx, n_dim, ctx.tid);
}
// @section:end ik_trellis_gemv_impl

// @section:begin ik_trellis_gemv
// M=1 Pure-INT __dp4a GEMV emitting i8_ue8m7 (1 CTA = 128 output rows, 0 BAR.SYNC in K-loop).
// Grid: (ceil(n_dim / 128)), Block: 256 (8 warps, 16 rows/warp).
template <int kVariant>
__global__ __launch_bounds__(256, 4) void k_ik_trellis_gemv_ue8m7(
    const uint32_t* __restrict__ w_blocks,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim
) {
    ik_trellis_gemv_ue8m7_impl<kVariant>(w_blocks, row_scales, x_i8, d_out_q, d_out_scales, x_sc, n_dim, k_dim);
}
// @section:end ik_trellis_gemv

// @section:begin ik_trellis_imma_impl
template <int kVariant, int kBlkStride>
__device__ __forceinline__ void ik_prefetch_4rows(
    uint32_t pf_lo[4],
    uint32_t pf_hi[4],
    const uint32_t* __restrict__ w_blocks,
    int n_row0,
    int n_dim,
    size_t row_stride,
    int blk,
    int r_start,
    int lane
) {
    // 100% stride-1 coalesced full-block prefetch (4 rows per K64 -> hidden behind 16 IMMAs, 1.0x global UA).
    constexpr int kWords = ik_block_words<kVariant>();
    const size_t blk_off = static_cast<size_t>(blk) * static_cast<size_t>(kWords);
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        const int gn = n_row0 + r_start + dr;
        const bool ok = (gn < n_dim);
        const uint32_t* bp = w_blocks + static_cast<size_t>(gn) * row_stride + blk_off;
        pf_lo[dr] = (ok && lane < kWords) ? bp[lane] : 0u;
        if constexpr (kWords > 32) {
            pf_hi[dr] = (ok && lane < (kWords - 32)) ? bp[32 + lane] : 0u;
        } else {
            pf_hi[dr] = 0u;
        }
    }
}

template <int kVariant, int kBlkStride>
__device__ __forceinline__ void ik_store_4rows(
    uint32_t* s_blk_warp,
    const uint32_t pf_lo[4],
    const uint32_t pf_hi[4],
    int r_start,
    int lane
) {
    constexpr int kWords = ik_block_words<kVariant>();
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        const int row_off = (r_start + dr) * kBlkStride;
        if (lane < kWords) s_blk_warp[row_off + lane] = pf_lo[dr];
        if constexpr (kWords > 32) {
            if (lane < (kWords - 32)) s_blk_warp[row_off + 32 + lane] = pf_hi[dr];
        }
    }
}

template <int kVariant, int kMTiles = 1>
__device__ __forceinline__ void ik_trellis_imma_ue8m7_impl(
    const uint32_t* __restrict__ w_blocks,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    using G = R9TileGeom<kMTiles>;
    constexpr int kWords = ik_block_words<kVariant>();
    constexpr int kBlkStride = (kWords & 1) ? kWords : (kWords + 1);
    constexpr int kSbW = ik_sb_words<kVariant>();
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g_r = lane >> 2, g_c = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * G::kBm, k_u4 = k_dim >> 4;
    const int n_blocks_k = k_dim >> 8, n_k64 = n_blocks_k << 2;
    const size_t row_stride = static_cast<size_t>(n_blocks_k) * static_cast<size_t>(kWords);
    const int n_row0 = (static_cast<int>(blockIdx.x) << 7) + (wid << 4);
    const bool ok_lo = ((n_row0 + g_r) < n_dim), ok_hi = ((n_row0 + g_r + 8) < n_dim);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);

    // BK=64 2-stage cp.async s_x + LDSM.M88.4 + 2-stage odd-stride s_blk[2] with 4-row/K64 overlapped reg prefetch.
    alignas(64) __shared__ uint4 s_x[2][G::kXStageU4];
    __shared__ uint32_t s_blk[2][8][16 * kBlkStride];

    int32_t acc[kMTiles][4];
    r9_zero_acc<kMTiles>(acc);

    if (n_k64 > 0) {
        r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, 256>(s_x[0], x_u4, m_base, m_dim, 0, k_u4, tid);
        cp_async_commit();
#pragma unroll 1
        for (int rs = 0; rs < 16; rs += 4) {
            uint32_t p0[4], p1[4];
            ik_prefetch_4rows<kVariant, kBlkStride>(p0, p1, w_blocks, n_row0, n_dim, row_stride, 0, rs, lane);
            ik_store_4rows<kVariant, kBlkStride>(s_blk[0][wid], p0, p1, rs, lane);
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    const uint32_t s_x_ld0 = r9_x_ldsm_base(s_x[0], lane);

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int blk = k64 >> 2, q64 = k64 & 3, cur_b = blk & 1, nxt_b = cur_b ^ 1;
        const bool has_nxt_b = (blk + 1) < n_blocks_k;
        const uint32_t sx_cur = r9_begin_k64_step<kMTiles, 256>(s_x, x_u4, s_x_ld0, m_base, m_dim, k64, n_k64, k_u4, tid);
        uint32_t pf_lo[4], pf_hi[4];
        if (has_nxt_b) {
            ik_prefetch_4rows<kVariant, kBlkStride>(pf_lo, pf_hi, w_blocks, n_row0, n_dim, row_stride, blk + 1, q64 << 2, lane);
        }

        const int hdr_idx = (kVariant == 6) ? 0 : (q64 >> 1);
        const int sb_base_idx = q64 << 1;
        const uint32_t* row_lo = s_blk[cur_b][wid] + g_r * kBlkStride;
        const uint32_t* row_hi = s_blk[cur_b][wid] + (g_r + 8) * kBlkStride;
        const uint32_t hdr_lo = row_lo[hdr_idx];
        const uint32_t hdr_hi = row_hi[hdr_idx];

#pragma unroll 1
        for (int sb_i = 0; sb_i < 2; ++sb_i) {
            const int sb = sb_base_idx + sb_i;
            const int32_t sc_lo = ok_lo ? ik_sub_scale_val<kVariant>(hdr_lo, sb) : 0;
            const int32_t sc_hi = ok_hi ? ik_sub_scale_val<kVariant>(hdr_hi, sb) : 0;
            const int sb_off = (kVariant == 6) ? (1 + (sb << 2)) : (2 + sb * kSbW);
            const uint32_t* p_lo = row_lo + sb_off;
            const uint32_t* p_hi = row_hi + sb_off;
            const uint32_t l0 = p_lo[0], l1 = (kSbW > 1) ? p_lo[1] : 0u, l2 = (kSbW > 2) ? p_lo[2] : 0u, l3 = (kSbW > 3) ? p_lo[3] : 0u;
            const uint32_t h0 = p_hi[0], h1 = (kSbW > 1) ? p_hi[1] : 0u, h2 = (kSbW > 2) ? p_hi[2] : 0u, h3 = (kSbW > 3) ? p_hi[3] : 0u;
            const uint32_t fa0 = ok_lo ? ik_decode_sb_words<kVariant>(l0, l1, l2, l3, sb, g_c) : 0u;
            const uint32_t fa1 = ok_hi ? ik_decode_sb_words<kVariant>(h0, h1, h2, h3, sb, g_c) : 0u;
            const uint32_t fa2 = ok_lo ? ik_decode_sb_words<kVariant>(l0, l1, l2, l3, sb, g_c + 4) : 0u;
            const uint32_t fa3 = ok_hi ? ik_decode_sb_words<kVariant>(h0, h1, h2, h3, sb, g_c + 4) : 0u;
            r9_mma_k32_ldsm_x4<kMTiles, true>(acc, fa0, fa1, fa2, fa3, sx_cur, sb_i ? 32u : 0u, sc_lo, sc_hi);
        }
        if (has_nxt_b) {
            ik_store_4rows<kVariant, kBlkStride>(s_blk[nxt_b][wid], pf_lo, pf_hi, q64 << 2, lane);
        }
        cp_async_wait_group<0>();
        __syncthreads();
    }
    r9_imma_epilogue_256_ue8m7<kMTiles>(acc, &s_x[0][0], row_scales, x_scales, d_out_q, d_out_scales, m_dim, n_dim);
}
// @section:end ik_trellis_imma_impl

// @section:begin ik_trellis_imma
// M>=1 Pure-INT IMMA.16832.S8 SwapAB emitting i8_ue8m7 (8 warps x 16x8 = 128 output rows per CTA).
// Exact integer per-32 sub-block scale fold inside K-loop (0 FFMA, BIT-EXACT GEMV == IMMA).
// Grid: (ceil(n_dim / 128), ceil(m_dim / 8)), Block: 256 (8 warps).
template <int kVariant>
__global__ __launch_bounds__(256, 4) void k_ik_trellis_imma_ue8m7(
    const uint32_t* __restrict__ w_blocks,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    ik_trellis_imma_ue8m7_impl<kVariant>(
        w_blocks, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim
    );
}
// @section:end ik_trellis_imma

} // namespace gpu_triage_cg
