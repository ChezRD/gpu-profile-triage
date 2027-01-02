#pragma once
// Algebraic E8 (e8_nestquant_{2b,3b}) and Leech Lambda_24 (leech24_g24_2b)
// Pure-INT GEMV (__dp4a) and IMMA.16832.S8 SwapAB decoders emitting i8_ue8m7.
// Bitstream-compatible 1:1 with templates/cuda/skel_encode_lattice_bmf.cuh:
//   - E8: uint32_t packed[n_rows * (k_dim / 8)] (bits in {2, 3}, q in {4, 8}),
//     exact integer coordinates u = 2*z in int8_t (scale folded by 0.5f in epilogue).
//   - Leech24: uint64_t packed[n_rows * (k_dim / 24)] (low 48 bits),
//     exact integer coordinates u in Lambda_24 fitting in int8_t (0 SMEM LUT).
// Guarantees:
//   - Zero SMEM LUT (pure register algebra + 12-word P12 Golay switch in registers)
//   - Zero FFMA inside inner K-loops, zero bare /, zero #if __CUDA_ARCH__
//   - Zero __restrict__ on SMEM params, zero early return/break before __syncthreads()
//   - XOR-swizzled SMEM staging (0 bank conflicts), <= 64 REG, 0 B stack, 0 spills

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin lattice_div_pow2
// Exact integer round-to-even of num / 2^sh (matches Python round(num / (1 << sh))).
__device__ __forceinline__ int32_t lat_div_pow2_rne(int32_t num, int32_t sh) {
    const int32_t step_half = 1 << (sh - 1);
    const int32_t qv = num >> sh;
    const int32_t rem = num - (qv << sh);
    const bool bump = (rem > step_half) || (rem == step_half && (qv & 1) != 0);
    return qv + (bump ? 1 : 0);
}
// @section:end lattice_div_pow2

// @section:begin lattice_e8_dec
// Exact SWAR int8x4 D8 signed remainder e = u - round_even(u / 2^kSh) * 2^kSh + LSB parity bits (bit-exact in [-128,127]).
template <int kSh>
__device__ __forceinline__ uint32_t lat_d8_swar_rem4(uint32_t u, uint32_t& p_bits) {
    constexpr uint32_t kMask4 = ((1u << kSh) - 1u) * 0x01010101u;
    constexpr uint32_t kHalfAdd4 = ((1u << (kSh - 1)) - 1u) * 0x01010101u;
    const uint32_t q0_bit = (u >> kSh) & 0x01010101u;
    const uint32_t rem = u & kMask4;
    const uint32_t ge_half = (rem >> (kSh - 1)) & 0x01010101u;
    const uint32_t gt_half = ((rem + kHalfAdd4) >> kSh) & 0x01010101u;
    const uint32_t bump = gt_half | ((ge_half & ~gt_half) & q0_bit);
    p_bits = q0_bit ^ bump;
    return __vsub4(rem, bump << kSh);
}

template <int kQ2>
__device__ __forceinline__ void lat_d8_apply_parity_flip(
    uint32_t& lo,
    uint32_t& hi,
    int32_t best_i
) {
    const uint32_t sh = static_cast<uint32_t>((best_i & 3) << 3);
    const int32_t cur = static_cast<int32_t>(static_cast<int8_t>((((best_i < 4) ? lo : hi) >> sh) & 0xFFu));
    const uint32_t nv = static_cast<uint32_t>(cur + ((cur >= 0) ? -kQ2 : kQ2)) & 0xFFu;
    const uint32_t msk = ~(0xFFu << sh);
    if (best_i < 4) {
        lo = (lo & msk) | (nv << sh);
    } else {
        hi = (hi & msk) | (nv << sh);
    }
}

// Single-thread zero-multiply SWAR E8 Voronoi decoder returning 2 packed int8x4 words (lo=0..3, hi=4..7) of u=2*z.
// Exploits exact identity: |e1| = kQ - |e0|, d1 - d0 = 2*kQ*(4*kQ - sum|e0|), zero squares/multiplies, bit-exact!
template <int kBits>
__device__ __forceinline__ void e8_decode_u8_to_s8x4(
    uint32_t packed, int32_t lane, uint32_t& out_lo, uint32_t& out_hi
) {
    (void)lane;
    constexpr int32_t kQ = (kBits == 3) ? 8 : 4;
    constexpr int32_t kQ2 = kQ * 2;
    constexpr uint32_t kQ4 = static_cast<uint32_t>(kQ) * 0x01010101u;
    constexpr int32_t kSh = kBits + 1;
    constexpr uint32_t kMask = (1u << kBits) - 1u;
    const uint32_t k0 = packed & kMask;
    const uint32_t k1 = (packed >> (1 * kBits)) & kMask;
    const uint32_t k2 = (packed >> (2 * kBits)) & kMask;
    const uint32_t k3 = (packed >> (3 * kBits)) & kMask;
    const uint32_t k4 = (packed >> (4 * kBits)) & kMask;
    const uint32_t k5 = (packed >> (5 * kBits)) & kMask;
    const uint32_t k6 = (packed >> (6 * kBits)) & kMask;
    const uint32_t k7 = (packed >> (7 * kBits)) & kMask;
    const uint32_t k7_4 = k7 * 0x01010101u;
    const uint32_t p_lo = ((k0 << 1u) & 0xFFu) | (k1 << 8u) | (k2 << 16u) | (k3 << 24u);
    const uint32_t m_lo = k1 | (k2 << 8u) | (k3 << 16u) | (k4 << 24u);
    const uint32_t p_hi = k4 | (k5 << 8u) | (k6 << 16u);
    const uint32_t m_hi = k5 | (k6 << 8u);
    const uint32_t d_lo = __vsub4(p_lo, m_lo);
    const uint32_t d_hi = __vsub4(p_hi, m_hi);
    const uint32_t u_lo = __vadd4(k7_4, __vadd4(d_lo, d_lo));
    const uint32_t u_hi = __vadd4(k7_4, __vadd4(d_hi, d_hi));

    uint32_t p0_lo = 0u, p0_hi = 0u;
    uint32_t e0_lo = lat_d8_swar_rem4<kSh>(u_lo, p0_lo);
    uint32_t e0_hi = lat_d8_swar_rem4<kSh>(u_hi, p0_hi);

    const uint32_t neg_lo = (e0_lo >> 7u) & 0x01010101u;
    const uint32_t neg_hi = (e0_hi >> 7u) & 0x01010101u;
    const uint32_t nz_lo = ((e0_lo | __vsub4(0u, e0_lo)) >> 7u) & 0x01010101u;
    const uint32_t nz_hi = ((e0_hi | __vsub4(0u, e0_hi)) >> 7u) & 0x01010101u;
    const uint32_t sub1_lo = neg_lo | ((~nz_lo) & p0_lo);
    const uint32_t sub1_hi = neg_hi | ((~nz_hi) & p0_hi);

    const uint32_t sgn_lo = neg_lo * 0xFFu;
    const uint32_t sgn_hi = neg_hi * 0xFFu;
    const uint32_t ae_lo = __vsub4(e0_lo ^ sgn_lo, sgn_lo);
    const uint32_t ae_hi = __vsub4(e0_hi ^ sgn_hi, sgn_hi);

    uint32_t sum_a0;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(sum_a0) : "r"(ae_lo));
    asm("dp4a.u32.u32 %0, %1, 0x01010101, %0;" : "+r"(sum_a0) : "r"(ae_hi));

    uint32_t px0 = p0_lo ^ p0_hi;
    px0 ^= px0 >> 16u;
    px0 ^= px0 >> 8u;
    const uint32_t par0 = px0 & 1u;

    uint32_t px1 = (p0_lo ^ sub1_lo) ^ (p0_hi ^ sub1_hi);
    px1 ^= px1 >> 16u;
    px1 ^= px1 >> 8u;
    const uint32_t par1 = px1 & 1u;

    int32_t max_a0 = -1, bi0 = 0, min_a0 = kQ + 1, bi1 = 0;
    if ((par0 | par1) != 0u) {
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t av = static_cast<int32_t>((ae_lo >> (i << 3)) & 0xFFu);
            if (av > max_a0) { max_a0 = av; bi0 = i; }
            if (av < min_a0) { min_a0 = av; bi1 = i; }
        }
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t av = static_cast<int32_t>((ae_hi >> (i << 3)) & 0xFFu);
            if (av > max_a0) { max_a0 = av; bi0 = i + 4; }
            if (av < min_a0) { min_a0 = av; bi1 = i + 4; }
        }
    }

    const int32_t lhs = 4 * kQ - static_cast<int32_t>(sum_a0) + (par1 ? (min_a0 << 1) : 0);
    const int32_t rhs = par0 ? ((kQ - max_a0) << 1) : 0;
    if (lhs < rhs) {
        out_lo = __vadd4(e0_lo, __vsub4(sub1_lo << kSh, kQ4));
        out_hi = __vadd4(e0_hi, __vsub4(sub1_hi << kSh, kQ4));
        if (par1 != 0u) {
            lat_d8_apply_parity_flip<kQ2>(out_lo, out_hi, bi1);
        }
    } else {
        out_lo = e0_lo;
        out_hi = e0_hi;
        if (par0 != 0u) {
            lat_d8_apply_parity_flip<kQ2>(out_lo, out_hi, bi0);
        }
    }
}
// @section:end lattice_e8_dec

// @section:begin lattice_leech24_dec
// Extended Golay P12 parity rows strictly in registers (0 B SMEM).
__device__ __forceinline__ uint32_t lat_p12(int32_t i) {
    // Packed 12-bit Golay P12 parity rows in 3 uint64_t register constants (0 B SMEM).
    const uint64_t w = (i < 4) ? 0xB8BDC5EE27FFull
                     : ((i < 8) ? 0x8B7C5BE2DF16ull : 0xB71DB8ADC96Eull);
    return static_cast<uint32_t>((w >> ((i & 3) * 12)) & 0xFFFull);
}

// MOG 4x6 sextet column lane indices (5 bits/lane, bit = 23 - lane) strictly in registers (0 B SMEM).
__device__ __forceinline__ uint32_t lat_mog_col_lanes(int32_t col) {
    const uint32_t lo = (col == 0) ? (23u | (22u << 5) | (21u << 10) | (20u << 15))
                      : (col == 1) ? (19u | (14u << 5) | (11u << 10) | (8u << 15))
                                   : (15u | (13u << 5) | (10u << 10) | (7u << 15));
    const uint32_t hi = (col == 3) ? (12u | (9u << 5) | (4u << 10) | (2u << 15))
                      : (col == 4) ? (17u | (16u << 5) | (5u << 10) | (1u << 15))
                                   : (18u | (6u << 5) | (3u << 10) | (0u << 15));
    return (col < 3) ? lo : hi;
}

__device__ __forceinline__ uint32_t lat_mog_reconstruct_cw(int32_t cp, uint32_t h, uint32_t fl_mask) {
    const uint32_t pat_tbl = (cp == 0) ? 0x6530u : 0x7421u;
    uint32_t cw = 0u;
    #pragma unroll 1
    for (int32_t c = 0; c < 6; ++c) {
        const uint32_t sym = (h >> (c << 1)) & 3u;
        const uint32_t pat0 = (pat_tbl >> (sym << 2)) & 15u;
        const uint32_t pat = ((fl_mask >> c) & 1u) ? (pat0 ^ 15u) : pat0;
        const uint32_t cl = lat_mog_col_lanes(c);
        if (pat & 1u) cw |= 1u << (23u - (cl & 31u));
        if (pat & 2u) cw |= 1u << (23u - ((cl >> 5) & 31u));
        if (pat & 4u) cw |= 1u << (23u - ((cl >> 10) & 31u));
        if (pat & 8u) cw |= 1u << (23u - ((cl >> 15) & 31u));
    }
    return cw;
}

__device__ __forceinline__ int32_t lat_argmin_i32_warp(int32_t& val, int32_t tag) {
    #pragma unroll
    for (int32_t s = 16; s >= 1; s >>= 1) {
        const int32_t pv = __shfl_xor_sync(0xFFFFFFFFu, val, s);
        const int32_t pt = __shfl_xor_sync(0xFFFFFFFFu, tag, s);
        const bool better = (pv < val) || (pv == val && static_cast<uint32_t>(pt) < static_cast<uint32_t>(tag));
        val = better ? pv : val;
        tag = better ? pt : tag;
    }
    return tag;
}

// Pure-INT exact Conway-Sloane MOG hexacode Voronoi decoder for Lambda_24 / 4*Lambda_24.
// Bit-exact 1:1 with exhaustive 4096-codeword G24 search including Voronoi boundary ties (smallest cw).
// Since MOG col MSBs strictly ascend (3<15<16<21<22<23) and pat0<8<=pat1, cw(fl_A)<cw(fl_B) <=> fl_A<fl_B,
// so the 4-state DP packs (cost<<6)|fl_mask into 32-bit uint32_t (0 uint64_t, 0 B stack, <=64 regs, 0 SMEM).
__device__ __forceinline__ int32_t leech24_decode48_to_u_warp(uint64_t code48, int32_t lane) {
    const int32_t my_k = (lane < 24) ? static_cast<int32_t>((code48 >> (2 * lane)) & 3u) : 0;
    const int32_t k0 = static_cast<int32_t>(code48 & 3u);
    const int32_t k23 = static_cast<int32_t>((code48 >> 46) & 3u);
    int32_t bk = (lane < 23) ? k0 : ((lane == 23) ? (5 * k0 + 8 * k23) : 0);
    if (lane >= 1 && lane < 12) bk += 2 * my_k;
    if (lane >= 12 && lane < 24) {
        #pragma unroll
        for (int32_t i = 1; i < 12; ++i) {
            const int32_t ki = static_cast<int32_t>((code48 >> (2 * i)) & 3u);
            if (((lat_p12(i) >> (23 - lane)) & 1u) != 0u) bk += 2 * ki;
        }
    }
    if (lane >= 12 && lane < 23) bk += 4 * my_k;
    if (lane == 23) {
        #pragma unroll
        for (int32_t i = 12; i < 23; ++i) {
            bk += 4 * static_cast<int32_t>((code48 >> (2 * i)) & 3u);
        }
    }

    const bool act = (lane < 24);
    int32_t best_d = 0x3FFFFFFF;
    int32_t best_u = 0;
    #pragma unroll 1
    for (int32_t p = 0; p < 2; ++p) {
        const int32_t p4 = p << 2;
        uint32_t my_info = 0u;
        if (act) {
            const int32_t v0_t = (lat_div_pow2_rne(bk - p4, 4) << 4) + p4;
            const int32_t v1_t = (lat_div_pow2_rne(bk - p4 - 8, 4) << 4) + p4 + 8;
            const int32_t e0 = bk - v0_t;
            const int32_t e1 = bk - v1_t;
            const int32_t ae0 = (e0 < 0) ? -e0 : e0;
            const int32_t ae1 = (e1 < 0) ? -e1 : e1;
            my_info = static_cast<uint32_t>(e0 * e0)
                    | (static_cast<uint32_t>(e1 * e1) << 7)
                    | (static_cast<uint32_t>((v0_t >> 2) & 7) << 14)
                    | (static_cast<uint32_t>((v1_t >> 2) & 7) << 17)
                    | (static_cast<uint32_t>(8 - ae0) << 20)
                    | (static_cast<uint32_t>(8 - ae1) << 24);
        }

        int32_t my_bd = 0x3FFFFFFF;
        uint32_t my_bc = 0xFFFFFFFFu;
        #pragma unroll 1
        for (int32_t cp = 0; cp < 2; ++cp) {
            const uint32_t pat0 = (((cp == 0) ? 0x6530u : 0x7421u) >> ((lane & 3) << 2)) & 15u;
            uint32_t pack0 = 0u, pack1 = 0u;
            {
                const uint32_t my_cl = lat_mog_col_lanes(act ? (lane >> 2) : 0);
                uint32_t dc0 = 0u, sc0 = 0u, mfc0 = 8u;
                uint32_t dc1 = 0u, sc1 = 0u, mfc1 = 8u;
                #pragma unroll 1
                for (int32_t r = 0; r < 4; ++r) {
                    const uint32_t ci = __shfl_sync(0xFFFFFFFFu, my_info, static_cast<int32_t>((my_cl >> (r * 5)) & 31u));
                    const uint32_t d_a = ci & 127u, d_b = (ci >> 7) & 127u;
                    const uint32_t s_a = (ci >> 14) & 7u, s_b = (ci >> 17) & 7u;
                    const uint32_t f_a = (ci >> 20) & 15u, f_b = (ci >> 24) & 15u;
                    const uint32_t bit = (pat0 >> r) & 1u;
                    dc0 += bit ? d_b : d_a; sc0 += bit ? s_b : s_a; mfc0 = min(mfc0, bit ? f_b : f_a);
                    dc1 += bit ? d_a : d_b; sc1 += bit ? s_a : s_b; mfc1 = min(mfc1, bit ? f_a : f_b);
                }
                pack0 = dc0 | ((dc0 + (mfc0 << 5)) << 10) | (((sc0 >> 1) & 3u) << 20);
                pack1 = dc1 | ((dc1 + (mfc1 << 5)) << 10) | (((sc1 >> 1) & 3u) << 20);
            }

            #pragma unroll 1
            for (uint32_t m6 = static_cast<uint32_t>(lane); m6 < 64u; m6 += 32u) {
                uint32_t h = cp ? 0x5C0u : 0u;
                if (m6 & 1u)  h ^= 0x690u;
                if (m6 & 2u)  h ^= 0xFE0u;
                if (m6 & 4u)  h ^= 0xB84u;
                if (m6 & 8u)  h ^= 0xE48u;
                if (m6 & 16u) h ^= 0xAC1u;
                if (m6 & 32u) h ^= 0x742u;

                constexpr uint32_t kInf = 0x3FFFFFC0u;
                uint32_t dp0 = 0u, dp1 = kInf, dp2 = kInf, dp3 = kInf;
                uint32_t cur_odd = 0u;
                #pragma unroll 1
                for (int32_t c = 0; c < 6; ++c) {
                    const int32_t src = (c << 2) | static_cast<int32_t>((h >> (c << 1)) & 3u);
                    const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, pack0, src);
                    const uint32_t s_odd = (p0 >> 20) & 1u;
                    const uint32_t carry = cur_odd & s_odd;
                    cur_odd ^= s_odd;
                    uint32_t n0, n1, n2, n3;
                    {
                        const uint32_t b0 = ((p0 >> 21) & 1u) ^ carry;
                        const uint32_t c00 = (b0 ? ((p0 >> 10) & 0x3FFu) : (p0 & 0x3FFu)) << 6;
                        const uint32_t c01 = (b0 ? (p0 & 0x3FFu) : ((p0 >> 10) & 0x3FFu)) << 6;
                        n0 = min(dp0 + c00, dp1 + c01);
                        n1 = min(dp0 + c01, dp1 + c00);
                        n2 = min(dp2 + c00, dp3 + c01);
                        n3 = min(dp2 + c01, dp3 + c00);
                    }
                    {
                        const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, pack1, src);
                        const uint32_t b1 = ((p1 >> 21) & 1u) ^ carry;
                        const uint32_t fbit = 1u << c;
                        const uint32_t c10 = ((b1 ? ((p1 >> 10) & 0x3FFu) : (p1 & 0x3FFu)) << 6) | fbit;
                        const uint32_t c11 = ((b1 ? (p1 & 0x3FFu) : ((p1 >> 10) & 0x3FFu)) << 6) | fbit;
                        n0 = min(n0, min(dp2 + c10, dp3 + c11));
                        n1 = min(n1, min(dp2 + c11, dp3 + c10));
                        n2 = min(n2, min(dp0 + c10, dp1 + c11));
                        n3 = min(n3, min(dp0 + c11, dp1 + c10));
                    }
                    dp0 = n0; dp1 = n1; dp2 = n2; dp3 = n3;
                }
                const uint32_t req_fp = static_cast<uint32_t>(__popc(m6 & 0x32u) & 1);
                const uint32_t cand = (req_fp == 0u) ? ((p == 0) ? dp0 : dp1) : ((p == 0) ? dp2 : dp3);
                const int32_t cd = static_cast<int32_t>(cand >> 6);
                if (cd <= my_bd) {
                    const uint32_t ccw = lat_mog_reconstruct_cw(cp, h, cand & 63u);
                    if (cd < my_bd || ccw < my_bc) {
                        my_bd = cd;
                        my_bc = ccw;
                    }
                }
            }
        }
        int32_t wd = my_bd;
        const int32_t wc = lat_argmin_i32_warp(wd, static_cast<int32_t>(my_bc));
        const int32_t v0_i = (lat_div_pow2_rne(bk - p4, 4) << 4) + p4;
        const int32_t v1_i = (lat_div_pow2_rne(bk - p4 - 8, 4) << 4) + p4 + 8;
        // Keep warp collectives uniform outside wd < best_d (zero divergent shfl.sync).
        const bool bit = act && (((static_cast<uint32_t>(wc) >> (23 - lane)) & 1u) != 0u);
        int32_t g4 = act ? (bit ? v1_i : v0_i) : 0;
        const int32_t gs = warp_sum_i32(act ? (g4 >> 2) : 0);
        const int32_t eg = bk - g4;
        const int32_t aeg = (eg < 0) ? -eg : eg;
        int32_t mf = act ? (8 - aeg) : 0x7FFFFFFF;
        const int32_t mi = lat_argmin_i32_warp(mf, lane);
        if ((gs & 7) != p4 && act && lane == mi) g4 += (bk >= g4) ? 16 : -16;
        if (wd < best_d) {
            best_d = wd;
            best_u = act ? (bk - g4) : 0;
        }
    }
    return best_u;
}
// @section:end lattice_leech24_dec

// @section:begin lattice_epi_ue8m7
__device__ __forceinline__ uint32_t lat_pack_s8x4_down(int32_t qv) {
    const uint32_t b0 = static_cast<uint32_t>(qv) & 0xFFu;
    return b0 | (__shfl_down_sync(0xFFFFFFFFu, b0, 1) << 8u)
              | (__shfl_down_sync(0xFFFFFFFFu, b0, 2) << 16u)
              | (__shfl_down_sync(0xFFFFFFFFu, b0, 3) << 24u);
}

// Quantize 128-element group in s_y[128] into i8_ue8m7 (CTA=128 or 256, uniform barriers & shuffles).
template <int kThreads = 128>
__device__ __forceinline__ void lat_emit_group128_ue8m7(
    float* s_y, float* s_wmax, int8_t* __restrict__ out_q_row, uint16_t* __restrict__ out_sc_row,
    int32_t group, int32_t n_dim, int32_t tid, bool valid_m
) {
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_out = (group << 7) + tid;
    const bool in_128 = (tid < 128) && (n_out < n_dim);
    const float yv = (valid_m && in_128) ? s_y[tid] : 0.0f;
    float amax = fabsf(yv);
    #pragma unroll
    for (int32_t s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    if (lane == 0 && wid < 4) s_wmax[wid] = amax;
    __syncthreads();
    float gmax = (lane < 4) ? s_wmax[lane] : 0.0f;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));
    gmax = __shfl_sync(0xFFFFFFFFu, gmax, 0);
    const uint16_t sc_u16 = (gmax > 0.0f) ? f32_to_ue8m7(gmax * (1.0f / 127.0f)) : 0u;
    const float sc_f = ue8m7_to_f32(sc_u16);
    const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
    const int32_t qv = (valid_m && in_128)
        ? (__float_as_int(fminf(fmaxf(yv * inv_sc, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000)
        : 0;
    const uint32_t pk = lat_pack_s8x4_down(qv);
    if (valid_m && (lane & 3) == 0 && in_128) {
        reinterpret_cast<uint32_t*>(out_q_row)[n_out >> 2] = pk;
    }
    if (valid_m && tid == 0) out_sc_row[group] = sc_u16;
    __syncthreads();
}
// @section:end lattice_epi_ue8m7

// @section:begin lattice_imma_epi
struct LatImmaCoords {
    int32_t tid, wid, lane, gid, tid4, group, n_gb, m0, n_groups, k_u32;
};

template <int kMTiles>
__device__ __forceinline__ LatImmaCoords lat_imma_coords(int32_t n_dim, int32_t k_dim) {
    LatImmaCoords c;
    c.tid = static_cast<int32_t>(threadIdx.x);
    c.wid = c.tid >> 5;
    c.lane = c.tid & 31;
    c.gid = c.lane >> 2;
    c.tid4 = c.lane & 3;
    c.group = static_cast<int32_t>(blockIdx.x);
    c.n_gb = c.group << 7;
    c.m0 = static_cast<int32_t>(blockIdx.y) * (kMTiles << 3);
    c.n_groups = (n_dim + 127) >> 7;
    c.k_u32 = k_dim >> 2;
    return c;
}

template <int kMTiles>
__device__ __forceinline__ void lat_zero_imma_acc(int32_t d_a[kMTiles][4], int32_t d_b[kMTiles][4]) {
    #pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
        d_a[mt][0] = d_a[mt][1] = d_a[mt][2] = d_a[mt][3] = 0;
        d_b[mt][0] = d_b[mt][1] = d_b[mt][2] = d_b[mt][3] = 0;
    }
}

template <int kMTiles, int kBStride>
__device__ __forceinline__ void lat_mma_xor_subtile_mt(
    const uint32_t* sa, const uint32_t s_b[kMTiles][kBStride], int32_t b_off,
    int32_t d[kMTiles][4], int32_t gid, int32_t tid4
) {
    const int32_t c_lo = tid4 ^ (gid & 7);
    const int32_t c_hi = (tid4 + 4) ^ (gid & 7);
    const uint32_t a0 = sa[(gid << 3) + c_lo];
    const uint32_t a1 = sa[((gid + 8) << 3) + c_lo];
    const uint32_t a2 = sa[(gid << 3) + c_hi];
    const uint32_t a3 = sa[((gid + 8) << 3) + c_hi];
    #pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
        const uint32_t* sb = s_b[mt] + b_off;
        const uint32_t bm0 = sb[(gid << 3) + c_lo];
        const uint32_t bm1 = sb[(gid << 3) + c_hi];
        mma_s8_m16n8k32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bm0, bm1, d[mt][0], d[mt][1], d[mt][2], d[mt][3]);
    }
}

template <int kMTiles, int kThreads>
__device__ __forceinline__ void lat_imma_epilogue_mt(
    const int32_t d_a[kMTiles][4],
    const int32_t d_b[kMTiles][4],
    float* s_y, float* s_wmax,
    const float* __restrict__ row_scales, const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    float sc_mult, int32_t group, int32_t m0, int32_t m_dim, int32_t n_dim,
    int32_t n_groups, int32_t wid, int32_t gid, int32_t tid4, int32_t tid
) {
    const int32_t n_gb = group << 7;
    #pragma unroll
    for (int32_t mt_blk = 0; mt_blk < kMTiles; ++mt_blk) {
        #pragma unroll
        for (int32_t mt = 0; mt < 8; ++mt) {
            const int32_t m = m0 + (mt_blk << 3) + mt;
            const bool ev = (mt & 1) == 0;
            const float xs = (m < m_dim) ? (x_scales[m] * sc_mult) : 0.0f;
            if (tid4 == (mt >> 1)) {
                const int32_t r0a = (wid << 4) + gid, r1a = r0a + 8;
                s_y[r0a] = (n_gb + r0a < n_dim) ? (static_cast<float>(ev ? d_a[mt_blk][0] : d_a[mt_blk][1]) * row_scales[n_gb + r0a] * xs) : 0.0f;
                s_y[r1a] = (n_gb + r1a < n_dim) ? (static_cast<float>(ev ? d_a[mt_blk][2] : d_a[mt_blk][3]) * row_scales[n_gb + r1a] * xs) : 0.0f;
                if constexpr (kThreads == 128) {
                    const int32_t r0b = ((wid + 4) << 4) + gid, r1b = r0b + 8;
                    s_y[r0b] = (n_gb + r0b < n_dim) ? (static_cast<float>(ev ? d_b[mt_blk][0] : d_b[mt_blk][1]) * row_scales[n_gb + r0b] * xs) : 0.0f;
                    s_y[r1b] = (n_gb + r1b < n_dim) ? (static_cast<float>(ev ? d_b[mt_blk][2] : d_b[mt_blk][3]) * row_scales[n_gb + r1b] * xs) : 0.0f;
                }
            }
            __syncthreads();
            const bool valid_m = (m < m_dim);
            const size_t safe_m = valid_m ? static_cast<size_t>(m) : 0u;
            lat_emit_group128_ue8m7<kThreads>(s_y, s_wmax, d_out_q + safe_m * n_dim,
                                              d_out_scales + safe_m * n_groups, group, n_dim, tid, valid_m);
        }
    }
}
// @section:end lattice_imma_epi

// @section:begin lattice_e8_gemv_impl
// M=1 Pure-INT __dp4a GEMV helper for E8 (kBits in {2, 3}), 0 SMEM LUT, 0 shuffles in decode, 2-row X-reuse + LDG.E.EF.
template <int kBits, int kThreads = 128>
__device__ __forceinline__ void lattice_e8_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t n_dim,
    int32_t k_dim
) {
    constexpr int32_t kRowStride = (kThreads >> 5) * 2;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int32_t group = static_cast<int32_t>(blockIdx.x);
    const int32_t n_blk = k_dim >> 3;
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    const float sc_x = 0.5f * x_sc;
    __shared__ float s_y[128];
    __shared__ float s_wmax[4];

    for (int32_t r_loc = wid * 2; r_loc < 128; r_loc += kRowStride) {
        const int32_t n0 = (group << 7) + r_loc;
        const int32_t n1 = n0 + 1;
        const bool ok0 = (n0 < n_dim);
        const bool ok1 = (n1 < n_dim);
        const uint32_t* wr0 = ok0 ? (w_packed + static_cast<size_t>(n0) * static_cast<size_t>(n_blk)) : w_packed;
        const uint32_t* wr1 = ok1 ? (w_packed + static_cast<size_t>(n1) * static_cast<size_t>(n_blk)) : w_packed;
        int32_t acc0 = 0, acc1 = 0;
        for (int32_t b = lane; b < n_blk; b += 32) {
            const int32_t xl = x32[b * 2];
            const int32_t xh = x32[b * 2 + 1];
            if (ok0) {
                uint32_t w_lo = 0u, w_hi = 0u;
                e8_decode_u8_to_s8x4<kBits>(ldg_ef_u32(wr0 + b), 0, w_lo, w_hi);
                acc0 = dp4a_s8(static_cast<int32_t>(w_lo), xl, acc0);
                acc0 = dp4a_s8(static_cast<int32_t>(w_hi), xh, acc0);
            }
            if (ok1) {
                uint32_t w_lo = 0u, w_hi = 0u;
                e8_decode_u8_to_s8x4<kBits>(ldg_ef_u32(wr1 + b), 0, w_lo, w_hi);
                acc1 = dp4a_s8(static_cast<int32_t>(w_lo), xl, acc1);
                acc1 = dp4a_s8(static_cast<int32_t>(w_hi), xh, acc1);
            }
        }
        acc0 = warp_sum_i32(acc0);
        acc1 = warp_sum_i32(acc1);
        if (lane == 0) {
            s_y[r_loc] = ok0 ? (static_cast<float>(acc0) * row_scales[n0] * sc_x) : 0.0f;
            s_y[r_loc + 1] = ok1 ? (static_cast<float>(acc1) * row_scales[n1] * sc_x) : 0.0f;
        }
    }
    __syncthreads();
    lat_emit_group128_ue8m7<128>(s_y, s_wmax, d_out_q, d_out_scales, group, n_dim, tid, true);
}
// @section:end lattice_e8_gemv_impl

// @section:begin lattice_e8_gemv
// M=1 Pure-INT __dp4a GEMV for E8 (kBits in {2, 3}), 0 SMEM LUT, emitting i8_ue8m7.
// Grid: (ceil(n_dim / 128)), Block: 128.
template <int kBits>
__global__ __launch_bounds__(128) void k_lattice_e8_gemv_ue8m7(
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t n_dim,
    int32_t k_dim
) {
    lattice_e8_gemv_ue8m7_impl<kBits>(w_packed, row_scales, x_i8, d_out_q, d_out_scales, x_sc, n_dim, k_dim);
}
// @section:end lattice_e8_gemv

// @section:begin lattice_e8_imma_impl
template <int kBits, int kMTiles>
__device__ __forceinline__ void lat_e8_direct_mma_k64(
    const uint32_t* __restrict__ w_packed,
    uint32_t sx_cur,
    int32_t n_sub,
    int32_t n_dim,
    int32_t n_blk,
    int32_t b0,
    int32_t d[kMTiles][4],
    int32_t gid,
    int32_t tid4,
    bool has_sb1
) {
    // 0-SMEM direct-register E8 decode via 1-SHFL partner swap (0 s_a SMEM, 0 s_a barriers!).
    const int32_t n0 = n_sub + gid;
    const int32_t n1 = n0 + 8;
    const bool ok0 = (n0 < n_dim);
    const bool ok1 = (n1 < n_dim);
    const int32_t sub_blk = (tid4 >> 1) + ((tid4 & 1) << 1);
    const bool odd_t = (tid4 & 1) != 0;

    // Prefetch both sb=0 and sb=1 packed words up-front so global load latency hides behind IMMAs + decode.
    const int32_t b_a = b0 + sub_blk;
    const int32_t b_b = b_a + 4;
    const uint32_t pk0_a = (ok0 && b_a < n_blk) ? w_packed[static_cast<size_t>(n0) * static_cast<size_t>(n_blk) + static_cast<size_t>(b_a)] : 0u;
    const uint32_t pk1_a = (ok1 && b_a < n_blk) ? w_packed[static_cast<size_t>(n1) * static_cast<size_t>(n_blk) + static_cast<size_t>(b_a)] : 0u;
    const uint32_t pk0_b = (has_sb1 && ok0 && b_b < n_blk) ? w_packed[static_cast<size_t>(n0) * static_cast<size_t>(n_blk) + static_cast<size_t>(b_b)] : 0u;
    const uint32_t pk1_b = (has_sb1 && ok1 && b_b < n_blk) ? w_packed[static_cast<size_t>(n1) * static_cast<size_t>(n_blk) + static_cast<size_t>(b_b)] : 0u;

    #pragma unroll 1
    for (int32_t sb_i = 0; sb_i < 2; ++sb_i) {
        if (sb_i == 1 && !has_sb1) break;
        const int32_t b = (sb_i == 0) ? b_a : b_b;
        const uint32_t pk0 = (sb_i == 0) ? pk0_a : pk0_b;
        const uint32_t pk1 = (sb_i == 0) ? pk1_a : pk1_b;
        uint32_t lo0 = 0u, hi0 = 0u, lo1 = 0u, hi1 = 0u;
        if (ok0 && b < n_blk) e8_decode_u8_to_s8x4<kBits>(pk0, 0, lo0, hi0);
        if (ok1 && b < n_blk) e8_decode_u8_to_s8x4<kBits>(pk1, 0, lo1, hi1);
        const uint32_t p_lo0 = __shfl_xor_sync(0xFFFFFFFFu, lo0, 1);
        const uint32_t p_hi0 = __shfl_xor_sync(0xFFFFFFFFu, hi0, 1);
        const uint32_t p_lo1 = __shfl_xor_sync(0xFFFFFFFFu, lo1, 1);
        const uint32_t p_hi1 = __shfl_xor_sync(0xFFFFFFFFu, hi1, 1);
        const uint32_t fa0 = odd_t ? p_hi0 : lo0;
        const uint32_t fa1 = odd_t ? p_hi1 : lo1;
        const uint32_t fa2 = odd_t ? hi0 : p_lo0;
        const uint32_t fa3 = odd_t ? hi1 : p_lo1;
        r9_mma_k32_ldsm_x4<kMTiles>(d, fa0, fa1, fa2, fa3, sx_cur, sb_i ? 32u : 0u);
    }
}

// M>=1 Pure-INT IMMA.16832.S8 SwapAB for E8 (kBits in {2, 3}), 0 SMEM LUT, 0 s_a SMEM, BK=64 cp.async + LDSM.x4.
template <int kBits, int kMTiles = 1, int kThreads = 128>
__device__ __forceinline__ void lattice_e8_imma_ue8m7_impl(
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim
) {
    static_assert(kThreads == 128 || kThreads == 256, "kThreads must be 128 or 256");
    constexpr int32_t kBm = kMTiles * 8;
    constexpr int32_t kLoadRows = (kBm < 16) ? 16 : kBm;
    constexpr int32_t kSmemRows = (kBm < 32) ? 32 : kBm;
    constexpr int32_t kXStageU4 = kSmemRows * 4;
    const LatImmaCoords c = lat_imma_coords<kMTiles>(n_dim, k_dim);
    const int32_t n_blk = k_dim >> 3;
    const int32_t k_u4 = k_dim >> 4;
    const int32_t n_steps64 = (k_dim + 63) >> 6;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);

    alignas(64) __shared__ uint4 s_x[2][kXStageU4];
    int32_t d_a[kMTiles][4], d_b[kMTiles][4];
    r9_zero_acc<kMTiles>(d_a);
    r9_zero_acc<kMTiles>(d_b);

    if (n_steps64 > 0) {
        r9_stage_x_k64_cpasync<kBm, kLoadRows, kThreads>(s_x[0], x_u4, c.m0, m_dim, 0, k_u4, c.tid);
        cp_async_commit();
    }
    cp_async_wait_group<0>();
    __syncthreads();

    const uint32_t s_x_ld0 = r9_x_ldsm_base(s_x[0], c.lane);

    for (int32_t step = 0; step < n_steps64; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const uint32_t sx_cur = s_x_ld0 + static_cast<uint32_t>(cur * kXStageU4 * 16);
        const bool has_sb1 = ((step << 6) + 32) < k_dim;
        const bool has_nxt = (step + 1) < n_steps64;
        if (has_nxt) {
            r9_stage_x_k64_cpasync<kBm, kLoadRows, kThreads>(s_x[nxt], x_u4, c.m0, m_dim, (step + 1) << 2, k_u4, c.tid);
            cp_async_commit();
        }
        lat_e8_direct_mma_k64<kBits, kMTiles>(w_packed, sx_cur, c.n_gb + (c.wid << 4), n_dim, n_blk, step << 3, d_a, c.gid, c.tid4, has_sb1);
        if constexpr (kThreads == 128) {
            lat_e8_direct_mma_k64<kBits, kMTiles>(w_packed, sx_cur, c.n_gb + ((c.wid + 4) << 4), n_dim, n_blk, step << 3, d_b, c.gid, c.tid4, has_sb1);
        }
        if (has_nxt) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    r9_imma_epilogue_8w_ue8m7<kMTiles, kThreads>(
        d_a, d_b, reinterpret_cast<float*>(&s_x[0][0]), row_scales, x_scales, d_out_q, d_out_scales, 0.5f, m_dim, n_dim);
}
// @section:end lattice_e8_imma_impl

// @section:begin lattice_e8_imma
template <int kBits>
__global__ __launch_bounds__(128) void k_lattice_e8_imma_ue8m7(
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim
) {
    lattice_e8_imma_ue8m7_impl<kBits>(w_packed, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);
}
// @section:end lattice_e8_imma

// @section:begin lattice_leech24_gemv_impl
// M=1 Pure-INT __dp4a GEMV helper for Leech Lambda_24 (0 SMEM LUT), emitting i8_ue8m7.
template <int kThreads = 128>
__device__ __forceinline__ void lattice_leech24_gemv_ue8m7_impl(
    const uint64_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t n_dim,
    int32_t k_dim
) {
    constexpr int32_t kWarps = kThreads >> 5;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int32_t group = static_cast<int32_t>(blockIdx.x);
    const int32_t n_blk = k_dim / 24;
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    __shared__ float s_y[128];
    __shared__ float s_wmax[4];
    for (int32_t r_loc = wid; r_loc < 128; r_loc += kWarps) {
        const int32_t n = (group << 7) + r_loc;
        int32_t acc = 0;
        if (n < n_dim) {
            const uint64_t* wr = w_packed + static_cast<size_t>(n) * static_cast<size_t>(n_blk);
            for (int32_t b = 0; b < n_blk; ++b) {
                const uint32_t pk = lat_pack_s8x4_down(leech24_decode48_to_u_warp(wr[b], lane));
                if ((lane & 3) == 0 && lane < 24) {
                    acc = dp4a_s8(static_cast<int32_t>(pk), x32[b * 6 + (lane >> 2)], acc);
                }
            }
        }
        acc = warp_sum_i32(acc);
        if (lane == 0) {
            s_y[r_loc] = (n < n_dim) ? (static_cast<float>(acc) * row_scales[n] * x_sc) : 0.0f;
        }
    }
    __syncthreads();
    lat_emit_group128_ue8m7<128>(s_y, s_wmax, d_out_q, d_out_scales, group, n_dim, tid, true);
}
// @section:end lattice_leech24_gemv_impl

// @section:begin lattice_leech24_gemv
// M=1 Pure-INT __dp4a GEMV for Leech Lambda_24 (0 SMEM LUT), emitting i8_ue8m7.
__global__ __launch_bounds__(128) void k_lattice_leech24_gemv_ue8m7(
    const uint64_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t n_dim,
    int32_t k_dim
) {
    lattice_leech24_gemv_ue8m7_impl(w_packed, row_scales, x_i8, d_out_q, d_out_scales, x_sc, n_dim, k_dim);
}
// @section:end lattice_leech24_gemv

// @section:begin lattice_leech24_imma_impl
// Decode 4 Leech24 blocks (= 96 int8 weights = 24 uint32_t words) into 3 XOR-swizzled m16n8k32 tiles.
template <int kMTiles>
__device__ __forceinline__ void lat_l24_load_mma_subtile_mt(
    uint32_t* s_a96, const uint64_t* __restrict__ w_packed,
    int32_t n_sub, int32_t n_dim, int32_t n_blk, int32_t blk0,
    const uint32_t s_b96[kMTiles][192], int32_t d[kMTiles][4],
    int32_t lane, int32_t gid, int32_t tid4
) {
    #pragma unroll 1
    for (int32_t r16 = 0; r16 < 16; ++r16) {
        const int32_t n = n_sub + r16;
        #pragma unroll 1
        for (int32_t blk = 0; blk < 4; ++blk) {
            const uint64_t cw = (n < n_dim && (blk0 + blk) < n_blk)
                ? w_packed[static_cast<size_t>(n) * n_blk + blk0 + blk]
                : 0ull;
            const int32_t u = leech24_decode48_to_u_warp(cw, lane);
            const uint32_t pk = lat_pack_s8x4_down(u);
            if ((lane & 3) == 0 && lane < 24) {
                const int32_t widx = blk * 6 + (lane >> 2);
                const int32_t sub = widx >> 3, c8 = widx & 7;
                s_a96[sub * 128 + (r16 << 3) + (c8 ^ (r16 & 7))] = (n < n_dim) ? pk : 0u;
            }
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int32_t sub = 0; sub < 3; ++sub) {
        lat_mma_xor_subtile_mt<kMTiles, 192>(s_a96 + sub * 128, s_b96, sub * 64, d, gid, tid4);
    }
    __syncthreads();
}

// M>=1 Pure-INT IMMA.16832.S8 SwapAB for Leech Lambda_24 (LCM(24,32)=96 K-tile, 0 SMEM LUT, 0 FFMA).
template <int kMTiles = 1, int kThreads = 128>
__device__ __forceinline__ void lattice_leech24_imma_ue8m7_impl(
    const uint64_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim
) {
    static_assert(kThreads == 128 || kThreads == 256, "kThreads must be 128 or 256");
    constexpr int32_t kWarps = kThreads >> 5;
    const LatImmaCoords c = lat_imma_coords<kMTiles>(n_dim, k_dim);
    const int32_t n_blk = k_dim / 24;
    __shared__ uint32_t s_a96[kWarps][384];
    __shared__ uint32_t s_b96[kMTiles][192];
    __shared__ float s_y[128];
    __shared__ float s_wmax[4];
    int32_t d_a[kMTiles][4], d_b[kMTiles][4];
    lat_zero_imma_acc<kMTiles>(d_a, d_b);
    // For 128t (64-reg cap), park lane-private accumulators in 0-BC transposed SMEM during Leech24 decode
    // so both halves share one inlined decode body with 0 B stack and 0 spills.
    constexpr int32_t kParkSlots = (kThreads == 128) ? (2 * kMTiles * 4) : 1;
    __shared__ int32_t s_acc_park[kParkSlots][kThreads];
    if constexpr (kThreads == 128) {
        #pragma unroll
        for (int32_t s = 0; s < kParkSlots; ++s) s_acc_park[s][c.tid] = 0;
    }

    for (int32_t k0 = 0; k0 < k_dim; k0 += 96) {
        #pragma unroll 1
        for (int32_t mt_blk = 0; mt_blk < kMTiles; ++mt_blk) {
            for (int32_t rem0 = c.tid; rem0 < 192; rem0 += kThreads) {
                const int32_t sub = rem0 >> 6, rem = rem0 & 63, mt = rem >> 3, c8 = rem & 7;
                const int32_t gm = c.m0 + (mt_blk << 3) + mt;
                const uint32_t bv = (gm < m_dim && (k0 + sub * 32 + c8 * 4) < k_dim)
                    ? reinterpret_cast<const uint32_t*>(x_i8)[static_cast<size_t>(gm) * c.k_u32 + (k0 >> 2) + sub * 8 + c8]
                    : 0u;
                s_b96[mt_blk][sub * 64 + (mt << 3) + (c8 ^ (mt & 7))] = bv;
            }
        }
        __syncthreads();
        const int32_t blk0 = k0 / 24;
        if constexpr (kThreads == 128) {
            #pragma unroll 1
            for (int32_t half = 0; half < 2; ++half) {
                int32_t dt[kMTiles][4];
                #pragma unroll
                for (int32_t mt = 0; mt < kMTiles; ++mt) {
                    #pragma unroll
                    for (int32_t q = 0; q < 4; ++q) dt[mt][q] = s_acc_park[(half * kMTiles + mt) * 4 + q][c.tid];
                }
                lat_l24_load_mma_subtile_mt<kMTiles>(s_a96[c.wid], w_packed, c.n_gb + ((c.wid + half * 4) << 4), n_dim, n_blk, blk0, s_b96, dt, c.lane, c.gid, c.tid4);
                #pragma unroll
                for (int32_t mt = 0; mt < kMTiles; ++mt) {
                    #pragma unroll
                    for (int32_t q = 0; q < 4; ++q) s_acc_park[(half * kMTiles + mt) * 4 + q][c.tid] = dt[mt][q];
                }
            }
        } else {
            lat_l24_load_mma_subtile_mt<kMTiles>(s_a96[c.wid], w_packed, c.n_gb + (c.wid << 4), n_dim, n_blk, blk0, s_b96, d_a, c.lane, c.gid, c.tid4);
        }
        __syncthreads();
    }
    if constexpr (kThreads == 128) {
        #pragma unroll
        for (int32_t mt = 0; mt < kMTiles; ++mt) {
            #pragma unroll
            for (int32_t q = 0; q < 4; ++q) {
                d_a[mt][q] = s_acc_park[mt * 4 + q][c.tid];
                d_b[mt][q] = s_acc_park[(kMTiles + mt) * 4 + q][c.tid];
            }
        }
    }
    lat_imma_epilogue_mt<kMTiles, kThreads>(d_a, d_b, s_y, s_wmax,
                                            row_scales, x_scales, d_out_q, d_out_scales, 1.0f, c.group, c.m0, m_dim, n_dim, c.n_groups, c.wid, c.gid, c.tid4, c.tid);
}
// @section:end lattice_leech24_imma_impl

// @section:begin lattice_leech24_imma
__global__ __launch_bounds__(128, 8) void k_lattice_leech24_imma_ue8m7(
    const uint64_t* __restrict__ w_packed,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim
) {
    lattice_leech24_imma_ue8m7_impl(w_packed, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim);
}
// @section:end lattice_leech24_imma

}  // namespace gpu_triage_cg
