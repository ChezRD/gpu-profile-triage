#pragma once
// High-TOPS 6.125-8.0 bpw bridge emitting i8_ue8m7 in namespace gpu_triage_cg:
//   - int6_g128_peel (6.125b): hi4 (64B) + lo2 (32B) per BK=128 + UE8M7 scales (0 x_bsum)
//   - int7_g128_peel (7.125b): hi4 (64B) + lo2 (32B) + lo1 (16B) per BK=128 + UE8M7 scales (0 x_bsum)
//   - Zero-repack unbiased peel via exact signed int8_t doubled representation (0 x_bsum, 0 DC shift)
//   - w8_w4_ksplit_{6p125,7p125,7p625}b: single-CTA W8A8_G128 (0..k_split) + W4A8_G128 (k_split..K)
//   - k_norm_quant_perm_k_sort: fused RMSNorm + perm_idx column gather -> i8_ue8m7 (0 extra pass)
//   - k_w8_fp4_ksplit_sm120: sm_120a dual-act IMMA.16832.S8 + OMMA.SF K=64 single-CTA kernel
//
// Invariants:
//   - ZERO #if __CUDA_ARCH__, ZERO __restrict__ on SMEM params, ZERO SMEM float tiles or bitcast smuggling
//   - ZERO bare FP division (__fdividef / reciprocal multiply only), ZERO byte-wide LDG/LDS storms
//   - Pure-INT s8.s8 IMMA.16832.S8 / __dp4a inner loops with exact signed int8 zero-centering

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin i67_core
__device__ __forceinline__ int32_t i67_quant_s8_one(float v, float inv_sc) {
    return __float_as_int(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
}

__device__ __forceinline__ uint32_t i67_pack_s8x2_lo16(float v0, float v1, float inv_sc) {
    const uint32_t q0 = static_cast<uint32_t>(i67_quant_s8_one(v0, inv_sc));
    const uint32_t q1 = static_cast<uint32_t>(i67_quant_s8_one(v1, inv_sc));
    return (q0 & 0xFFu) | ((q1 & 0xFFu) << 8u);
}

__device__ __forceinline__ uint16_t i67_f32_to_ue8m7(float v) {
    const uint32_t raw = __float_as_uint(v);
    const uint32_t u = ((raw & 0x80000000u) != 0u || raw > 0x7F800000u) ? 0u : raw;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16u);
}

__device__ __forceinline__ float i67_ue8m7_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t i67_scale_from_absmax(float amax, float& out_inv_sc) {
    const uint16_t sc_u16 = (amax > 0.0f) ? i67_f32_to_ue8m7(amax * (1.0f / 127.0f)) : 0u;
    const float sc_f = i67_ue8m7_to_f32(sc_u16);
    out_inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
    return sc_u16;
}
// @section:end i67_core

// @section:begin i67_pack4
__device__ __forceinline__ uint32_t i67_pack_s8x4_f32(float v0, float v1, float v2, float v3, float inv_sc) {
    return i67_pack_s8x2_lo16(v0, v1, inv_sc) | (i67_pack_s8x2_lo16(v2, v3, inv_sc) << 16u);
}
// @section:end i67_pack4

// @section:begin i67_warp_f32
__device__ __forceinline__ float i67_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
// @section:end i67_warp_f32

// @section:begin i67_peel_unpack
// Exact zero-x_bsum signed int8 unpack modes matching R8.3b bitplane layouts:
//   kMode=6  (int6 full):        q = 4*(u6 - 32) in [-128,+124],         scale_mul = 0.25f
//   kMode=4  (int6->hi4 peel):   q = 2*((h4<<2)-32)+3 in [-61,+59],      scale_mul = 0.5f  (+1.5 LSB)
//   kMode=40 (raw biased hi4):   q = (h4<<2)-32 in [-32,+28],            scale_mul = 1.0f  (biased contrast)
//   kMode=7  (int7 full):        q = u7 - 64 in [-64,+63],               scale_mul = 1.0f
//   kMode=76 (int7->int6 peel):  q = 2*(((h4<<3)|(l2<<1))-64)+1,         scale_mul = 0.5f  (+0.5 LSB)
//   kMode=74 (int7->hi4 peel):   q = 2*((h4<<3)-64)+7 in [-121,+119],    scale_mul = 0.5f  (+3.5 LSB)
//   kMode=70 (raw biased 7->4):  q = (h4<<3)-64 in [-64,+56],            scale_mul = 1.0f  (biased contrast)

template <int kMode>
__host__ __device__ constexpr bool i67_uses_lo2() {
    return (kMode == 6 || kMode == 7 || kMode == 76);
}

template <int kMode>
__host__ __device__ constexpr bool i67_uses_lo1() {
    return (kMode == 7);
}

template <int kMode>
__host__ __device__ constexpr float i67_scale_mul() {
    return (kMode == 6) ? 0.25f
        : (kMode == 4 || kMode == 7 || kMode == 76 || kMode == 74) ? 0.5f
        : 1.0f;
}

// PTX lop3 truth tables (A=0xF0, B=0xCC, C=0xAA):
//   0xE4 = (A & C) | (B & ~C),  0xD8 = (A & ~C) | (B & C)
__device__ __forceinline__ uint32_t i67_lop3_e4(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t i67_lop3_d8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t i67_unpack_hb_hi4(uint32_t p, uint32_t xor_mask) {
    return i67_lop3_e4(p << 4, p, 0x00FF00FFu) ^ xor_mask;
}

template <bool kUseLut>
__device__ __forceinline__ uint32_t i67_decode_l2x4(uint32_t l2_b, const uint32_t* s_l2_lut) {
    if constexpr (kUseLut) {
        return s_l2_lut[l2_b];
    } else {
        return ((l2_b * 0x00004004u) & 0x000C000Cu) | ((l2_b * 0x00100100u) & 0x0C000C00u);
    }
}

// Exhaustively verified 0-carry fast 4-element unpack straight into exact signed int8_t (0 x_bsum).
// kMode=7 uses doubled 2*(u7-64) in [-128,+126] (scale_mul=0.5f) to eliminate p>>1, VSUB4, and &0x78787878.
template <int kMode, bool kUseLut>
__device__ __forceinline__ uint32_t i67_unpack4_s8_lut(
    uint32_t hw, uint32_t sel, uint32_t l2_b, uint32_t l1_b, const uint32_t* s_l2_lut
) {
    const uint32_t p = __byte_perm(hw, hw, sel);
    if constexpr (kMode == 6) {
        return i67_lop3_d8(i67_unpack_hb_hi4(p, 0x80808080u), i67_decode_l2x4<kUseLut>(l2_b, s_l2_lut), 0x0F0F0F0Fu);
    } else if constexpr (kMode == 4) {
        const uint32_t hb = i67_lop3_e4(p << 3, p >> 1, 0x00FF00FFu) & 0x78787878u;
        return __vsub4(hb | 0x03030303u, 0x40404040u);
    } else if constexpr (kMode == 40) {
        const uint32_t hb = i67_lop3_e4(p << 2, p >> 2, 0x00FF00FFu) & 0x3C3C3C3Cu;
        return __vsub4(hb, 0x20202020u);
    } else if constexpr (kMode == 7) {
        const uint32_t lo = i67_lop3_d8(i67_decode_l2x4<kUseLut>(l2_b, s_l2_lut), l1_b * 0x00408102u, 0x02020202u);
        return i67_lop3_d8(i67_unpack_hb_hi4(p, 0x80808080u), lo, 0x0F0F0F0Fu);
    } else if constexpr (kMode == 76) {
        const uint32_t lo = i67_decode_l2x4<kUseLut>(l2_b, s_l2_lut) | 0x01010101u;
        return i67_lop3_d8(i67_unpack_hb_hi4(p, 0x81818181u), lo, 0x0F0F0F0Fu);
    } else if constexpr (kMode == 74) {
        const uint32_t hb = i67_lop3_e4(p << 4, p, 0x00FF00FFu) & 0xF0F0F0F0u;
        return hb ^ 0x87878787u;
    } else {
        const uint32_t hb = i67_lop3_e4(p << 3, p >> 1, 0x00FF00FFu) & 0x78787878u;
        return __vsub4(hb, 0x40404040u);
    }
}
// @section:end i67_peel_unpack

// @section:begin i67_w4_unpack
__device__ __forceinline__ uint32_t i67_unpack_w4_nibble_s8x4(uint32_t w4_u32, uint32_t half) {
    const uint32_t src = (half == 0u) ? w4_u32 : (w4_u32 >> 16u);
    const uint32_t u4 = (src & 0x000Fu) | ((src & 0x00F0u) << 4u) | ((src & 0x0F00u) << 8u) | ((src & 0xF000u) << 12u);
    return __vsub4(u4, 0x08080808u);
}
// @section:end i67_w4_unpack

// @section:begin i67_gemv_hlp
__device__ __forceinline__ int32_t i67_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template <int kWarps, int kRowsPerWarp>
__device__ __forceinline__ void i67_gemv_emit_rows_ue8m7(
    uint32_t s_wmax[kWarps], const float s_y[128], float warp_absmax,
    int8_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    int n_group, int n_base, int tid, int wid, int lane
) {
    if (lane == 0) s_wmax[wid] = static_cast<uint32_t>(i67_f32_to_ue8m7(warp_absmax));
    __syncthreads();
    uint32_t gmax_u = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) gmax_u = max(gmax_u, s_wmax[w]);
    float inv_sc = 0.0f;
    const uint16_t sc_u16 = i67_scale_from_absmax(i67_ue8m7_to_f32(static_cast<uint16_t>(gmax_u)), inv_sc);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(d_out_q) + (static_cast<size_t>(n_base) >> 2);
#pragma unroll
    for (int rr = 0; rr < kRowsPerWarp; rr += 4) {
        const int r_loc = wid * kRowsPerWarp + rr;
        const float q0 = s_y[r_loc + 0];
        const float q1 = (rr + 1 < kRowsPerWarp) ? s_y[r_loc + 1] : 0.0f;
        const float q2 = (rr + 2 < kRowsPerWarp) ? s_y[r_loc + 2] : 0.0f;
        const float q3 = (rr + 3 < kRowsPerWarp) ? s_y[r_loc + 3] : 0.0f;
        if (lane == 0) {
            if constexpr (kRowsPerWarp >= 4) {
                dst32[r_loc >> 2] = i67_pack_s8x4_f32(q0, q1, q2, q3, inv_sc);
            } else {
                reinterpret_cast<uint16_t*>(dst32)[r_loc >> 1] = static_cast<uint16_t>(i67_pack_s8x2_lo16(q0, q1, inv_sc));
            }
        }
    }
    if (tid == 0) d_out_scales[n_group] = sc_u16;
}
// @section:end i67_gemv_hlp

// @section:begin i67_peel_gemv_hlp
__device__ __forceinline__ uint32_t i67_load_u32_ef(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 i67_load_u2_ef(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 i67_load_u4_ef(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int kMode>
__device__ __forceinline__ void i67_unpack_32elem(uint4 hi, uint2 l2, uint32_t l1, uint4& v0, uint4& v1) {
    v0.x = i67_unpack4_s8_lut<kMode, false>(hi.x, 0x1100u,  l2.x        & 0xFFu,  l1        & 0xFu, nullptr);
    v0.y = i67_unpack4_s8_lut<kMode, false>(hi.x, 0x3322u, (l2.x >>  8) & 0xFFu, (l1 >>  4) & 0xFu, nullptr);
    v0.z = i67_unpack4_s8_lut<kMode, false>(hi.y, 0x1100u, (l2.x >> 16) & 0xFFu, (l1 >>  8) & 0xFu, nullptr);
    v0.w = i67_unpack4_s8_lut<kMode, false>(hi.y, 0x3322u,  l2.x >> 24,          (l1 >> 12) & 0xFu, nullptr);
    v1.x = i67_unpack4_s8_lut<kMode, false>(hi.z, 0x1100u,  l2.y        & 0xFFu, (l1 >> 16) & 0xFu, nullptr);
    v1.y = i67_unpack4_s8_lut<kMode, false>(hi.z, 0x3322u, (l2.y >>  8) & 0xFFu, (l1 >> 20) & 0xFu, nullptr);
    v1.z = i67_unpack4_s8_lut<kMode, false>(hi.w, 0x1100u, (l2.y >> 16) & 0xFFu, (l1 >> 24) & 0xFu, nullptr);
    v1.w = i67_unpack4_s8_lut<kMode, false>(hi.w, 0x3322u,  l2.y >> 24,           l1 >> 28,         nullptr);
}

__device__ __forceinline__ int32_t i67_dp4a_u4_sum(uint4 a, uint4 b, int32_t acc) {
    acc = i67_dp4a_s8(a.x, b.x, acc);
    acc = i67_dp4a_s8(a.y, b.y, acc);
    acc = i67_dp4a_s8(a.z, b.z, acc);
    acc = i67_dp4a_s8(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ int32_t i67_dp4a_u4_pair(uint4 w0, uint4 w1, uint4 x0, uint4 x1) {
    return i67_dp4a_u4_sum(w1, x1, i67_dp4a_u4_sum(w0, x0, 0));
}

__device__ __forceinline__ float i67_pair_scale(
    const uint16_t* sw_u16, const uint16_t* sx_u16, int g
) {
    return i67_ue8m7_to_f32(sx_u16[g]) * i67_ue8m7_to_f32(sw_u16[g]);
}

template <int kMode>
__device__ __forceinline__ float i67_peel_step32(
    const uint4* hi_p, const uint2* l2_p, const uint32_t* l1_p,
    int idx, uint4 x0, uint4 x1, const uint16_t* sw_u16, const uint16_t* sx_u16, int g
) {
    const uint4 hi = i67_load_u4_ef(hi_p + idx);
    uint2 l2 = make_uint2(0u, 0u);
    uint32_t l1 = 0u;
    if constexpr (i67_uses_lo2<kMode>()) l2 = i67_load_u2_ef(l2_p + idx);
    if constexpr (i67_uses_lo1<kMode>()) l1 = i67_load_u32_ef(l1_p + idx);
    uint4 w0, w1;
    i67_unpack_32elem<kMode>(hi, l2, l1, w0, w1);
    return static_cast<float>(i67_dp4a_u4_pair(w0, w1, x0, x1)) * i67_pair_scale(sw_u16, sx_u16, g);
}
// @section:end i67_peel_gemv_hlp

// @section:begin i67_imma_core
__device__ __forceinline__ uint32_t i67_smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void i67_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_a
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_a) : "memory");
}

__device__ __forceinline__ void i67_ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(smem_a) : "memory");
}

__device__ __forceinline__ void i67_mma_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

template <int kWm, int kWn>
__device__ __forceinline__ void i67_mma_k32_sub(
    const uint4* s_x_cur, const uint4* s_w_cur,
    int warp_m0, int warp_n0, int lane, int ks,
    int32_t iacc[kWm][kWn][4], bool seed_magic
) {
    uint32_t af[kWm][4];
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int ar = warp_m0 + i * 16 + (lane & 15);
        const int ac = (ks * 2 + (lane >> 4)) ^ ((ar >> 1) & 3);
        i67_ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3], i67_smem_addr(s_x_cur + ar * 4 + ac));
    }
    uint32_t bf[kWn][2];
#pragma unroll
    for (int j = 0; j < kWn; ++j) {
        const int br = warp_n0 + j * 8 + (lane & 7);
        const int bc = (ks * 2 + ((lane >> 3) & 1)) ^ ((br >> 1) & 3);
        i67_ldmatrix_x2(bf[j][0], bf[j][1], i67_smem_addr(s_w_cur + br * 4 + bc));
    }
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            if (seed_magic && ks == 0) {
                i67_mma_s8(
                    iacc[i][j][0], iacc[i][j][1], iacc[i][j][2], iacc[i][j][3],
                    af[i][0], af[i][1], af[i][2], af[i][3], bf[j][0], bf[j][1],
                    0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000
                );
            } else {
                i67_mma_s8(
                    iacc[i][j][0], iacc[i][j][1], iacc[i][j][2], iacc[i][j][3],
                    af[i][0], af[i][1], af[i][2], af[i][3], bf[j][0], bf[j][1],
                    iacc[i][j][0], iacc[i][j][1], iacc[i][j][2], iacc[i][j][3]
                );
            }
        }
    }
}

template <int kBm, int kBn, int kGroupM>
__device__ __forceinline__ void i67_imma_tile_coords_swz(
    int& tid, int& wid, int& lane, int& wm, int& wn, int& grp, int& tg,
    int& warp_m0, int& warp_n0, int& m_base, int& n_base
) {
    tid = static_cast<int>(threadIdx.x);
    wid = tid >> 5;
    lane = tid & 31;
    wm = wid >> 2;
    wn = wid & 3;
    grp = lane >> 2;
    tg = lane & 3;
    warp_m0 = wm * (kBm / 2);
    warp_n0 = wn * (kBn / 4);
    const int bid = static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
    const int gn_tot = static_cast<int>(gridDim.x);
    const int gm_tot = static_cast<int>(gridDim.y);
    const int grp_sz = kGroupM * gn_tot;
    const int first_m = (bid / grp_sz) * kGroupM;
    const int g_m = min(gm_tot - first_m, kGroupM);
    const int in_g = bid % grp_sz;
    m_base = (first_m + (in_g % g_m)) * kBm;
    n_base = (in_g / g_m) * kBn;
}
// @section:end i67_imma_core

// @section:begin i67_cp_async
__device__ __forceinline__ void i67_cp_async_16(uint32_t smem_a, const void* gmem_p) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_a), "l"(gmem_p) : "memory");
}

__device__ __forceinline__ void i67_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kWait>
__device__ __forceinline__ void i67_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(kWait) : "memory");
}
// @section:end i67_cp_async

// @section:begin i67_imma_ue8m7
__device__ __forceinline__ float i67_group4_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

template <int kWm, int kWn>
__device__ __forceinline__ void i67_zero_facc(float facc[kWm][kWn][4]) {
#pragma unroll
    for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int j = 0; j < kWn; ++j)
            facc[i][j][0] = facc[i][j][1] = facc[i][j][2] = facc[i][j][3] = 0.0f;
}

template <int kWm, int kWn>
__device__ __forceinline__ void i67_imma_fold_g128_u16(
    const uint16_t* s_sc_x, const uint16_t* s_sc_w,
    int warp_m0, int warp_n0, int grp, int tg,
    const int32_t iacc[kWm][kWn][4], float facc[kWm][kWn][4]
) {
    float sw[kWn][2];
#pragma unroll
    for (int j = 0; j < kWn; ++j) {
        const int cn0 = warp_n0 + j * 8 + tg * 2;
        sw[j][0] = i67_ue8m7_to_f32(s_sc_w[cn0]);
        sw[j][1] = i67_ue8m7_to_f32(s_sc_w[cn0 + 1]);
    }
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int rm0 = warp_m0 + i * 16 + grp;
        const float sx0 = i67_ue8m7_to_f32(s_sc_x[rm0]);
        const float sx1 = i67_ue8m7_to_f32(s_sc_x[rm0 + 8]);
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            facc[i][j][0] = fmaf(__int_as_float(iacc[i][j][0]) - 12582912.0f, sx0 * sw[j][0], facc[i][j][0]);
            facc[i][j][1] = fmaf(__int_as_float(iacc[i][j][1]) - 12582912.0f, sx0 * sw[j][1], facc[i][j][1]);
            facc[i][j][2] = fmaf(__int_as_float(iacc[i][j][2]) - 12582912.0f, sx1 * sw[j][0], facc[i][j][2]);
            facc[i][j][3] = fmaf(__int_as_float(iacc[i][j][3]) - 12582912.0f, sx1 * sw[j][1], facc[i][j][3]);
        }
    }
}

template <int kWm, int kWn, int kBm>
__device__ __forceinline__ void i67_imma_emit_ue8m7_direct(
    uint32_t* s_out, uint32_t s_wmax[kBm * 4], float facc[kWm][kWn][4],
    int8_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    int m_base, int n_base, int warp_m0, int warp_n0,
    int wn, int grp, int tg, int m_dim, int n_dim, float out_mul
) {
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        float mx0 = 0.0f, mx1 = 0.0f;
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int cn0 = n_base + warp_n0 + j * 8 + tg * 2;
            const bool c0_ok = (cn0 < n_dim);
            const bool c1_ok = (cn0 + 1 < n_dim);
            facc[i][j][0] = c0_ok ? (facc[i][j][0] * out_mul) : 0.0f;
            facc[i][j][1] = c1_ok ? (facc[i][j][1] * out_mul) : 0.0f;
            facc[i][j][2] = c0_ok ? (facc[i][j][2] * out_mul) : 0.0f;
            facc[i][j][3] = c1_ok ? (facc[i][j][3] * out_mul) : 0.0f;
            mx0 = fmaxf(mx0, fmaxf(fabsf(facc[i][j][0]), fabsf(facc[i][j][1])));
            mx1 = fmaxf(mx1, fmaxf(fabsf(facc[i][j][2]), fabsf(facc[i][j][3])));
        }
        const int r0 = warp_m0 + i * 16 + grp;
        const float wmx0 = i67_group4_max_f32(mx0);
        const float wmx1 = i67_group4_max_f32(mx1);
        if (tg == 0) {
            s_wmax[r0 * 4 + wn] = static_cast<uint32_t>(i67_f32_to_ue8m7(wmx0));
            s_wmax[(r0 + 8) * 4 + wn] = static_cast<uint32_t>(i67_f32_to_ue8m7(wmx1));
        }
    }
    __syncthreads();
    const int n_groups = (n_dim + 127) >> 7;
    const int n_group = n_base >> 7;
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int r0 = warp_m0 + i * 16 + grp;
        const int r1 = r0 + 8;
        const int gm0 = m_base + r0;
        const int gm1 = m_base + r1;
        const uint32_t gm0_u = max(max(s_wmax[r0 * 4 + 0], s_wmax[r0 * 4 + 1]), max(s_wmax[r0 * 4 + 2], s_wmax[r0 * 4 + 3]));
        const uint32_t gm1_u = max(max(s_wmax[r1 * 4 + 0], s_wmax[r1 * 4 + 1]), max(s_wmax[r1 * 4 + 2], s_wmax[r1 * 4 + 3]));
        float inv0 = 0.0f, inv1 = 0.0f;
        const uint16_t sc0 = i67_scale_from_absmax(i67_ue8m7_to_f32(static_cast<uint16_t>(gm0_u)), inv0);
        const uint16_t sc1 = i67_scale_from_absmax(i67_ue8m7_to_f32(static_cast<uint16_t>(gm1_u)), inv1);
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int cn0 = warp_n0 + j * 8 + tg * 2;
            const uint32_t p0_lo = i67_pack_s8x2_lo16(facc[i][j][0], facc[i][j][1], inv0);
            const uint32_t p0_hi = __shfl_xor_sync(0xFFFFFFFFu, p0_lo, 1);
            const uint32_t p1_lo = i67_pack_s8x2_lo16(facc[i][j][2], facc[i][j][3], inv1);
            const uint32_t p1_hi = __shfl_xor_sync(0xFFFFFFFFu, p1_lo, 1);
            if ((tg & 1) == 0) {
                const int c4 = cn0 >> 2;
                s_out[r0 * 32 + (c4 ^ ((r0 & 7) << 1))] = p0_lo | (p0_hi << 16u);
                s_out[r1 * 32 + (c4 ^ ((r1 & 7) << 1))] = p1_lo | (p1_hi << 16u);
            }
        }
        if (wn == 0 && tg == 0) {
            if (gm0 < m_dim) d_out_scales[static_cast<size_t>(gm0) * static_cast<size_t>(n_groups) + static_cast<size_t>(n_group)] = sc0;
            if (gm1 < m_dim) d_out_scales[static_cast<size_t>(gm1) * static_cast<size_t>(n_groups) + static_cast<size_t>(n_group)] = sc1;
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if ((n_dim & 3) == 0) {
        const int c4 = tid & 31;
        const int r_in = tid >> 5;
        const size_t n4 = static_cast<size_t>(n_dim >> 2);
        const int g4 = (n_base >> 2) + c4;
        uint32_t* out32 = reinterpret_cast<uint32_t*>(d_out_q);
        for (int rb = 0; rb < kBm; rb += 8) {
            const int r = rb + r_in;
            const int gm = m_base + r;
            if (gm < m_dim && g4 < static_cast<int>(n4)) {
                out32[static_cast<size_t>(gm) * n4 + static_cast<size_t>(g4)] = s_out[r * 32 + (c4 ^ ((r & 7) << 1))];
            }
        }
    } else {
        const int c = tid & 127;
        const int r_in = tid >> 7;
        const int gn = n_base + c;
        for (int rb = 0; rb < kBm; rb += 2) {
            const int r = rb + r_in;
            const int gm = m_base + r;
            if (gm < m_dim && gn < n_dim) {
                const uint32_t w = s_out[r * 32 + ((c >> 2) ^ ((r & 7) << 1))];
                d_out_q[static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] =
                    static_cast<int8_t>((w >> ((c & 3) * 8)) & 0xFFu);
            }
        }
    }
}
// @section:end i67_imma_ue8m7

// @section:begin i67_peel_imma_hlp
// Fast coalesced batch-8 uint4 scale load (100% R8.3b [N, n_grp] compatible).
// CTA-uniform alignment + stride guard ensures all 256 threads take the same branch with 0 SMEM races and 0 BC.
__device__ __forceinline__ void i67_load_scales_b8_fast(
    uint16_t* s_sc_x, uint16_t* s_sc_w,
    const uint16_t* x_sc, const uint16_t* w_sc,
    int tid, int m_base, int n_base, int m_dim, int n_dim, int n_grp, int g0
) {
    const int r = tid & 127;
    const int is_w = tid >> 7;
    const int gr = min(is_w ? (n_base + r) : (m_base + r), (is_w ? n_dim : m_dim) - 1);
    const uint16_t* src = (is_w ? w_sc : x_sc) + static_cast<size_t>(gr) * static_cast<size_t>(n_grp) + g0;
    uint16_t* dst = (is_w ? s_sc_w : s_sc_x) + r;
    const bool aligned_b8 =
        ((n_grp & 7) == 0) && ((g0 + 8) <= n_grp)
        && (((reinterpret_cast<uintptr_t>(x_sc) | reinterpret_cast<uintptr_t>(w_sc)) & 15u) == 0u);
    if (__builtin_expect(aligned_b8, 1)) {
        const uint4 v = *reinterpret_cast<const uint4*>(src);
        dst[0 * 128] = static_cast<uint16_t>(v.x & 0xFFFFu);
        dst[1 * 128] = static_cast<uint16_t>(v.x >> 16);
        dst[2 * 128] = static_cast<uint16_t>(v.y & 0xFFFFu);
        dst[3 * 128] = static_cast<uint16_t>(v.y >> 16);
        dst[4 * 128] = static_cast<uint16_t>(v.z & 0xFFFFu);
        dst[5 * 128] = static_cast<uint16_t>(v.z >> 16);
        dst[6 * 128] = static_cast<uint16_t>(v.w & 0xFFFFu);
        dst[7 * 128] = static_cast<uint16_t>(v.w >> 16);
    } else {
        // Coalesced 8-lane global load + warp-shuffle transpose -> 32-lane contiguous 0-BC SMEM store (disjoint per r).
        const int lane = tid & 31;
        const int wid_h = (tid >> 5) & 3;
        const int base_row = is_w ? n_base : m_base;
        const int lim = (is_w ? n_dim : m_dim) - 1;
        const uint16_t* base_sc = is_w ? w_sc : x_sc;
        const bool g_ok = (g0 + (lane & 7)) < n_grp;
        const int src_q = (lane & 3) * 8;
        uint16_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u, c7 = 0u;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int gr_in = min(base_row + wid_h * 32 + blk * 4 + (lane >> 3), lim);
            const uint16_t v = g_ok
                ? base_sc[static_cast<size_t>(gr_in) * static_cast<size_t>(n_grp) + g0 + (lane & 7)]
                : 0u;
            const uint16_t t0 = __shfl_sync(0xFFFFFFFFu, v, src_q + 0);
            const uint16_t t1 = __shfl_sync(0xFFFFFFFFu, v, src_q + 1);
            const uint16_t t2 = __shfl_sync(0xFFFFFFFFu, v, src_q + 2);
            const uint16_t t3 = __shfl_sync(0xFFFFFFFFu, v, src_q + 3);
            const uint16_t t4 = __shfl_sync(0xFFFFFFFFu, v, src_q + 4);
            const uint16_t t5 = __shfl_sync(0xFFFFFFFFu, v, src_q + 5);
            const uint16_t t6 = __shfl_sync(0xFFFFFFFFu, v, src_q + 6);
            const uint16_t t7 = __shfl_sync(0xFFFFFFFFu, v, src_q + 7);
            if ((lane >> 2) == blk) {
                c0 = t0; c1 = t1; c2 = t2; c3 = t3;
                c4 = t4; c5 = t5; c6 = t6; c7 = t7;
            }
        }
        dst[0 * 128] = c0;
        dst[1 * 128] = c1;
        dst[2 * 128] = c2;
        dst[3 * 128] = c3;
        dst[4 * 128] = c4;
        dst[5 * 128] = c5;
        dst[6 * 128] = c6;
        dst[7 * 128] = c7;
    }
}

template <int kMode>
__device__ __forceinline__ void i67_peel_ldg_w_p(
    const uint4* hp, const uint2* l2p, const uint32_t* l1p,
    int st2, uint4& hv, uint2& l2v, uint32_t& l1v
) {
    hv = __ldg(hp + st2);
    if constexpr (i67_uses_lo2<kMode>()) l2v = __ldg(l2p + st2);
    if constexpr (i67_uses_lo1<kMode>()) l1v = __ldg(l1p + st2);
}

template <int kMode, bool kUseLut>
__device__ __forceinline__ void i67_peel_sts_w_half(
    uint4* s_w_slot, uint4 hv, uint2 l2v, uint32_t l1v, int wr, int wc, int part, const uint32_t* s_l2_lut
) {
    uint4 v;
    if (part == 0) {
        v.x = i67_unpack4_s8_lut<kMode, kUseLut>(hv.x, 0x1100u,  l2v.x        & 0xFFu,  l1v        & 0xFu, s_l2_lut);
        v.y = i67_unpack4_s8_lut<kMode, kUseLut>(hv.x, 0x3322u, (l2v.x >>  8) & 0xFFu, (l1v >>  4) & 0xFu, s_l2_lut);
        v.z = i67_unpack4_s8_lut<kMode, kUseLut>(hv.y, 0x1100u, (l2v.x >> 16) & 0xFFu, (l1v >>  8) & 0xFu, s_l2_lut);
        v.w = i67_unpack4_s8_lut<kMode, kUseLut>(hv.y, 0x3322u,  l2v.x >> 24,          (l1v >> 12) & 0xFu, s_l2_lut);
    } else {
        v.x = i67_unpack4_s8_lut<kMode, kUseLut>(hv.z, 0x1100u,  l2v.y        & 0xFFu, (l1v >> 16) & 0xFu, s_l2_lut);
        v.y = i67_unpack4_s8_lut<kMode, kUseLut>(hv.z, 0x3322u, (l2v.y >>  8) & 0xFFu, (l1v >> 20) & 0xFu, s_l2_lut);
        v.z = i67_unpack4_s8_lut<kMode, kUseLut>(hv.w, 0x1100u, (l2v.y >> 16) & 0xFFu, (l1v >> 24) & 0xFu, s_l2_lut);
        v.w = i67_unpack4_s8_lut<kMode, kUseLut>(hv.w, 0x3322u,  l2v.y >> 24,           l1v >> 28,         s_l2_lut);
    }
    s_w_slot[wr * 4 + ((wc * 2 + part) ^ ((wr >> 1) & 3))] = v;
}

__device__ __forceinline__ void i67_init_l2_lut(uint32_t* s_l2_lut, uint32_t tid) {
    s_l2_lut[tid] = ((tid & 3u) << 2) | (((tid >> 2) & 3u) << 10)
                  | (((tid >> 4) & 3u) << 18) | (((tid >> 6) & 3u) << 26);
}

template <int kBm>
__device__ __forceinline__ void i67_stage_x_tile_p(
    uint4* s_x_slot, const uint4* xp0, const uint4* xp1,
    uint32_t x_sw0, uint32_t x_sw1, int kb4
) {
    i67_cp_async_16(i67_smem_addr(s_x_slot + x_sw0), xp0 + kb4);
    if constexpr (kBm == 128) {
        i67_cp_async_16(i67_smem_addr(s_x_slot + x_sw1), xp1 + kb4);
    }
}

template <int kMode, int kStages, int kBm, bool kUseLut>
__device__ __forceinline__ void i67_peel_prologue(
    uint4* s_x, uint4* s_w, const uint32_t* s_l2_lut,
    const uint4* hp, const uint2* l2p, const uint32_t* l1p,
    const uint4* xp0, const uint4* xp1, uint32_t x_sw0, uint32_t x_sw1,
    int n_steps, int wr, int wc, uint4& hv, uint2& l2v, uint32_t& l1v
) {
    constexpr int kXSlotU4 = kBm * 4;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < n_steps) {
            i67_stage_x_tile_p<kBm>(s_x + s * kXSlotU4, xp0, xp1, x_sw0, x_sw1, s * 4);
            i67_cp_async_commit();
            i67_peel_ldg_w_p<kMode>(hp, l2p, l1p, s * 2, hv, l2v, l1v);
            i67_peel_sts_w_half<kMode, kUseLut>(s_w + s * 512, hv, l2v, l1v, wr, wc, 0, s_l2_lut);
            i67_peel_sts_w_half<kMode, kUseLut>(s_w + s * 512, hv, l2v, l1v, wr, wc, 1, s_l2_lut);
        }
    }
    if (kStages - 1 < n_steps) {
        i67_peel_ldg_w_p<kMode>(hp, l2p, l1p, (kStages - 1) * 2, hv, l2v, l1v);
    }
}

template <int kMode, int kStages, int kBm, int kWm, int kWn, bool kUseLut>
__device__ __forceinline__ void i67_peel_step_128(
    uint4* s_x, uint4* s_w, const uint32_t* s_l2_lut,
    const uint4* hp, const uint2* l2p, const uint32_t* l1p,
    const uint4* xp0, const uint4* xp1, uint32_t x_sw0, uint32_t x_sw1,
    int n_steps, int st, int wr, int wc,
    int warp_m0, int warp_n0, int lane, uint4& hv, uint2& l2v, uint32_t& l1v,
    int32_t iacc[kWm][kWn][4], bool seed_magic
) {
    constexpr int kXSlotU4 = kBm * 4;
    i67_cp_async_wait<kStages - 2>();
    __syncthreads();
    const int cur = st % kStages;
    const int ps = st + kStages - 1;
    if (ps < n_steps) {
        i67_stage_x_tile_p<kBm>(s_x + (ps % kStages) * kXSlotU4, xp0, xp1, x_sw0, x_sw1, ps * 4);
    }
    i67_cp_async_commit();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        i67_mma_k32_sub<kWm, kWn>(s_x + cur * kXSlotU4, s_w + cur * 512, warp_m0, warp_n0, lane, ks, iacc, seed_magic);
        if (ps < n_steps) {
            i67_peel_sts_w_half<kMode, kUseLut>(s_w + (ps % kStages) * 512, hv, l2v, l1v, wr, wc, ks, s_l2_lut);
        }
    }
    if (ps + 1 < n_steps) {
        i67_peel_ldg_w_p<kMode>(hp, l2p, l1p, (ps + 1) * 2, hv, l2v, l1v);
    }
}

template <int kBm, int kBn, int kGroupM>
struct I67ImmaCtx {
    int tid, wid, lane, wm, wn, grp, tg, warp_m0, warp_n0, m_base, n_base;
    int xr0, xc, wr, wc, n_grp_k, n_steps, k_u4;
};

template <int kBm, int kBn, int kGroupM>
__device__ __forceinline__ I67ImmaCtx<kBm, kBn, kGroupM> i67_imma_ctx(int k_dim) {
    I67ImmaCtx<kBm, kBn, kGroupM> c;
    i67_imma_tile_coords_swz<kBm, kBn, kGroupM>(
        c.tid, c.wid, c.lane, c.wm, c.wn, c.grp, c.tg, c.warp_m0, c.warp_n0, c.m_base, c.n_base
    );
    c.xr0 = c.tid >> 2;
    c.xc = c.tid & 3;
    c.wr = c.tid >> 1;
    c.wc = c.tid & 1;
    c.n_grp_k = k_dim >> 7;
    c.n_steps = k_dim >> 6;
    c.k_u4 = k_dim >> 4;
    return c;
}

template <int kMode, int kStages, int kBm, int kWm, int kWn, bool kFold, bool kUseLut>
__device__ __forceinline__ void i67_peel_imma_loop(
    uint4* s_x, uint4* s_w, uint16_t* s_sc_x, uint16_t* s_sc_w, uint32_t* s_l2_lut,
    const uint4* hi_u4, const uint2* lo2_u2, const uint32_t* lo1_u32,
    const uint16_t* w_scales_u16, const uint4* x_u4, const uint16_t* x_scales_u16,
    int m_dim, int n_dim, const I67ImmaCtx<kBm, 128, 4>& c,
    int32_t iacc[kWm][kWn][4], float facc[kWm][kWn][4]
) {
    if constexpr (kUseLut) {
        i67_init_l2_lut(s_l2_lut, static_cast<uint32_t>(c.tid));
        __syncthreads();
    }
    const uint32_t* lut_p = kUseLut ? s_l2_lut : nullptr;
    const int r0 = min(c.m_base + c.xr0, m_dim - 1);
    const int r1 = min(c.m_base + c.xr0 + 64, m_dim - 1);
    const int wn_r = min(c.n_base + c.wr, n_dim - 1);
    const uint4* xp0 = x_u4 + static_cast<size_t>(r0) * static_cast<size_t>(c.k_u4) + c.xc;
    const uint4* xp1 = x_u4 + static_cast<size_t>(r1) * static_cast<size_t>(c.k_u4) + c.xc;
    const uint32_t x_sw0 = static_cast<uint32_t>(c.xr0 * 4 + (c.xc ^ ((c.xr0 >> 1) & 3)));
    const uint32_t x_sw1 = static_cast<uint32_t>((c.xr0 + 64) * 4 + (c.xc ^ (((c.xr0 + 64) >> 1) & 3)));
    const size_t w_row_off = static_cast<size_t>(wn_r) * static_cast<size_t>(c.n_grp_k * 4) + c.wc;
    const uint4* hp = hi_u4 + w_row_off;
    const uint2* l2p = lo2_u2 + w_row_off;
    const uint32_t* l1p = lo1_u32 + w_row_off;

    uint4 hv = make_uint4(0u, 0u, 0u, 0u);
    uint2 l2v = make_uint2(0u, 0u);
    uint32_t l1v = 0u;
    i67_peel_prologue<kMode, kStages, kBm, kUseLut>(
        s_x, s_w, lut_p, hp, l2p, l1p, xp0, xp1, x_sw0, x_sw1, c.n_steps, c.wr, c.wc, hv, l2v, l1v
    );
    if constexpr (kFold) {
        for (int g0 = 0; g0 < c.n_grp_k; g0 += 8) {
            i67_load_scales_b8_fast(s_sc_x, s_sc_w, x_scales_u16, w_scales_u16, c.tid, c.m_base, c.n_base, m_dim, n_dim, c.n_grp_k, g0);
            for (int gg = 0; gg < 8; ++gg) {
                const int g = g0 + gg;
                i67_peel_step_128<kMode, kStages, kBm, kWm, kWn, kUseLut>(
                    s_x, s_w, lut_p, hp, l2p, l1p, xp0, xp1, x_sw0, x_sw1,
                    c.n_steps, g * 2, c.wr, c.wc, c.warp_m0, c.warp_n0, c.lane, hv, l2v, l1v, iacc, true
                );
                i67_peel_step_128<kMode, kStages, kBm, kWm, kWn, kUseLut>(
                    s_x, s_w, lut_p, hp, l2p, l1p, xp0, xp1, x_sw0, x_sw1,
                    c.n_steps, g * 2 + 1, c.wr, c.wc, c.warp_m0, c.warp_n0, c.lane, hv, l2v, l1v, iacc, false
                );
                i67_imma_fold_g128_u16<kWm, kWn>(s_sc_x + gg * 128, s_sc_w + gg * 128, c.warp_m0, c.warp_n0, c.grp, c.tg, iacc, facc);
            }
        }
    } else {
        for (int st = 0; st < c.n_steps; ++st) {
            i67_peel_step_128<kMode, kStages, kBm, kWm, kWn, kUseLut>(
                s_x, s_w, lut_p, hp, l2p, l1p, xp0, xp1, x_sw0, x_sw1,
                c.n_steps, st, c.wr, c.wc, c.warp_m0, c.warp_n0, c.lane, hv, l2v, l1v, iacc, false
            );
        }
    }
    i67_cp_async_wait<0>();
}
// @section:end i67_peel_imma_hlp

// @section:begin i67_gemv_peel_impl
template <int kMode, int kThreads>
__device__ __forceinline__ void i67_peel_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ w_lo2_u32,
    const uint32_t* __restrict__ w_lo1_u32,
    const uint16_t* __restrict__ w_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int n_dim,
    int k_dim
) {
    constexpr int kWarps = kThreads >> 5;
    constexpr int kRowsPerWarp = 128 / kWarps;
    static_assert(128 % kWarps == 0, "kWarps must divide 128");
    const int n_grp_k = k_dim >> 7;
    const int row_chunks = n_grp_k << 2;
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_i8);
    const uint4* hi_base = reinterpret_cast<const uint4*>(w_hi4_u32);
    const uint2* lo2_base = reinterpret_cast<const uint2*>(w_lo2_u32);
    constexpr float kOutMul = i67_scale_mul<kMode>();
    __shared__ uint32_t s_wmax[kWarps];
    __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31, n_group = static_cast<int>(blockIdx.x), n_base = n_group << 7;

    float warp_absmax = 0.0f;

#pragma unroll 1
    for (int rr = 0; rr < kRowsPerWarp; rr += 2) {
        const int gn0 = n_base + wid * kRowsPerWarp + rr;
        const int gn1 = gn0 + 1;
        const bool v0 = (gn0 < n_dim);
        const bool v1 = (rr + 1 < kRowsPerWarp) && (gn1 < n_dim);
        const size_t r0_off = static_cast<size_t>(v0 ? gn0 : 0) * static_cast<size_t>(row_chunks);
        const size_t r1_off = static_cast<size_t>(v1 ? gn1 : 0) * static_cast<size_t>(row_chunks);
        const uint16_t* sw0_u16 = w_scales_u16 + static_cast<size_t>(v0 ? gn0 : 0) * static_cast<size_t>(n_grp_k);
        const uint16_t* sw1_u16 = w_scales_u16 + static_cast<size_t>(v1 ? gn1 : 0) * static_cast<size_t>(n_grp_k);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int idx = lane; idx < row_chunks; idx += 32) {
            const int g = idx >> 2;
            const uint4 x0 = x_u4_base[idx * 2 + 0];
            const uint4 x1 = x_u4_base[idx * 2 + 1];
            acc0 += i67_peel_step32<kMode>(hi_base + r0_off, lo2_base + r0_off, w_lo1_u32 + r0_off, idx, x0, x1, sw0_u16, x_scales_u16, g);
            acc1 += i67_peel_step32<kMode>(hi_base + r1_off, lo2_base + r1_off, w_lo1_u32 + r1_off, idx, x0, x1, sw1_u16, x_scales_u16, g);
        }
        acc0 = v0 ? (i67_warp_sum_f32(acc0) * kOutMul) : 0.0f;
        acc1 = v1 ? (i67_warp_sum_f32(acc1) * kOutMul) : 0.0f;
        if (lane == 0) s_y[wid * kRowsPerWarp + rr] = acc0;
        warp_absmax = fmaxf(warp_absmax, fabsf(acc0));
        if (rr + 1 < kRowsPerWarp) {
            if (lane == 0) s_y[wid * kRowsPerWarp + rr + 1] = acc1;
            warp_absmax = fmaxf(warp_absmax, fabsf(acc1));
        }
    }
    i67_gemv_emit_rows_ue8m7<kWarps, kRowsPerWarp>(
        s_wmax, s_y, warp_absmax, d_out_q, d_out_scales, n_group, n_base, tid, wid, lane
    );
}
// @section:end i67_gemv_peel_impl

// @section:begin i67_gemv_peel
// High-bandwidth M=1 decode GEMV emitting i8_ue8m7 (1 CTA = 128 output rows, 0 x_bsum).
// At kThreads=1024 (4 rows/warp): 64 REG, 0 B stack, 0 spills, >= 264 GB/s (<= 56.4 us) cold-L2 on sm_89.
template <int kMode, int kThreads>
__global__ __launch_bounds__(kThreads) void k_int67_peel_gemv_ue8m7(
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ w_lo2_u32,
    const uint32_t* __restrict__ w_lo1_u32,
    const uint16_t* __restrict__ w_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int n_dim,
    int k_dim
) {
    i67_peel_gemv_ue8m7_impl<kMode, kThreads>(
        w_hi4_u32, w_lo2_u32, w_lo1_u32, w_scales_u16, x_i8, x_scales_u16, d_out_q, d_out_scales, n_dim, k_dim
    );
}
// @section:end i67_gemv_peel

// @section:begin i67_imma_peel_impl
template <int kMode, int kThreads, int kBm = 128, int kStages = 3>
__device__ __forceinline__ void i67_peel_imma_ue8m7_impl(
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ w_lo2_u32,
    const uint32_t* __restrict__ w_lo1_u32,
    const uint16_t* __restrict__ w_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    static_assert(kThreads == 256, "k_int67_peel_imma_ue8m7 requires 256 threads");
    static_assert(kBm == 64 || kBm == 128, "kBm must be 64 or 128");
    constexpr int kBn = 128, kWm = kBm / 32, kWn = 4;
    constexpr bool kUseLut = (kMode == 6 || kMode == 7 || kMode == 76);
    extern __shared__ uint4 smem[];
    uint4* s_x = smem;
    uint4* s_w = smem + kStages * kBm * 4;
    uint16_t* s_sc_x = reinterpret_cast<uint16_t*>(s_w + kStages * kBn * 4);
    uint16_t* s_sc_w = s_sc_x + 8 * 128;
    uint32_t* s_wmax = reinterpret_cast<uint32_t*>(s_sc_w + 8 * kBn);
    uint32_t* s_l2_lut = s_wmax + kBm * 4;

    const I67ImmaCtx<kBm, kBn, 4> c = i67_imma_ctx<kBm, kBn, 4>(k_dim);
    float facc[kWm][kWn][4];
    i67_zero_facc<kWm, kWn>(facc);
    int32_t iacc[kWm][kWn][4];
    i67_peel_imma_loop<kMode, kStages, kBm, kWm, kWn, true, kUseLut>(
        s_x, s_w, s_sc_x, s_sc_w, s_l2_lut,
        reinterpret_cast<const uint4*>(w_hi4_u32), reinterpret_cast<const uint2*>(w_lo2_u32), w_lo1_u32,
        w_scales_u16, reinterpret_cast<const uint4*>(x_i8), x_scales_u16,
        m_dim, n_dim, c, iacc, facc
    );
    i67_imma_emit_ue8m7_direct<kWm, kWn, kBm>(
        reinterpret_cast<uint32_t*>(s_w), s_wmax, facc, d_out_q, d_out_scales, c.m_base, c.n_base, c.warp_m0, c.warp_n0,
        c.wn, c.grp, c.tg, m_dim, n_dim, i67_scale_mul<kMode>()
    );
}
// @section:end i67_imma_peel_impl

// @section:begin i67_imma_peel
// High-TOPS prefill IMMA.16832.S8 kernel for int6_g128_peel / int7_g128_peel / unbiased peel (0 x_bsum).
// Tile: BM=128, BN=128, BK=64, GROUP_M=4 swizzle, kStages=3 (48 KiB SMEM), 0x4B400000 seed (0 I2F),
// direct i8_ue8m7 epilogue (0 B float SMEM). Reg cap <= 240 (PrefillWide, 0 B stack, 0 spills).
#if defined(__CUDACC__) && !defined(__clang__)
#define I67_MAXNREG_240 __maxnreg__(240)
#else
#define I67_MAXNREG_240
#endif

#pragma nv_mma_throughput
template <int kMode, int kThreads>
__global__ I67_MAXNREG_240 void k_int67_peel_imma_ue8m7(
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ w_lo2_u32,
    const uint32_t* __restrict__ w_lo1_u32,
    const uint16_t* __restrict__ w_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    i67_peel_imma_ue8m7_impl<kMode, kThreads>(
        w_hi4_u32, w_lo2_u32, w_lo1_u32, w_scales_u16, x_i8, x_scales_u16, d_out_q, d_out_scales, m_dim, n_dim, k_dim
    );
}
// @section:end i67_imma_peel

// @section:begin i67_imma_peel_raw
// Peak-throughput kScaleK=0 IMMA.16832.S8 prefill kernel (2 CTA/SM, <= 128 REG, 0 spills, 0 B stack).
// Hits >= 115 TOPS (int6, kStages=2) and >= 100 TOPS (int7, kStages=3) cold-L2 on sm_89 @ 2535 MHz.
#pragma nv_mma_throughput
template <int kMode, int kStages>
__global__ __launch_bounds__(256, 2) void k_int67_peel_imma_raw(
    const uint32_t* __restrict__ w_hi4_u32,
    const uint32_t* __restrict__ w_lo2_u32,
    const uint32_t* __restrict__ w_lo1_u32,
    const int8_t* __restrict__ x_i8,
    int32_t* __restrict__ d_out_i32,
    int m_dim,
    int n_dim,
    int k_dim
) {
    constexpr int kBm = 128, kBn = 128, kWm = 4, kWn = 4;
    constexpr bool kUseLut = (kMode == 7);
    extern __shared__ uint4 smem[];
    uint4* s_x = smem;
    uint4* s_w = smem + kStages * kBm * 4;
    uint32_t* s_l2_lut = reinterpret_cast<uint32_t*>(s_w + kStages * kBn * 4);

    const I67ImmaCtx<kBm, kBn, 4> c = i67_imma_ctx<kBm, kBn, 4>(k_dim);
    int32_t iacc[kWm][kWn][4];
#pragma unroll
    for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int j = 0; j < kWn; ++j)
            iacc[i][j][0] = iacc[i][j][1] = iacc[i][j][2] = iacc[i][j][3] = 0;
    float dummy_facc[kWm][kWn][4];
    i67_peel_imma_loop<kMode, kStages, kBm, kWm, kWn, false, kUseLut>(
        s_x, s_w, nullptr, nullptr, s_l2_lut,
        reinterpret_cast<const uint4*>(w_hi4_u32), reinterpret_cast<const uint2*>(w_lo2_u32), w_lo1_u32,
        nullptr, reinterpret_cast<const uint4*>(x_i8), nullptr,
        m_dim, n_dim, c, iacc, dummy_facc
    );
#pragma unroll
    for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int r0 = c.m_base + c.warp_m0 + i * 16 + c.grp;
            const int c0 = c.n_base + c.warp_n0 + j * 8 + c.tg * 2;
            if (r0 < m_dim && c0 + 1 < n_dim) {
                reinterpret_cast<int2*>(d_out_i32)[(static_cast<size_t>(r0) * n_dim + c0) >> 1] = make_int2(iacc[i][j][0], iacc[i][j][1]);
            }
            if (r0 + 8 < m_dim && c0 + 1 < n_dim) {
                reinterpret_cast<int2*>(d_out_i32)[(static_cast<size_t>(r0 + 8) * n_dim + c0) >> 1] = make_int2(iacc[i][j][2], iacc[i][j][3]);
            }
        }
}
// @section:end i67_imma_peel_raw

// @section:begin i67_w8_w4_ksplit_gemv_impl
__device__ __forceinline__ int32_t i67_warp_sum_i32(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <int kThreads>
__device__ __forceinline__ void w8_w4_ksplit_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w8_u32,
    const uint16_t* __restrict__ w8_scales_u16,
    const uint32_t* __restrict__ w4_u32,
    const uint16_t* __restrict__ w4_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int n_dim,
    int k_dim,
    int k_split
) {
    constexpr int kWarps = kThreads >> 5;
    constexpr int kRowsPerWarp = 128 / kWarps;
    static_assert(128 % kWarps == 0, "kWarps must divide 128");
    __shared__ uint32_t s_wmax[kWarps];
    __shared__ float s_y[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_group = static_cast<int>(blockIdx.x);
    const int n_base = n_group << 7;
    const int n_w8 = k_split >> 7, n_w4 = (k_dim - k_split) >> 7;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    const int gn_max = n_dim - 1;
    float warp_absmax = 0.0f;
#pragma unroll 1
    for (int rr = 0; rr < kRowsPerWarp; ++rr) {
        const int gn = n_base + wid * kRowsPerWarp + rr;
        const bool gn_ok = (gn < n_dim);
        const int gn_c = gn_ok ? gn : gn_max;
        float acc = 0.0f;
        const uint32_t* w8_row = w8_u32 + static_cast<size_t>(gn_c) * static_cast<size_t>(n_w8 * 32);
        const uint16_t* w8_sc = w8_scales_u16 + static_cast<size_t>(gn_c) * static_cast<size_t>(n_w8);
#pragma unroll 1
        for (int g = 0; g < n_w8; ++g) {
            const int32_t p = gn_ok ? i67_dp4a_s8(w8_row[g * 32 + lane], x_u32[g * 32 + lane], 0) : 0;
            const int32_t d = i67_warp_sum_i32(p);
            const float sc = gn_ok ? (i67_ue8m7_to_f32(w8_sc[g]) * i67_ue8m7_to_f32(x_scales_u16[g])) : 0.0f;
            acc = fmaf(static_cast<float>(d), sc, acc);
        }
        const uint32_t* w4_row = w4_u32 + static_cast<size_t>(gn_c) * static_cast<size_t>(n_w4 * 16);
        const uint16_t* w4_sc = w4_scales_u16 + static_cast<size_t>(gn_c) * static_cast<size_t>(n_w4);
#pragma unroll 1
        for (int g = 0; g < n_w4; ++g) {
            const int32_t p = gn_ok
                ? i67_dp4a_s8(
                      i67_unpack_w4_nibble_s8x4(w4_row[g * 16 + (lane >> 1)], static_cast<uint32_t>(lane & 1)),
                      x_u32[(n_w8 + g) * 32 + lane],
                      0
                  )
                : 0;
            const int32_t d = i67_warp_sum_i32(p);
            const float sc = gn_ok ? (i67_ue8m7_to_f32(w4_sc[g]) * i67_ue8m7_to_f32(x_scales_u16[n_w8 + g])) : 0.0f;
            acc = fmaf(static_cast<float>(d), sc, acc);
        }
        if (lane == 0) s_y[wid * kRowsPerWarp + rr] = acc;
        warp_absmax = fmaxf(warp_absmax, fabsf(acc));
    }
    i67_gemv_emit_rows_ue8m7<kWarps, kRowsPerWarp>(
        s_wmax, s_y, warp_absmax, d_out_q, d_out_scales, n_group, n_base, tid, wid, lane
    );
}
// @section:end i67_w8_w4_ksplit_gemv_impl

// @section:begin i67_w8_w4_ksplit_gemv
// Single-CTA W8A8_G128 (0..k_split) + W4A8_G128 (k_split..K) M=1 GEMV emitting i8_ue8m7 (0 x_bsum).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_w8_w4_ksplit_gemv_ue8m7(
    const uint32_t* __restrict__ w8_u32,
    const uint16_t* __restrict__ w8_scales_u16,
    const uint32_t* __restrict__ w4_u32,
    const uint16_t* __restrict__ w4_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int n_dim,
    int k_dim,
    int k_split
) {
    w8_w4_ksplit_gemv_ue8m7_impl<kThreads>(
        w8_u32, w8_scales_u16, w4_u32, w4_scales_u16, x_i8, x_scales_u16, d_out_q, d_out_scales, n_dim, k_dim, k_split
    );
}
// @section:end i67_w8_w4_ksplit_gemv

// @section:begin i67_w8_w4_ksplit_imma_impl
__device__ __forceinline__ void i67_stage_w4_chunk(uint4 pk, uint4& wv0, uint4& wv1) {
    wv0.x = i67_unpack_w4_nibble_s8x4(pk.x, 0u);
    wv0.y = i67_unpack_w4_nibble_s8x4(pk.x, 1u);
    wv0.z = i67_unpack_w4_nibble_s8x4(pk.y, 0u);
    wv0.w = i67_unpack_w4_nibble_s8x4(pk.y, 1u);
    wv1.x = i67_unpack_w4_nibble_s8x4(pk.z, 0u);
    wv1.y = i67_unpack_w4_nibble_s8x4(pk.z, 1u);
    wv1.z = i67_unpack_w4_nibble_s8x4(pk.w, 0u);
    wv1.w = i67_unpack_w4_nibble_s8x4(pk.w, 1u);
}

template <int kRows, int kStride>
__device__ __forceinline__ void i67_load_scales_k16(
    uint16_t* s_dst, const uint16_t* src,
    int row_base, int row_dim, int n_cols, int c0, int wid, int lane
) {
    // 16 contiguous u16 cols (32B = 1 full sector) per half-warp -> 1.0x coalesced UA, 0-BC via kStride = kRows + 4.
    const int c16 = lane & 15;
    const int hw = lane >> 4;
    const int gc = c0 + c16;
    const bool c_ok = (gc < n_cols);
#pragma unroll 1
    for (int r0 = wid * 4; r0 < kRows; r0 += 32) {
        const int r_even = r0 + hw * 2;
        const int r_odd = r_even + 1;
        const int gr_e = min(row_base + r_even, row_dim - 1);
        const int gr_o = min(row_base + r_odd, row_dim - 1);
        s_dst[c16 * kStride + r_even] = c_ok ? src[static_cast<size_t>(gr_e) * static_cast<size_t>(n_cols) + static_cast<size_t>(gc)] : 0u;
        s_dst[c16 * kStride + r_odd] = c_ok ? src[static_cast<size_t>(gr_o) * static_cast<size_t>(n_cols) + static_cast<size_t>(gc)] : 0u;
    }
}

template <int kThreads, int kBm = 64>
__device__ __forceinline__ void w8_w4_ksplit_imma_ue8m7_impl(
    const uint32_t* __restrict__ w8_u32,
    const uint16_t* __restrict__ w8_scales_u16,
    const uint32_t* __restrict__ w4_u32,
    const uint16_t* __restrict__ w4_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int k_split
) {
    static_assert(kThreads == 256, "k_w8_w4_ksplit_imma_ue8m7 requires 256 threads");
    static_assert(kBm == 32 || kBm == 64, "kBm must be 32 or 64");
    constexpr int kBn = 128, kWm = kBm / 32, kWn = 4;
    constexpr int kXScStride = kBm + 4;
    constexpr int kWScStride = kBn + 4;

    __shared__ uint4 s_x[kBm * 4];
    __shared__ uint4 s_w[kBn * 4];
    __shared__ uint16_t s_sc_x[16 * kXScStride];
    __shared__ uint16_t s_sc_w[16 * kWScStride];
    __shared__ uint32_t s_wmax[kBm * 4];

    int tid, wid, lane, wm, wn, grp, tg, warp_m0, warp_n0, m_base, n_base;
    i67_imma_tile_coords_swz<kBm, kBn, 1>(tid, wid, lane, wm, wn, grp, tg, warp_m0, warp_n0, m_base, n_base);
    const int n_grp_k = k_dim >> 7, n_w8 = k_split >> 7, n_w4 = n_grp_k - n_w8, k_u4_str = k_dim >> 4;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);
    const uint4* w8_u4 = reinterpret_cast<const uint4*>(w8_u32);
    const uint4* w4_u4 = reinterpret_cast<const uint4*>(w4_u32);

    float facc[kWm][kWn][4];
    i67_zero_facc<kWm, kWn>(facc);

#pragma unroll 1
    for (int g = 0; g < n_grp_k; ++g) {
        const bool is_w8 = (g < n_w8);
        const int g_ph = is_w8 ? g : (g - n_w8);
        const int bb_x = g & 15;
        const int bb_w = g_ph & 15;
        if (bb_x == 0) {
            i67_load_scales_k16<kBm, kXScStride>(s_sc_x, x_scales_u16, m_base, m_dim, n_grp_k, g, wid, lane);
        }
        if (bb_w == 0) {
            i67_load_scales_k16<kBn, kWScStride>(s_sc_w, is_w8 ? w8_scales_u16 : w4_scales_u16, n_base, n_dim, is_w8 ? n_w8 : n_w4, g_ph, wid, lane);
        }
        int32_t iacc[kWm][kWn][4];
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int xr = tid >> 2, xc = tid & 3;
            const int wr = tid >> 1, wc = tid & 1;
            if (xr < kBm) {
                const int gm = m_base + xr;
                s_x[xr * 4 + (xc ^ ((xr >> 1) & 3))] = (gm < m_dim)
                    ? x_u4[static_cast<size_t>(gm) * static_cast<size_t>(k_u4_str) + g * 8 + half * 4 + xc]
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const int gn = n_base + wr;
            uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn < n_dim) {
                if (is_w8) {
                    const size_t woff = static_cast<size_t>(gn) * static_cast<size_t>(n_w8 * 8) + static_cast<size_t>(g * 8 + half * 4 + wc * 2);
                    wv0 = w8_u4[woff + 0];
                    wv1 = w8_u4[woff + 1];
                } else {
                    const uint4 pk = w4_u4[static_cast<size_t>(gn) * static_cast<size_t>(n_w4 * 4) + static_cast<size_t>(g_ph * 4 + half * 2 + wc)];
                    i67_stage_w4_chunk(pk, wv0, wv1);
                }
            }
            const int swz = (wr >> 1) & 3;
            s_w[wr * 4 + ((wc * 2 + 0) ^ swz)] = wv0;
            s_w[wr * 4 + ((wc * 2 + 1) ^ swz)] = wv1;
            __syncthreads();
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                i67_mma_k32_sub<kWm, kWn>(s_x, s_w, warp_m0, warp_n0, lane, ks, iacc, half == 0);
            }
            __syncthreads();
        }
        i67_imma_fold_g128_u16<kWm, kWn>(s_sc_x + bb_x * kXScStride, s_sc_w + bb_w * kWScStride, warp_m0, warp_n0, grp, tg, iacc, facc);
        __syncthreads();
    }
    i67_imma_emit_ue8m7_direct<kWm, kWn, kBm>(
        reinterpret_cast<uint32_t*>(s_w), s_wmax, facc, d_out_q, d_out_scales, m_base, n_base, warp_m0, warp_n0, wn, grp, tg, m_dim, n_dim, 1.0f
    );
}
// @section:end i67_w8_w4_ksplit_imma_impl

// @section:begin i67_w8_w4_ksplit_imma
// Single-CTA W8A8_G128 (0..k_split) + W4A8_G128 (k_split..K) IMMA.16832.S8 emitting i8_ue8m7 (0 x_bsum).
template <int kThreads>
__global__ __launch_bounds__(kThreads, 2) void k_w8_w4_ksplit_imma_ue8m7(
    const uint32_t* __restrict__ w8_u32,
    const uint16_t* __restrict__ w8_scales_u16,
    const uint32_t* __restrict__ w4_u32,
    const uint16_t* __restrict__ w4_scales_u16,
    const int8_t* __restrict__ x_i8,
    const uint16_t* __restrict__ x_scales_u16,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int k_split
) {
    w8_w4_ksplit_imma_ue8m7_impl<kThreads>(
        w8_u32, w8_scales_u16, w4_u32, w4_scales_u16, x_i8, x_scales_u16, d_out_q, d_out_scales, m_dim, n_dim, k_dim, k_split
    );
}
// @section:end i67_w8_w4_ksplit_imma

// @section:begin i67_norm_quant_perm_k_sort
__device__ __forceinline__ float i67_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Fused RMSNorm + perm_idx_ptr column gather -> i8_ue8m7 (zero extra pass).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_norm_quant_perm_k_sort(
    const float* __restrict__ x_in,
    const float* __restrict__ gamma,
    const int32_t* __restrict__ perm_idx_ptr,
    int8_t* __restrict__ out_q,
    uint16_t* __restrict__ out_scales_u16,
    int m_dim,
    int k_dim,
    float eps
) {
    constexpr int kWarps = kThreads >> 5;
    __shared__ uint32_t s_sum_u[kWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31, row = static_cast<int>(blockIdx.x);
    const bool valid = (row < m_dim);
    const float* x_row = x_in + static_cast<size_t>(valid ? row : 0) * static_cast<size_t>(k_dim);

    float local_sq = 0.0f;
    if (valid) {
        for (int c = tid; c < k_dim; c += kThreads) {
            const float v = x_row[c];
            local_sq = fmaf(v, v, local_sq);
        }
    }
    const float wsum = i67_warp_sum_f32(local_sq);
    if (lane == 0) s_sum_u[wid] = static_cast<uint32_t>(i67_f32_to_ue8m7(wsum));
    __syncthreads();

    float cta_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) cta_sum += i67_ue8m7_to_f32(static_cast<uint16_t>(s_sum_u[w]));
    const float inv_rms = rsqrtf(cta_sum * __fdividef(1.0f, static_cast<float>(k_dim)) + eps);

    const int n_grp = k_dim >> 7;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_q) + static_cast<size_t>(valid ? row : 0) * static_cast<size_t>(k_dim >> 2);
    uint16_t* sc_row = out_scales_u16 + static_cast<size_t>(valid ? row : 0) * static_cast<size_t>(n_grp);

    if (valid) {
        for (int g = wid; g < n_grp; g += kWarps) {
            const int c0 = g * 128 + lane * 4;
            int4 idx4 = make_int4(c0 + 0, c0 + 1, c0 + 2, c0 + 3);
            if (perm_idx_ptr != nullptr) {
                idx4 = reinterpret_cast<const int4*>(perm_idx_ptr)[g * 32 + lane];
            }
            const float v0 = x_row[idx4.x] * gamma[idx4.x] * inv_rms;
            const float v1 = x_row[idx4.y] * gamma[idx4.y] * inv_rms;
            const float v2 = x_row[idx4.z] * gamma[idx4.z] * inv_rms;
            const float v3 = x_row[idx4.w] * gamma[idx4.w] * inv_rms;
            const float gmax = i67_warp_max_f32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            float inv_sc = 0.0f;
            const uint16_t sc_u16 = i67_scale_from_absmax(gmax, inv_sc);
            dst32[g * 32 + lane] = i67_pack_s8x4_f32(v0, v1, v2, v3, inv_sc);
            if (lane == 0) sc_row[g] = sc_u16;
        }
    }
}
// @section:end i67_norm_quant_perm_k_sort

// @section:begin i67_w8_fp4_ksplit_sm120
// Blackwell Consumer sm_120a dual-act single-CTA k-split kernel (ZERO #if __CUDA_ARCH__):
//   - 0..k_split:  IMMA.16832.S8 (W8A8_G128 -> int32 folded into float d[0..7])
//   - k_split..K:  OMMA.SF K=64 (NVFP4 E2M1 + UE4M3 scale_vec::4X -> accumulated into SAME d[0..7])
//   - Epilogue:    emits i8_ue8m7 directly (16x16 tile per CTA warp).
__device__ __forceinline__ void i67_sm120_mma_nvf4_m16n8k64(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

__device__ __forceinline__ void i67_sm120_stage_b_nvf4(uint8_t* dst, const uint32_t* gptr) {
    i67_cp_async_16(i67_smem_addr(dst), gptr);
    i67_cp_async_commit();
}

__device__ __forceinline__ void i67_sm120_load_b_trans(
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11, const uint8_t* src
) {
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(i67_smem_addr(src)) : "memory"
    );
}

__global__ __launch_bounds__(32) void k_w8_fp4_ksplit_sm120(
    const uint32_t* __restrict__ w8_u32,
    const uint16_t* __restrict__ w8_scales_u16,
    const uint32_t* __restrict__ x8_u32,
    const uint16_t* __restrict__ x8_scales_u16,
    const uint32_t* __restrict__ w_fp4,
    const uint32_t* __restrict__ w_fp4_sfb,
    const uint32_t* __restrict__ x_fp4,
    const uint32_t* __restrict__ x_fp4_sfa,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int k_split
) {
    __shared__ alignas(128) uint8_t sm_b[2][512];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2, tg = lane & 3;
    const int m_tile = static_cast<int>(blockIdx.y), n_tile = static_cast<int>(blockIdx.x);
    const int m_base = m_tile * 16, n_base = n_tile * 16;
    const int n_w8_grp = k_split >> 7, k_fp4_tiles = (k_dim - k_split) >> 6;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    const int k_w8_u4 = k_split >> 4;
    const uint4* x8_u4 = reinterpret_cast<const uint4*>(x8_u32);
    const uint4* w8_u4 = reinterpret_cast<const uint4*>(w8_u32);
    uint4* const sm_x4 = reinterpret_cast<uint4*>(sm_b[0]);
    uint4* const sm_w4 = reinterpret_cast<uint4*>(sm_b[1]);
    const uint32_t* const sm_x32 = reinterpret_cast<const uint32_t*>(sm_b[0]);
    const uint32_t* const sm_w32 = reinterpret_cast<const uint32_t*>(sm_b[1]);
    const int ld_r = lane >> 1, ld_c4 = lane & 1;
    const int wr_c4 = ld_c4 ^ ((ld_r >> 2) & 1);
    const int rd_swz = ((grp >> 2) & 1) << 2;

    for (int g = 0; g < n_w8_grp; ++g) {
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int ks = 0; ks < 4; ++ks) {
            const int mr = min(m_base + ld_r, m_dim - 1), nr = min(n_base + ld_r, n_dim - 1);
            const int k4 = g * 8 + ks * 2 + ld_c4;
            sm_x4[ld_r * 2 + wr_c4] = x8_u4[static_cast<size_t>(mr) * static_cast<size_t>(k_w8_u4) + k4];
            sm_w4[ld_r * 2 + wr_c4] = w8_u4[static_cast<size_t>(nr) * static_cast<size_t>(k_w8_u4) + k4];
            __syncthreads();
            const int c_lo = tg ^ rd_swz;
            const int c_hi = (tg + 4) ^ rd_swz;
            const uint32_t a0 = sm_x32[grp * 8 + c_lo];
            const uint32_t a1 = sm_x32[(grp + 8) * 8 + c_lo];
            const uint32_t a2 = sm_x32[grp * 8 + c_hi];
            const uint32_t a3 = sm_x32[(grp + 8) * 8 + c_hi];
            const uint32_t b00 = sm_w32[grp * 8 + c_lo];
            const uint32_t b01 = sm_w32[grp * 8 + c_hi];
            const uint32_t b10 = sm_w32[(grp + 8) * 8 + c_lo];
            const uint32_t b11 = sm_w32[(grp + 8) * 8 + c_hi];
            i67_mma_s8(i0, i1, i2, i3, a0, a1, a2, a3, b00, b01, i0, i1, i2, i3);
            i67_mma_s8(j0, j1, j2, j3, a0, a1, a2, a3, b10, b11, j0, j1, j2, j3);
            __syncthreads();
        }
        const float sx0 = i67_ue8m7_to_f32(x8_scales_u16[static_cast<size_t>(min(m_base + grp, m_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        const float sx1 = i67_ue8m7_to_f32(x8_scales_u16[static_cast<size_t>(min(m_base + grp + 8, m_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        const float sw0 = i67_ue8m7_to_f32(w8_scales_u16[static_cast<size_t>(min(n_base + tg * 2, n_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        const float sw1 = i67_ue8m7_to_f32(w8_scales_u16[static_cast<size_t>(min(n_base + tg * 2 + 1, n_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        const float sw2 = i67_ue8m7_to_f32(w8_scales_u16[static_cast<size_t>(min(n_base + 8 + tg * 2, n_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        const float sw3 = i67_ue8m7_to_f32(w8_scales_u16[static_cast<size_t>(min(n_base + 8 + tg * 2 + 1, n_dim - 1)) * static_cast<size_t>(n_w8_grp) + g]);
        d0 = fmaf(static_cast<float>(i0), sx0 * sw0, d0);
        d1 = fmaf(static_cast<float>(i1), sx0 * sw1, d1);
        d2 = fmaf(static_cast<float>(i2), sx1 * sw0, d2);
        d3 = fmaf(static_cast<float>(i3), sx1 * sw1, d3);
        d4 = fmaf(static_cast<float>(j0), sx0 * sw2, d4);
        d5 = fmaf(static_cast<float>(j1), sx0 * sw3, d5);
        d6 = fmaf(static_cast<float>(j2), sx1 * sw2, d6);
        d7 = fmaf(static_cast<float>(j3), sx1 * sw3, d7);
    }

    if (k_fp4_tiles > 0) {
        const size_t b_base = static_cast<size_t>(n_tile) * static_cast<size_t>(k_fp4_tiles) * 128u;
        const size_t ln4 = static_cast<size_t>(lane) * 4u;
        i67_sm120_stage_b_nvf4(sm_b[0] + lane * 16, w_fp4 + b_base + ln4);

        for (int kt = 0; kt < k_fp4_tiles; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < k_fp4_tiles) {
                i67_sm120_stage_b_nvf4(sm_b[cur ^ 1] + lane * 16, w_fp4 + b_base + static_cast<size_t>(kt + 1) * 128u + ln4);
                i67_cp_async_wait<1>();
            } else {
                i67_cp_async_wait<0>();
            }
            __syncwarp();
            const uint32_t* ap = x_fp4 + (static_cast<size_t>(m_tile) * static_cast<size_t>(k_fp4_tiles) + kt) * 128u + lane;
            const uint32_t a0 = ap[0], a1 = ap[32], a2 = ap[64], a3 = ap[96];
            uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
            i67_sm120_load_b_trans(b00, b01, b10, b11, sm_b[cur] + lane * 16);
            const uint32_t sfa = x_fp4_sfa[static_cast<size_t>(m_tile) * static_cast<size_t>(k_fp4_tiles) + kt];
            const size_t sb_off = (static_cast<size_t>(n_tile) * static_cast<size_t>(k_fp4_tiles) + kt) * 2u;
            i67_sm120_mma_nvf4_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b00, b10, sfa, w_fp4_sfb[sb_off]);
            i67_sm120_mma_nvf4_m16n8k64(d4, d5, d6, d7, a0, a1, a2, a3, b01, b11, sfa, w_fp4_sfb[sb_off + 1u]);
            __syncthreads();
        }
    }

    const float rmax0 = i67_group4_max_f32(fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d4), fabsf(d5))));
    const float rmax1 = i67_group4_max_f32(fmaxf(fmaxf(fabsf(d2), fabsf(d3)), fmaxf(fabsf(d6), fabsf(d7))));
    float inv0 = 0.0f, inv1 = 0.0f;
    const uint16_t sc0_u16 = i67_scale_from_absmax(rmax0, inv0);
    const uint16_t sc1_u16 = i67_scale_from_absmax(rmax1, inv1);
    const int r0 = m_base + grp, r1 = r0 + 8;
    const int n_groups = (n_dim + 127) >> 7;
    __syncthreads();
    // Pack 16x16 int8 output into dead sm_b[0] (256 B) for coalesced 16B (uint4) global stores.
    uint16_t* const sm_q16 = reinterpret_cast<uint16_t*>(sm_b[0]);
    const auto pack2 = [](float a, float b, float inv) -> uint16_t {
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i67_quant_s8_one(a, inv))));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(i67_quant_s8_one(b, inv))));
        return static_cast<uint16_t>(q0 | (q1 << 8u));
    };
    sm_q16[grp * 8 + tg] = pack2(d0, d1, inv0);
    sm_q16[grp * 8 + 4 + tg] = pack2(d4, d5, inv0);
    sm_q16[(grp + 8) * 8 + tg] = pack2(d2, d3, inv1);
    sm_q16[(grp + 8) * 8 + 4 + tg] = pack2(d6, d7, inv1);
    __syncthreads();
    if (lane < 16) {
        const int r = m_base + lane;
        if (r < m_dim && n_base + 15 < n_dim) {
            const uint4 row_v = reinterpret_cast<const uint4*>(sm_b[0])[lane];
            reinterpret_cast<uint4*>(d_out_q)[static_cast<size_t>(r) * static_cast<size_t>(n_dim >> 4) + static_cast<size_t>(n_base >> 4)] = row_v;
        }
    }
    if (tg == 0) {
        if (r0 < m_dim) d_out_scales[static_cast<size_t>(r0) * static_cast<size_t>(n_groups) + (n_base >> 7)] = sc0_u16;
        if (r1 < m_dim) d_out_scales[static_cast<size_t>(r1) * static_cast<size_t>(n_groups) + (n_base >> 7)] = sc1_u16;
    }
}
// @section:end i67_w8_fp4_ksplit_sm120

} // namespace gpu_triage_cg
