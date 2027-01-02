#pragma once
// Canonical 2-CTA/SM IMMA.16864.S4.S4 (sm_80..sm_89) universal GEMM constructor skeleton.
// Covers 5 silicon-proven S4.S4 regimes:
//   - w4a4        : Direct INT4 x INT4 (349T peak / ~264T sm_89, 0-BC 64B XOR swizzle, ldmatrix.x4)
//   - w2a4        : Signed 2-bit {-2,-1,0,+1} -> s4 1-IMAD zero-borrow unpack (0 LUT, 0 SHFL)
//   - w158a4      : Ternary {-1,0,+1} 1-IMAD unpack + per-128 uint8 integer scale fold (0 I2F in K-loop)
//   - w158a8_dual : Exact dual-limb W1.58 x A8 (x = 16*hi4 + lo4 for x in [-128,+119]) on 2x IMMA.16864.S4
//   - w4a4_keeper : Hybrid Atom KEEPER=128 ((K-128) in IMMA.16864.S4 + 128 outlier cols in IMMA.16832.S8, shared SMEM)
// Reuses SwapEpiPlain / SwapEpiStaged (fp32 / i16_ue8m7 / i8_ue8m7 + optional fwht128_out) and adds S4EpiSiluI8out.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin s4_silu_pack_helper
__device__ __forceinline__ void s4_silu_pack_warp(
    float g0, float g1, float g2, float g3, float mix_scale,
    uint32_t* out_q, size_t q_off, uint16_t* d_out_scales, size_t sc_off, bool write_ok, int lane
) {
    const float u0 = __shfl_xor_sync(0xFFFFFFFFu, g0, 16);
    const float u1 = __shfl_xor_sync(0xFFFFFFFFu, g1, 16);
    const float u2 = __shfl_xor_sync(0xFFFFFFFFu, g2, 16);
    const float u3 = __shfl_xor_sync(0xFFFFFFFFu, g3, 16);
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (lane < 16) {
        y0 = fast_silu_f32(g0) * u0 * mix_scale;
        y1 = fast_silu_f32(g1) * u1 * mix_scale;
        y2 = fast_silu_f32(g2) * u2 * mix_scale;
        y3 = fast_silu_f32(g3) * u3 * mix_scale;
    }
    const uint32_t lmax_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, y0), y1), y2), y3);
    const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
    const uint16_t sc_u16 = f32_to_ue8m7(gmax * __fdividef(1.0f, 127.0f));
    const float inv_sc = (sc_u16 != 0u) ? __fdividef(1.0f, ue8m7_to_f32(sc_u16)) : 0.0f;
    if (write_ok) {
        if (lane < 16) {
            out_q[q_off] = quant_f32x4_to_s8x4(y0, y1, y2, y3, inv_sc);
        }
        if (lane == 0 && d_out_scales) {
            d_out_scales[sc_off] = sc_u16;
        }
    }
}
// @section:end s4_silu_pack_helper

// @section:begin s4_epi_silu_i8out
struct S4RowSiluI8 {
    __device__ __forceinline__ static void emit(
        float4 fv, const void* /*res_in*/, const uint16_t* /*res_scales*/, void* d_c, uint16_t* d_c_scales,
        float mix_scale, int gm, int n_base, int lane, int m_dim, int n_dim
    ) {
        const int half_n = n_dim >> 1;
        const bool write_ok = (gm < m_dim) && ((n_base >> 1) + 63 < half_n);
        const size_t q_off = static_cast<size_t>(gm) * (half_n >> 2) + (n_base >> 3) + lane;
        const size_t sc_off = static_cast<size_t>(gm) * (half_n >> 6) + (n_base >> 7);
        s4_silu_pack_warp(fv.x, fv.y, fv.z, fv.w, mix_scale, reinterpret_cast<uint32_t*>(d_c), q_off, d_c_scales, sc_off, write_ok, lane);
    }
};
using S4EpiSiluI8out = SwapEpiStagedRunner<S4RowSiluI8, false>;
// @section:end s4_epi_silu_i8out

// @section:begin s4_w_base
struct S4FragA {
    uint32_t a0, a1, a2, a3;
};

struct S4IntScalePair {
    int32_t q0;
    int32_t q1;
};

struct S4KeeperIo {
    const uint4* __restrict__ x_keep_u4;
    const uint4* __restrict__ w_keep_u4;
    const float* __restrict__ scale_a;
    const uint16_t* __restrict__ scale_b_f16;
    const float* __restrict__ scale_a_keep;
    const uint16_t* __restrict__ scale_b_keep_f16;
    const void* __restrict__ res_in;
    const uint16_t* __restrict__ res_scales_in;
    void* __restrict__ d_c;
    uint16_t* __restrict__ d_c_scales;
    float mix_scale;
};

template <typename Policy, typename EpiWriter, int kNSub, bool kSplitK, typename ValFn>
__device__ __forceinline__ void s4_keeper_dispatch_epi(
    float* s_epi, ValFn&& eval_fn, const float* scale_a, const uint16_t* scale_b_f16,
    const void* res_in, const uint16_t* res_scales_in, void* d_c, uint16_t* d_c_scales, float mix_scale,
    int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int eff_m, int n_dim, int split_idx, int m_stride
) {
    if constexpr (kSplitK) {
        EpiWriter::template write<Policy, kNSub>(
            s_epi, eval_fn, scale_a, scale_b_f16, nullptr, nullptr, res_in, res_scales_in, d_c, d_c_scales, mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, split_idx, m_stride
        );
    } else {
        (void)split_idx; (void)m_stride;
        EpiWriter::template write<Policy, kNSub>(
            s_epi, eval_fn, scale_a, scale_b_f16, nullptr, nullptr, res_in, res_scales_in, d_c, d_c_scales, mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim
        );
    }
}

struct S4WDefaults {
    static constexpr int kAuxWords = 0;
    static constexpr int kXRowU4 = 4;
    static constexpr bool kKeeperS8 = false;
};
// @section:end s4_w_base

// @section:begin s4_stage_x_a4
struct S4WBaseA4 {
    template <typename Policy>
    __device__ __forceinline__ static void stage_x(
        uint4* smem_x_stage, const uint4* __restrict__ x_u4, int m_base, int step, int m_dim, int k_s4, int tid
    ) {
        swapab_stage_x_tile<Policy>(smem_x_stage, x_u4, m_base, step * 64, m_dim, k_s4 >> 5, tid);
    }
};
// @section:end s4_stage_x_a4

// @section:begin s4_w_w4a4
struct S4WW4a4 : S4WDefaults, S4WBaseA4 {
    // Direct INT4 weights: [N, K/32] uint4 (64 B/row per BK=128 tile), 0-BC swizzle(r, c, 1, 3) + ldmatrix.x4.
    static constexpr int kWStageU4 = 128 * 4;

    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux,
        int n_base, int step, int st, int n_dim, int k_dim, int tid
    ) {
        (void)s_aux; (void)w_aux; (void)st;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int k_u4_stride = k_dim >> 5;
        const int k_u4_base = step << 2;
        const int ld_r = tid >> 2;
        const int ld_c = tid & 3;
#pragma unroll
        for (int l = 0; l < (Policy::kBn > 64 ? 2 : 1); ++l) {
            const int r = ld_r + l * 64;
            const int gr = n_base + r;
            const int c_swz = swizzle_col_u4(r, ld_c, 1, 3);
            cp_async_cg_l2_16(
                smem_u32_addr(smem_w_stage + r * 4 + c_swz),
                w_u4 + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(k_u4_stride) + k_u4_base + ld_c,
                (gr < n_dim) ? 16 : 0
            );
        }
    }

    __device__ __forceinline__ static S4FragA decode_a(
        const uint4* smem_w_stage, int n_local, int sb_i, int lane, int /*grp*/, int /*tg*/
    ) {
        const int mat = lane >> 3;
        const int lr = lane & 7;
        const int wr = n_local + ((mat & 1) << 3) + lr;
        const int wc = swizzle_col_u4(wr, (sb_i << 1) | (mat >> 1), 1, 3);
        S4FragA fa;
        ldmatrix_x4(fa.a0, fa.a1, fa.a2, fa.a3, smem_u32_addr(smem_w_stage + wr * 4 + wc));
        return fa;
    }
};
// @section:end s4_w_w4a4

// @section:begin s4_stage_w2
struct S4WBase2b : S4WDefaults {
    // 2-bit packed weights: [N, K/64] uint4 (32 B/row per BK=128 tile = 2 x uint4), 0-BC swizzle(r, c, 2, 1).
    static constexpr int kWStageU4 = 128 * 2;

    template <typename Policy>
    __device__ __forceinline__ static void stage_w2_tile(
        uint4* smem_w_stage, const void* w_raw, int n_base, int step, int n_dim, int k_dim, int tid
    ) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int k_u4_stride = k_dim >> 6;
        const int ld_r = tid >> 1;
        const int ld_c = tid & 1;
        if constexpr (Policy::kBn < 128) {
            if (ld_r >= Policy::kBn) {
                return;
            }
        }
        const int c_swz = ld_c ^ ((ld_r >> 2) & 1);
        const int gr = n_base + ld_r;
        cp_async_cg_l2_16(
            smem_u32_addr(smem_w_stage + ld_r * 2 + c_swz),
            w_u4 + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(k_u4_stride) + (step << 1) + ld_c,
            (gr < n_dim) ? 16 : 0
        );
    }

    template <typename UnpackOp>
    __device__ __forceinline__ static S4FragA decode_w2_frag(
        const uint4* smem_w_stage, int n_local, int sb_i, int grp, int tg
    ) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int w_off = (sb_i ^ ((grp >> 2) & 1)) * 4 + tg;
        const uint32_t px = sw[(n_local + grp) * 8 + w_off];
        const uint32_t py = sw[(n_local + grp + 8) * 8 + w_off];
        return S4FragA{UnpackOp::lo(px), UnpackOp::lo(py), UnpackOp::hi(px), UnpackOp::hi(py)};
    }
};
// @section:end s4_stage_w2

// @section:begin s4_w_w2a4
struct S4UnpackS2 {
    __device__ __forceinline__ static uint32_t lo(uint32_t p) { return unpack_s2_s4x8_lo(p); }
    __device__ __forceinline__ static uint32_t hi(uint32_t p) { return unpack_s2_s4x8_hi(p); }
};

struct S4WW2a4 : S4WBase2b, S4WBaseA4 {
    // Signed 2-bit {-2,-1,0,+1} -> signed s4x8 via 1-IMAD zero-borrow unpack (0 LUT, 0 SHFL).
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_w_stage, uint32_t* /*s_aux*/, const void* w_raw, const void* /*w_aux*/,
        int n_base, int step, int /*st*/, int n_dim, int k_dim, int tid
    ) {
        stage_w2_tile<Policy>(smem_w_stage, w_raw, n_base, step, n_dim, k_dim, tid);
    }

    __device__ __forceinline__ static S4FragA decode_a(
        const uint4* smem_w_stage, int n_local, int sb_i, int /*lane*/, int grp, int tg
    ) {
        return decode_w2_frag<S4UnpackS2>(smem_w_stage, n_local, sb_i, grp, tg);
    }
};
// @section:end s4_w_w2a4

// @section:begin s4_w_w158_base
struct S4UnpackW158 {
    __device__ __forceinline__ static uint32_t lo(uint32_t p) { return unpack_w158_s4x8_lo(p); }
    __device__ __forceinline__ static uint32_t hi(uint32_t p) { return unpack_w158_s4x8_hi(p); }
};

struct S4WBase158 : S4WBase2b {
    // Ternary {-1, 0, +1} 1-IMAD zero-borrow unpack + per-128 uint8 integer scale q_dw [K/128, N] (0 I2F in K-loop).
    static constexpr int kAuxWords = 3 * 32;

    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux,
        int n_base, int step, int st, int n_dim, int k_dim, int tid
    ) {
        stage_w2_tile<Policy>(smem_w_stage, w_raw, n_base, step, n_dim, k_dim, tid);
        if (tid < (Policy::kBn >> 4)) {
            const uint8_t* qd = reinterpret_cast<const uint8_t*>(w_aux);
            const int gqr = n_base + tid * 16;
            cp_async_cg_l2_16(
                smem_u32_addr(s_aux + st * 32 + tid * 4),
                qd + static_cast<size_t>(step) * static_cast<size_t>(n_dim) + min(gqr, max(0, n_dim - 16)),
                (gqr + 16 <= n_dim) ? 16 : 0
            );
        }
    }

    __device__ __forceinline__ static S4FragA decode_a(
        const uint4* smem_w_stage, int n_local, int sb_i, int /*lane*/, int grp, int tg
    ) {
        return decode_w2_frag<S4UnpackW158>(smem_w_stage, n_local, sb_i, grp, tg);
    }

    __device__ __forceinline__ static S4IntScalePair load_qscale(
        const uint32_t* s_aux, int cur, int n_local, int grp
    ) {
        const int r0 = n_local + grp;
        const int r1 = r0 + 8;
        return S4IntScalePair{
            static_cast<int32_t>((s_aux[cur * 32 + (r0 >> 2)] >> ((r0 & 3) << 3)) & 0xFFu),
            static_cast<int32_t>((s_aux[cur * 32 + (r1 >> 2)] >> ((r1 & 3) << 3)) & 0xFFu)
        };
    }
};
// @section:end s4_w_w158_base

// @section:begin s4_w_w158a4
struct S4WW158a4 : S4WBase158, S4WBaseA4 {};
// @section:end s4_w_w158a4

// @section:begin s4_w_w158a8_dual
struct S4WW158a8Dual : S4WBase158 {
    // Exact dual-limb W1.58 x A8 (x in [-128, +119] -> 16*hi4 + lo4) on 2x IMMA.16864.S4.S4.
    // 64 rows x 128B (8 x uint4); swizzle c ^ ((r & 3) << 1) guarantees 0 BC on both cp.async write and LDS.64 read!
    static constexpr int kXRowU4 = 8;

    template <typename Policy>
    __device__ __forceinline__ static void stage_x(
        uint4* smem_x_stage, const uint4* __restrict__ x_u4, int m_base, int step, int m_dim, int k_dim, int tid
    ) {
        const int k_u4_stride = k_dim >> 4;
        const int k_u4_base = step << 3;
        const int ld_r = tid >> 3;
        const int ld_c = tid & 7;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int r = ld_r + l * 32;
            const int gr = m_base + r;
            const int c_swz = ld_c ^ ((r & 3) << 1);
            cp_async_cg_l2_16(
                smem_u32_addr(smem_x_stage + r * 8 + c_swz),
                x_u4 + static_cast<size_t>(min(gr, m_dim - 1)) * static_cast<size_t>(k_u4_stride) + k_u4_base + ld_c,
                (gr < m_dim) ? 16 : 0
            );
        }
    }
};
// @section:end s4_w_w158a8_dual

// @section:begin s4_w_w4a4_keeper
struct S4WW4a4Keeper : S4WW4a4 {
    // Hybrid Atom KEEPER=128: (K-128) cols in IMMA.16864.S4.S4 + 128 outlier cols in IMMA.16832.S8.S8 (shared SMEM!).
    static constexpr bool kKeeperS8 = true;
};
// @section:end s4_w_w4a4_keeper

// @section:begin s4_loop_direct
template <bool kIntScale>
struct S4LoopUnified {
    template <typename Policy, typename WLoader, typename LicmOp, int kNSub, int kG>
    __device__ __forceinline__ static void step_mma(
        int32_t (&acc)[kNSub][kG][4], uint4* /*s_x_cur*/, uint4* s_x_nxt, uint4* s_w_cur, uint4* s_w_nxt,
        uint32_t* s_aux, const uint4* __restrict__ x_u4, const void* __restrict__ w_raw, const void* __restrict__ w_aux,
        uint32_t s_x_ld0, int cur, int nxt, int nxt_step, bool has_load,
        int m_base, int n_base, int wm, int wn, int lane, int grp, int tg, int m_dim, int n_dim, int k_s4, int tid
    ) {
        (void)wm;
        using G = SwapAbTileGeom<Policy>;
        const uint32_t sx_cur = LicmOp::pin(s_x_ld0 + static_cast<uint32_t>(cur * G::kBm * WLoader::kXRowU4 * 16));
        auto issue_w = [&]() {
            if (has_load) {
                WLoader::template stage<Policy>(s_w_nxt, s_aux, w_raw, w_aux, n_base, nxt_step, nxt, n_dim, k_s4, tid);
            }
            cp_async_commit();
        };
        if constexpr (!kIntScale) {
#pragma unroll
            for (int sb_i = 0; sb_i < 2; ++sb_i) {
                const uint32_t flip = sb_i ? 32u : 0u;
                uint32_t b0[4], b1[4];
                ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], sx_cur ^ flip);
                if (has_load && sb_i == 0) {
                    WLoader::template stage_x<Policy>(s_x_nxt, x_u4, m_base, nxt_step, m_dim, k_s4, tid);
                }
                const S4FragA fa0 = WLoader::decode_a(s_w_cur, wn * G::kNPerW, sb_i, lane, grp, tg);
                S4FragA fa1{};
                if constexpr (kNSub == 2) {
                    fa1 = WLoader::decode_a(s_w_cur, wn * G::kNPerW + 16, sb_i, lane, grp, tg);
                }
#pragma unroll
                for (int mp = 0; mp < G::kMp; ++mp) {
                    ldmatrix_x4_next(b0, b1, mp, G::kMp, sx_cur, 1024u, flip);
                    uint32_t* bc = (mp & 1) ? b1 : b0;
#pragma unroll
                    for (int ns = 0; ns < kNSub; ++ns) {
                        const S4FragA& fa = (ns == 0) ? fa0 : fa1;
                        mma_s4_m16n8k64(acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[0], bc[1], acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3]);
                        mma_s4_m16n8k64(acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[2], bc[3], acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3]);
                    }
                }
                if (sb_i == 1) issue_w();
            }
        } else {
            S4FragA fa0[2], fa1[2];
            S4IntScalePair qs[kNSub];
#pragma unroll
            for (int sb_i = 0; sb_i < 2; ++sb_i) {
                fa0[sb_i] = WLoader::decode_a(s_w_cur, wn * G::kNPerW, sb_i, lane, grp, tg);
                if constexpr (kNSub == 2) fa1[sb_i] = WLoader::decode_a(s_w_cur, wn * G::kNPerW + 16, sb_i, lane, grp, tg);
            }
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) qs[ns] = WLoader::load_qscale(s_aux, cur, wn * G::kNPerW + ns * 16, grp);
#pragma unroll
            for (int mp = 0; mp < G::kMp; ++mp) {
                if (has_load && mp == 0) {
                    WLoader::template stage_x<Policy>(s_x_nxt, x_u4, m_base, nxt_step, m_dim, k_s4, tid);
                } else if (mp == 1) {
                    issue_w();
                }
                int32_t ic[kNSub][2][4];
                zero_acc_3d(ic);
                const uint32_t sx_mp = sx_cur + static_cast<uint32_t>(mp * 1024);
#pragma unroll
                for (int sb_i = 0; sb_i < 2; ++sb_i) {
                    uint32_t b[4];
                    ldmatrix_x4(b[0], b[1], b[2], b[3], sx_mp ^ (sb_i ? 32u : 0u));
#pragma unroll
                    for (int ns = 0; ns < kNSub; ++ns) {
                        const S4FragA& fa = (ns == 0) ? fa0[sb_i] : fa1[sb_i];
                        mma_s4_m16n8k64(ic[ns][0][0], ic[ns][0][1], ic[ns][0][2], ic[ns][0][3], fa.a0, fa.a1, fa.a2, fa.a3, b[0], b[1], ic[ns][0][0], ic[ns][0][1], ic[ns][0][2], ic[ns][0][3]);
                        mma_s4_m16n8k64(ic[ns][1][0], ic[ns][1][1], ic[ns][1][2], ic[ns][1][3], fa.a0, fa.a1, fa.a2, fa.a3, b[2], b[3], ic[ns][1][0], ic[ns][1][1], ic[ns][1][2], ic[ns][1][3]);
                    }
                }
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int g = mp * 2 + sub;
                        acc[ns][g][0] += ic[ns][sub][0] * qs[ns].q0;
                        acc[ns][g][1] += ic[ns][sub][1] * qs[ns].q0;
                        acc[ns][g][2] += ic[ns][sub][2] * qs[ns].q1;
                        acc[ns][g][3] += ic[ns][sub][3] * qs[ns].q1;
                    }
                }
            }
        }
    }
};
using S4LoopDirect = S4LoopUnified<false>;
// @section:end s4_loop_direct

// @section:begin s4_loop_intscale
using S4LoopIntscale = S4LoopUnified<true>;
// @section:end s4_loop_intscale

// @section:begin s4_loop_dual_a8
struct S4LoopDualA8 {
    template <typename Policy, typename WLoader, typename LicmOp, int kNSub, int kG>
    __device__ __forceinline__ static void step_mma(
        int32_t (&acc)[kNSub][kG][4], uint4* s_x_cur, uint4* s_x_nxt, uint4* s_w_cur, uint4* s_w_nxt,
        uint32_t* s_aux, const uint4* __restrict__ x_u4, const void* __restrict__ w_raw, const void* __restrict__ w_aux,
        uint32_t /*s_x_ld0*/, int cur, int nxt, int nxt_step, bool has_load,
        int m_base, int n_base, int wm, int wn, int lane, int grp, int tg, int m_dim, int n_dim, int k_s4, int tid
    ) {
        using G = SwapAbTileGeom<Policy>;
        const S4FragA fa0 = WLoader::decode_a(s_w_cur, wn * G::kNPerW, 0, lane, grp, tg);
        const S4FragA fa1 = WLoader::decode_a(s_w_cur, wn * G::kNPerW, 1, lane, grp, tg);
        const S4IntScalePair qs = WLoader::load_qscale(s_aux, cur, wn * G::kNPerW, grp);
        const uint2* sx_u2 = reinterpret_cast<const uint2*>(s_x_cur);
        const int u4_sub = tg >> 1;
        const int u2_half = tg & 1;
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            if (has_load && g == 0) {
                WLoader::template stage_x<Policy>(s_x_nxt, x_u4, m_base, nxt_step, m_dim, k_s4, tid);
            } else if (g == 1) {
                if (has_load) {
                    WLoader::template stage<Policy>(s_w_nxt, s_aux, w_raw, w_aux, n_base, nxt_step, nxt, n_dim, k_s4, tid);
                }
                cp_async_commit();
            }
            const int r = wm * G::kMPerW + g * 8 + grp;
            const int sw_r = (r & 3) << 1;
            const uint2 x00 = sx_u2[r * 16 + ((0 + u4_sub) ^ sw_r) * 2 + u2_half];
            const uint2 x01 = sx_u2[r * 16 + ((2 + u4_sub) ^ sw_r) * 2 + u2_half];
            const uint2 x10 = sx_u2[r * 16 + ((4 + u4_sub) ^ sw_r) * 2 + u2_half];
            const uint2 x11 = sx_u2[r * 16 + ((6 + u4_sub) ^ sw_r) * 2 + u2_half];
            const S4DualPair p00 = split_s8x8_to_s4x8_pair(x00.x, x00.y);
            const S4DualPair p01 = split_s8x8_to_s4x8_pair(x01.x, x01.y);
            const S4DualPair p10 = split_s8x8_to_s4x8_pair(x10.x, x10.y);
            const S4DualPair p11 = split_s8x8_to_s4x8_pair(x11.x, x11.y);
            int32_t hi0 = 0, hi1 = 0, hi2 = 0, hi3 = 0;
            int32_t lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0;
            mma_s4_m16n8k64(hi0, hi1, hi2, hi3, fa0.a0, fa0.a1, fa0.a2, fa0.a3, p00.hi, p01.hi, hi0, hi1, hi2, hi3);
            mma_s4_m16n8k64(lo0, lo1, lo2, lo3, fa0.a0, fa0.a1, fa0.a2, fa0.a3, p00.lo, p01.lo, lo0, lo1, lo2, lo3);
            mma_s4_m16n8k64(hi0, hi1, hi2, hi3, fa1.a0, fa1.a1, fa1.a2, fa1.a3, p10.hi, p11.hi, hi0, hi1, hi2, hi3);
            mma_s4_m16n8k64(lo0, lo1, lo2, lo3, fa1.a0, fa1.a1, fa1.a2, fa1.a3, p10.lo, p11.lo, lo0, lo1, lo2, lo3);
            acc[0][g][0] += (hi0 * 16 + lo0) * qs.q0;
            acc[0][g][1] += (hi1 * 16 + lo1) * qs.q0;
            acc[0][g][2] += (hi2 * 16 + lo2) * qs.q1;
            acc[0][g][3] += (hi3 * 16 + lo3) * qs.q1;
        }
    }
};
// @section:end s4_loop_dual_a8

// @section:begin s4_epi_silu_splitk_reduce
template <typename Policy>
__device__ __forceinline__ void s4_splitk_reduce_silu_i8out_impl(
    const float* __restrict__ d_part, uint32_t* __restrict__ d_out_i8, uint16_t* __restrict__ d_out_scales,
    float mix_scale, int m_dim, int n_dim, int n_splits, const int* __restrict__ d_m_ptr
) {
    // Deterministic 0-SMEM Split-K Stage-2 reduce for interleaved [64 gate, 64 up] -> SiLU*up -> int8x4+UE8M7.
    SwapReduceCoords rc{};
    if (!swapab_reduce_init<Policy>(m_dim, n_dim, d_m_ptr, rc)) {
        return;
    }
    const int half_n = n_dim >> 1;
    const size_t plane_stride = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    const size_t off = static_cast<size_t>(rc.row) * static_cast<size_t>(n_dim) + static_cast<size_t>(rc.col);
    const float4 sum = swapab_load_f4_split_sum(d_part, plane_stride, off, n_splits);
    const size_t q_off = static_cast<size_t>(rc.row) * static_cast<size_t>(half_n >> 2) + static_cast<size_t>(rc.grp_idx) * 16u + rc.lane;
    const size_t sc_off = static_cast<size_t>(rc.row) * static_cast<size_t>(half_n >> 6) + static_cast<size_t>(rc.grp_idx);
    s4_silu_pack_warp(sum.x, sum.y, sum.z, sum.w, mix_scale, d_out_i8, q_off, d_out_scales, sc_off, true, rc.lane);
}
// @section:end s4_epi_silu_splitk_reduce

// @section:begin s4_keeper_off
struct S4KeeperOff {
    template <typename Policy, typename WLoader, typename EpiWriter, int kNSub, int kG, bool kSplitK = false>
    __device__ __forceinline__ static void finish(
        const int32_t (&acc)[kNSub][kG][4], uint4* /*s_x0*/, uint4* /*s_w0*/, uint32_t* /*s_aux*/, float* s_epi,
        const S4KeeperIo& io, uint32_t /*s_x_ld0*/, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg,
        int eff_m, int n_dim, int /*tid*/, int split_idx, int m_stride
    ) {
        if constexpr (EpiWriter::kSmemFloats > 0) __syncthreads();
        auto eval_s4 = [&](int ns, int g, int r, int32_t /*xm*/) -> float { return static_cast<float>(acc[ns][g][r]); };
        s4_keeper_dispatch_epi<Policy, EpiWriter, kNSub, kSplitK>(
            s_epi, eval_s4, io.scale_a, io.scale_b_f16, io.res_in, io.res_scales_in, io.d_c, io.d_c_scales, io.mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, split_idx, m_stride
        );
    }
};
// @section:end s4_keeper_off

// @section:begin s4_keeper_on
struct S4KeeperOn {
    template <typename Policy, typename WLoader, typename EpiWriter, int kNSub, int kG, bool kSplitK = false>
    __device__ __forceinline__ static void finish(
        const int32_t (&acc)[kNSub][kG][4], uint4* s_x0, uint4* s_w0, uint32_t* s_aux, float* s_epi,
        const S4KeeperIo& io, uint32_t s_x_ld0, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg,
        int eff_m, int n_dim, int tid, int split_idx, int m_stride
    ) {
        // Hybrid Atom KEEPER=128 Phase 2: reuse exact same 64B/row SMEM tiles for 2x K=64 IMMA.16832.S8.S8!
        // Under Split-K, run keeper columns ONCE on split_idx == 0 to avoid double-counting.
        using G = SwapAbTileGeom<Policy>;
        int32_t acc_k[kNSub][kG][4];
        zero_acc_3d(acc_k);
        if (!kSplitK || split_idx == 0) {
            __syncthreads();
            for (int ks = 0; ks < 2; ++ks) {
                swapab_stage_x_tile<Policy>(s_x0, io.x_keep_u4, m_base, ks * 64, eff_m, 8, tid);
                WLoader::template stage<Policy>(s_w0, s_aux, io.w_keep_u4, nullptr, n_base, ks, 0, n_dim, 256, tid);
                cp_async_commit();
                cp_async_wait_group<0>();
                __syncthreads();
#pragma unroll
                for (int sb_i = 0; sb_i < 2; ++sb_i) {
                    const uint32_t flip = sb_i ? 32u : 0u;
                    S4FragA fk[kNSub];
#pragma unroll
                    for (int ns = 0; ns < kNSub; ++ns) {
                        fk[ns] = WLoader::decode_a(s_w0, wn * G::kNPerW + ns * 16, sb_i, lane, grp, tg);
                    }
#pragma unroll
                    for (int mp = 0; mp < G::kMp; ++mp) {
                        uint32_t bk[4];
                        ldmatrix_x4(bk[0], bk[1], bk[2], bk[3], (s_x_ld0 + static_cast<uint32_t>(mp * 1024)) ^ flip);
#pragma unroll
                        for (int ns = 0; ns < kNSub; ++ns) {
                            mma_s8_m16n8k32(acc_k[ns][mp * 2][0], acc_k[ns][mp * 2][1], acc_k[ns][mp * 2][2], acc_k[ns][mp * 2][3], fk[ns].a0, fk[ns].a1, fk[ns].a2, fk[ns].a3, bk[0], bk[1], acc_k[ns][mp * 2][0], acc_k[ns][mp * 2][1], acc_k[ns][mp * 2][2], acc_k[ns][mp * 2][3]);
                            mma_s8_m16n8k32(acc_k[ns][mp * 2 + 1][0], acc_k[ns][mp * 2 + 1][1], acc_k[ns][mp * 2 + 1][2], acc_k[ns][mp * 2 + 1][3], fk[ns].a0, fk[ns].a1, fk[ns].a2, fk[ns].a3, bk[2], bk[3], acc_k[ns][mp * 2 + 1][0], acc_k[ns][mp * 2 + 1][1], acc_k[ns][mp * 2 + 1][2], acc_k[ns][mp * 2 + 1][3]);
                        }
                    }
                }
                __syncthreads();
            }
        }
        float merged[kNSub][kG][4];
#pragma unroll
        for (int ns = 0; ns < kNSub; ++ns) {
            const int c0 = n_base + wn * G::kNPerW + ns * 16 + grp;
            const int c1 = c0 + 8;
            const float sb4_0 = (io.scale_b_f16 && c0 < n_dim) ? f16_bits_to_f32(io.scale_b_f16[c0]) : 1.0f;
            const float sb4_1 = (io.scale_b_f16 && c1 < n_dim) ? f16_bits_to_f32(io.scale_b_f16[c1]) : 1.0f;
            const float sb8_0 = (io.scale_b_keep_f16 && c0 < n_dim) ? f16_bits_to_f32(io.scale_b_keep_f16[c0]) : 1.0f;
            const float sb8_1 = (io.scale_b_keep_f16 && c1 < n_dim) ? f16_bits_to_f32(io.scale_b_keep_f16[c1]) : 1.0f;
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const int r0 = m_base + wm * G::kMPerW + g * 8 + tg * 2;
                const int r1 = r0 + 1;
                const float sa4_0 = (r0 < eff_m) ? io.scale_a[r0] : 0.0f;
                const float sa4_1 = (r1 < eff_m) ? io.scale_a[r1] : 0.0f;
                const float sa8_0 = (io.scale_a_keep && r0 < eff_m) ? io.scale_a_keep[r0] : 0.0f;
                const float sa8_1 = (io.scale_a_keep && r1 < eff_m) ? io.scale_a_keep[r1] : 0.0f;
                merged[ns][g][0] = fmaf(static_cast<float>(acc[ns][g][0]), sa4_0 * sb4_0, static_cast<float>(acc_k[ns][g][0]) * (sa8_0 * sb8_0));
                merged[ns][g][1] = fmaf(static_cast<float>(acc[ns][g][1]), sa4_1 * sb4_0, static_cast<float>(acc_k[ns][g][1]) * (sa8_1 * sb8_0));
                merged[ns][g][2] = fmaf(static_cast<float>(acc[ns][g][2]), sa4_0 * sb4_1, static_cast<float>(acc_k[ns][g][2]) * (sa8_0 * sb8_1));
                merged[ns][g][3] = fmaf(static_cast<float>(acc[ns][g][3]), sa4_1 * sb4_1, static_cast<float>(acc_k[ns][g][3]) * (sa8_1 * sb8_1));
            }
        }
        auto eval_keep = [&](int ns, int g, int r, int32_t /*xm*/) -> float { return merged[ns][g][r]; };
        s4_keeper_dispatch_epi<Policy, EpiWriter, kNSub, kSplitK>(
            s_epi, eval_keep, nullptr, nullptr, io.res_in, io.res_scales_in, io.d_c, io.d_c_scales, io.mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, split_idx, m_stride
        );
    }
};
// @section:end s4_keeper_on

// @section:begin s4_core
template <typename Policy, typename WLoader, typename LoopOp, typename KeeperOp, typename EpiWriter, typename LicmOp, bool kSplitK = false, bool kUseDmPtr = false>
__device__ __forceinline__ void imma_s4_sm80_impl(
    const uint4* __restrict__ x_u4,
    const void* __restrict__ w_raw,
    const void* __restrict__ w_aux,
    const uint4* __restrict__ x_keep_u4,
    const uint4* __restrict__ w_keep_u4,
    const float* __restrict__ scale_a,
    const uint16_t* __restrict__ scale_b_f16,
    const float* __restrict__ scale_a_keep,
    const uint16_t* __restrict__ scale_b_keep_f16,
    const void* __restrict__ res_in,
    const uint16_t* __restrict__ res_scales_in,
    void* __restrict__ d_c,
    uint16_t* __restrict__ d_c_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim,
    int n_splits = 1,
    const int* __restrict__ d_m_ptr = nullptr
) {
    using G = SwapAbTileGeom<Policy>;
    constexpr int kBm = G::kBm, kBn = G::kBn, kStages = Policy::kStages;
    constexpr int kWarpsN = Policy::kWarpsN, kMPerW = G::kMPerW, kNSub = G::kNSub, kG = G::kG;
    constexpr int kXStageU4 = kBm * WLoader::kXRowU4;
    constexpr int kWStageU4 = WLoader::kWStageU4;
    constexpr int kAuxWords = WLoader::kAuxWords;
    constexpr int kEpiFloats = EpiWriter::kSmemFloats;

    const int eff_m = kUseDmPtr ? (d_m_ptr ? min(m_dim, *d_m_ptr) : m_dim) : m_dim;
    const uint64_t cta_mb = cta_swizzle_group_m((m_dim + kBm - 1) / kBm, (n_dim + kBn - 1) / kBn, Policy::kGroupM);
    const int bm_i = static_cast<int>(cta_mb >> 32u);
    const int bn_i = static_cast<int>(cta_mb & 0xFFFFFFFFu);
    const int m_base = bm_i * kBm;
    const int n_base = bn_i * kBn;
    if constexpr (kUseDmPtr) {
        if (d_m_ptr && m_base >= eff_m) {
            return;
        }
    }

    const int split_idx = kSplitK ? static_cast<int>(blockIdx.z) : 0;
    const int k_s4 = WLoader::kKeeperS8 ? (k_dim - 128) : k_dim;
    const int n_k_total = k_s4 >> 7;
    int step_start = 0;
    int step_end = n_k_total;
    if constexpr (kSplitK) {
        const int eff_splits = max(1, n_splits);
        const int base_st = n_k_total / eff_splits;
        const int rem_st = n_k_total % eff_splits;
        step_start = split_idx * base_st + min(split_idx, rem_st);
        step_end = step_start + base_st + ((split_idx < rem_st) ? 1 : 0);
        if (step_start >= step_end) {
            EpiWriter::template zero_empty_split<Policy>(d_c, d_c_scales, m_base, n_base, m_dim, n_dim, eff_m, split_idx);
            return;
        }
    }
    const int n_steps = step_end - step_start;

    __shared__ uint4 s_x[kStages][kXStageU4];
    __shared__ uint4 s_w[kStages][kWStageU4];
    __shared__ uint32_t s_aux[kAuxWords > 0 ? kAuxWords : 1];
    // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=0-BC XOR-swizzled 16x128 FP32 epilogue tile for fused FWHT-128 / SiLU-I8 / UE8M7 epilogue; 8192 B active, 4 B unused)
    __shared__ float s_epi[kEpiFloats > 0 ? kEpiFloats : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid / kWarpsN;
    const int wn = wid % kWarpsN;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;

    const int xr = wm * kMPerW + ((mat >> 1) << 3) + lr;
    const int xc = swizzle_col_u4(xr, mat & 1, 1, 3);
    const uint32_t s_x_ld0 = smem_u32_addr(s_x[0] + xr * 4 + xc);

    int32_t acc[kNSub][kG][4];
    zero_acc_3d(acc);

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        const int ld_step = step_start + s;
        if (ld_step < step_end) {
            WLoader::template stage_x<Policy>(s_x[s], x_u4, m_base, ld_step, eff_m, k_s4, tid);
            WLoader::template stage<Policy>(s_w[s], s_aux, w_raw, w_aux, n_base, ld_step, s, n_dim, k_s4, tid);
        }
        cp_async_commit();
    }
    cp_async_wait_group<kStages - 2>();
    __syncthreads();

#pragma unroll 1
    for (int it = 0; it < n_steps; ++it) {
        const int cur = swapab_stage_idx<kStages>(it);
        const int nxt_it = it + (kStages - 1);
        const int nxt_step = step_start + nxt_it;
        const int nxt = swapab_stage_idx<kStages>(nxt_it);
        LoopOp::template step_mma<Policy, WLoader, LicmOp, kNSub, kG>(
            acc, s_x[cur], s_x[nxt], s_w[cur], s_w[nxt], s_aux, x_u4, w_raw, w_aux, s_x_ld0,
            cur, nxt, nxt_step, (nxt_step < step_end),
            m_base, n_base, wm, wn, lane, grp, tg, eff_m, n_dim, k_s4, tid
        );
        cp_async_wait_group<kStages - 2>();
        __syncthreads();
    }

    cp_async_wait_group<0>();
    const S4KeeperIo kio{x_keep_u4, w_keep_u4, scale_a, scale_b_f16, scale_a_keep, scale_b_keep_f16, res_in, res_scales_in, d_c, d_c_scales, mix_scale};
    KeeperOp::template finish<Policy, WLoader, EpiWriter, kNSub, kG, kSplitK>(
        acc, s_x[0], s_w[0], s_aux, s_epi, kio,
        s_x_ld0, m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, tid, split_idx, m_dim
    );
}
// @section:end s4_core

}  // namespace gpu_triage_cg
