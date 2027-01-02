#pragma once
// Policy-parameterized planar SwapAB IMMA.16832 + 2:4 IMMA.SP m16n8k64.s8 GEMM skeleton.
// Layouts: w_planar [K/64, kPlanes, N] uint4, sb_planar [K/32, N] uint8, d_planar [K/64, N] uint16.
// Guarantees: alignas(64) on ^32u-indexed SMEM, 0 #if __CUDA_ARCH__, 0 bare /, 0 LDS.U8,
// safe non-multiple n_dim scale tails (0 misaligned LDG.32, 0 OOB), split d_c/d_part signatures.
#include <cstdint>

namespace gpu_triage_cg {

// @section:begin planar_imma_common
template <typename Policy, typename ElemType = float>
using PlanarAcc = ElemType (&)[(Policy::kBn / Policy::kWarpsN) / 16][(Policy::kBm / Policy::kWarpsM) / 8][4];

struct PlanarOpBase {
    using AccT = float;
    static constexpr int kAuxMult = 2;
    static constexpr int kLutWords = 0;
    static constexpr bool kApplySb = false;
    static constexpr bool kSplitSub = true;
    static constexpr bool kUnrollSb = true;
    static constexpr bool kNeedsXSum = false;
    __device__ __forceinline__ static void init_lut(int32_t*, int) {}
};

template <typename Policy>
struct PlanarSubState {
    static constexpr int kNSub = (Policy::kBn / Policy::kWarpsN) / 16;
    uint32_t a[kNSub][4];
    uint32_t meta[kNSub];
    float s0[kNSub], s1[kNSub], b0[kNSub], b1[kNSub];
};

template <typename Policy>
__device__ __forceinline__ void planar_stage_x_k64(
    uint4* s_x_slot, const uint4* __restrict__ x_u4, int m_base, int st, int m_dim, int k_u4, int tid
) {
    constexpr int kRowsPerLd = Policy::kThreads / 4;
    constexpr int kLoads = Policy::kBm / kRowsPerLd;
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
        const int r = ld_r + l * kRowsPerLd;
        const int gr = m_base + r;
        const bool ok = (gr < m_dim);
        const int cs = swizzle_col_u4(r, ld_c, 1, 3);
        cp_async_cg_l2_16(
            smem_u32_addr(s_x_slot + r * 4 + cs),
            x_u4 + static_cast<size_t>(ok ? gr : 0) * static_cast<size_t>(k_u4) + (st << 2) + ld_c,
            ok ? 16 : 0
        );
    }
}

template <int kPlanes, typename Policy>
__device__ __forceinline__ void planar_stage_w_k64(
    uint4* s_w_slot, const uint4* __restrict__ w_planar, int n_base, int st, int n_dim, int tid
) {
    constexpr int kTotal = kPlanes * Policy::kBn;
#pragma unroll
    for (int i = tid; i < kTotal; i += Policy::kThreads) {
        const int p = i / Policy::kBn;
        const int r = i - p * Policy::kBn;
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        cp_async_cg_l2_16(
            smem_u32_addr(s_w_slot + i),
            w_planar + (static_cast<size_t>(st) * kPlanes + p) * static_cast<size_t>(n_dim) + (ok ? gn : 0),
            ok ? 16 : 0
        );
    }
}

template <typename Policy>
__device__ __forceinline__ void planar_store_tile(
    float (&acc)[(Policy::kBn / Policy::kWarpsN) / 16][(Policy::kBm / Policy::kWarpsM) / 8][4],
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output [M,N] or Split-K partial [S,M,N]; callers keep d_c/d_part separate)
    float* __restrict__ d_dst,
    size_t dst_off, int m_base, int n_base, int m_dim, int n_dim,
    int wm, int wn, int grp, int tg, bool apply_sb
) {
    constexpr int kMPerW = Policy::kBm / Policy::kWarpsM;
    constexpr int kNPerW = Policy::kBn / Policy::kWarpsN;
    constexpr int kG = kMPerW / 8;
    constexpr int kNSub = kNPerW / 16;
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
        const int c0 = n_base + wn * kNPerW + ns * 16 + grp;
        const int c1 = c0 + 8;
        const float sb0 = apply_sb ? ((c0 < n_dim) ? scale_b[c0] : 0.0f) : 1.0f;
        const float sb1 = apply_sb ? ((c1 < n_dim) ? scale_b[c1] : 0.0f) : 1.0f;
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            const int r0 = m_base + wm * kMPerW + g * 8 + tg * 2;
            const int r1 = r0 + 1;
            const float sa0 = (r0 < m_dim) ? scale_a[r0] : 0.0f;
            const float sa1 = (r1 < m_dim) ? scale_a[r1] : 0.0f;
            if (r0 < m_dim && c0 < n_dim) d_dst[dst_off + static_cast<size_t>(r0) * static_cast<size_t>(n_dim) + static_cast<size_t>(c0)] = acc[ns][g][0] * (sa0 * sb0);
            if (r0 < m_dim && c1 < n_dim) d_dst[dst_off + static_cast<size_t>(r0) * static_cast<size_t>(n_dim) + static_cast<size_t>(c1)] = acc[ns][g][2] * (sa0 * sb1);
            if (r1 < m_dim && c0 < n_dim) d_dst[dst_off + static_cast<size_t>(r1) * static_cast<size_t>(n_dim) + static_cast<size_t>(c0)] = acc[ns][g][1] * (sa1 * sb0);
            if (r1 < m_dim && c1 < n_dim) d_dst[dst_off + static_cast<size_t>(r1) * static_cast<size_t>(n_dim) + static_cast<size_t>(c1)] = acc[ns][g][3] * (sa1 * sb1);
        }
    }
}

__device__ __forceinline__ void planar_xsum_from_b(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, int tg,
    int32_t& xs0, int32_t& xs1, int32_t& xs2, int32_t& xs3
) {
    int32_t s07 = __dp4a(static_cast<int32_t>(b0), 0x01010101, __dp4a(static_cast<int32_t>(b1), 0x01010101, 0));
    s07 += __shfl_xor_sync(0xFFFFFFFFu, s07, 1);
    s07 += __shfl_xor_sync(0xFFFFFFFFu, s07, 2);
    int32_t s8f = __dp4a(static_cast<int32_t>(b2), 0x01010101, __dp4a(static_cast<int32_t>(b3), 0x01010101, 0));
    s8f += __shfl_xor_sync(0xFFFFFFFFu, s8f, 1);
    s8f += __shfl_xor_sync(0xFFFFFFFFu, s8f, 2);
    xs0 = __shfl_sync(0xFFFFFFFFu, s07, tg << 3);
    xs1 = __shfl_sync(0xFFFFFFFFu, s07, (tg << 3) + 4);
    xs2 = __shfl_sync(0xFFFFFFFFu, s8f, tg << 3);
    xs3 = __shfl_sync(0xFFFFFFFFu, s8f, (tg << 3) + 4);
}

template <typename Policy, typename PlanarOp, bool kSplitK>
__device__ __forceinline__ void planar_imma_exec(
    const uint4* __restrict__ w_planar,
    const void* __restrict__ aux_planar,
    const int32_t* __restrict__ x_sum,
    const uint4* __restrict__ x_u4,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output [M,N] when kSplitK=false; nullptr when kSplitK=true)
    float* __restrict__ d_c,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 partial GEMM [S,M,N] when kSplitK=true; nullptr when kSplitK=false)
    float* __restrict__ d_part,
    int m_dim, int n_dim, int k_dim, int sr_start, int sr_end, int split_idx
) {
    (void)x_sum;
    using AccT = typename PlanarOp::AccT;
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kS = Policy::kStages;
    constexpr int kMPerW = kBm / Policy::kWarpsM;
    constexpr int kNPerW = kBn / Policy::kWarpsN;
    constexpr int kG = kMPerW / 8;
    constexpr int kNSub = kNPerW / 16;
    constexpr int kAuxStage = PlanarOp::kAuxMult * kBn;
    __shared__ alignas(64) uint4 s_x[kS * kBm * 4];
    __shared__ uint4 s_w[kS * PlanarOp::kWPlanes * kBn];
    __shared__ alignas(16) uint32_t s_aux[kS * kAuxStage];
    __shared__ int32_t s_lut[PlanarOp::kLutWords > 0 ? PlanarOp::kLutWords : 1];

    const int tid = static_cast<int>(threadIdx.x);
    PlanarOp::init_lut(s_lut, tid);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid / Policy::kWarpsN;
    const int wn = wid - wm * Policy::kWarpsN;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;
    int tc_m = 0, tc_n = 0;
    cta_swizzle_2d_pow2<Policy::kGroupM>((m_dim + kBm - 1) / kBm, (n_dim + kBn - 1) / kBn, tc_m, tc_n);
    const int m_base = tc_m * kBm;
    const int n_base = tc_n * kBn;
    const int k_u4 = k_dim >> 4;
    const int n_steps = sr_end - sr_start;

    AccT acc[kNSub][kG][4];
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns)
#pragma unroll
        for (int g = 0; g < kG; ++g)
            acc[ns][g][0] = acc[ns][g][1] = acc[ns][g][2] = acc[ns][g][3] = static_cast<AccT>(0);

    if (n_steps > 0) {
#pragma unroll
        for (int s = 0; s < kS - 1; ++s) {
            const int ld_st = sr_start + s;
            if (ld_st < sr_end) {
                planar_stage_x_k64<Policy>(s_x + s * (kBm * 4), x_u4, m_base, ld_st, m_dim, k_u4, tid);
                planar_stage_w_k64<PlanarOp::kWPlanes, Policy>(s_w + s * (PlanarOp::kWPlanes * kBn), w_planar, n_base, ld_st, n_dim, tid);
                PlanarOp::template stage_aux<Policy>(s_aux + s * kAuxStage, aux_planar, n_base, ld_st, n_dim, tid);
            }
            cp_async_commit();
        }
        cp_async_wait_group<kS - 2>();
        __syncthreads();
    }

    const int xr_base = wm * kMPerW + ((mat >> 1) << 3) + lr;
#pragma unroll 1
    for (int it = 0; it < n_steps; ++it) {
        const int cur = (kS == 3) ? (it % 3) : (it & 1);
        const int nxt_it = it + (kS - 1);
        const int nxt_st = sr_start + nxt_it;
        const int nxt = (kS == 3) ? (nxt_it % 3) : (nxt_it & 1);
        const bool has_load = (nxt_st < sr_end);
        if (has_load) {
            planar_stage_x_k64<Policy>(s_x + nxt * (kBm * 4), x_u4, m_base, nxt_st, m_dim, k_u4, tid);
            planar_stage_w_k64<PlanarOp::kWPlanes, Policy>(s_w + nxt * (PlanarOp::kWPlanes * kBn), w_planar, n_base, nxt_st, n_dim, tid);
            PlanarOp::template stage_aux<Policy>(s_aux + nxt * kAuxStage, aux_planar, n_base, nxt_st, n_dim, tid);
            cp_async_commit();
        }
        const uint4* s_x_cur = s_x + cur * (kBm * 4);
        const uint4* s_w_cur = s_w + cur * (PlanarOp::kWPlanes * kBn);
        const uint32_t* s_aux_cur = s_aux + cur * kAuxStage;
        PlanarSubState<Policy> st;
        if constexpr (PlanarOp::kSplitSub) {
#pragma unroll (PlanarOp::kUnrollSb ? 2 : 1)
            for (int sb_i = 0; sb_i < 2; ++sb_i) {
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    const int nr0 = wn * kNPerW + ns * 16 + grp, nr1 = nr0 + 8;
                    PlanarOp::template load_sub_ns<Policy>(st, ns, s_w_cur, s_aux_cur, s_lut, sb_i, nr0, nr1, tg);
                }
                const uint32_t flip = sb_i ? 32u : 0u;
#pragma unroll
                for (int mp = 0; mp < kG / 2; ++mp) {
                    const int xr = xr_base + mp * 16;
                    uint32_t b[4];
                    ldmatrix_x4(b[0], b[1], b[2], b[3], smem_u32_addr(s_x_cur + xr * 4 + swizzle_col_u4(xr, mat & 1, 1, 3)) ^ flip);
                    float xs0 = 1.0f, xs1 = 1.0f, xs2 = 1.0f, xs3 = 1.0f;
                    if constexpr (!kSplitK && PlanarOp::kNeedsXSum) {
                        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                        planar_xsum_from_b(b[0], b[1], b[2], b[3], tg, i0, i1, i2, i3);
                        xs0 = static_cast<float>(i0);
                        xs1 = static_cast<float>(i1);
                        xs2 = static_cast<float>(i2);
                        xs3 = static_cast<float>(i3);
                    }
                    PlanarOp::Mma::template run<Policy>(acc, st, b, mp, xs0, xs1, xs2, xs3);
                }
            }
        } else {
            PlanarOp::template load_k64<Policy>(st, s_w_cur, s_aux_cur, wn, grp, tg);
#pragma unroll
            for (int mp = 0; mp < kG / 2; ++mp) {
                const int xr = xr_base + mp * 16;
                const uint32_t sx = smem_u32_addr(s_x_cur + xr * 4 + swizzle_col_u4(xr, mat & 1, 1, 3));
                uint32_t b_lo[4], b_hi[4];
                ldmatrix_x4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], sx);
                ldmatrix_x4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], sx ^ 32u);
                int32_t xs0 = 0, xs1 = 0, xs2 = 0, xs3 = 0;
                if constexpr (!kSplitK && PlanarOp::kNeedsXSum) {
                    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                    planar_xsum_from_b(b_lo[0], b_lo[1], b_lo[2], b_lo[3], tg, xs0, xs1, xs2, xs3);
                    planar_xsum_from_b(b_hi[0], b_hi[1], b_hi[2], b_hi[3], tg, h0, h1, h2, h3);
                    xs0 += h0;
                    xs1 += h1;
                    xs2 += h2;
                    xs3 += h3;
                }
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    const int nr0 = wn * kNPerW + ns * 16 + grp, nr1 = nr0 + 8;
                    PlanarOp::template mma_k64_ns<Policy>(acc, st, s_w_cur, s_aux_cur, b_lo, b_hi, xs0, xs1, xs2, xs3, ns, mp, nr0, nr1, tg);
                }
            }
        }
        if (has_load) {
            cp_async_wait_group<kS - 2>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
    }

    float facc[kNSub][kG][4];
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns)
#pragma unroll
        for (int g = 0; g < kG; ++g)
#pragma unroll
            for (int r = 0; r < 4; ++r) facc[ns][g][r] = static_cast<float>(acc[ns][g][r]);
    if constexpr (kSplitK) {
        const size_t split_off = static_cast<size_t>(split_idx) * static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
        planar_store_tile<Policy>(facc, scale_a, scale_b, d_part, split_off, m_base, n_base, m_dim, n_dim, wm, wn, grp, tg, PlanarOp::kApplySb);
    } else {
        planar_store_tile<Policy>(facc, scale_a, scale_b, d_c, 0u, m_base, n_base, m_dim, n_dim, wm, wn, grp, tg, PlanarOp::kApplySb);
    }
}
// @section:end planar_imma_common

// @section:begin planar_acc_sub
template <typename Policy, bool kHasBias>
__device__ __forceinline__ void planar_acc_f32_row(
    PlanarAcc<Policy> acc, int ns, int row, float v0, float v1, float v2, float v3,
    float s0, float s1, float b00, float b10, float b01, float b11
) {
    if constexpr (kHasBias) {
        acc[ns][row][0] += fmaf(v0, s0, b00);
        acc[ns][row][1] += fmaf(v1, s0, b10);
        acc[ns][row][2] += fmaf(v2, s1, b01);
        acc[ns][row][3] += fmaf(v3, s1, b11);
    } else {
        acc[ns][row][0] = fmaf(v0, s0, acc[ns][row][0]);
        acc[ns][row][1] = fmaf(v1, s0, acc[ns][row][1]);
        acc[ns][row][2] = fmaf(v2, s1, acc[ns][row][2]);
        acc[ns][row][3] = fmaf(v3, s1, acc[ns][row][3]);
    }
}

template <typename Policy, bool kUnsigned, bool kMagic, bool kHasBias>
__device__ __forceinline__ void planar_mma_sub_tile(
    PlanarAcc<Policy> acc, const PlanarSubState<Policy>& st, const uint32_t b[4], int mp,
    float xs0, float xs1, float xs2, float xs3
) {
    constexpr int kNSub = (Policy::kBn / Policy::kWarpsN) / 16;
    constexpr int32_t kSeed = kMagic ? 0x4B400000 : 0;
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
        int32_t t0, t1, t2, t3;
        if constexpr (kUnsigned) {
            mma_u8s8_m16n8k32(t0, t1, t2, t3, st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b[0], b[1], kSeed, kSeed, kSeed, kSeed);
        } else {
            mma_s8_m16n8k32(t0, t1, t2, t3, st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b[0], b[1], kSeed, kSeed, kSeed, kSeed);
        }
        planar_acc_f32_row<Policy, kHasBias>(
            acc, ns, mp * 2,
            kMagic ? __int_as_float(t0) : static_cast<float>(t0),
            kMagic ? __int_as_float(t1) : static_cast<float>(t1),
            kMagic ? __int_as_float(t2) : static_cast<float>(t2),
            kMagic ? __int_as_float(t3) : static_cast<float>(t3),
            st.s0[ns], st.s1[ns], st.b0[ns] * xs0, st.b0[ns] * xs1, st.b1[ns] * xs0, st.b1[ns] * xs1
        );
        if constexpr (kUnsigned) {
            mma_u8s8_m16n8k32(t0, t1, t2, t3, st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b[2], b[3], kSeed, kSeed, kSeed, kSeed);
        } else {
            mma_s8_m16n8k32(t0, t1, t2, t3, st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b[2], b[3], kSeed, kSeed, kSeed, kSeed);
        }
        planar_acc_f32_row<Policy, kHasBias>(
            acc, ns, mp * 2 + 1,
            kMagic ? __int_as_float(t0) : static_cast<float>(t0),
            kMagic ? __int_as_float(t1) : static_cast<float>(t1),
            kMagic ? __int_as_float(t2) : static_cast<float>(t2),
            kMagic ? __int_as_float(t3) : static_cast<float>(t3),
            st.s0[ns], st.s1[ns], st.b0[ns] * xs2, st.b0[ns] * xs3, st.b1[ns] * xs2, st.b1[ns] * xs3
        );
    }
}
template <bool kUnsigned, bool kMagic, bool kHasBias>
struct PlanarSubMma {
    template <typename Policy>
    __device__ __forceinline__ static void run(
        PlanarAcc<Policy> acc, const PlanarSubState<Policy>& st, const uint32_t b[4], int mp,
        float xs0, float xs1, float xs2, float xs3
    ) {
        planar_mma_sub_tile<Policy, kUnsigned, kMagic, kHasBias>(acc, st, b, mp, xs0, xs1, xs2, xs3);
    }
};
// @section:end planar_acc_sub

// @section:begin planar_stage_sb
// Coalesced LDG.32 E8M0 scale stage with alignment- and OOB-safe cold tail for n_dim % 4 != 0.
template <typename Policy>
__device__ __forceinline__ void planar_stage_sb_u8(
    uint32_t* s_sb_slot, const uint8_t* __restrict__ sb_planar, int n_base, int st, int n_dim, int tid
) {
    constexpr int kBn = Policy::kBn;
    if ((n_dim & 3) == 0) {
        const uint32_t* sb0_u32 = reinterpret_cast<const uint32_t*>(sb_planar + static_cast<size_t>(st * 2) * static_cast<size_t>(n_dim));
        const uint32_t* sb1_u32 = reinterpret_cast<const uint32_t*>(sb_planar + static_cast<size_t>(st * 2 + 1) * static_cast<size_t>(n_dim));
        uint4* s_sb0_u4 = reinterpret_cast<uint4*>(s_sb_slot);
        uint4* s_sb1_u4 = reinterpret_cast<uint4*>(s_sb_slot + kBn);
        for (int p = tid; p < (kBn >> 2); p += Policy::kThreads) {
            const int gn = n_base + (p << 2);
            const bool ok = (gn + 3 < n_dim);
            const uint32_t w0 = ok ? sb0_u32[gn >> 2] : 0u;
            const uint32_t w1 = ok ? sb1_u32[gn >> 2] : 0u;
            s_sb0_u4[p] = make_uint4(w0 & 0xFFu, (w0 >> 8u) & 0xFFu, (w0 >> 16u) & 0xFFu, w0 >> 24u);
            s_sb1_u4[p] = make_uint4(w1 & 0xFFu, (w1 >> 8u) & 0xFFu, (w1 >> 16u) & 0xFFu, w1 >> 24u);
        }
        return;
    }
    const size_t r0 = static_cast<size_t>(st * 2) * static_cast<size_t>(n_dim);
    const size_t r1 = static_cast<size_t>(st * 2 + 1) * static_cast<size_t>(n_dim);
    for (int r = tid; r < kBn; r += Policy::kThreads) {
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        // BYTE_LDG_OK(reason=tail_unaligned, proof=cold fallback only when n_dim % 4 != 0; prevents misaligned LDG.32 and OOB read)
        s_sb_slot[r] = ok ? static_cast<uint32_t>(sb_planar[r0 + static_cast<size_t>(gn)]) : 0u;
        // BYTE_LDG_OK(reason=tail_unaligned, proof=cold fallback only when n_dim % 4 != 0; prevents misaligned LDG.32 and OOB read)
        s_sb_slot[kBn + r] = ok ? static_cast<uint32_t>(sb_planar[r1 + static_cast<size_t>(gn)]) : 0u;
    }
}

struct PlanarOpSbU8Base : PlanarOpBase {
    template <typename Policy>
    __device__ __forceinline__ static void stage_aux(
        uint32_t* s_aux_slot, const void* aux_planar, int n_base, int st, int n_dim, int tid
    ) {
        planar_stage_sb_u8<Policy>(s_aux_slot, reinterpret_cast<const uint8_t*>(aux_planar), n_base, st, n_dim, tid);
    }
};
// @section:end planar_stage_sb

// @section:begin planar_stage_d
// Coalesced LDG.32 FP16 scale stage with alignment- and OOB-safe cold tail for odd n_dim.
template <typename Policy>
__device__ __forceinline__ void planar_stage_d_u16(
    uint32_t* s_d_slot, const uint16_t* __restrict__ d_planar, int n_base, int st, int n_dim, int tid
) {
    constexpr int kBn = Policy::kBn;
    const size_t row_off = static_cast<size_t>(st) * static_cast<size_t>(n_dim);
    if ((row_off & 1u) == 0u) {
        const uint32_t* d32 = reinterpret_cast<const uint32_t*>(d_planar + row_off);
        uint2* s_d2 = reinterpret_cast<uint2*>(s_d_slot);
        for (int p = tid; p < (kBn >> 1); p += Policy::kThreads) {
            const int gn = n_base + (p << 1);
            if (gn + 1 < n_dim) {
                const uint32_t pair = d32[gn >> 1];
                s_d2[p] = make_uint2(pair & 0xFFFFu, pair >> 16u);
            } else {
                const uint32_t lo = (gn < n_dim) ? static_cast<uint32_t>(d_planar[row_off + static_cast<size_t>(gn)]) : 0u;
                s_d2[p] = make_uint2(lo, 0u);
            }
        }
        return;
    }
    for (int r = tid; r < kBn; r += Policy::kThreads) {
        const int gn = n_base + r;
        s_d_slot[r] = (gn < n_dim) ? static_cast<uint32_t>(d_planar[row_off + static_cast<size_t>(gn)]) : 0u;
    }
}

struct PlanarOpD16Base : PlanarOpBase {
    static constexpr int kAuxMult = 1;
    static constexpr bool kSplitSub = false;
    template <typename Policy>
    __device__ __forceinline__ static void stage_aux(
        uint32_t* s_aux_slot, const void* aux_planar, int n_base, int st, int n_dim, int tid
    ) {
        planar_stage_d_u16<Policy>(s_aux_slot, reinterpret_cast<const uint16_t*>(aux_planar), n_base, st, n_dim, tid);
    }
    template <typename Policy>
    __device__ __forceinline__ static void load_k64(PlanarSubState<Policy>&, const uint4*, const uint32_t*, int, int, int) {}
};
// @section:end planar_stage_d

// @section:begin planar_splitk_reduce
template <typename Policy>
__device__ __forceinline__ void planar_splitk_reduce_impl(
    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 partial GEMM [S,M,N] consumed once by deterministic Stage-2 reduce)
    const float* __restrict__ d_part,
    // FP32_BOUNDARY(reason=host_boundary, proof=Final reduced host-visible GEMM output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c,
    int total_elems, int n_splits
) {
    const int idx = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (idx >= total_elems) return;
    float sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        sum += d_part[static_cast<size_t>(s) * static_cast<size_t>(total_elems) + static_cast<size_t>(idx)];
    }
    d_c[idx] = sum;
}
// @section:end planar_splitk_reduce

// @section:begin planar_imma_sp_2to4_s8_core
// Hardware 2:4 Sparse INT8 SwapAB Tensor Core (IMMA.SP m16n8k64.s8.s8, .sp::ordered_metadata).
struct PlanarOpSp2To4 : PlanarOpBase {
    using AccT = int32_t;
    static constexpr int kWPlanes = 2;
    static constexpr bool kApplySb = true;
    static constexpr bool kSplitSub = false;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux(
        uint32_t* s_aux_slot, const void* aux_planar, int n_base, int st, int n_dim, int tid
    ) {
        const uint2* meta_planar = reinterpret_cast<const uint2*>(aux_planar);
        uint2* s_e_slot = reinterpret_cast<uint2*>(s_aux_slot);
        for (int r = tid; r < Policy::kBn; r += Policy::kThreads) {
            const int gn = n_base + r;
            s_e_slot[r] = (gn < n_dim) ? meta_planar[static_cast<size_t>(st) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] : make_uint2(0u, 0u);
        }
    }

    template <typename Policy>
    __device__ __forceinline__ static void load_k64(PlanarSubState<Policy>& st, const uint4* s_w_cur, const uint32_t* s_aux_cur, int wn, int grp, int tg) {
        constexpr int kBn = Policy::kBn, kNPerW = kBn / Policy::kWarpsN, kNSub = kNPerW / 16;
        const uint2* s_e_cur = reinterpret_cast<const uint2*>(s_aux_cur);
#pragma unroll
        for (int ns = 0; ns < kNSub; ++ns) {
            const int nr0 = wn * kNPerW + ns * 16 + grp, nr1 = nr0 + 8;
            st.a[ns][0] = reinterpret_cast<const uint32_t*>(&s_w_cur[nr0])[tg];
            st.a[ns][1] = reinterpret_cast<const uint32_t*>(&s_w_cur[nr1])[tg];
            st.a[ns][2] = reinterpret_cast<const uint32_t*>(&s_w_cur[kBn + nr0])[tg];
            st.a[ns][3] = reinterpret_cast<const uint32_t*>(&s_w_cur[kBn + nr1])[tg];
            const uint2 ev = s_e_cur[(tg & 1) ? nr1 : nr0];
            st.meta[ns] = (tg & 2) ? ev.y : ev.x;
        }
    }

    template <typename Policy>
    __device__ __forceinline__ static void mma_k64_ns(
        PlanarAcc<Policy, int32_t> acc, const PlanarSubState<Policy>& st, const uint4*, const uint32_t*,
        const uint32_t b_lo[4], const uint32_t b_hi[4], int32_t, int32_t, int32_t, int32_t, int ns, int mp, int, int, int
    ) {
        mma_sp_s8_m16n8k64(
            acc[ns][mp * 2 + 0][0], acc[ns][mp * 2 + 0][1], acc[ns][mp * 2 + 0][2], acc[ns][mp * 2 + 0][3],
            st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b_lo[0], b_lo[1], b_hi[0], b_hi[1],
            acc[ns][mp * 2 + 0][0], acc[ns][mp * 2 + 0][1], acc[ns][mp * 2 + 0][2], acc[ns][mp * 2 + 0][3], st.meta[ns]
        );
        mma_sp_s8_m16n8k64(
            acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3],
            st.a[ns][0], st.a[ns][1], st.a[ns][2], st.a[ns][3], b_lo[2], b_lo[3], b_hi[2], b_hi[3],
            acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], st.meta[ns]
        );
    }
};
// @section:end planar_imma_sp_2to4_s8_core

// @section:begin planar_imma_sp_2to4_s8_plain
template <typename Policy>
__device__ __forceinline__ void planar_sp_2to4_s8_impl(
    const uint4* __restrict__ w_comp_planar, const uint2* __restrict__ meta_planar,
    const uint4* __restrict__ x_u4, const float* __restrict__ scale_a, const float* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpSp2To4, false>(w_comp_planar, meta_planar, nullptr, x_u4, scale_a, scale_b, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0);
}
// @section:end planar_imma_sp_2to4_s8_plain

// @section:begin planar_imma_sp_2to4_s8_splitk
template <typename Policy>
__device__ __forceinline__ void planar_sp_2to4_s8_splitk_impl(
    const uint4* __restrict__ w_comp_planar, const uint2* __restrict__ meta_planar,
    const uint4* __restrict__ x_u4, const float* __restrict__ scale_a, const float* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 partial GEMM [S,M,N] (4*S*M*N bytes) consumed once by Stage-2 reduce)
    float* __restrict__ d_part, int m_dim, int n_dim, int k_dim, int n_splits
) {
    int sr_start = 0, sr_end = 0;
    const int split_idx = static_cast<int>(blockIdx.z);
    balanced_split_range(k_dim >> 6, n_splits, split_idx, sr_start, sr_end);
    planar_imma_exec<Policy, PlanarOpSp2To4, true>(w_comp_planar, meta_planar, nullptr, x_u4, scale_a, scale_b, nullptr, d_part, m_dim, n_dim, k_dim, sr_start, sr_end, split_idx);
}
// @section:end planar_imma_sp_2to4_s8_splitk

// @section:begin planar_imma_mxfp6_e2m3
// Planar OCP MXFP6 E2M3 SwapAB IMMA.16832.S8 (lossless Pure-INT: E2M3*8 in [-60,+60]).
// kLutMode: 0 = SWAR, 1 = scalar branch, 2 = 256B SMEM int32_t s_lut[64].
template <int kLutMode>
__device__ __forceinline__ uint32_t planar_dec_e2m3x4(uint32_t b24, const int32_t* s_lut) {
    if constexpr (kLutMode == 0) {
        return pack_e2m3x4_s8_swar(b24);
    } else if constexpr (kLutMode == 1) {
        return (static_cast<uint32_t>(fp6_e2m3_x8_scalar(b24 & 0x3Fu)) & 0xFFu)
             | ((static_cast<uint32_t>(fp6_e2m3_x8_scalar((b24 >> 6u) & 0x3Fu)) & 0xFFu) << 8u)
             | ((static_cast<uint32_t>(fp6_e2m3_x8_scalar((b24 >> 12u) & 0x3Fu)) & 0xFFu) << 16u)
             | ((static_cast<uint32_t>(fp6_e2m3_x8_scalar((b24 >> 18u) & 0x3Fu)) & 0xFFu) << 24u);
    } else {
        const uint32_t v0 = static_cast<uint32_t>(s_lut[b24 & 0x3Fu]) & 0xFFu;
        const uint32_t v1 = static_cast<uint32_t>(s_lut[(b24 >> 6u) & 0x3Fu]) & 0xFFu;
        const uint32_t v2 = static_cast<uint32_t>(s_lut[(b24 >> 12u) & 0x3Fu]) & 0xFFu;
        const uint32_t v3 = static_cast<uint32_t>(s_lut[(b24 >> 18u) & 0x3Fu]) & 0xFFu;
        return v0 | (v1 << 8u) | (v2 << 16u) | (v3 << 24u);
    }
}

__device__ __forceinline__ uint32_t planar_load_b24_u4(const uint4* s_w_slot, int k_bn, int nr, int wi_base, int bo) {
    const int wi = wi_base + (bo >> 2);
    const uint32_t sh = static_cast<uint32_t>((bo & 3) << 3);
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_w_slot[(wi >> 2) * k_bn + nr]);
    const uint32_t w0 = p0[wi & 3];
    const int wi1 = min(wi + 1, 11);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_w_slot[(wi1 >> 2) * k_bn + nr]);
    return __funnelshift_r(w0, p1[wi1 & 3], sh) & 0xFFFFFFu;
}

template <int kLutMode, bool kUnrollSub>
struct PlanarOpMxfp6 : PlanarOpSbU8Base {
    using Mma = PlanarSubMma<false, false, false>;
    static constexpr int kWPlanes = 3;
    static constexpr int kLutWords = (kLutMode == 2) ? 64 : 0;
    static constexpr bool kUnrollSb = kUnrollSub;

    __device__ __forceinline__ static void init_lut(int32_t* s_lut, int tid) {
        if constexpr (kLutMode == 2) {
            if (tid < 64) s_lut[tid] = fp6_e2m3_x8_scalar(static_cast<uint32_t>(tid));
        } else {
            (void)s_lut; (void)tid;
        }
    }

    template <typename Policy>
    __device__ __forceinline__ static void load_sub_ns(
        PlanarSubState<Policy>& st, int ns, const uint4* s_w_cur, const uint32_t* s_sb_cur, const int32_t* s_lut,
        int sb_i, int nr0, int nr1, int tg
    ) {
        constexpr int kBn = Policy::kBn;
        const int wi_base = sb_i * 6, bo0 = tg * 3, bo1 = (tg + 4) * 3;
        st.a[ns][0] = planar_dec_e2m3x4<kLutMode>(planar_load_b24_u4(s_w_cur, kBn, nr0, wi_base, bo0), s_lut);
        st.a[ns][1] = planar_dec_e2m3x4<kLutMode>(planar_load_b24_u4(s_w_cur, kBn, nr1, wi_base, bo0), s_lut);
        st.a[ns][2] = planar_dec_e2m3x4<kLutMode>(planar_load_b24_u4(s_w_cur, kBn, nr0, wi_base, bo1), s_lut);
        st.a[ns][3] = planar_dec_e2m3x4<kLutMode>(planar_load_b24_u4(s_w_cur, kBn, nr1, wi_base, bo1), s_lut);
        st.s0[ns] = e8m0_to_f32(static_cast<uint8_t>(s_sb_cur[sb_i * kBn + nr0])) * 0.125f;
        st.s1[ns] = e8m0_to_f32(static_cast<uint8_t>(s_sb_cur[sb_i * kBn + nr1])) * 0.125f;
    }
};

template <typename Policy, int kLutMode, bool kUnrollSb = true>
__device__ __forceinline__ void planar_imma_mxfp6_e2m3_impl(
    const uint4* __restrict__ w_planar, const uint8_t* __restrict__ sb_planar,
    const uint4* __restrict__ x_u4, const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpMxfp6<kLutMode, kUnrollSb>, false>(
        w_planar, sb_planar, nullptr, x_u4, scale_a, nullptr, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0
    );
}
// @section:end planar_imma_mxfp6_e2m3

// @section:begin planar_imma_mxint8
// Planar MXINT8 (K=32, power-of-2 E8M0) SwapAB IMMA.16832.S8 with 0x4B400000 1-FFMA epilogue.
// Valid exact IEEE-754 identity because g = 2^(e-127) has zero mantissa bits and |t0| <= 32*127^2 <= 2^22 (for e <= 230).
struct PlanarOpMxint8 : PlanarOpSbU8Base {
    using Mma = PlanarSubMma<false, true, true>;
    static constexpr int kWPlanes = 4;

    template <typename Policy>
    __device__ __forceinline__ static void load_sub_ns(
        PlanarSubState<Policy>& st, int ns, const uint4* s_w_cur, const uint32_t* s_sb_cur, const int32_t*,
        int sb_i, int nr0, int nr1, int tg
    ) {
        constexpr int kBn = Policy::kBn;
        const int p0 = sb_i * 2, p1 = p0 + 1;
        st.a[ns][0] = reinterpret_cast<const uint32_t*>(&s_w_cur[p0 * kBn + nr0])[tg];
        st.a[ns][1] = reinterpret_cast<const uint32_t*>(&s_w_cur[p0 * kBn + nr1])[tg];
        st.a[ns][2] = reinterpret_cast<const uint32_t*>(&s_w_cur[p1 * kBn + nr0])[tg];
        st.a[ns][3] = reinterpret_cast<const uint32_t*>(&s_w_cur[p1 * kBn + nr1])[tg];
        st.s0[ns] = e8m0_to_f32(static_cast<uint8_t>(s_sb_cur[sb_i * kBn + nr0]));
        st.s1[ns] = e8m0_to_f32(static_cast<uint8_t>(s_sb_cur[sb_i * kBn + nr1]));
        st.b0[ns] = -12582912.0f * st.s0[ns];
        st.b1[ns] = -12582912.0f * st.s1[ns];
    }
};

template <typename Policy>
__device__ __forceinline__ void planar_imma_mxint8_impl(
    const uint4* __restrict__ w_planar, const uint8_t* __restrict__ sb_planar,
    const uint4* __restrict__ x_u4, const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpMxint8, false>(
        w_planar, sb_planar, nullptr, x_u4, scale_a, nullptr, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0
    );
}
// @section:end planar_imma_mxint8

// @section:begin planar_imma_q4_1
// Planar Q4_1 (u8.s8, 0 centering ops) SwapAB IMMA.16832.U8.S8 (K=32 block scale + min).
struct PlanarOpQ41 : PlanarOpBase {
    using Mma = PlanarSubMma<true, false, true>;
    static constexpr int kWPlanes = 2;
    static constexpr bool kNeedsXSum = true;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux(
        uint32_t* s_aux_slot, const void* aux_planar, int n_base, int st, int n_dim, int tid
    ) {
        const uint32_t* dm_planar = reinterpret_cast<const uint32_t*>(aux_planar);
        for (int r = tid; r < Policy::kBn; r += Policy::kThreads) {
            const int gn = n_base + r;
            const bool ok = (gn < n_dim);
            s_aux_slot[r] = ok ? dm_planar[static_cast<size_t>(st * 2) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] : 0u;
            s_aux_slot[Policy::kBn + r] = ok ? dm_planar[static_cast<size_t>(st * 2 + 1) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] : 0u;
        }
    }

    template <typename Policy>
    __device__ __forceinline__ static void load_sub_ns(
        PlanarSubState<Policy>& st, int ns, const uint4* s_w_cur, const uint32_t* s_dm_cur, const int32_t*,
        int sb_i, int nr0, int nr1, int tg
    ) {
        constexpr int kBn = Policy::kBn;
        const uint32_t w0 = reinterpret_cast<const uint32_t*>(&s_w_cur[sb_i * kBn + nr0])[tg];
        const uint32_t w1 = reinterpret_cast<const uint32_t*>(&s_w_cur[sb_i * kBn + nr1])[tg];
        st.a[ns][0] = w0 & 0x0F0F0F0Fu;
        st.a[ns][1] = w1 & 0x0F0F0F0Fu;
        st.a[ns][2] = (w0 >> 4u) & 0x0F0F0F0Fu;
        st.a[ns][3] = (w1 >> 4u) & 0x0F0F0F0Fu;
        const uint32_t dm0 = s_dm_cur[sb_i * kBn + nr0], dm1 = s_dm_cur[sb_i * kBn + nr1];
        st.s0[ns] = f16_bits_to_f32(static_cast<uint16_t>(dm0 & 0xFFFFu));
        st.b0[ns] = f16_bits_to_f32(static_cast<uint16_t>(dm0 >> 16u));
        st.s1[ns] = f16_bits_to_f32(static_cast<uint16_t>(dm1 & 0xFFFFu));
        st.b1[ns] = f16_bits_to_f32(static_cast<uint16_t>(dm1 >> 16u));
    }
};

template <typename Policy>
__device__ __forceinline__ void planar_imma_q4_1_impl(
    const uint4* __restrict__ w_planar, const uint32_t* __restrict__ dm_planar,
    const int32_t* __restrict__ x_sum32, const uint4* __restrict__ x_u4, const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpQ41, false>(
        w_planar, dm_planar, x_sum32, x_u4, scale_a, nullptr, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0
    );
}
// @section:end planar_imma_q4_1

// @section:begin planar_imma_q2_0
// Planar Q2_0 (u8.s8, 0 centering ops) SwapAB IMMA.16832.U8.S8 (K=64, (q-1)*d).
struct PlanarOpQ20 : PlanarOpD16Base {
    static constexpr int kWPlanes = 1;
    static constexpr bool kNeedsXSum = true;

    template <typename Policy>
    __device__ __forceinline__ static void mma_k64_ns(
        PlanarAcc<Policy> acc, const PlanarSubState<Policy>&, const uint4* s_w_cur, const uint32_t* s_d_cur,
        const uint32_t b_lo[4], const uint32_t b_hi[4], int32_t xs0, int32_t xs1, int32_t xs2, int32_t xs3, int ns, int mp, int nr0, int nr1, int tg
    ) {
        const uint32_t* sw0 = reinterpret_cast<const uint32_t*>(&s_w_cur[nr0]);
        const uint32_t* sw1 = reinterpret_cast<const uint32_t*>(&s_w_cur[nr1]);
        int32_t q00 = 0, q01 = 0, q02 = 0, q03 = 0, q10 = 0, q11 = 0, q12 = 0, q13 = 0;
        uint32_t a0 = unpack_u2x4(sw0[0] >> (tg * 8)), a1 = unpack_u2x4(sw1[0] >> (tg * 8));
        uint32_t a2 = unpack_u2x4(sw0[1] >> (tg * 8)), a3 = unpack_u2x4(sw1[1] >> (tg * 8));
        mma_u8s8_m16n8k32(q00, q01, q02, q03, a0, a1, a2, a3, b_lo[0], b_lo[1], q00, q01, q02, q03);
        mma_u8s8_m16n8k32(q10, q11, q12, q13, a0, a1, a2, a3, b_lo[2], b_lo[3], q10, q11, q12, q13);
        a0 = unpack_u2x4(sw0[2] >> (tg * 8)); a1 = unpack_u2x4(sw1[2] >> (tg * 8));
        a2 = unpack_u2x4(sw0[3] >> (tg * 8)); a3 = unpack_u2x4(sw1[3] >> (tg * 8));
        mma_u8s8_m16n8k32(q00, q01, q02, q03, a0, a1, a2, a3, b_hi[0], b_hi[1], q00, q01, q02, q03);
        mma_u8s8_m16n8k32(q10, q11, q12, q13, a0, a1, a2, a3, b_hi[2], b_hi[3], q10, q11, q12, q13);
        const float d0 = f16_bits_to_f32(static_cast<uint16_t>(s_d_cur[nr0]));
        const float d1 = f16_bits_to_f32(static_cast<uint16_t>(s_d_cur[nr1]));
        planar_acc_f32_row<Policy, false>(acc, ns, mp * 2, static_cast<float>(q00 - xs0), static_cast<float>(q01 - xs1), static_cast<float>(q02 - xs0), static_cast<float>(q03 - xs1), d0, d1, 0.0f, 0.0f, 0.0f, 0.0f);
        planar_acc_f32_row<Policy, false>(acc, ns, mp * 2 + 1, static_cast<float>(q10 - xs2), static_cast<float>(q11 - xs3), static_cast<float>(q12 - xs2), static_cast<float>(q13 - xs3), d0, d1, 0.0f, 0.0f, 0.0f, 0.0f);
    }
};

template <typename Policy>
__device__ __forceinline__ void planar_imma_q2_0_impl(
    const uint4* __restrict__ w_planar, const uint16_t* __restrict__ d_planar,
    const int32_t* __restrict__ x_sum64, const uint4* __restrict__ x_u4, const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpQ20, false>(
        w_planar, d_planar, x_sum64, x_u4, scale_a, nullptr, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0
    );
}
// @section:end planar_imma_q2_0

// @section:begin planar_imma_nf4
// Planar NF4 SwapAB IMMA.16832.S8 (0-SMEM 4-word register LUT).
// Exact round(create_normal_map(4) * 127): [-127,-88,-67,-50,-36,-23,-12,0,10,20,31,43,56,71,92,127].
__device__ __forceinline__ uint32_t planar_dec4_nf4_nib(uint32_t nib4_in_u32) {
    constexpr uint32_t T0 = 0xCEBDA881u;
    constexpr uint32_t T1 = 0x00F4E9DCu;
    constexpr uint32_t T2 = 0x2B1F140Au;
    constexpr uint32_t T3 = 0x7F5C4738u;
    const uint32_t sel = (nib4_in_u32 & 0xFu)
                       | (((nib4_in_u32 >> 8u) & 0xFu) << 4u)
                       | (((nib4_in_u32 >> 16u) & 0xFu) << 8u)
                       | (((nib4_in_u32 >> 24u) & 0xFu) << 12u);
    const uint32_t s0 = 0x3210u | ((sel & 0x8888u) >> 1u);
    return __byte_perm(__byte_perm(T0, T1, sel), __byte_perm(T2, T3, sel), s0);
}

struct PlanarOpNf4 : PlanarOpD16Base {
    static constexpr int kWPlanes = 2;

    template <typename Policy>
    __device__ __forceinline__ static void mma_k64_ns(
        PlanarAcc<Policy> acc, const PlanarSubState<Policy>&, const uint4* s_w_cur, const uint32_t* s_d_cur,
        const uint32_t b_lo[4], const uint32_t b_hi[4], int32_t, int32_t, int32_t, int32_t, int ns, int mp, int nr0, int nr1, int tg
    ) {
        constexpr int kBn = Policy::kBn;
        int32_t q00 = 0, q01 = 0, q02 = 0, q03 = 0, q10 = 0, q11 = 0, q12 = 0, q13 = 0;
        uint32_t w0 = reinterpret_cast<const uint32_t*>(&s_w_cur[nr0])[tg];
        uint32_t w1 = reinterpret_cast<const uint32_t*>(&s_w_cur[nr1])[tg];
        uint32_t a0 = planar_dec4_nf4_nib(w0 & 0x0F0F0F0Fu), a1 = planar_dec4_nf4_nib(w1 & 0x0F0F0F0Fu);
        uint32_t a2 = planar_dec4_nf4_nib((w0 >> 4u) & 0x0F0F0F0Fu), a3 = planar_dec4_nf4_nib((w1 >> 4u) & 0x0F0F0F0Fu);
        mma_s8_m16n8k32(q00, q01, q02, q03, a0, a1, a2, a3, b_lo[0], b_lo[1], q00, q01, q02, q03);
        mma_s8_m16n8k32(q10, q11, q12, q13, a0, a1, a2, a3, b_lo[2], b_lo[3], q10, q11, q12, q13);
        w0 = reinterpret_cast<const uint32_t*>(&s_w_cur[kBn + nr0])[tg];
        w1 = reinterpret_cast<const uint32_t*>(&s_w_cur[kBn + nr1])[tg];
        a0 = planar_dec4_nf4_nib(w0 & 0x0F0F0F0Fu); a1 = planar_dec4_nf4_nib(w1 & 0x0F0F0F0Fu);
        a2 = planar_dec4_nf4_nib((w0 >> 4u) & 0x0F0F0F0Fu); a3 = planar_dec4_nf4_nib((w1 >> 4u) & 0x0F0F0F0Fu);
        mma_s8_m16n8k32(q00, q01, q02, q03, a0, a1, a2, a3, b_hi[0], b_hi[1], q00, q01, q02, q03);
        mma_s8_m16n8k32(q10, q11, q12, q13, a0, a1, a2, a3, b_hi[2], b_hi[3], q10, q11, q12, q13);
        const float d0 = f16_bits_to_f32(static_cast<uint16_t>(s_d_cur[nr0])) * (1.0f / 127.0f);
        const float d1 = f16_bits_to_f32(static_cast<uint16_t>(s_d_cur[nr1])) * (1.0f / 127.0f);
        planar_acc_f32_row<Policy, false>(acc, ns, mp * 2, static_cast<float>(q00), static_cast<float>(q01), static_cast<float>(q02), static_cast<float>(q03), d0, d1, 0.0f, 0.0f, 0.0f, 0.0f);
        planar_acc_f32_row<Policy, false>(acc, ns, mp * 2 + 1, static_cast<float>(q10), static_cast<float>(q11), static_cast<float>(q12), static_cast<float>(q13), d0, d1, 0.0f, 0.0f, 0.0f, 0.0f);
    }
};

template <typename Policy>
__device__ __forceinline__ void planar_imma_nf4_impl(
    const uint4* __restrict__ w_planar, const uint16_t* __restrict__ d_planar,
    const uint4* __restrict__ x_u4, const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=Host-visible GEMM FP32 output matrix [M,N]; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    planar_imma_exec<Policy, PlanarOpNf4, false>(
        w_planar, d_planar, nullptr, x_u4, scale_a, nullptr, d_c, nullptr, m_dim, n_dim, k_dim, 0, k_dim >> 6, 0
    );
}
// @section:end planar_imma_nf4

}  // namespace gpu_triage_cg
