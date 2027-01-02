#pragma once
// Pure-INT Tiled FlashPrefill (SMEM KV staging, GQA head-in-M-tile, SWA, MLA split D_c+rope).
// QK^T via IMMA.16832.S8 (or IMMA.16864.S4 for Mode==3), P@V via IMMA.16832.U8.S8 (0-SMEM P via warp shuffles),
// 4x4 PRMT uint32_t V transpose into +1-padded SMEM (0 LDG.U8/STS.U8/LDS.U8), Cody-Waite exp2 rescaling.
// Zero #if __CUDA_ARCH__, zero FP16/BF16 global or SMEM intermediates, CTA-uniform barriers (BAN-10).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_prefill_qk_s8
struct PrefillQkS8 {
    __device__ __forceinline__ static void mma(
        int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
    }
};
// @section:end attn_prefill_qk_s8

// @section:begin attn_prefill_qk_s4
struct PrefillQkS4 {
    __device__ __forceinline__ static void mma(
        int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        mma_s4_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
    }
};
// @section:end attn_prefill_qk_s4

// @section:begin attn_prefill_out_fp32
struct PrefillOutFp32 {
    static constexpr bool kIsI8 = false;
    using PtrT = float;
    __device__ __forceinline__ static void store_row(
        const float* __restrict__ s_row, int rd_xor, size_t row_idx,
        int d_nope, int head_dim, int lane,
        float* __restrict__ out_f32, uint16_t* /*d_out_scales*/
    ) {
        float* out_row = out_f32 + row_idx * static_cast<size_t>(head_dim);
        for (int col = lane; col < d_nope; col += 32) {
            out_row[col] = s_row[col ^ rd_xor];
        }
        for (int col = d_nope + lane; col < head_dim; col += 32) {
            out_row[col] = 0.0f;
        }
    }
};
// @section:end attn_prefill_out_fp32

// @section:begin attn_prefill_out_i8
struct PrefillOutI8 {
    static constexpr bool kIsI8 = true;
    using PtrT = uint32_t;
    __device__ __forceinline__ static void store_row(
        const float* __restrict__ s_row, int rd_xor, size_t row_idx,
        int d_nope, int head_dim, int lane,
        uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales
    ) {
        const int n_words = (head_dim + 3) >> 2;
        const int n_grps = (head_dim + 127) >> 7;
        uint32_t* out_q_row = d_out_q + row_idx * static_cast<size_t>(n_words);
        uint16_t* out_sc_row = d_out_scales + row_idx * static_cast<size_t>(n_grps);
        for (int g = 0; g < n_grps; ++g) {
            const int g_base = g << 7;
            const int g_end = min(head_dim, g_base + 128);
            uint32_t lmax_u = 0u;
            for (int col = g_base + lane; col < g_end; col += 32) {
                const float v = (col < d_nope) ? s_row[col ^ rd_xor] : 0.0f;
                lmax_u = absmax_bits_u32(lmax_u, v);
            }
            const uint32_t wmax_u = warp_reduce_absmax_nan_u32(lmax_u);
            const uint16_t sc_u16 = f32_to_ue8m7(__uint_as_float(wmax_u) * (1.0f / 127.0f));
            const float inv_sc = (sc_u16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(sc_u16)) : 0.0f;
            if (lane == 0) out_sc_row[g] = sc_u16;
            const int w_base = g_base >> 2;
            const int w_end = (g_end + 3) >> 2;
            const float4* s_row4 = reinterpret_cast<const float4*>(s_row);
            for (int qw = w_base + lane; qw < w_end; qw += 32) {
                const int c0 = qw << 2;
                const float4 fv = s_row4[qw];
                const float v0 = (c0 < d_nope) ? (rd_xor ? fv.y : fv.x) : 0.0f;
                const float v1 = (c0 + 1 < d_nope) ? (rd_xor ? fv.x : fv.y) : 0.0f;
                const float v2 = (c0 + 2 < d_nope) ? (rd_xor ? fv.w : fv.z) : 0.0f;
                const float v3 = (c0 + 3 < d_nope) ? (rd_xor ? fv.z : fv.w) : 0.0f;
                out_q_row[qw] = quant_f32x4_to_s8x4(v0, v1, v2, v3, inv_sc);
            }
        }
    }
};
// @section:end attn_prefill_out_i8

// @section:begin attn_prefill_helpers
__device__ __forceinline__ int prefill_vt_rot3(int d_w) {
    return ((d_w & 1) << 2) | ((d_w >> 1) & 3);
}

__device__ __forceinline__ float prefill_warp_vs_max(float my_vs) {
    float vs_max = fabsf(my_vs);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vs_max = fmaxf(vs_max, __shfl_xor_sync(0xFFFFFFFFu, vs_max, off));
    }
    return vs_max;
}

__device__ __forceinline__ float prefill_softmax_exp2_le0(float y) {
    // Domain y = score - row_max <= 0: skips upper clamp fminf(y, 127.0f) and uses degree-3 Horner
    // on f in [-0.5, 0.5] (max abs error ~6e-4 << 1/255 = 3.9e-3 u8 probability quant step; 0 MUFU).
    const float yc = fmaxf(y, -125.5f);
    const float n_bias = yc + 12582912.0f;
    const int32_t n = __float_as_int(n_bias) - 0x4B400000;
    const float f = yc - (n_bias - 12582912.0f);
    float p = fmaf(0.0555041087f, f, 0.2402265070f);
    p = fmaf(p, f, 0.6931471806f);
    p = fmaf(p, f, 1.0f);
    return p * __int_as_float((n + 127) << 23);
}

template <bool UseHw = false>
__device__ __forceinline__ float prefill_exp2_val(float y) {
    if constexpr (UseHw) {
        float r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
        return r;
    }
    return prefill_softmax_exp2_le0(y);
}

template <bool UseHw = false>
__device__ __forceinline__ void prefill_update_max_alpha(
    float tm0, float tm1, float& m_run0, float& m_run1, float& alpha0, float& alpha1
) {
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));
    const float nm0 = fmaxf(m_run0, tm0);
    const float nm1 = fmaxf(m_run1, tm1);
    alpha0 = (m_run0 < -1.0e20f) ? 0.0f : prefill_exp2_val<UseHw>(m_run0 - nm0);
    alpha1 = (m_run1 < -1.0e20f) ? 0.0f : prefill_exp2_val<UseHw>(m_run1 - nm1);
    m_run0 = nm0;
    m_run1 = nm1;
}

__device__ __forceinline__ uint32_t prefill_pack_u8_pair(float p0, float p1, float vs0, float vs1) {
    // Callers bound p in [0, 1] and |vs| <= 254.99995f (via scale factor), so fmaf fuses FMUL+FMNMX+FADD -> 1 FFMA.
    const uint32_t i0 = static_cast<uint32_t>(__float_as_int(fmaf(p0, vs0, 12582912.0f)));
    const uint32_t i1 = static_cast<uint32_t>(__float_as_int(fmaf(p1, vs1, 12582912.0f)));
    return __byte_perm(i0, i1, 0x0040u) & 0xFFFFu;
}

template <bool UseHw = false>
__device__ __forceinline__ void prefill_exp2_pack_sub(
    float s0, float s1, float s2, float s3,
    float nm0, float nm1, bool vh0, bool vh1, bool v0, bool v1,
    float vs0, float vs1, float& ps0, float& ps1, uint32_t& out_pr0, uint32_t& out_pr1
) {
    const float p0 = (vh0 && v0) ? prefill_exp2_val<UseHw>(s0 - nm0) : 0.0f;
    const float p1 = (vh0 && v1) ? prefill_exp2_val<UseHw>(s1 - nm0) : 0.0f;
    const float p2 = (vh1 && v0) ? prefill_exp2_val<UseHw>(s2 - nm1) : 0.0f;
    const float p3 = (vh1 && v1) ? prefill_exp2_val<UseHw>(s3 - nm1) : 0.0f;
    ps0 += p0 + p1;
    ps1 += p2 + p3;
    out_pr0 = prefill_pack_u8_pair(p0, p1, vs0, vs1);
    out_pr1 = prefill_pack_u8_pair(p2, p3, vs0, vs1);
}

__device__ __forceinline__ void prefill_update_l_run(
    float ps0, float ps1, float alpha0, float alpha1, float& l_run0, float& l_run1
) {
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
    l_run0 = l_run0 * alpha0 + ps0;
    l_run1 = l_run1 * alpha1 + ps1;
}

__device__ __forceinline__ void prefill_repack_p_imma_a(
    const uint32_t pr0[4], const uint32_t pr1[4], int p_src, int tg,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3
) {
    const uint32_t a0_0 = __shfl_sync(0xFFFFFFFFu, pr0[0], p_src) | (__shfl_sync(0xFFFFFFFFu, pr0[0], p_src + 1) << 16u);
    const uint32_t a0_1 = __shfl_sync(0xFFFFFFFFu, pr0[1], p_src) | (__shfl_sync(0xFFFFFFFFu, pr0[1], p_src + 1) << 16u);
    const uint32_t a0_2 = __shfl_sync(0xFFFFFFFFu, pr0[2], p_src) | (__shfl_sync(0xFFFFFFFFu, pr0[2], p_src + 1) << 16u);
    const uint32_t a0_3 = __shfl_sync(0xFFFFFFFFu, pr0[3], p_src) | (__shfl_sync(0xFFFFFFFFu, pr0[3], p_src + 1) << 16u);
    const uint32_t a1_0 = __shfl_sync(0xFFFFFFFFu, pr1[0], p_src) | (__shfl_sync(0xFFFFFFFFu, pr1[0], p_src + 1) << 16u);
    const uint32_t a1_1 = __shfl_sync(0xFFFFFFFFu, pr1[1], p_src) | (__shfl_sync(0xFFFFFFFFu, pr1[1], p_src + 1) << 16u);
    const uint32_t a1_2 = __shfl_sync(0xFFFFFFFFu, pr1[2], p_src) | (__shfl_sync(0xFFFFFFFFu, pr1[2], p_src + 1) << 16u);
    const uint32_t a1_3 = __shfl_sync(0xFFFFFFFFu, pr1[3], p_src) | (__shfl_sync(0xFFFFFFFFu, pr1[3], p_src + 1) << 16u);
    pa0 = (tg < 2) ? a0_0 : a0_1;
    pa1 = (tg < 2) ? a1_0 : a1_1;
    pa2 = (tg < 2) ? a0_2 : a0_3;
    pa3 = (tg < 2) ? a1_2 : a1_3;
}

__device__ __forceinline__ void prefill_pv_mma_bias_accum(
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t vb0, uint32_t vb1,
    float tile_vs_sc, float nd_vs, float alpha0, float alpha1,
    float& o0_a, float& o0_b, float& o1_a, float& o1_b
) {
    // Exact 0-I2FP bias: 0x4B400000 (12582912.0f) covers |p*v| <= 32*255*128 = 1,044,480 inside [-2^22, +2^22).
    constexpr int32_t kF23Bias = 0x4B400000;
    int32_t pvd0 = kF23Bias, pvd1 = kF23Bias, pvd2 = kF23Bias, pvd3 = kF23Bias;
    mma_u8s8_m16n8k32(pvd0, pvd1, pvd2, pvd3, pa0, pa1, pa2, pa3, vb0, vb1, kF23Bias, kF23Bias, kF23Bias, kF23Bias);
    o0_a = fmaf(o0_a, alpha0, fmaf(__int_as_float(pvd0), tile_vs_sc, nd_vs));
    o0_b = fmaf(o0_b, alpha0, fmaf(__int_as_float(pvd1), tile_vs_sc, nd_vs));
    o1_a = fmaf(o1_a, alpha1, fmaf(__int_as_float(pvd2), tile_vs_sc, nd_vs));
    o1_b = fmaf(o1_b, alpha1, fmaf(__int_as_float(pvd3), tile_vs_sc, nd_vs));
}

__device__ __forceinline__ void prefill_pv_imma_step(
    const uint32_t* __restrict__ s_vt_u32, int d_col, bool d_ok, int tg,
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3,
    float tile_vs_sc, float nd_vs, float alpha0, float alpha1,
    float& o0_a, float& o0_b, float& o1_a, float& o1_b
) {
    const int d_w_rd = d_col >> 2;
    const int vt_rot = prefill_vt_rot3(d_w_rd);
    const int vt_row = d_w_rd * 32;
    const int vt_j = d_col & 3;
    const uint32_t vb0 = d_ok ? s_vt_u32[vt_row + (tg ^ vt_rot) * 4 + vt_j] : 0u;
    const uint32_t vb1 = d_ok ? s_vt_u32[vt_row + ((tg + 4) ^ vt_rot) * 4 + vt_j] : 0u;
    prefill_pv_mma_bias_accum(pa0, pa1, pa2, pa3, vb0, vb1, tile_vs_sc, nd_vs, alpha0, alpha1, o0_a, o0_b, o1_a, o1_b);
}

template <bool kFromReg>
__device__ __forceinline__ float prefill_softmax_pack_tile(
    const float s0_l[4], const float s1_l[4], const float s2_l[4], const float s3_l[4],
    float& m_run0, float& m_run1, float& l_run0, float& l_run1, float tm0, float tm1,
    float inv_vsm, float tile_vs_sc, float my_vs_sc, const float* __restrict__ s_vs,
    int kv_base, int vis_start, int vis_end, bool full_tile, bool vh0, bool vh1, int tg,
    uint32_t pr0[4], uint32_t pr1[4], float& alpha0, float& alpha1
) {
    prefill_update_max_alpha(tm0, tm1, m_run0, m_run1, alpha0, alpha1);
    const float nm0 = m_run0;
    const float nm1 = m_run1;
    float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
    for (int ks_sub = 0; ks_sub < 4; ++ks_sub) {
        const int lt0 = ks_sub * 8 + tg * 2;
        const int cn0 = kv_base + lt0;
        const bool v0 = full_tile || (cn0 >= vis_start && cn0 < vis_end);
        const bool v1 = full_tile || (cn0 + 1 >= vis_start && cn0 + 1 < vis_end);
        const float vs0 = kFromReg ? __shfl_sync(0xFFFFFFFFu, my_vs_sc, lt0) : (s_vs[lt0] * inv_vsm);
        const float vs1 = kFromReg ? __shfl_sync(0xFFFFFFFFu, my_vs_sc, lt0 + 1) : (s_vs[lt0 + 1] * inv_vsm);
        prefill_exp2_pack_sub(
            s0_l[ks_sub], s1_l[ks_sub], s2_l[ks_sub], s3_l[ks_sub],
            nm0, nm1, vh0, vh1, v0, v1, vs0, vs1, ps0, ps1, pr0[ks_sub], pr1[ks_sub]
        );
    }
    prefill_update_l_run(ps0, ps1, alpha0, alpha1, l_run0, l_run1);
    return tile_vs_sc;
}
// @section:end attn_prefill_helpers

// @section:begin attn_prefill_d64_none
struct PrefillFastNone {
    static constexpr bool kEnabled = false;
    template <typename Policy, typename QkMma, typename OutPtr>
    __device__ __forceinline__ static bool try_run(
        const int8_t*, const int8_t*, const int8_t*,
        const float*, const float*, const float*, OutPtr*,
        uint4*, float*, float*, float*, float*,
        int, int, int, int, int, int, float,
        int, int, int, int, int, int
    ) {
        return false;
    }
};
// @section:end attn_prefill_d64_none

// @section:begin attn_prefill_d64_fa2
struct PrefillFastD64 {
    static constexpr bool kEnabled = true;

    template <int kThreads, int kTileKv>
    __device__ __forceinline__ static void stage_kv_slot(
        uint4* __restrict__ s_k, uint4* __restrict__ s_v,
        float* __restrict__ s_ks, float* __restrict__ s_vs,
        const uint4* __restrict__ k_u4, const uint4* __restrict__ v_u4,
        const float* __restrict__ k_scales, const float* __restrict__ v_scales,
        size_t kv_head_off, int kv_b, int seq_kv, int tid
    ) {
        constexpr int kDU4 = 4;
        constexpr int kTot = kTileKv * kDU4;
        constexpr int kIt = (kTot + kThreads - 1) / kThreads;
        const int seq_max = max(0, seq_kv - 1);
#pragma unroll
        for (int it = 0; it < kIt; ++it) {
            const int idx = it * kThreads + tid;
            if (idx < kTot) {
                const int tk = idx >> 2;
                const int c = idx & 3;
                const int gt = kv_b + tk;
                const int gt_c = min(gt, seq_max);
                const int sz = (gt < seq_kv) ? 16 : 0;
                const size_t off = static_cast<size_t>(gt_c) * kDU4 + c;
                cp_async_cg_l2_16(smem_u32_addr(s_k + tk * kDU4 + (c ^ ((tk >> 1) & 3))), k_u4 + off, sz);
                cp_async_cg_l2_16(smem_u32_addr(s_v + tk * kDU4 + (c ^ ((tk >> 2) & 3))), v_u4 + off, sz);
            }
        }
        if (tid < kTileKv) {
            const int gt = kv_b + tid;
            s_ks[tid] = (gt < seq_kv) ? k_scales[kv_head_off + static_cast<size_t>(gt)] : 0.0f;
            s_vs[tid] = (gt < seq_kv) ? v_scales[kv_head_off + static_cast<size_t>(gt)] : 0.0f;
        }
    }

    __device__ __forceinline__ static void store_d64_f4(
        float* __restrict__ out_f32, int q_r, int q_tok, int seq_q, int tg,
        const float oa[8], const float ob[8], float inv_l
    ) {
        float4* out4 = reinterpret_cast<float4*>(out_f32 + (static_cast<size_t>(q_r) * static_cast<size_t>(seq_q) + q_tok) * 64);
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
            out4[dp * 4 + tg] = make_float4(oa[dp * 2] * inv_l, oa[dp * 2 + 1] * inv_l, ob[dp * 2] * inv_l, ob[dp * 2 + 1] * inv_l);
        }
    }

    template <typename Policy, typename QkMma>
    __device__ __forceinline__ static bool try_run(
        const int8_t* __restrict__ q_i8,
        const int8_t* __restrict__ k_i8,
        const int8_t* __restrict__ v_i8,
        const float* __restrict__ q_scales,
        const float* __restrict__ k_scales,
        const float* __restrict__ v_scales,
        // FP32_BOUNDARY(reason=host_boundary, proof=Attention prefill FP32 output [H_q, S_q, D] consumed by host/downstream; 4*H*S*D bytes)
        float* __restrict__ out_f32,
        uint4* __restrict__ s_pool_u4,
        float* __restrict__ s_ks0, float* __restrict__ s_ks1,
        float* __restrict__ s_vs0, float* __restrict__ s_vs1,
        int n_q_heads, int n_kv_heads, int gqa, int seq_q, int seq_kv, int head_dim, float inv_sqrt_d,
        int tid, int wid, int lane, int grp, int tg, int kv_h
    ) {
        if (head_dim != 64 || gqa < 1 || gqa > 4 || n_q_heads != n_kv_heads * gqa) {
            return false;
        }
        // FA2 warp-parallel-Q D=64 flash_i8: each warp owns 4 Q-tokens x gqa heads (M=16),
        // sharing ONE 2-stage cp.async KV tile (kTileKv=32|64), 4x LDSM.x4 K, 4x LDSM.MT88.4+PRMT V,
        // direct STG.128 output store (0 warp-merge barriers, 0 B STACK across sm_80..sm_120a).
        constexpr int kTileKv = Policy::kTileKv;
        constexpr int kD = 64;
        constexpr int kDW = kD / 4;
        constexpr int kDU4 = kDW / 4;
        constexpr int kWarps = Policy::kThreads / 32;
        constexpr int kQPerCta = kWarps * 4;
        constexpr int kHalves = kTileKv / 32;
        constexpr int kSlotU4 = kTileKv * kDU4;
        constexpr int32_t kF23Bias = 0x4B400000;
        constexpr float kNegF23 = -12582912.0f;
        const float log2e = __int_as_float(0x3FB8AA3B);

        uint4* s_k0 = s_pool_u4;
        uint4* s_k1 = s_pool_u4 + kSlotU4;
        uint4* s_v0 = s_pool_u4 + 2 * kSlotU4;
        uint4* s_v1 = s_pool_u4 + 3 * kSlotU4;

        const int mat = lane >> 3;
        const int lr = lane & 7;
        const int kv_h_c = min(kv_h, max(0, n_kv_heads - 1));
        const int q_h_base = kv_h_c * gqa;
        const int cta_q0 = static_cast<int>(blockIdx.x) * kQPerCta;
        const int w_q0 = cta_q0 + wid * 4;

        const int r_h0 = grp >> 2;
        const int r_h1 = r_h0 + 2;
        const int r_tok = grp & 3;
        const int q_tok = w_q0 + r_tok;
        const bool tok_ok = (q_tok < seq_q && kv_h < n_kv_heads);
        const int q_tok_c = min(q_tok, max(0, seq_q - 1));
        const int q_r0 = q_h_base + min(r_h0, gqa - 1);
        const int q_r1 = q_h_base + min(r_h1, gqa - 1);
        const bool valid0 = tok_ok && (r_h0 < gqa);
        const bool valid1 = tok_ok && (r_h1 < gqa);
        const int vis_end = tok_ok ? min(seq_kv, (seq_kv - seq_q) + q_tok + 1) : 0;
        const float scale_l2 = inv_sqrt_d * log2e;
        const float qs0_l2 = valid0 ? (q_scales[q_r0] * scale_l2) : 0.0f;
        const float qs1_l2 = valid1 ? (q_scales[q_r1] * scale_l2) : 0.0f;

        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(q_i8) + (static_cast<size_t>(q_r0) * static_cast<size_t>(seq_q) + q_tok_c) * kDW;
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(q_i8) + (static_cast<size_t>(q_r1) * static_cast<size_t>(seq_q) + q_tok_c) * kDW;
        const uint32_t qa0_0 = qp0[tg], qa0_1 = qp1[tg], qa0_2 = qp0[tg + 4], qa0_3 = qp1[tg + 4];
        const uint32_t qa1_0 = qp0[8 + tg], qa1_1 = qp1[8 + tg], qa1_2 = qp0[12 + tg], qa1_3 = qp1[12 + tg];

        float m_run0 = -1.0e30f, m_run1 = -1.0e30f;
        float l_run0 = 0.0f, l_run1 = 0.0f;
        float o0_a[8], o0_b[8], o1_a[8], o1_b[8];
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            o0_a[ds] = 0.0f;
            o0_b[ds] = 0.0f;
            o1_a[ds] = 0.0f;
            o1_b[ds] = 0.0f;
        }

        const size_t kv_head_off = static_cast<size_t>(kv_h_c) * static_cast<size_t>(seq_kv);
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_i8) + kv_head_off * kDU4;
        const uint4* v_u4 = reinterpret_cast<const uint4*>(v_i8) + kv_head_off * kDU4;
        const int cta_vis_end = min(seq_kv, (seq_kv - seq_q) + min(seq_q - 1, cta_q0 + kQPerCta - 1) + 1);
        const int n_tiles = (cta_vis_end > 0) ? ((cta_vis_end + kTileKv - 1) / kTileKv) : 0;
        const int w_vis_min = min(seq_kv, (seq_kv - seq_q) + w_q0 + 1);

        if (n_tiles > 0) {
            stage_kv_slot<Policy::kThreads, kTileKv>(s_k0, s_v0, s_ks0, s_vs0, k_u4, v_u4, k_scales, v_scales, kv_head_off, 0, seq_kv, tid);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        const int kr0 = ((mat >> 1) << 3) + lr;
        const int kr1 = 16 + kr0;
        const int kc0 = mat & 1;
        const int v_tk = ((mat >> 1) << 4) + ((lr >> 1) << 2) + ((mat & 1) << 1) + (lr & 1);
        const int v_sw = (v_tk >> 2) & 3;
        const int p_src = (grp << 2) | ((tg & 1) << 1);

        for (int st = 0; st < n_tiles; ++st) {
            const int cur = st & 1;
            const bool has_nxt = (st + 1 < n_tiles);
            if (has_nxt) {
                uint4* sk_n = cur ? s_k0 : s_k1;
                uint4* sv_n = cur ? s_v0 : s_v1;
                float* ks_n = cur ? s_ks0 : s_ks1;
                float* vs_n = cur ? s_vs0 : s_vs1;
                stage_kv_slot<Policy::kThreads, kTileKv>(sk_n, sv_n, ks_n, vs_n, k_u4, v_u4, k_scales, v_scales, kv_head_off, (st + 1) * kTileKv, seq_kv, tid);
                cp_async_commit();
            }
            const uint4* sk_c = cur ? s_k1 : s_k0;
            const uint4* sv_c = cur ? s_v1 : s_v0;
            const float* ks_c = cur ? s_ks1 : s_ks0;
            const float* vs_c = cur ? s_vs1 : s_vs0;
            const int kv_base = st * kTileKv;
            const bool full_tile = (kv_base + kTileKv <= w_vis_min);

            float my_vs = fabsf(vs_c[lane]);
            if constexpr (kHalves == 2) {
                my_vs = fmaxf(my_vs, fabsf(vs_c[32 + lane]));
            }
            const float vs_max = prefill_warp_vs_max(my_vs);
            const float inv_vsm = (vs_max > 0.0f) ? (254.9999f * fast_rcp_f32(vs_max)) : 0.0f;
            const float tile_vs_sc = vs_max * (1.0f / 255.0f);
            const float nd_vs = kNegF23 * tile_vs_sc;

            float s0_l[kHalves][4], s1_l[kHalves][4], s2_l[kHalves][4], s3_l[kHalves][4];
            float tm0 = -1.0e30f, tm1 = -1.0e30f;

#pragma unroll
            for (int hf = 0; hf < kHalves; ++hf) {
                const uint4* sk_h = sk_c + hf * 32 * kDU4;
                uint32_t kb_lo[4][2], kb_hi[4][2];
                ldmatrix_x4(kb_lo[0][0], kb_lo[0][1], kb_lo[1][0], kb_lo[1][1], smem_u32_addr(sk_h + kr0 * kDU4 + (kc0 ^ ((kr0 >> 1) & 3))));
                ldmatrix_x4(kb_hi[0][0], kb_hi[0][1], kb_hi[1][0], kb_hi[1][1], smem_u32_addr(sk_h + kr0 * kDU4 + ((kc0 + 2) ^ ((kr0 >> 1) & 3))));
                ldmatrix_x4(kb_lo[2][0], kb_lo[2][1], kb_lo[3][0], kb_lo[3][1], smem_u32_addr(sk_h + kr1 * kDU4 + (kc0 ^ ((kr1 >> 1) & 3))));
                ldmatrix_x4(kb_hi[2][0], kb_hi[2][1], kb_hi[3][0], kb_hi[3][1], smem_u32_addr(sk_h + kr1 * kDU4 + ((kc0 + 2) ^ ((kr1 >> 1) & 3))));
#pragma unroll
                for (int ks_sub = 0; ks_sub < 4; ++ks_sub) {
                    int32_t sc0 = kF23Bias, sc1 = kF23Bias, sc2 = kF23Bias, sc3 = kF23Bias;
                    QkMma::mma(sc0, sc1, sc2, sc3, qa0_0, qa0_1, qa0_2, qa0_3, kb_lo[ks_sub][0], kb_lo[ks_sub][1]);
                    QkMma::mma(sc0, sc1, sc2, sc3, qa1_0, qa1_1, qa1_2, qa1_3, kb_hi[ks_sub][0], kb_hi[ks_sub][1]);
                    const int lt0 = hf * 32 + ks_sub * 8 + tg * 2;
                    const float2 ksp = *reinterpret_cast<const float2*>(ks_c + lt0);
                    const float k0_0 = ksp.x * qs0_l2, k1_0 = ksp.y * qs0_l2;
                    const float k0_1 = ksp.x * qs1_l2, k1_1 = ksp.y * qs1_l2;
                    const bool v0 = full_tile || (kv_base + lt0 < vis_end);
                    const bool v1 = full_tile || (kv_base + lt0 + 1 < vis_end);
                    const float f0 = (valid0 && v0) ? fmaf(__int_as_float(sc0), k0_0, kNegF23 * k0_0) : -1.0e30f;
                    const float f1 = (valid0 && v1) ? fmaf(__int_as_float(sc1), k1_0, kNegF23 * k1_0) : -1.0e30f;
                    const float f2 = (valid1 && v0) ? fmaf(__int_as_float(sc2), k0_1, kNegF23 * k0_1) : -1.0e30f;
                    const float f3 = (valid1 && v1) ? fmaf(__int_as_float(sc3), k1_1, kNegF23 * k1_1) : -1.0e30f;
                    s0_l[hf][ks_sub] = f0;
                    s1_l[hf][ks_sub] = f1;
                    s2_l[hf][ks_sub] = f2;
                    s3_l[hf][ks_sub] = f3;
                    tm0 = fmaxf(tm0, fmaxf(f0, f1));
                    tm1 = fmaxf(tm1, fmaxf(f2, f3));
                }
            }

            float alpha0 = 0.0f, alpha1 = 0.0f;
            prefill_update_max_alpha<Policy::kUseHwEx2>(tm0, tm1, m_run0, m_run1, alpha0, alpha1);
            const float nm0 = m_run0;
            const float nm1 = m_run1;

            float ps0 = 0.0f, ps1 = 0.0f;
            uint32_t pa0[kHalves], pa1[kHalves], pa2[kHalves], pa3[kHalves];
#pragma unroll
            for (int hf = 0; hf < kHalves; ++hf) {
                uint32_t pr0[4], pr1[4];
#pragma unroll
                for (int ks_sub = 0; ks_sub < 4; ++ks_sub) {
                    const int lt0 = hf * 32 + ks_sub * 8 + tg * 2;
                    const bool v0 = full_tile || (kv_base + lt0 < vis_end);
                    const bool v1 = full_tile || (kv_base + lt0 + 1 < vis_end);
                    const float2 vsp = *reinterpret_cast<const float2*>(vs_c + lt0);
                    prefill_exp2_pack_sub<Policy::kUseHwEx2>(
                        s0_l[hf][ks_sub], s1_l[hf][ks_sub], s2_l[hf][ks_sub], s3_l[hf][ks_sub],
                        nm0, nm1, valid0, valid1, v0, v1, vsp.x * inv_vsm, vsp.y * inv_vsm,
                        ps0, ps1, pr0[ks_sub], pr1[ks_sub]
                    );
                }
                prefill_repack_p_imma_a(pr0, pr1, p_src, tg, pa0[hf], pa1[hf], pa2[hf], pa3[hf]);
            }
            prefill_update_l_run(ps0, ps1, alpha0, alpha1, l_run0, l_run1);

#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                int32_t ev0 = kF23Bias, ev1 = kF23Bias, ev2 = kF23Bias, ev3 = kF23Bias;
                int32_t od0 = kF23Bias, od1 = kF23Bias, od2 = kF23Bias, od3 = kF23Bias;
#pragma unroll
                for (int hf = 0; hf < kHalves; ++hf) {
                    uint32_t vr0, vr1, vr2, vr3;
                    ldmatrix_x4_trans(vr0, vr1, vr2, vr3, smem_u32_addr(sv_c + (hf * 32 + v_tk) * kDU4 + (dp ^ v_sw)));
                    const uint32_t vb0_ev = __byte_perm(vr0, vr1, 0x6420u);
                    const uint32_t vb1_ev = __byte_perm(vr2, vr3, 0x6420u);
                    const uint32_t vb0_od = __byte_perm(vr0, vr1, 0x7531u);
                    const uint32_t vb1_od = __byte_perm(vr2, vr3, 0x7531u);
                    mma_u8s8_m16n8k32(ev0, ev1, ev2, ev3, pa0[hf], pa1[hf], pa2[hf], pa3[hf], vb0_ev, vb1_ev, ev0, ev1, ev2, ev3);
                    mma_u8s8_m16n8k32(od0, od1, od2, od3, pa0[hf], pa1[hf], pa2[hf], pa3[hf], vb0_od, vb1_od, od0, od1, od2, od3);
                }
                o0_a[dp * 2] = fmaf(o0_a[dp * 2], alpha0, fmaf(__int_as_float(ev0), tile_vs_sc, nd_vs));
                o0_b[dp * 2] = fmaf(o0_b[dp * 2], alpha0, fmaf(__int_as_float(ev1), tile_vs_sc, nd_vs));
                o1_a[dp * 2] = fmaf(o1_a[dp * 2], alpha1, fmaf(__int_as_float(ev2), tile_vs_sc, nd_vs));
                o1_b[dp * 2] = fmaf(o1_b[dp * 2], alpha1, fmaf(__int_as_float(ev3), tile_vs_sc, nd_vs));
                o0_a[dp * 2 + 1] = fmaf(o0_a[dp * 2 + 1], alpha0, fmaf(__int_as_float(od0), tile_vs_sc, nd_vs));
                o0_b[dp * 2 + 1] = fmaf(o0_b[dp * 2 + 1], alpha0, fmaf(__int_as_float(od1), tile_vs_sc, nd_vs));
                o1_a[dp * 2 + 1] = fmaf(o1_a[dp * 2 + 1], alpha1, fmaf(__int_as_float(od2), tile_vs_sc, nd_vs));
                o1_b[dp * 2 + 1] = fmaf(o1_b[dp * 2 + 1], alpha1, fmaf(__int_as_float(od3), tile_vs_sc, nd_vs));
            }
            if (has_nxt) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        const float inv0 = (l_run0 > 0.0f) ? fast_rcp_f32(l_run0) : 0.0f;
        const float inv1 = (l_run1 > 0.0f) ? fast_rcp_f32(l_run1) : 0.0f;
        if (valid0) store_d64_f4(out_f32, q_r0, q_tok, seq_q, tg, o0_a, o0_b, inv0);
        if (valid1) store_d64_f4(out_f32, q_r1, q_tok, seq_q, tg, o1_a, o1_b, inv1);
        return true;
    }
};
// @section:end attn_prefill_d64_fa2

// @section:begin attn_prefill_core
template <typename Policy, int Mode, typename QkMma, typename OutWriter, typename FastOp>
__device__ __forceinline__ void attn_prefill_impl(
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8,
    const float* __restrict__ q_scales,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    typename OutWriter::PtrT* __restrict__ d_out0,
    uint16_t* __restrict__ d_out_scales,
    int n_q_heads,
    int n_kv_heads,
    int seq_q,
    int seq_kv,
    int head_dim,
    int window_size,
    int rope_dim,
    float inv_sqrt_d
) {
    // Mode: 0 = flash_i8 (causal), 1 = swa_i8 (causal + sliding window),
    //       2 = mla_i8 (split latent D_c = head_dim - rope_dim + decoupled rope suffix; outputs D_c, zeros tail),
    //       3 = flash_s4 (packed s4 Q/K via IMMA.16864.S4, sm_80..sm_89 only, head_dim % 64 == 0, v_i8 stays int8).
    constexpr int kTileKv = 32;
    constexpr int kMaxD = Policy::kHeadDim;
    constexpr int kMaxKW = kMaxD / 4;
    constexpr int kKStride = kMaxKW + 8;
    constexpr int kVtStrideQ4 = kTileKv / 4;
    constexpr int kMaxDSlices = kMaxD / 8;
    constexpr bool kHasPackedD64 = (FastOp::kEnabled && !OutWriter::kIsI8 && Mode == 0 && kMaxD == 64 && (Policy::kThreads == 128 || Policy::kThreads == 256));
    constexpr int kBaseKU4 = (kTileKv * kKStride + 3) / 4;
    constexpr int kBaseVtU4 = (kMaxD / 4) * kVtStrideQ4;
    constexpr int kFastU4 = 4 * Policy::kTileKv * 4;
    constexpr int kSharedU4 = kHasPackedD64 ? (kFastU4 > (kBaseKU4 + kBaseVtU4) ? kFastU4 : (kBaseKU4 + kBaseVtU4)) : (kBaseKU4 + kBaseVtU4);

    __shared__ uint4 s_pool_u4[kSharedU4];
    __shared__ float s_ks[64];
    __shared__ float s_vs[64];
    __shared__ float s_ks1[64];
    __shared__ float s_vs1[64];

    const int kv_h = static_cast<int>(blockIdx.y);
    int gqa = 1;
    {
        const int den_kv = max(1, n_kv_heads);
        if (den_kv == 1) {
            gqa = max(1, n_q_heads);
        } else if ((den_kv & (den_kv - 1)) == 0) {
            int sh = 0;
#pragma unroll 1
            for (int b = den_kv; b > 1; b >>= 1) ++sh;
            gqa = max(1, n_q_heads >> sh);
        } else {
            int acc = den_kv;
            int q = 1;
#pragma unroll 1
            while (acc + den_kv <= n_q_heads) {
                acc += den_kv;
                ++q;
            }
            gqa = q;
        }
    }

    const int tid = static_cast<int>(threadIdx.x);
    constexpr int n_thr = Policy::kThreads;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int warps_cta = n_thr >> 5;

    if constexpr (kHasPackedD64) {
        if (FastOp::template try_run<Policy, QkMma>(
                q_i8, k_i8, v_i8, q_scales, k_scales, v_scales, d_out0,
                s_pool_u4, s_ks, s_ks1, s_vs, s_vs1,
                n_q_heads, n_kv_heads, gqa, seq_q, seq_kv, head_dim, inv_sqrt_d,
                tid, wid, lane, grp, tg, kv_h)) {
            return;
        }
    }

    uint32_t (*s_k)[kKStride] = reinterpret_cast<uint32_t (*)[kKStride]>(s_pool_u4);
    uint4 (*s_vt)[kVtStrideQ4] = reinterpret_cast<uint4 (*)[kVtStrideQ4]>(s_pool_u4 + kBaseKU4);
    const int kv_h_c = min(kv_h, max(0, n_kv_heads - 1));
    const int q_h_base = kv_h_c * gqa;
    const int qk_words = (Mode == 3) ? (head_dim >> 3) : (head_dim >> 2);
    const int v_words = head_dim >> 2;
    const int d_nope = (Mode == 2 && rope_dim > 0 && rope_dim < head_dim) ? (head_dim - rope_dim) : head_dim;
    const int d_nope_w = d_nope >> 2;
    const int n_d_slices = min(kMaxDSlices, (d_nope + 7) >> 3);
    const uint32_t* k_head_p = reinterpret_cast<const uint32_t*>(k_i8) + static_cast<size_t>(kv_h_c) * static_cast<size_t>(seq_kv) * static_cast<size_t>(qk_words);
    const uint32_t* v_head_p = reinterpret_cast<const uint32_t*>(v_i8) + static_cast<size_t>(kv_h_c) * static_cast<size_t>(seq_kv) * static_cast<size_t>(v_words);
    const float* ks_head = k_scales + static_cast<size_t>(kv_h_c) * static_cast<size_t>(seq_kv);
    const float* vs_head = v_scales + static_cast<size_t>(kv_h_c) * static_cast<size_t>(seq_kv);
    const int d_vt_words = (d_nope + 3) >> 2;
    const int q_r0 = q_h_base + min(grp, gqa - 1);
    const int q_r1 = q_h_base + min(grp + 8, gqa - 1);

    // Unified 4*warps_cta Q-token CTA geometry across FA2 fast path and general fallback.
    const int cta_q_base = static_cast<int>(blockIdx.x) * (warps_cta * 4);
#pragma unroll 1
    for (int q_sub = 0; q_sub < 4; ++q_sub) {
    const int q_base = cta_q_base + q_sub * warps_cta;
    if (q_base >= seq_q) break;
    const int q_tok = q_base + wid;
    const bool q_ok = (q_tok < seq_q && kv_h < n_kv_heads);
    const int q_tok_c = min(q_tok, max(0, seq_q - 1));

    // CTA-uniform visibility range so all warps hit every __syncthreads() together (BAN-10).
    const int q_end_cta = min(seq_q - 1, q_base + warps_cta - 1);
    const int cta_vis_end = min(seq_kv, (seq_kv - seq_q) + q_end_cta + 1);
    const int q_start_ve = min(seq_kv, (seq_kv - seq_q) + q_base + 1);
    const int cta_vis_start = (Mode == 1 && window_size > 0) ? max(0, q_start_ve - window_size) : 0;

    const int vis_end = q_ok ? min(seq_kv, (seq_kv - seq_q) + q_tok + 1) : 0;
    const int vis_start = (Mode == 1 && window_size > 0) ? max(0, vis_end - window_size) : 0;

    const bool valid_h0 = q_ok && (grp < gqa);
    const bool valid_h1 = q_ok && (grp + 8 < gqa);
    const float qs0 = valid_h0 ? (q_scales[q_r0] * inv_sqrt_d * __int_as_float(0x3FB8AA3B)) : 0.0f;
    const float qs1 = valid_h1 ? (q_scales[q_r1] * inv_sqrt_d * __int_as_float(0x3FB8AA3B)) : 0.0f;
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(q_i8) + (static_cast<size_t>(q_r0) * static_cast<size_t>(seq_q) + q_tok_c) * static_cast<size_t>(qk_words);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(q_i8) + (static_cast<size_t>(q_r1) * static_cast<size_t>(seq_q) + q_tok_c) * static_cast<size_t>(qk_words);

    float m_run0 = -1.0e30f, m_run1 = -1.0e30f;
    float l_run0 = 0.0f, l_run1 = 0.0f;
    float o0_a[kMaxDSlices], o0_b[kMaxDSlices];
    float o1_a[kMaxDSlices], o1_b[kMaxDSlices];
#pragma unroll
    for (int s = 0; s < kMaxDSlices; ++s) {
        o0_a[s] = 0.0f;
        o0_b[s] = 0.0f;
        o1_a[s] = 0.0f;
        o1_b[s] = 0.0f;
    }

    const int n_kv_tiles = (cta_vis_end > cta_vis_start) ? ((cta_vis_end - cta_vis_start + kTileKv - 1) / kTileKv) : 0;

    for (int ti = 0; ti < n_kv_tiles; ++ti) {
        const int kv_base = cta_vis_start + ti * kTileKv;
        // 1. Cooperative SMEM load of K tile [32, qk_words] (8 contiguous words = 32 B = 1.00x coalesced, 0 write/read BC).
        const int k_tasks = kTileKv * qk_words;
        for (int idx = tid; idx < k_tasks; idx += n_thr) {
            const int tk = (idx >> 3) & 31;
            const int dw = ((idx >> 8) << 3) + (idx & 7);
            const int gt = kv_base + tk;
            s_k[tk][dw ^ (tk & 4)] = (gt < seq_kv) ? k_head_p[static_cast<size_t>(gt) * static_cast<size_t>(qk_words) + dw] : 0u;
        }
        if (tid < kTileKv) {
            const int gt = kv_base + tid;
            const bool in_b = (gt < seq_kv);
            s_ks[tid] = in_b ? ks_head[gt] : 0.0f;
            s_vs[tid] = in_b ? vs_head[gt] : 0.0f;
        }
        // 2. Coalesced warp load (8 words x 4 tokens = 1.00x, 0 div/I2F) + __shfl_sync 4x4 PRMT transpose -> rot3-swizzled STS.128 (0 BC).
        for (int kv_w = wid; kv_w < (kTileKv / 4); kv_w += warps_cta) {
            for (int d_blk = 0; d_blk < d_vt_words; d_blk += 8) {
                const int sub_d = lane & 7;
                const int sub_r = (lane >> 3) & 3;
                const int d_w = d_blk + sub_d;
                const int gt = kv_base + kv_w * 4 + sub_r;
                const uint32_t v_val = (gt < seq_kv && d_w < d_vt_words)
                    ? v_head_p[static_cast<size_t>(gt) * static_cast<size_t>(v_words) + d_w]
                    : 0u;
                const uint4 vt_q = transpose_4x4_u8_warp(v_val, sub_d);
                if (sub_r == 0 && d_w < d_vt_words) {
                    s_vt[d_w][kv_w ^ prefill_vt_rot3(d_w)] = vt_q;
                }
            }
        }
        __syncthreads();

        // 3. Per-tile QK^T across 4 sub-blocks of 8 KV tokens (32 tokens total).
        float s0_l[4], s1_l[4], s2_l[4], s3_l[4];
        float tm0 = -1.0e30f, tm1 = -1.0e30f;
        const float vs_max = prefill_warp_vs_max(s_vs[lane]);

#pragma unroll
        for (int ks_sub = 0; ks_sub < 4; ++ks_sub) {
            const int tk_row = ks_sub * 8 + grp;
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            if constexpr (Mode == 2) {
                // Split MLA latent [0..d_nope_w) and decoupled RoPE suffix [d_nope_w..qk_words) (no extra rn0..rn3 regs).
                for (int dw = 0; dw < d_nope_w; dw += 8) {
                    const bool m0 = (dw + tg < d_nope_w);
                    const bool m1 = (dw + tg + 4 < d_nope_w);
                    const uint32_t a0 = m0 ? qp0[dw + tg] : 0u;
                    const uint32_t a1 = m0 ? qp1[dw + tg] : 0u;
                    const uint32_t a2 = m1 ? qp0[dw + tg + 4] : 0u;
                    const uint32_t a3 = m1 ? qp1[dw + tg + 4] : 0u;
                    const uint32_t b0 = m0 ? s_k[tk_row][(dw + tg) ^ (tk_row & 4)] : 0u;
                    const uint32_t b1 = m1 ? s_k[tk_row][(dw + tg + 4) ^ (tk_row & 4)] : 0u;
                    QkMma::mma(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
                }
                const int rope_w = qk_words - d_nope_w;
                for (int dw = 0; dw < rope_w; dw += 8) {
                    const bool m0 = (dw + tg < rope_w);
                    const bool m1 = (dw + tg + 4 < rope_w);
                    const int idx0 = d_nope_w + dw + tg;
                    const int idx1 = idx0 + 4;
                    const uint32_t a0 = m0 ? qp0[idx0] : 0u;
                    const uint32_t a1 = m0 ? qp1[idx0] : 0u;
                    const uint32_t a2 = m1 ? qp0[idx1] : 0u;
                    const uint32_t a3 = m1 ? qp1[idx1] : 0u;
                    const uint32_t b0 = m0 ? s_k[tk_row][idx0 ^ (tk_row & 4)] : 0u;
                    const uint32_t b1 = m1 ? s_k[tk_row][idx1 ^ (tk_row & 4)] : 0u;
                    QkMma::mma(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
                }
            } else {
                for (int dw = 0; dw < qk_words; dw += 8) {
                    const uint32_t a0 = qp0[dw + tg];
                    const uint32_t a1 = qp1[dw + tg];
                    const uint32_t a2 = qp0[dw + tg + 4];
                    const uint32_t a3 = qp1[dw + tg + 4];
                    const uint32_t b0 = s_k[tk_row][(dw + tg) ^ (tk_row & 4)];
                    const uint32_t b1 = s_k[tk_row][(dw + tg + 4) ^ (tk_row & 4)];
                    QkMma::mma(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
                }
            }
            const int lt0 = ks_sub * 8 + tg * 2;
            const int c_n0 = kv_base + lt0;
            const int c_n1 = c_n0 + 1;
            const bool v0 = (c_n0 >= vis_start && c_n0 < vis_end);
            const bool v1 = (c_n1 >= vis_start && c_n1 < vis_end);
            const float ks0 = s_ks[lt0];
            const float ks1 = s_ks[lt0 + 1];
            s0_l[ks_sub] = (valid_h0 && v0) ? (static_cast<float>(sc0) * qs0 * ks0) : -1.0e30f;
            s1_l[ks_sub] = (valid_h0 && v1) ? (static_cast<float>(sc1) * qs0 * ks1) : -1.0e30f;
            s2_l[ks_sub] = (valid_h1 && v0) ? (static_cast<float>(sc2) * qs1 * ks0) : -1.0e30f;
            s3_l[ks_sub] = (valid_h1 && v1) ? (static_cast<float>(sc3) * qs1 * ks1) : -1.0e30f;
            tm0 = fmaxf(tm0, fmaxf(s0_l[ks_sub], s1_l[ks_sub]));
            tm1 = fmaxf(tm1, fmaxf(s2_l[ks_sub], s3_l[ks_sub]));
        }

        // 4. Online softmax + 0-SMEM u8 probability pack folded with per-tile v_scales / vs_max.
        const float inv_vsm = (vs_max > 0.0f) ? (254.9999f * fast_rcp_f32(vs_max)) : 0.0f;
        float alpha0 = 0.0f, alpha1 = 0.0f;
        uint32_t pr0[4], pr1[4];
        const float tile_vs_sc = prefill_softmax_pack_tile<false>(
            s0_l, s1_l, s2_l, s3_l, m_run0, m_run1, l_run0, l_run1, tm0, tm1,
            inv_vsm, vs_max * (1.0f / 255.0f), 0.0f, s_vs, kv_base, vis_start, vis_end, false, valid_h0, valid_h1, tg, pr0, pr1, alpha0, alpha1
        );

        // 5. Repack P fragments into IMMA.16832.U8.S8 operand A purely in registers (0 SMEM).
        const int p_src = (grp << 2) | ((tg & 1) << 1);
        uint32_t pa0, pa1, pa2, pa3;
        prefill_repack_p_imma_a(pr0, pr1, p_src, tg, pa0, pa1, pa2, pa3);

        // 6. Real Tensor Core P @ V via IMMA.16832.U8.S8 over SMEM-transposed s_vt (0 BC, 0 I2FP).
        const float nd_vs = -12582912.0f * tile_vs_sc;
        const uint32_t* s_vt_u32 = reinterpret_cast<const uint32_t*>(s_vt);
        for (int ds = 0; ds < n_d_slices; ++ds) {
            const int d_col = ds * 8 + grp;
            prefill_pv_imma_step(s_vt_u32, d_col, d_col < d_nope, tg, pa0, pa1, pa2, pa3,
                                 tile_vs_sc, nd_vs, alpha0, alpha1, o0_a[ds], o0_b[ds], o1_a[ds], o1_b[ds]);
        }
        __syncthreads();
    }

    // 7. Stage normalized latent output [0..d_nope) through free s_k (0 extra SMEM, 0-BC stride = 8 mod 32 + bit-0 XOR)
    //    for coalesced STG.E global writes, and zero [d_nope..head_dim) for MLA.
    const float inv_l0 = (l_run0 > 0.0f) ? fast_rcp_f32(l_run0) : 0.0f;
    const float inv_l1 = (l_run1 > 0.0f) ? fast_rcp_f32(l_run1) : 0.0f;
    float* s_out = reinterpret_cast<float*>(s_k);
    const int out_stride = d_nope + ((8 - (d_nope & 31)) & 31);
    for (int w_ep = 0; w_ep < warps_cta; ++w_ep) {
        const int ep_q_tok = q_base + w_ep;
        const bool ep_tok_ok = (ep_q_tok < seq_q && kv_h < n_kv_heads);
        for (int hf = 0; hf < 2; ++hf) {
            const int h_off = hf * 8;
            if (wid == w_ep) {
                const bool vh = (hf == 0) ? valid_h0 : valid_h1;
                const float inv_lh = (hf == 0) ? inv_l0 : inv_l1;
                const int wr_xor = (grp >> 2) & 1;
                if (vh) {
                    for (int ds = 0; ds < n_d_slices; ++ds) {
                        const int c0 = ds * 8 + tg * 2;
                        const float va = (hf == 0) ? o0_a[ds] : o1_a[ds];
                        const float vb = (hf == 0) ? o0_b[ds] : o1_b[ds];
                        if (c0 < d_nope) s_out[grp * out_stride + (c0 ^ wr_xor)] = va * inv_lh;
                        if (c0 + 1 < d_nope) s_out[grp * out_stride + ((c0 + 1) ^ wr_xor)] = vb * inv_lh;
                    }
                }
            }
            __syncthreads();
            if (ep_tok_ok) {
                for (int hr = wid; hr < 8; hr += warps_cta) {
                    const int gh = h_off + hr;
                    if (gh < gqa) {
                        const int rd_xor = (hr >> 2) & 1;
                        const size_t row_idx = static_cast<size_t>(q_h_base + gh) * static_cast<size_t>(seq_q) + static_cast<size_t>(ep_q_tok);
                        OutWriter::store_row(s_out + hr * out_stride, rd_xor, row_idx, d_nope, head_dim, lane, d_out0, d_out_scales);
                    }
                }
            }
            __syncthreads();
        }
    }
    }
}
// @section:end attn_prefill_core

}  // namespace gpu_triage_cg
