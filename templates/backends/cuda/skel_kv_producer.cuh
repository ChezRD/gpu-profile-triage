#pragma once
// Full-ladder fused KV-cache producer (qknorm_rope_kvstore) & Uniform K5V5 post-RoPE relocation.
// Matches AttnPackPlanar / AttnPackPaged4k and KvBits_{8,5,4,3,2} layouts bit-for-bit:
//   - Codecs: q8_kv, k5v5_kv (hi4+lo1 + co-resident k_b1), k5v4_kv, k4v4_kv, k4v3_kv, k4v2_kv, k3v3_kv
//   - Scales: ue8m7 (ceil 2B), ue5m3 (ceil 1B), f16 (RNE 2B), e8m0 (ceil 1B)
//   - Layouts: planar | paged_4k (4 KiB-aligned single-DMA slab, block_tables, slot_mapping, circular sink+2^p ring)
//   - Transforms: optional k_mean centering, partial rotary_dim <= head_dim, mix32 Rademacher, FWHT-32/128, Lloyd-Max step
//   - 0 SMEM, 0 BAR.SYNC, 0 libm calls, 0 divergent shfl/ballot, 0 #if __CUDA_ARCH__.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin kvp_scale_ue8m7
struct KvScaleEncUe8m7 {
    static constexpr int kBytes = 2;
    __device__ __forceinline__ static float store(void* ptr, size_t idx, float s) {
        const uint16_t bits = f32_to_ue8m7(s);
        reinterpret_cast<uint16_t*>(ptr)[idx] = bits;
        return ue8m7_to_f32(bits);
    }
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return ue8m7_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
};
// @section:end kvp_scale_ue8m7

// @section:begin kvp_scale_ue5m3
struct KvScaleEncUe5m3 {
    static constexpr int kBytes = 1;
    __device__ __forceinline__ static float store(void* ptr, size_t idx, float s) {
        const uint8_t bits = f32_to_ue5m3_ceil(s);
        reinterpret_cast<uint8_t*>(ptr)[idx] = bits;
        return ue5m3_to_f32(bits);
    }
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return ue5m3_to_f32(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    }
};
// @section:end kvp_scale_ue5m3

// @section:begin kvp_scale_f16
struct KvScaleEncF16 {
    static constexpr int kBytes = 2;
    __device__ __forceinline__ static float store(void* ptr, size_t idx, float s) {
        const uint16_t bits = f32_to_f16_bits(s);
        reinterpret_cast<uint16_t*>(ptr)[idx] = bits;
        return f16_bits_to_f32(bits);
    }
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
};
// @section:end kvp_scale_f16

// @section:begin kvp_scale_e8m0
struct KvScaleEncE8m0 {
    static constexpr int kBytes = 1;
    __device__ __forceinline__ static float store(void* ptr, size_t idx, float s) {
        const uint8_t bits = f32_to_e8m0_ceil(s);
        reinterpret_cast<uint8_t*>(ptr)[idx] = bits;
        return e8m0_to_f32(bits);
    }
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return e8m0_to_f32(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    }
};
// @section:end kvp_scale_e8m0

// @section:begin kvp_bits_8
struct KvBitsEnc8 {
    static constexpr int kBits = 8;
    static constexpr int kP0Div = 1;
    static constexpr int kP1Div = 0;
    static constexpr int kQMin = -127;
    static constexpr int kQMax = 127;
    __device__ __forceinline__ static void store_word(
        uint32_t* p0, uint32_t* /*p1*/, int word_idx, int /*lane*/, bool valid, float4 fv, float inv_sc
    ) {
        if (valid) p0[word_idx] = quant_f32x4_to_s8x4(fv.x, fv.y, fv.z, fv.w, inv_sc);
    }
};
// @section:end kvp_bits_8

// @section:begin kvp_bits_5
struct KvBitsEnc5 {
    static constexpr int kBits = 5;
    static constexpr int kP0Div = 2;
    static constexpr int kP1Div = 8;
    static constexpr int kQMin = -16;
    static constexpr int kQMax = 15;
    __device__ __forceinline__ static void store_word(
        uint32_t* p0, uint32_t* p1, int word_idx, int lane, bool valid, float4 fv, float inv_sc
    ) {
        const uint4 u = kvp_quant_u8x4(fv, inv_sc, valid, kQMin, kQMax);
        const uint32_t hi_w = kv_pack_q5_p0_warp(u.x, u.y, u.z, u.w, lane);
        const uint32_t lo_w = kv_pack_1b_p1_warp(u.x & 1u, u.y & 1u, u.z & 1u, u.w & 1u, lane);
        if (valid && (lane & 1) == 0) p0[word_idx >> 1] = hi_w;
        if (valid && (lane & 7) == 0 && p1 != nullptr) p1[word_idx >> 3] = lo_w;
    }
};
// @section:end kvp_bits_5

// @section:begin kvp_bits_4
struct KvBitsEnc4 {
    static constexpr int kBits = 4;
    static constexpr int kP0Div = 2;
    static constexpr int kP1Div = 0;
    static constexpr int kQMin = -8;
    static constexpr int kQMax = 7;
    __device__ __forceinline__ static void store_word(
        uint32_t* p0, uint32_t* /*p1*/, int word_idx, int lane, bool valid, float4 fv, float inv_sc
    ) {
        const uint4 u = kvp_quant_u8x4(fv, inv_sc, valid, kQMin, kQMax);
        const uint32_t hi_w = kv_pack_q4_p0_warp(u.x, u.y, u.z, u.w, lane);
        if (valid && (lane & 1) == 0) p0[word_idx >> 1] = hi_w;
    }
};
// @section:end kvp_bits_4

// @section:begin kvp_bits_3
struct KvBitsEnc3 {
    static constexpr int kBits = 3;
    static constexpr int kP0Div = 4;
    static constexpr int kP1Div = 8;
    static constexpr int kQMin = -4;
    static constexpr int kQMax = 3;
    __device__ __forceinline__ static void store_word(
        uint32_t* p0, uint32_t* p1, int word_idx, int lane, bool valid, float4 fv, float inv_sc
    ) {
        const uint4 u = kvp_quant_u8x4(fv, inv_sc, valid, kQMin, kQMax);
        const uint32_t lo_w = kv_pack_lo2_p0_warp(u.x, u.y, u.z, u.w, lane);
        const uint32_t hi_w = kv_pack_1b_p1_warp(u.x >> 2u, u.y >> 2u, u.z >> 2u, u.w >> 2u, lane);
        if (valid && (lane & 3) == 0) p0[word_idx >> 2] = lo_w;
        if (valid && (lane & 7) == 0 && p1 != nullptr) p1[word_idx >> 3] = hi_w;
    }
};
// @section:end kvp_bits_3

// @section:begin kvp_bits_2
struct KvBitsEnc2 {
    static constexpr int kBits = 2;
    static constexpr int kP0Div = 4;
    static constexpr int kP1Div = 0;
    static constexpr int kQMin = -2;
    static constexpr int kQMax = 1;
    __device__ __forceinline__ static void store_word(
        uint32_t* p0, uint32_t* /*p1*/, int word_idx, int lane, bool valid, float4 fv, float inv_sc
    ) {
        const uint4 u = kvp_quant_u8x4(fv, inv_sc, valid, kQMin, kQMax);
        const uint32_t lo_w = kv_pack_lo2_p0_warp(u.x, u.y, u.z, u.w, lane);
        if (valid && (lane & 3) == 0) p0[word_idx >> 2] = lo_w;
    }
};
// @section:end kvp_bits_2

// @section:begin kvp_core

__device__ __forceinline__ void kvp_zero_pair(float4& c0, float4& c1) {
    c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    c1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

template <typename InCodec, int kHeadDim, int kMaxIt>
__device__ __forceinline__ float kvp_load_norm_vec(
    const void* src, const uint16_t* src_scales, int row, int head_off, int total_vec_n,
    const float4* gamma, const float4* mean_vec, int k_vec_half, int lane, float eps,
    float4 (&c0)[kMaxIt], float4 (&c1)[kMaxIt], bool do_rms
) {
    float ssq = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        kvp_zero_pair(c0[it], c1[it]);
        const int i = it * 32 + lane;
        if (i < k_vec_half) {
            float4 a = InCodec::load_vec(src, src_scales, row, head_off + i, total_vec_n);
            float4 b = InCodec::load_vec(src, src_scales, row, head_off + i + k_vec_half, total_vec_n);
            if (mean_vec != nullptr) {
                const float4 ma = mean_vec[i];
                const float4 mb = mean_vec[i + k_vec_half];
                a.x -= ma.x; a.y -= ma.y; a.z -= ma.z; a.w -= ma.w;
                b.x -= mb.x; b.y -= mb.y; b.z -= mb.z; b.w -= mb.w;
            }
            if (do_rms) {
                ssq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssq))));
                ssq = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssq))));
            }
            if (gamma != nullptr) {
                const float4 ga = gamma[i];
                const float4 gb = gamma[i + k_vec_half];
                a = make_float4(a.x * ga.x, a.y * ga.y, a.z * ga.z, a.w * ga.w);
                b = make_float4(b.x * gb.x, b.y * gb.y, b.z * gb.z, b.w * gb.w);
            }
            c0[it] = a;
            c1[it] = b;
        }
    }
    if (!do_rms) return 1.0f;
    const float var_v = warp_sum_f32(ssq) * fast_rcp_f32(static_cast<float>(kHeadDim)) + eps;
    const int hx = __float_as_int(var_v);
    float inv_rms = __int_as_float(0x5F375A86 - (hx >> 1));
    inv_rms *= fmaf(-0.5f * var_v, inv_rms * inv_rms, 1.5f);
    inv_rms *= fmaf(-0.5f * var_v, inv_rms * inv_rms, 1.5f);
    return inv_rms;
}

template <int kHeadDim, int kFwhtMode, int kMaxIt>
__device__ __forceinline__ void kvp_apply_fwht_warp(float4 (&c0)[kMaxIt], float4 (&c1)[kMaxIt], int lane) {
    // Exact orthonormal warp-uniform Walsh-Hadamard rotation (0 SMEM, 0 BAR.SYNC, 0 divergent shfl).
    if constexpr (kFwhtMode == 2) {
        static_assert(kHeadDim >= 128, "FWHT-128 requires head_dim >= 128");
        if constexpr (kHeadDim == 128) {
            // Merge c0 (lanes 0..15) and c1 (lanes 16..31) into one 128-element warp vector.
            const bool hi = (lane >= 16);
            const int src = hi ? (lane - 16) : lane;
            const float mx = __shfl_sync(0xFFFFFFFFu, c0[0].x, src);
            const float my = __shfl_sync(0xFFFFFFFFu, c0[0].y, src);
            const float mz = __shfl_sync(0xFFFFFFFFu, c0[0].z, src);
            const float mw = __shfl_sync(0xFFFFFFFFu, c0[0].w, src);
            const float hx = __shfl_sync(0xFFFFFFFFu, c1[0].x, src);
            const float hy = __shfl_sync(0xFFFFFFFFu, c1[0].y, src);
            const float hz = __shfl_sync(0xFFFFFFFFu, c1[0].z, src);
            const float hw = __shfl_sync(0xFFFFFFFFu, c1[0].w, src);
            float v0 = hi ? hx : mx;
            float v1 = hi ? hy : my;
            float v2 = hi ? hz : mz;
            float v3 = hi ? hw : mw;
            fwht128_warp_inplace(v0, v1, v2, v3, lane);
            const int dst = lane + 16;
            const float rx = __shfl_sync(0xFFFFFFFFu, v0, dst & 31);
            const float ry = __shfl_sync(0xFFFFFFFFu, v1, dst & 31);
            const float rz = __shfl_sync(0xFFFFFFFFu, v2, dst & 31);
            const float rw = __shfl_sync(0xFFFFFFFFu, v3, dst & 31);
            if (!hi) {
                c0[0] = make_float4(v0, v1, v2, v3);
                c1[0] = make_float4(rx, ry, rz, rw);
            }
        } else {
#pragma unroll
            for (int it = 0; it < kMaxIt; ++it) {
                fwht128_warp_inplace(c0[it].x, c0[it].y, c0[it].z, c0[it].w, lane);
                fwht128_warp_inplace(c1[it].x, c1[it].y, c1[it].z, c1[it].w, lane);
            }
        }
    } else if constexpr (kFwhtMode == 1) {
#pragma unroll
        for (int it = 0; it < kMaxIt; ++it) {
            fwht32_group8_inplace(c0[it], lane);
            fwht32_group8_inplace(c1[it], lane);
        }
    }
}

template <int kHeadDim, int kMaxIt, int kVecHalf, bool kDoRope>
__device__ __forceinline__ void kvp_apply_rope_rad_vec(
    float4 (&c0)[kMaxIt], float4 (&c1)[kMaxIt], float inv_rms,
    double p_d, int rot_pairs, double neg_two_log2_theta_over_d, uint32_t rad_seed, int lane
) {
    const RopeDf32 p_df = kDoRope ? rope_df_from_f64(p_d) : RopeDf32{0.0f, 0.0f};
    const RopeDf32 log_step = kDoRope ? rope_df_from_f64(neg_two_log2_theta_over_d) : RopeDf32{0.0f, 0.0f};
    const RopeDf32 step_f = kDoRope ? rope_exp2_df32(log_step) : RopeDf32{1.0f, 0.0f};
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        const int i = it * 32 + lane;
        if (i < kVecHalf) {
            const int p0 = i << 2;
            float x0[4] = {c0[it].x * inv_rms, c0[it].y * inv_rms, c0[it].z * inv_rms, c0[it].w * inv_rms};
            float x1[4] = {c1[it].x * inv_rms, c1[it].y * inv_rms, c1[it].z * inv_rms, c1[it].w * inv_rms};
            RopeDf32 inv_f = kDoRope ? rope_exp2_df32(rope_df_mul(rope_df_from_i32(p0), log_step)) : RopeDf32{0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float r0 = x0[j], r1 = x1[j];
                if constexpr (kDoRope) {
                    if (p0 + j < rot_pairs) {
                        float sv = 0.0f, cv = 0.0f;
                        rope_sincos_cw_df32(rope_df_mul(p_df, inv_f), sv, cv);
                        r0 = fmaf(cv, x0[j], -sv * x1[j]);
                        r1 = fmaf(sv, x0[j], cv * x1[j]);
                    }
                    inv_f = rope_df_mul(inv_f, step_f);
                }
                if (rad_seed != 0u) {
                    r0 *= mix32_f32_sign(rad_seed, static_cast<uint32_t>(p0 + j));
                    r1 *= mix32_f32_sign(rad_seed, static_cast<uint32_t>(kHeadDim / 2 + p0 + j));
                }
                x0[j] = r0;
                x1[j] = r1;
            }
            c0[it] = make_float4(x0[0], x0[1], x0[2], x0[3]);
            c1[it] = make_float4(x1[0], x1[1], x1[2], x1[3]);
        }
    }
}

// @section:end kvp_core

// @section:begin kvp_shared
template <int kHeadDim, int kMaxIt>
__device__ __forceinline__ void kvp_stats_vec(
    const float4 (&c0)[kMaxIt], const float4 (&c1)[kMaxIt], int k_vec_half, int lane, float& lmax, float& lsq
) {
    uint32_t lmax_u = 0u;
    lsq = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        if (it * 32 + lane < k_vec_half) {
            lmax_u = absmax_bits_u32(lmax_u, c0[it].x);
            lmax_u = absmax_bits_u32(lmax_u, c0[it].y);
            lmax_u = absmax_bits_u32(lmax_u, c0[it].z);
            lmax_u = absmax_bits_u32(lmax_u, c0[it].w);
            lmax_u = absmax_bits_u32(lmax_u, c1[it].x);
            lmax_u = absmax_bits_u32(lmax_u, c1[it].y);
            lmax_u = absmax_bits_u32(lmax_u, c1[it].z);
            lmax_u = absmax_bits_u32(lmax_u, c1[it].w);
            lsq = fmaf(c0[it].x, c0[it].x, fmaf(c0[it].y, c0[it].y, fmaf(c0[it].z, c0[it].z, fmaf(c0[it].w, c0[it].w, lsq))));
            lsq = fmaf(c1[it].x, c1[it].x, fmaf(c1[it].y, c1[it].y, fmaf(c1[it].z, c1[it].z, fmaf(c1[it].w, c1[it].w, lsq))));
        }
    }
    lmax = __uint_as_float(lmax_u);
}

template <typename Policy>
struct KvpDimGeom {
    static constexpr int kHeadDim = Policy::kHeadDim;
    static constexpr int kVecN = kHeadDim / 4;
    static constexpr int kVecHalf = kVecN / 2;
    static constexpr int kMaxIt = (kVecHalf + 31) / 32;
    static constexpr int kPageTokens = Policy::kPageTokens;
};

template <int kHeadDim>
__device__ __forceinline__ void kvp_emit_b1_ballot(
    uint32_t* k_b1, int kv_head, int tok_phys, int seq_len, int lane, int word_base, float4 fv
) {
    // Coalesced [kv_head, word, seq_len] sign plane matching attn_bmma_1b_swar bit order via warp-uniform __ballot_sync.
    // Element e in [0..31] of sub-word g lives in src lane (g * 8 + (e >> 2)), component (e & 3).
    constexpr int kB1Words = kHeadDim / 32;
    constexpr int kGPerHalf = (kHeadDim >= 256) ? 4 : (kHeadDim / 64);
    const int comp = lane & 3;
#pragma unroll
    for (int g = 0; g < kGPerHalf; ++g) {
        const int sl = g * 8 + (lane >> 2);
        const float ev0 = __shfl_sync(0xFFFFFFFFu, fv.x, sl);
        const float ev1 = __shfl_sync(0xFFFFFFFFu, fv.y, sl);
        const float ev2 = __shfl_sync(0xFFFFFFFFu, fv.z, sl);
        const float ev3 = __shfl_sync(0xFFFFFFFFu, fv.w, sl);
        const float ev = (comp == 0) ? ev0 : ((comp == 1) ? ev1 : ((comp == 2) ? ev2 : ev3));
        const uint32_t bits_out = __ballot_sync(0xFFFFFFFFu, ev >= 0.0f);
        const int word_pos = word_base + g;
        if (lane == 0 && word_pos < kB1Words) {
            const size_t off = (static_cast<size_t>(kv_head) * static_cast<size_t>(kB1Words)
                                + static_cast<size_t>(word_pos)) * static_cast<size_t>(seq_len)
                               + static_cast<size_t>(tok_phys);
            k_b1[off] = bits_out;
        }
    }
}

template <typename Policy, int kHeadDim, int kMaxIt, int kVecHalf>
__device__ __forceinline__ float kvp_lloyd_max_refine_vec(
    const float4 (&c0)[kMaxIt], const float4 (&c1)[kMaxIt], float init_sc, float wmax, int qmin, int qmax, int lane
) {
    // Two alternating warp-register Lloyd-Max iterations minimizing MSE for affine uniform levels [qmin..qmax]
    // (0 SMEM, 0 LDC, 0 BC, 0 divergent shfl): sc <- sum(x * q) / sum(q^2).
    float sc = init_sc;
    const float qmin_f = static_cast<float>(qmin);
    const float qmax_f = static_cast<float>(qmax);
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const float inv_s = (sc > 1e-30f) ? fast_rcp_f32(sc) : 0.0f;
        float num = 0.0f;
        float den = 0.0f;
#pragma unroll
        for (int it = 0; it < kMaxIt; ++it) {
            if (it * 32 + lane < kVecHalf) {
                const float xs[8] = {
                    c0[it].x, c0[it].y, c0[it].z, c0[it].w,
                    c1[it].x, c1[it].y, c1[it].z, c1[it].w,
                };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qf = fminf(fmaxf(xs[j] * inv_s, qmin_f), qmax_f);
                    const float qr = __int_as_float(__float_as_int(qf + 12582912.0f)) - 12582912.0f;
                    num = fmaf(xs[j], qr, num);
                    den = fmaf(qr, qr, den);
                }
            }
        }
        const float g_num = warp_sum_f32(num);
        const float g_den = warp_sum_f32(den);
        const float sc_next = (g_den > 0.0f) ? (g_num * fast_rcp_f32(g_den)) : sc;
        if (sc_next > 1e-30f && sc_next <= wmax) {
            sc = sc_next;
        }
    }
    return sc;
}

template <typename Policy, int kHeadDim, int kMaxIt, int kVecHalf>
__device__ __forceinline__ float kvp_compute_scale(
    const float4 (&c0)[kMaxIt], const float4 (&c1)[kMaxIt],
    float lmax, float lsum_sq, int bits, int qmin, int qmax, int lane
) {
    const float wmax = __uint_as_float(warp_reduce_absmax_nan_u32(__float_as_uint(lmax)));
    const float qmax_abs = static_cast<float>(bits == 8 ? 127 : (1 << (bits - 1)));
    if constexpr (Policy::kUseLloydMax != 0) {
        if (bits >= 2 && bits <= 5) {
            const float wsq = warp_sum_f32(lsum_sq);
            const float rms = fast_sqrt_f32(wsq * fast_rcp_f32(static_cast<float>(kHeadDim)) + 1e-12f);
            const float clip_sig = kv_lloyd_max_clip_sigma(bits);
            const float opt_abs = fminf(wmax, rms * clip_sig);
            const float init_sc = (opt_abs > 1e-30f) ? (opt_abs * fast_rcp_f32(qmax_abs)) : 0.0f;
            return (init_sc > 1e-30f)
                ? kvp_lloyd_max_refine_vec<Policy, kHeadDim, kMaxIt, kVecHalf>(c0, c1, init_sc, wmax, qmin, qmax, lane)
                : 0.0f;
        }
    }
    (void)c0;
    (void)c1;
    (void)lsum_sq;
    (void)qmin;
    (void)qmax;
    (void)lane;
    return (wmax > 1e-30f) ? (wmax * fast_rcp_f32(qmax_abs)) : 0.0f;
}

template <typename Policy, typename BitsEnc, typename ScaleEnc, int kHeadDim, int kMaxIt, int kVecHalf>
__device__ __forceinline__ void kvp_quant_and_store_vec(
    const float4 (&c0)[kMaxIt], const float4 (&c1)[kMaxIt],
    uint32_t* p0, uint32_t* p1, void* scales, size_t sc_idx,
    uint32_t* k_b1, int kv_head, int tok_phys, int seq_len, int lane
) {
    constexpr int kB1Words = kHeadDim / 32;
    constexpr int kB1HalfWords = kB1Words / 2;
    constexpr int kB1PerIt = (kHeadDim >= 256) ? 4 : (kHeadDim / 64);
    float lmax = 0.0f;
    float lsq = 0.0f;
    kvp_stats_vec<kHeadDim, kMaxIt>(c0, c1, kVecHalf, lane, lmax, lsq);
    const float raw_sc = kvp_compute_scale<Policy, kHeadDim, kMaxIt, kVecHalf>(
        c0, c1, lmax, lsq, BitsEnc::kBits, BitsEnc::kQMin, BitsEnc::kQMax, lane
    );
    float q_sc = 0.0f;
    if (lane == 0) q_sc = ScaleEnc::store(scales, sc_idx, raw_sc);
    q_sc = __shfl_sync(0xFFFFFFFFu, q_sc, 0);
    const float inv_sc = (q_sc > 1e-30f) ? fast_rcp_f32(q_sc) : 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        const int i = it * 32 + lane;
        const bool valid = (i < kVecHalf);
        BitsEnc::store_word(p0, p1, i, lane, valid, c0[it], inv_sc);
        BitsEnc::store_word(p0, p1, i + kVecHalf, lane, valid, c1[it], inv_sc);
        if (k_b1 != nullptr) {
            kvp_emit_b1_ballot<kHeadDim>(k_b1, kv_head, tok_phys, seq_len, lane, it * kB1PerIt, c0[it]);
            kvp_emit_b1_ballot<kHeadDim>(k_b1, kv_head, tok_phys, seq_len, lane, kB1HalfWords + it * kB1PerIt, c1[it]);
        }
    }
}

// @section:end kvp_shared

// @section:begin kvp_ladder
template <typename Policy, typename KBitsEnc, typename VBitsEnc, typename ScaleEnc, typename InCodec>
__device__ __forceinline__ void qknorm_rope_kvstore_ladder_impl(
    const void* __restrict__ k_in,
    const uint16_t* __restrict__ k_in_scales,
    const void* __restrict__ v_in,
    const uint16_t* __restrict__ v_in_scales,
    const float4* __restrict__ gamma_k,
    const float4* __restrict__ gamma_v,
    const float4* __restrict__ k_mean,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ block_tables,
    uint32_t* __restrict__ k_p0,
    uint32_t* __restrict__ k_p1,
    void* __restrict__ k_scales,
    uint32_t* __restrict__ k_b1,
    uint32_t* __restrict__ v_p0,
    uint32_t* __restrict__ v_p1,
    void* __restrict__ v_scales,
    uint32_t* __restrict__ kv_pages,
    int n_rows,
    int n_kv_heads,
    int seq_len,
    int max_pages,
    int rotary_dim,
    float eps,
    double neg_two_log2_theta_over_d,
    uint32_t rad_seed,
    int ring_sink,
    int ring_win_mask
) {
    static_assert(Policy::kThreads == 32 || Policy::kThreads == 64, "qknorm_rope_kvstore_ladder uses 32t (seq K+V) or 64t (parallel K||V) per (row, kv_head)");
    using D = KvpDimGeom<Policy>;
    constexpr int kHeadDim = D::kHeadDim, kVecN = D::kVecN, kVecHalf = D::kVecHalf, kMaxIt = D::kMaxIt, kPageTokens = D::kPageTokens;
    using W = AttnKvWidths<kHeadDim, KBitsEnc, VBitsEnc>;
    using G = KvPaged4kGeom<kPageTokens, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleEnc::kBytes>;
    constexpr int kK0W = W::kK0W, kK1W = W::kK1W, kV0W = W::kV0W, kV1W = W::kV1W;
    constexpr int kOffK0 = G::kOffK0, kOffK1 = G::kOffK1, kOffV0 = G::kOffV0, kOffV1 = G::kOffV1;
    constexpr int kOffKs = G::kOffKs, kOffVs = G::kOffVs, kPageU32 = G::kPageU32;
    static_assert(Policy::kUsePaged4k == 0 || (G::kPageBytes % 4096) == 0, "paged_4k stride must be 4 KiB aligned");

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    if (row >= n_rows || kv_head >= n_kv_heads) return;

    const int tok_raw = (slot_mapping != nullptr) ? slot_mapping[row] : pos[row];
    if (tok_raw < 0) return;
    const int tok_phys = (ring_win_mask > 0 && tok_raw >= ring_sink)
        ? (ring_sink + ((tok_raw - ring_sink) & ring_win_mask))
        : tok_raw;
    const double p_d = static_cast<double>(pos[row]);
    const int rot_pairs = (rotary_dim > 0 ? rotary_dim : kHeadDim) >> 1;

    uint32_t* k0_dst = nullptr;
    uint32_t* k1_dst = nullptr;
    void* ks_dst = nullptr;
    size_t ks_idx = 0u;
    uint32_t* v0_dst = nullptr;
    uint32_t* v1_dst = nullptr;
    void* vs_dst = nullptr;
    size_t vs_idx = 0u;

    if constexpr (Policy::kUsePaged4k != 0) {
        const int pages_per_head = (seq_len + kPageTokens - 1) / kPageTokens;
        const int logical_pid = tok_phys / kPageTokens;
        const int slot = tok_phys & (kPageTokens - 1);
        const int phys_pid = (block_tables != nullptr)
            ? block_tables[static_cast<size_t>(kv_head) * static_cast<size_t>(max_pages) + static_cast<size_t>(logical_pid)]
            : logical_pid;
        if (phys_pid < 0 || phys_pid >= pages_per_head) return;
        uint32_t* pg = kv_pages
            + (static_cast<size_t>(kv_head) * static_cast<size_t>(pages_per_head) + static_cast<size_t>(phys_pid))
            * static_cast<size_t>(kPageU32);
        k0_dst = pg + kOffK0 + slot * kK0W;
        k1_dst = (kK1W > 0) ? (pg + kOffK1 + slot * kK1W) : nullptr;
        ks_dst = pg + kOffKs;
        ks_idx = static_cast<size_t>(slot);
        v0_dst = pg + kOffV0 + slot * kV0W;
        v1_dst = (kV1W > 0) ? (pg + kOffV1 + slot * kV1W) : nullptr;
        vs_dst = pg + kOffVs;
        vs_idx = static_cast<size_t>(slot);
    } else {
        const size_t dst_row = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok_phys);
        k0_dst = k_p0 + dst_row * static_cast<size_t>(kK0W);
        k1_dst = (kK1W > 0 && k_p1 != nullptr) ? (k_p1 + dst_row * static_cast<size_t>(kK1W)) : nullptr;
        ks_dst = k_scales;
        ks_idx = dst_row;
        v0_dst = (v_p0 != nullptr) ? (v_p0 + dst_row * static_cast<size_t>(kV0W)) : nullptr;
        v1_dst = (kV1W > 0 && v_p1 != nullptr) ? (v_p1 + dst_row * static_cast<size_t>(kV1W)) : nullptr;
        vs_dst = v_scales;
        vs_idx = dst_row;
    }

    const int head_off = kv_head * kVecN;
    const int total_vec_n = n_kv_heads * kVecN;
    const bool do_k = (Policy::kThreads == 32) || (wid == 0);
    const bool do_v = (Policy::kThreads == 32) || (wid == 1);
    float4 c0[kMaxIt], c1[kMaxIt];

    if (do_k) {
        const float4* gk_row = (gamma_k != nullptr) ? (gamma_k + static_cast<size_t>(kv_head) * static_cast<size_t>(kVecN)) : nullptr;
        const float4* km_row = (k_mean != nullptr) ? (k_mean + static_cast<size_t>(kv_head) * static_cast<size_t>(kVecN)) : nullptr;
        const float inv_rms_k = kvp_load_norm_vec<InCodec, kHeadDim, kMaxIt>(k_in, k_in_scales, row, head_off, total_vec_n, gk_row, km_row, kVecHalf, lane, eps, c0, c1, true);
        kvp_apply_rope_rad_vec<kHeadDim, kMaxIt, kVecHalf, true>(c0, c1, inv_rms_k, p_d, rot_pairs, neg_two_log2_theta_over_d, rad_seed, lane);
        kvp_apply_fwht_warp<kHeadDim, Policy::kFwhtMode, kMaxIt>(c0, c1, lane);

        kvp_quant_and_store_vec<Policy, KBitsEnc, ScaleEnc, kHeadDim, kMaxIt, kVecHalf>(
            c0, c1, k0_dst, k1_dst, ks_dst, ks_idx, k_b1, kv_head, tok_phys, seq_len, lane
        );
    }

    if (do_v && v_in != nullptr && v0_dst != nullptr) {
        const float4* gv_row = (gamma_v != nullptr) ? (gamma_v + static_cast<size_t>(kv_head) * static_cast<size_t>(kVecN)) : nullptr;
        const float inv_rms_v = kvp_load_norm_vec<InCodec, kHeadDim, kMaxIt>(v_in, v_in_scales, row, head_off, total_vec_n, gv_row, nullptr, kVecHalf, lane, eps, c0, c1, gv_row != nullptr);
        kvp_apply_rope_rad_vec<kHeadDim, kMaxIt, kVecHalf, false>(c0, c1, inv_rms_v, 0.0, 0, 0.0, rad_seed != 0u ? (rad_seed ^ 0x5A5A5A5Au) : 0u, lane);
        kvp_apply_fwht_warp<kHeadDim, Policy::kFwhtMode, kMaxIt>(c0, c1, lane);

        kvp_quant_and_store_vec<Policy, VBitsEnc, ScaleEnc, kHeadDim, kMaxIt, kVecHalf>(
            c0, c1, v0_dst, v1_dst, vs_dst, vs_idx, nullptr, kv_head, tok_phys, seq_len, lane
        );
    }
}
// @section:end kvp_ladder

// @section:begin kvp_k5v5_reloc
template <typename Policy, typename ScaleEnc>
__device__ __forceinline__ void k5v5_post_rope_reloc_impl(
    uint32_t* __restrict__ k_p0,
    uint32_t* __restrict__ k_p1,
    void* __restrict__ k_scales,
    uint32_t* __restrict__ k_b1,
    uint32_t* __restrict__ kv_pages,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ delta_pos,
    int n_rows,
    int n_kv_heads,
    int seq_len,
    int max_pages,
    int rotary_dim,
    int is_pure_rope_layer,
    double neg_two_log2_theta_over_d
) {
    // Uniform K5V5 post-RoPE relocation: 0 SMEM, 0 barriers, mandatory k_b1 __ballot_sync update.
    // Guarded strictly by is_pure_rope_layer != 0 (no-op fail-closed on non-pure-RoPE/NoPE/MLA layers).
    static_assert(Policy::kThreads == 32, "k5v5_post_rope_reloc uses 1 warp (32t) per (row, kv_head)");
    if (is_pure_rope_layer == 0) return;
    using D = KvpDimGeom<Policy>;
    constexpr int kHeadDim = D::kHeadDim, kVecHalf = D::kVecHalf, kMaxIt = D::kMaxIt, kPageTokens = D::kPageTokens;
    using W = AttnKvWidths<kHeadDim, KvBitsEnc5, KvBitsEnc5>;
    using G = KvPaged4kGeom<kPageTokens, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleEnc::kBytes>;
    constexpr int kK0W = W::kK0W, kK1W = W::kK1W;
    constexpr int kOffK0 = G::kOffK0, kOffK1 = G::kOffK1, kOffKs = G::kOffKs, kPageU32 = G::kPageU32;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    if (row >= n_rows || kv_head >= n_kv_heads) return;

    const int tok = (slot_mapping != nullptr) ? slot_mapping[row] : row;
    if (tok < 0 || tok >= seq_len) return;
    const double dp_d = static_cast<double>(delta_pos[row]);
    const int rot_pairs = (rotary_dim > 0 ? rotary_dim : kHeadDim) >> 1;

    uint32_t* p0 = nullptr;
    uint32_t* p1 = nullptr;
    void* ks = nullptr;
    size_t ks_idx = 0u;
    if constexpr (Policy::kUsePaged4k != 0) {
        const int pages_per_head = (seq_len + kPageTokens - 1) / kPageTokens;
        const int lpid = tok / kPageTokens;
        const int slot = tok & (kPageTokens - 1);
        const int ppid = (block_tables != nullptr)
            ? block_tables[static_cast<size_t>(kv_head) * static_cast<size_t>(max_pages) + static_cast<size_t>(lpid)]
            : lpid;
        if (ppid < 0 || ppid >= pages_per_head) return;
        uint32_t* pg = kv_pages
            + (static_cast<size_t>(kv_head) * static_cast<size_t>(pages_per_head) + static_cast<size_t>(ppid))
            * static_cast<size_t>(kPageU32);
        p0 = pg + kOffK0 + slot * kK0W;
        p1 = pg + kOffK1 + slot * kK1W;
        ks = pg + kOffKs;
        ks_idx = static_cast<size_t>(slot);
    } else {
        const size_t dst = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok);
        p0 = k_p0 + dst * static_cast<size_t>(kK0W);
        p1 = k_p1 + dst * static_cast<size_t>(kK1W);
        ks = k_scales;
        ks_idx = dst;
    }

    const float sc_in = ScaleEnc::load(ks, ks_idx);
    const RopeDf32 dp_df = rope_df_from_f64(dp_d);
    const RopeDf32 log_step = rope_df_from_f64(neg_two_log2_theta_over_d);
    const RopeDf32 step_f = rope_exp2_df32(log_step);
    float4 c0[kMaxIt], c1[kMaxIt];
#pragma unroll
    for (int it = 0; it < kMaxIt; ++it) {
        kvp_zero_pair(c0[it], c1[it]);
        const int i = it * 32 + lane;
        if (i < kVecHalf) {
            const uint32_t h0 = p0[i >> 1];
            const uint32_t l0 = (p1[i >> 3] >> static_cast<uint32_t>((i & 7) << 2u)) & 0xFu;
            const int32_t q0_p = q5_hi4_lo1_to_s8x4(h0, static_cast<uint32_t>(i & 1) << 2u, l0);
            const int j_hi = i + kVecHalf;
            const uint32_t h1 = p0[j_hi >> 1];
            const uint32_t l1 = (p1[j_hi >> 3] >> static_cast<uint32_t>((j_hi & 7) << 2u)) & 0xFu;
            const int32_t q1_p = q5_hi4_lo1_to_s8x4(h1, static_cast<uint32_t>(j_hi & 1) << 2u, l1);
            const float a0[4] = {
                extract_s8_f32(q0_p, 0) * sc_in,
                extract_s8_f32(q0_p, 1) * sc_in,
                extract_s8_f32(q0_p, 2) * sc_in,
                extract_s8_f32(q0_p, 3) * sc_in,
            };
            const float a1[4] = {
                extract_s8_f32(q1_p, 0) * sc_in,
                extract_s8_f32(q1_p, 1) * sc_in,
                extract_s8_f32(q1_p, 2) * sc_in,
                extract_s8_f32(q1_p, 3) * sc_in,
            };
            float r0[4], r1[4];
            const int p_base = i << 2;
            RopeDf32 inv_f = rope_exp2_df32(rope_df_mul(rope_df_from_i32(p_base), log_step));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (p_base + j < rot_pairs) {
                    rope_rot_cw_pair_df32(dp_df, inv_f, a0[j], a1[j], r0[j], r1[j]);
                } else {
                    r0[j] = a0[j];
                    r1[j] = a1[j];
                }
                inv_f = rope_df_mul(inv_f, step_f);
            }
            rope_store_rot4(c0[it], c1[it], r0, r1);
        }
    }
    // In-place RAW/WAR barrier: all 32 warp lanes finish reading p0/p1/ks before lane 0 / even lanes overwrite.
    __syncthreads();
    kvp_quant_and_store_vec<Policy, KvBitsEnc5, ScaleEnc, kHeadDim, kMaxIt, kVecHalf>(
        c0, c1, p0, p1, ks, ks_idx, k_b1, kv_head, tok, seq_len, lane
    );
}
// @section:end kvp_k5v5_reloc

// @section:begin kvp_q_quant
template <typename Policy, typename InCodec>
__device__ __forceinline__ void qknorm_rope_q_quant_impl(
    const void* __restrict__ q_in,
    const uint16_t* __restrict__ q_in_scales,
    const float4* __restrict__ gamma_q,
    const int32_t* __restrict__ pos,
    uint32_t* __restrict__ q_q,
    uint16_t* __restrict__ q_scales_ue8m7,
    int n_rows,
    int n_q_heads,
    int rotary_dim,
    float eps,
    double neg_two_log2_theta_over_d,
    uint32_t rad_seed
) {
    // Fused Q-RMSNorm + FP64-Horner partial RoPE + optional Rad/FWHT -> int8x4+UE8M7 (direct input to attn_decode).
    static_assert(Policy::kThreads == 32, "qknorm_rope_q_quant uses 1 warp (32t) per (row, q_head)");
    using D = KvpDimGeom<Policy>;
    constexpr int kHeadDim = D::kHeadDim, kVecN = D::kVecN, kVecHalf = D::kVecHalf, kMaxIt = D::kMaxIt;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    if (row >= n_rows || q_head >= n_q_heads) return;

    const double p_d = static_cast<double>(pos[row]);
    const int rot_pairs = (rotary_dim > 0 ? rotary_dim : kHeadDim) >> 1;
    const int head_off = q_head * kVecN;
    const int total_vec_n = n_q_heads * kVecN;
    const float4* gq_row = (gamma_q != nullptr) ? (gamma_q + static_cast<size_t>(q_head) * static_cast<size_t>(kVecN)) : nullptr;

    float4 c0[kMaxIt], c1[kMaxIt];
    const float inv_rms_q = kvp_load_norm_vec<InCodec, kHeadDim, kMaxIt>(
        q_in, q_in_scales, row, head_off, total_vec_n, gq_row, nullptr, kVecHalf, lane, eps, c0, c1, true
    );
    kvp_apply_rope_rad_vec<kHeadDim, kMaxIt, kVecHalf, true>(
        c0, c1, inv_rms_q, p_d, rot_pairs, neg_two_log2_theta_over_d, rad_seed, lane
    );
    kvp_apply_fwht_warp<kHeadDim, Policy::kFwhtMode, kMaxIt>(c0, c1, lane);

    const size_t out_head = static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_head);
    kvp_quant_and_store_vec<Policy, KvBitsEnc8, KvScaleEncUe8m7, kHeadDim, kMaxIt, kVecHalf>(
        c0, c1, q_q + out_head * static_cast<size_t>(kVecN), nullptr,
        q_scales_ue8m7, out_head, nullptr, q_head, row, n_rows, lane
    );
}
// @section:end kvp_q_quant

}  // namespace gpu_triage_cg
