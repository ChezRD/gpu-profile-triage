#pragma once
// Canonical 2-CTA/SM SwapAB IMMA.16832 (sm_80+) high-throughput GEMM skeleton.
// Guarantees:
//   - SwapAB (W as IMMA A [16N], X as IMMA B [8M]): 8x weight-decode reuse per fragment (halves LUT/PRMT/SWAR ALU!)
//   - L2-bounded GROUP_M CTA swizzle + cp.async.cg.L2::256B predicated zero-fill + split cp.async overlap
//   - Compressed-W SMEM staging for sub-byte / codebook / trellis formats -> <= 48 KiB static SMEM, <= 128 regs (2 CTA/SM!)
//   - Exact closed-form XOR swizzles (0 bank conflicts in faial) + 0-BC swizzled optional FWHT-128 unrotate epilogue
//   - Zero #if __CUDA_ARCH__, zero LDG.E.EF on batched tiles, zero byte-wide SMEM loads (LDS.32/LDSM.x4 only)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin swapab_stage_x
template <typename Policy>
__device__ __forceinline__ void swapab_stage_x_tile(
    uint4* smem_x_stage,
    const uint4* __restrict__ x_u4,
    int m_base,
    int k_base,
    int m_dim,
    int k_u4_stride,
    int tid
) {
    constexpr int kBkU4 = 4;
    constexpr int kRowsPerLd = Policy::kThreads / kBkU4;
    constexpr int kLoads = (Policy::kBm + kRowsPerLd - 1) / kRowsPerLd;
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4_base = k_base >> 4;
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
        const int r = ld_r + l * kRowsPerLd;
        if (r < Policy::kBm) {
            const int gr = m_base + r;
            const int c_swz = swizzle_col_u4(r, ld_c, 1, 3);
            const int safe_r = (gr < m_dim) ? gr : (m_dim - 1);
            const int src_b = (gr < m_dim) ? 16 : 0;
            cp_async_cg_l2_16(
                smem_u32_addr(smem_x_stage + r * kBkU4 + c_swz),
                x_u4 + static_cast<size_t>(safe_r) * static_cast<size_t>(k_u4_stride) + k_u4_base + ld_c,
                src_b
            );
        }
    }
}
// @section:end swapab_stage_x

// @section:begin swapab_licm_off
struct SwapLicmOff {
    __device__ __forceinline__ static uint32_t pin(uint32_t v) { return v; }
};
// @section:end swapab_licm_off

// @section:begin swapab_licm_on
struct SwapLicmOn {
    __device__ __forceinline__ static uint32_t pin(uint32_t v) { return pin_reg_anti_hoist(v); }
};
// @section:end swapab_licm_on

// @section:begin swapab_res_fp32
struct SwapResFp32 {
    __device__ __forceinline__ static void store_group128(
        float v0, float v1, float v2, float v3, float mix_scale,
        const void* res_in, const uint16_t* /*res_scales*/, void* d_c, uint16_t* /*d_c_scales*/,
        int gm, int gc, int n_dim, int /*lane*/
    ) {
        if (gc + 3 >= n_dim) {
            return;
        }
        const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(gc);
        const float* r_ptr = reinterpret_cast<const float*>(res_in);
        float* c_ptr = reinterpret_cast<float*>(d_c);
        const float4 r = r_ptr ? *reinterpret_cast<const float4*>(r_ptr + off) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(c_ptr + off) = make_float4(
            fmaf(mix_scale, v0, r.x), fmaf(mix_scale, v1, r.y),
            fmaf(mix_scale, v2, r.z), fmaf(mix_scale, v3, r.w)
        );
    }
};
// @section:end swapab_res_fp32

// @section:begin swapab_res_ue8m7_base
template <int kElemBytes, typename Codec>
__device__ __forceinline__ void swapab_res_ue8m7_store(
    float v0, float v1, float v2, float v3, float mix_scale,
    const void* res_in, const uint16_t* res_scales, void* d_c, uint16_t* d_c_scales,
    int gm, int gc, int n_dim, int lane
) {
    const bool col_ok = (gc + 3 < n_dim);
    const int vec_n = n_dim >> 2;
    const int n_grp = n_dim >> 7;
    const bool grp_ok = ((gc >> 7) < n_grp);
    const size_t vec_off = static_cast<size_t>(gm) * static_cast<size_t>(vec_n) + static_cast<size_t>(gc >> 2);
    const size_t grp_off = static_cast<size_t>(gm) * static_cast<size_t>(n_grp) + static_cast<size_t>(gc >> 7);
    float o0 = col_ok ? (mix_scale * v0) : 0.0f;
    float o1 = col_ok ? (mix_scale * v1) : 0.0f;
    float o2 = col_ok ? (mix_scale * v2) : 0.0f;
    float o3 = col_ok ? (mix_scale * v3) : 0.0f;
    if (col_ok && grp_ok && res_in && res_scales) {
        const float rs = ue8m7_to_f32(res_scales[grp_off]);
        const float4 r = Codec::dequant_vec4(res_in, vec_off, rs);
        o0 += r.x; o1 += r.y; o2 += r.z; o3 += r.w;
    }
    const uint32_t lmax_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, o0), o1), o2), o3);
    const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
    const uint16_t sc_u16 = f32_to_ue8m7(gmax * __fdividef(1.0f, Codec::kQMax));
    const float inv_sc = (sc_u16 != 0u) ? __fdividef(1.0f, ue8m7_to_f32(sc_u16)) : 0.0f;
    if (col_ok) {
        Codec::store_vec4(d_c, vec_off, o0, o1, o2, o3, inv_sc);
    }
    if (lane == 0 && grp_ok && d_c_scales) {
        d_c_scales[grp_off] = sc_u16;
    }
}
// @section:end swapab_res_ue8m7_base

// @section:begin swapab_res_i16_ue8m7
struct SwapResI16Ue8m7 {
    static constexpr int kElemBytes = 2;
    static constexpr float kQMax = 32767.0f;
    __device__ __forceinline__ static float4 dequant_vec4(const void* ptr, size_t vec_off, float sc) {
        return dequant_i16x4_to_f32x4(reinterpret_cast<const uint2*>(ptr)[vec_off], sc);
    }
    __device__ __forceinline__ static void store_vec4(void* d_c, size_t vec_off, float o0, float o1, float o2, float o3, float inv_sc) {
        reinterpret_cast<uint2*>(d_c)[vec_off] = quant_f32x4_to_i16x4(o0, o1, o2, o3, inv_sc);
    }
    // Pure-INT 15-bit residual stream (2.016 B/el: int16x4 + UE8M7 per 128-group; 0 F2I, 0 I2F, 1 REDUX.MAX!).
    __device__ __forceinline__ static void store_group128(
        float v0, float v1, float v2, float v3, float mix_scale,
        const void* res_in, const uint16_t* res_scales, void* d_c, uint16_t* d_c_scales,
        int gm, int gc, int n_dim, int lane
    ) {
        swapab_res_ue8m7_store<kElemBytes, SwapResI16Ue8m7>(
            v0, v1, v2, v3, mix_scale, res_in, res_scales, d_c, d_c_scales, gm, gc, n_dim, lane
        );
    }
};
// @section:end swapab_res_i16_ue8m7

// @section:begin swapab_res_i8_ue8m7
struct SwapResI8Ue8m7 {
    static constexpr int kElemBytes = 1;
    static constexpr float kQMax = 127.0f;
    __device__ __forceinline__ static float4 dequant_vec4(const void* ptr, size_t vec_off, float sc) {
        return dequant_i8x4_to_f32x4(reinterpret_cast<const uint32_t*>(ptr)[vec_off], sc);
    }
    __device__ __forceinline__ static void store_vec4(void* d_c, size_t vec_off, float o0, float o1, float o2, float o3, float inv_sc) {
        reinterpret_cast<uint32_t*>(d_c)[vec_off] = quant_f32x4_to_s8x4(o0, o1, o2, o3, inv_sc);
    }
    // Pure-INT 7-bit low-VRAM residual stream (1.016 B/el: int8x4 + UE8M7 per 128-group; 0 F2I, 0 I2F, 1 REDUX.MAX!).
    __device__ __forceinline__ static void store_group128(
        float v0, float v1, float v2, float v3, float mix_scale,
        const void* res_in, const uint16_t* res_scales, void* d_c, uint16_t* d_c_scales,
        int gm, int gc, int n_dim, int lane
    ) {
        swapab_res_ue8m7_store<kElemBytes, SwapResI8Ue8m7>(
            v0, v1, v2, v3, mix_scale, res_in, res_scales, d_c, d_c_scales, gm, gc, n_dim, lane
        );
    }
};
// @section:end swapab_res_i8_ue8m7

// @section:begin swapab_epi_plain_helper
template <typename Policy, int kNSub, typename ValFn>
__device__ __forceinline__ void swapab_write_plain_tile(
    float* __restrict__ c_dst, ValFn&& eval_val, const float* __restrict__ sa,
    const uint16_t* __restrict__ sb_f16, const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum,
    int m_base, int n_base, int wm, int wn, int grp, int tg, int eff_m, int n_dim
) {
    using G = SwapAbTileGeom<Policy>;
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
        const int c0 = n_base + wn * G::kNPerW + ns * 16 + grp;
        const int c1 = c0 + 8;
        const float sr0 = sb_f32 ? ((c0 < n_dim) ? sb_f32[c0] : 0.0f) : ((sb_f16 && c0 < n_dim) ? f16_bits_to_f32(sb_f16[c0]) : 1.0f);
        const float sr1 = sb_f32 ? ((c1 < n_dim) ? sb_f32[c1] : 0.0f) : ((sb_f16 && c1 < n_dim) ? f16_bits_to_f32(sb_f16[c1]) : 1.0f);
#pragma unroll
        for (int g = 0; g < G::kG; ++g) {
            const int r0 = m_base + wm * G::kMPerW + g * 8 + tg * 2;
            const int r1 = r0 + 1;
            const float sc0 = (r0 < eff_m) ? (sa ? sa[r0] : 1.0f) : 0.0f;
            const float sc1 = (r1 < eff_m) ? (sa ? sa[r1] : 1.0f) : 0.0f;
            const int32_t xm0 = (x_sum && r0 < eff_m) ? x_sum[r0] : 0;
            const int32_t xm1 = (x_sum && r1 < eff_m) ? x_sum[r1] : 0;
            if (r0 < eff_m && c0 < n_dim) c_dst[static_cast<size_t>(r0) * n_dim + c0] = eval_val(ns, g, 0, xm0) * (sc0 * sr0);
            if (r0 < eff_m && c1 < n_dim) c_dst[static_cast<size_t>(r0) * n_dim + c1] = eval_val(ns, g, 2, xm0) * (sc0 * sr1);
            if (r1 < eff_m && c0 < n_dim) c_dst[static_cast<size_t>(r1) * n_dim + c0] = eval_val(ns, g, 1, xm1) * (sc1 * sr0);
            if (r1 < eff_m && c1 < n_dim) c_dst[static_cast<size_t>(r1) * n_dim + c1] = eval_val(ns, g, 3, xm1) * (sc1 * sr1);
        }
    }
}
// @section:end swapab_epi_plain_helper

// @section:begin swapab_epi_plain
struct SwapEpiPlain {
    static constexpr int kSmemFloats = 0;
    template <typename Policy, int kNSub, typename ValFn>
    __device__ __forceinline__ static void write(float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum, const void* __restrict__ res_in, const uint16_t* __restrict__ res_scales, void* __restrict__ d_c, uint16_t* __restrict__ d_c_scales, float mix_scale, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int m_dim, int n_dim) {
        (void)s_epi; (void)res_in; (void)res_scales; (void)d_c_scales; (void)mix_scale; (void)wid; (void)lane;
        swapab_write_plain_tile<Policy, kNSub>(reinterpret_cast<float*>(d_c), eval_val, sa, sb_f16, sb_f32, x_sum, m_base, n_base, wm, wn, grp, tg, m_dim, n_dim);
    }
};
// @section:end swapab_epi_plain

// @section:begin swapab_epi_staged_helper
template <typename Policy, int kNSub, bool kGuardGm, typename ValFn, typename RowFn>
__device__ __forceinline__ void swapab_epi_stage_and_iter(
    float* s_epi, ValFn&& eval_val,
    const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum,
    int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int m_dim, int n_dim,
    RowFn&& row_fn
) {
    using G = SwapAbTileGeom<Policy>;
    constexpr int kRowsPerChunk = (Policy::kWarpsM == 2) ? 8 : 16;
    constexpr int kDPerChunk = kRowsPerChunk / 8;
    constexpr int kChunks = G::kG / kDPerChunk;

    float sr0[kNSub];
    float sr1[kNSub];
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
        const int c0 = n_base + wn * G::kNPerW + ns * 16 + grp;
        const int c1 = c0 + 8;
        sr0[ns] = sb_f32 ? ((c0 < n_dim) ? sb_f32[c0] : 0.0f) : ((sb_f16 && c0 < n_dim) ? f16_bits_to_f32(sb_f16[c0]) : 1.0f);
        sr1[ns] = sb_f32 ? ((c1 < n_dim) ? sb_f32[c1] : 0.0f) : ((sb_f16 && c1 < n_dim) ? f16_bits_to_f32(sb_f16[c1]) : 1.0f);
    }

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
#pragma unroll
        for (int d = 0; d < kDPerChunk; ++d) {
            const int g = ch * kDPerChunk + d;
            const int lr0 = wm * G::kMPerW + g * 8 + tg * 2;
            const int lr1 = lr0 + 1;
            const int er0 = wm * kRowsPerChunk + d * 8 + tg * 2;
            const int er1 = er0 + 1;
            const int sw = (er0 & 6) << 2;
            const float sc0 = (m_base + lr0 < m_dim) ? (sa ? sa[m_base + lr0] : 1.0f) : 0.0f;
            const float sc1 = (m_base + lr1 < m_dim) ? (sa ? sa[m_base + lr1] : 1.0f) : 0.0f;
            const int32_t xm0 = (x_sum && m_base + lr0 < m_dim) ? x_sum[m_base + lr0] : 0;
            const int32_t xm1 = (x_sum && m_base + lr1 < m_dim) ? x_sum[m_base + lr1] : 0;
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) {
                const int lc0 = wn * G::kNPerW + ns * 16 + grp;
                const int lc1 = lc0 + 8;
                s_epi[er0 * 128 + (lc0 ^ sw)] = eval_val(ns, g, 0, xm0) * (sc0 * sr0[ns]);
                s_epi[er0 * 128 + (lc1 ^ sw)] = eval_val(ns, g, 2, xm0) * (sc0 * sr1[ns]);
                s_epi[er1 * 128 + (lc0 ^ sw)] = eval_val(ns, g, 1, xm1) * (sc1 * sr0[ns]);
                s_epi[er1 * 128 + (lc1 ^ sw)] = eval_val(ns, g, 3, xm1) * (sc1 * sr1[ns]);
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int rr = wid + ri * 8;
            const int gm = (Policy::kWarpsM == 2)
                ? (m_base + (rr >> 3) * G::kMPerW + ch * 8 + (rr & 7))
                : (m_base + ch * 16 + rr);
            if (!kGuardGm || gm < m_dim) {
                const int sw = (rr & 6) << 2;
                const int c4 = (lane << 2) ^ sw;
                const float4 fv = *reinterpret_cast<const float4*>(s_epi + rr * 128 + c4);
                row_fn(gm, fv);
            }
        }
        if (ch + 1 < kChunks) {
            __syncthreads();
        }
    }
}

template <typename RowOp, bool kGuardGm = false>
struct SwapEpiStagedRunner {
    static constexpr int kSmemFloats = 16 * 128;
    template <typename Policy, int kNSub, typename ValFn>
    __device__ __forceinline__ static void write(
        float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16,
        const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum, const void* __restrict__ res_in,
        const uint16_t* __restrict__ res_scales, void* __restrict__ d_c, uint16_t* __restrict__ d_c_scales,
        float mix_scale, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int m_dim, int n_dim
    ) {
        auto row_fn = [&](int gm, float4 fv) {
            RowOp::emit(fv, res_in, res_scales, d_c, d_c_scales, mix_scale, gm, n_base, lane, m_dim, n_dim);
        };
        swapab_epi_stage_and_iter<Policy, kNSub, kGuardGm>(
            s_epi, eval_val, sa, sb_f16, sb_f32, x_sum, m_base, n_base, wm, wn, wid, lane, grp, tg, m_dim, n_dim, row_fn
        );
    }
};
// @section:end swapab_epi_staged_helper

// @section:begin swapab_fwht_off
struct SwapFwhtOff {
    __device__ __forceinline__ static void apply(float& /*v0*/, float& /*v1*/, float& /*v2*/, float& /*v3*/, int /*lane*/) {}
};
// @section:end swapab_fwht_off

// @section:begin swapab_fwht_on
struct SwapFwhtOn {
    __device__ __forceinline__ static void apply(float& v0, float& v1, float& v2, float& v3, int lane) {
        fwht128_warp_inplace(v0, v1, v2, v3, lane);
    }
};
// @section:end swapab_fwht_on

// @section:begin swapab_epi_fwht128
template <typename ResCodec, typename FwhtOp>
struct SwapRowResCodec {
    __device__ __forceinline__ static void emit(
        float4 fv, const void* res_in, const uint16_t* res_scales, void* d_c, uint16_t* d_c_scales,
        float mix_scale, int gm, int n_base, int lane, int /*m_dim*/, int n_dim
    ) {
        float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
        FwhtOp::apply(v0, v1, v2, v3, lane);
        const int gc = n_base + (lane << 2);
        // Unconditional call keeps warp_max_nonneg_f32 (redux.sync 0xffffffff) convergent for N % 128 != 0 (BAN-10).
        ResCodec::store_group128(v0, v1, v2, v3, mix_scale, res_in, res_scales, d_c, d_c_scales, gm, gc, n_dim, lane);
    }
};
template <typename ResCodec, typename FwhtOp>
using SwapEpiStaged = SwapEpiStagedRunner<SwapRowResCodec<ResCodec, FwhtOp>, true>;
// @section:end swapab_epi_fwht128

// @section:begin swapab_act_sqrelu
struct SwapActSqrelu {
    static constexpr bool kGated = false;
    __device__ __forceinline__ static float eval(float x, float /*u*/) { return fast_sqrelu_f32(x); }
};
// @section:end swapab_act_sqrelu

// @section:begin swapab_act_gelu
struct SwapActGelu {
    static constexpr bool kGated = false;
    __device__ __forceinline__ static float eval(float x, float /*u*/) { return fast_gelu_f32(x); }
};
// @section:end swapab_act_gelu

// @section:begin swapab_act_ident
struct SwapActIdent {
    static constexpr bool kGated = false;
    __device__ __forceinline__ static float eval(float x, float /*u*/) { return x; }
};
// @section:end swapab_act_ident

// @section:begin swapab_epi_act_i8out
template <typename ActOp>
struct SwapRowActI8 {
    __device__ __forceinline__ static void emit(
        float4 fv, const void* /*res_in*/, const uint16_t* /*res_scales*/, void* d_c, uint16_t* d_c_scales,
        float mix_scale, int gm, int n_base, int lane, int m_dim, int n_dim
    ) {
        const float y0 = ActOp::eval(fv.x, 0.0f) * mix_scale;
        const float y1 = ActOp::eval(fv.y, 0.0f) * mix_scale;
        const float y2 = ActOp::eval(fv.z, 0.0f) * mix_scale;
        const float y3 = ActOp::eval(fv.w, 0.0f) * mix_scale;
        const uint32_t lmax_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, y0), y1), y2), y3);
        const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc_u16 = f32_to_ue8m7(gmax * (1.0f / 127.0f));
        const float inv_sc = (sc_u16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(sc_u16)) : 0.0f;
        const int gc = n_base + (lane << 2);
        if (gm < m_dim && gc + 3 < n_dim) {
            reinterpret_cast<uint32_t*>(d_c)[static_cast<size_t>(gm) * (n_dim >> 2) + (gc >> 2)] = quant_f32x4_to_s8x4(y0, y1, y2, y3, inv_sc);
        }
        if (lane == 0 && d_c_scales && gm < m_dim && (n_base >> 7) < (n_dim >> 7)) {
            d_c_scales[static_cast<size_t>(gm) * (n_dim >> 7) + (n_base >> 7)] = sc_u16;
        }
    }
};
template <typename ActOp>
using SwapEpiActI8out = SwapEpiStagedRunner<SwapRowActI8<ActOp>, false>;
// @section:end swapab_epi_act_i8out

// @section:begin swapab_epi_argmax_partial
struct SwapRowArgmax {
    __device__ __forceinline__ static void emit(
        float4 fv, const void* /*res_in*/, const uint16_t* /*res_scales*/, void* d_c, uint16_t* d_c_scales,
        float mix_scale, int gm, int n_base, int lane, int m_dim, int n_dim
    ) {
        float* out_val = reinterpret_cast<float*>(d_c);
        int32_t* out_idx = reinterpret_cast<int32_t*>(d_c_scales);
        const int gx = static_cast<int>(gridDim.x);
        const int bx = static_cast<int>(blockIdx.x);
        const int gc0 = n_base + (lane << 2);
        const float vv[4] = {fv.x * mix_scale, fv.y * mix_scale, fv.z * mix_scale, fv.w * mix_scale};
        float lv = -3.402823466e+38f;
        int32_t lc = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (gc0 + j < n_dim && vv[j] > lv) {
                lv = vv[j];
                lc = gc0 + j;
            }
        }
        const float gmax = warp_max_f32(lv);
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, lv == gmax);
        const int win_lane = (m != 0u) ? (__ffs(static_cast<int>(m)) - 1) : 0;
        const int32_t win_col = __shfl_sync(0xFFFFFFFFu, lc, win_lane);
        if (lane == 0 && gm < m_dim) {
            out_val[static_cast<size_t>(gm) * static_cast<size_t>(gx) + static_cast<size_t>(bx)] = gmax;
            if (out_idx) {
                out_idx[static_cast<size_t>(gm) * static_cast<size_t>(gx) + static_cast<size_t>(bx)] = win_col;
            }
        }
    }
};
using SwapEpiArgmaxPartial = SwapEpiStagedRunner<SwapRowArgmax, false>;
// @section:end swapab_epi_argmax_partial

// @section:begin swapab_stage_4u4_helper
template <typename Policy>
__device__ __forceinline__ void swapab_stage_4u4_rows(
    uint4* smem_w_stage, const void* w_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
    const int k_u4 = k_dim >> 4;
    const int k_u4_base = k_base >> 4;
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int c0 = swizzle_col_u4(ld_r, ld_c, 1, 3);
    const int gr0 = n_base + ld_r;
    cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + ld_r * 4 + c0), w_u4 + static_cast<size_t>(min(gr0, n_dim - 1)) * k_u4 + k_u4_base + ld_c, (gr0 < n_dim) ? 16 : 0);
    if constexpr (Policy::kBn > 64) {
        const int c1 = swizzle_col_u4(ld_r + 64, ld_c, 1, 3);
        const int gr1 = gr0 + 64;
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + (ld_r + 64) * 4 + c1), w_u4 + static_cast<size_t>(min(gr1, n_dim - 1)) * k_u4 + k_u4_base + ld_c, (gr1 < n_dim) ? 16 : 0);
    }
}
// @section:end swapab_stage_4u4_helper

// @section:begin swapab_w_base
// Return-by-value register structs (KB: eliminates out-param array pointer aliasing & 20 STL+20 LDL spills).
struct SwapFragA {
    uint32_t a0, a1, a2, a3;
    uint32_t f0, f1, f2, f3;
};

struct SwapGroupScale {
    float g0;
    float g1;
};

struct SwapU32Pair {
    uint32_t v0;
    uint32_t v1;
};

struct SwapWDefaults {
    static constexpr int kAuxWords = 0;
    static constexpr bool kHasStageInit = false;
    static constexpr bool kStageAuxPerChunk = false;
    static constexpr int kAuxChunkStepMask = 31;
    static constexpr bool kEarlyIssueW = false;
    static constexpr bool kUnsignedW = false;
    static constexpr bool kGroupScale = false;
    static constexpr bool kPairLimb = false;
    static constexpr int kLimbScaleA = 14;
    static constexpr int kLimbScaleF = 5;
    static constexpr int kCenterA = 0;
    static constexpr int kCenterF = 0;
    static constexpr bool kSubScale32 = false;
    static constexpr bool kHasPostMul = false;
    static constexpr int kFlushPeriod = 0;
    static constexpr float kCenterMul = 0.0f;

    struct State { uint32_t dummy; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)g_lut; (void)tid;
        return State{0u};
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage_init(uint32_t* s_aux, int n_base, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)n_base; (void)n_dim; (void)k_dim; (void)tid;
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux_chunk(uint32_t* s_aux, const void* w_aux, int n_base, int step, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)n_base; (void)step; (void)n_dim; (void)k_dim; (void)tid;
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)s_aux; (void)w_aux; (void)cur; (void)step; (void)n_base; (void)n_local; (void)grp; (void)n_dim; (void)k_dim;
        return SwapGroupScale{1.0f, 1.0f};
    }
};
// @section:end swapab_w_base

// @section:begin swapab_w8_base
struct SwapWBase8b : SwapWDefaults {
    static constexpr int kWStageU4 = 128 * 4;
    static constexpr bool kEarlyIssueW = true;

    template <typename Policy>
    __device__ __forceinline__ static void stage_w8_rows(uint4* smem_w_stage, const void* w_raw, int n_base, int k_base, int n_dim, int k_dim, int tid) {
        swapab_stage_4u4_rows<Policy>(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)step; (void)st;
        stage_w8_rows<Policy>(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)st; (void)cur; (void)grp; (void)tg; (void)step;
        const int mat = lane >> 3, lr = lane & 7;
        const int wr = n_local + ((mat & 1) << 3) + lr;
        const int wc = swizzle_col_u4(wr, (mat >> 1) ^ (sb_i << 1), 1, 3);
        SwapFragA out{};
        ldmatrix_x4(out.a0, out.a1, out.a2, out.a3, smem_u32_addr(smem_w_stage + wr * 4 + wc));
        return out;
    }
};
// @section:end swapab_w8_base

// @section:begin swapab_w_int8
struct SwapWInt8 : SwapWBase8b {};
// @section:end swapab_w_int8

// @section:begin swapab_w_int8_g64
struct SwapWInt8G64 : SwapWBase8b {
    static constexpr int kAuxWords = 3 * 32; // 3 stages x 32 packed u8x4 words (384 B, 0-BC STS.32 & LDS.32!)
    static constexpr bool kGroupScale = true;
    static constexpr int kFlushPeriod = 1;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        stage_w8_rows<Policy>(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
        if (tid < (Policy::kBn >> 2)) {
            const uint32_t* gsc_u32 = reinterpret_cast<const uint32_t*>(w_aux);
            const int col_u32 = (n_base >> 2) + tid;
            s_aux[st * 32 + tid] = (col_u32 < (n_dim >> 2)) ? gsc_u32[static_cast<size_t>(step) * static_cast<size_t>(n_dim >> 2) + col_u32] : 0u;
        }
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)step; (void)n_base; (void)n_dim; (void)k_dim;
        constexpr float kInv255 = 1.0f / 255.0f;
        const int r0 = n_local + grp, r1 = r0 + 8;
        const uint32_t w0 = (s_aux[cur * 32 + (r0 >> 2)] >> static_cast<uint32_t>((r0 & 3) << 3)) & 0xFFu;
        const uint32_t w1 = (s_aux[cur * 32 + (r1 >> 2)] >> static_cast<uint32_t>((r1 & 3) << 3)) & 0xFFu;
        return SwapGroupScale{static_cast<float>(w0) * kInv255, static_cast<float>(w1) * kInv255};
    }
};
// @section:end swapab_w_int8_g64

// @section:begin swapab_stage_w4
struct SwapWBase4b : SwapWDefaults {
    static constexpr int kWStageU4 = 128 * 2;

    template <typename Policy>
    __device__ __forceinline__ static void stage_w4_compressed(uint4* smem_w_stage, const void* w_raw, int n_base, int k_base, int n_dim, int k_dim, int tid) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int k_b32 = k_dim >> 5, ld_r = tid >> 1, ld_c = tid & 1;
        if constexpr (Policy::kBn < 128) {
            if (ld_r >= Policy::kBn) {
                return;
            }
        }
        const int c_swz = ld_c ^ ((ld_r >> 2) & 1), gr = n_base + ld_r;
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + ld_r * 2 + c_swz), w_u4 + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(k_b32) + (k_base >> 5) + ld_c, (gr < n_dim) ? 16 : 0);
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)step; (void)st;
        stage_w4_compressed<Policy>(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
    }

    __device__ __forceinline__ static SwapU32Pair load_pk_pair(const uint4* smem_w_stage, int n_local, int sb_i, int grp, int tg) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int w_off = (sb_i ^ ((grp >> 2) & 1)) * 4 + tg;
        return SwapU32Pair{sw[(n_local + grp) * 8 + w_off], sw[(n_local + grp + 8) * 8 + w_off]};
    }
};
// @section:end swapab_stage_w4

// @section:begin swapab_aux_u16_helper
template <typename Policy>
__device__ __forceinline__ void swapab_stage_u16_aux_chunk(
    uint32_t* s_aux, const void* w_aux, int n_base, int gi, int n_dim, int n_g, int tid
) {
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w_aux);
    const int chunk = gi >> 4;
    const int slot = chunk & 1;
    const int g_base = chunk << 4;
    if ((n_g & 7) == 0 && (g_base + 16) <= n_g) {
        const int r = tid >> 1;
        const int c = tid & 1;
        if (r < Policy::kBn) {
            const int gr = n_base + r;
            const int c_swz = c ^ ((r >> 2) & 1);
            uint4* dst_u4 = reinterpret_cast<uint4*>(s_aux + slot * 1024);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(sc + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_g) + g_base);
            cp_async_cg_l2_16(smem_u32_addr(dst_u4 + r * 2 + c_swz), src_u4 + c, (gr < n_dim) ? 16 : 0);
        }
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(s_aux + slot * 1024);
        const int lr = tid >> 4;   // 16 rows/pass
        const int lc = tid & 15;   // 16 contiguous uint16_t (32 B = 1 exact sector -> 1.0x coalesced)
        for (int r = lr; r < Policy::kBn; r += 16) {
            const int gr = n_base + r;
            const int gc = g_base + lc;
            const int lc_swz = lc ^ (((r >> 2) & 1) << 3);
            dst[r * 16 + lc_swz] = (gr < n_dim && gc < n_g) ? sc[static_cast<size_t>(gr) * static_cast<size_t>(n_g) + gc] : 0u;
        }
    }
}

__device__ __forceinline__ uint16_t swapab_load_u16_aux(const uint32_t* s_aux, int gi, int row) {
    const int slot = (gi >> 4) & 1;
    const int gi_l = gi & 15;
    const uint32_t w = s_aux[slot * 1024 + row * 8 + ((gi_l >> 1) ^ (((row >> 2) & 1) << 2))];
    return static_cast<uint16_t>((w >> ((gi_l & 1) << 4)) & 0xFFFFu);
}

__device__ __forceinline__ SwapGroupScale swapab_load_f16_gs(
    const uint32_t* s_aux, int gi, int n_base, int n_local, int grp, int n_dim
) {
    const int r0 = n_local + grp, r1 = r0 + 8;
    return SwapGroupScale{
        (n_base + r0 < n_dim) ? f16_bits_to_f32(swapab_load_u16_aux(s_aux, gi, r0)) : 0.0f,
        (n_base + r1 < n_dim) ? f16_bits_to_f32(swapab_load_u16_aux(s_aux, gi, r1)) : 0.0f
    };
}

template <typename BaseW>
struct SwapWSub32F16Base : BaseW {
    static constexpr bool kEarlyIssueW = false;
    static constexpr bool kGroupScale = true;
    static constexpr bool kSubScale32 = true;
    static constexpr int kFlushPeriod = 1;
    static constexpr int kAuxWords = 2 * 128 * 8;
    static constexpr bool kStageAuxPerChunk = true;
    static constexpr int kAuxChunkStepMask = 7;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux_chunk(uint32_t* s_aux, const void* w_aux, int n_base, int step, int n_dim, int k_dim, int tid) {
        swapab_stage_u16_aux_chunk<Policy>(s_aux, w_aux, n_base, step << 1, n_dim, k_dim >> 5, tid);
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int g_idx, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)cur; (void)k_dim;
        return swapab_load_f16_gs(s_aux, g_idx, n_base, n_local, grp, n_dim);
    }
};
// @section:end swapab_aux_u16_helper

// @section:begin swapab_w_q8_0p
struct SwapWQ80p : SwapWSub32F16Base<SwapWBase8b> {};
// @section:end swapab_w_q8_0p

// @section:begin swapab_w_q4_nibble
__device__ __forceinline__ SwapFragA swapab_decode_q4_nibble_a(
    const uint4* smem_w_stage, int n_local, int sb_i, int grp, int tg
) {
    const SwapU32Pair pk = SwapWBase4b::load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg);
    return SwapFragA{
        static_cast<uint32_t>(q4_nibbles_to_s8x4(pk.v0, 0u)),
        static_cast<uint32_t>(q4_nibbles_to_s8x4(pk.v1, 0u)),
        static_cast<uint32_t>(q4_nibbles_to_s8x4(pk.v0, 4u)),
        static_cast<uint32_t>(q4_nibbles_to_s8x4(pk.v1, 4u)),
        0u, 0u, 0u, 0u
    };
}
// @section:end swapab_w_q4_nibble

// @section:begin swapab_w_q4_0
struct SwapWQ40 : SwapWSub32F16Base<SwapWBase4b> {
    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)st; (void)cur; (void)lane; (void)step;
        return swapab_decode_q4_nibble_a(smem_w_stage, n_local, sb_i, grp, tg);
    }
};
// @section:end swapab_w_q4_0

// @section:begin swapab_w_int4_g128
struct SwapWInt4G128 : SwapWBase4b {
    static constexpr bool kGroupScale = true;
    static constexpr int kFlushPeriod = 2; // 2 K=64 steps = 128-elem scale group
    static constexpr int kAuxWords = 2 * 128 * 8; // double-buffered 128 rows x 16 fp16 (32 B = 1 sector/row)
    static constexpr bool kStageAuxPerChunk = true;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux_chunk(uint32_t* s_aux, const void* w_aux, int n_base, int step, int n_dim, int k_dim, int tid) {
        swapab_stage_u16_aux_chunk<Policy>(s_aux, w_aux, n_base, step >> 1, n_dim, k_dim >> 7, tid);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)st; (void)cur; (void)lane; (void)step;
        return swapab_decode_q4_nibble_a(smem_w_stage, n_local, sb_i, grp, tg);
    }

    __device__ __forceinline__ static SwapGroupScale load_group_scale(const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)cur; (void)k_dim;
        return swapab_load_f16_gs(s_aux, step >> 1, n_base, n_local, grp, n_dim);
    }
};
// @section:end swapab_w_int4_g128

// @section:begin swapab_w_lut16
struct SwapWLut16 : SwapWBase4b {
    // KB 0-SMEM 16-entry nonlinear register-PRMT codebook (+24% faster than SMEM VQ2D!)
    struct State { uint32_t t0, t1, t2, t3; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)tid;
        return State{g_lut[0], g_lut[1], g_lut[2], g_lut[3]};
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)cur; (void)lane; (void)step;
        const SwapU32Pair pk = load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg);
        const U32Pair p0 = table16_decode8(pk.v0, st.t0, st.t1, st.t2, st.t3);
        const U32Pair p1 = table16_decode8(pk.v1, st.t0, st.t1, st.t2, st.t3);
        return SwapFragA{p0.lo, p1.lo, p0.hi, p1.hi, 0u, 0u, 0u, 0u};
    }
};
// @section:end swapab_w_lut16

// @section:begin swapab_w_vq2d_dup8
struct SwapWVq2dDup8 : SwapWBase4b {
    // 256-entry 2D int8x2 SMEM LUT with DUP=8 (4 KiB SMEM -> keeps 2 CTA/SM + S3!)
    static constexpr int kAuxWords = 1024;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
#pragma unroll
        for (int it = 0; it < 4; ++it) { const int idx = it * 256 + tid; s_aux[idx] = g_lut[idx >> 3]; }
        return State{0u};
    }

    __device__ __forceinline__ static SwapU32Pair decode_pair(uint32_t pk, const uint32_t* s_aux, uint32_t dup_off) {
        const uint32_t i0 = pk & 0xFFu, i1 = (pk >> 8u) & 0xFFu, i2 = (pk >> 16u) & 0xFFu, i3 = pk >> 24u;
        const uint32_t w0 = (s_aux[((i0 >> 1u) << 3u) | dup_off] >> ((i0 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w1 = (s_aux[((i1 >> 1u) << 3u) | dup_off] >> ((i1 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w2 = (s_aux[((i2 >> 1u) << 3u) | dup_off] >> ((i2 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w3 = (s_aux[((i3 >> 1u) << 3u) | dup_off] >> ((i3 & 1u) << 4u)) & 0xFFFFu;
        return SwapU32Pair{prmt_lo16(w0, w1), prmt_lo16(w2, w3)};
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)st; (void)cur; (void)step;
        const SwapU32Pair pk = load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg);
        const uint32_t dup_off = static_cast<uint32_t>(lane & 7);
        const SwapU32Pair p0 = decode_pair(pk.v0, s_aux, dup_off);
        const SwapU32Pair p1 = decode_pair(pk.v1, s_aux, dup_off);
        return SwapFragA{p0.v0, p1.v0, p0.v1, p1.v1, 0u, 0u, 0u, 0u};
    }
};
// @section:end swapab_w_vq2d_dup8

// @section:begin swapab_w_sym64_16b
struct SwapWSym6416b : SwapWBase4b {
    // 64x symmetry-factored 4D codebook (4 KiB SMEM LUT, shf.r.wrap + 0x00204081 SWAR negate, 0 PRMT)
    static constexpr int kAuxWords = 1024;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
#pragma unroll
        for (int it = 0; it < 4; ++it) { const int idx = it * 256 + tid; s_aux[idx] = g_lut[idx]; }
        return State{0u};
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)st; (void)cur; (void)lane; (void)step;
        const SwapU32Pair pk = load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg);
        const uint32_t c00 = pk.v0 & 0xFFFFu, c01 = pk.v0 >> 16u, c10 = pk.v1 & 0xFFFFu, c11 = pk.v1 >> 16u;
        return SwapFragA{
            sym64_swar_neg(s_aux[c00 & 1023u], ((c00 >> 10u) & 3u) << 3u, (c00 >> 12u) & 15u),
            sym64_swar_neg(s_aux[c10 & 1023u], ((c10 >> 10u) & 3u) << 3u, (c10 >> 12u) & 15u),
            sym64_swar_neg(s_aux[c01 & 1023u], ((c01 >> 10u) & 3u) << 3u, (c01 >> 12u) & 15u),
            sym64_swar_neg(s_aux[c11 & 1023u], ((c11 >> 10u) & 3u) << 3u, (c11 >> 12u) & 15u),
            0u, 0u, 0u, 0u
        };
    }
};
// @section:end swapab_w_sym64_16b

// @section:begin swapab_w_sym64_12b
struct SwapWSym6412b : SwapWDefaults {
    // 3.0 bpw 64x symmetry-factored 4D codebook: 256 B SMEM LUT + split-plane 8B lo + 4B hi per 32 weights
    static constexpr int kWStageU4 = 128 + 64;
    static constexpr int kAuxWords = 64;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        if (tid < 64) { s_aux[tid] = g_lut[tid]; }
        return State{0u};
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)k_base; (void)st;
        const uint4* w_lo = reinterpret_cast<const uint4*>(w_raw);
        const uint2* w_hi = reinterpret_cast<const uint2*>(w_aux);
        const int n_k = k_dim >> 6;
        if (tid < 128) {
            const int gr = n_base + tid;
            cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), w_lo + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_k) + step, (gr < n_dim) ? 16 : 0);
        } else {
            const int r = tid - 128, gr = n_base + r;
            reinterpret_cast<uint2*>(smem_w_stage + 128)[r] = (gr < n_dim) ? w_hi[static_cast<size_t>(gr) * static_cast<size_t>(n_k) + step] : make_uint2(0u, 0u);
        }
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)st; (void)cur; (void)lane; (void)step;
        const uint32_t* sm_lo = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const uint32_t* sm_hi = reinterpret_cast<const uint32_t*>(smem_w_stage + 128);
        const int r0 = n_local + grp, r1 = r0 + 8;
        const uint32_t lo0 = sm_lo[r0 * 4 + sb_i * 2 + (tg >> 1)], lo1 = sm_lo[r1 * 4 + sb_i * 2 + (tg >> 1)];
        const uint32_t hi0 = sm_hi[r0 * 2 + sb_i], hi1 = sm_hi[r1 * 2 + sb_i];
        const uint32_t bsh = static_cast<uint32_t>((tg & 1) << 4), ssh = static_cast<uint32_t>(tg << 3);
        const uint32_t c00 = (lo0 >> bsh) & 0xFFu, c01 = (lo0 >> (bsh + 8u)) & 0xFFu;
        const uint32_t c10 = (lo1 >> bsh) & 0xFFu, c11 = (lo1 >> (bsh + 8u)) & 0xFFu;
        return SwapFragA{
            sym64_swar_neg(s_aux[c00 & 63u], ((c00 >> 6u) & 3u) << 3u, (hi0 >> ssh) & 15u),
            sym64_swar_neg(s_aux[c10 & 63u], ((c10 >> 6u) & 3u) << 3u, (hi1 >> ssh) & 15u),
            sym64_swar_neg(s_aux[c01 & 63u], ((c01 >> 6u) & 3u) << 3u, (hi0 >> (ssh + 4u)) & 15u),
            sym64_swar_neg(s_aux[c11 & 63u], ((c11 >> 6u) & 3u) << 3u, (hi1 >> (ssh + 4u)) & 15u),
            0u, 0u, 0u, 0u
        };
    }
};
// @section:end swapab_w_sym64_12b

// @section:begin swapab_w_mxfp4_s3
struct SwapWMxfp4S3 : SwapWBase4b {
    // Load-gated MXFP4 (spread <= 3, kScaleK = 0): 4-op XOR + 2x PRMT + __vsub4 + coalesced chunk-staged exp_off!
    static constexpr int kAuxWords = 2 * 128 * 8;
    static constexpr bool kStageAuxPerChunk = true;
    static constexpr int kAuxChunkStepMask = 15;

    template <typename Policy>
    __device__ __forceinline__ static void stage_aux_chunk(uint32_t* s_aux, const void* w_aux, int n_base, int step, int n_dim, int k_dim, int tid) {
        swapab_stage_u16_aux_chunk<Policy>(s_aux, w_aux, n_base, step, n_dim, k_dim >> 6, tid);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)st; (void)cur; (void)lane;
        const SwapU32Pair pk = load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg);
        const uint32_t e0 = (static_cast<uint32_t>(swapab_load_u16_aux(s_aux, step, n_local + grp)) >> static_cast<uint32_t>(sb_i * 8)) & 3u;
        const uint32_t e1 = (static_cast<uint32_t>(swapab_load_u16_aux(s_aux, step, n_local + grp + 8)) >> static_cast<uint32_t>(sb_i * 8)) & 3u;
        return SwapFragA{
            mxfp4_s3_4(pk.v0 & 0xFFFFu, e0), mxfp4_s3_4(pk.v1 & 0xFFFFu, e1),
            mxfp4_s3_4(pk.v0 >> 16u, e0), mxfp4_s3_4(pk.v1 >> 16u, e1),
            0u, 0u, 0u, 0u
        };
    }
};
// @section:end swapab_w_mxfp4_s3

// @section:begin swapab_trellis_base
struct SwapWBaseTrellis : SwapWDefaults {
    struct State { uint32_t k0, k1; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)g_lut;
        const uint32_t tg = static_cast<uint32_t>(tid & 3);
        return State{trellis_k0(tg), trellis_k1(tg)};
    }
};
// @section:end swapab_trellis_base

// @section:begin swapab_w_trellis_2b
struct SwapWTrellis2b : SwapWBaseTrellis {
    // 2.0 bpw procedural bit-ring trellis Q3 (0 SMEM LUT, [N/16, K/16, 16] u32 layout)
    static constexpr int kWStageU4 = 8 * 4 * 4; // 128 u4 = 2 KiB/stage
    static constexpr bool kUnsignedW = true;
    static constexpr float kCenterMul = 22.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        if (tid < 128) {
            const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
            const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn = tid >> 4, rem = tid & 15;
            const int safe_nt = min(nt0 + tn, (n_dim - 1) >> 4);
            cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 4u + rem, (((nt0 + tn) << 4) < n_dim) ? 16 : 0);
        }
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)cur; (void)lane; (void)step;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 16;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 16;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        return SwapFragA{
            trellis_q3_u8x4(trellis_ring_state(t0[grp], t0[(grp - 1) & 15], u_tg), st.k0, st.k1),
            trellis_q3_u8x4(trellis_ring_state(t0[grp + 8], t0[(grp + 7) & 15], u_tg), st.k0, st.k1),
            trellis_q3_u8x4(trellis_ring_state(t1[grp], t1[(grp - 1) & 15], u_tg), st.k0, st.k1),
            trellis_q3_u8x4(trellis_ring_state(t1[grp + 8], t1[(grp + 7) & 15], u_tg), st.k0, st.k1),
            0u, 0u, 0u, 0u
        };
    }
};
// @section:end swapab_w_trellis_2b

// @section:begin swapab_w_trellis_4b
struct SwapWTrellis4b : SwapWBaseTrellis {
    // 4.0 bpw procedural bit-ring trellis Q4 + 2b fine plane ([N/16, K/16, 32] u32 layout)
    static constexpr int kWStageU4 = 8 * 4 * 8; // 256 u4 = 4 KiB/stage
    static constexpr bool kUnsignedW = true;
    static constexpr float kCenterMul = 37.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
        const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn = tid >> 5, rem = tid & 31;
        const int safe_nt = min(nt0 + tn, (n_dim - 1) >> 4);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 8u + rem, (((nt0 + tn) << 4) < n_dim) ? 16 : 0);
    }

    __device__ __forceinline__ static uint32_t dec_one(const uint32_t* tw, int r, int rp, uint32_t tg, uint32_t k0, uint32_t k1) {
        const uint32_t c = trellis_q4_u8x4(trellis_ring_state(tw[r], tw[rp], tg), k0, k1);
        const uint32_t f = (tw[16 + r] >> (tg << 1u)) & 0x03030303u;
        return c + f * 5u;
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)cur; (void)lane; (void)step;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4, p0 = (grp == 0) ? 15 : (grp - 1), p1 = grp + 7;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 32;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 32;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        return SwapFragA{
            dec_one(t0, grp, p0, u_tg, st.k0, st.k1), dec_one(t0, grp + 8, p1, u_tg, st.k0, st.k1),
            dec_one(t1, grp, p0, u_tg, st.k0, st.k1), dec_one(t1, grp + 8, p1, u_tg, st.k0, st.k1),
            0u, 0u, 0u, 0u
        };
    }
};
// @section:end swapab_w_trellis_4b

// @section:begin swapab_w_trellis_8b_pair
struct SwapWTrellis8bPair : SwapWBaseTrellis {
    // 8.0 bpw 2-limb unsigned u8.s8 coarse+fine trellis (14*(c-30) + 5*(f-31) - 2.5*x_sum) at 2 CTA/SM, 0 centering ALU ops.
    static constexpr int kWStageU4 = 8 * 4 * 16; // 512 u4 = 8 KiB/stage
    static constexpr bool kPairLimb = true;
    static constexpr bool kUnsignedW = true;
    static constexpr int kCenterA = 30;
    static constexpr int kCenterF = 31;
    static constexpr float kCenterMul = 2.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
        const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn0 = tid >> 6, tn1 = tn0 + 4, rem = tid & 63;
        const int snt0 = min(nt0 + tn0, (n_dim - 1) >> 4), snt1 = min(nt0 + tn1, (n_dim - 1) >> 4);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(snt0) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 16u + rem, (((nt0 + tn0) << 4) < n_dim) ? 16 : 0);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid + 256), wt + (static_cast<size_t>(snt1) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 16u + rem, (((nt0 + tn1) << 4) < n_dim) ? 16 : 0);
    }

    __device__ __forceinline__ static uint32_t dec_f6(const uint32_t* tw, int r, uint32_t tg) {
        const uint32_t* wf = tw + 16;
        const uint32_t lo = (wf[(r << 1) + (tg >> 1u)] >> ((tg & 1u) << 2u)) & 0x0F0F0F0Fu;
        const uint32_t hi = (wf[32 + r] >> (tg << 1u)) & 0x03030303u;
        return lo | (hi << 4u);
    }

    __device__ __forceinline__ static SwapFragA decode_a(const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg, int step = 0) {
        (void)s_aux; (void)cur; (void)lane; (void)step;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 64;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 64;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        return SwapFragA{
            trellis_q4_u8x4(trellis_ring_state(t0[grp], t0[(grp - 1) & 15], u_tg), st.k0, st.k1),
            trellis_q4_u8x4(trellis_ring_state(t0[grp + 8], t0[(grp + 7) & 15], u_tg), st.k0, st.k1),
            trellis_q4_u8x4(trellis_ring_state(t1[grp], t1[(grp - 1) & 15], u_tg), st.k0, st.k1),
            trellis_q4_u8x4(trellis_ring_state(t1[grp + 8], t1[(grp + 7) & 15], u_tg), st.k0, st.k1),
            dec_f6(t0, grp, u_tg), dec_f6(t0, grp + 8, u_tg),
            dec_f6(t1, grp, u_tg), dec_f6(t1, grp + 8, u_tg)
        };
    }
};
// @section:end swapab_w_trellis_8b_pair

// @section:begin swapab_epi_splitk_part
struct SwapEpiSplitkPart {
    // Deterministic Split-K Stage-1 writer: emits pre-scaled FP32 partial [split, M, N] (0 ATOM/RED).
    static constexpr int kSmemFloats = 0;
    template <typename Policy>
    __device__ __forceinline__ static void zero_empty_split(
        void* d_c, uint16_t* /*d_c_scales*/, int m_base, int n_base, int m_dim, int n_dim, int eff_m, int split_idx
    ) {
        // FP32_BOUNDARY(reason=split_partial, proof=Deterministic Split-K Stage-1 empty-split zero-fill into [S, M, N] FP32 partial workspace; 4*S*M*N bytes)
        float* d_part = reinterpret_cast<float*>(d_c) + static_cast<size_t>(split_idx) * static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
        for (int idx = static_cast<int>(threadIdx.x); idx < Policy::kBm * Policy::kBn; idx += Policy::kThreads) {
            const int r = m_base + (idx / Policy::kBn);
            const int c = n_base + (idx % Policy::kBn);
            if (r < eff_m && c < n_dim) {
                d_part[static_cast<size_t>(r) * static_cast<size_t>(n_dim) + static_cast<size_t>(c)] = 0.0f;
            }
        }
    }
    template <typename Policy, int kNSub, typename ValFn>
    __device__ __forceinline__ static void write(float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum, const void* __restrict__ /*res_in*/, const uint16_t* __restrict__ /*res_scales*/, void* __restrict__ d_c, uint16_t* __restrict__ /*d_c_scales*/, float /*mix_scale*/, int m_base, int n_base, int wm, int wn, int /*wid*/, int /*lane*/, int grp, int tg, int eff_m, int n_dim, int split_idx, int m_stride) {
        (void)s_epi;
        float* c_part = reinterpret_cast<float*>(d_c) + static_cast<size_t>(split_idx) * static_cast<size_t>(m_stride) * static_cast<size_t>(n_dim);
        swapab_write_plain_tile<Policy, kNSub>(c_part, eval_val, sa, sb_f16, sb_f32, x_sum, m_base, n_base, wm, wn, grp, tg, eff_m, n_dim);
    }
};
// @section:end swapab_epi_splitk_part

// @section:begin swapab_epi_splitk_part_ue8m7
template <typename PartCodec>
struct SwapEpiSplitkPartUe8m7 {
    // Deterministic Split-K Stage-1 writer: Pure-INT i16/i8 + UE8M7 per-128-group partials [S, M, N] (requires kBn == 128).
    static constexpr int kSmemFloats = SwapEpiStaged<PartCodec, SwapFwhtOff>::kSmemFloats;
    template <typename Policy>
    __device__ __forceinline__ static void zero_empty_split(
        void* d_c, uint16_t* d_c_scales, int m_base, int n_base, int m_dim, int n_dim, int eff_m, int split_idx
    ) {
        const int tid_z = static_cast<int>(threadIdx.x);
        const int vec_n = n_dim >> 2;
        const int n_grp = n_dim >> 7;
        constexpr int kTileVec = Policy::kBn >> 2;
        const size_t v_base = static_cast<size_t>(split_idx) * static_cast<size_t>(m_dim) * static_cast<size_t>(vec_n);
        for (int idx = tid_z; idx < Policy::kBm * kTileVec; idx += Policy::kThreads) {
            const int r = m_base + (idx / kTileVec);
            const int c4 = (n_base >> 2) + (idx % kTileVec);
            if (r < eff_m && c4 < vec_n) {
                const size_t off = v_base + static_cast<size_t>(r) * static_cast<size_t>(vec_n) + static_cast<size_t>(c4);
                if constexpr (PartCodec::kElemBytes == 2) {
                    reinterpret_cast<uint2*>(d_c)[off] = make_uint2(0u, 0u);
                } else {
                    reinterpret_cast<uint32_t*>(d_c)[off] = 0u;
                }
            }
        }
        const int grp_c = n_base >> 7;
        const size_t sc_base = static_cast<size_t>(split_idx) * static_cast<size_t>(m_dim) * static_cast<size_t>(n_grp);
        if (d_c_scales && grp_c < n_grp) {
            for (int r_off = tid_z; r_off < Policy::kBm; r_off += Policy::kThreads) {
                const int r = m_base + r_off;
                if (r < eff_m) {
                    d_c_scales[sc_base + static_cast<size_t>(r) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp_c)] = 0u;
                }
            }
        }
    }
    template <typename Policy, int kNSub, typename ValFn>
    __device__ __forceinline__ static void write(float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const float* __restrict__ sb_f32, const int32_t* __restrict__ x_sum, const void* __restrict__ /*res_in*/, const uint16_t* __restrict__ /*res_scales*/, void* __restrict__ d_c, uint16_t* __restrict__ d_c_scales, float /*mix_scale*/, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int eff_m, int n_dim, int split_idx, int m_stride) {
        const size_t part_el_off = static_cast<size_t>(split_idx) * static_cast<size_t>(m_stride) * static_cast<size_t>(n_dim);
        void* part_q = static_cast<uint8_t*>(d_c) + part_el_off * static_cast<size_t>(PartCodec::kElemBytes);
        uint16_t* part_sc = d_c_scales + static_cast<size_t>(split_idx) * static_cast<size_t>(m_stride) * static_cast<size_t>(n_dim >> 7);
        SwapEpiStaged<PartCodec, SwapFwhtOff>::template write<Policy, kNSub>(
            s_epi, eval_val, sa, sb_f16, sb_f32, x_sum,
            nullptr, nullptr, part_q, part_sc, 1.0f,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim
        );
    }
};
// @section:end swapab_epi_splitk_part_ue8m7

// @section:begin swapab_splitk_reduce_helper
struct SwapReduceCoords {
    int lane;
    int grp_idx;
    int row;
    int col;
};

template <typename Policy>
__device__ __forceinline__ bool swapab_reduce_init(int m_dim, int n_dim, const int* d_m_ptr, SwapReduceCoords& out) {
    const int eff_m = d_m_ptr ? *d_m_ptr : m_dim;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    out.lane = static_cast<int>(threadIdx.x) & 31;
    out.grp_idx = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid;
    out.row = static_cast<int>(blockIdx.y);
    out.col = out.grp_idx * 128 + (out.lane << 2);
    return (out.row < eff_m) && (out.grp_idx * 128 + 127 < n_dim);
}

__device__ __forceinline__ float4 swapab_load_f4_split_sum(const float* __restrict__ d_part, size_t plane_stride, size_t off, int n_splits) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(d_part + static_cast<size_t>(s) * plane_stride + off);
        s0 += p.x; s1 += p.y; s2 += p.z; s3 += p.w;
    }
    return make_float4(s0, s1, s2, s3);
}
// @section:end swapab_splitk_reduce_helper

// @section:begin swapab_epi_splitk_reduce
template <typename Policy, typename ResCodec, typename FwhtOp>
__device__ __forceinline__ void swapab_splitk_reduce_group128_impl(
    const float* __restrict__ d_part,
    const void* __restrict__ res_in,
    const uint16_t* __restrict__ res_scales,
    void* __restrict__ d_c,
    uint16_t* __restrict__ d_c_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int n_splits,
    const int* __restrict__ d_m_ptr
) {
    // Deterministic Stage-2 Split-K reduce: 1 warp = 1 row x 128 cols (float4 coalesced, fixed order s=0..S-1, 0 SMEM, 0 ATOM/RED).
    SwapReduceCoords rc{};
    if (!swapab_reduce_init<Policy>(m_dim, n_dim, d_m_ptr, rc)) {
        return;
    }
    const size_t plane_stride = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    const size_t off = static_cast<size_t>(rc.row) * static_cast<size_t>(n_dim) + static_cast<size_t>(rc.col);
    float4 sum = swapab_load_f4_split_sum(d_part, plane_stride, off, n_splits);
    FwhtOp::apply(sum.x, sum.y, sum.z, sum.w, rc.lane);
    ResCodec::store_group128(sum.x, sum.y, sum.z, sum.w, mix_scale, res_in, res_scales, d_c, d_c_scales, rc.row, rc.col, n_dim, rc.lane);
}
// @section:end swapab_epi_splitk_reduce

// @section:begin swapab_epi_splitk_reduce_ue8m7
template <typename Policy, typename PartCodec, typename ResCodec, typename FwhtOp>
__device__ __forceinline__ void swapab_splitk_reduce_group128_ue8m7_impl(
    const void* __restrict__ d_part,
    const uint16_t* __restrict__ d_part_scales,
    const void* __restrict__ res_in,
    const uint16_t* __restrict__ res_scales,
    void* __restrict__ d_c,
    uint16_t* __restrict__ d_c_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int n_splits,
    const int* __restrict__ d_m_ptr
) {
    // Deterministic Stage-2 Split-K reduce from Pure-INT i16/i8+UE8M7 partials (fixed order s=0..S-1, 0 SMEM, 0 ATOM/RED).
    SwapReduceCoords rc{};
    if (!swapab_reduce_init<Policy>(m_dim, n_dim, d_m_ptr, rc)) {
        return;
    }
    const int vec_n = n_dim >> 2;
    const int n_grp = n_dim >> 7;
    const size_t plane_vec = static_cast<size_t>(m_dim) * static_cast<size_t>(vec_n);
    const size_t plane_grp = static_cast<size_t>(m_dim) * static_cast<size_t>(n_grp);
    const size_t row_vec = static_cast<size_t>(rc.row) * static_cast<size_t>(vec_n) + static_cast<size_t>(rc.col >> 2);
    const size_t row_grp = static_cast<size_t>(rc.row) * static_cast<size_t>(n_grp) + static_cast<size_t>(rc.grp_idx);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float rs = ue8m7_to_f32(d_part_scales[static_cast<size_t>(s) * plane_grp + row_grp]);
        const size_t voff = static_cast<size_t>(s) * plane_vec + row_vec;
        const float4 p = PartCodec::dequant_vec4(d_part, voff, rs);
        s0 += p.x; s1 += p.y; s2 += p.z; s3 += p.w;
    }
    FwhtOp::apply(s0, s1, s2, s3, rc.lane);
    ResCodec::store_group128(s0, s1, s2, s3, mix_scale, res_in, res_scales, d_c, d_c_scales, rc.row, rc.col, n_dim, rc.lane);
}
// @section:end swapab_epi_splitk_reduce_ue8m7

// @section:begin swapab_step_helper
template <int kStages>
__device__ __forceinline__ int swapab_stage_idx(int it) {
    return (kStages == 3)
        ? (it - 3 * static_cast<int>((static_cast<uint32_t>(it) * 43691u) >> 17))
        : (it & 1);
}
// @section:end swapab_step_helper

// @section:begin swapab_tile_slice
template <typename Policy, typename WLoader, typename EpiWriter, typename LicmOp, bool kWritePartial, bool kUseDmPtr, bool kSplitK = false>
__device__ __forceinline__ void swapab_run_tile_slice(
    uint4* s_x_base, uint4* s_w_base, uint32_t* s_aux, float* s_epi, uint32_t s_x_ld0,
    const typename WLoader::State& w_state,
    const uint4* __restrict__ x_u4, const void* __restrict__ w_raw, const void* __restrict__ w_aux,
    const float* __restrict__ scale_a, const int32_t* __restrict__ x_sum,
    const uint16_t* __restrict__ scale_b_f16, const float* __restrict__ scale_b_f32,
    const void* __restrict__ res_in, const uint16_t* __restrict__ res_scales_in,
    void* __restrict__ d_c, uint16_t* __restrict__ d_c_scales,
    // FP32_BOUNDARY(reason=split_partial, proof=Stream-K bounded tile partials [rem_tiles, max_parts, kBm, kBn] consumed once by Stage-2 reduce)
    float* __restrict__ d_part_tile,
    bool do_write_part, float mix_scale, int m_base, int n_base, int eff_m, int n_dim, int k_dim, int k_u4,
    int step_start, int step_end, bool apply_x_sum,
    int tid, int lane, int wm, int wn, int wid, int grp, int tg,
    int split_idx = 0, int m_stride = 0
) {
    using G = SwapAbTileGeom<Policy>;
    constexpr int kBm = G::kBm, kBn = G::kBn, kStages = Policy::kStages;
    constexpr int kMPerW = G::kMPerW, kNPerW = G::kNPerW, kNSub = G::kNSub, kMp = G::kMp, kG = G::kG;
    constexpr int kXStageU4 = kBm * 4;
    constexpr int kWStageU4 = WLoader::kWStageU4;
    constexpr int kEpiFloats = EpiWriter::kSmemFloats;
    constexpr int32_t kInitAcc = WLoader::kGroupScale ? 0x4B400000 : 0;
    const int n_steps = step_end - step_start;

    int32_t acc[kNSub][kG][4];
    int32_t acc_f[WLoader::kPairLimb ? kNSub : 1][WLoader::kPairLimb ? kG : 1][4];
    float acc_g[WLoader::kGroupScale ? kNSub : 1][WLoader::kGroupScale ? kG : 1][4];
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
#pragma unroll
        for (int g = 0; g < kG; ++g) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[ns][g][r] = kInitAcc;
                if constexpr (WLoader::kPairLimb) acc_f[ns][g][r] = 0;
                if constexpr (WLoader::kGroupScale) acc_g[ns][g][r] = 0.0f;
            }
        }
    }

    if constexpr (WLoader::kHasStageInit) {
        WLoader::template stage_init<Policy>(s_aux, n_base, n_dim, k_dim, tid);
        __syncthreads();
    }
    auto swapab_issue_w = [&](int st_slot, int ld_st, bool force_aux) {
        WLoader::template stage<Policy>(s_w_base + st_slot * kWStageU4, s_aux, w_raw, w_aux, n_base, ld_st * 64, ld_st, st_slot, n_dim, k_dim, tid);
        if constexpr (WLoader::kStageAuxPerChunk) {
            if (force_aux || ((ld_st & WLoader::kAuxChunkStepMask) == 0)) {
                WLoader::template stage_aux_chunk<Policy>(s_aux, w_aux, n_base, ld_st, n_dim, k_dim, tid);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        const int ld_step = step_start + s;
        if (ld_step < step_end) {
            swapab_stage_x_tile<Policy>(s_x_base + s * kXStageU4, x_u4, m_base, ld_step * 64, eff_m, k_u4, tid);
            swapab_issue_w(s, ld_step, s == 0);
        }
        cp_async_commit();
    }
    cp_async_wait_group<kStages - 2>();
    __syncthreads();

#pragma unroll 1
    for (int it = 0; it < n_steps; ++it) {
        const int step = step_start + it;
        const int cur = swapab_stage_idx<kStages>(it);
        const int nxt_it = it + (kStages - 1);
        const int nxt_step = step_start + nxt_it;
        const int nxt = swapab_stage_idx<kStages>(nxt_it);
        const bool has_load = (nxt_step < step_end);
        const uint32_t sx_cur = LicmOp::pin(s_x_ld0 + static_cast<uint32_t>(cur * kXStageU4 * 16));

        SwapGroupScale gs[kNSub];
        if constexpr (WLoader::kGroupScale && !WLoader::kSubScale32) {
            if ((WLoader::kFlushPeriod == 1) || ((step & (WLoader::kFlushPeriod - 1)) == (WLoader::kFlushPeriod - 1))) {
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    gs[ns] = WLoader::load_group_scale(s_aux, w_aux, cur, step, n_base, wn * kNPerW + ns * 16, grp, n_dim, k_dim);
                }
            }
        }

        auto flush_gs = [&](const SwapGroupScale (&g_arr)[kNSub]) {
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) {
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    acc_g[ns][g][0] = fmaf(__int_as_float(acc[ns][g][0]) - 12582912.0f, g_arr[ns].g0, acc_g[ns][g][0]);
                    acc_g[ns][g][1] = fmaf(__int_as_float(acc[ns][g][1]) - 12582912.0f, g_arr[ns].g0, acc_g[ns][g][1]);
                    acc_g[ns][g][2] = fmaf(__int_as_float(acc[ns][g][2]) - 12582912.0f, g_arr[ns].g1, acc_g[ns][g][2]);
                    acc_g[ns][g][3] = fmaf(__int_as_float(acc[ns][g][3]) - 12582912.0f, g_arr[ns].g1, acc_g[ns][g][3]);
                    acc[ns][g][0] = acc[ns][g][1] = acc[ns][g][2] = acc[ns][g][3] = 0x4B400000;
                }
            }
        };

#pragma unroll
        for (int sb_i = 0; sb_i < 2; ++sb_i) {
            const uint32_t flip = sb_i ? 32u : 0u;
            uint32_t b0[4], b1[4];

            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], sx_cur ^ flip);
            const SwapFragA fa0 = WLoader::decode_a(s_w_base + cur * kWStageU4, s_aux, w_state, wn * kNPerW, sb_i, cur, lane, grp, tg, step);
            if (has_load && sb_i == 0) {
                swapab_stage_x_tile<Policy>(s_x_base + nxt * kXStageU4, x_u4, m_base, nxt_step * 64, eff_m, k_u4, tid);
            }
            SwapFragA fa1{};
            if constexpr (kNSub == 2) {
                fa1 = WLoader::decode_a(s_w_base + cur * kWStageU4, s_aux, w_state, wn * kNPerW + 16, sb_i, cur, lane, grp, tg, step);
            }
            if constexpr (WLoader::kEarlyIssueW) {
                if (sb_i == 1) {
                    if (has_load) {
                        swapab_issue_w(nxt, nxt_step, false);
                    }
                    cp_async_commit();
                }
            }

#pragma unroll
            for (int mp = 0; mp < kMp; ++mp) {
                ldmatrix_x4_next(b0, b1, mp, kMp, sx_cur, 1024u, flip);
                uint32_t* bc = (mp & 1) ? b1 : b0;
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    const SwapFragA& fa = (ns == 0) ? fa0 : fa1;
                    if constexpr (WLoader::kUnsignedW) {
                        mma_u8s8_m16n8k32(acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[0], bc[1], acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_u8s8_m16n8k32(acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3], fa.f0, fa.f1, fa.f2, fa.f3, bc[0], bc[1], acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3]);
                        }
                        mma_u8s8_m16n8k32(acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[2], bc[3], acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_u8s8_m16n8k32(acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3], fa.f0, fa.f1, fa.f2, fa.f3, bc[2], bc[3], acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3]);
                        }
                    } else {
                        mma_s8_m16n8k32(acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[0], bc[1], acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_s8_m16n8k32(acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3], fa.f0, fa.f1, fa.f2, fa.f3, bc[0], bc[1], acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3]);
                        }
                        mma_s8_m16n8k32(acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], fa.a0, fa.a1, fa.a2, fa.a3, bc[2], bc[3], acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_s8_m16n8k32(acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3], fa.f0, fa.f1, fa.f2, fa.f3, bc[2], bc[3], acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3]);
                        }
                    }
                }
            }

            if constexpr (WLoader::kGroupScale && WLoader::kSubScale32) {
                SwapGroupScale gsb[kNSub];
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    gsb[ns] = WLoader::load_group_scale(s_aux, w_aux, cur, step * 2 + sb_i, n_base, wn * kNPerW + ns * 16, grp, n_dim, k_dim);
                }
                flush_gs(gsb);
            }

            if constexpr (!WLoader::kEarlyIssueW) {
                if (sb_i == 1) {
                    if (has_load) {
                        swapab_issue_w(nxt, nxt_step, false);
                    }
                    cp_async_commit();
                }
            }
        }

        if constexpr (WLoader::kGroupScale && !WLoader::kSubScale32) {
            if ((WLoader::kFlushPeriod == 1) || ((step & (WLoader::kFlushPeriod - 1)) == (WLoader::kFlushPeriod - 1))) {
                flush_gs(gs);
            }
        }

        cp_async_wait_group<kStages - 2>();
        __syncthreads();
    }

    cp_async_wait_group<0>();
    if constexpr (kEpiFloats > 0) {
        __syncthreads();
    }

    auto eval_val = [&](int ns, int g, int r, int32_t xm) -> float {
        if constexpr (WLoader::kGroupScale) {
            return acc_g[ns][g][r];
        } else if constexpr (WLoader::kPairLimb) {
            const int32_t c_acc = WLoader::kUnsignedW ? (acc[ns][g][r] - WLoader::kCenterA * xm) : acc[ns][g][r];
            const int32_t f_acc = WLoader::kUnsignedW ? (acc_f[ns][g][r] - WLoader::kCenterF * xm) : acc_f[ns][g][r];
            if constexpr (WLoader::kHasPostMul) {
                return fmaf(WLoader::post_mul(), static_cast<float>(c_acc * WLoader::kLimbScaleA + f_acc * WLoader::kLimbScaleF), -WLoader::center_mul() * static_cast<float>(xm));
            } else {
                return static_cast<float>(c_acc * WLoader::kLimbScaleA + f_acc * WLoader::kLimbScaleF) - WLoader::kCenterMul * static_cast<float>(xm);
            }
        } else if constexpr (WLoader::kUnsignedW) {
            if constexpr (WLoader::kHasPostMul) {
                return fmaf(WLoader::post_mul(), static_cast<float>(acc[ns][g][r]), -WLoader::center_mul() * static_cast<float>(xm));
            } else {
                return static_cast<float>(acc[ns][g][r]) - WLoader::kCenterMul * static_cast<float>(xm);
            }
        } else {
            return static_cast<float>(acc[ns][g][r]);
        }
    };

    bool wrote_part = false;
    if constexpr (kWritePartial) {
        if (do_write_part && d_part_tile) {
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) {
                const int lc0 = wn * kNPerW + ns * 16 + grp;
                const int lc1 = lc0 + 8;
                const int c0 = n_base + lc0;
                const int c1 = n_base + lc1;
                const float sr0 = scale_b_f32 ? ((c0 < n_dim) ? scale_b_f32[c0] : 0.0f) : ((scale_b_f16 && c0 < n_dim) ? f16_bits_to_f32(scale_b_f16[c0]) : 1.0f);
                const float sr1 = scale_b_f32 ? ((c1 < n_dim) ? scale_b_f32[c1] : 0.0f) : ((scale_b_f16 && c1 < n_dim) ? f16_bits_to_f32(scale_b_f16[c1]) : 1.0f);
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    const int lr0 = wm * kMPerW + g * 8 + tg * 2;
                    const int lr1 = lr0 + 1;
                    const int r0 = m_base + lr0;
                    const int r1 = m_base + lr1;
                    const float sc0 = (r0 < eff_m) ? (scale_a ? scale_a[r0] : 1.0f) : 0.0f;
                    const float sc1 = (r1 < eff_m) ? (scale_a ? scale_a[r1] : 1.0f) : 0.0f;
                    const int32_t xm0 = (apply_x_sum && x_sum && r0 < eff_m) ? x_sum[r0] : 0;
                    const int32_t xm1 = (apply_x_sum && x_sum && r1 < eff_m) ? x_sum[r1] : 0;
                    if (r0 < eff_m && c0 < n_dim) d_part_tile[lr0 * kBn + lc0] = eval_val(ns, g, 0, xm0) * (sc0 * sr0);
                    if (r0 < eff_m && c1 < n_dim) d_part_tile[lr0 * kBn + lc1] = eval_val(ns, g, 2, xm0) * (sc0 * sr1);
                    if (r1 < eff_m && c0 < n_dim) d_part_tile[lr1 * kBn + lc0] = eval_val(ns, g, 1, xm1) * (sc1 * sr0);
                    if (r1 < eff_m && c1 < n_dim) d_part_tile[lr1 * kBn + lc1] = eval_val(ns, g, 3, xm1) * (sc1 * sr1);
                }
            }
            wrote_part = true;
        }
    }
    if (!wrote_part) {
        if constexpr (kSplitK) {
            const int32_t* eff_x_sum = apply_x_sum ? x_sum : nullptr;
            EpiWriter::template write<Policy, kNSub>(
                s_epi, eval_val, scale_a, scale_b_f16, scale_b_f32, eff_x_sum, res_in, res_scales_in, d_c, d_c_scales, mix_scale,
                m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, split_idx, m_stride
            );
        } else {
            EpiWriter::template write<Policy, kNSub>(
                s_epi, eval_val, scale_a, scale_b_f16, scale_b_f32, x_sum, res_in, res_scales_in, d_c, d_c_scales, mix_scale,
                m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim
            );
        }
    }
}
// @section:end swapab_tile_slice

// @section:begin swapab_core
struct SwapModeDirect {
    static constexpr bool kStreamK = false;
};

template <typename Policy, typename WLoader, typename EpiWriter, typename LicmOp, bool kSplitK = false, bool kUseDmPtr = false, int kPartElemBytes = 0, typename Mode = SwapModeDirect>
__device__ __forceinline__ void imma_swapab_sm80_impl(
    const uint4* __restrict__ x_u4,
    const void* __restrict__ w_raw,
    const uint32_t* __restrict__ g_lut,
    const void* __restrict__ w_aux,
    const float* __restrict__ scale_a,
    const int32_t* __restrict__ x_sum,
    const uint16_t* __restrict__ scale_b_f16,
    const void* __restrict__ res_in,
    const uint16_t* __restrict__ res_scales_in,
    void* __restrict__ d_c,
    uint16_t* __restrict__ d_c_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim,
    int n_splits = 1,
    int k_step_align = 1,
    const int* __restrict__ d_m_ptr = nullptr,
    const float* __restrict__ scale_b_f32 = nullptr,
    // FP32_BOUNDARY(reason=split_partial, proof=Stream-K bounded tile partials [rem_tiles, max_parts, kBm, kBn] 4 B/elem consumed once by Stage-2 reduce; nullptr when !kStreamK)
    float* __restrict__ d_part = nullptr,
    int steady_tiles = 0,
    int max_parts = 1
) {
    (void)kPartElemBytes;
    const int eff_m = kUseDmPtr ? (d_m_ptr ? min(m_dim, *d_m_ptr) : m_dim) : m_dim;
    int m_base = 0, n_base = 0, step_start = 0, step_end = (k_dim >> 6), split_idx = 0;
    if constexpr (!Mode::kStreamK) {
        const uint64_t cta_mb = cta_swizzle_group_m((m_dim + Policy::kBm - 1) / Policy::kBm, (n_dim + Policy::kBn - 1) / Policy::kBn, Policy::kGroupM);
        m_base = static_cast<int>(cta_mb >> 32u) * Policy::kBm;
        n_base = static_cast<int>(cta_mb & 0xFFFFFFFFu) * Policy::kBn;
        if constexpr (kUseDmPtr) {
            if (d_m_ptr && m_base >= eff_m) {
                return;
            }
        }
        split_idx = kSplitK ? static_cast<int>(blockIdx.z) : 0;
        if constexpr (kSplitK) {
            const int n_k_total = k_dim >> 6;
            const int align_st = (k_step_align > 1) ? k_step_align : 1;
            const int n_chunks = max(1, n_k_total / align_st);
            const int eff_splits = max(1, n_splits);
            const int base_ch = n_chunks / eff_splits;
            const int rem_ch = n_chunks % eff_splits;
            const int ch_start = split_idx * base_ch + min(split_idx, rem_ch);
            const int ch_cnt = base_ch + ((split_idx < rem_ch) ? 1 : 0);
            step_start = ch_start * align_st;
            step_end = (ch_start + ch_cnt >= n_chunks) ? n_k_total : ((ch_start + ch_cnt) * align_st);
            if (step_start >= step_end) {
                EpiWriter::template zero_empty_split<Policy>(d_c, d_c_scales, m_base, n_base, m_dim, n_dim, eff_m, split_idx);
                return;
            }
        }
    } else {
        if (((eff_m + Policy::kBm - 1) / Policy::kBm) * ((n_dim + Policy::kBn - 1) / Policy::kBn) <= 0 || (k_dim >> 6) <= 0) {
            return;
        }
    }

    __shared__ uint4 s_x[Policy::kStages][Policy::kBm * 4];
    __shared__ uint4 s_w[Policy::kStages][WLoader::kWStageU4];
    __shared__ uint32_t s_aux[WLoader::kAuxWords > 0 ? WLoader::kAuxWords : 1];
    constexpr bool kAliasEpiOnX = (EpiWriter::kSmemFloats > 0) && (Policy::kStages * Policy::kBm * 16 >= EpiWriter::kSmemFloats);
    // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=0-BC XOR-swizzled 16x128 FP32 epilogue tile aliased over dead s_x after __syncthreads() when bm>=64; 8192 B only when bm<64)
    __shared__ float s_epi_sep[(!kAliasEpiOnX && EpiWriter::kSmemFloats > 0) ? EpiWriter::kSmemFloats : 1];
    float* const s_epi = kAliasEpiOnX ? reinterpret_cast<float*>(&s_x[0][0]) : s_epi_sep;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid / Policy::kWarpsN;
    const int wn = wid % Policy::kWarpsN;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;
    const int k_u4 = k_dim >> 4;
    const typename WLoader::State w_state = WLoader::template init<Policy>(s_aux, g_lut, tid);
    const int xr = wm * (Policy::kBm / Policy::kWarpsM) + ((mat >> 1) << 3) + lr;
    const uint32_t s_x_ld0 = smem_u32_addr(s_x[0] + xr * 4 + swizzle_col_u4(xr, mat & 1, 1, 3));

    if constexpr (Mode::kStreamK) {
        const int grid_m = (eff_m + Policy::kBm - 1) / Policy::kBm;
        const int grid_n = (n_dim + Policy::kBn - 1) / Policy::kBn;
        const int g0 = grid_m * grid_n;
        const int n_ctas = static_cast<int>(gridDim.x);
        const int cta_id = static_cast<int>(blockIdx.x);
        const int n_k_total = k_dim >> 6;
        const int align_st = (k_step_align > 1) ? k_step_align : 1;
        const int n_chunks = max(1, n_k_total / align_st);
        const int eff_steady = min(max(0, steady_tiles), g0);
        const int rem_tiles = g0 - eff_steady;
        const int total_iters = rem_tiles * n_chunks;
        const int eff_ctas = (rem_tiles > 0) ? min(n_ctas, total_iters) : 0;
        const int safe_eff_ctas = (eff_ctas > 0) ? eff_ctas : 1;
        const int safe_total_iters = (total_iters > 0) ? total_iters : 1;
        const int base_it = (eff_ctas > 0) ? (total_iters / eff_ctas) : 0;
        const int rem_it = (eff_ctas > 0) ? (total_iters - base_it * eff_ctas) : 0;
        const int it_start = cta_id * base_it + min(cta_id, rem_it);
        const int it_end = it_start + base_it + ((cta_id < rem_it) ? 1 : 0);

        // Closed-form bounded loop over Phase A steady tiles then Phase B Stream-K tiles (CTA-uniform, 1x inlined slice, 0 ATOM/RED).
        const int n_a = (cta_id < eff_steady) ? ((eff_steady - 1 - cta_id) / n_ctas + 1) : 0;
        const int has_b = (cta_id < eff_ctas && it_end > it_start) ? 1 : 0;
        const int t0_b = has_b ? (it_start / n_chunks) : 0;
        const int t1_b = has_b ? ((it_end - 1) / n_chunks) : -1;
        const int n_b = has_b ? (t1_b - t0_b + 1) : 0;
        const int n_passes = n_a + n_b;
        for (int pass = 0; pass < n_passes; ++pass) {
            const bool in_b = (pass >= n_a);
            const int local_t = in_b ? (t0_b + (pass - n_a)) : 0;
            const int tile_id = in_b ? (eff_steady + local_t) : (cta_id + pass * n_ctas);
            const int lo_it = (it_start > local_t * n_chunks) ? it_start : (local_t * n_chunks);
            const int hi_it = (it_end < (local_t + 1) * n_chunks) ? it_end : ((local_t + 1) * n_chunks);
            const int ch_0 = in_b ? (lo_it - local_t * n_chunks) : 0;
            const int ch_1 = in_b ? (hi_it - local_t * n_chunks) : 0;
            // Keep owner_cta at top level (never inside `?:`) so static analyzers inline it cleanly.
            const int c0_raw = Mode::owner_cta(local_t * n_chunks, safe_total_iters, safe_eff_ctas);
            const int c1_raw = Mode::owner_cta((local_t + 1) * n_chunks - 1, safe_total_iters, safe_eff_ctas);
            const int c0 = in_b ? c0_raw : 0;
            const int c1 = in_b ? c1_raw : 0;
            const bool write_part = in_b && (c0 != c1);
            const int part_idx = write_part ? (cta_id - c0) : 0;
            const int step_s = write_part ? (ch_0 * align_st) : 0;
            const int step_e = write_part ? ((ch_1 >= n_chunks) ? n_k_total : (ch_1 * align_st)) : n_k_total;
            const int bn_i = tile_id / grid_m;
            const int bm_i = tile_id - bn_i * grid_m;
            float* ptile = d_part + static_cast<size_t>(write_part ? (static_cast<size_t>(local_t) * static_cast<size_t>(max_parts) + static_cast<size_t>(part_idx)) : 0u) * static_cast<size_t>(Policy::kBm * Policy::kBn);
            swapab_run_tile_slice<Policy, WLoader, EpiWriter, LicmOp, true, kUseDmPtr>(
                &s_x[0][0], &s_w[0][0], s_aux, s_epi, s_x_ld0, w_state,
                x_u4, w_raw, w_aux, scale_a, x_sum, scale_b_f16, scale_b_f32, res_in, res_scales_in,
                d_c, d_c_scales, ptile, write_part, mix_scale, bm_i * Policy::kBm, bn_i * Policy::kBn, eff_m, n_dim, k_dim, k_u4,
                step_s, step_e, (!write_part || part_idx == 0), tid, lane, wm, wn, wid, grp, tg
            );
            __syncthreads();
        }
    } else if constexpr (kSplitK) {
        swapab_run_tile_slice<Policy, WLoader, EpiWriter, LicmOp, false, kUseDmPtr, true>(
            &s_x[0][0], &s_w[0][0], s_aux, s_epi, s_x_ld0, w_state,
            x_u4, w_raw, w_aux, scale_a, x_sum, scale_b_f16, scale_b_f32, res_in, res_scales_in,
            d_c, d_c_scales, nullptr, false, mix_scale, m_base, n_base, eff_m, n_dim, k_dim, k_u4,
            step_start, step_end, (split_idx == 0), tid, lane, wm, wn, wid, grp, tg, split_idx, m_dim
        );
    } else {
        swapab_run_tile_slice<Policy, WLoader, EpiWriter, LicmOp, false, kUseDmPtr>(
            &s_x[0][0], &s_w[0][0], s_aux, s_epi, s_x_ld0, w_state,
            x_u4, w_raw, w_aux, scale_a, x_sum, scale_b_f16, scale_b_f32, res_in, res_scales_in,
            d_c, d_c_scales, nullptr, false, mix_scale, m_base, n_base, eff_m, n_dim, k_dim, k_u4,
            step_start, step_end, true, tid, lane, wm, wn, wid, grp, tg
        );
    }
}
// @section:end swapab_core

// @section:begin swapab_streamk_core
struct SwapModeStreamK {
    static constexpr bool kStreamK = true;

    __device__ __forceinline__ static int owner_cta(int gi, int total_iters, int n_ctas) {
        const int base = total_iters / n_ctas;
        const int rem = total_iters - base * n_ctas;
        const int big = rem * (base + 1);
        const int safe_base = (base > 1) ? base : 1;
        return (gi < big) ? (gi / (base + 1)) : (rem + (gi - big) / safe_base);
    }
};

template <typename Policy>
__device__ __forceinline__ void swapab_streamk_reduce_impl(
    const float* __restrict__ d_part,
    // FP32_BOUNDARY(reason=host_boundary, proof=Stream-K Stage-2 merged FP32 output matrix [M, N]; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim,
    int steady_tiles,
    int max_parts,
    int n_ctas_s1,
    int k_step_align,
    const int* __restrict__ d_m_ptr = nullptr
) {
    // Deterministic Stage-2 Stream-K merge (0 ATOM/RED, ascending p=0..c1-c0, coalesced per tile).
    constexpr int kBm = Policy::kBm;
    constexpr int kBn = Policy::kBn;
    constexpr int kTileElems = kBm * kBn;
    const int eff_m = d_m_ptr ? min(m_dim, *d_m_ptr) : m_dim;
    const int grid_m = (eff_m + kBm - 1) / kBm;
    const int grid_n = (n_dim + kBn - 1) / kBn;
    const int g0 = grid_m * grid_n;
    const int eff_steady = min(max(0, steady_tiles), g0);
    const int rem_tiles = g0 - eff_steady;
    const int local_t = static_cast<int>(blockIdx.x);
    if (local_t >= rem_tiles || rem_tiles <= 0) {
        return;
    }
    const int n_k_total = k_dim >> 6;
    const int align_st = (k_step_align > 1) ? k_step_align : 1;
    if (n_k_total <= 0) {
        return;
    }
    const int n_chunks = max(1, n_k_total / align_st);
    const int total_iters = rem_tiles * n_chunks;
    const int eff_ctas = min(n_ctas_s1, total_iters);
    if (eff_ctas <= 0) {
        return;
    }
    const int c0 = SwapModeStreamK::owner_cta(local_t * n_chunks, total_iters, eff_ctas);
    const int c1 = SwapModeStreamK::owner_cta((local_t + 1) * n_chunks - 1, total_iters, eff_ctas);
    if (c0 == c1) {
        return;
    }
    const int n_parts = c1 - c0 + 1;
    const int tile_id = eff_steady + local_t;
    const int n_base = (tile_id / grid_m) * kBn;
    const int m_base = (tile_id % grid_m) * kBm;
    const float* pbase = d_part + (static_cast<size_t>(local_t) * static_cast<size_t>(max_parts)) * static_cast<size_t>(kTileElems);
    if ((n_dim & 3) == 0 && (kBn & 3) == 0) {
        constexpr int kTileU4 = kTileElems >> 2;
        constexpr int kBnU4 = kBn >> 2;
        const float4* pbase4 = reinterpret_cast<const float4*>(pbase);
        float4* dc4 = reinterpret_cast<float4*>(d_c);
        const int n_dim4 = n_dim >> 2;
        for (int idx4 = static_cast<int>(threadIdx.x); idx4 < kTileU4; idx4 += Policy::kThreads) {
            const int lr = idx4 / kBnU4;
            const int lc4 = idx4 - lr * kBnU4;
            const int r = m_base + lr;
            const int c4 = (n_base >> 2) + lc4;
            if (r < eff_m && c4 < n_dim4) {
                float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
                for (int p = 0; p < max_parts; ++p) {
                    if (p < n_parts) {
                        const float4 v = pbase4[static_cast<size_t>(p) * static_cast<size_t>(kTileU4) + static_cast<size_t>(idx4)];
                        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                    }
                }
                dc4[static_cast<size_t>(r) * static_cast<size_t>(n_dim4) + static_cast<size_t>(c4)] = acc;
            }
        }
    } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < kTileElems; idx += Policy::kThreads) {
            const int lr = idx / kBn;
            const int lc = idx - lr * kBn;
            const int r = m_base + lr;
            const int c = n_base + lc;
            if (r < eff_m && c < n_dim) {
                float acc = 0.0f;
                for (int p = 0; p < max_parts; ++p) {
                    if (p < n_parts) {
                        acc += pbase[static_cast<size_t>(p) * static_cast<size_t>(kTileElems) + static_cast<size_t>(idx)];
                    }
                }
                d_c[static_cast<size_t>(r) * static_cast<size_t>(n_dim) + static_cast<size_t>(c)] = acc;
            }
        }
    }
}
// @section:end swapab_streamk_core

}  // namespace gpu_triage_cg
