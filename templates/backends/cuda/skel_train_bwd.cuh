#pragma once
// Training backward kernels (zero #if __CUDA_ARCH__, zero FP16/BF16 global/SMEM intermediates):
//   - ozaki2_crt_gemm: Ozaki Scheme II CRT IMMA.16832.S8 ({256,255,253,251}, FMA magic-bias mod, 0 .satfinite).
//   - fp8_bwd_2lvl: sm_89+ QMMA.16832.F32.E4M3.E4M3 with 2-level FP32 promotion every K=128 (4 MMA groups).
//   - rmsnorm_bwd: fused dX + deterministic per-row dGamma partial (0 ATOM/RED).
//   - rope_bwd: zero-spill inline FP64 Horner exp + 2-word Cody-Waite 2*pi -> __sincosf (0 B stack).
//   - swiglu_bwd / sqrelu_bwd: Cody-Waite zero-MUFU SwiGLU & Squared-ReLU backward.
//   - cross_entropy_bwd: chunked online softmax + CE gradient (0 full-vocab FP32 buffer).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin train_bwd_row_ctx
template <typename Policy>
__device__ __forceinline__ int train_warp_row() {
    return static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
}
// @section:end train_bwd_row_ctx

// @section:begin train_bwd_ozaki2_crt
// Exact centered residue in [-floor(m/2), floor(m/2)] packed into int8 byte via FFMA magic bias (0 F2I, 0 IMAD.HI).
__device__ __forceinline__ uint32_t crt_mod_s8_byte(int32_t x, float inv_m, float m_f, int32_t m_i) {
    if (m_i == 256) {
        return static_cast<uint32_t>(x) & 0xFFu;
    }
    const float xf = static_cast<float>(x);
    const float q = __fmaf_rn(xf, inv_m, 12582912.0f) - 12582912.0f;
    const float rf = __fmaf_rn(-q, m_f, xf);
    const int32_t r = __float_as_int(rf + 12582912.0f) - 0x4B400000;
    return static_cast<uint32_t>(r) & 0xFFu;
}

__device__ __forceinline__ int crt_smem_swz(int r, int k) {
    return (((k & 3) ^ (r & 3)) << 3) | ((k >> 2) ^ (r & 4));
}

__device__ __forceinline__ uint32_t crt_pack4_swz(const int32_t* row_ptr, int r, int k_off, float inv_m, float m_f, int32_t m_i) {
    return crt_mod_s8_byte(row_ptr[crt_smem_swz(r, k_off)], inv_m, m_f, m_i)
        | (crt_mod_s8_byte(row_ptr[crt_smem_swz(r, k_off + 1)], inv_m, m_f, m_i) << 8u)
        | (crt_mod_s8_byte(row_ptr[crt_smem_swz(r, k_off + 2)], inv_m, m_f, m_i) << 16u)
        | (crt_mod_s8_byte(row_ptr[crt_smem_swz(r, k_off + 3)], inv_m, m_f, m_i) << 24u);
}

__device__ __forceinline__ uint32_t crt_pos_mod(int32_t x, uint32_t m) {
    const int32_t mi = static_cast<int32_t>(m);
    int32_t r = x % mi;
    if (r < 0) {
        r += mi;
    }
    return static_cast<uint32_t>(r);
}

// Exact Garner mixed-radix CRT reconstruction for pairwise coprime moduli {256, 255, 253, 251}.
// Product P = 4,145,475,840; exact signed range [-2,072,737,920, +2,072,737,919].
__device__ __forceinline__ uint32_t crt_red_u32(uint32_t v, float inv_m, float m_f, uint32_t m_u) {
    const float vf = static_cast<float>(v);
    const float q = floorf(vf * inv_m);
    int32_t r = static_cast<int32_t>(v) - static_cast<int32_t>(__float_as_int(q + 12582912.0f) - 0x4B400000) * static_cast<int32_t>(m_u);
    if (r < 0) r += static_cast<int32_t>(m_u);
    if (static_cast<uint32_t>(r) >= m_u) r -= static_cast<int32_t>(m_u);
    (void)m_f;
    return static_cast<uint32_t>(r);
}

__device__ __forceinline__ int32_t crt_garner_reconstruct(int32_t r0, int32_t r1, int32_t r2, int32_t r3) {
    const uint32_t x0 = static_cast<uint32_t>(r0) & 255u;
    const uint32_t u1 = crt_pos_mod(r1, 255u);
    const uint32_t u2 = crt_pos_mod(r2, 253u);
    const uint32_t u3 = crt_pos_mod(r3, 251u);
    // inv(256 mod 255)=1, inv(256 mod 253)=169, inv(255 mod 253)=127
    // inv(256 mod 251)=201, inv(255 mod 251)=63,  inv(253 mod 251)=126
    const uint32_t x0_255 = (x0 >= 255u) ? (x0 - 255u) : x0;
    const uint32_t x0_253 = (x0 >= 253u) ? (x0 - 253u) : x0;
    const uint32_t x0_251 = (x0 >= 251u) ? (x0 - 251u) : x0;
    const uint32_t d1 = u1 + 255u - x0_255;
    const uint32_t x1 = (d1 >= 255u) ? (d1 - 255u) : d1;
    const uint32_t x1_253 = (x1 >= 253u) ? (x1 - 253u) : x1;
    const uint32_t x1_251 = (x1 >= 251u) ? (x1 - 251u) : x1;
    const uint32_t t2 = crt_red_u32((u2 + 253u - x0_253) * 169u, 1.0f / 253.0f, 253.0f, 253u);
    const uint32_t x2 = crt_red_u32((t2 + 253u - x1_253) * 127u, 1.0f / 253.0f, 253.0f, 253u);
    const uint32_t x2_251 = (x2 >= 251u) ? (x2 - 251u) : x2;
    uint32_t t3 = crt_red_u32((u3 + 251u - x0_251) * 201u, 1.0f / 251.0f, 251.0f, 251u);
    t3 = crt_red_u32((t3 + 251u - x1_251) * 63u, 1.0f / 251.0f, 251.0f, 251u);
    const uint32_t x3 = crt_red_u32((t3 + 251u - x2_251) * 126u, 1.0f / 251.0f, 251.0f, 251u);
    constexpr uint32_t kModProd = 4145475840u;   // 256 * 255 * 253 * 251
    constexpr uint32_t kHalfProd = 2072737920u;  // kModProd / 2
    const uint32_t val = x0 + 256u * (x1 + 255u * (x2 + 253u * x3));
    return (val >= kHalfProd) ? static_cast<int32_t>(val - kModProd) : static_cast<int32_t>(val);
}

template <typename Policy>
__device__ __forceinline__ void train_ozaki2_crt_gemm_impl(
    const int32_t* __restrict__ a_i32,
    const int32_t* __restrict__ b_i32,
    int32_t* __restrict__ c_i32,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // 4-warp CTA computes one 16x32 output tile via coalesced 0-BC XOR-swizzled SMEM (0 B padding, 32/32 banks).
    // 4 coprime IMMA.16832.S8 accumulators per warp (WRAP mod 2^32, 0 .satfinite).
    __shared__ int32_t s_a[16][32];
    __shared__ int32_t s_b[32][32];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 16, n_cta_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = n_cta_base + wid * 8, mr0 = m_base + (lane >> 2), mr1 = mr0 + 8;
    const int nr0_local = wid * 8 + (lane >> 2), k_ld = lane, r_ld_a = wid;

    int32_t acc0[4] = {0, 0, 0, 0};
    int32_t acc1[4] = {0, 0, 0, 0};
    int32_t acc2[4] = {0, 0, 0, 0};
    int32_t acc3[4] = {0, 0, 0, 0};
    constexpr int32_t kMods[4] = {256, 255, 253, 251};
    constexpr float kInvM[4] = {1.0f / 256.0f, 1.0f / 255.0f, 1.0f / 253.0f, 1.0f / 251.0f};
    constexpr float kModF[4] = {256.0f, 255.0f, 253.0f, 251.0f};

    for (int k0 = 0; k0 < k_dim; k0 += 32) {
        const int gk = k0 + k_ld;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lr = r_ld_a + s * 4;
            const int gm = m_base + lr;
            s_a[lr][crt_smem_swz(lr, k_ld)] = (gm < m_dim && gk < k_dim) ? a_i32[static_cast<size_t>(gm) * static_cast<size_t>(k_dim) + gk] : 0;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int lr = wid + s * 4;
            const int gn = n_cta_base + lr;
            s_b[lr][crt_smem_swz(lr, k_ld)] = (gn < n_dim && gk < k_dim) ? b_i32[static_cast<size_t>(gn) * static_cast<size_t>(k_dim) + gk] : 0;
        }
        __syncthreads();
        const int kl = tg * 4;
        const int kh = kl + 16;
        const int ar0 = lane >> 2;
        const int ar1 = ar0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t a0 = crt_pack4_swz(s_a[ar0], ar0, kl, kInvM[mi], kModF[mi], kMods[mi]);
            const uint32_t a1 = crt_pack4_swz(s_a[ar1], ar1, kl, kInvM[mi], kModF[mi], kMods[mi]);
            const uint32_t a2 = crt_pack4_swz(s_a[ar0], ar0, kh, kInvM[mi], kModF[mi], kMods[mi]);
            const uint32_t a3 = crt_pack4_swz(s_a[ar1], ar1, kh, kInvM[mi], kModF[mi], kMods[mi]);
            const uint32_t b0 = crt_pack4_swz(s_b[nr0_local], nr0_local, kl, kInvM[mi], kModF[mi], kMods[mi]);
            const uint32_t b1 = crt_pack4_swz(s_b[nr0_local], nr0_local, kh, kInvM[mi], kModF[mi], kMods[mi]);
            mma_s8_m16n8k32(acc0[mi], acc1[mi], acc2[mi], acc3[mi], a0, a1, a2, a3, b0, b1, acc0[mi], acc1[mi], acc2[mi], acc3[mi]);
        }
        __syncthreads();
    }

    const int c0 = n_base + tg * 2;
    const int c1 = c0 + 1;
    if (mr0 < m_dim && c0 < n_dim) {
        c_i32[static_cast<size_t>(mr0) * n_dim + c0] = crt_garner_reconstruct(acc0[0], acc0[1], acc0[2], acc0[3]);
    }
    if (mr0 < m_dim && c1 < n_dim) {
        c_i32[static_cast<size_t>(mr0) * n_dim + c1] = crt_garner_reconstruct(acc1[0], acc1[1], acc1[2], acc1[3]);
    }
    if (mr1 < m_dim && c0 < n_dim) {
        c_i32[static_cast<size_t>(mr1) * n_dim + c0] = crt_garner_reconstruct(acc2[0], acc2[1], acc2[2], acc2[3]);
    }
    if (mr1 < m_dim && c1 < n_dim) {
        c_i32[static_cast<size_t>(mr1) * n_dim + c1] = crt_garner_reconstruct(acc3[0], acc3[1], acc3[2], acc3[3]);
    }
}
// @section:end train_bwd_ozaki2_crt

// @section:begin train_bwd_ozaki3
// Ozaki-I 3-slice unsigned sub-leading encoding (s8 + u8 + u8 -> 7+8+8 = 23 mantissa bits, 0 .satfinite)
// with GPU-resident Exponent Span Capacity (ESC) adaptive slice count (1..3 slices, 0 host sync).
__device__ __forceinline__ int oz3_smem_swz(int r, int k) {
    return (((k & 3) ^ (r & 3)) << 3) | ((k >> 2) ^ (r & 4));
}

struct Oz3Row4 {
    uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ Oz3Row4 oz3_load_row4_swz(const int32_t* row_ptr, int r, int k_off) {
    return Oz3Row4{
        static_cast<uint32_t>(row_ptr[oz3_smem_swz(r, k_off)]),
        static_cast<uint32_t>(row_ptr[oz3_smem_swz(r, k_off + 1)]),
        static_cast<uint32_t>(row_ptr[oz3_smem_swz(r, k_off + 2)]),
        static_cast<uint32_t>(row_ptr[oz3_smem_swz(r, k_off + 3)]),
    };
}

__device__ __forceinline__ uint32_t oz3_slice_pack4(const Oz3Row4& x, int slice_idx) {
    const uint32_t b = static_cast<uint32_t>(2 - slice_idx);
    const uint32_t sel01 = b | ((b + 4u) << 4u);
    const uint32_t p01 = __byte_perm(x.w0, x.w1, sel01);
    const uint32_t p23 = __byte_perm(x.w2, x.w3, sel01);
    return __byte_perm(p01, p23, 0x5410u);
}

template <typename Policy>
__device__ __forceinline__ void train_ozaki3_gemm_impl(
    const float* __restrict__ a_f32,
    const float* __restrict__ b_f32,
    // FP32_BOUNDARY(reason=training_state, proof=Ozaki-3 FP32-grade GEMM output [M, N] via s8/u8 IMMA.16832; 4*M*N bytes)
    float* __restrict__ c_f32,
    int32_t* __restrict__ tile_slices_out,
    int m_dim,
    int n_dim,
    int k_dim,
    int target_bits
) {
    // Pure-INT XOR-swizzled SMEM (0 B pad, 0 BC, 0 FP32 SMEM tiles); flushes K-tiles of 32 into FP32 accumulators (0 overflow).
    __shared__ int32_t s_a[16][32];
    __shared__ int32_t s_b[32][32];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 16, n_cta_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = n_cta_base + wid * 8, mr0 = m_base + (lane >> 2), mr1 = mr0 + 8;
    const int nr0_local = wid * 8 + (lane >> 2), ar0 = lane >> 2, ar1 = ar0 + 8, kl = tg * 4, kh = kl + 16;

    // Tile-wide max magnitude + ESC exponent span (GPU-resident REDUX, zero D2H sync).
    float max_a = 0.0f, max_b = 0.0f;
    int min_ea = 255, max_ea = 0, min_eb = 255, max_eb = 0;
    for (int r = wid; r < 16; r += 4) {
        const int gm = m_base + r;
        if (gm < m_dim) {
            for (int k = lane; k < k_dim; k += 32) {
                const float v = fabsf(a_f32[static_cast<size_t>(gm) * k_dim + k]);
                max_a = fmaxf(max_a, v);
                if (v > 0.0f) {
                    const int e = static_cast<int>((__float_as_uint(v) >> 23u) & 0xFFu);
                    if (e < min_ea) min_ea = e;
                    if (e > max_ea) max_ea = e;
                }
            }
        }
    }
    for (int r = wid; r < 32; r += 4) {
        const int gn = n_cta_base + r;
        if (gn < n_dim) {
            for (int k = lane; k < k_dim; k += 32) {
                const float v = fabsf(b_f32[static_cast<size_t>(gn) * k_dim + k]);
                max_b = fmaxf(max_b, v);
                if (v > 0.0f) {
                    const int e = static_cast<int>((__float_as_uint(v) >> 23u) & 0xFFu);
                    if (e < min_eb) min_eb = e;
                    if (e > max_eb) max_eb = e;
                }
            }
        }
    }
    __shared__ float s_ma[4], s_mb[4];
    __shared__ int s_span[4];
    max_a = warp_max_f32(max_a);
    max_b = warp_max_f32(max_b);
    const int span_a_w = __reduce_max_sync(0xFFFFFFFFu, max_ea) - __reduce_min_sync(0xFFFFFFFFu, min_ea);
    const int span_b_w = __reduce_max_sync(0xFFFFFFFFu, max_eb) - __reduce_min_sync(0xFFFFFFFFu, min_eb);
    if (lane == 0) {
        s_ma[wid] = max_a;
        s_mb[wid] = max_b;
        s_span[wid] = max(0, max(span_a_w, span_b_w));
    }
    __syncthreads();
    const float ga = fmaxf(fmaxf(s_ma[0], s_ma[1]), fmaxf(s_ma[2], s_ma[3]));
    const float gb = fmaxf(fmaxf(s_mb[0], s_mb[1]), fmaxf(s_mb[2], s_mb[3]));
    const int span = max(max(s_span[0], s_span[1]), max(s_span[2], s_span[3]));
    const int need_bits = max(1, target_bits) + span;
    const int n_slices = (need_bits <= 7) ? 1 : ((need_bits <= 15) ? 2 : 3);
    if (tile_slices_out && tid == 0) {
        tile_slices_out[static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)] = n_slices;
    }

    const float inv_a = (ga > 0.0f) ? (8388607.0f * fast_rcp_f32(ga)) : 0.0f;
    const float inv_b = (gb > 0.0f) ? (8388607.0f * fast_rcp_f32(gb)) : 0.0f;
    // Per-pair weights matching two's complement q = s0*2^16 + u1*2^8 + u2, scaled back from 8388607^2.
    constexpr float kInvQ = 1.0f / 8388607.0f;
    const float base_sc = ga * gb * (kInvQ * kInvQ);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < k_dim; k0 += 32) {
        const int gk = k0 + lane;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lr = wid + s * 4;
            const int gm = m_base + lr;
            const int32_t qv = (gm < m_dim && gk < k_dim)
                ? __float2int_rn(fminf(fmaxf(a_f32[static_cast<size_t>(gm) * k_dim + gk] * inv_a, -8388607.0f), 8388607.0f))
                : 0;
            s_a[lr][oz3_smem_swz(lr, lane)] = qv;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int lr = wid + s * 4;
            const int gn = n_cta_base + lr;
            const int32_t qv = (gn < n_dim && gk < k_dim)
                ? __float2int_rn(fminf(fmaxf(b_f32[static_cast<size_t>(gn) * k_dim + gk] * inv_b, -8388607.0f), 8388607.0f))
                : 0;
            s_b[lr][oz3_smem_swz(lr, lane)] = qv;
        }
        __syncthreads();

        // Accumulate native IMMA.16832.{S8.S8, S8.U8, U8.S8, U8.U8} across adaptive slices (0 .satfinite!).
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        const Oz3Row4 ra0l = oz3_load_row4_swz(s_a[ar0], ar0, kl);
        const Oz3Row4 ra1l = oz3_load_row4_swz(s_a[ar1], ar1, kl);
        const Oz3Row4 ra0h = oz3_load_row4_swz(s_a[ar0], ar0, kh);
        const Oz3Row4 ra1h = oz3_load_row4_swz(s_a[ar1], ar1, kh);
        const Oz3Row4 rb0l = oz3_load_row4_swz(s_b[nr0_local], nr0_local, kl);
        const Oz3Row4 rb0h = oz3_load_row4_swz(s_b[nr0_local], nr0_local, kh);
        const uint32_t a0_0 = oz3_slice_pack4(ra0l, 0);
        const uint32_t a1_0 = oz3_slice_pack4(ra1l, 0);
        const uint32_t a2_0 = oz3_slice_pack4(ra0h, 0);
        const uint32_t a3_0 = oz3_slice_pack4(ra1h, 0);
        const uint32_t b0_0 = oz3_slice_pack4(rb0l, 0);
        const uint32_t b1_0 = oz3_slice_pack4(rb0h, 0);
        mma_s8_m16n8k32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, 0, 0, 0, 0);
        acc0 = fmaf(static_cast<float>(d0), 4294967296.0f, acc0);
        acc1 = fmaf(static_cast<float>(d1), 4294967296.0f, acc1);
        acc2 = fmaf(static_cast<float>(d2), 4294967296.0f, acc2);
        acc3 = fmaf(static_cast<float>(d3), 4294967296.0f, acc3);

        if (n_slices >= 2) {
            const uint32_t a0_1 = oz3_slice_pack4(ra0l, 1);
            const uint32_t a1_1 = oz3_slice_pack4(ra1l, 1);
            const uint32_t a2_1 = oz3_slice_pack4(ra0h, 1);
            const uint32_t a3_1 = oz3_slice_pack4(ra1h, 1);
            const uint32_t b0_1 = oz3_slice_pack4(rb0l, 1);
            const uint32_t b1_1 = oz3_slice_pack4(rb0h, 1);
            mma_s8u8_m16n8k32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_1, b1_1, 0, 0, 0, 0);
            mma_u8s8_m16n8k32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_0, b1_0, d0, d1, d2, d3);
            acc0 = fmaf(static_cast<float>(d0), 16777216.0f, acc0);
            acc1 = fmaf(static_cast<float>(d1), 16777216.0f, acc1);
            acc2 = fmaf(static_cast<float>(d2), 16777216.0f, acc2);
            acc3 = fmaf(static_cast<float>(d3), 16777216.0f, acc3);

            int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            mma_u8u8_m16n8k32(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, 0, 0, 0, 0);
            if (n_slices >= 3) {
                const uint32_t a0_2 = oz3_slice_pack4(ra0l, 2);
                const uint32_t a1_2 = oz3_slice_pack4(ra1l, 2);
                const uint32_t a2_2 = oz3_slice_pack4(ra0h, 2);
                const uint32_t a3_2 = oz3_slice_pack4(ra1h, 2);
                const uint32_t b0_2 = oz3_slice_pack4(rb0l, 2);
                const uint32_t b1_2 = oz3_slice_pack4(rb0h, 2);
                mma_s8u8_m16n8k32(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, b0_2, b1_2, e0, e1, e2, e3);
                mma_u8s8_m16n8k32(e0, e1, e2, e3, a0_2, a1_2, a2_2, a3_2, b0_0, b1_0, e0, e1, e2, e3);
                int32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                mma_u8u8_m16n8k32(f0, f1, f2, f3, a0_1, a1_1, a2_1, a3_1, b0_2, b1_2, 0, 0, 0, 0);
                mma_u8u8_m16n8k32(f0, f1, f2, f3, a0_2, a1_2, a2_2, a3_2, b0_1, b1_1, f0, f1, f2, f3);
                acc0 = fmaf(static_cast<float>(f0), 256.0f, acc0);
                acc1 = fmaf(static_cast<float>(f1), 256.0f, acc1);
                acc2 = fmaf(static_cast<float>(f2), 256.0f, acc2);
                acc3 = fmaf(static_cast<float>(f3), 256.0f, acc3);
                mma_u8u8_m16n8k32(f0, f1, f2, f3, a0_2, a1_2, a2_2, a3_2, b0_2, b1_2, 0, 0, 0, 0);
                acc0 += static_cast<float>(f0);
                acc1 += static_cast<float>(f1);
                acc2 += static_cast<float>(f2);
                acc3 += static_cast<float>(f3);
            }
            acc0 = fmaf(static_cast<float>(e0), 65536.0f, acc0);
            acc1 = fmaf(static_cast<float>(e1), 65536.0f, acc1);
            acc2 = fmaf(static_cast<float>(e2), 65536.0f, acc2);
            acc3 = fmaf(static_cast<float>(e3), 65536.0f, acc3);
        }
        __syncthreads();
    }

    const int c0 = n_base + tg * 2;
    const int c1 = c0 + 1;
    if (mr0 < m_dim && c0 < n_dim) c_f32[static_cast<size_t>(mr0) * n_dim + c0] = acc0 * base_sc;
    if (mr0 < m_dim && c1 < n_dim) c_f32[static_cast<size_t>(mr0) * n_dim + c1] = acc1 * base_sc;
    if (mr1 < m_dim && c0 < n_dim) c_f32[static_cast<size_t>(mr1) * n_dim + c0] = acc2 * base_sc;
    if (mr1 < m_dim && c1 < n_dim) c_f32[static_cast<size_t>(mr1) * n_dim + c1] = acc3 * base_sc;
}
// @section:end train_bwd_ozaki3

// @section:begin train_bwd_fp8_2lvl
// Tiled 32x64x32 SwapAB two-level FP32-promoted FP8 E4M3 backward GEMM (sm_89+ QMMA.16832.F32.E4M3.E4M3).
// 256t = 2x4 warps, 3.0 KiB 0-BC XOR-swizzled SMEM (4x A / 2x B reuse, 1.0x coalesced 32B/row loads), promotes every 4 MMA groups (K=128).
template <int kRows, int kThreads>
__device__ __forceinline__ void train_stage_e4m3_u32_swz(
    uint32_t smem[kRows][8], const uint32_t* src,
    int row_base, int col_base, int row_dim, int col_dim, int tid
) {
    constexpr int kTasks = kRows * 8;
    constexpr int kIters = (kTasks + kThreads - 1) / kThreads;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int idx = it * kThreads + tid;
        if (idx < kTasks) {
            const int r = idx >> 3, c = idx & 7;
            const int gr = row_base + r, gc = col_base + c;
            smem[r][c ^ (r & 4)] = (gr < row_dim && gc < col_dim) ? src[static_cast<size_t>(gr) * static_cast<size_t>(col_dim) + gc] : 0u;
        }
    }
}

template <typename Policy, bool SplitOut>
__device__ __forceinline__ void train_fp8_bwd_2lvl_range_impl(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ b_e4m3,
    // FP32_BOUNDARY(reason=training_state, proof=Two-level FP32-promoted backward GEMM output [M, N]; 4*M*N bytes)
    float* __restrict__ c_f32,
    float scale_a,
    float scale_b,
    int m_dim,
    int n_dim,
    int k_dim,
    int n_splits
) {
    __shared__ uint32_t s_a[32][8];
    __shared__ uint32_t s_b[64][8];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 32, n_base = static_cast<int>(blockIdx.x) * 64;
    const int split_idx = SplitOut ? static_cast<int>(blockIdx.z) : 0;
    if (SplitOut && split_idx >= n_splits) {
        return;
    }
    const int k_words = k_dim >> 2;
    const int k_chunks = (k_words + 7) >> 3;
    const int chunks_per_split = SplitOut ? ((k_chunks + n_splits - 1) / n_splits) : k_chunks;
    const int kw_start = split_idx * chunks_per_split * 8;
    const int kw_end = min(k_words, kw_start + chunks_per_split * 8);
    const uint32_t* au = reinterpret_cast<const uint32_t*>(a_e4m3);
    const uint32_t* bu = reinterpret_cast<const uint32_t*>(b_e4m3);

    float out[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float p[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    int g_cnt = 0;
    for (int kw = kw_start; kw < kw_end; kw += 8) {
        train_stage_e4m3_u32_swz<32, Policy::kThreads>(s_a, au, m_base, kw, m_dim, k_words, tid);
        train_stage_e4m3_u32_swz<64, Policy::kThreads>(s_b, bu, n_base, kw, n_dim, k_words, tid);
        __syncthreads();
        const int ar = wm * 16 + grp;
        const int a_sw = ar & 4;
        const uint32_t a0 = s_a[ar][tg ^ a_sw];
        const uint32_t a1 = s_a[ar + 8][tg ^ a_sw];
        const uint32_t a2 = s_a[ar][(tg + 4) ^ a_sw];
        const uint32_t a3 = s_a[ar + 8][(tg + 4) ^ a_sw];
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int br = wn * 16 + ns * 8 + grp;
            const int b_sw = br & 4;
            const uint32_t b0 = s_b[br][tg ^ b_sw];
            const uint32_t b1 = s_b[br][(tg + 4) ^ b_sw];
            mma_e4m3_f32_m16n8k32(p[ns][0], p[ns][1], p[ns][2], p[ns][3], a0, a1, a2, a3, b0, b1, p[ns][0], p[ns][1], p[ns][2], p[ns][3]);
        }
        ++g_cnt;
        if (g_cnt == 4) {
#pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                out[ns][0] += p[ns][0]; out[ns][1] += p[ns][1];
                out[ns][2] += p[ns][2]; out[ns][3] += p[ns][3];
                p[ns][0] = 0.0f; p[ns][1] = 0.0f; p[ns][2] = 0.0f; p[ns][3] = 0.0f;
            }
            g_cnt = 0;
        }
        __syncthreads();
    }
    const float sc = SplitOut ? 1.0f : (scale_a * scale_b);
    const size_t part_off = SplitOut ? (static_cast<size_t>(split_idx) * static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim)) : 0u;
    const int mr0 = m_base + wm * 16 + grp;
    const int mr1 = mr0 + 8;
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        const int c0 = n_base + wn * 16 + ns * 8 + tg * 2;
        const int c1 = c0 + 1;
        if (mr0 < m_dim && c0 < n_dim) c_f32[part_off + static_cast<size_t>(mr0) * n_dim + c0] = (out[ns][0] + p[ns][0]) * sc;
        if (mr0 < m_dim && c1 < n_dim) c_f32[part_off + static_cast<size_t>(mr0) * n_dim + c1] = (out[ns][1] + p[ns][1]) * sc;
        if (mr1 < m_dim && c0 < n_dim) c_f32[part_off + static_cast<size_t>(mr1) * n_dim + c0] = (out[ns][2] + p[ns][2]) * sc;
        if (mr1 < m_dim && c1 < n_dim) c_f32[part_off + static_cast<size_t>(mr1) * n_dim + c1] = (out[ns][3] + p[ns][3]) * sc;
    }
}
// @section:end train_bwd_fp8_2lvl

// @section:begin train_bwd_fp8_splitk_reduce
template <typename Policy>
__device__ __forceinline__ void train_fp8_bwd_splitk_reduce_impl(
    // FP32_BOUNDARY(reason=split_partial, proof=Split-K Stage-1 FP8 backward partials [S, M, N] consumed once deterministically)
    const float* __restrict__ d_part,
    // FP32_BOUNDARY(reason=training_state, proof=Reduced backward GEMM output [M, N] in FP32; 4*M*N bytes)
    float* __restrict__ c_f32,
    float scale_a,
    float scale_b,
    int m_dim,
    int n_dim,
    int n_splits
) {
    const size_t total = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(Policy::kThreads) + static_cast<size_t>(threadIdx.x);
    const float sc = scale_a * scale_b;
    const bool aligned_vec = ((total & 3u) == 0u) && (((reinterpret_cast<uintptr_t>(d_part) | reinterpret_cast<uintptr_t>(c_f32)) & 15u) == 0u);
    if (aligned_vec) {
        const size_t n_vec = total >> 2u;
        if (tid_g < n_vec) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < n_splits; ++s) {
                const float4 v = *reinterpret_cast<const float4*>(d_part + static_cast<size_t>(s) * total + (tid_g << 2u));
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            *reinterpret_cast<float4*>(c_f32 + (tid_g << 2u)) = make_float4(acc.x * sc, acc.y * sc, acc.z * sc, acc.w * sc);
        }
        return;
    }
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(Policy::kThreads);
    for (size_t idx = tid_g; idx < total; idx += stride) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            acc += d_part[static_cast<size_t>(s) * total + idx];
        }
        c_f32[idx] = acc * sc;
    }
}
// @section:end train_bwd_fp8_splitk_reduce

// @section:begin train_bwd_rmsnorm
template <typename Policy>
__device__ __forceinline__ void train_rmsnorm_bwd_impl(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ rstd,
    // FP32_BOUNDARY(reason=training_state, proof=RMSNorm backward dX [M, D] in FP32; 4*M*D bytes)
    float* __restrict__ dx,
    // FP32_BOUNDARY(reason=training_state, proof=Deterministic per-row dGamma partials [M, D] (0 ATOM/RED); 4*M*D bytes)
    float* __restrict__ dg_part,
    int n_rows,
    int dim
) {
    const int row = train_warp_row<Policy>();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= n_rows) {
        return;
    }
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(dim);
    const float rs = rstd[row];
    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        dot = fmaf(dy[off + d] * gamma[d], x[off + d], dot);
    }
    dot = warp_sum_f32(dot);
    const float coeff = dot * (rs * rs) * __fdividef(1.0f, static_cast<float>(dim));
    for (int d = lane; d < dim; d += 32) {
        const float dyv = dy[off + d];
        const float xv = x[off + d];
        dx[off + d] = rs * fmaf(-xv, coeff, dyv * gamma[d]);
        dg_part[off + d] = dyv * xv * rs;
    }
}

template <typename Policy>
__device__ __forceinline__ void train_rmsnorm_dgamma_reduce_impl(
    // FP32_BOUNDARY(reason=training_state, proof=Deterministic per-row dGamma partials [M, D] reduced in fixed row order; 0 ATOM/RED)
    const float* __restrict__ dg_part,
    // FP32_BOUNDARY(reason=training_state, proof=Reduced dGamma gradient vector [D] in FP32; 4*D bytes)
    float* __restrict__ dgamma,
    int n_rows,
    int dim
) {
    const int d_vec = dim >> 2;
    const int idx = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    const bool aligned_vec = ((dim & 3) == 0) && (((reinterpret_cast<uintptr_t>(dg_part) | reinterpret_cast<uintptr_t>(dgamma)) & 15u) == 0u);
    if (aligned_vec) {
        if (idx < d_vec) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int r = 0; r < n_rows; ++r) {
                const float4 v = *reinterpret_cast<const float4*>(dg_part + static_cast<size_t>(r) * static_cast<size_t>(dim) + (idx << 2));
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            *reinterpret_cast<float4*>(dgamma + (idx << 2)) = acc;
        }
        return;
    }
    const int stride = static_cast<int>(gridDim.x) * Policy::kThreads;
    for (int col = idx; col < dim; col += stride) {
        float acc = 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            acc += dg_part[static_cast<size_t>(r) * static_cast<size_t>(dim) + col];
        }
        dgamma[col] = acc;
    }
}
// @section:end train_bwd_rmsnorm

// @section:begin train_bwd_rope
// Reuses shared `rope_exp2_f64` & `rope_sincos_cw` from arch_primitives.cuh (0 B stack, 0 libm calls).
template <typename Policy>
__device__ __forceinline__ void train_rope_bwd_impl(
    const float* __restrict__ dy,
    const int32_t* __restrict__ pos,
    // FP32_BOUNDARY(reason=training_state, proof=RoPE backward dX [N, D] in FP32 with inline FP64 Horner+CW; 4*N*D bytes)
    float* __restrict__ dx,
    int n_rows,
    int head_dim,
    double neg_two_log2_theta_over_d
) {
    const int half_d = head_dim >> 1;
    const int idx = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (idx >= n_rows * half_d) {
        return;
    }
    const int row = idx / half_d;
    const int pair = idx - row * half_d;
    const RopeDf32 log_step = rope_df_from_f64(neg_two_log2_theta_over_d);
    const RopeDf32 inv_freq = rope_exp2_df32(rope_df_mul(rope_df_from_i32(pair), log_step));
    const RopeDf32 angle = rope_df_mul(rope_df_from_i32(pos[row]), inv_freq);
    float s = 0.0f, c = 0.0f;
    rope_sincos_cw_df32(angle, s, c);
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(head_dim) + static_cast<size_t>(pair);
    const float dy0 = dy[off];
    const float dy1 = dy[off + half_d];
    dx[off] = fmaf(c, dy0, s * dy1);
    dx[off + half_d] = fmaf(-s, dy0, c * dy1);
}
// @section:end train_bwd_rope

// @section:begin train_bwd_swiglu
template <typename Policy>
__device__ __forceinline__ void train_swiglu_bwd_impl(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    // FP32_BOUNDARY(reason=training_state, proof=SwiGLU backward dGate [N] in FP32; 4*N bytes)
    float* __restrict__ dgate,
    // FP32_BOUNDARY(reason=training_state, proof=SwiGLU backward dUp [N] in FP32; 4*N bytes)
    float* __restrict__ dup,
    int n_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (idx >= n_elems) {
        return;
    }
    const float g = gate[idx];
    const float u = up[idx];
    const float d = dy[idx];
    const float sig = __fdividef(1.0f, 1.0f + fast_exp_cody_waite(-g));
    const float silu = g * sig;
    dup[idx] = d * silu;
    dgate[idx] = d * u * sig * fmaf(g, 1.0f - sig, 1.0f);
}
// @section:end train_bwd_swiglu

// @section:begin train_bwd_sqrelu
template <typename Policy>
__device__ __forceinline__ void train_sqrelu_bwd_impl(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    // FP32_BOUNDARY(reason=training_state, proof=Squared-ReLU backward dX [N] in FP32; 4*N bytes)
    float* __restrict__ dx,
    int n_elems
) {
    const int idx = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (idx >= n_elems) {
        return;
    }
    const float xv = x[idx];
    dx[idx] = (xv > 0.0f) ? (2.0f * xv * dy[idx]) : 0.0f;
}
// @section:end train_bwd_sqrelu

// @section:begin train_bwd_cross_entropy
// Single-pass SMEM-cached (vocab<=4096, 16 KiB) / online-fallback (>4096) CE backward (grid = n_rows, 128t, 0 libm logf).
template <typename Policy>
__device__ __forceinline__ void train_cross_entropy_bwd_impl(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    // FP32_BOUNDARY(reason=training_state, proof=Online cross-entropy backward dLogits [B, V] in FP32; 4*B*V bytes)
    float* __restrict__ dlogits,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row CE loss [B]; 4*B bytes)
    float* __restrict__ losses,
    int n_rows,
    int vocab_size,
    float inv_active_rows
) {
    // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=Single-pass FP32 logit cache for vocab<=4096 eliminating 2nd global logits read in CE backward; 16384 B)
    __shared__ float s_log[4096];
    __shared__ float s_red[4];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (row >= n_rows) {
        return;
    }
    const int tgt = targets[row];
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
    const bool ignore_row = (tgt < 0 || tgt >= vocab_size);
    const bool cache_smem = (!ignore_row && vocab_size <= 4096);
    float m_run = -1.0e30f;
    float l_run = 0.0f;
    if (!ignore_row) {
        for (int v = tid; v < vocab_size; v += Policy::kThreads) {
            const float z = logits[off + v];
            if (cache_smem) s_log[v] = z;
            const float nm = fmaxf(m_run, z);
            l_run = l_run * fast_exp_cody_waite(m_run - nm) + fast_exp_cody_waite(z - nm);
            m_run = nm;
        }
    }
    const float wm = warp_max_f32(m_run);
    if (lane == 0) s_red[wid] = wm;
    __syncthreads();
    const float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    const float wl = ignore_row ? 0.0f : warp_sum_f32(l_run * fast_exp_cody_waite(m_run - gm));
    __syncthreads();
    if (lane == 0) s_red[wid] = wl;
    __syncthreads();
    if (ignore_row) {
        if (tid == 0) losses[row] = 0.0f;
        for (int v = tid; v < vocab_size; v += Policy::kThreads) {
            dlogits[off + v] = 0.0f;
        }
        return;
    }
    const float gl = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv_l = (gl > 0.0f) ? __fdividef(1.0f, gl) : 0.0f;
    if (tid == 0) {
        const float z_tgt = cache_smem ? s_log[tgt] : logits[off + tgt];
        losses[row] = (gm - z_tgt) + __log2f(fmaxf(gl, 1.0e-30f)) * 0.6931471805599453f;
    }
    for (int v = tid; v < vocab_size; v += Policy::kThreads) {
        const float z = cache_smem ? s_log[v] : logits[off + v];
        const float p = fast_exp_cody_waite(z - gm) * inv_l;
        dlogits[off + v] = (p - (v == tgt ? 1.0f : 0.0f)) * inv_active_rows;
    }
}
// @section:end train_bwd_cross_entropy

}  // namespace gpu_triage_cg
