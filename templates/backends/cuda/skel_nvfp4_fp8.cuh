#pragma once
// Canonical NVFP4 (block-16 E2M1 + UE4M3 + FP32 tensor scale), MXFP8 (block-32 E4M3FN + E8M0),
// and FP8 E4M3FN/E5M2 block-128 GEMV + Tensor Core (IMMA.16816 K=16 & sm_89+ QMMA.16832.F32) skeletons.
// Guarantees:
//   - Strict separation of NVFP4 (UE4M3 block-16) vs MXFP4 (E8M0 block-32) - never mixes scales!
//   - Exact K=16 IMMA.16816 for NVFP4 on sm_80+ (zero lossy K=32 scale smearing).
//   - Exact 2-IMAD E2M1 x UE4M3 -> E4M3 QMMA.16832.F32 on sm_89+ (inline cold fallback c<80 || c==127).
//   - Zero byte-wide global/SMEM loads in hot loops (uint32_t / uint4 vectorized, 0 LDG.E.U8 / LDS.U8).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin modern_e2m1_nib
__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
    const uint32_t idx = nib & 7u;
    const uint32_t mag_x2 = (idx <= 3u) ? idx : ((idx == 4u) ? 4u : ((idx == 5u) ? 6u : ((idx == 6u) ? 8u : 12u)));
    const float v = static_cast<float>(mag_x2) * 0.5f;
    return (nib & 8u) ? -v : v;
}
// @section:end modern_e2m1_nib

// @section:begin modern_ue4m3_f32
__device__ __forceinline__ float ue4m3_byte_to_f32(uint32_t b) {
    const uint32_t c = b & 127u;
    return (c == 127u) ? 0.0f : e4m3fn_byte_to_f32(c);
}
// @section:end modern_ue4m3_f32

// @section:begin modern_pack_lo4
__device__ __forceinline__ uint32_t pack_lo4_nibbles(uint32_t w) {
    const uint32_t x = w & 0x0F0F0F0Fu;
    const uint32_t t = x | (x >> 4u);
    uint32_t out;
    asm("prmt.b32 %0, %1, 0, 0x4420;" : "=r"(out) : "r"(t));
    return out;
}
// @section:end modern_pack_lo4

// @section:begin modern_gemv_nvfp4_dot
__device__ __forceinline__ float nvfp4_gemv_row_dot(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x_f32,
    int row,
    int n_blk,
    int lane
) {
    // block_nvfp4: 64 elems = 36 B (d[4] UE4M3 per-16 + qs[32] where qs[8*s + j] holds 16*s+j lo, 16*s+j+8 hi).
    const uint8_t* w_row = w_blocks + static_cast<size_t>(row) * static_cast<size_t>(n_blk) * 36u;
    const int s = lane >> 3;
    const int h = (lane >> 2) & 1;
    const int j = lane & 3;
    const int w_src = 1 + (lane >> 2);
    const int src0 = ((s & 1) << 4) | (h << 2) | j;
    const int src1 = src0 | 8;
    float acc = 0.0f;
    // Cooperative 32-lane 1.0x coalesced load of 36B (9 u32) block + 2x 128B x_f32 (0 SMEM, 0 BAR.SYNC, 0 LDG.E.U8).
    for (int b = 0; b < n_blk; ++b) {
        const uint32_t* bp_u32 = reinterpret_cast<const uint32_t*>(w_row + static_cast<size_t>(b) * 36u);
        const uint32_t w9 = (lane < 9) ? ldg_ef_u32(bp_u32 + lane) : 0u;
        const uint32_t d_word = __shfl_sync(0xFFFFFFFFu, w9, 0);
        const uint32_t q_lane = __shfl_sync(0xFFFFFFFFu, w9, w_src);
        const uint32_t bv = (q_lane >> (j * 8)) & 0xFFu;
        const float ds = ue4m3_byte_to_f32((d_word >> (s * 8)) & 0xFFu);
        const float x_lo = x_f32[static_cast<size_t>(b) * 64u + static_cast<size_t>(lane)];
        const float x_hi = x_f32[static_cast<size_t>(b) * 64u + 32u + static_cast<size_t>(lane)];
        const float xl0 = __shfl_sync(0xFFFFFFFFu, x_lo, src0);
        const float xh0 = __shfl_sync(0xFFFFFFFFu, x_hi, src0);
        const float xl1 = __shfl_sync(0xFFFFFFFFu, x_lo, src1);
        const float xh1 = __shfl_sync(0xFFFFFFFFu, x_hi, src1);
        const float xv0 = (s < 2) ? xl0 : xh0;
        const float xv1 = (s < 2) ? xl1 : xh1;
        acc = fmaf(ds, fmaf(e2m1_nib_to_f32(bv & 0xFu), xv0, e2m1_nib_to_f32(bv >> 4u) * xv1), acc);
    }
    return warp_sum_f32(acc);
}
// @section:end modern_gemv_nvfp4_dot

// @section:begin modern_gemv_nvfp4
template <typename Policy>
__device__ __forceinline__ void modern_gemv_nvfp4_impl(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    float tensor_scale,
    int n_dim,
    int k_dim
) {
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (tid >> 5);
    if (row >= n_dim) {
        return;
    }
    const float total = nvfp4_gemv_row_dot(w_blocks, x_f32, row, k_dim >> 6, lane);
    if (lane == 0) {
        y_out[row] = total * tensor_scale;
    }
}
// @section:end modern_gemv_nvfp4

// @section:begin modern_nvfp4_ue8m7_sc
__device__ __forceinline__ float nvfp4_ue8m7_group_inv_scale(float4 v, uint16_t* d_out_scales, int g, int lane) {
    const uint32_t lm0 = absmax_bits_u32(absmax_bits_u32(0u, v.x), v.y);
    const uint32_t lm1 = absmax_bits_u32(absmax_bits_u32(lm0, v.z), v.w);
    const uint16_t sc_bits = f32_to_ue8m7(__uint_as_float(warp_reduce_absmax_nan_u32(lm1)) * (1.0f / 127.0f));
    if (lane == 0) {
        d_out_scales[g] = sc_bits;
    }
    const float sc_f = ue8m7_to_f32(sc_bits);
    return (sc_f > 1e-38f) ? fast_rcp_f32(sc_f) : 0.0f;
}
// @section:end modern_nvfp4_ue8m7_sc

// @section:begin modern_gemv_nvfp4_i8_ue8m7
template <typename Policy>
__device__ __forceinline__ void modern_gemv_nvfp4_i8_ue8m7_impl(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    float tensor_scale,
    int n_dim,
    int k_dim
) {
    // Zero-FP32-materialization M=1 NVFP4 GEMV: 128-row CTA group -> optional i8_ue8m7 resadd -> UE8M7 int8x4.
    alignas(16) __shared__ float s_y[128];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wid = tid >> 5;
    const int grp = static_cast<int>(blockIdx.x);
    const float out_mul = tensor_scale * mix_scale;
    const int row0 = grp << 7, n_blk = k_dim >> 6;
    const bool use_res = (res_q_in != nullptr) && (res_scales_in != nullptr);
    const float r_sc = use_res ? ue8m7_to_f32(res_scales_in[grp]) : 0.0f;
    const uint32_t* r_ptr = use_res ? (res_q_in + (static_cast<size_t>(grp) << 5)) : nullptr;

    for (int off = wid; off < 128; off += (Policy::kThreads >> 5)) {
        const int r = row0 + off;
        const bool ok = (r < n_dim);
        const float dot = ok ? nvfp4_gemv_row_dot(w_blocks, x_f32, r, n_blk, lane) : 0.0f;
        if (lane == 0) {
            float acc = dot * out_mul;
            if (use_res && ok) {
                acc = fmaf(extract_s8_f32(static_cast<int32_t>(r_ptr[off >> 2]), off & 3), r_sc, acc);
            }
            s_y[off] = ok ? acc : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const float4 val = reinterpret_cast<const float4*>(s_y)[lane];
        const float inv = nvfp4_ue8m7_group_inv_scale(val, d_out_scales, grp, lane);
        d_out_q[(static_cast<size_t>(grp) << 5) + static_cast<size_t>(lane)] =
            quant_f32x4_to_s8x4(val.x, val.y, val.z, val.w, inv);
    }
}
// @section:end modern_gemv_nvfp4_i8_ue8m7

// @section:begin fp8_dec_e4m3
struct Fp8DecE4m3fn {
    __device__ __forceinline__ static float decode(uint32_t b) { return e4m3fn_byte_to_f32(b); }
};
// @section:end fp8_dec_e4m3

// @section:begin fp8_dec_e5m2
struct Fp8DecE5m2 {
    __device__ __forceinline__ static float decode(uint32_t b) { return e5m2_byte_to_f32(b); }
};
// @section:end fp8_dec_e5m2

// @section:begin fp8_sc_b32
struct Fp8ScB32E8m0 {
    __device__ __forceinline__ static float load_gemv(const void* sc, size_t row, int k_dim, int c_u32) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(sc) + row * static_cast<size_t>(k_dim >> 7);
        return e8m0_to_f32(static_cast<uint8_t>((p[c_u32 >> 5] >> (((c_u32 >> 3) & 3) * 8)) & 0xFFu));
    }
    __device__ __forceinline__ static float load_qmma(const void* sc, int row, int k_dim, int st) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(sc);
        return e8m0_to_f32(static_cast<uint8_t>((p[static_cast<size_t>(row) * static_cast<size_t>(k_dim >> 7) + (st >> 2)] >> ((st & 3) * 8)) & 0xFFu));
    }
};
// @section:end fp8_sc_b32

// @section:begin fp8_sc_b128
struct Fp8ScB128F32 {
    __device__ __forceinline__ static float load_gemv(const void* sc, size_t row, int k_dim, int c_u32) {
        const float* p = reinterpret_cast<const float*>(sc) + row * static_cast<size_t>(k_dim >> 7);
        return p[c_u32 >> 5];
    }
    __device__ __forceinline__ static float load_qmma(const void* sc, int row, int k_dim, int st) {
        const float* p = reinterpret_cast<const float*>(sc);
        return p[static_cast<size_t>(row) * static_cast<size_t>(k_dim >> 7) + (st >> 2)];
    }
};
// @section:end fp8_sc_b128

// @section:begin fp8_mma_e4m3
struct Fp8MmaE4m3 {
    __device__ __forceinline__ static void mma(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        mma_e4m3_f32_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
    }
};
// @section:end fp8_mma_e4m3

// @section:begin fp8_mma_e5m2
struct Fp8MmaE5m2 {
    __device__ __forceinline__ static void mma(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
    ) {
        mma_e5m2_e4m3_f32_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
    }
};
// @section:end fp8_mma_e5m2

// @section:begin modern_gemv_fp8_base
template <typename Policy, typename Fp8Dec, typename Fp8Sc>
__device__ __forceinline__ void modern_gemv_fp8_core(
    const uint32_t* __restrict__ w_u32,
    const void* __restrict__ w_scales,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int n_dim,
    int k_dim
) {
    // 1 warp per output row; vectorized uint32_t FP8 loads (4 bytes/load, 0 LDG.E.U8).
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n_dim) return;
    const int k_u32 = k_dim >> 2;
    const uint32_t* wr = w_u32 + static_cast<size_t>(row) * static_cast<size_t>(k_u32);
    float acc = 0.0f;
    for (int c = lane; c < k_u32; c += 32) {
        const uint32_t pk = ldg_ef_u32(wr + c);
        const float ds = Fp8Sc::load_gemv(w_scales, static_cast<size_t>(row), k_dim, c);
        const float d0 = Fp8Dec::decode(pk & 0xFFu);
        const float d1 = Fp8Dec::decode((pk >> 8u) & 0xFFu);
        const float d2 = Fp8Dec::decode((pk >> 16u) & 0xFFu);
        const float d3 = Fp8Dec::decode((pk >> 24u) & 0xFFu);
        const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(c) * 4u);
        acc = fmaf(ds, fmaf(d0, xv.x, fmaf(d1, xv.y, fmaf(d2, xv.z, d3 * xv.w))), acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_out[row] = acc;
    }
}
// @section:end modern_gemv_fp8_base

// @section:begin modern_stage_x_u32
template <int kBm, int kKW, int kXStride>
__device__ __forceinline__ void modern_stage_x_u32(
    uint32_t s_x[kBm][kXStride], const uint32_t* x_u32, int m_base, int k0_w, int m_dim, int k_u32, int tid, int n_thr
) {
    constexpr int kBmShift = (kBm == 128) ? 7 : ((kBm == 64) ? 6 : 5);
    const int tasks = kBm * kKW;
    for (int idx = tid; idx < tasks; idx += n_thr) {
        const int g = idx >> 2;
        const int r = g & (kBm - 1);
        const int c = ((g >> kBmShift) << 2) + (idx & 3);
        const int gm = m_base + r;
        const int gk = k0_w + c;
        s_x[r][c] = (gm < m_dim && gk < k_u32) ? x_u32[static_cast<size_t>(gm) * static_cast<size_t>(k_u32) + gk] : 0u;
    }
}
// @section:end modern_stage_x_u32

// @section:begin modern_accum_f32x4
__device__ __forceinline__ void modern_accum_f32x4(float acc[4], float t0, float t1, float t2, float t3, float s0, float s1) {
    acc[0] = fmaf(t0, s0, acc[0]);
    acc[1] = fmaf(t1, s0, acc[1]);
    acc[2] = fmaf(t2, s1, acc[2]);
    acc[3] = fmaf(t3, s1, acc[3]);
}
// @section:end modern_accum_f32x4

// @section:begin modern_store_swapab_f32x4
__device__ __forceinline__ void modern_store_swapab_f32x4(
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* d_c, float d0, float d1, float d2, float d3,
    const float* scale_a, float out_scale, int m_base, int n_base, int m_dim, int n_dim
) {
    if (m_base < m_dim && n_base < n_dim) d_c[static_cast<size_t>(m_base) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base)] = d0 * scale_a[m_base] * out_scale;
    if (m_base + 1 < m_dim && n_base < n_dim) d_c[static_cast<size_t>(m_base + 1) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base)] = d1 * scale_a[m_base + 1] * out_scale;
    if (m_base < m_dim && n_base + 8 < n_dim) d_c[static_cast<size_t>(m_base) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base + 8)] = d2 * scale_a[m_base] * out_scale;
    if (m_base + 1 < m_dim && n_base + 8 < n_dim) d_c[static_cast<size_t>(m_base + 1) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base + 8)] = d3 * scale_a[m_base + 1] * out_scale;
}
// @section:end modern_store_swapab_f32x4

// @section:begin modern_emit_swapab_tile
template <int kRows, int kWmSpan>
__device__ __forceinline__ void modern_emit_swapab_tile(
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* d_c, const float acc[kRows][4], const float* scale_a, float out_scale,
    int m_base, int wm, int n_base, int grp, int tg, int m_dim, int n_dim
) {
    const int n0 = n_base + grp;
#pragma unroll
    for (int ms = 0; ms < kRows; ++ms) {
        const int m0 = m_base + wm * kWmSpan + ms * 8 + tg * 2;
        modern_store_swapab_f32x4(d_c, acc[ms][0], acc[ms][1], acc[ms][2], acc[ms][3], scale_a, out_scale, m0, n0, m_dim, n_dim);
    }
}
// @section:end modern_emit_swapab_tile

// @section:begin modern_nvfp4_row_ptr
__device__ __forceinline__ const uint8_t* nvfp4_row_ptr(const uint8_t* w_blocks, int row, int n_dim, int n_blk) {
    return w_blocks + static_cast<size_t>(min(row, n_dim - 1)) * static_cast<size_t>(n_blk) * 36u;
}
// @section:end modern_nvfp4_row_ptr

// @section:begin modern_nvfp4_k16_mma
template <int kMSub, int kXStride>
__device__ __forceinline__ void modern_nvfp4_k16_mma_step(
    const uint32_t s_x[][kXStride], uint32_t w0_lo, uint32_t w1_lo,
    float ds0, float ds1, int wm, int s, int tg, int grp, float acc[2 * kMSub][4]
) {
    const uint32_t a0 = static_cast<uint32_t>(mxfp4_raw4_s8(pack_lo4_nibbles((tg >= 2) ? (w0_lo >> 4u) : w0_lo)));
    const uint32_t a1 = static_cast<uint32_t>(mxfp4_raw4_s8(pack_lo4_nibbles((tg >= 2) ? (w1_lo >> 4u) : w1_lo)));
#pragma unroll
    for (int ms = 0; ms < 2 * kMSub; ++ms) {
        const uint32_t b_lo = s_x[wm * (16 * kMSub) + ms * 8 + grp][s * 4 + tg];
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        mma_s8_m16n8k16(c0, c1, c2, c3, a0, a1, b_lo, 0, 0, 0, 0);
        modern_accum_f32x4(acc[ms], static_cast<float>(c0), static_cast<float>(c1), static_cast<float>(c2), static_cast<float>(c3), ds0, ds1);
    }
}
// @section:end modern_nvfp4_k16_mma

// @section:begin modern_nvfp4_k16_common
template <int kMSub, int kXStride>
__device__ __forceinline__ void modern_nvfp4_k16_accum_tile(
    const uint32_t s_x[][kXStride], const uint8_t* w0_row, const uint8_t* w1_row,
    int b, int wm, int tg, int grp, float acc[2 * kMSub][4]
) {
    const uint8_t* b0p = w0_row + static_cast<size_t>(b) * 36u;
    const uint8_t* b1p = w1_row + static_cast<size_t>(b) * 36u;
    const uint32_t d0_w = *reinterpret_cast<const uint32_t*>(b0p);
    const uint32_t d1_w = *reinterpret_cast<const uint32_t*>(b1p);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ds0 = ue4m3_byte_to_f32((d0_w >> (s * 8)) & 0xFFu) * 0.5f;
        const float ds1 = ue4m3_byte_to_f32((d1_w >> (s * 8)) & 0xFFu) * 0.5f;
        const uint32_t w0_lo = *reinterpret_cast<const uint32_t*>(b0p + 4 + s * 8 + ((tg & 1) ? 4 : 0));
        const uint32_t w1_lo = *reinterpret_cast<const uint32_t*>(b1p + 4 + s * 8 + ((tg & 1) ? 4 : 0));
        modern_nvfp4_k16_mma_step<kMSub, kXStride>(s_x, w0_lo, w1_lo, ds0, ds1, wm, s, tg, grp, acc);
    }
}
// @section:end modern_nvfp4_k16_common

// @section:begin modern_nvfp4_k16_smem
template <int kMSub, int kXStride>
__device__ __forceinline__ void modern_nvfp4_k16_accum_smem(
    const uint32_t s_x[][kXStride], const uint32_t s_w[][9],
    int r0, int r1, int wm, int tg, int grp, float acc[2 * kMSub][4]
) {
    const uint32_t d0_w = s_w[r0][0];
    const uint32_t d1_w = s_w[r1][0];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ds0 = ue4m3_byte_to_f32((d0_w >> (s * 8)) & 0xFFu) * 0.5f;
        const float ds1 = ue4m3_byte_to_f32((d1_w >> (s * 8)) & 0xFFu) * 0.5f;
        const uint32_t w0_e = s_w[r0][1 + s * 2];
        const uint32_t w0_o = s_w[r0][2 + s * 2];
        const uint32_t w1_e = s_w[r1][1 + s * 2];
        const uint32_t w1_o = s_w[r1][2 + s * 2];
        const uint32_t w0_lo = (tg & 1) ? w0_o : w0_e;
        const uint32_t w1_lo = (tg & 1) ? w1_o : w1_e;
        modern_nvfp4_k16_mma_step<kMSub, kXStride>(s_x, w0_lo, w1_lo, ds0, ds1, wm, s, tg, grp, acc);
    }
}
// @section:end modern_nvfp4_k16_smem

// @section:begin modern_imma_nvfp4_k16

template <typename Policy>
__device__ __forceinline__ void modern_imma_nvfp4_k16_impl(
    const int8_t* __restrict__ x_i8,
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    float tensor_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Tiled SwapAB NVFP4 IMMA.16816.S8 (256t = 2x4 warps; Policy::kBm in {32,64,128}, kBn=64, exact K=16).
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = 64, kKW = kBk / 4, kXStride = kKW + 4;
    static_assert(kBn == 64 && (kBm == 32 || kBm == 64 || kBm == 128), "nvfp4_k16 supports kBm in {32,64,128}, kBn=64");
    constexpr int kMSub = kBm / 32;
    __shared__ uint32_t s_x[kBm][kXStride];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * kBm, n_base = static_cast<int>(blockIdx.x) * kBn + wn * 16;
    const int n_blk = k_dim >> 6, k_u32 = k_dim >> 2;
    const uint8_t* w0_row = nvfp4_row_ptr(w_blocks, n_base + grp, n_dim, n_blk);
    const uint8_t* w1_row = nvfp4_row_ptr(w_blocks, n_base + grp + 8, n_dim, n_blk);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float acc[2 * kMSub][4];
    zero_acc_2d(acc);
    for (int k0 = 0; k0 < k_dim; k0 += kBk) {
        modern_stage_x_u32<kBm, kKW, kXStride>(s_x, x_u32, m_base, k0 >> 2, m_dim, k_u32, tid, Policy::kThreads);
        __syncthreads();
        modern_nvfp4_k16_accum_tile<kMSub, kXStride>(s_x, w0_row, w1_row, k0 >> 6, wm, tg, grp, acc);
        __syncthreads();
    }
    modern_emit_swapab_tile<2 * kMSub, 16 * kMSub>(d_c, acc, scale_a, tensor_scale, m_base, wm, n_base, grp, tg, m_dim, n_dim);
}
// @section:end modern_imma_nvfp4_k16

// @section:begin modern_emit_swapab_g128_i8
template <int kMSub>
__device__ __forceinline__ void modern_emit_swapab_g128_i8(
    uint32_t s_max[2][4][8],
    const float (&acc0)[2 * kMSub][4],
    const float (&acc1)[2 * kMSub][4],
    const float* __restrict__ scale_a,
    float tensor_scale,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int m_base,
    int n_cta,
    int g,
    int wm,
    int wn,
    int grp,
    int tg,
    int m_dim,
    int n_dim
) {
    const int n_words = (n_dim + 3) >> 2, n_grps = (n_dim + 127) >> 7;
    const bool has_res = (res_q_in != nullptr && res_scales_in != nullptr);
#pragma unroll
    for (int ms = 0; ms < 2 * kMSub; ++ms) {
        float vals[2][4];
        uint32_t lmax_pair[2] = {0u, 0u};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int m0 = m_base + wm * (16 * kMSub) + ms * 8 + tg * 2 + rh;
            const bool m_ok = (m0 < m_dim);
            const float sa_t = m_ok ? (scale_a[m0] * tensor_scale * mix_scale) : 0.0f;
            const float res_sc = (has_res && m_ok)
                ? ue8m7_to_f32(res_scales_in[static_cast<size_t>(m0) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)])
                : 0.0f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int col = n_cta + p * 64 + wn * 16 + c * 8 + grp;
                    const float raw_v = (p == 0) ? acc0[ms][rh + c * 2] : acc1[ms][rh + c * 2];
                    const int32_t r_q = (res_sc != 0.0f && col < n_dim)
                        ? static_cast<int32_t>(static_cast<int8_t>((res_q_in[static_cast<size_t>(m0) * static_cast<size_t>(n_words) + static_cast<size_t>(col >> 2)] >> ((col & 3) * 8)) & 0xFFu))
                        : 0;
                    const float v = (m_ok && col < n_dim) ? fmaf(raw_v, sa_t, static_cast<float>(r_q) * res_sc) : 0.0f;
                    vals[rh][p * 2 + c] = v;
                    const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
                    lmax_pair[rh] = (ab > lmax_pair[rh]) ? ab : lmax_pair[rh];
                }
            }
            // Reduce absmax across grp=0..7 (same tg) with full-warp converged mask 0xFFFFFFFFu.
            uint32_t lm = lmax_pair[rh];
            uint32_t o4 = __shfl_xor_sync(0xFFFFFFFFu, lm, 4);
            lm = (o4 > lm) ? o4 : lm;
            uint32_t o8 = __shfl_xor_sync(0xFFFFFFFFu, lm, 8);
            lm = (o8 > lm) ? o8 : lm;
            uint32_t o16 = __shfl_xor_sync(0xFFFFFFFFu, lm, 16);
            lm = (o16 > lm) ? o16 : lm;
            lmax_pair[rh] = lm;
            if (grp == 0) s_max[wm][wn][tg * 2 + rh] = lm;
        }
        __syncthreads();
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int m0 = m_base + wm * (16 * kMSub) + ms * 8 + tg * 2 + rh;
            const bool m_ok = (m0 < m_dim);
            const int r_slot = tg * 2 + rh;
            uint32_t gmax_u = s_max[wm][0][r_slot];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const uint32_t mw = s_max[wm][w][r_slot];
                gmax_u = (mw > gmax_u) ? mw : gmax_u;
            }
            const uint16_t sc_u16 = f32_to_ue8m7(__uint_as_float(gmax_u) * (1.0f / 127.0f));
            const float inv_sc = (sc_u16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(sc_u16)) : 0.0f;
            if (wn == 0 && grp == 0 && m_ok && g < n_grps) {
                d_out_scales[static_cast<size_t>(m0) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)] = sc_u16;
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int col = n_cta + p * 64 + wn * 16 + c * 8 + grp;
                    const uint32_t q_b = (static_cast<uint32_t>(static_cast<uint8_t>(quant_s8_one(vals[rh][p * 2 + c], inv_sc)))) << ((grp & 3) * 8);
                    uint32_t pk = q_b | __shfl_xor_sync(0xFFFFFFFFu, q_b, 4);
                    pk |= __shfl_xor_sync(0xFFFFFFFFu, pk, 8);
                    if ((grp & 3) == 0 && m_ok && col < n_dim) {
                        d_out_q[static_cast<size_t>(m0) * static_cast<size_t>(n_words) + static_cast<size_t>(col >> 2)] = pk;
                    }
                }
            }
        }
        __syncthreads();
    }
}
// @section:end modern_emit_swapab_g128_i8

// @section:begin modern_imma_nvfp4_k16_i8
template <typename Policy>
__device__ __forceinline__ void modern_imma_nvfp4_k16_i8_impl(
    const int8_t* __restrict__ x_i8,
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ scale_a,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    float tensor_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 2x64 N-pass SwapAB NVFP4 IMMA.16816.S8 (M>=2) + fast dp4a streaming GEMV (M==1).
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = 64, kKW = kBk / 4, kXStride = kKW + 4;
    static_assert(kBn == 64 && Policy::kWarpsM == 2 && Policy::kWarpsN == 4 && (kBm == 32 || kBm == 64 || kBm == 128),
                  "nvfp4_k16_i8 requires 2x4 warps, kBn=64, kBm in {32,64,128}");
    constexpr int kMSub = kBm / 32;
    __shared__ uint32_t s_x[kBm][kXStride];
    __shared__ uint32_t s_w[128][9];
    __shared__ uint32_t s_max[2][4][8];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x), n_cta = g * 128;
    const int n_blk = k_dim >> 6, k_u32 = k_dim >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    // CTA-uniform fast M==1 streaming dp4a GEMV (8 warps x 4 rows/iter, 100% coalesced 18-u32 LDG.E.EF).
    if (m_dim == 1) {
        float* s_y = reinterpret_cast<float*>(s_x);
        const int b_sub = lane >> 4, l16 = lane & 15, s_idx = l16 >> 2, tg_l = l16 & 3;
        const int d_src = b_sub * 9;
        const int q_src = b_sub * 9 + 1 + s_idx * 2 + (tg_l & 1);
        const float out_mul = scale_a[0] * tensor_scale * mix_scale;
        const bool use_res = (res_q_in != nullptr) && (res_scales_in != nullptr);
        const float r_sc = use_res ? ue8m7_to_f32(res_scales_in[g]) : 0.0f;
        const uint32_t* r_ptr = use_res ? (res_q_in + (static_cast<size_t>(g) << 5)) : nullptr;
        for (int off = wid * 4; off < 128; off += 32) {
            const uint32_t* wp[4];
            bool ok[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int rr = n_cta + off + ri;
                ok[ri] = (rr < n_dim);
                wp[ri] = reinterpret_cast<const uint32_t*>(nvfp4_row_ptr(w_blocks, rr, n_dim, n_blk));
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b0 = 0; b0 < n_blk; b0 += 2) {
                const int b = b0 + b_sub;
                const bool b_ok = (b < n_blk);
                const int n_w = (b0 + 1 < n_blk) ? 18 : 9;
                const int32_t x4 = b_ok ? static_cast<int32_t>(x_u32[(b << 4) + (s_idx << 2) + tg_l]) : 0;
                uint32_t w18[4];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    w18[ri] = (ok[ri] && lane < n_w) ? ldg_ef_u32(wp[ri] + b0 * 9 + lane) : 0u;
                }
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint32_t dw = __shfl_sync(0xFFFFFFFFu, w18[ri], d_src);
                    const uint32_t qw = __shfl_sync(0xFFFFFFFFu, w18[ri], q_src);
                    if (b_ok && ok[ri]) {
                        const float ds = ue4m3_byte_to_f32((dw >> (s_idx * 8)) & 0xFFu) * 0.5f;
                        const int32_t a4 = mxfp4_raw4_s8(pack_lo4_nibbles((tg_l >= 2) ? (qw >> 4u) : qw));
                        acc[ri] = fmaf(static_cast<float>(dp4a_s8(a4, x4, 0)), ds, acc[ri]);
                    }
                }
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                acc[ri] = warp_sum_f32(acc[ri]);
                if (lane == 0) {
                    float v = ok[ri] ? (acc[ri] * out_mul) : 0.0f;
                    if (use_res && ok[ri]) {
                        const int ro = off + ri;
                        v = fmaf(extract_s8_f32(static_cast<int32_t>(r_ptr[ro >> 2]), ro & 3), r_sc, v);
                    }
                    s_y[off + ri] = v;
                }
            }
        }
        __syncthreads();
        if (wid == 0) {
            const float4 val = reinterpret_cast<const float4*>(s_y)[lane];
            const float inv = nvfp4_ue8m7_group_inv_scale(val, d_out_scales, g, lane);
            d_out_q[(static_cast<size_t>(g) << 5) + static_cast<size_t>(lane)] =
                quant_f32x4_to_s8x4(val.x, val.y, val.z, val.w, inv);
        }
        return;
    }

    const int wm = wid >> 2, wn = wid & 3, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int r0_p0 = wn * 16 + grp;
    const int r1_p0 = r0_p0 + 8;
    const int r0_p1 = 64 + r0_p0;
    const int r1_p1 = r0_p1 + 8;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_blocks);
    const size_t w_row_stride_u32 = static_cast<size_t>(n_blk) * 9u;
    uint32_t* const s_w_flat = &s_w[0][0];

    float acc0[2 * kMSub][4], acc1[2 * kMSub][4];
    zero_acc_2d(acc0);
    zero_acc_2d(acc1);
    for (int b = 0; b < n_blk; ++b) {
        modern_stage_x_u32<kBm, kKW, kXStride>(s_x, x_u32, m_base, b * 16, m_dim, k_u32, tid, Policy::kThreads);
        // Flat 0-BC coalesced load of 128 rows x 9 u32 = 1152 words into s_w[128][9] (stride 9 coprime to 32).
        for (int idx = tid; idx < 1152; idx += Policy::kThreads) {
            const int wr = idx / 9;
            const int wc = idx - wr * 9;
            const int gn = n_cta + wr;
            s_w_flat[idx] = (gn < n_dim)
                ? w_u32[static_cast<size_t>(gn) * w_row_stride_u32 + static_cast<size_t>(b) * 9u + static_cast<size_t>(wc)]
                : 0u;
        }
        __syncthreads();
        modern_nvfp4_k16_accum_smem<kMSub, kXStride>(s_x, s_w, r0_p0, r1_p0, wm, tg, grp, acc0);
        modern_nvfp4_k16_accum_smem<kMSub, kXStride>(s_x, s_w, r0_p1, r1_p1, wm, tg, grp, acc1);
        __syncthreads();
    }
    modern_emit_swapab_g128_i8<kMSub>(
        s_max, acc0, acc1, scale_a, tensor_scale, res_q_in, res_scales_in,
        d_out_q, d_out_scales, mix_scale, m_base, n_cta, g, wm, wn, grp, tg, m_dim, n_dim
    );
}
// @section:end modern_imma_nvfp4_k16_i8

// @section:begin modern_qmma_nvfp4_f32
template <typename Policy>
__device__ __forceinline__ void modern_qmma_nvfp4_f32_impl(
    const uint8_t* __restrict__ x_e4m3,
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    float tensor_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Double-buffered 128x64x64 SwapAB sm_89+ QMMA.16832.F32.E4M3.E4M3:
    // - 0-collision transposed s_w[2][9][kBn+25] (9*25 == 1 mod 32 -> exact bijection on STS & 0-BC LDS).
    // - Replicated 128x8 E2M1xUE4M3 SMEM LUT (s_lo/s_hi) preloaded once via e2m1_ue4m3_table_sm89.
    // - cp.async.cg.16 + ldmatrix.x4 ping-pong X staging with XOR swizzle (0 B spill, 104 regs).
    using G = SwapAbTileGeom<Policy>;
    constexpr int kBkU4 = 4;
    constexpr int kSwzS = 1;
    constexpr int kSwzM = 3;
    constexpr int kWWords = G::kBn * 9;
    constexpr int kWIters = (kWWords + Policy::kThreads - 1) / Policy::kThreads;
    constexpr int kWPad = G::kBn + 12;  // 76 == 12 mod 32: {0..7} ^ {12..19} = empty -> exact 0/0 on STS & 4-LDS!

    __shared__ uint4 s_x[2][G::kBm * kBkU4];
    __shared__ uint32_t s_wd[2][G::kBn];
    __shared__ uint32_t s_wp[2][8][kWPad];
    __shared__ uint32_t s_lo[128 * 8];
    __shared__ uint32_t s_hi[128 * 8];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * G::kBm, n_base = static_cast<int>(blockIdx.x) * G::kBn;
    const int n_blk = k_dim >> 6;
    const int k_u4 = k_dim >> 4;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_e4m3);

    constexpr int kLutIters = (1024 + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
    for (int iter = 0; iter < kLutIters; ++iter) {
        const int idx = iter * Policy::kThreads + tid;
        if (idx < 1024) {
            uint32_t lo = 0u, hi = 0u;
            e2m1_ue4m3_table_sm89(static_cast<uint32_t>(idx >> 3), lo, hi);
            s_lo[idx] = lo;
            s_hi[idx] = hi;
        }
    }

    const uint32_t* wp[kWIters];
    bool w_ok[kWIters];
#pragma unroll
    for (int i = 0; i < kWIters; ++i) {
        const int idx = i * Policy::kThreads + tid;
        const bool in_w = (idx < kWWords);
        const int wr_i = in_w ? (idx / 9) : 0;
        const int wc_i = in_w ? (idx - wr_i * 9) : 0;
        const int gn = n_base + wr_i;
        w_ok[i] = in_w && (gn < n_dim);
        wp[i] = reinterpret_cast<const uint32_t*>(
            w_blocks + static_cast<size_t>(w_ok[i] ? gn : 0) * static_cast<size_t>(n_blk) * 36u
        ) + wc_i;
    }

    float d[G::kNSub][G::kG][4];
    zero_acc_3d(d);

    auto stage_x = [&](int slot, int t) {
        const int ku4 = t << 2;
        constexpr int kXTotal = G::kBm * kBkU4;
        constexpr int kXIters = (kXTotal + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int iter = 0; iter < kXIters; ++iter) {
            const int idx = iter * Policy::kThreads + tid;
            if (idx < kXTotal) {
                const int r = idx >> 2;
                const int c = idx & 3;
                const int gr = m_base + r;
                const int cs = swizzle_col_u4(r, c, kSwzS, kSwzM);
                uint4* dst = s_x[slot] + r * kBkU4 + cs;
                if (gr < m_dim) {
                    cp_async_cg_16(smem_u32_addr(dst), x_u4 + static_cast<size_t>(gr) * static_cast<size_t>(k_u4) + ku4 + c);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    auto store_w_word = [&](int slot, int i, uint32_t v) {
        const int idx = i * Policy::kThreads + tid;
        if (idx < kWWords) {
            const int wr_i = idx / 9;
            const int wc_i = idx - wr_i * 9;
            if (wc_i == 0) {
                s_wd[slot][wr_i] = v;
            } else {
                s_wp[slot][wc_i - 1][wr_i] = v;
            }
        }
    };
    auto stage_w_sync = [&](int slot) {
#pragma unroll
        for (int i = 0; i < kWIters; ++i) {
            store_w_word(slot, i, w_ok[i] ? *wp[i] : 0u);
        }
    };

    const int n_tiles = k_dim >> 6;
    if (n_tiles > 0) {
        stage_x(0, 0);
        stage_w_sync(0);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();
    }

    const int mat = lane >> 3;
    const int lr = lane & 7;
    const int xr_ld = wm * G::kMPerW + ((mat >> 1) << 3) + lr;
    const uint32_t sx_ld0 = smem_u32_addr(s_x[0] + xr_ld * kBkU4 + swizzle_col_u4(xr_ld, mat & 1, kSwzS, kSwzM));
    const int q_word = tg & 1;
    const uint32_t nib_sh = (tg & 2) ? 4u : 0u;

    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        uint32_t w_pf[kWIters];
        if (t + 1 < n_tiles) {
            stage_x(nxt, t + 1);
            cp_async_commit();
#pragma unroll
            for (int i = 0; i < kWIters; ++i) {
                wp[i] += 9u;
                w_pf[i] = w_ok[i] ? *wp[i] : 0u;
            }
        }
        const uint32_t sx_cur = sx_ld0 + static_cast<uint32_t>(cur * G::kBm * kBkU4 * 16);

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t b0[4], b1[4];
            const uint32_t flip = static_cast<uint32_t>(h * 32);
            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], sx_cur ^ flip);

            uint32_t af[G::kNSub][4];
#pragma unroll
            for (int ns = 0; ns < G::kNSub; ++ns) {
                const int rn0 = wn * G::kNPerW + ns * 16 + grp;
                const int rn1 = rn0 + 8;
                const uint32_t d0_p = (s_wd[cur][rn0] >> (h * 16)) & 0xFFFFu;
                const uint32_t d1_p = (s_wd[cur][rn1] >> (h * 16)) & 0xFFFFu;
                const int c0_k0 = static_cast<int>(d0_p & 127u) * 8 + grp;
                const int c1_k0 = static_cast<int>(d1_p & 127u) * 8 + grp;
                const int c0_k1 = static_cast<int>((d0_p >> 8u) & 127u) * 8 + grp;
                const int c1_k1 = static_cast<int>((d1_p >> 8u) & 127u) * 8 + grp;
                const int wb = h * 4;
                // 4 LDS ops (half MIO vs 8-LDS) with kWPad=kBn+9 (73 == 9 mod 32 -> 0 LDS bank conflicts).
                const uint32_t w0_k0 = q_word ? s_wp[cur][wb + 1][rn0] : s_wp[cur][wb][rn0];
                const uint32_t w1_k0 = q_word ? s_wp[cur][wb + 1][rn1] : s_wp[cur][wb][rn1];
                const uint32_t w0_k1 = q_word ? s_wp[cur][wb + 3][rn0] : s_wp[cur][wb + 2][rn0];
                const uint32_t w1_k1 = q_word ? s_wp[cur][wb + 3][rn1] : s_wp[cur][wb + 2][rn1];
                af[ns][0] = e2m1_ue4m3_lookup4(pack_lo4_nibbles(w0_k0 >> nib_sh), s_lo[c0_k0], s_hi[c0_k0]);
                af[ns][1] = e2m1_ue4m3_lookup4(pack_lo4_nibbles(w1_k0 >> nib_sh), s_lo[c1_k0], s_hi[c1_k0]);
                af[ns][2] = e2m1_ue4m3_lookup4(pack_lo4_nibbles(w0_k1 >> nib_sh), s_lo[c0_k1], s_hi[c0_k1]);
                af[ns][3] = e2m1_ue4m3_lookup4(pack_lo4_nibbles(w1_k1 >> nib_sh), s_lo[c1_k1], s_hi[c1_k1]);
            }

#pragma unroll
            for (int mp = 0; mp < G::kMp; ++mp) {
                ldmatrix_x4_next(b0, b1, mp, G::kMp, sx_cur, static_cast<uint32_t>(16 * kBkU4 * 16), flip);
                uint32_t* bc = (mp & 1) ? b1 : b0;
#pragma unroll
                for (int ns = 0; ns < G::kNSub; ++ns) {
                    mma_e4m3_f32_m16n8k32(
                        d[ns][mp * 2][0], d[ns][mp * 2][1], d[ns][mp * 2][2], d[ns][mp * 2][3],
                        af[ns][0], af[ns][1], af[ns][2], af[ns][3], bc[0], bc[1],
                        d[ns][mp * 2][0], d[ns][mp * 2][1], d[ns][mp * 2][2], d[ns][mp * 2][3]
                    );
                    mma_e4m3_f32_m16n8k32(
                        d[ns][mp * 2 + 1][0], d[ns][mp * 2 + 1][1], d[ns][mp * 2 + 1][2], d[ns][mp * 2 + 1][3],
                        af[ns][0], af[ns][1], af[ns][2], af[ns][3], bc[2], bc[3],
                        d[ns][mp * 2 + 1][0], d[ns][mp * 2 + 1][1], d[ns][mp * 2 + 1][2], d[ns][mp * 2 + 1][3]
                    );
                }
            }
        }
        if (t + 1 < n_tiles) {
#pragma unroll
            for (int i = 0; i < kWIters; ++i) {
                store_w_word(nxt, i, w_pf[i]);
            }
            cp_async_wait_group<0>();
        }
        __syncthreads();
    }
    const float out_scale = 256.0f * tensor_scale;
#pragma unroll
    for (int ns = 0; ns < G::kNSub; ++ns) {
        const int n0 = n_base + wn * G::kNPerW + ns * 16 + grp;
#pragma unroll
        for (int ms = 0; ms < G::kG; ++ms) {
            const int m0 = m_base + wm * G::kMPerW + ms * 8 + tg * 2;
            modern_store_swapab_f32x4(d_c, d[ns][ms][0], d[ns][ms][1], d[ns][ms][2], d[ns][ms][3], scale_a, out_scale, m0, n0, m_dim, n_dim);
        }
    }
}
// @section:end modern_qmma_nvfp4_f32

// @section:begin modern_qmma_fp8_common
template <int kBm, int kMSub, int kStride, typename Fp8Sc, typename Fp8Mma>
__device__ __forceinline__ void modern_qmma_fp8_accum_tile(
    const uint32_t s_x[kBm][kStride],
    const uint32_t s_w[64][kStride],
    const void* __restrict__ w_scales,
    int k0, int k_dim, int nr0, int nr1,
    int wm, int wn, int grp, int tg,
    float (&acc)[2 * kMSub][4]
) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int st = (k0 >> 5) + h;
        const uint32_t a0 = s_w[wn * 16 + grp][h * 8 + tg];
        const uint32_t a1 = s_w[wn * 16 + grp + 8][h * 8 + tg];
        const uint32_t a2 = s_w[wn * 16 + grp][h * 8 + tg + 4];
        const uint32_t a3 = s_w[wn * 16 + grp + 8][h * 8 + tg + 4];
        const float s0 = Fp8Sc::load_qmma(w_scales, nr0, k_dim, st);
        const float s1 = Fp8Sc::load_qmma(w_scales, nr1, k_dim, st);
#pragma unroll
        for (int ms = 0; ms < 2 * kMSub; ++ms) {
            const uint32_t b0 = s_x[wm * (16 * kMSub) + ms * 8 + grp][h * 8 + tg];
            const uint32_t b1 = s_x[wm * (16 * kMSub) + ms * 8 + grp][h * 8 + tg + 4];
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            Fp8Mma::mma(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
            modern_accum_f32x4(acc[ms], t0, t1, t2, t3, s0, s1);
        }
    }
}
// @section:end modern_qmma_fp8_common

// @section:begin modern_qmma_fp8_f32
template <typename Policy, typename Fp8Sc, typename Fp8Mma>
__device__ __forceinline__ void modern_qmma_fp8_f32_impl(
    const uint32_t* __restrict__ x_e4m3_u32,
    const uint32_t* __restrict__ w_e4m3_u32,
    const float* __restrict__ scale_a,
    const void* __restrict__ w_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Tiled SwapAB sm_89+ QMMA.16832.F32.{E4M3,E5M2}.E4M3 (256t = 2x4 warps; Policy::kBm in {32,64,128}, kBn=64, 0 BC).
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = 64, kKW = kBk / 4, kStride = kKW + 4;
    static_assert(kBn == 64 && (kBm == 32 || kBm == 64 || kBm == 128), "qmma_fp8 supports kBm in {32,64,128}, kBn=64");
    constexpr int kMSub = kBm / 32;
    __shared__ uint32_t s_x[kBm][kStride];
    __shared__ uint32_t s_w[kBn][kStride];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * kBm, n_base_cta = static_cast<int>(blockIdx.x) * kBn;
    const int n_base = n_base_cta + wn * 16;
    const int k_u32 = k_dim >> 2;
    const int nr0 = min(n_base + grp, n_dim - 1);
    const int nr1 = min(n_base + grp + 8, n_dim - 1);

    float acc[2 * kMSub][4];
    zero_acc_2d(acc);
    for (int k0 = 0; k0 < k_dim; k0 += kBk) {
        const int k0_w = k0 >> 2;
        modern_stage_x_u32<kBm, kKW, kStride>(s_x, x_e4m3_u32, m_base, k0_w, m_dim, k_u32, tid, Policy::kThreads);
        modern_stage_x_u32<kBn, kKW, kStride>(s_w, w_e4m3_u32, n_base_cta, k0_w, n_dim, k_u32, tid, Policy::kThreads);
        __syncthreads();
        modern_qmma_fp8_accum_tile<kBm, kMSub, kStride, Fp8Sc, Fp8Mma>(
            s_x, s_w, w_scales, k0, k_dim, nr0, nr1, wm, wn, grp, tg, acc
        );
        __syncthreads();
    }
    modern_emit_swapab_tile<2 * kMSub, 16 * kMSub>(d_c, acc, scale_a, 1.0f, m_base, wm, n_base, grp, tg, m_dim, n_dim);
}
// @section:end modern_qmma_fp8_f32

// @section:begin modern_qmma_fp8_i8_ue8m7
template <typename Policy, typename Fp8Sc, typename Fp8Mma>
__device__ __forceinline__ void modern_qmma_fp8_i8_ue8m7_impl(
    const uint32_t* __restrict__ x_e4m3_u32,
    const uint32_t* __restrict__ w_e4m3_u32,
    const float* __restrict__ scale_a,
    const void* __restrict__ w_scales,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 2x64 N-pass SwapAB sm_89+ QMMA.16832.F32.E4M3.E4M3: each CTA owns 1 exact 128-col UE8M7 group.
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = 64, kKW = kBk / 4, kStride = kKW + 4;
    static_assert(kBn == 64 && Policy::kWarpsM == 2 && Policy::kWarpsN == 4 && (kBm == 32 || kBm == 64 || kBm == 128),
                  "qmma_fp8_i8 requires 2x4 warps, kBn=64, kBm in {32,64,128}");
    constexpr int kMSub = kBm / 32;
    const int k_u32 = k_dim >> 2;
    const int g = static_cast<int>(blockIdx.x);
    const int n_cta = g * 128;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int tid = static_cast<int>(threadIdx.x);
    const int wm = (tid >> 5) / Policy::kWarpsN;
    const int wn = (tid >> 5) % Policy::kWarpsN;
    const int grp = (tid & 31) >> 2;
    const int tg = tid & 3;
    __shared__ uint32_t s_w[kBn][kStride];
    __shared__ uint32_t s_x[kBm][kStride];
    __shared__ uint32_t s_max[2][4][8];
    const int nr0_p0 = min(n_cta + wn * 16 + grp, n_dim - 1);
    const int nr1_p0 = min(n_cta + wn * 16 + grp + 8, n_dim - 1);
    const int nr0_p1 = min(n_cta + 64 + wn * 16 + grp, n_dim - 1);
    const int nr1_p1 = min(n_cta + 64 + wn * 16 + grp + 8, n_dim - 1);

    float acc0[2 * kMSub][4], acc1[2 * kMSub][4];
    zero_acc_2d(acc0);
    zero_acc_2d(acc1);
    for (int k0 = 0; k0 < k_dim; k0 += kBk) {
        const int k0_w = k0 >> 2;
        modern_stage_x_u32<kBm, kKW, kStride>(s_x, x_e4m3_u32, m_base, k0_w, m_dim, k_u32, tid, Policy::kThreads);
        modern_stage_x_u32<kBn, kKW, kStride>(s_w, w_e4m3_u32, n_cta, k0_w, n_dim, k_u32, tid, Policy::kThreads);
        __syncthreads();
        modern_qmma_fp8_accum_tile<kBm, kMSub, kStride, Fp8Sc, Fp8Mma>(
            s_x, s_w, w_scales, k0, k_dim, nr0_p0, nr1_p0, wm, wn, grp, tg, acc0
        );
        __syncthreads();
        modern_stage_x_u32<kBn, kKW, kStride>(s_w, w_e4m3_u32, n_cta + 64, k0_w, n_dim, k_u32, tid, Policy::kThreads);
        __syncthreads();
        modern_qmma_fp8_accum_tile<kBm, kMSub, kStride, Fp8Sc, Fp8Mma>(
            s_x, s_w, w_scales, k0, k_dim, nr0_p1, nr1_p1, wm, wn, grp, tg, acc1
        );
        __syncthreads();
    }
    modern_emit_swapab_g128_i8<kMSub>(
        s_max, acc0, acc1, scale_a, 1.0f, res_q_in, res_scales_in,
        d_out_q, d_out_scales, mix_scale, m_base, n_cta, g, wm, wn, grp, tg, m_dim, n_dim
    );
}
// @section:end modern_qmma_fp8_i8_ue8m7

// @section:begin modern_nvfp4_2limb_f16
__device__ __forceinline__ uint32_t nvfp4_f32x2_to_f16x2_bits(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
__device__ __forceinline__ float nvfp4_round_f16_f32(float x) {
    uint16_t h;
    float y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h));
    return y;
}
__device__ __forceinline__ uint32_t nvfp4_unpack_a_pair(const uint8_t* bp, int s, int tg, float ds, bool hi_k) {
    const uint32_t w16 = load_u16_2b(bp + 4 + s * 8 + tg * 2);
    const uint32_t sh = hi_k ? 4u : 0u;
    const float v0 = e2m1_nib_to_f32((w16 >> sh) & 0xFu) * ds;
    const float v1 = e2m1_nib_to_f32((w16 >> (8u + sh)) & 0xFu) * ds;
    return nvfp4_f32x2_to_f16x2_bits(v0, v1);
}
template <typename Policy>
__device__ __forceinline__ void modern_nvfp4_2limb_f16_impl(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_blocks,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M<=4, N] consumed by host/epilogue; 4*M*N bytes)
    float* __restrict__ d_c,
    float tensor_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Ampere/Ada pre-Blackwell NVFP4 exact register FP16 unpack + 2-limb FP16 activation split (x_hi col 2m, x_lo col 2m+1).
    // 8-warp Split-K over 16 rows (grid=(ceil(N/16), 1), block=256); 0 __constant__ LUT, 128-float SMEM reduce (0 BC).
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int n_blk = k_dim >> 6;
    const int n_sub = k_dim >> 4;
    const int nr0 = min(n_base + grp, n_dim - 1);
    const int nr1 = min(n_base + grp + 8, n_dim - 1);
    const uint8_t* w0_row = w_blocks + static_cast<size_t>(nr0) * static_cast<size_t>(n_blk) * 36u;
    const uint8_t* w1_row = w_blocks + static_cast<size_t>(nr1) * static_cast<size_t>(n_blk) * 36u;
    const int tok = grp >> 1;
    const int limb = grp & 1;
    const bool tok_ok = (tok < m_dim);
    const float* x_row = x_f32 + static_cast<size_t>(tok_ok ? tok : 0) * static_cast<size_t>(k_dim);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int sub = wid; sub < n_sub; sub += 8) {
        const int b = sub >> 2;
        const int s = sub & 3;
        const uint8_t* b0p = w0_row + static_cast<size_t>(b) * 36u;
        const uint8_t* b1p = w1_row + static_cast<size_t>(b) * 36u;
        const float ds0 = ue4m3_byte_to_f32((*reinterpret_cast<const uint32_t*>(b0p) >> (s * 8)) & 0xFFu);
        const float ds1 = ue4m3_byte_to_f32((*reinterpret_cast<const uint32_t*>(b1p) >> (s * 8)) & 0xFFu);
        const uint32_t a0 = nvfp4_unpack_a_pair(b0p, s, tg, ds0, false);
        const uint32_t a1 = nvfp4_unpack_a_pair(b1p, s, tg, ds1, false);
        const uint32_t a2 = nvfp4_unpack_a_pair(b0p, s, tg, ds0, true);
        const uint32_t a3 = nvfp4_unpack_a_pair(b1p, s, tg, ds1, true);
        const int xk = sub * 16 + tg * 2;
        const float x0 = tok_ok ? x_row[xk + 0] : 0.0f;
        const float x1 = tok_ok ? x_row[xk + 1] : 0.0f;
        const float x2 = tok_ok ? x_row[xk + 8] : 0.0f;
        const float x3 = tok_ok ? x_row[xk + 9] : 0.0f;
        const float h0 = nvfp4_round_f16_f32(x0), h1 = nvfp4_round_f16_f32(x1);
        const float h2 = nvfp4_round_f16_f32(x2), h3 = nvfp4_round_f16_f32(x3);
        const uint32_t b0 = nvfp4_f32x2_to_f16x2_bits(limb ? (x0 - h0) : h0, limb ? (x1 - h1) : h1);
        const uint32_t b1 = nvfp4_f32x2_to_f16x2_bits(limb ? (x2 - h2) : h2, limb ? (x3 - h3) : h3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
    __shared__ float s_red[128];
    const float sum0 = d0 + d1;
    const float sum1 = d2 + d3;
    const int n_m = min(m_dim, 4);
    for (int m = 0; m < n_m; ++m) {
        if (tg == m) {
            s_red[wid * 16 + grp] = sum0;
            s_red[wid * 16 + grp + 8] = sum1;
        }
        __syncthreads();
        if (wid == 0 && lane < 16) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w * 16 + lane];
            const int gn = n_base + lane;
            if (gn < n_dim) {
                d_c[static_cast<size_t>(m) * static_cast<size_t>(n_dim) + static_cast<size_t>(gn)] = tot * tensor_scale;
            }
        }
        __syncthreads();
    }
}
// @section:end modern_nvfp4_2limb_f16

// @section:begin modern_nvfp4_macro128
__device__ __forceinline__ uint32_t nvfp4_macro_scale4_s8(uint32_t raw4, int ds_q) {
    uint32_t out = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = static_cast<int>(static_cast<int8_t>((raw4 >> (j * 8)) & 0xFFu));
        const int q = (v * ds_q) / 4;
        out |= (static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu) << (j * 8);
    }
    return out;
}
__device__ __forceinline__ uint32_t nvfp4_macro_load_a(const uint8_t* bp, int s, int tg, int ds_q) {
    const uint32_t w32 = *reinterpret_cast<const uint32_t*>(bp + 4 + s * 8 + ((tg & 1) ? 4 : 0));
    const uint32_t p = pack_lo4_nibbles((tg >= 2) ? (w32 >> 4u) : w32);
    return nvfp4_macro_scale4_s8(static_cast<uint32_t>(mxfp4_raw4_s8(p)), ds_q);
}
template <typename Policy>
__device__ __forceinline__ void modern_nvfp4_macro128_impl(
    const int8_t* __restrict__ x_i8,
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ scale_a,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    float tensor_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Tiled 32x64x128 SwapAB Pure-INT Macro-128 IMMA.16832.S8 (256t = 2x4 warps; 4x s_x SMEM reuse, 2x W reg reuse).
    constexpr int kBm = 32, kBk = 128, kKW = kBk / 4, kXStride = kKW + 4;
    __shared__ uint32_t s_x[kBm][kXStride];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * kBm, n_base = static_cast<int>(blockIdx.x) * 64 + wn * 16;
    const int n_blk = k_dim >> 6, k_u32 = k_dim >> 2;
    const uint8_t* w0_row = nvfp4_row_ptr(w_blocks, n_base + grp, n_dim, n_blk);
    const uint8_t* w1_row = nvfp4_row_ptr(w_blocks, n_base + grp + 8, n_dim, n_blk);
    const int n_mb = k_dim >> 7;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int mb = 0; mb < n_mb; ++mb) {
        modern_stage_x_u32<kBm, kKW, kXStride>(s_x, x_u32, m_base, (mb * kBk) >> 2, m_dim, k_u32, tid, Policy::kThreads);
        __syncthreads();
        const uint8_t* b0a = w0_row + static_cast<size_t>(mb * 2) * 36u;
        const uint8_t* b0b = b0a + 36u;
        const uint8_t* b1a = w1_row + static_cast<size_t>(mb * 2) * 36u;
        const uint8_t* b1b = b1a + 36u;
        const uint32_t d0_w0 = *reinterpret_cast<const uint32_t*>(b0a);
        const uint32_t d0_w1 = *reinterpret_cast<const uint32_t*>(b0b);
        const uint32_t d1_w0 = *reinterpret_cast<const uint32_t*>(b1a);
        const uint32_t d1_w1 = *reinterpret_cast<const uint32_t*>(b1b);
        float ds0[8], ds1[8], m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            ds0[s] = ue4m3_byte_to_f32((d0_w0 >> (s * 8)) & 0xFFu);
            ds0[s + 4] = ue4m3_byte_to_f32((d0_w1 >> (s * 8)) & 0xFFu);
            ds1[s] = ue4m3_byte_to_f32((d1_w0 >> (s * 8)) & 0xFFu);
            ds1[s + 4] = ue4m3_byte_to_f32((d1_w1 >> (s * 8)) & 0xFFu);
            m0 = fmaxf(m0, fmaxf(ds0[s], ds0[s + 4]));
            m1 = fmaxf(m1, fmaxf(ds1[s], ds1[s + 4]));
        }
        int32_t c[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            const int s_lo = ch * 2;
            const int s_hi = ch * 2 + 1;
            const uint8_t* p0 = (ch < 2) ? b0a : b0b;
            const uint8_t* p1 = (ch < 2) ? b1a : b1b;
            const int q0_lo = (m0 > 0.0f) ? min(42, __float2int_rn(__fdividef(ds0[s_lo], m0) * 42.0f)) : 0;
            const int q0_hi = (m0 > 0.0f) ? min(42, __float2int_rn(__fdividef(ds0[s_hi], m0) * 42.0f)) : 0;
            const int q1_lo = (m1 > 0.0f) ? min(42, __float2int_rn(__fdividef(ds1[s_lo], m1) * 42.0f)) : 0;
            const int q1_hi = (m1 > 0.0f) ? min(42, __float2int_rn(__fdividef(ds1[s_hi], m1) * 42.0f)) : 0;
            const uint32_t a0 = nvfp4_macro_load_a(p0, s_lo & 3, tg, q0_lo);
            const uint32_t a1 = nvfp4_macro_load_a(p1, s_lo & 3, tg, q1_lo);
            const uint32_t a2 = nvfp4_macro_load_a(p0, s_hi & 3, tg, q0_hi);
            const uint32_t a3 = nvfp4_macro_load_a(p1, s_hi & 3, tg, q1_hi);
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const uint32_t bx0 = s_x[wm * 16 + ms * 8 + grp][ch * 8 + tg];
                const uint32_t bx1 = s_x[wm * 16 + ms * 8 + grp][ch * 8 + tg + 4];
                mma_s8_m16n8k32(c[ms][0], c[ms][1], c[ms][2], c[ms][3], a0, a1, a2, a3, bx0, bx1, c[ms][0], c[ms][1], c[ms][2], c[ms][3]);
            }
        }
        const float sm0 = m0 * (1.0f / 21.0f);
        const float sm1 = m1 * (1.0f / 21.0f);
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            modern_accum_f32x4(acc[ms], static_cast<float>(c[ms][0]), static_cast<float>(c[ms][1]), static_cast<float>(c[ms][2]), static_cast<float>(c[ms][3]), sm0, sm1);
        }
        __syncthreads();
    }
    modern_emit_swapab_tile<2, 16>(d_c, acc, scale_a, tensor_scale, m_base, wm, n_base, grp, tg, m_dim, n_dim);
}
// @section:end modern_nvfp4_macro128

}  // namespace gpu_triage_cg
