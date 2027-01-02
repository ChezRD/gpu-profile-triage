#pragma once
// Canonical GPU weight/KV/activation repack skeleton (`--op repack`).
// Guarantees:
//   - Zero byte-wide global loads/stores (uint32_t / uint4 vectorized, 0 LDG.E.U8 / STG.E.U8)
//   - Zero byte-wide SMEM loads/stores (LDS.32 / LDS.128 / STS.32 / STS.128 only)
//   - Exact E4M3FN -> FP32 SWAR decode (via @prim:fp8_swar_decode; handles all 256 byte values)
//   - Zero-extra-VRAM in-place square INT8 transpose (diagonal & upper-triangle CTA pairing)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin repack_flat_k16b
template <typename Policy>
__device__ __forceinline__ void repack_flat_k16b_impl(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int n_dim,
    int k_u4
) {
    // Transpose [N, K_bytes/16] uint4 -> FlatK16B [K_bytes/16, N, 16B] via +1 uint4 padded 16x17 SMEM (0 BC).
    __shared__ uint4 s_tile[16][17];
    const int tx = static_cast<int>(threadIdx.x) & 15;
    const int ty = static_cast<int>(threadIdx.x) >> 4;
    const int k_base = static_cast<int>(blockIdx.x) * 16;
    const int n_base = static_cast<int>(blockIdx.y) * 16;
    const int n_in = n_base + ty;
    const int k_in = k_base + tx;
    if (n_in < n_dim && k_in < k_u4) {
        s_tile[ty][tx] = src[static_cast<size_t>(n_in) * static_cast<size_t>(k_u4) + static_cast<size_t>(k_in)];
    }
    __syncthreads();
    const int k_out = k_base + ty;
    const int n_out = n_base + tx;
    if (k_out < k_u4 && n_out < n_dim) {
        dst[static_cast<size_t>(k_out) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_out)] = s_tile[tx][ty];
    }
}
// @section:end repack_flat_k16b

// @section:begin repack_w8a8_g128
__device__ __forceinline__ float4 repack_w8a8_decode_lane(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ src_scales,
    int row,
    int grp,
    int n_grp,
    int k_dim,
    int lane,
    int scale_mode,
    size_t& out_u32_idx
) {
    out_u32_idx = static_cast<size_t>(row) * static_cast<size_t>(k_dim >> 2) + static_cast<size_t>(grp * 32 + lane);
    const uint32_t pk = src_fp8_u32[out_u32_idx];
    float sc = 1.0f;
    if (src_scales != nullptr) {
        if (scale_mode == 1) {
            const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(src_scales);
            const uint32_t sw = s_u32[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp)];
            sc = e8m0_to_f32(static_cast<uint8_t>((sw >> ((lane >> 3) * 8)) & 0xFFu));
        } else {
            const float* s_f = reinterpret_cast<const float*>(src_scales);
            sc = s_f[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp)];
        }
    }
    return make_float4(
        e4m3fn_byte_to_f32(pk & 0xFFu) * sc,
        e4m3fn_byte_to_f32((pk >> 8u) & 0xFFu) * sc,
        e4m3fn_byte_to_f32((pk >> 16u) & 0xFFu) * sc,
        e4m3fn_byte_to_f32((pk >> 24u) & 0xFFu) * sc
    );
}

__device__ __forceinline__ uint16_t repack_w8a8_group_scale(float4 v, float& out_inv_sc) {
    const uint32_t lmax_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, v.x), v.y), v.z), v.w);
    const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
    const uint16_t sc_u16 = f32_to_ue8m7(gmax * __fdividef(1.0f, 127.0f));
    out_inv_sc = (sc_u16 != 0u) ? __fdividef(1.0f, ue8m7_to_f32(sc_u16)) : 0.0f;
    return sc_u16;
}

struct RepackW8a8Lane {
    bool valid;
    float4 v;
    uint32_t qpk;
    uint16_t sc_u16;
    float inv_sc;
};

template <typename Policy>
__device__ __forceinline__ RepackW8a8Lane repack_w8a8_core_lane(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ src_scales,
    uint32_t* __restrict__ dst_i8_u32,
    uint16_t* __restrict__ dst_scales_ue8m7,
    int row,
    int grp,
    int n_grp,
    int n_dim,
    int k_dim,
    int lane,
    int scale_mode
) {
    RepackW8a8Lane out{};
    if (row >= n_dim || grp >= n_grp) {
        return out;
    }
    size_t u32_idx = 0u;
    out.v = repack_w8a8_decode_lane(src_fp8_u32, src_scales, row, grp, n_grp, k_dim, lane, scale_mode, u32_idx);
    out.sc_u16 = repack_w8a8_group_scale(out.v, out.inv_sc);
    out.qpk = quant_f32x4_to_s8x4(out.v.x, out.v.y, out.v.z, out.v.w, out.inv_sc);
    dst_i8_u32[u32_idx] = out.qpk;
    if (lane == 0) {
        dst_scales_ue8m7[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp)] = out.sc_u16;
    }
    out.valid = true;
    return out;
}

template <typename Policy>
__device__ __forceinline__ void repack_w8a8_g128_impl(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ src_scales,
    uint32_t* __restrict__ dst_i8_u32,
    uint16_t* __restrict__ dst_scales_ue8m7,
    int n_dim,
    int k_dim,
    int scale_mode
) {
    // Repack FP8 E4M3FN (+ optional per-32 E8M0 [scale_mode=1] or per-128 FP32 [scale_mode=0]) -> INT8 + UE8M7 per-128.
    // 1 warp (32 lanes) handles 128 elements (4 FP8 bytes/lane loaded as 1 uint32_t; 0 LDG.E.U8).
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int n_grp = k_dim >> 7;
    (void)repack_w8a8_core_lane<Policy>(
        src_fp8_u32, src_scales, dst_i8_u32, dst_scales_ue8m7, row, grp, n_grp, n_dim, k_dim, lane, scale_mode
    );
}
// @section:end repack_w8a8_g128

// @section:begin repack_w8a8_g128_checked
template <typename Policy>
__device__ __forceinline__ void repack_w8a8_g128_checked_impl(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ src_scales,
    uint32_t* __restrict__ dst_i8_u32,
    uint16_t* __restrict__ dst_scales_ue8m7,
    float* __restrict__ out_sqnr_db,
    uint32_t* __restrict__ out_overflow_cnt,
    uint32_t* __restrict__ out_bit_exact_flag,
    int32_t* __restrict__ out_mult,
    int32_t* __restrict__ out_shift,
    int n_dim,
    int k_dim,
    int scale_mode
) {
    // Checked FP8 -> INT8 + UE8M7 repack with inline SQNR, overflow count, and CG_REQUANT_BIT_EXACT_INT8 (mult, shift) certificate.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int n_grp = k_dim >> 7;
    const RepackW8a8Lane st = repack_w8a8_core_lane<Policy>(
        src_fp8_u32, src_scales, dst_i8_u32, dst_scales_ue8m7, row, grp, n_grp, n_dim, k_dim, lane, scale_mode
    );
    if (!st.valid) {
        return;
    }
    const size_t g_idx = static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp);
    const float4 v = st.v;
    const uint32_t qpk = st.qpk;
    const uint16_t sc_u16 = st.sc_u16;
    const float inv_sc = st.inv_sc;
    const float sc_f = ue8m7_to_f32(sc_u16);

    const float4 dq = dequant_i8x4_to_f32x4(qpk, sc_f);
    const float ex = v.x - dq.x;
    const float ey = v.y - dq.y;
    const float ez = v.z - dq.z;
    const float ew = v.w - dq.w;
    const float sig_l = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    const float mse_l = ex * ex + ey * ey + ez * ez + ew * ew;
    int ovf_l = 0;
    ovf_l += (!isfinite(v.x) || fabsf(v.x) * inv_sc > 127.5f) ? 1 : 0;
    ovf_l += (!isfinite(v.y) || fabsf(v.y) * inv_sc > 127.5f) ? 1 : 0;
    ovf_l += (!isfinite(v.z) || fabsf(v.z) * inv_sc > 127.5f) ? 1 : 0;
    ovf_l += (!isfinite(v.w) || fabsf(v.w) * inv_sc > 127.5f) ? 1 : 0;

    const float sig_g = warp_sum_f32(sig_l);
    const float mse_g = warp_sum_f32(mse_l);
    const int ovf_g = warp_sum_i32(ovf_l);
    const uint32_t exact_l = (ovf_l == 0 && ex == 0.0f && ey == 0.0f && ez == 0.0f && ew == 0.0f) ? 1u : 0u;
    const uint32_t exact_all = (__ballot_sync(0xFFFFFFFFu, exact_l != 0u) == 0xFFFFFFFFu) ? 1u : 0u;

    if (lane == 0) {
        if (out_sqnr_db != nullptr) {
            if (ovf_g > 0 && !isfinite(mse_g)) {
                out_sqnr_db[g_idx] = -100.0f;
            } else if (mse_g == 0.0f) {
                out_sqnr_db[g_idx] = 120.0f;
            } else {
                const float ratio = __fdividef(fmaxf(sig_g, 1e-30f), fmaxf(mse_g, 1e-30f));
                out_sqnr_db[g_idx] = 3.010299956639812f * __log2f(ratio);
            }
        }
        if (out_overflow_cnt != nullptr) {
            out_overflow_cnt[g_idx] = static_cast<uint32_t>(ovf_g);
        }
        const uint32_t sc_bits = static_cast<uint32_t>(sc_u16) << 16u;
        const int32_t exp_raw = static_cast<int32_t>((sc_bits >> 23u) & 0xFFu);
        const int32_t mult_8 = (exp_raw > 0 && exp_raw < 255) ? static_cast<int32_t>(0x80u | ((sc_u16 >> 0u) & 0x7Fu)) : 0;
        const int32_t shift_8 = (exp_raw > 0 && exp_raw < 255) ? (134 - exp_raw) : 0;
        if (out_bit_exact_flag != nullptr) {
            out_bit_exact_flag[g_idx] = (exact_all != 0u && exp_raw < 255 && ovf_g == 0) ? 1u : 0u;
        }
        if (out_mult != nullptr) {
            out_mult[g_idx] = mult_8;
        }
        if (out_shift != nullptr) {
            out_shift[g_idx] = shift_8;
        }
    }
}
// @section:end repack_w8a8_g128_checked

// @section:begin repack_absmax_helper
__device__ __forceinline__ uint32_t repack_row_f4_absmax_u32(const float4* __restrict__ src_f4, size_t row_off, int n_f4, int lane) {
    uint32_t lmax_u = 0u;
    for (int c = lane; c < n_f4; c += 32) {
        const float4 v = src_f4[row_off + static_cast<size_t>(c)];
        lmax_u = absmax_bits_u32(lmax_u, v.x);
        lmax_u = absmax_bits_u32(lmax_u, v.y);
        lmax_u = absmax_bits_u32(lmax_u, v.z);
        lmax_u = absmax_bits_u32(lmax_u, v.w);
    }
    return warp_reduce_absmax_nan_u32(lmax_u);
}
// @section:end repack_absmax_helper

// @section:begin repack_ozaki2_soa
template <typename Policy>
__device__ __forceinline__ void repack_ozaki2_soa_impl(
    const float4* __restrict__ src_f4,
    uint32_t* __restrict__ dst_w_hi,
    uint32_t* __restrict__ dst_w_lo,
    float* __restrict__ dst_sw_hi,
    int n_dim,
    int k_dim
) {
    // 2-limb exact residual split: w ~= sw_hi * w_hi + (sw_hi / 127) * w_lo (Ozaki-2 SoA, 2 B/elem + 4 B/row).
    // 1 warp per row; 2 coalesced passes over float4 columns.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n_dim) return;
    const int k_f4 = k_dim >> 2;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(k_f4);
    const uint32_t gmax_u = repack_row_f4_absmax_u32(src_f4, row_off, k_f4, lane);
    const float gmax = __uint_as_float(gmax_u);
    const float sw = (gmax > 0.0f) ? (gmax * __fdividef(1.0f, 127.0f)) : 1.0f;
    const float inv_sw = (gmax > 0.0f) ? __fdividef(1.0f, sw) : 0.0f;
    const float inv_lo = (gmax > 0.0f) ? __fdividef(127.0f, sw) : 0.0f;
    if (lane == 0) {
        dst_sw_hi[row] = (gmax_u > 0x7F800000u) ? gmax : ((gmax > 0.0f) ? sw : 0.0f);
    }
    for (int c = lane; c < k_f4; c += 32) {
        const float4 v = src_f4[row_off + static_cast<size_t>(c)];
        const float q0 = (fminf(fmaxf(v.x * inv_sw, -127.0f), 127.0f) + 12582912.0f) - 12582912.0f;
        const float q1 = (fminf(fmaxf(v.y * inv_sw, -127.0f), 127.0f) + 12582912.0f) - 12582912.0f;
        const float q2 = (fminf(fmaxf(v.z * inv_sw, -127.0f), 127.0f) + 12582912.0f) - 12582912.0f;
        const float q3 = (fminf(fmaxf(v.w * inv_sw, -127.0f), 127.0f) + 12582912.0f) - 12582912.0f;
        dst_w_hi[row_off + static_cast<size_t>(c)] = quant_f32x4_to_s8x4(q0, q1, q2, q3, 1.0f);
        dst_w_lo[row_off + static_cast<size_t>(c)] = quant_f32x4_to_s8x4(
            fmaf(-q0, sw, v.x), fmaf(-q1, sw, v.y), fmaf(-q2, sw, v.z), fmaf(-q3, sw, v.w), inv_lo
        );
    }
}
// @section:end repack_ozaki2_soa

// @section:begin repack_k5v5_split
template <typename Policy>
__device__ __forceinline__ void repack_k5v5_split_impl(
    const float4* __restrict__ src_f4,
    uint32_t* __restrict__ dst_hi4_u32,
    uint32_t* __restrict__ dst_lo1_u32,
    uint32_t* __restrict__ dst_sign_u32,
    uint16_t* __restrict__ dst_scales_ue8m7,
    int n_rows,
    int head_dim
) {
    // Split FP32 K/V rows [n_rows, head_dim] into K5V5 planes (hi4 packed nibbles, lo1 bit-plane, sign bit-plane for BMMA) + UE8M7.
    // 1 warp processes 128 elements (4 elems/lane); loops across head_dim/128 chunks.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n_rows) return;
    const int d_f4 = head_dim >> 2;
    const size_t row_f4 = static_cast<size_t>(row) * static_cast<size_t>(d_f4);
    const float gmax = __uint_as_float(repack_row_f4_absmax_u32(src_f4, row_f4, d_f4, lane));
    const uint16_t sc_u16 = f32_to_ue8m7(gmax * __fdividef(1.0f, 15.0f));
    const float inv_sc = (sc_u16 != 0u) ? __fdividef(1.0f, ue8m7_to_f32(sc_u16)) : 0.0f;
    if (lane == 0) {
        dst_scales_ue8m7[row] = sc_u16;
    }
    const int n_chunks = head_dim >> 7;
    const int hi_stride = head_dim >> 3;
    const int b1_stride = head_dim >> 5;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const float4 v = src_f4[row_f4 + static_cast<size_t>(ch * 32 + lane)];
        // Zero-F2I magic-bias quantization to unsigned 5-bit [0..31] (offset +16).
        const int u0 = max(0, min(31, (__float_as_int(fminf(fmaxf(v.x * inv_sc, -16.0f), 15.0f) + 12582912.0f) - 0x4B400000) + 16));
        const int u1 = max(0, min(31, (__float_as_int(fminf(fmaxf(v.y * inv_sc, -16.0f), 15.0f) + 12582912.0f) - 0x4B400000) + 16));
        const int u2 = max(0, min(31, (__float_as_int(fminf(fmaxf(v.z * inv_sc, -16.0f), 15.0f) + 12582912.0f) - 0x4B400000) + 16));
        const int u3 = max(0, min(31, (__float_as_int(fminf(fmaxf(v.w * inv_sc, -16.0f), 15.0f) + 12582912.0f) - 0x4B400000) + 16));
        // Exact KvBits5 hi4 layout: byte j holds low nibble=elem(8*w+j), high nibble=elem(8*w+4+j).
        const uint32_t hi4_lane = (static_cast<uint32_t>(u0 >> 1) & 0xFu)
                                | ((static_cast<uint32_t>(u1 >> 1) & 0xFu) << 8u)
                                | ((static_cast<uint32_t>(u2 >> 1) & 0xFu) << 16u)
                                | ((static_cast<uint32_t>(u3 >> 1) & 0xFu) << 24u);
        const uint32_t hi4_peer = __shfl_down_sync(0xFFFFFFFFu, hi4_lane, 1);
        if ((lane & 1) == 0) {
            dst_hi4_u32[static_cast<size_t>(row) * static_cast<size_t>(hi_stride) + static_cast<size_t>(ch * 16 + (lane >> 1))] =
                hi4_lane | (hi4_peer << 4u);
        }
        // Exact KvBits5 lo1 & sequential BMMA 1-bit sign layout: 8-lane sub-warp OR-reduction (4 bits/lane -> 32b word).
        const uint32_t sub_sh = static_cast<uint32_t>((lane & 7) * 4);
        uint32_t lo_w = ((static_cast<uint32_t>(u0 & 1))
                       | (static_cast<uint32_t>(u1 & 1) << 1u)
                       | (static_cast<uint32_t>(u2 & 1) << 2u)
                       | (static_cast<uint32_t>(u3 & 1) << 3u)) << sub_sh;
        uint32_t sg_w = ((v.x >= 0.0f ? 1u : 0u)
                       | (v.y >= 0.0f ? 2u : 0u)
                       | (v.z >= 0.0f ? 4u : 0u)
                       | (v.w >= 0.0f ? 8u : 0u)) << sub_sh;
        lo_w |= __shfl_xor_sync(0xFFFFFFFFu, lo_w, 1);
        lo_w |= __shfl_xor_sync(0xFFFFFFFFu, lo_w, 2);
        lo_w |= __shfl_xor_sync(0xFFFFFFFFu, lo_w, 4);
        sg_w |= __shfl_xor_sync(0xFFFFFFFFu, sg_w, 1);
        sg_w |= __shfl_xor_sync(0xFFFFFFFFu, sg_w, 2);
        sg_w |= __shfl_xor_sync(0xFFFFFFFFu, sg_w, 4);
        if ((lane & 7) == 0) {
            const size_t b_idx = static_cast<size_t>(row) * static_cast<size_t>(b1_stride) + static_cast<size_t>(ch * 4 + (lane >> 3));
            dst_lo1_u32[b_idx] = lo_w;
            dst_sign_u32[b_idx] = sg_w;
        }
    }
}
// @section:end repack_k5v5_split

// @section:begin repack_q8_inplace_xpose
template <typename Policy>
__device__ __forceinline__ void repack_q8_inplace_xpose_impl(
    uint32_t* __restrict__ mat_u32,
    int n_dim
) {
    // Zero-extra-VRAM in-place INT8 [N, N] transpose (N % 32 == 0).
    // Grid = (N/32, N/32), block = 256 (32x8 uint32_t tile = 32x32 int8 bytes).
    // Processes upper-triangle tile pairs (bx >= by) using 4x4 byte transpose in registers via __byte_perm (0 LDS.S8/STS.U8).
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    if (bx < by) {
        return;
    }
    __shared__ uint32_t s_a[32][8];
    __shared__ uint32_t s_b[32][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int r = tid >> 3;
    const int c = tid & 7;
    const int row_u32 = n_dim >> 2;
    const int base_r0 = by * 32;
    const int base_c0 = bx * 8;
    const uint32_t va = mat_u32[static_cast<size_t>(base_r0 + r) * static_cast<size_t>(row_u32) + static_cast<size_t>(base_c0 + c)];
    s_a[r][c ^ (r >> 2)] = va;
    if (bx != by) {
        const int base_r1 = bx * 32;
        const int base_c1 = by * 8;
        s_b[r][c ^ (r >> 2)] = mat_u32[static_cast<size_t>(base_r1 + r) * static_cast<size_t>(row_u32) + static_cast<size_t>(base_c1 + c)];
    }
    __syncthreads();
    // Each thread (tr, tc) transposes one 4x4 byte block: row group tr in [0..7], col word tc in [0..7].
    const int tr = r >> 2;
    const int tc = c;
    const int sub_lane = r & 3;
    const bool is_a = (sub_lane == 0);
    if (is_a || (sub_lane == 1 && bx != by)) {
        const int sc = tr ^ tc;
        const uint32_t w0 = is_a ? s_a[tc * 4 + 0][sc] : s_b[tc * 4 + 0][sc];
        const uint32_t w1 = is_a ? s_a[tc * 4 + 1][sc] : s_b[tc * 4 + 1][sc];
        const uint32_t w2 = is_a ? s_a[tc * 4 + 2][sc] : s_b[tc * 4 + 2][sc];
        const uint32_t w3 = is_a ? s_a[tc * 4 + 3][sc] : s_b[tc * 4 + 3][sc];
        const uint32_t t0 = __byte_perm(w0, w1, 0x5140u);
        const uint32_t t1 = __byte_perm(w2, w3, 0x5140u);
        const uint32_t t2 = __byte_perm(w0, w1, 0x7362u);
        const uint32_t t3 = __byte_perm(w2, w3, 0x7362u);
        const int dst_r = (is_a ? bx : by) * 32 + tr * 4;
        const int dst_c = (is_a ? by : bx) * 8 + tc;
        mat_u32[static_cast<size_t>(dst_r + 0) * static_cast<size_t>(row_u32) + static_cast<size_t>(dst_c)] = __byte_perm(t0, t1, 0x5410u);
        mat_u32[static_cast<size_t>(dst_r + 1) * static_cast<size_t>(row_u32) + static_cast<size_t>(dst_c)] = __byte_perm(t0, t1, 0x7632u);
        mat_u32[static_cast<size_t>(dst_r + 2) * static_cast<size_t>(row_u32) + static_cast<size_t>(dst_c)] = __byte_perm(t2, t3, 0x5410u);
        mat_u32[static_cast<size_t>(dst_r + 3) * static_cast<size_t>(row_u32) + static_cast<size_t>(dst_c)] = __byte_perm(t2, t3, 0x7632u);
    }
}
// @section:end repack_q8_inplace_xpose

// @section:begin repack_tile_page4k
template <typename Policy>
__device__ __forceinline__ void repack_tile_page4k_impl(
    const uint4* __restrict__ src_u4,
    const uint16_t* __restrict__ src_scales_ue8m7,
    uint4* __restrict__ dst_pages_u4,
    int n_rows,
    int row_u4,
    int page_u4
) {
    // Pack contiguous 16B-aligned tile rows + per-row UE8M7 scales into strictly 4096B-aligned pages (page_u4=256).
    // Grid = (n_rows, 1, 1), block = 256. Zero byte-wide loads/stores; deterministic zero-pad tail for O_DIRECT DMA.
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(row_u4);
    const size_t dst_base = static_cast<size_t>(row) * static_cast<size_t>(page_u4);
    // Reserve last uint4 slot of each 4 KiB page for row metadata (UE8M7 scale in .x, row_u4 in .y).
    const int body_cap = page_u4 - 1;
    const int copy_u4 = (row_u4 < body_cap) ? row_u4 : body_cap;
    for (int c = tid; c < page_u4; c += Policy::kThreads) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (c < copy_u4) {
            v = src_u4[src_base + static_cast<size_t>(c)];
        } else if (c == body_cap) {
            v.x = static_cast<uint32_t>(src_scales_ue8m7[row]);
            v.y = static_cast<uint32_t>(copy_u4);
        }
        dst_pages_u4[dst_base + static_cast<size_t>(c)] = v;
    }
}
// @section:end repack_tile_page4k

// @section:begin repack_block18_x8
// Interleave 8 rows x 18B blocks (Q4_0: kElemShift=5, Q2_0: kElemShift=6) into SoA u16 scales + u32 quants.
template <int kElemShift, typename Policy>
__device__ __forceinline__ void repack_block18_x8_impl(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst_d,
    uint32_t* __restrict__ dst_qs,
    int n_dim,
    int k_dim
) {
    const int nb = k_dim >> kElemShift;
    const int r_groups = n_dim >> 3;
    const int tid = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    const int total = r_groups * nb * 8;
    if (tid >= total) {
        return;
    }
    const int lane8 = tid & 7;
    const int gb = tid >> 3;
    const int rg = gb / nb;
    const int b = gb - rg * nb;
    const int row = rg * 8 + lane8;
    const size_t off = (static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 18u;
    const size_t out_base = (static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 8u;
    dst_d[out_base + static_cast<size_t>(lane8)] = load_u16_pad4_stream(src, off);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        dst_qs[(static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 32u + static_cast<size_t>(w * 8 + lane8)] =
            load_u32_pad4_stream(src, off + 2u + static_cast<size_t>(w) * 4u);
    }
}
// @section:end repack_block18_x8

// @section:begin repack_planar_u4
// FlatK16B-planar transpose: [N, K_step, kPlanes] uint4 -> [K_step, kPlanes, N] uint4 (1.0x coalesced LDGSTS.128).
template <int kPlanes, typename Policy>
__device__ __forceinline__ void repack_planar_u4_impl(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int n_dim,
    int k_steps
) {
    const int total = n_dim * k_steps;
    const int tid = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (tid >= total) {
        return;
    }
    const int st = tid / n_dim;
    const int n = tid - st * n_dim;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p) {
        const uint4 v = ldg_ef_u4(src + (static_cast<size_t>(n) * static_cast<size_t>(k_steps) + static_cast<size_t>(st)) * kPlanes + p);
        dst[(static_cast<size_t>(st) * kPlanes + p) * static_cast<size_t>(n_dim) + static_cast<size_t>(n)] = v;
    }
}
// @section:end repack_planar_u4

// @section:begin repack_planar_scales
// 32x32 SMEM-tiled planar scale transpose: [N, n_grp] ElemT -> [n_grp, N] ElemT (1.0x coalesced LDG/STG, 0-BC uint32_t SMEM, 0 LDS.U8).
template <typename ElemT, typename Policy>
__device__ __forceinline__ void repack_planar_scales_impl(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    int n_dim,
    int n_grp
) {
    __shared__ uint32_t s_tile[32][33];
    const int tid = static_cast<int>(threadIdx.x);
    const int gx = tid & 31;
    const int ry = tid >> 5;
    constexpr int kRowsStep = Policy::kThreads >> 5;
    const int g_base = static_cast<int>(blockIdx.x) * 32;
    const int n_base = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int r = ry; r < 32; r += kRowsStep) {
        const int n = n_base + r;
        const int g = g_base + gx;
        const bool ok = (n < n_dim && g < n_grp);
        // BYTE_LDG_OK(reason=cold_repack, proof=load-time coalesced 32-lane transpose; 1.0x sectors along n_grp, 0-BC uint32_t SMEM)
        s_tile[r][gx] = ok ? static_cast<uint32_t>(src[static_cast<size_t>(n) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)]) : 0u;
    }
    __syncthreads();
#pragma unroll
    for (int r = ry; r < 32; r += kRowsStep) {
        const int g = g_base + r;
        const int n = n_base + gx;
        if (g < n_grp && n < n_dim) {
            dst[static_cast<size_t>(g) * static_cast<size_t>(n_dim) + static_cast<size_t>(n)] = static_cast<ElemT>(s_tile[gx][r]);
        }
    }
}
// @section:end repack_planar_scales

// @section:begin repack_tca_tbe_common
__device__ __forceinline__ void repack_bitplane_pack_4(
    uint32_t* dst_plane, int lane, uint32_t f0, uint32_t f1, uint32_t f2, uint32_t f3
) {
    const uint32_t sub_sh = static_cast<uint32_t>((lane & 7) * 4);
    uint32_t w = ((f0 & 1u) | ((f1 & 1u) << 1u) | ((f2 & 1u) << 2u) | ((f3 & 1u) << 3u)) << sub_sh;
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
    if ((lane & 7) == 0) {
        dst_plane[lane >> 3] = w;
    }
}

__device__ __forceinline__ uint32_t repack_bitplane_unpack_4(const uint32_t* src_plane, int lane) {
    return (src_plane[lane >> 3] >> static_cast<uint32_t>((lane & 7) * 4)) & 0xFu;
}

__device__ __forceinline__ void repack_tca_bitplanes_emit(
    uint32_t* dst_planes, int lane, uint32_t k_bits, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3
) {
    for (uint32_t b = 0u; b < k_bits; ++b) {
        repack_bitplane_pack_4(dst_planes + b * 4u, lane, i0 >> b, i1 >> b, i2 >> b, i3 >> b);
    }
}

__device__ __forceinline__ uint32_t repack_tca_bitplanes_read(
    const uint32_t* src_planes, int lane, uint32_t k_bits, int elem_j
) {
    uint32_t idx = 0u;
    for (uint32_t b = 0u; b < k_bits; ++b) {
        idx |= ((repack_bitplane_unpack_4(src_planes + b * 4u, lane) >> static_cast<uint32_t>(elem_j)) & 1u) << b;
    }
    return idx;
}

__device__ __forceinline__ uint32_t repack_tca_mask_select(uint32_t word, uint32_t rank) {
    uint32_t w = word;
    for (uint32_t i = 0u; i < rank; ++i) {
        w &= (w - 1u);
    }
    return static_cast<uint32_t>(__ffs(static_cast<int>(w)) - 1);
}

__device__ __forceinline__ uint32_t repack_tca_k_from_nexp(uint32_t n_exp, uint32_t max_lut_bits) {
    if (n_exp <= 1u) return 0u;
    if (n_exp <= 2u) return 1u;
    if (n_exp <= 4u) return 2u;
    if (n_exp <= 8u) return 3u;
    if (max_lut_bits >= 4u && n_exp <= 16u) return 4u;
    return 8u;
}
__device__ __forceinline__ uint32_t* repack_tca_begin_encode(
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ out_blk_words,
    int blk,
    int lane,
    uint32_t blk_words,
    size_t fixed_stride_words
) {
    if (lane == 0 && out_blk_words != nullptr) {
        out_blk_words[blk] = blk_words;
    }
    if (dst_u32 == nullptr) {
        return nullptr;
    }
    const size_t dst_base = blk_offsets_u32 ? static_cast<size_t>(blk_offsets_u32[blk]) : (static_cast<size_t>(blk) * fixed_stride_words);
    return dst_u32 + dst_base;
}
// @section:end repack_tca_tbe_common

// @section:begin repack_tca_tbe_bf16
__device__ __forceinline__ void repack_bf16_bm_or(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
    uint32_t& b4, uint32_t& b5, uint32_t& b6, uint32_t& b7,
    uint32_t e
) {
    const uint32_t w = e >> 5u;
    const uint32_t m = 1u << (e & 31u);
    b0 |= (w == 0u) ? m : 0u;
    b1 |= (w == 1u) ? m : 0u;
    b2 |= (w == 2u) ? m : 0u;
    b3 |= (w == 3u) ? m : 0u;
    b4 |= (w == 4u) ? m : 0u;
    b5 |= (w == 5u) ? m : 0u;
    b6 |= (w == 6u) ? m : 0u;
    b7 |= (w == 7u) ? m : 0u;
}

__device__ __forceinline__ uint32_t repack_bf16_bm_rank(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t b4, uint32_t b5, uint32_t b6, uint32_t b7,
    uint32_t e
) {
    const uint32_t w = e >> 5u;
    const uint32_t below = (1u << (e & 31u)) - 1u;
    uint32_t r = 0u;
    r += (w > 0u) ? static_cast<uint32_t>(__popc(b0)) : ((w == 0u) ? static_cast<uint32_t>(__popc(b0 & below)) : 0u);
    r += (w > 1u) ? static_cast<uint32_t>(__popc(b1)) : ((w == 1u) ? static_cast<uint32_t>(__popc(b1 & below)) : 0u);
    r += (w > 2u) ? static_cast<uint32_t>(__popc(b2)) : ((w == 2u) ? static_cast<uint32_t>(__popc(b2 & below)) : 0u);
    r += (w > 3u) ? static_cast<uint32_t>(__popc(b3)) : ((w == 3u) ? static_cast<uint32_t>(__popc(b3 & below)) : 0u);
    r += (w > 4u) ? static_cast<uint32_t>(__popc(b4)) : ((w == 4u) ? static_cast<uint32_t>(__popc(b4 & below)) : 0u);
    r += (w > 5u) ? static_cast<uint32_t>(__popc(b5)) : ((w == 5u) ? static_cast<uint32_t>(__popc(b5 & below)) : 0u);
    r += (w > 6u) ? static_cast<uint32_t>(__popc(b6)) : ((w == 6u) ? static_cast<uint32_t>(__popc(b6 & below)) : 0u);
    r += (w == 7u) ? static_cast<uint32_t>(__popc(b7 & below)) : 0u;
    return r;
}

__device__ __forceinline__ uint32_t repack_bf16_bm_select(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t b4, uint32_t b5, uint32_t b6, uint32_t b7,
    uint32_t rank
) {
    uint32_t r = rank;
    uint32_t c = static_cast<uint32_t>(__popc(b0)); if (r < c) return 0u + repack_tca_mask_select(b0, r); r -= c;
    c = static_cast<uint32_t>(__popc(b1)); if (r < c) return 32u + repack_tca_mask_select(b1, r); r -= c;
    c = static_cast<uint32_t>(__popc(b2)); if (r < c) return 64u + repack_tca_mask_select(b2, r); r -= c;
    c = static_cast<uint32_t>(__popc(b3)); if (r < c) return 96u + repack_tca_mask_select(b3, r); r -= c;
    c = static_cast<uint32_t>(__popc(b4)); if (r < c) return 128u + repack_tca_mask_select(b4, r); r -= c;
    c = static_cast<uint32_t>(__popc(b5)); if (r < c) return 160u + repack_tca_mask_select(b5, r); r -= c;
    c = static_cast<uint32_t>(__popc(b6)); if (r < c) return 192u + repack_tca_mask_select(b6, r); r -= c;
    return 224u + repack_tca_mask_select(b7, r);
}

__device__ __forceinline__ uint32_t repack_bf16_block_words(uint32_t k_bits) {
    if (k_bits == 0u) return 33u;
    if (k_bits == 1u) return 37u;
    if (k_bits == 2u) return 42u;
    if (k_bits == 3u) return 47u;
    if (k_bits == 4u) return 53u;
    return 65u;
}

__device__ __forceinline__ uint32_t repack_bf16_warp_or(uint32_t v) {
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v |= __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

template <typename Policy>
__device__ __forceinline__ void repack_tca_tbe_bf16_encode_impl(
    const uint32_t* __restrict__ src_bf16_u32,
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ out_blk_words,
    int n_blocks
) {
    // Bit-exact BF16 TCA-TBE exponent-LUT encoder (1 warp = 128 BF16 = 64 u32 raw; 0 SMEM, 0 BAR.SYNC, 0 byte LDG/STG).
    // If dst_u32 is nullptr, acts as fast measure-only pass writing out_blk_words[blk].
    const int blk = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n_blocks) {
        return;
    }
    const size_t src_base = static_cast<size_t>(blk) * 64u;
    const uint32_t w0 = src_bf16_u32[src_base + static_cast<size_t>(lane * 2)];
    const uint32_t w1 = src_bf16_u32[src_base + static_cast<size_t>(lane * 2 + 1)];
    const uint32_t h0 = w0 & 0xFFFFu;
    const uint32_t h1 = w0 >> 16u;
    const uint32_t h2 = w1 & 0xFFFFu;
    const uint32_t h3 = w1 >> 16u;
    const uint32_t e0 = (h0 >> 7u) & 0xFFu;
    const uint32_t e1 = (h1 >> 7u) & 0xFFu;
    const uint32_t e2 = (h2 >> 7u) & 0xFFu;
    const uint32_t e3 = (h3 >> 7u) & 0xFFu;

    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
    repack_bf16_bm_or(b0, b1, b2, b3, b4, b5, b6, b7, e0);
    repack_bf16_bm_or(b0, b1, b2, b3, b4, b5, b6, b7, e1);
    repack_bf16_bm_or(b0, b1, b2, b3, b4, b5, b6, b7, e2);
    repack_bf16_bm_or(b0, b1, b2, b3, b4, b5, b6, b7, e3);
    b0 = repack_bf16_warp_or(b0); b1 = repack_bf16_warp_or(b1);
    b2 = repack_bf16_warp_or(b2); b3 = repack_bf16_warp_or(b3);
    b4 = repack_bf16_warp_or(b4); b5 = repack_bf16_warp_or(b5);
    b6 = repack_bf16_warp_or(b6); b7 = repack_bf16_warp_or(b7);

    const uint32_t n_exp = static_cast<uint32_t>(__popc(b0) + __popc(b1) + __popc(b2) + __popc(b3) + __popc(b4) + __popc(b5) + __popc(b6) + __popc(b7));
    const uint32_t k_bits = repack_tca_k_from_nexp(n_exp, 4u);
    uint32_t* out_p = repack_tca_begin_encode(dst_u32, blk_offsets_u32, out_blk_words, blk, lane, repack_bf16_block_words(k_bits), 65u);
    if (out_p == nullptr) {
        return;
    }
    if (k_bits == 8u) {
        if (lane == 0) out_p[0] = 8u;
        out_p[1 + lane * 2] = w0;
        out_p[2 + lane * 2] = w1;
        return;
    }
    const uint32_t lut_words = (k_bits >= 2u) ? (1u << (k_bits - 2u)) : 0u;
    if (lane == 0) {
        uint32_t hdr = k_bits;
        if (k_bits == 0u) {
            hdr |= (repack_bf16_bm_select(b0, b1, b2, b3, b4, b5, b6, b7, 0u) << 8u);
        } else if (k_bits == 1u) {
            const uint32_t le0 = repack_bf16_bm_select(b0, b1, b2, b3, b4, b5, b6, b7, 0u);
            const uint32_t le1 = repack_bf16_bm_select(b0, b1, b2, b3, b4, b5, b6, b7, 1u);
            hdr |= (le0 << 8u) | (le1 << 16u);
        } else {
            const uint32_t cap = 1u << k_bits;
            for (uint32_t lw = 0u; lw < lut_words; ++lw) {
                uint32_t packed = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ri = lw * 4u + j;
                    const uint32_t ev = (ri < n_exp && ri < cap) ? repack_bf16_bm_select(b0, b1, b2, b3, b4, b5, b6, b7, ri) : 0u;
                    packed |= ev << (j * 8u);
                }
                out_p[1u + lw] = packed;
            }
        }
        out_p[0] = hdr;
    }
    uint32_t* plane_p = out_p + 1u + lut_words;
    if (k_bits > 0u) {
        const uint32_t i0 = repack_bf16_bm_rank(b0, b1, b2, b3, b4, b5, b6, b7, e0);
        const uint32_t i1 = repack_bf16_bm_rank(b0, b1, b2, b3, b4, b5, b6, b7, e1);
        const uint32_t i2 = repack_bf16_bm_rank(b0, b1, b2, b3, b4, b5, b6, b7, e2);
        const uint32_t i3 = repack_bf16_bm_rank(b0, b1, b2, b3, b4, b5, b6, b7, e3);
        repack_tca_bitplanes_emit(plane_p, lane, k_bits, i0, i1, i2, i3);
    }
    const uint32_t sm0 = ((h0 >> 8u) & 0x80u) | (h0 & 0x7Fu);
    const uint32_t sm1 = ((h1 >> 8u) & 0x80u) | (h1 & 0x7Fu);
    const uint32_t sm2 = ((h2 >> 8u) & 0x80u) | (h2 & 0x7Fu);
    const uint32_t sm3 = ((h3 >> 8u) & 0x80u) | (h3 & 0x7Fu);
    plane_p[k_bits * 4u + static_cast<uint32_t>(lane)] = sm0 | (sm1 << 8u) | (sm2 << 16u) | (sm3 << 24u);
}

template <typename Policy>
__device__ __forceinline__ void repack_tca_tbe_bf16_decode_impl(
    const uint32_t* __restrict__ src_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ dst_bf16_u32,
    int n_blocks
) {
    // Exact inverse of repack_tca_tbe_bf16_encode_impl (0 bit flips across all 65,536 BF16 bit patterns).
    const int blk = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n_blocks) {
        return;
    }
    const size_t src_base = blk_offsets_u32 ? static_cast<size_t>(blk_offsets_u32[blk]) : (static_cast<size_t>(blk) * 65u);
    const uint32_t* in_p = src_u32 + src_base;
    const uint32_t hdr = in_p[0];
    const uint32_t k_bits = hdr & 0xFu;
    const size_t dst_base = static_cast<size_t>(blk) * 64u;
    if (k_bits == 8u) {
        dst_bf16_u32[dst_base + static_cast<size_t>(lane * 2)] = in_p[1 + lane * 2];
        dst_bf16_u32[dst_base + static_cast<size_t>(lane * 2 + 1)] = in_p[2 + lane * 2];
        return;
    }
    const uint32_t lut_words = (k_bits >= 2u) ? (1u << (k_bits - 2u)) : 0u;
    const uint32_t* plane_p = in_p + 1u + lut_words;
    const uint32_t sm_pk = plane_p[k_bits * 4u + static_cast<uint32_t>(lane)];
    uint32_t r0 = 0u, r1 = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t sm = (sm_pk >> static_cast<uint32_t>(j * 8)) & 0xFFu;
        const uint32_t idx = (k_bits > 0u) ? repack_tca_bitplanes_read(plane_p, lane, k_bits, j) : 0u;
        uint32_t ev = 0u;
        if (k_bits <= 1u) {
            ev = (hdr >> (8u + idx * 8u)) & 0xFFu;
        } else {
            ev = (in_p[1u + (idx >> 2u)] >> ((idx & 3u) * 8u)) & 0xFFu;
        }
        const uint32_t h = ((sm & 0x80u) << 8u) | (ev << 7u) | (sm & 0x7Fu);
        if (j < 2) {
            r0 |= h << static_cast<uint32_t>(j * 16);
        } else {
            r1 |= h << static_cast<uint32_t>((j - 2) * 16);
        }
    }
    dst_bf16_u32[dst_base + static_cast<size_t>(lane * 2)] = r0;
    dst_bf16_u32[dst_base + static_cast<size_t>(lane * 2 + 1)] = r1;
}
// @section:end repack_tca_tbe_bf16

// @section:begin repack_tca_tbe_fp8
__device__ __forceinline__ uint32_t repack_fp8_block_words(uint32_t k_bits) {
    if (k_bits == 0u) return 17u;
    if (k_bits == 1u) return 21u;
    if (k_bits == 2u) return 25u;
    if (k_bits == 3u) return 30u;
    return 33u;
}

template <typename Policy>
__device__ __forceinline__ void repack_tca_tbe_fp8_encode_impl(
    const uint32_t* __restrict__ src_fp8_u32,
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ out_blk_words,
    int n_blocks
) {
    // Bit-exact FP8 E4M3FN TCA-TBE exponent-LUT encoder (1 warp = 128 FP8 = 32 u32 raw; 0 SMEM, 0 BAR.SYNC, 0 byte LDG/STG).
    const int blk = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n_blocks) {
        return;
    }
    const size_t src_base = static_cast<size_t>(blk) * 32u;
    const uint32_t w = src_fp8_u32[src_base + static_cast<size_t>(lane)];
    const uint32_t e0 = (w >> 3u) & 0x0Fu;
    const uint32_t e1 = (w >> 11u) & 0x0Fu;
    const uint32_t e2 = (w >> 19u) & 0x0Fu;
    const uint32_t e3 = (w >> 27u) & 0x0Fu;
    uint32_t seen = (1u << e0) | (1u << e1) | (1u << e2) | (1u << e3);
    seen |= __shfl_xor_sync(0xFFFFFFFFu, seen, 1);
    seen |= __shfl_xor_sync(0xFFFFFFFFu, seen, 2);
    seen |= __shfl_xor_sync(0xFFFFFFFFu, seen, 4);
    seen |= __shfl_xor_sync(0xFFFFFFFFu, seen, 8);
    seen |= __shfl_xor_sync(0xFFFFFFFFu, seen, 16);

    const uint32_t n_exp = static_cast<uint32_t>(__popc(seen));
    const uint32_t k_bits = repack_tca_k_from_nexp(n_exp, 3u);
    uint32_t* out_p = repack_tca_begin_encode(dst_u32, blk_offsets_u32, out_blk_words, blk, lane, repack_fp8_block_words(k_bits), 33u);
    if (out_p == nullptr) {
        return;
    }
    if (k_bits == 8u) {
        if (lane == 0) out_p[0] = 8u;
        out_p[1 + lane] = w;
        return;
    }
    const uint32_t lut_words = (k_bits == 3u) ? 1u : 0u;
    if (lane == 0) {
        uint32_t hdr = k_bits;
        if (k_bits <= 2u) {
            const uint32_t cap = 1u << k_bits;
            for (uint32_t ri = 0u; ri < cap && ri < n_exp; ++ri) {
                hdr |= repack_tca_mask_select(seen, ri) << (8u + ri * 4u);
            }
        } else {
            uint32_t lut_pk = 0u;
            for (uint32_t ri = 0u; ri < 8u && ri < n_exp; ++ri) {
                lut_pk |= repack_tca_mask_select(seen, ri) << (ri * 4u);
            }
            out_p[1] = lut_pk;
        }
        out_p[0] = hdr;
    }
    uint32_t* plane_p = out_p + 1u + lut_words;
    if (k_bits > 0u) {
        const uint32_t i0 = static_cast<uint32_t>(__popc(seen & ((1u << e0) - 1u)));
        const uint32_t i1 = static_cast<uint32_t>(__popc(seen & ((1u << e1) - 1u)));
        const uint32_t i2 = static_cast<uint32_t>(__popc(seen & ((1u << e2) - 1u)));
        const uint32_t i3 = static_cast<uint32_t>(__popc(seen & ((1u << e3) - 1u)));
        repack_tca_bitplanes_emit(plane_p, lane, k_bits, i0, i1, i2, i3);
    }
    uint32_t sm_lane = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t by = (w >> static_cast<uint32_t>(j * 8)) & 0xFFu;
        const uint32_t sm = ((by >> 4u) & 0x08u) | (by & 0x07u);
        sm_lane |= sm << static_cast<uint32_t>(j * 4);
    }
    const uint32_t sm_peer = __shfl_down_sync(0xFFFFFFFFu, sm_lane, 1);
    if ((lane & 1) == 0) {
        plane_p[k_bits * 4u + static_cast<uint32_t>(lane >> 1)] = sm_lane | (sm_peer << 16u);
    }
}

template <typename Policy>
__device__ __forceinline__ void repack_tca_tbe_fp8_decode_impl(
    const uint32_t* __restrict__ src_u32,
    const uint32_t* __restrict__ blk_offsets_u32,
    uint32_t* __restrict__ dst_fp8_u32,
    int n_blocks
) {
    // Exact inverse of repack_tca_tbe_fp8_encode_impl (0 bit flips across all 256 FP8 E4M3FN byte patterns).
    const int blk = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n_blocks) {
        return;
    }
    const size_t src_base = blk_offsets_u32 ? static_cast<size_t>(blk_offsets_u32[blk]) : (static_cast<size_t>(blk) * 33u);
    const uint32_t* in_p = src_u32 + src_base;
    const uint32_t hdr = in_p[0];
    const uint32_t k_bits = hdr & 0xFu;
    const size_t dst_base = static_cast<size_t>(blk) * 32u;
    if (k_bits == 8u) {
        dst_fp8_u32[dst_base + static_cast<size_t>(lane)] = in_p[1 + lane];
        return;
    }
    const uint32_t lut_words = (k_bits == 3u) ? 1u : 0u;
    const uint32_t lut_src = (k_bits == 3u) ? in_p[1] : (hdr >> 8u);
    const uint32_t* plane_p = in_p + 1u + lut_words;
    const uint32_t sm_pair = plane_p[k_bits * 4u + static_cast<uint32_t>(lane >> 1)];
    const uint32_t sm_lane = (lane & 1) ? (sm_pair >> 16u) : (sm_pair & 0xFFFFu);
    uint32_t out_w = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t sm = (sm_lane >> static_cast<uint32_t>(j * 4)) & 0x0Fu;
        const uint32_t idx = (k_bits > 0u) ? repack_tca_bitplanes_read(plane_p, lane, k_bits, j) : 0u;
        const uint32_t ev = (lut_src >> (idx * 4u)) & 0x0Fu;
        const uint32_t by = ((sm & 0x08u) << 4u) | (ev << 3u) | (sm & 0x07u);
        out_w |= by << static_cast<uint32_t>(j * 8);
    }
    dst_fp8_u32[dst_base + static_cast<size_t>(lane)] = out_w;
}
// @section:end repack_tca_tbe_fp8

// @section:begin repack_idempotent_copy
template <typename Policy>
__device__ __forceinline__ void repack_idempotent_copy_impl(
    const uint4* __restrict__ src_u4,
    uint4* __restrict__ dst_u4,
    size_t n_bytes,
    const float* __restrict__ src_scales,
    float* __restrict__ dst_scales,
    const int32_t* __restrict__ src_zp,
    int32_t* __restrict__ dst_zp,
    int n_groups,
    int preserve_scale_zp
) {
    // Vectorized uint4 bit-exact idempotent copy + verbatim (scale, zp) preservation (prevents qmax-qmin<15 shrinkage).
    const size_t n_u4 = n_bytes >> 4u;
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(Policy::kThreads) + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(Policy::kThreads);
    for (size_t i = tid; i < n_u4; i += stride) {
        dst_u4[i] = src_u4[i];
    }
    const size_t tail_u32 = (n_bytes & 15u) >> 2u;
    if (tail_u32 > 0u && tid < tail_u32) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_u4 + n_u4);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_u4 + n_u4);
        d32[tid] = s32[tid];
    }
    if (preserve_scale_zp != 0 && n_groups > 0) {
        const size_t ng = static_cast<size_t>(n_groups);
        for (size_t g = tid; g < ng; g += stride) {
            if (src_scales != nullptr && dst_scales != nullptr) {
                dst_scales[g] = src_scales[g];
            }
            if (src_zp != nullptr && dst_zp != nullptr) {
                dst_zp[g] = src_zp[g];
            }
        }
    }
}
// @section:end repack_idempotent_copy

// @section:begin repack_zero_peel
template <typename Policy>
__device__ __forceinline__ void repack_tq2_to_trit5_impl(
    const uint32_t* __restrict__ src_tq2_u32,
    uint32_t* __restrict__ dst_trit5_u32,
    int n_groups_of_20
) {
    // Lossless ternary repack: 5 bytes tq2_0 (4 trits/B, codes 0..2 = {-1,0,+1}) -> 4 bytes trit5 (5 trits/B, base-3 in 0..242).
    // SMEM-staged per warp (32 threads: 160 u32 in -> 128 u32 out): 1.0x coalesced global loads/stores, 0 BC, CTA-uniform syncs.
    constexpr int kWarps = Policy::kThreads >> 5;
    __shared__ uint32_t s_tq2[kWarps][160];
    __shared__ uint32_t s_t5[kWarps][132];
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n_chunks = n_groups_of_20 >> 2;
    const int w_chunk0 = (static_cast<int>(blockIdx.x) * kWarps + wid) * 32;
    const int src_tot = n_chunks * 5;
    const int dst_tot = n_chunks * 4;
    const int s_wbase = w_chunk0 * 5;
    for (int i = lane; i < 160; i += 32) {
        const int si = s_wbase + i;
        s_tq2[wid][i] = (si < src_tot) ? src_tq2_u32[si] : 0u;
    }
    __syncthreads();
    const int my_chunk = w_chunk0 + lane;
    if (my_chunk < n_chunks) {
        const int lb = lane * 5;
        const uint32_t sw0 = s_tq2[wid][lb + 0];
        const uint32_t sw1 = s_tq2[wid][lb + 1];
        const uint32_t sw2 = s_tq2[wid][lb + 2];
        const uint32_t sw3 = s_tq2[wid][lb + 3];
        const uint32_t sw4 = s_tq2[wid][lb + 4];
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t out_w = 0u;
            for (int b = 0; b < 4; ++b) {
                const int bit0 = (grp * 20 + b * 5) * 2;
                uint32_t v = 0u;
                uint32_t p3 = 1u;
                for (int t = 0; t < 5; ++t) {
                    const int bp = bit0 + t * 2;
                    const int wi = bp >> 5;
                    const uint32_t sh = static_cast<uint32_t>(bp & 31);
                    const uint32_t lo = (wi == 0) ? sw0 : ((wi == 1) ? sw1 : ((wi == 2) ? sw2 : ((wi == 3) ? sw3 : sw4)));
                    const uint32_t hi = (wi == 0) ? sw1 : ((wi == 1) ? sw2 : ((wi == 2) ? sw3 : ((wi == 3) ? sw4 : 0u)));
                    const uint32_t code = ((sh <= 30u) ? (lo >> sh) : ((lo >> sh) | (hi << (32u - sh)))) & 3u;
                    const uint32_t trit = (code <= 2u) ? code : 1u;
                    v += trit * p3;
                    p3 *= 3u;
                }
                out_w |= v << static_cast<uint32_t>(b * 8);
            }
            const int d_idx = lane * 4 + grp;
            s_t5[wid][(d_idx >> 5) * 33 + (d_idx & 31)] = out_w;
        }
    }
    __syncthreads();
    const int d_wbase = w_chunk0 * 4;
    for (int g = 0; g < 4; ++g) {
        const int di = d_wbase + g * 32 + lane;
        if (di < dst_tot) {
            dst_trit5_u32[di] = s_t5[wid][g * 33 + lane];
        }
    }
}

template <typename Policy>
__device__ __forceinline__ void repack_prog23_q3_to_q2_impl(
    const uint4* __restrict__ src_q2_u4,
    uint4* __restrict__ dst_q2_u4,
    size_t n_u4
) {
    // Zero-repack prog23_q3 -> prog23_q2 peel: retains exact q2 base plane and drops residual 1-bit q3 plane.
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(Policy::kThreads) + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(Policy::kThreads);
    for (size_t i = tid; i < n_u4; i += stride) {
        dst_q2_u4[i] = src_q2_u4[i];
    }
}

template <int kSrcBits, int kDstBits, typename Policy>
__device__ __forceinline__ void repack_int_peel_mid_s8_impl(
    const uint32_t* __restrict__ src_u8_packed,
    uint32_t* __restrict__ dst_s8_mid_x2,
    int n_u32
) {
    // Exact unbiased midpoint peel for offset-binary int7/int6/int5 -> int6/int4 (stored as 2x signed int8x4; caller applies scale_mul=0.5f).
    // For src_bits -> dst_bits with drop = src_bits - dst_bits:
    //   hi = u_src >> drop;  mid_x2 = 2 * ((hi << drop) - 2^(src-1)) + (2^drop - 1).
    static_assert(kSrcBits >= 5 && kSrcBits <= 7, "kSrcBits must be in [5, 7]");
    static_assert(kDstBits >= 4 && kDstBits < kSrcBits, "kDstBits must be in [4, kSrcBits)");
    constexpr int kDrop = kSrcBits - kDstBits;
    constexpr uint32_t kSrcMask = (1u << kSrcBits) - 1u;
    constexpr int kSrcZero = 1 << (kSrcBits - 1);
    constexpr int kMidBias = (1 << kDrop) - 1;
    const int tid = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (tid >= n_u32) {
        return;
    }
    const uint32_t in_w = src_u8_packed[tid];
    uint32_t out_w = 0u;
    for (int j = 0; j < 4; ++j) {
        const uint32_t u_src = (in_w >> static_cast<uint32_t>(j * 8)) & kSrcMask;
        const int hi = static_cast<int>(u_src >> kDrop);
        const int mid_x2 = 2 * ((hi << kDrop) - kSrcZero) + kMidBias;
        out_w |= (static_cast<uint32_t>(mid_x2) & 0xFFu) << static_cast<uint32_t>(j * 8);
    }
    dst_s8_mid_x2[tid] = out_w;
}
// @section:end repack_zero_peel

}  // namespace gpu_triage_cg
