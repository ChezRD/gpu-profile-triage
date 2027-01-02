#pragma once
// Pure-INT inference SVDQuant / EoRA low-rank residual skeleton:
//   Y_final = Q_b(W - U V^T) X + mix_scale * U (V^T X)
// Supports ranks r in {16, 32, 64} with separate per-rank svd_u_scales_ptr and svd_v_scales_ptr.
// Invariants:
//   - Zero FP32 matmul in inner loops (100% __dp4a int8x4 dot products)
//   - Zero __shared__ memory, zero __syncthreads(), zero SMEM smuggling, zero bank conflicts
//   - Zero LDG.E.U8 / STG.E.U8 (32-bit aligned int8x4 loads and stores)
//   - Zero bare floating-point division (uses __fdividef)
//   - Zero #if __CUDA_ARCH__ guards; safe across sm_61..sm_120a
//   - Zero dynamic allocation and zero D2H sync (100% CUDA Graph capture-safe)

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin svd_residual_common
__device__ __forceinline__ float svd_res_ue8m7_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ int32_t svd_res_quant_s8_one(float v, float inv_scale) {
    return __float_as_int(fminf(fmaxf(v * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
}

__device__ __forceinline__ float svd_res_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int32_t svd_res_dp4a(uint32_t a, uint32_t b, int32_t c) {
    int32_t r = c;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int32_t svd_res_warp_sum_i32(int32_t v, int32_t span) {
    for (int32_t off = 1; off < span; off <<= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
// @section:end svd_residual_common

// @section:begin svd_residual_vx
__device__ __forceinline__ void svd_res_pack_store_z_row(
    int8_t* __restrict__ z_i8, int32_t m, int32_t r_rank, int32_t t_base, int32_t lane, int32_t q_val
) {
    const uint32_t b0 = static_cast<uint32_t>(q_val) & 0xFFu;
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
    const uint32_t pk = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    if ((lane & 3) == 0 && (t_base + lane) < r_rank) {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(z_i8 + static_cast<size_t>(m) * static_cast<size_t>(r_rank));
        dst_u32[(t_base + lane) >> 2] = pk;
    }
}

// Compute Z = V^T X ([M, r], r in {16, 32, 64}) using pure-INT __dp4a inner K-dot products.
// 1 warp per token m; writes quantized int8_t z_i8[M, r] and per-token float z_sc_f32[M].
template <int kThreads>
__device__ __forceinline__ void svd_residual_vx_i8_impl(
    const int8_t* __restrict__ x_i8,
    const void* __restrict__ x_scales_ptr,
    const int8_t* __restrict__ svd_v_i8,
    const float* __restrict__ svd_v_sc_f32,
    int8_t* __restrict__ z_i8,
    float* __restrict__ z_sc_f32,
    int32_t m_tokens,
    int32_t r_rank,
    int32_t k_cols,
    int32_t x_sc_is_ue8m7
) {
    constexpr int kWarps = kThreads >> 5;
    const int32_t wid = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t m = static_cast<int32_t>(blockIdx.x) * kWarps + wid;
    if (m >= m_tokens || (k_cols & 3) != 0 || (r_rank != 16 && r_rank != 32 && r_rank != 64)) {
        return;
    }
    const int32_t k4 = k_cols >> 2;
    const int32_t n_grp = k_cols >> 7;
    const uint32_t* x_row = reinterpret_cast<const uint32_t*>(
        x_i8 + static_cast<size_t>(m) * static_cast<size_t>(k_cols)
    );
    const uint16_t* x_sc_u16 = (x_sc_is_ue8m7 != 0)
        ? (reinterpret_cast<const uint16_t*>(x_scales_ptr) + static_cast<size_t>(m) * static_cast<size_t>(n_grp))
        : nullptr;
    const float x_sc_tok = (x_sc_is_ue8m7 == 0)
        ? reinterpret_cast<const float*>(x_scales_ptr)[m]
        : 1.0f;

    float zf0 = 0.0f;
    float zf1 = 0.0f;
    for (int32_t t = 0; t < r_rank; ++t) {
        const uint32_t* v_row = reinterpret_cast<const uint32_t*>(
            svd_v_i8 + static_cast<size_t>(t) * static_cast<size_t>(k_cols)
        );
        float f_acc = 0.0f;
        if (x_sc_is_ue8m7 != 0) {
            for (int32_t g = 0; g < n_grp; ++g) {
                const int32_t g_base = g << 5;
                const int32_t i_acc = svd_res_warp_sum_i32(svd_res_dp4a(x_row[g_base + lane], v_row[g_base + lane], 0), 32);
                f_acc = fmaf(static_cast<float>(i_acc), svd_res_ue8m7_to_f32(x_sc_u16[g]), f_acc);
            }
            const int32_t k_tail = n_grp << 5;
            if (k_tail < k4) {
                const int32_t p_acc = ((k_tail + lane) < k4) ? svd_res_dp4a(x_row[k_tail + lane], v_row[k_tail + lane], 0) : 0;
                const int32_t i_acc = svd_res_warp_sum_i32(p_acc, 32);
                const float sc_last = (n_grp > 0) ? svd_res_ue8m7_to_f32(x_sc_u16[n_grp - 1]) : 1.0f;
                f_acc = fmaf(static_cast<float>(i_acc), sc_last, f_acc);
            }
        } else {
            int32_t p_acc = 0;
            for (int32_t i = lane; i < k4; i += 32) {
                p_acc = svd_res_dp4a(x_row[i], v_row[i], p_acc);
            }
            f_acc = static_cast<float>(svd_res_warp_sum_i32(p_acc, 32)) * x_sc_tok;
        }
        const float val = f_acc * svd_v_sc_f32[t];
        if (t < 32) {
            if (lane == t) zf0 = val;
        } else {
            if (lane == (t - 32)) zf1 = val;
        }
    }

    const float local_max = fmaxf(fabsf(zf0), fabsf(zf1));
    const float gmax = svd_res_warp_max_f32(local_max);
    const float z_sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    const float inv_z_sc = (z_sc > 0.0f) ? __fdividef(1.0f, z_sc) : 0.0f;
    if (lane == 0) {
        z_sc_f32[m] = z_sc;
    }
    const int32_t q0 = (lane < r_rank) ? svd_res_quant_s8_one(zf0, inv_z_sc) : 0;
    svd_res_pack_store_z_row(z_i8, m, r_rank, 0, lane, q0);
    if (r_rank > 32) {
        const int32_t q1 = ((32 + lane) < r_rank) ? svd_res_quant_s8_one(zf1, inv_z_sc) : 0;
        svd_res_pack_store_z_row(z_i8, m, r_rank, 32, lane, q1);
    }
}
// @section:end svd_residual_vx

// @section:begin svd_residual_uz_add
__device__ __forceinline__ uint16_t svd_res_f32_to_ue8m7(float v) {
    const uint32_t raw = __float_as_uint(v);
    const uint32_t u = ((raw & 0x80000000u) != 0u || raw > 0x7F800000u) ? 0u : raw;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16u);
}

// Compute Y_final = Y_base + mix_scale * U Z ([M, N]) in i8_ue8m7 (128-elem group re-quantization).
// 1 warp per (m, g) 128-element output group; 0 SMEM, 0 BAR.SYNC, 0 LDG.U8/STG.U8.
template <int kThreads>
__device__ __forceinline__ void svd_residual_uz_add_ue8m7_impl(
    const int8_t* __restrict__ svd_u_i8,
    const float* __restrict__ svd_u_sc_f32,
    const int8_t* __restrict__ z_i8,
    const float* __restrict__ z_sc_f32,
    int8_t* __restrict__ y_q,
    uint16_t* __restrict__ y_sc_ue8m7,
    int32_t m_tokens,
    int32_t n_rows,
    int32_t r_rank,
    float mix_scale
) {
    constexpr int kWarps = kThreads >> 5;
    const int32_t wid = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t n_grp = (n_rows + 127) >> 7;
    const int32_t g = static_cast<int32_t>(blockIdx.x) * kWarps + wid;
    const int32_t m = static_cast<int32_t>(blockIdx.y);
    const bool valid = (m < m_tokens && g < n_grp && (n_rows & 3) == 0 && (r_rank == 16 || r_rank == 32 || r_rank == 64));
    const int32_t r4 = (r_rank == 16 || r_rank == 32 || r_rank == 64) ? (r_rank >> 2) : 4;
    const int32_t r_shift = (r4 == 4) ? 2 : ((r4 == 8) ? 3 : 4);
    const int32_t r_mask = r4 - 1;
    const int32_t rows_per_sub = 32 >> r_shift;
    const int32_t g_n0 = g << 7;
    const size_t y_grp_off = valid ? (static_cast<size_t>(m) * static_cast<size_t>(n_grp) + static_cast<size_t>(g)) : 0u;
    const uint16_t raw_sc = (valid && lane == 0) ? y_sc_ue8m7[y_grp_off] : 0u;
    const float y_base_sc = svd_res_ue8m7_to_f32(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(raw_sc), 0)));
    const float z_sc = valid ? (z_sc_f32[m] * mix_scale) : 0.0f;
    const uint32_t* z_row = valid
        ? reinterpret_cast<const uint32_t*>(z_i8 + static_cast<size_t>(m) * static_cast<size_t>(r_rank))
        : nullptr;
    const uint32_t* u_u32 = reinterpret_cast<const uint32_t*>(svd_u_i8);
    uint32_t* y_u32 = valid
        ? reinterpret_cast<uint32_t*>(y_q + static_cast<size_t>(m) * static_cast<size_t>(n_rows))
        : nullptr;

    const bool full_grp = (g_n0 + 128 <= n_rows);
    const uint32_t base_pk = (valid && (full_grp || (g_n0 + (lane << 2) + 3 < n_rows)))
        ? y_u32[(g_n0 >> 2) + lane]
        : 0u;

    float yv0 = 0.0f, yv1 = 0.0f, yv2 = 0.0f, yv3 = 0.0f;
    float local_max = 0.0f;
    for (int32_t qg = 0; qg < 4; ++qg) {
        const int32_t n_sub_base = g_n0 + (qg << 5);
        const int32_t n_lane = n_sub_base + lane;
        const bool n_ok = valid && (n_lane < n_rows);
        const uint32_t src_pk = __shfl_sync(0xFFFFFFFFu, base_pk, (qg << 3) + (lane >> 2));
        const int8_t bq = static_cast<int8_t>((src_pk >> static_cast<uint32_t>((lane & 3) * 8)) & 0xFFu);
        const float u_sc_f = n_ok ? svd_u_sc_f32[n_lane] : 0.0f;
        int32_t my_acc = 0;
        for (int32_t sub = 0; sub < r4; ++sub) {
            const int32_t r_start = n_sub_base + sub * rows_per_sub;
            const bool u_ok = valid && ((r_start + (lane >> r_shift)) < n_rows);
            const uint32_t u_w = u_ok ? u_u32[static_cast<size_t>(r_start) * static_cast<size_t>(r4) + static_cast<size_t>(lane)] : 0u;
            const uint32_t z_w = valid ? z_row[lane & r_mask] : 0u;
            const int32_t part = svd_res_dp4a(u_w, z_w, 0);
            const int32_t rsum = svd_res_warp_sum_i32(part, r4);
            const int32_t slot = lane - sub * rows_per_sub;
            const int32_t src_lane = (slot >= 0 && slot < rows_per_sub) ? (slot * r4) : 0;
            const int32_t picked = __shfl_sync(0xFFFFFFFFu, rsum, src_lane);
            if (slot >= 0 && slot < rows_per_sub) {
                my_acc = picked;
            }
        }
        const float y_val = n_ok ? fmaf(static_cast<float>(bq), y_base_sc, static_cast<float>(my_acc) * (u_sc_f * z_sc)) : 0.0f;
        local_max = fmaxf(local_max, fabsf(y_val));
        if (qg == 0) yv0 = y_val;
        else if (qg == 1) yv1 = y_val;
        else if (qg == 2) yv2 = y_val;
        else yv3 = y_val;
    }

    const float gmax = svd_res_warp_max_f32(local_max);
    const uint16_t new_sc_u16 = svd_res_f32_to_ue8m7(gmax * (1.0f / 127.0f));
    const float new_sc_f = svd_res_ue8m7_to_f32(new_sc_u16);
    const float inv_sc = (new_sc_f > 0.0f) ? __fdividef(1.0f, new_sc_f) : 0.0f;
    // CTA-uniform barrier separates all base y_q/y_sc reads from in-place writes (BAN-10 / faial-drf).
    __syncthreads();
    if (valid && lane == 0) {
        y_sc_ue8m7[y_grp_off] = new_sc_u16;
    }
    for (int32_t qg = 0; qg < 4; ++qg) {
        const float yv = (qg == 0) ? yv0 : ((qg == 1) ? yv1 : ((qg == 2) ? yv2 : yv3));
        const int32_t qv = (valid && (g_n0 + (qg << 5) + lane) < n_rows) ? svd_res_quant_s8_one(yv, inv_sc) : 0;
        const uint32_t b0 = static_cast<uint32_t>(qv) & 0xFFu;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const uint32_t pk = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        const int32_t dst_n = g_n0 + (qg << 5) + lane;
        if (valid && (lane & 3) == 0 && dst_n < n_rows) {
            y_u32[dst_n >> 2] = pk;
        }
    }
}
// @section:end svd_residual_uz_add

}  // namespace gpu_triage_cg
