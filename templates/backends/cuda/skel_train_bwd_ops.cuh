#pragma once
// Extended Pure-INT training backward kernels (zero arch-conditional preprocessor guards, zero FP16/BF16 intermediates):
//   - flash_attn_bwd: Ozaki-2 IMMA.16832.S8 causal GQA FlashAttention-2 (fwd_lse, bwd_dq, LPT bwd_dkv, 0x4B408080 pack, Q15.16->Q10.21).
//   - gdn_bwd: log-space chunked WY GDN/GDP backward (2-limb Ozaki-2 IMMA.16832, 2-way split-DV, half-warp 2-row, H_32 basis).
//   - trit5_bwd_dx: pure-register SWAR base-3 5-trit backward dX (0 SMEM LUT, 2-SHFL 4x4 transpose, 0-BC paired STS.32).
//   - lora_fused_gemm: fused IMMA.16832.S8 base + low-rank LoRA forward (0 DRAM intermediate for X@A).
//   - conv1d_bwd: causal depthwise Conv1D backward (dX + deterministic dW reduce, 0 ATOM/RED).
//   - embed_bwd: deterministic bucketed embedding backward VJP (0 ATOM/RED).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin train_bwd_oz2_swz
// 0-BC XOR swizzle for 16x8 uint32_t (16x32 int8) MMA tiles.
__device__ __forceinline__ int oz2_k32_swz(int r, int c) {
    return c ^ (r & 4);
}
// @section:end train_bwd_oz2_swz

// @section:begin train_bwd_oz2_gemm_helper
// 0-BC XOR swizzle for 16x16 int32_t accumulator tiles.
__device__ __forceinline__ int oz2_c16_swz(int r, int c) {
    return c ^ (((r >> 1) & 1) << 3) ^ ((r >> 2) & 1) ^ (((r >> 3) & 1) << 1);
}

__device__ __forceinline__ float fa_oz2_safe_inv_scale(float mx) {
    return (mx > 1.0e-30f) ? (16383.0f * fast_rcp_f32(mx)) : 0.0f;
}

__device__ __forceinline__ void oz2_mma3_issue(
    int32_t& hh0, int32_t& hh1, int32_t& hh2, int32_t& hh3,
    int32_t& hl0, int32_t& hl1, int32_t& hl2, int32_t& hl3,
    int32_t& lh0, int32_t& lh1, int32_t& lh2, int32_t& lh3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1
) {
    mma_s8_m16n8k32(hh0, hh1, hh2, hh3, ah0, ah1, ah2, ah3, bh0, bh1, hh0, hh1, hh2, hh3);
    mma_s8_m16n8k32(hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, bl0, bl1, hl0, hl1, hl2, hl3);
    mma_s8_m16n8k32(lh0, lh1, lh2, lh3, al0, al1, al2, al3, bh0, bh1, lh0, lh1, lh2, lh3);
}

// Shared 3-term Ozaki-2 IMMA.16832.S8 step + swizzled Q-space writeback (`s_c[16][16]`, 0 BC).
template <bool UseFaSwz = false>
__device__ __forceinline__ void oz2_mma_step_3term(
    int32_t& hh0, int32_t& hh1, int32_t& hh2, int32_t& hh3,
    int32_t& hl0, int32_t& hl1, int32_t& hl2, int32_t& hl3,
    int32_t& lh0, int32_t& lh1, int32_t& lh2, int32_t& lh3,
    const uint32_t s_ah[16][8], const uint32_t s_al[16][8],
    const uint32_t s_bh[16][8], const uint32_t s_bl[16][8],
    int grp, int tg, int wn
) {
    auto swz_fn = [](int r, int c) -> int {
        if constexpr (UseFaSwz) {
            return c ^ (r & 4) ^ ((r >> 3) << 1);
        }
        return oz2_k32_swz(r, c);
    };
    const int sw0 = swz_fn(grp, tg), sw1 = swz_fn(grp + 8, tg);
    const int sw2 = swz_fn(grp, tg + 4), sw3 = swz_fn(grp + 8, tg + 4);
    const int br = wn * 8 + grp;
    const int sb0 = swz_fn(br, tg), sb1 = swz_fn(br, tg + 4);
    oz2_mma3_issue(
        hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3,
        s_ah[grp][sw0], s_ah[grp + 8][sw1], s_ah[grp][sw2], s_ah[grp + 8][sw3],
        s_al[grp][sw0], s_al[grp + 8][sw1], s_al[grp][sw2], s_al[grp + 8][sw3],
        s_bh[br][sb0], s_bh[br][sb1], s_bl[br][sb0], s_bl[br][sb1]
    );
}

__device__ __forceinline__ void oz2_store_c16_q(
    int32_t s_c[16][16], int grp, int tg, int wn, float out_scale,
    int32_t hh0, int32_t hh1, int32_t hh2, int32_t hh3,
    int32_t hl0, int32_t hl1, int32_t hl2, int32_t hl3,
    int32_t lh0, int32_t lh1, int32_t lh2, int32_t lh3
) {
    const int c0 = wn * 8 + tg * 2, c1 = c0 + 1;
    const float v0 = (static_cast<float>(hh0) * 65536.0f + static_cast<float>(hl0 + lh0) * 256.0f) * out_scale;
    const float v1 = (static_cast<float>(hh1) * 65536.0f + static_cast<float>(hl1 + lh1) * 256.0f) * out_scale;
    const float v2 = (static_cast<float>(hh2) * 65536.0f + static_cast<float>(hl2 + lh2) * 256.0f) * out_scale;
    const float v3 = (static_cast<float>(hh3) * 65536.0f + static_cast<float>(hl3 + lh3) * 256.0f) * out_scale;
    s_c[grp][oz2_c16_swz(grp, c0)] = __float2int_rn(fminf(fmaxf(v0, -2147483520.0f), 2147483520.0f));
    s_c[grp][oz2_c16_swz(grp, c1)] = __float2int_rn(fminf(fmaxf(v1, -2147483520.0f), 2147483520.0f));
    s_c[grp + 8][oz2_c16_swz(grp + 8, c0)] = __float2int_rn(fminf(fmaxf(v2, -2147483520.0f), 2147483520.0f));
    s_c[grp + 8][oz2_c16_swz(grp + 8, c1)] = __float2int_rn(fminf(fmaxf(v3, -2147483520.0f), 2147483520.0f));
}

__device__ __forceinline__ void oz2_pack_row4_f32(
    const float* __restrict__ base, int ld, int rows_valid, int r_ld, int gk, int k_dim, float sc_inv,
    uint32_t& out_h, uint32_t& out_l
) {
    uint32_t ph = 0u, pl = 0u;
    if (r_ld < rows_valid && gk + 3 < k_dim) {
        const float4 fv = *reinterpret_cast<const float4*>(base + static_cast<size_t>(r_ld) * static_cast<size_t>(ld) + gk);
        int8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0, h2 = 0, l2 = 0, h3 = 0, l3 = 0;
        ozaki2_magic_split_f32(fv.x * sc_inv, h0, l0);
        ozaki2_magic_split_f32(fv.y * sc_inv, h1, l1);
        ozaki2_magic_split_f32(fv.z * sc_inv, h2, l2);
        ozaki2_magic_split_f32(fv.w * sc_inv, h3, l3);
        ph = static_cast<uint32_t>(static_cast<uint8_t>(h0))
           | (static_cast<uint32_t>(static_cast<uint8_t>(h1)) << 8u)
           | (static_cast<uint32_t>(static_cast<uint8_t>(h2)) << 16u)
           | (static_cast<uint32_t>(static_cast<uint8_t>(h3)) << 24u);
        pl = static_cast<uint32_t>(static_cast<uint8_t>(l0))
           | (static_cast<uint32_t>(static_cast<uint8_t>(l1)) << 8u)
           | (static_cast<uint32_t>(static_cast<uint8_t>(l2)) << 16u)
           | (static_cast<uint32_t>(static_cast<uint8_t>(l3)) << 24u);
    }
    out_h = ph;
    out_l = pl;
}

// Compute 3-term Ozaki-2 16x16 matrix product `C = A * B^T` over K=dim (multiple of 32) using IMMA.16832.S8.
template <int kThreads>
__device__ __forceinline__ void oz2_tile16x16_mm_imma(
    const float* __restrict__ a_base, int a_ld, int a_rows_valid,
    const float* __restrict__ b_base, int b_ld, int b_rows_valid,
    int k_dim, float sc_a_inv, float sc_b_inv, float out_scale,
    uint32_t s_ah[16][8], uint32_t s_al[16][8],
    uint32_t s_bh[16][8], uint32_t s_bl[16][8],
    int32_t s_c[16][16], int tid
) {
    const int wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3;
    const int r_ld = tid >> 3, c_ld = tid & 7, wn = wid & 1;
    int32_t hh0 = 0, hh1 = 0, hh2 = 0, hh3 = 0;
    int32_t hl0 = 0, hl1 = 0, hl2 = 0, hl3 = 0;
    int32_t lh0 = 0, lh1 = 0, lh2 = 0, lh3 = 0;
    for (int k0 = 0; k0 < k_dim; k0 += 32) {
        if (tid < 128) {
            const int gk = k0 + c_ld * 4;
            const int sw = oz2_k32_swz(r_ld, c_ld);
            uint32_t pa_h = 0u, pa_l = 0u, pb_h = 0u, pb_l = 0u;
            oz2_pack_row4_f32(a_base, a_ld, a_rows_valid, r_ld, gk, k_dim, sc_a_inv, pa_h, pa_l);
            oz2_pack_row4_f32(b_base, b_ld, b_rows_valid, r_ld, gk, k_dim, sc_b_inv, pb_h, pb_l);
            s_ah[r_ld][sw] = pa_h; s_al[r_ld][sw] = pa_l;
            s_bh[r_ld][sw] = pb_h; s_bl[r_ld][sw] = pb_l;
        }
        __syncthreads();
        if (wid < 2) {
            oz2_mma_step_3term(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3, s_ah, s_al, s_bh, s_bl, grp, tg, wn);
        }
        __syncthreads();
    }
    if (wid < 2) {
        oz2_store_c16_q(s_c, grp, tg, wn, out_scale, hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3);
    }
    __syncthreads();
}

// Compute tile-wide max-abs magnitude across up to 16 rows x dim (uniform across CTA, 1 barrier).
template <int kThreads>
__device__ __forceinline__ float oz2_tile16_maxabs(
    const float* __restrict__ base, int ld, int rows_valid, int dim, float s_red[8], int tid
) {
    const int wid = tid >> 5, lane = tid & 31;
    constexpr int n_warps = kThreads >> 5;
    uint32_t mx_u = 0u;
    for (int r = wid; r < rows_valid; r += n_warps) {
        const float* row = base + static_cast<size_t>(r) * static_cast<size_t>(ld);
        for (int c = lane; c < dim; c += 32) {
            mx_u = absmax_bits_u32(mx_u, row[c]);
        }
    }
    mx_u = warp_reduce_absmax_nan_u32(mx_u);
    if (lane == 0) {
        s_red[wid] = __uint_as_float(mx_u);
    }
    __syncthreads();
    uint32_t g_mx_u = __float_as_uint(s_red[0]);
#pragma unroll
    for (int w = 1; w < n_warps; ++w) {
        g_mx_u = max(g_mx_u, __float_as_uint(s_red[w]));
    }
    __syncthreads();
    return __uint_as_float(g_mx_u);
}
// @section:end train_bwd_oz2_gemm_helper

// @section:begin train_bwd_flash_attn
// Pure-INT Ozaki-2 IMMA.16832.S8 Causal GQA FlashAttention-2 forward(LSE) + backward(dQ, LPT dKV).
// Shared helpers keep `d = i * 8 + c_grp` coalesced (1.0x sector) and compile-time `acc_out` select keeps 0 B stack frame.
__device__ __forceinline__ int fa2_p16_swz(int r, int c) {
    return c ^ ((r & 2) >> 1) ^ (r & 12);
}

__device__ __forceinline__ int fa2_k32_swz(int r, int c) {
    return c ^ (r & 4) ^ ((r >> 3) << 1);
}

__device__ __forceinline__ uint32_t fa2_pack4_u8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16u)
         | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24u);
}

template <bool TransA, int kThreads, int kMaxD16>
__device__ __forceinline__ void fa2_oz2_accum_16xD_imma(
    const int32_t s_mat[16][16], const float* __restrict__ b_ptr, size_t b_off,
    int head_dim, int d_base, int d_use, int n_cols, int k_valid, float inv_b, float b_mx,
    float al, float acc_out[kMaxD16 * 2],
    uint32_t s_ah[16][8], uint32_t s_al[16][8],
    uint32_t s_bh[16][8], uint32_t s_bl[16][8],
    int32_t s_c[16][16], float s_red[8], int tid, int r_o, int c_grp
) {
    constexpr float kQ21Inv = 4.76837158203125e-7f;
    constexpr int n_warps = kThreads >> 5;
    const int wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3, wn = wid & 1;

    uint32_t a_mx_u = 0u;
    for (int idx = tid; idx < 256; idx += kThreads) {
        const int r = idx >> 4, c = idx & 15;
        a_mx_u = absmax_bits_u32(a_mx_u, static_cast<float>(s_mat[r][fa2_p16_swz(r, c)]) * kQ21Inv);
    }
    a_mx_u = warp_reduce_absmax_nan_u32(a_mx_u);
    if (lane == 0) { s_red[wid] = __uint_as_float(a_mx_u); }
    __syncthreads();
    uint32_t g_a_mx_u = __float_as_uint(s_red[0]);
#pragma unroll
    for (int w = 1; w < n_warps; ++w) {
        g_a_mx_u = max(g_a_mx_u, __float_as_uint(s_red[w]));
    }
    const float g_a_mx = __uint_as_float(g_a_mx_u);
    __syncthreads();
    const float inv_a = fa_oz2_safe_inv_scale(g_a_mx);

    if (tid < 128) {
        const int r_ld = tid >> 3, c_ld = tid & 7;
        uint32_t ah = 0u, al_w = 0u;
        if (c_ld < 4) {
            const int c0 = c_ld * 4;
            int8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0, h2 = 0, l2 = 0, h3 = 0, l3 = 0;
            const float v0 = (TransA ? static_cast<float>(s_mat[c0][fa2_p16_swz(c0, r_ld)]) : static_cast<float>(s_mat[r_ld][fa2_p16_swz(r_ld, c0)])) * kQ21Inv * inv_a;
            const float v1 = (TransA ? static_cast<float>(s_mat[c0 + 1][fa2_p16_swz(c0 + 1, r_ld)]) : static_cast<float>(s_mat[r_ld][fa2_p16_swz(r_ld, c0 + 1)])) * kQ21Inv * inv_a;
            const float v2 = (TransA ? static_cast<float>(s_mat[c0 + 2][fa2_p16_swz(c0 + 2, r_ld)]) : static_cast<float>(s_mat[r_ld][fa2_p16_swz(r_ld, c0 + 2)])) * kQ21Inv * inv_a;
            const float v3 = (TransA ? static_cast<float>(s_mat[c0 + 3][fa2_p16_swz(c0 + 3, r_ld)]) : static_cast<float>(s_mat[r_ld][fa2_p16_swz(r_ld, c0 + 3)])) * kQ21Inv * inv_a;
            ozaki2_magic_split_f32(v0, h0, l0);
            ozaki2_magic_split_f32(v1, h1, l1);
            ozaki2_magic_split_f32(v2, h2, l2);
            ozaki2_magic_split_f32(v3, h3, l3);
            ah = fa2_pack4_u8(h0, h1, h2, h3);
            al_w = fa2_pack4_u8(l0, l1, l2, l3);
        }
        const int sw_a = fa2_k32_swz(r_ld, c_ld);
        s_ah[r_ld][sw_a] = ah;
        s_al[r_ld][sw_a] = al_w;
    }

    const float ab_bound = fmaxf(g_a_mx * b_mx * 16.0f, 1.0e-12f);
    const float c_q_sc = fminf(2097152.0f, 1.0e9f * fast_rcp_f32(ab_bound));
    if (tid == 0) {
        s_red[0] = (inv_a > 0.0f && inv_b > 0.0f) ? (c_q_sc * fast_rcp_f32(inv_a * inv_b)) : 0.0f;
        s_red[1] = fast_rcp_f32(c_q_sc);
    }

    const int d_loc = tid & 15, c_grp4 = tid >> 4;
    const int n_d16 = (n_cols + 15) >> 4;
#pragma unroll 1
    for (int dp = 0; dp < n_d16; ++dp) {
        if (tid < 128) {
            const int db = d_base + dp * 16;
            const int gd = db + d_loc;
            uint32_t bh = 0u, bl = 0u;
            if (c_grp4 < 4 && gd < d_use) {
                const int c0 = c_grp4 * 4;
                int8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0, h2 = 0, l2 = 0, h3 = 0, l3 = 0;
                const float f0 = (c0 < k_valid) ? b_ptr[b_off + static_cast<size_t>(c0) * head_dim + gd] * inv_b : 0.0f;
                const float f1 = (c0 + 1 < k_valid) ? b_ptr[b_off + static_cast<size_t>(c0 + 1) * head_dim + gd] * inv_b : 0.0f;
                const float f2 = (c0 + 2 < k_valid) ? b_ptr[b_off + static_cast<size_t>(c0 + 2) * head_dim + gd] * inv_b : 0.0f;
                const float f3 = (c0 + 3 < k_valid) ? b_ptr[b_off + static_cast<size_t>(c0 + 3) * head_dim + gd] * inv_b : 0.0f;
                ozaki2_magic_split_f32(f0, h0, l0);
                ozaki2_magic_split_f32(f1, h1, l1);
                ozaki2_magic_split_f32(f2, h2, l2);
                ozaki2_magic_split_f32(f3, h3, l3);
                bh = fa2_pack4_u8(h0, h1, h2, h3);
                bl = fa2_pack4_u8(l0, l1, l2, l3);
            }
            const int sw_b = fa2_k32_swz(d_loc, c_grp4);
            s_bh[d_loc][sw_b] = bh;
            s_bl[d_loc][sw_b] = bl;
        }
        __syncthreads();
        if (wid < 2) {
            int32_t hh0 = 0, hh1 = 0, hh2 = 0, hh3 = 0;
            int32_t hl0 = 0, hl1 = 0, hl2 = 0, hl3 = 0;
            int32_t lh0 = 0, lh1 = 0, lh2 = 0, lh3 = 0;
            oz2_mma_step_3term<true>(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3, s_ah, s_al, s_bh, s_bl, grp, tg, wn);
            oz2_store_c16_q(s_c, grp, tg, wn, s_red[0], hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3);
        }
        __syncthreads();
        if (tid < 128) {
            const float rq = s_red[1];
            const float c0 = static_cast<float>(s_c[r_o][oz2_c16_swz(r_o, c_grp)]) * rq;
            const float c1 = static_cast<float>(s_c[r_o][oz2_c16_swz(r_o, c_grp + 8)]) * rq;
#pragma unroll
            for (int j = 0; j < kMaxD16; ++j) {
                const bool hit = (j == dp);
                acc_out[j * 2] = fmaf(acc_out[j * 2], hit ? al : 1.0f, hit ? c0 : 0.0f);
                acc_out[j * 2 + 1] = fmaf(acc_out[j * 2 + 1], hit ? al : 1.0f, hit ? c1 : 0.0f);
            }
        }
        __syncthreads();
    }
}
template <int kWarps>
__device__ __forceinline__ void fa2_compute_delta_lse(
    const float* __restrict__ do_ptr, const float* __restrict__ o_ptr, const float* __restrict__ lse_ptr,
    size_t q_off, size_t lse_off, int q_valid, int head_dim, int d_use,
    float s_delta[16], float s_lse[16], int wid, int lane
) {
    for (int r = wid; r < 16; r += kWarps) {
        float acc = 0.0f;
        if (r < q_valid) {
            for (int d = lane; d < d_use; d += 32) {
                acc = fmaf(do_ptr[q_off + static_cast<size_t>(r) * head_dim + d], o_ptr[q_off + static_cast<size_t>(r) * head_dim + d], acc);
            }
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            s_delta[r] = acc;
            s_lse[r] = (r < q_valid) ? lse_ptr[lse_off + r] : 0.0f;
        }
    }
}

__device__ __forceinline__ void fa2_store_row16(
    float* __restrict__ out, size_t off, int rows_valid, int head_dim, int d_use,
    const float acc[16], float scale, int r_o, int c_grp
) {
    if (r_o < rows_valid) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = i * 8 + c_grp;
            if (d < d_use) {
                out[off + static_cast<size_t>(r_o) * head_dim + d] = acc[i] * scale;
            }
        }
    }
}

template <bool WriteP, int kThreads>
__device__ __forceinline__ void fa2_fill_ds_tile(
    const int32_t s_s[16][16], const int32_t s_dp[16][16],
    const float s_lse[16], const float s_delta[16],
    int32_t s_p_q21[16][16], int32_t s_ds_q21[16][16],
    int q0, int k0, int q_valid, int k_valid, float sm_scale, int tid
) {
    constexpr float kQ15Inv = 1.52587890625e-5f;
    for (int idx = tid; idx < 256; idx += kThreads) {
        const int r = idx >> 4, c = idx & 15;
        int32_t pq = 0, dsq = 0;
        if (r < q_valid && c < k_valid && (k0 + c <= q0 + r)) {
            const int sw = oz2_c16_swz(r, c);
            const float pv = fast_exp_cody_waite(static_cast<float>(s_s[r][sw]) * kQ15Inv - s_lse[r]);
            const float ds = pv * (static_cast<float>(s_dp[r][sw]) * kQ15Inv - s_delta[r]) * sm_scale;
            if constexpr (WriteP) {
                pq = __float2int_rn(fminf(fmaxf(pv * 2097152.0f, 0.0f), 2097152.0f));
            }
            dsq = __float2int_rn(fminf(fmaxf(ds * 2097152.0f, -2147483520.0f), 2147483520.0f));
        }
        const int psw = fa2_p16_swz(r, c);
        if constexpr (WriteP) { s_p_q21[r][psw] = pq; }
        s_ds_q21[r][psw] = dsq;
    }
}

template <typename Policy, bool IsBwdDq>
__device__ __forceinline__ void train_fa2_q_pass_impl(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr, const float* __restrict__ v_ptr,
    const float* __restrict__ o_in, const float* __restrict__ do_ptr, const float* __restrict__ lse_in,
    float* __restrict__ out_ptr, float* __restrict__ lse_out,
    int batch, int n_q_heads, int n_kv_heads, int seq_len, int head_dim, float sm_scale
) {
    constexpr int kTile = 16;
    constexpr int kWarps = Policy::kThreads >> 5;
    constexpr float kQ15Scale = 65536.0f, kQ15Inv = 1.52587890625e-5f;
    __shared__ uint32_t s_ah[16][8], s_al[16][8], s_bh[16][8], s_bl[16][8];
    __shared__ int32_t s_s[16][16], s_dp[16][16], s_p_q21[16][16];
    __shared__ float s_red[8], s_m[16], s_l[16], s_alpha[16];

    const int q_tile = static_cast<int>(blockIdx.x), bh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int b = div_pos_i32(bh, max(1, n_q_heads));
    const int hq = bh - b * n_q_heads;
    const int gqa_q = max(1, div_pos_i32(n_q_heads, max(1, n_kv_heads)));
    const int hkv = div_pos_i32(hq, gqa_q);
    if (head_dim <= 0 || head_dim > 128) {
        if (b < batch) {
            const float qnan = __int_as_float(0x7FC00000u);
            const int q0_f = q_tile * kTile, qv_f = max(0, min(kTile, seq_len - q0_f));
            if (head_dim > 0) {
                const size_t q_off_f = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len) * head_dim + static_cast<size_t>(q0_f) * head_dim;
                const int n_el_f = qv_f * head_dim;
                for (int idx = tid; idx < n_el_f; idx += Policy::kThreads) {
                    out_ptr[q_off_f + static_cast<size_t>(idx)] = qnan;
                }
            }
            if constexpr (!IsBwdDq) {
                const size_t lse_off_f = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len) + q0_f;
                for (int r = tid; r < qv_f; r += Policy::kThreads) {
                    lse_out[lse_off_f + static_cast<size_t>(r)] = qnan;
                }
            }
        }
        return;
    }
    const int q0 = q_tile * kTile, q_valid = max(0, min(kTile, seq_len - q0)), d_use = head_dim;
    const size_t q_off = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len) * head_dim + static_cast<size_t>(q0) * head_dim;
    const size_t kv_base = (static_cast<size_t>(b) * n_kv_heads + hkv) * static_cast<size_t>(seq_len) * head_dim;
    const size_t lse_off = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len) + q0;
    const int r_o = (tid < 128) ? (tid >> 3) : 0, c_grp = tid & 7;

    if constexpr (IsBwdDq) {
        fa2_compute_delta_lse<kWarps>(do_ptr, o_in, lse_in, q_off, lse_off, q_valid, head_dim, d_use, s_alpha, s_l, wid, lane);
    } else {
        if (tid < 16) { s_m[tid] = -1.0e30f; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }
    }
    const float inv_q = fa_oz2_safe_inv_scale(oz2_tile16_maxabs<Policy::kThreads>(q_ptr + q_off, head_dim, q_valid, d_use, s_red, tid));
    const float inv_do = IsBwdDq ? fa_oz2_safe_inv_scale(oz2_tile16_maxabs<Policy::kThreads>(do_ptr + q_off, head_dim, q_valid, d_use, s_red, tid)) : 0.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i] = 0.0f; }
    if constexpr (!IsBwdDq) { __syncthreads(); }

    const int n_kv_tiles = (min(seq_len, q0 + kTile) + kTile - 1) / kTile;
    for (int kt = 0; kt < n_kv_tiles; ++kt) {
        const int k0 = kt * kTile, k_valid = max(0, min(kTile, seq_len - k0));
        const size_t k_off = kv_base + static_cast<size_t>(k0) * head_dim;
        const float k_mx = oz2_tile16_maxabs<Policy::kThreads>(k_ptr + k_off, head_dim, k_valid, d_use, s_red, tid);
        const float inv_k = fa_oz2_safe_inv_scale(k_mx);
        const float s_out_sc = (inv_q > 0.0f && inv_k > 0.0f) ? (sm_scale * kQ15Scale * fast_rcp_f32(inv_q * inv_k)) : 0.0f;
        oz2_tile16x16_mm_imma<Policy::kThreads>(q_ptr + q_off, head_dim, q_valid, k_ptr + k_off, head_dim, k_valid, d_use, inv_q, inv_k, s_out_sc, s_ah, s_al, s_bh, s_bl, s_s, tid);
        if constexpr (IsBwdDq) {
            const float inv_v = fa_oz2_safe_inv_scale(oz2_tile16_maxabs<Policy::kThreads>(v_ptr + k_off, head_dim, k_valid, d_use, s_red, tid));
            const float dp_sc = (inv_do > 0.0f && inv_v > 0.0f) ? (kQ15Scale * fast_rcp_f32(inv_do * inv_v)) : 0.0f;
            oz2_tile16x16_mm_imma<Policy::kThreads>(do_ptr + q_off, head_dim, q_valid, v_ptr + k_off, head_dim, k_valid, d_use, inv_do, inv_v, dp_sc, s_ah, s_al, s_bh, s_bl, s_dp, tid);
            fa2_fill_ds_tile<false, Policy::kThreads>(s_s, s_dp, s_l, s_alpha, s_p_q21, s_p_q21, q0, k0, q_valid, k_valid, sm_scale, tid);
            __syncthreads();
            fa2_oz2_accum_16xD_imma<false, Policy::kThreads, 8>(
                s_p_q21, k_ptr, k_off, head_dim, 0, d_use, d_use, k_valid, inv_k, k_mx,
                1.0f, acc, s_ah, s_al, s_bh, s_bl, s_dp, s_red, tid, r_o, c_grp
            );
        } else {
            const float v_mx = oz2_tile16_maxabs<Policy::kThreads>(v_ptr + k_off, head_dim, k_valid, d_use, s_red, tid);
            const float inv_v = fa_oz2_safe_inv_scale(v_mx);
            for (int r = wid; r < 16; r += kWarps) {
                const int c = lane & 15;
                const bool causal_ok = (r < q_valid) && (lane < 16) && (c < k_valid) && (k0 + c <= q0 + r);
                const float sv = causal_ok ? (static_cast<float>(s_s[r][oz2_c16_swz(r, c)]) * kQ15Inv) : -1.0e30f;
                float row_mx = sv;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) { row_mx = fmaxf(row_mx, __shfl_xor_sync(0xFFFFFFFFu, row_mx, off)); }
                const float m_old = __shfl_sync(0xFFFFFFFFu, (lane == 0) ? s_m[r] : 0.0f, 0);
                const float m_new = fmaxf(m_old, row_mx);
                const float alpha = (m_old > -1.0e29f) ? fast_exp_cody_waite(m_old - m_new) : 0.0f;
                const float pv = causal_ok ? fast_exp_cody_waite(sv - m_new) : 0.0f;
                float row_sum = (lane < 16) ? pv : 0.0f;
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) { row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, off); }
                if (lane < 16) { s_p_q21[r][fa2_p16_swz(r, c)] = __float2int_rn(fminf(fmaxf(pv * 2097152.0f, 0.0f), 2097152.0f)); }
                if (lane == 0) { s_m[r] = m_new; s_l[r] = s_l[r] * alpha + row_sum; s_alpha[r] = alpha; }
            }
            __syncthreads();
            fa2_oz2_accum_16xD_imma<false, Policy::kThreads, 8>(
                s_p_q21, v_ptr, k_off, head_dim, 0, d_use, d_use, k_valid, inv_v, v_mx,
                s_alpha[r_o], acc, s_ah, s_al, s_bh, s_bl, s_dp, s_red, tid, r_o, c_grp
            );
        }
        __syncthreads();
    }
    if (b < batch && tid < 128) {
        if constexpr (IsBwdDq) {
            fa2_store_row16(out_ptr, q_off, q_valid, head_dim, d_use, acc, 1.0f, r_o, c_grp);
        } else {
            const float l_v = s_l[r_o];
            const float inv_l = (l_v > 0.0f) ? fast_rcp_f32(l_v) : 0.0f;
            fa2_store_row16(out_ptr, q_off, q_valid, head_dim, d_use, acc, inv_l, r_o, c_grp);
            if (r_o < q_valid && c_grp == 0) {
                lse_out[lse_off + r_o] = s_m[r_o] + __log2f(fmaxf(l_v, 1.0e-30f)) * 0.6931471805599453f;
            }
        }
    }
}

template <typename Policy>
__device__ __forceinline__ void train_fa2_fwd_lse_impl(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr, const float* __restrict__ v_ptr,
    // FP32_BOUNDARY(reason=training_state, proof=Causal GQA FlashAttn-2 forward output O [B, Hq, S, D] saved for backward)
    float* __restrict__ o_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-query log-sum-exp LSE [B, Hq, S] for FlashAttn-2 backward)
    float* __restrict__ lse_ptr,
    int batch, int n_q_heads, int n_kv_heads, int seq_len, int head_dim, float sm_scale
) {
    train_fa2_q_pass_impl<Policy, false>(q_ptr, k_ptr, v_ptr, nullptr, nullptr, nullptr, o_ptr, lse_ptr, batch, n_q_heads, n_kv_heads, seq_len, head_dim, sm_scale);
}

template <typename Policy>
__device__ __forceinline__ void train_fa2_bwd_dq_impl(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr, const float* __restrict__ v_ptr,
    const float* __restrict__ o_ptr, const float* __restrict__ do_ptr, const float* __restrict__ lse_ptr,
    // FP32_BOUNDARY(reason=training_state, proof=FlashAttn-2 backward gradient dQ [B, Hq, S, D] in FP32; 0 ATOM/RED)
    float* __restrict__ dq_ptr,
    int batch, int n_q_heads, int n_kv_heads, int seq_len, int head_dim, float sm_scale
) {
    train_fa2_q_pass_impl<Policy, true>(q_ptr, k_ptr, v_ptr, o_ptr, do_ptr, lse_ptr, dq_ptr, nullptr, batch, n_q_heads, n_kv_heads, seq_len, head_dim, sm_scale);
}

// Unified 0-BC swizzle on 8x uint4 (32x uint32) rows for row writes, ldmatrix_x4, and ldmatrix_x4_trans.
__device__ __forceinline__ int fa2_swz8_u4(int r, int c16) {
    return c16 ^ (r & 7) ^ ((r >> 2) & 2);
}

__device__ __forceinline__ int fa2_swz32_w(int r, int cw) {
    return (fa2_swz8_u4(r, cw >> 2) << 2) | (cw & 3);
}

// 0-BC swizzle on 16/32 x 2 uint4 (8 uint32) rows for P^T and dS^T.
__device__ __forceinline__ int fa2_swz_kq2_u4(int r, int c16) {
    return c16 ^ ((r >> 2) & 1);
}

__device__ __forceinline__ int fa2_swz_kq8_w(int r, int cw) {
    return (fa2_swz_kq2_u4(r, cw >> 2) << 2) | (cw & 3);
}

__device__ __forceinline__ float fa2_hw_exp(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * __int_as_float(0x3FB8AA3B)));
    return r;
}

__device__ __forceinline__ void fa2_oz2_split4_prmt(
    float f0, float f1, float f2, float f3, float inv_sc, uint32_t& out_h, uint32_t& out_l
) {
    // Caller guarantees |f_i * inv_sc| <= 16383.0f (< 32639.0f) via inv_sc = 16383 / max_abs.
    const float kMagic = __int_as_float(0x4B408080);
    const uint32_t u0 = static_cast<uint32_t>(__float_as_int(fmaf(f0, inv_sc, kMagic)));
    const uint32_t u1 = static_cast<uint32_t>(__float_as_int(fmaf(f1, inv_sc, kMagic)));
    const uint32_t u2 = static_cast<uint32_t>(__float_as_int(fmaf(f2, inv_sc, kMagic)));
    const uint32_t u3 = static_cast<uint32_t>(__float_as_int(fmaf(f3, inv_sc, kMagic)));
    const uint32_t p01 = __byte_perm(u0, u1, 0x5410u);
    const uint32_t p23 = __byte_perm(u2, u3, 0x5410u);
    out_l = __byte_perm(p01, p23, 0x6420u) ^ 0x80808080u;
    out_h = __byte_perm(p01, p23, 0x7531u) ^ 0x80808080u;
}

__device__ __forceinline__ void fa2_pack4_hl_words(
    float v, float inv_sc, uint32_t& out_h, uint32_t& out_l, int sub
) {
    const float kMagic = __int_as_float(0x4B408080);
    const uint32_t u = static_cast<uint32_t>(__float_as_int(fmaf(v, inv_sc, kMagic)));
    const uint32_t hl = ((u & 0xFFu) << 16u) | ((u >> 8u) & 0xFFu);
    const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, hl, 4);
    const uint32_t pair = (sub & 1)
        ? ((p1 & 0x00FF00FFu) | ((hl & 0x00FF00FFu) << 8u))
        : ((hl & 0x00FF00FFu) | ((p1 & 0x00FF00FFu) << 8u));
    const uint32_t p2 = __shfl_xor_sync(0xFFFFFFFFu, pair, 8);
    out_h = ((pair & 0x0000FFFFu) | ((p2 & 0x0000FFFFu) << 16u)) ^ 0x80808080u;
    out_l = ((pair >> 16u) | (p2 & 0xFFFF0000u)) ^ 0x80808080u;
}

template <int kWarps>
__device__ __forceinline__ void fa2_reduce_pair_maxabs(
    uint32_t a_u, uint32_t b_u, float s_red[16], int wid, int lane, float& a_mx, float& b_mx
) {
    a_u = warp_reduce_absmax_nan_u32(a_u);
    b_u = warp_reduce_absmax_nan_u32(b_u);
    if (lane == 0) {
        s_red[wid] = __uint_as_float(a_u);
        s_red[kWarps + wid] = __uint_as_float(b_u);
    }
    __syncthreads();
    uint32_t am = __float_as_uint(s_red[0]);
    uint32_t bm = __float_as_uint(s_red[kWarps]);
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        am = max(am, __float_as_uint(s_red[w]));
        bm = max(bm, __float_as_uint(s_red[kWarps + w]));
    }
    a_mx = __uint_as_float(am);
    b_mx = __uint_as_float(bm);
}

template <int kRows, int kThreads>
__device__ __forceinline__ void fa2_stage_oz2_rows(
    const float* __restrict__ base, int ld, int rows_valid, int d_use, float inv_sc,
    uint32_t s_h[][32], uint32_t s_l[][32], int tid
) {
    const int n_d4 = (d_use + 3) >> 2;
    const bool f4_ok = ((d_use & 3) == 0) && ((ld & 3) == 0) && ((reinterpret_cast<uintptr_t>(base) & 15u) == 0u);
#pragma unroll 1
    for (int idx = tid; idx < kRows * 32; idx += kThreads) {
        const int r = idx >> 5, cw = idx & 31;
        uint32_t ph = 0u, pl = 0u;
        if (r < rows_valid && cw < n_d4) {
            const int d0 = cw * 4;
            if (f4_ok) {
                const float4 v = *reinterpret_cast<const float4*>(base + static_cast<size_t>(r) * static_cast<size_t>(ld) + d0);
                fa2_oz2_split4_prmt(v.x, v.y, v.z, v.w, inv_sc, ph, pl);
            } else {
                const float* row = base + static_cast<size_t>(r) * static_cast<size_t>(ld) + d0;
                const float f0 = (d0 < d_use) ? row[0] : 0.0f;
                const float f1 = (d0 + 1 < d_use) ? row[1] : 0.0f;
                const float f2 = (d0 + 2 < d_use) ? row[2] : 0.0f;
                const float f3 = (d0 + 3 < d_use) ? row[3] : 0.0f;
                fa2_oz2_split4_prmt(f0, f1, f2, f3, inv_sc, ph, pl);
            }
        }
        const int sw = fa2_swz32_w(r, cw);
        s_h[r][sw] = ph;
        s_l[r][sw] = pl;
    }
}

__device__ __forceinline__ void fa2_oz2_mma2acc_issue(
    int32_t& hh0, int32_t& hh1, int32_t& hh2, int32_t& hh3,
    int32_t& hl0, int32_t& hl1, int32_t& hl2, int32_t& hl3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1
) {
    mma_s8_m16n8k32(hh0, hh1, hh2, hh3, ah0, ah1, ah2, ah3, bh0, bh1, hh0, hh1, hh2, hh3);
    mma_s8_m16n8k32(hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, bl0, bl1, hl0, hl1, hl2, hl3);
    mma_s8_m16n8k32(hl0, hl1, hl2, hl3, al0, al1, al2, al3, bh0, bh1, hl0, hl1, hl2, hl3);
}

template <int kTileK>
__device__ __forceinline__ void fa2_oz2_load_q_dot_k(
    const uint4 s_ah[32][8], const uint4 s_al[32][8],
    const uint4 s_bh[kTileK][8], const uint4 s_bl[kTileK][8],
    int a_row0, int b_row0, int d_use, int lane,
    int32_t& hh0, int32_t& hh1, int32_t& hh2, int32_t& hh3,
    int32_t& hl0, int32_t& hl1, int32_t& hl2, int32_t& hl3
) {
    constexpr int32_t kF23 = 0x4B400000;
    hh0 = hh1 = hh2 = hh3 = kF23;
    hl0 = hl1 = hl2 = hl3 = kF23;
    const int mat = lane >> 3, lr = lane & 7;
    const int a_r = a_row0 + ((mat & 1) << 3) + lr;
    const int a_c_off = mat >> 1;
    const int b_r = b_row0 + lr;
    const int b_c_off = mat;
    const int n_d32 = (d_use + 31) >> 5;
#pragma unroll 1
    for (int kd = 0; kd < n_d32; kd += 2) {
        const int c16_base = kd * 2;
        uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
        ldmatrix_x4(bh0, bh1, bh2, bh3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_bh[b_r][fa2_swz8_u4(b_r, (c16_base + b_c_off) & 7)])));
        ldmatrix_x4(bl0, bl1, bl2, bl3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_bl[b_r][fa2_swz8_u4(b_r, (c16_base + b_c_off) & 7)])));
        {
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            ldmatrix_x4(ah0, ah1, ah2, ah3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_ah[a_r][fa2_swz8_u4(a_r, c16_base + a_c_off)])));
            ldmatrix_x4(al0, al1, al2, al3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_al[a_r][fa2_swz8_u4(a_r, c16_base + a_c_off)])));
            fa2_oz2_mma2acc_issue(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bl0, bl1);
        }
        if (kd + 1 < n_d32) {
            uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
            ldmatrix_x4(ah0, ah1, ah2, ah3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_ah[a_r][fa2_swz8_u4(a_r, c16_base + 2 + a_c_off)])));
            ldmatrix_x4(al0, al1, al2, al3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_al[a_r][fa2_swz8_u4(a_r, c16_base + 2 + a_c_off)])));
            fa2_oz2_mma2acc_issue(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh2, bh3, bl2, bl3);
        }
    }
}

__device__ __forceinline__ void fa2_oz2_bias_accum4(
    int32_t hh0, int32_t hh1, int32_t hh2, int32_t hh3,
    int32_t hl0, int32_t hl1, int32_t hl2, int32_t hl3,
    float sc_hi, float sc_lo, float sc_b, float out_acc[4]
) {
    out_acc[0] += fmaf(__int_as_float(hh0), sc_hi, fmaf(__int_as_float(hl0), sc_lo, sc_b));
    out_acc[1] += fmaf(__int_as_float(hh1), sc_hi, fmaf(__int_as_float(hl1), sc_lo, sc_b));
    out_acc[2] += fmaf(__int_as_float(hh2), sc_hi, fmaf(__int_as_float(hl2), sc_lo, sc_b));
    out_acc[3] += fmaf(__int_as_float(hh3), sc_hi, fmaf(__int_as_float(hl3), sc_lo, sc_b));
}

template <int kTileK>
__device__ __forceinline__ void fa2_oz2_dkv_d_tile(
    const uint4 s_ah[kTileK][2], const uint4 s_al[kTileK][2],
    const uint4 s_bh[32][8], const uint4 s_bl[32][8],
    int k_row0, int d_warp, float scale, float acc[4][4], int lane
) {
    constexpr int32_t kF23 = 0x4B400000;
    const int mat = lane >> 3, lr = lane & 7;
    const int a_r = k_row0 + ((mat & 1) << 3) + lr;
    const int a_c = mat >> 1;
    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
    ldmatrix_x4(ah0, ah1, ah2, ah3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_ah[a_r][fa2_swz_kq2_u4(a_r, a_c)])));
    ldmatrix_x4(al0, al1, al2, al3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_al[a_r][fa2_swz_kq2_u4(a_r, a_c)])));
    const int q_row = ((mat >> 1) << 4) + ((lr >> 1) << 2) + ((mat & 1) << 1) + (lr & 1);
    const float sc_hi = 65536.0f * scale;
    const float sc_lo = 256.0f * scale;
    const float sc_b = -12582912.0f * (sc_hi + sc_lo);
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int dp = d_warp * 2 + pair;
        const int sw_b = fa2_swz8_u4(q_row, dp);
        uint32_t hr0, hr1, hr2, hr3, lr0, lr1, lr2, lr3;
        ldmatrix_x4_trans(hr0, hr1, hr2, hr3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_bh[q_row][sw_b])));
        ldmatrix_x4_trans(lr0, lr1, lr2, lr3, static_cast<uint32_t>(__cvta_generic_to_shared(&s_bl[q_row][sw_b])));
        const uint32_t bh0_ev = __byte_perm(hr0, hr1, 0x6420u), bh1_ev = __byte_perm(hr2, hr3, 0x6420u);
        const uint32_t bl0_ev = __byte_perm(lr0, lr1, 0x6420u), bl1_ev = __byte_perm(lr2, lr3, 0x6420u);
        const uint32_t bh0_od = __byte_perm(hr0, hr1, 0x7531u), bh1_od = __byte_perm(hr2, hr3, 0x7531u);
        const uint32_t bl0_od = __byte_perm(lr0, lr1, 0x7531u), bl1_od = __byte_perm(lr2, lr3, 0x7531u);
        {
            int32_t hh0 = kF23, hh1 = kF23, hh2 = kF23, hh3 = kF23;
            int32_t hl0 = kF23, hl1 = kF23, hl2 = kF23, hl3 = kF23;
            fa2_oz2_mma2acc_issue(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0_ev, bh1_ev, bl0_ev, bl1_ev);
            fa2_oz2_bias_accum4(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, sc_hi, sc_lo, sc_b, acc[pair * 2]);
        }
        {
            int32_t hh0 = kF23, hh1 = kF23, hh2 = kF23, hh3 = kF23;
            int32_t hl0 = kF23, hl1 = kF23, hl2 = kF23, hl3 = kF23;
            fa2_oz2_mma2acc_issue(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0_od, bh1_od, bl0_od, bl1_od);
            fa2_oz2_bias_accum4(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, sc_hi, sc_lo, sc_b, acc[pair * 2 + 1]);
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void fa2_store_dkv_16xd(
    float* __restrict__ out, size_t off, int k_row0, int k_valid, int head_dim, int d_use,
    const float acc[4][4], int d_warp, int grp, int tg
) {
    const int kr0 = k_row0 + grp;
    const int kr1 = kr0 + 8;
    const bool f4_ok = ((d_use & 3) == 0) && ((head_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (f4_ok) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int d = d_warp * 32 + pair * 16 + tg * 4;
            if (d < d_use) {
                if (kr0 < k_valid) *reinterpret_cast<float4*>(out + off + static_cast<size_t>(kr0) * head_dim + d) = make_float4(acc[pair * 2][0], acc[pair * 2 + 1][0], acc[pair * 2][1], acc[pair * 2 + 1][1]);
                if (kr1 < k_valid) *reinterpret_cast<float4*>(out + off + static_cast<size_t>(kr1) * head_dim + d) = make_float4(acc[pair * 2][2], acc[pair * 2 + 1][2], acc[pair * 2][3], acc[pair * 2 + 1][3]);
            }
        }
        return;
    }
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int d = d_warp * 32 + pair * 16 + tg * 4;
        if (d < d_use) {
            if (kr0 < k_valid) {
                float* p0 = out + off + static_cast<size_t>(kr0) * head_dim + d;
                p0[0] = acc[pair * 2][0];
                if (d + 1 < d_use) p0[1] = acc[pair * 2 + 1][0];
                if (d + 2 < d_use) p0[2] = acc[pair * 2][1];
                if (d + 3 < d_use) p0[3] = acc[pair * 2 + 1][1];
            }
            if (kr1 < k_valid) {
                float* p1 = out + off + static_cast<size_t>(kr1) * head_dim + d;
                p1[0] = acc[pair * 2][2];
                if (d + 1 < d_use) p1[1] = acc[pair * 2 + 1][2];
                if (d + 2 < d_use) p1[2] = acc[pair * 2][3];
                if (d + 3 < d_use) p1[3] = acc[pair * 2 + 1][3];
            }
        }
    }
}

template <int kThreads, int kWarps>
__device__ __forceinline__ void fa2_step12_stream(
    const float* __restrict__ q_ptr, const float* __restrict__ do_ptr, const float* __restrict__ o_ptr,
    const float* __restrict__ lse_ptr, size_t q_off, size_t lse_base, int q0, int q_valid,
    int head_dim, int d_use, bool q_f4_ok,
    uint32_t s_qh[32][32], uint32_t s_ql[32][32], uint32_t s_doh[32][32], uint32_t s_dol[32][32],
    float s_red[16], float s_delta[32], float s_lse[32], int tid, int wid, int lane,
    float& q_mx, float& do_mx
) {
    uint32_t q_mx_u = 0u, do_mx_u = 0u;
#pragma unroll 1
    for (int r = wid; r < 32; r += kWarps) {
        float d_acc = 0.0f;
        if (r < q_valid) {
            const size_t r_off = q_off + static_cast<size_t>(r) * head_dim;
            if (q_f4_ok) {
                const int n_d4 = d_use >> 2;
                const float4* qp4 = reinterpret_cast<const float4*>(q_ptr + r_off);
                const float4* dop4 = reinterpret_cast<const float4*>(do_ptr + r_off);
                const float4* op4 = reinterpret_cast<const float4*>(o_ptr + r_off);
                for (int dc = lane; dc < n_d4; dc += 32) {
                    const float4 qv = qp4[dc];
                    const float4 dv = dop4[dc];
                    const float4 ov = op4[dc];
                    q_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(q_mx_u, qv.x), qv.y), qv.z), qv.w);
                    do_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(do_mx_u, dv.x), dv.y), dv.z), dv.w);
                    d_acc = fmaf(dv.x, ov.x, fmaf(dv.y, ov.y, fmaf(dv.z, ov.z, fmaf(dv.w, ov.w, d_acc))));
                }
            } else {
                for (int d = lane; d < d_use; d += 32) {
                    const float qv = q_ptr[r_off + d];
                    const float dv = do_ptr[r_off + d];
                    q_mx_u = absmax_bits_u32(q_mx_u, qv);
                    do_mx_u = absmax_bits_u32(do_mx_u, dv);
                    d_acc = fmaf(dv, o_ptr[r_off + d], d_acc);
                }
            }
        }
        d_acc = warp_sum_f32(d_acc);
        if (lane == 0) {
            s_delta[r] = d_acc;
            s_lse[r] = (r < q_valid) ? lse_ptr[lse_base + q0 + r] : 0.0f;
        }
    }
    fa2_reduce_pair_maxabs<kWarps>(q_mx_u, do_mx_u, s_red, wid, lane, q_mx, do_mx);
    const float inv_q_s = fa_oz2_safe_inv_scale(q_mx);
    const float inv_do_s = fa_oz2_safe_inv_scale(do_mx);
    fa2_stage_oz2_rows<32, kThreads>(q_ptr + q_off, head_dim, q_valid, d_use, inv_q_s, s_qh, s_ql, tid);
    fa2_stage_oz2_rows<32, kThreads>(do_ptr + q_off, head_dim, q_valid, d_use, inv_do_s, s_doh, s_dol, tid);
    __syncthreads();  // #2
}

template <typename Policy>
__device__ __forceinline__ void train_fa2_bwd_dkv_lpt_impl(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr, const float* __restrict__ v_ptr,
    const float* __restrict__ o_ptr, const float* __restrict__ do_ptr, const float* __restrict__ lse_ptr,
    // FP32_BOUNDARY(reason=training_state, proof=FlashAttn-2 backward gradient dK [B, Hkv, S, D]; LPT cross-head, 0 ATOM/RED)
    float* __restrict__ dk_ptr,
    // FP32_BOUNDARY(reason=training_state, proof=FlashAttn-2 backward gradient dV [B, Hkv, S, D]; LPT cross-head, 0 ATOM/RED)
    float* __restrict__ dv_ptr,
    int batch, int n_q_heads, int n_kv_heads, int seq_len, int head_dim, float sm_scale
) {
    // Parameterized Ozaki-2 2-acc IMMA.16832.S8 FlashAttn-2 backward dKV:
    //   256t -> kTileK=32 x kTileQ=32 (2x Q/dO reuse, 33.3% occ @ 128r, 0 B STACK)
    //   128t -> kTileK=16 x kTileQ=32 (fallback for high-reg rungs)
    // Uses LDSM.x4 for Q/K/dO/V/P/dS, LDSM.MT88.4+PRMT for dK/dV, 0-BC swizzle, 0-I2FP bias, STG.128.
    constexpr int kWarps = Policy::kThreads >> 5;
    constexpr int kTileK = (Policy::kThreads == 256) ? 32 : 16;
    constexpr int kTileQ = 32;
    constexpr int kStepQ = 32 / kWarps;
    constexpr int kQHalfShift = (Policy::kThreads == 256) ? 2 : 1;
    constexpr int kKSubMask = (Policy::kThreads == 256) ? 3 : 1;
    constexpr float kInv16383Sq = 3.7257451e-9f;
    __shared__ uint4 s_kh_u4[kTileK][8], s_kl_u4[kTileK][8], s_vh_u4[kTileK][8], s_vl_u4[kTileK][8];
    __shared__ uint4 s_qh_u4[32][8], s_ql_u4[32][8], s_doh_u4[32][8], s_dol_u4[32][8];
    __shared__ uint4 s_dsh_u4[kTileK][2], s_dsl_u4[kTileK][2], s_ph_u4[kTileK][2], s_pl_u4[kTileK][2];
    __shared__ float s_red[16], s_delta[32], s_lse[32], s_kv_sc[2];
    __shared__ int s_meta[4];

    uint32_t (*s_kh)[32] = reinterpret_cast<uint32_t (*)[32]>(s_kh_u4);
    uint32_t (*s_kl)[32] = reinterpret_cast<uint32_t (*)[32]>(s_kl_u4);
    uint32_t (*s_vh)[32] = reinterpret_cast<uint32_t (*)[32]>(s_vh_u4);
    uint32_t (*s_vl)[32] = reinterpret_cast<uint32_t (*)[32]>(s_vl_u4);
    uint32_t (*s_qh)[32] = reinterpret_cast<uint32_t (*)[32]>(s_qh_u4);
    uint32_t (*s_ql)[32] = reinterpret_cast<uint32_t (*)[32]>(s_ql_u4);
    uint32_t (*s_doh)[32] = reinterpret_cast<uint32_t (*)[32]>(s_doh_u4);
    uint32_t (*s_dol)[32] = reinterpret_cast<uint32_t (*)[32]>(s_dol_u4);
    uint32_t (*s_dsh)[8] = reinterpret_cast<uint32_t (*)[8]>(s_dsh_u4);
    uint32_t (*s_dsl)[8] = reinterpret_cast<uint32_t (*)[8]>(s_dsl_u4);
    uint32_t (*s_ph)[8] = reinterpret_cast<uint32_t (*)[8]>(s_ph_u4);
    uint32_t (*s_pl)[8] = reinterpret_cast<uint32_t (*)[8]>(s_pl_u4);

    const int n_ktiles = (seq_len + kTileK - 1) / kTileK;
    const int n_qtiles = (seq_len + kTileQ - 1) / kTileQ;
    const int kv_tile = max(0, (n_ktiles - 1) - static_cast<int>(blockIdx.x));
    const int bhkv = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int b = div_pos_i32(bhkv, max(1, n_kv_heads));
    const int hkv = bhkv - b * n_kv_heads;
    const int gqa = max(1, div_pos_i32(n_q_heads, max(1, n_kv_heads)));
    if (head_dim <= 0 || head_dim > 128) {
        if (b < batch && head_dim > 0) {
            const float qnan = __int_as_float(0x7FC00000u);
            const int k0_f = kv_tile * kTileK, kv_f = max(0, min(kTileK, seq_len - k0_f));
            const size_t kv_off_f = (static_cast<size_t>(b) * n_kv_heads + hkv) * static_cast<size_t>(seq_len) * head_dim + static_cast<size_t>(k0_f) * head_dim;
            const int n_el_f = kv_f * head_dim;
            for (int idx = tid; idx < n_el_f; idx += Policy::kThreads) {
                dk_ptr[kv_off_f + static_cast<size_t>(idx)] = qnan;
                dv_ptr[kv_off_f + static_cast<size_t>(idx)] = qnan;
            }
        }
        return;
    }
    const int k0 = kv_tile * kTileK, k_valid = max(0, min(kTileK, seq_len - k0)), d_use = head_dim;
    {
        const size_t kv_off = (static_cast<size_t>(b) * n_kv_heads + hkv) * static_cast<size_t>(seq_len) * head_dim + static_cast<size_t>(k0) * head_dim;
        // Prologue: load K and V max-abs + pack K, V into 0-BC swizzled Ozaki-2 SMEM ONCE.
        uint32_t k_mx_u = 0u, v_mx_u = 0u;
        const bool kv_f4_ok = ((d_use & 3) == 0) && ((reinterpret_cast<uintptr_t>(k_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(v_ptr) & 15u) == 0u);
        if (kv_f4_ok) {
            const int n_kv4 = (k_valid * d_use) >> 2;
            const float4* kp4 = reinterpret_cast<const float4*>(k_ptr + kv_off);
            const float4* vp4 = reinterpret_cast<const float4*>(v_ptr + kv_off);
            for (int idx = tid; idx < n_kv4; idx += Policy::kThreads) {
                const float4 kv = kp4[idx];
                const float4 vv = vp4[idx];
                k_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(k_mx_u, kv.x), kv.y), kv.z), kv.w);
                v_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(v_mx_u, vv.x), vv.y), vv.z), vv.w);
            }
        } else {
            const int n_kv = k_valid * d_use;
            for (int idx = tid; idx < n_kv; idx += Policy::kThreads) {
                k_mx_u = absmax_bits_u32(k_mx_u, k_ptr[kv_off + static_cast<size_t>(idx)]);
                v_mx_u = absmax_bits_u32(v_mx_u, v_ptr[kv_off + static_cast<size_t>(idx)]);
            }
        }
        float k_mx = 0.0f, v_mx = 0.0f;
        fa2_reduce_pair_maxabs<kWarps>(k_mx_u, v_mx_u, s_red, wid, lane, k_mx, v_mx);
        if (tid == 0) {
            s_kv_sc[0] = k_mx;
            s_kv_sc[1] = v_mx;
            s_meta[0] = hkv * gqa;
            s_meta[1] = (Policy::kThreads == 256) ? kv_tile : (kv_tile >> 1);
            s_meta[2] = k0;
            s_meta[3] = k_valid;
        }
        fa2_stage_oz2_rows<kTileK, Policy::kThreads>(k_ptr + kv_off, head_dim, k_valid, d_use, fa_oz2_safe_inv_scale(k_mx), s_kh, s_kl, tid);
        fa2_stage_oz2_rows<kTileK, Policy::kThreads>(v_ptr + kv_off, head_dim, k_valid, d_use, fa_oz2_safe_inv_scale(v_mx), s_vh, s_vl, tid);
        __syncthreads();
    }

    float dk_acc[4][4];
    float dv_acc[4][4];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        dk_acc[wn][0] = dk_acc[wn][1] = dk_acc[wn][2] = dk_acc[wn][3] = 0.0f;
        dv_acc[wn][0] = dv_acc[wn][1] = dv_acc[wn][2] = dv_acc[wn][3] = 0.0f;
    }

    const int kv_stride = max(1, n_kv_heads);
    const bool q_f4_ok = ((d_use & 3) == 0) && ((reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(do_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(o_ptr) & 15u) == 0u);

    for (int g_step = 0; g_step < n_q_heads; g_step += kv_stride) {
        const int hq = s_meta[0] + div_pos_i32(g_step, kv_stride);
        const size_t q_base = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len) * head_dim;
        const size_t lse_base = (static_cast<size_t>(b) * n_q_heads + hq) * static_cast<size_t>(seq_len);
        for (int qt = s_meta[1]; qt < n_qtiles; ++qt) {
            const int q0 = qt * kTileQ;
            const int q_valid = max(0, min(kTileQ, seq_len - q0));
            const size_t q_off = q_base + static_cast<size_t>(q0) * head_dim;

            // Step 1: fused Q/dO max-abs + delta + LSE in 1 global read pass (register-buffered when D==128).
            float q_mx = 0.0f, do_mx = 0.0f;
            if (d_use == 128 && q_f4_ok) {
                uint32_t q_mx_u = 0u, do_mx_u = 0u;
                float4 qr[kStepQ], dor[kStepQ];
#pragma unroll
                for (int i = 0; i < kStepQ; ++i) {
                    const int r = wid + i * kWarps;
                    const bool rv = (r < q_valid);
                    const float lv = (lane == 0 && rv) ? lse_ptr[lse_base + q0 + r] : 0.0f;
                    const size_t r_off = q_off + static_cast<size_t>(r) * 128u;
                    const float4 qv = rv ? reinterpret_cast<const float4*>(q_ptr + r_off)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float4 dv = rv ? reinterpret_cast<const float4*>(do_ptr + r_off)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float4 ov = rv ? reinterpret_cast<const float4*>(o_ptr + r_off)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    qr[i] = qv;
                    dor[i] = dv;
                    q_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(q_mx_u, qv.x), qv.y), qv.z), qv.w);
                    do_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(do_mx_u, dv.x), dv.y), dv.z), dv.w);
                    const float d_acc = warp_sum_f32(fmaf(dv.x, ov.x, fmaf(dv.y, ov.y, fmaf(dv.z, ov.z, dv.w * ov.w))));
                    if (lane == 0) {
                        s_delta[r] = d_acc;
                        s_lse[r] = lv;
                    }
                }
                fa2_reduce_pair_maxabs<kWarps>(q_mx_u, do_mx_u, s_red, wid, lane, q_mx, do_mx);
                const float inv_q_l = fa_oz2_safe_inv_scale(q_mx);
                const float inv_do_l = fa_oz2_safe_inv_scale(do_mx);
#pragma unroll
                for (int i = 0; i < kStepQ; ++i) {
                    const int r = wid + i * kWarps;
                    const int sw = fa2_swz32_w(r, lane);
                    uint32_t ph, pl;
                    fa2_oz2_split4_prmt(qr[i].x, qr[i].y, qr[i].z, qr[i].w, inv_q_l, ph, pl);
                    s_qh[r][sw] = ph;
                    s_ql[r][sw] = pl;
                    fa2_oz2_split4_prmt(dor[i].x, dor[i].y, dor[i].z, dor[i].w, inv_do_l, ph, pl);
                    s_doh[r][sw] = ph;
                    s_dol[r][sw] = pl;
                }
                __syncthreads();  // #2
            } else {
                fa2_step12_stream<Policy::kThreads, kWarps>(q_ptr, do_ptr, o_ptr, lse_ptr, q_off, lse_base, q0, q_valid, head_dim, d_use, q_f4_ok, s_qh, s_ql, s_doh, s_dol, s_red, s_delta, s_lse, tid, wid, lane, q_mx, do_mx);
            }

            // Step 3: S = Q @ K^T and dP = dO @ V^T via LDSM.x4 + 0-I2FP bias across all warps.
            const int w3 = static_cast<int>(threadIdx.x) >> 5;
            const int l3 = static_cast<int>(threadIdx.x) & 31;
            const int q_half = w3 >> kQHalfShift;
            const int k_sub = w3 & kKSubMask;
            const int grp3 = l3 >> 2, tg3 = l3 & 3, sub3 = grp3 & 3;
            int32_t hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3;
            fa2_oz2_load_q_dot_k<kTileK>(s_qh_u4, s_ql_u4, s_kh_u4, s_kl_u4, q_half * 16, k_sub * 8, d_use, l3, hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3);
            const float qk_sc = (q_mx * s_kv_sc[0]) * (sm_scale * kInv16383Sq);
            const float qk_hi = 65536.0f * qk_sc, qk_lo = 256.0f * qk_sc;
            const float qk_b = -12582912.0f * (qk_hi + qk_lo);
            const float s0 = fmaf(__int_as_float(hh0), qk_hi, fmaf(__int_as_float(hl0), qk_lo, qk_b));
            const float s1 = fmaf(__int_as_float(hh1), qk_hi, fmaf(__int_as_float(hl1), qk_lo, qk_b));
            const float s2 = fmaf(__int_as_float(hh2), qk_hi, fmaf(__int_as_float(hl2), qk_lo, qk_b));
            const float s3 = fmaf(__int_as_float(hh3), qk_hi, fmaf(__int_as_float(hl3), qk_lo, qk_b));

            fa2_oz2_load_q_dot_k<kTileK>(s_doh_u4, s_dol_u4, s_vh_u4, s_vl_u4, q_half * 16, k_sub * 8, d_use, l3, hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3);
            const float dv_sc_in = (do_mx * s_kv_sc[1]) * kInv16383Sq;
            const float dv_hi = 65536.0f * dv_sc_in, dv_lo = 256.0f * dv_sc_in;
            const float dv_b = -12582912.0f * (dv_hi + dv_lo);
            const float dp0 = fmaf(__int_as_float(hh0), dv_hi, fmaf(__int_as_float(hl0), dv_lo, dv_b));
            const float dp1 = fmaf(__int_as_float(hh1), dv_hi, fmaf(__int_as_float(hl1), dv_lo, dv_b));
            const float dp2 = fmaf(__int_as_float(hh2), dv_hi, fmaf(__int_as_float(hl2), dv_lo, dv_b));
            const float dp3 = fmaf(__int_as_float(hh3), dv_hi, fmaf(__int_as_float(hl3), dv_lo, dv_b));

            const int r0_idx = q_half * 16 + grp3, r1_idx = r0_idx + 8;
            const int c0_idx = k_sub * 8 + tg3 * 2, c1_idx = c0_idx + 1;
            const int qw0 = q_half * 4 + (grp3 >> 2), qw1 = qw0 + 2;
            const float lse0 = s_lse[r0_idx], lse1 = s_lse[r1_idx];
            const float del0 = s_delta[r0_idx], del1 = s_delta[r1_idx];
            const int k0_l = s_meta[2], kv_l = s_meta[3];
            const bool ok00 = (r0_idx < q_valid) && (c0_idx < kv_l) && (k0_l + c0_idx <= q0 + r0_idx);
            const bool ok01 = (r0_idx < q_valid) && (c1_idx < kv_l) && (k0_l + c1_idx <= q0 + r0_idx);
            const bool ok10 = (r1_idx < q_valid) && (c0_idx < kv_l) && (k0_l + c0_idx <= q0 + r1_idx);
            const bool ok11 = (r1_idx < q_valid) && (c1_idx < kv_l) && (k0_l + c1_idx <= q0 + r1_idx);
            const float p0 = ok00 ? fa2_hw_exp(s0 - lse0) : 0.0f;
            const float p1 = ok01 ? fa2_hw_exp(s1 - lse0) : 0.0f;
            const float p2 = ok10 ? fa2_hw_exp(s2 - lse1) : 0.0f;
            const float p3 = ok11 ? fa2_hw_exp(s3 - lse1) : 0.0f;
            const float ds0 = ok00 ? (p0 * (dp0 - del0) * sm_scale) : 0.0f;
            const float ds1 = ok01 ? (p1 * (dp1 - del0) * sm_scale) : 0.0f;
            const float ds2 = ok10 ? (p2 * (dp2 - del1) * sm_scale) : 0.0f;
            const float ds3 = ok11 ? (p3 * (dp3 - del1) * sm_scale) : 0.0f;

            uint32_t p_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, p0), p1), p2), p3);
            uint32_t ds_mx_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, ds0), ds1), ds2), ds3);
            float p_mx = 0.0f, ds_mx = 0.0f;
            fa2_reduce_pair_maxabs<kWarps>(p_mx_u, ds_mx_u, s_red, w3, l3, p_mx, ds_mx);
            const float inv_p = fa_oz2_safe_inv_scale(p_mx);
            const float inv_ds = fa_oz2_safe_inv_scale(ds_mx);

            // Step 4: warp-shuffle transpose pack P^T and dS^T into 0-BC uint4 [kTileK][2] SMEM.
            uint32_t wh, wl;
            fa2_pack4_hl_words(p0, inv_p, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c0_idx, qw0); s_ph[c0_idx][sw] = wh; s_pl[c0_idx][sw] = wl; }
            fa2_pack4_hl_words(p1, inv_p, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c1_idx, qw0); s_ph[c1_idx][sw] = wh; s_pl[c1_idx][sw] = wl; }
            fa2_pack4_hl_words(p2, inv_p, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c0_idx, qw1); s_ph[c0_idx][sw] = wh; s_pl[c0_idx][sw] = wl; }
            fa2_pack4_hl_words(p3, inv_p, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c1_idx, qw1); s_ph[c1_idx][sw] = wh; s_pl[c1_idx][sw] = wl; }
            fa2_pack4_hl_words(ds0, inv_ds, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c0_idx, qw0); s_dsh[c0_idx][sw] = wh; s_dsl[c0_idx][sw] = wl; }
            fa2_pack4_hl_words(ds1, inv_ds, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c1_idx, qw0); s_dsh[c1_idx][sw] = wh; s_dsl[c1_idx][sw] = wl; }
            fa2_pack4_hl_words(ds2, inv_ds, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c0_idx, qw1); s_dsh[c0_idx][sw] = wh; s_dsl[c0_idx][sw] = wl; }
            fa2_pack4_hl_words(ds3, inv_ds, wh, wl, sub3);
            if (sub3 == 0) { const int sw = fa2_swz_kq8_w(c1_idx, qw1); s_dsh[c1_idx][sw] = wh; s_dsl[c1_idx][sw] = wl; }
            __syncthreads();  // #4

            // Step 5: dK += dS^T @ Q and dV += P^T @ dO via LDSM.x4 + LDSM.MT88.4 (recompute w5/l5 to prevent LICM spills).
            const int w5 = static_cast<int>(threadIdx.x) >> 5;
            const int l5 = static_cast<int>(threadIdx.x) & 31;
            const int k_row5 = (Policy::kThreads == 256) ? ((w5 >> 2) * 16) : 0;
            const int d_warp5 = w5 & 3;
            const float dk_scale = (ds_mx * q_mx) * kInv16383Sq;
            const float dv_scale = (p_mx * do_mx) * kInv16383Sq;
            fa2_oz2_dkv_d_tile<kTileK>(s_dsh_u4, s_dsl_u4, s_qh_u4, s_ql_u4, k_row5, d_warp5, dk_scale, dk_acc, l5);
            fa2_oz2_dkv_d_tile<kTileK>(s_ph_u4, s_pl_u4, s_doh_u4, s_dol_u4, k_row5, d_warp5, dv_scale, dv_acc, l5);
            __syncthreads();  // #5
        }
    }
    if (b < batch) {
        const int bh_ep = static_cast<int>(blockIdx.y);
        const int hkv_ep = bh_ep - b * n_kv_heads;
        const int k0_ep = max(0, (n_ktiles - 1) - static_cast<int>(blockIdx.x)) * kTileK;
        const int kv_ep = max(0, min(kTileK, seq_len - k0_ep));
        const size_t kv_off_ep = (static_cast<size_t>(b) * n_kv_heads + hkv_ep) * static_cast<size_t>(seq_len) * head_dim + static_cast<size_t>(k0_ep) * head_dim;
        const int w_ep = static_cast<int>(threadIdx.x) >> 5;
        const int l_ep = static_cast<int>(threadIdx.x) & 31;
        const int k_row_st = (Policy::kThreads == 256) ? ((w_ep >> 2) * 16) : 0;
        const int d_warp_st = w_ep & 3;
        fa2_store_dkv_16xd(dk_ptr, kv_off_ep, k_row_st, kv_ep, head_dim, d_use, dk_acc, d_warp_st, l_ep >> 2, l_ep & 3);
        fa2_store_dkv_16xd(dv_ptr, kv_off_ep, k_row_st, kv_ep, head_dim, d_use, dv_acc, d_warp_st, l_ep >> 2, l_ep & 3);
    }
}
// @section:end train_bwd_flash_attn

// @section:begin train_bwd_gdn_wy
// Pure-INT log-space chunked WY GDN backward (C=16, 2-limb Ozaki-2 IMMA.16832, 2-way split-DV, 0 ATOM/RED,
// K/Q block-Hadamard basis H_32 via `fwht32_group8_inplace`, 4-inst SWAR `split_s16x4_to_s8x4`, half-warp 2-row LDS/STG).
__device__ __forceinline__ void gdn_split_q4_to_smem(
    uint32_t s_h[16][8], uint32_t s_l[16][8], int r_h, int l8, const float4& v, float inv_sc
) {
    const uint32_t i0 = static_cast<uint32_t>(static_cast<uint16_t>(__float2int_rn(fminf(fmaxf(v.x * inv_sc, -16383.0f), 16383.0f))));
    const uint32_t i1 = static_cast<uint32_t>(static_cast<uint16_t>(__float2int_rn(fminf(fmaxf(v.y * inv_sc, -16383.0f), 16383.0f))));
    const uint32_t i2 = static_cast<uint32_t>(static_cast<uint16_t>(__float2int_rn(fminf(fmaxf(v.z * inv_sc, -16383.0f), 16383.0f))));
    const uint32_t i3 = static_cast<uint32_t>(static_cast<uint16_t>(__float2int_rn(fminf(fmaxf(v.w * inv_sc, -16383.0f), 16383.0f))));
    uint32_t ph = 0u, pl = 0u;
    split_s16x4_to_s8x4(i0 | (i1 << 16u), i2 | (i3 << 16u), ph, pl);
    const int sw = oz2_k32_swz(r_h, l8);
    s_h[r_h][sw] = ph;
    s_l[r_h][sw] = pl;
}

__device__ __forceinline__ float gdn_unpack_s8_byte(uint32_t h_word, uint32_t l_word, int byte_idx) {
    const int sh = byte_idx * 8;
    const int32_t hv = static_cast<int32_t>(static_cast<int8_t>((h_word >> sh) & 0xFFu));
    const int32_t lv = static_cast<int32_t>(static_cast<int8_t>((l_word >> sh) & 0xFFu));
    return static_cast<float>((hv << 8) + lv);
}

__device__ __forceinline__ void gdn_load_rot_qk4(
    const float* __restrict__ q_in, const float* __restrict__ k_in, size_t k_base,
    int dim_k, int d_base, int r_h, int l8, int d0, float4& q4, float4& k4
) {
    q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r_h < 16 && d_base + d0 + 3 < dim_k) {
        const size_t off = k_base + static_cast<size_t>(r_h) * dim_k + d_base + d0;
        q4 = *reinterpret_cast<const float4*>(q_in + off);
        k4 = *reinterpret_cast<const float4*>(k_in + off);
    }
    fwht32_group8_inplace(q4, l8);
    fwht32_group8_inplace(k4, l8);
}

__device__ __forceinline__ void gdn_stage_rot_qk(
    const float* __restrict__ q_in, const float* __restrict__ k_in, size_t k_base,
    int dim_k, int d_base, int r_h, int l8, int d0, float inv_q, float inv_k,
    uint32_t s_qh[16][8], uint32_t s_ql[16][8], uint32_t s_kh[16][8], uint32_t s_kl[16][8]
) {
    float4 q4, k4;
    gdn_load_rot_qk4(q_in, k_in, k_base, dim_k, d_base, r_h, l8, d0, q4, k4);
    if (r_h < 16) {
        gdn_split_q4_to_smem(s_qh, s_ql, r_h, l8, q4, inv_q);
        gdn_split_q4_to_smem(s_kh, s_kl, r_h, l8, k4, inv_k);
    }
    __syncthreads();
}

__device__ __forceinline__ float gdn_cta_reduce_max4(uint32_t v_u, float s_red[4], int wid, int lane) {
    const uint32_t wm_u = warp_reduce_absmax_nan_u32(v_u);
    if (lane == 0) { s_red[wid] = __uint_as_float(wm_u); }
    __syncthreads();
    const uint32_t g_u = max(
        max(__float_as_uint(s_red[0]), __float_as_uint(s_red[1])),
        max(__float_as_uint(s_red[2]), __float_as_uint(s_red[3]))
    );
    __syncthreads();
    return __uint_as_float(g_u);
}

template <typename Policy>
__device__ __forceinline__ void train_gdn_bwd_chunk_impl(
    const float* __restrict__ q_in, const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ log_g_in, const float* __restrict__ beta_in, const float* __restrict__ do_in,
    // FP32_BOUNDARY(reason=training_state, proof=GDN backward dQ [n_chunks, 16, D] in FP32; 0 ATOM/RED)
    float* __restrict__ dq_out,
    // FP32_BOUNDARY(reason=training_state, proof=GDN backward dK [n_chunks, 16, D] in FP32; 0 ATOM/RED)
    float* __restrict__ dk_out,
    // FP32_BOUNDARY(reason=training_state, proof=GDN backward dV [n_chunks, 16, Dv] in FP32; 2-way split-DV, 0 ATOM/RED)
    float* __restrict__ dv_out,
    // FP32_BOUNDARY(reason=training_state, proof=GDN backward dLogG [n_chunks, 16] in FP32)
    float* __restrict__ dlogg_out,
    // FP32_BOUNDARY(reason=training_state, proof=GDN backward dBeta [n_chunks, 16] in FP32)
    float* __restrict__ dbeta_out,
    int n_chunks, int dim_k, int dim_v, int split_dv
) {
    constexpr int C = 16;
    __shared__ uint32_t s_ah[16][8], s_al[16][8], s_bh[16][8], s_bl[16][8];
    __shared__ uint32_t s_qh[16][8], s_ql[16][8], s_kh[16][8], s_kl[16][8];
    __shared__ int32_t s_qk[16][16], s_dov[16][16];
    __shared__ float s_red[4], s_logg[16], s_beta[16], s_dlogg_p[16], s_dbeta_p[16];

    const int ch = static_cast<int>(blockIdx.x), sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int n_sp = max(1, min(2, split_dv));
    if (ch >= n_chunks || sp >= n_sp) { return; }
    const size_t k_base = static_cast<size_t>(ch) * C * dim_k;
    const size_t v_base = static_cast<size_t>(ch) * C * dim_v;
    const int n_kb = dim_k / 32;
    if (tid < C) {
        s_logg[tid] = log_g_in[static_cast<size_t>(ch) * C + tid];
        s_beta[tid] = beta_in[static_cast<size_t>(ch) * C + tid];
        s_dlogg_p[tid] = 0.0f;
        s_dbeta_p[tid] = 0.0f;
    }
    const int g8 = lane >> 3, l8 = lane & 7, r_h = wid * 4 + g8, d0 = l8 * 4;
    const int grp = lane >> 2, tg = lane & 3, wn = wid & 1;

    // Pass 1: chunk-wide max-abs over H_32-rotated Q and K across all 32-element blocks.
    uint32_t q_mx_u = 0u, k_mx_u = 0u;
    for (int kb = 0; kb < n_kb; ++kb) {
        float4 q4, k4;
        gdn_load_rot_qk4(q_in, k_in, k_base, dim_k, kb * 32, r_h, l8, d0, q4, k4);
        q_mx_u = absmax_bits_u32(q_mx_u, q4.x);
        q_mx_u = absmax_bits_u32(q_mx_u, q4.y);
        q_mx_u = absmax_bits_u32(q_mx_u, q4.z);
        q_mx_u = absmax_bits_u32(q_mx_u, q4.w);
        k_mx_u = absmax_bits_u32(k_mx_u, k4.x);
        k_mx_u = absmax_bits_u32(k_mx_u, k4.y);
        k_mx_u = absmax_bits_u32(k_mx_u, k4.z);
        k_mx_u = absmax_bits_u32(k_mx_u, k4.w);
    }
    const float inv_q = fa_oz2_safe_inv_scale(gdn_cta_reduce_max4(q_mx_u, s_red, wid, lane));
    const float inv_k = fa_oz2_safe_inv_scale(gdn_cta_reduce_max4(k_mx_u, s_red, wid, lane));
    const float q_deq = (inv_q > 0.0f) ? fast_rcp_f32(inv_q) : 0.0f;
    const float k_deq = (inv_k > 0.0f) ? fast_rcp_f32(inv_k) : 0.0f;

    // Pass 2: accumulate Q @ K^T across every 32-element H_32 block via Ozaki-2 IMMA.16832.S8.
    int32_t hh0 = 0, hh1 = 0, hh2 = 0, hh3 = 0;
    int32_t hl0 = 0, hl1 = 0, hl2 = 0, hl3 = 0;
    int32_t lh0 = 0, lh1 = 0, lh2 = 0, lh3 = 0;
    for (int kb = 0; kb < n_kb; ++kb) {
        gdn_stage_rot_qk(q_in, k_in, k_base, dim_k, kb * 32, r_h, l8, d0, inv_q, inv_k, s_qh, s_ql, s_kh, s_kl);
        if (wid < 2) {
            oz2_mma_step_3term(hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3, s_qh, s_ql, s_kh, s_kl, grp, tg, wn);
        }
        __syncthreads();
    }
    if (wid < 2) {
        oz2_store_c16_q(s_qk, grp, tg, wn, 65536.0f * q_deq * k_deq, hh0, hh1, hh2, hh3, hl0, hl1, hl2, hl3, lh0, lh1, lh2, lh3);
    }
    __syncthreads();

    const float inv_do = fa_oz2_safe_inv_scale(oz2_tile16_maxabs<Policy::kThreads>(do_in + v_base, dim_v, C, dim_v, s_red, tid));
    const float inv_v = fa_oz2_safe_inv_scale(oz2_tile16_maxabs<Policy::kThreads>(v_in + v_base, dim_v, C, dim_v, s_red, tid));
    const float dv_sc = (inv_do > 0.0f && inv_v > 0.0f) ? (65536.0f * fast_rcp_f32(inv_do * inv_v)) : 0.0f;
    oz2_tile16x16_mm_imma<Policy::kThreads>(do_in + v_base, dim_v, C, v_in + v_base, dim_v, C, dim_v, inv_do, inv_v, dv_sc, s_ah, s_al, s_bh, s_bl, s_dov, tid);

    if (sp == 0 && tid < C) {
        float db_acc = 0.0f, dg_acc = 0.0f;
        const float lg_tid = s_logg[tid];
        const float be_tid = s_beta[tid];
        for (int t = 0; t < C; ++t) {
            const float lg_t = s_logg[t];
            const float be_t = s_beta[t];
            const int sw_rt = oz2_c16_swz(t, tid);
            const float qk_rt = static_cast<float>(s_qk[t][sw_rt]) * 1.52587890625e-5f;
            const float dov_rt = static_cast<float>(s_dov[t][sw_rt]) * 1.52587890625e-5f;
            const int sw_tr = oz2_c16_swz(tid, t);
            const float qk_tr = static_cast<float>(s_qk[tid][sw_tr]) * 1.52587890625e-5f;
            const float dov_tr = static_cast<float>(s_dov[tid][sw_tr]) * 1.52587890625e-5f;
            if (t >= tid) {
                const float c_rt = qk_rt * dov_rt * fast_exp_cody_waite(lg_t - lg_tid);
                db_acc += c_rt;
                if (t > tid) { dg_acc -= c_rt * be_tid; }
            }
            if (t < tid) {
                dg_acc += qk_tr * dov_tr * fast_exp_cody_waite(lg_tid - lg_t) * be_t;
            }
        }
        s_dbeta_p[tid] = db_acc;
        s_dlogg_p[tid] = dg_acc;
    }
    __syncthreads();

    // Half-warp 2-row coalesced dV update (2-way split-DV, 0 atomics).
    const int dv_per = (dim_v + n_sp - 1) / n_sp, dv0 = sp * dv_per, dv1 = min(dim_v, dv0 + dv_per);
    const int hw = tid >> 4, hlane = tid & 15;
    for (int c_base = hw * 2; c_base < C; c_base += 16) {
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int c = c_base + dr;
            if (c < C) {
                for (int dv = dv0 + hlane; dv < dv1; dv += 16) {
                    float acc = 0.0f;
                    for (int r = c; r < C; ++r) {
                        const float qk_v = static_cast<float>(s_qk[r][oz2_c16_swz(r, c)]) * 1.52587890625e-5f;
                        acc = fmaf(qk_v * fast_exp_cody_waite(s_logg[r] - s_logg[c]) * s_beta[c], do_in[v_base + static_cast<size_t>(r) * dim_v + dv], acc);
                    }
                    dv_out[v_base + static_cast<size_t>(c) * dim_v + dv] = acc;
                }
            }
        }
    }
    if (sp == 0) {
        for (int kb = 0; kb < n_kb; ++kb) {
            const int d_base = kb * 32;
            if (n_kb > 1) {
                gdn_stage_rot_qk(q_in, k_in, k_base, dim_k, d_base, r_h, l8, d0, inv_q, inv_k, s_qh, s_ql, s_kh, s_kl);
            }
            if (r_h < C) {
                float dq_h[4] = {0.0f, 0.0f, 0.0f, 0.0f}, dk_h[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const float lg_rh = s_logg[r_h];
                const float be_rh = s_beta[r_h];
                for (int t = 0; t < C; ++t) {
                    const float lg_t = s_logg[t];
                    const float be_t = s_beta[t];
                    const int swt = oz2_k32_swz(t, l8);
                    const uint32_t khw = s_kh[t][swt], klw = s_kl[t][swt];
                    const uint32_t qhw = s_qh[t][swt], qlw = s_ql[t][swt];
                    const float dov_rq = static_cast<float>(s_dov[r_h][oz2_c16_swz(r_h, t)]) * 1.52587890625e-5f;
                    const float dov_tr = static_cast<float>(s_dov[t][oz2_c16_swz(t, r_h)]) * 1.52587890625e-5f;
                    if (t <= r_h) {
                        const float w_q = dov_rq * fast_exp_cody_waite(lg_rh - lg_t) * be_t * k_deq;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { dq_h[i] = fmaf(w_q, gdn_unpack_s8_byte(khw, klw, i), dq_h[i]); }
                    }
                    if (t >= r_h) {
                        const float w_k = dov_tr * fast_exp_cody_waite(lg_t - lg_rh) * be_rh * q_deq;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { dk_h[i] = fmaf(w_k, gdn_unpack_s8_byte(qhw, qlw, i), dk_h[i]); }
                    }
                }
                float4 dqv = make_float4(dq_h[0], dq_h[1], dq_h[2], dq_h[3]);
                float4 dkv = make_float4(dk_h[0], dk_h[1], dk_h[2], dk_h[3]);
                fwht32_group8_inplace(dqv, l8);
                fwht32_group8_inplace(dkv, l8);
                if (d_base + d0 + 3 < dim_k) {
                    *reinterpret_cast<float4*>(dq_out + k_base + static_cast<size_t>(r_h) * dim_k + d_base + d0) = dqv;
                    *reinterpret_cast<float4*>(dk_out + k_base + static_cast<size_t>(r_h) * dim_k + d_base + d0) = dkv;
                }
            }
            if (n_kb > 1) {
                __syncthreads();
            }
        }
        if (tid < C) {
            dlogg_out[static_cast<size_t>(ch) * C + tid] = s_dlogg_p[tid];
            dbeta_out[static_cast<size_t>(ch) * C + tid] = s_dbeta_p[tid];
        }
    }
}
// @section:end train_bwd_gdn_wy

// @section:begin train_bwd_trit5_dx
// Pure-INT 5-trit backward dX (pure-register SWAR base-3 unpack, 0 SMEM LUT, 2-SHFL 4x4 byte transpose, 0-BC paired STS.32).
template <typename Policy>
__device__ __forceinline__ void train_trit5_bwd_dx_impl(
    const int8_t* __restrict__ dy_i8, const int32_t* __restrict__ dy_isum, const float* __restrict__ dy_scale,
    const uint8_t* __restrict__ w_t5, const float* __restrict__ w_scale,
    // FP32_BOUNDARY(reason=training_state, proof=5-trit backward activation gradient dX [M, K] in FP32; 0 SMEM LUT, 0 ATOM/RED)
    float* __restrict__ dx_out,
    int m_dim, int n_dim, int k_dim
) {
    __shared__ uint32_t s_wt[128];
    const int wid = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int m = static_cast<int>(blockIdx.y);
    const int k_base = (static_cast<int>(blockIdx.x) * (Policy::kThreads / 32) + wid) * 20;
    if (m >= m_dim || k_base >= k_dim) { return; }
    const int n_groups = (n_dim + 31) >> 5, kg_base = k_base / 5;
    const float dy_sc = dy_scale[m];
    float acc[20];
#pragma unroll
    for (int t = 0; t < 20; ++t) { acc[t] = 0.0f; }
    for (int ng = 0; ng < n_groups; ++ng) {
        const int32_t g_isum = dy_isum[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + ng];
        const int n_col = ng * 32 + lane;
        const bool n_ok = (n_col < n_dim);
        uint32_t packed4 = 0u;
        if (n_ok) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int kg = kg_base + b;
                if (kg * 5 < k_dim) {
                    packed4 |= static_cast<uint32_t>(w_t5[static_cast<size_t>(kg) * static_cast<size_t>(n_dim) + n_col]) << (b * 8);
                }
            }
        }
        uint32_t lo_v = __byte_perm(packed4, 0u, 0x4140u), hi_v = __byte_perm(packed4, 0u, 0x4342u);
        const int32_t dy_i = n_ok ? static_cast<int32_t>(dy_i8[static_cast<size_t>(m) * n_dim + n_col]) : 0;
        uint32_t dy_p = static_cast<uint32_t>(dy_i & 0xFF) << ((lane & 3) * 8);
        dy_p |= __shfl_xor_sync(0xFFFFFFFFu, dy_p, 1);
        dy_p |= __shfl_xor_sync(0xFFFFFFFFu, dy_p, 2);
        const float w_sc = w_scale[ng];
#pragma unroll
        for (int tr = 0; tr < 5; ++tr) {
            const uint32_t t4 = trit5_step4(lo_v, hi_v);
            // 2-SHFL 4x4 byte transpose maps lanes (0,1,2,3) -> kg_base + (0,2,1,3).
            const uint32_t t_a = __shfl_xor_sync(0xFFFFFFFFu, t4, 1);
            const uint32_t t_sw = ((lane & 1) == 0) ? __byte_perm(t4, t_a, 0x5140u) : __byte_perm(t_a, t4, 0x7362u);
            const uint32_t t_b = __shfl_xor_sync(0xFFFFFFFFu, t_sw, 2);
            const uint32_t t_tr = ((lane & 2) == 0) ? __byte_perm(t_sw, t_b, 0x5410u) : __byte_perm(t_b, t_sw, 0x7632u);
            s_wt[wid * 32 + lane] = t_tr;
            __syncwarp();
            const int32_t dot_u = dp4a_u32_s32(s_wt[wid * 32 + lane], dy_p, 0);
            const int32_t d0 = warp_sum_i32((lane & 3) == 0 ? dot_u : 0);
            const int32_t d1 = warp_sum_i32((lane & 3) == 1 ? dot_u : 0);
            const int32_t d2 = warp_sum_i32((lane & 3) == 2 ? dot_u : 0);
            const int32_t d3 = warp_sum_i32((lane & 3) == 3 ? dot_u : 0);
            acc[0 * 5 + tr] += static_cast<float>(d0 - g_isum) * w_sc * dy_sc;
            acc[2 * 5 + tr] += static_cast<float>(d1 - g_isum) * w_sc * dy_sc;
            acc[1 * 5 + tr] += static_cast<float>(d2 - g_isum) * w_sc * dy_sc;
            acc[3 * 5 + tr] += static_cast<float>(d3 - g_isum) * w_sc * dy_sc;
        }
    }
    float out_v = 0.0f;
#pragma unroll
    for (int t = 0; t < 20; ++t) {
        out_v = (lane == t) ? acc[t] : out_v;
    }
    if (lane < 20 && (k_base + lane) < k_dim) {
        dx_out[static_cast<size_t>(m) * static_cast<size_t>(k_dim) + k_base + lane] = out_v;
    }
}
// @section:end train_bwd_trit5_dx

// @section:begin train_bwd_lora_fused
// Fused Pure-INT IMMA.16832.S8 LoRA GEMM: `Y = X @ W_base + alpha * (X @ A) @ B`
//   - Tiles 16x64 output (4 N-tiles per CTA -> 4x less X@A recompute, 0 DRAM intermediate)
//   - Arbitrary rank via chunked r0 += 32 loop (zero silent truncation)
//   - Exact 2-limb base-256 IMMA.16832.S8 for T @ B^T (0-error when |T|<=32639, Ozaki-2 fallback above)
__device__ __forceinline__ uint32_t lora_load_k32_u32(
    const int8_t* __restrict__ ptr, int row, int ld, int row_lim, int col, int col_lim
) {
    return (row < row_lim && col + 3 < col_lim)
        ? *reinterpret_cast<const uint32_t*>(ptr + static_cast<size_t>(row) * static_cast<size_t>(ld) + col)
        : 0u;
}

__device__ __forceinline__ void lora_stage_b_tile(
    uint32_t s_lb[16][8], const int8_t* __restrict__ ptr,
    int n_base, int n_dim, int r0, int rank, int r_ld, int c_ld, int wid, int lane
) {
    if ((rank & 3) == 0) {
        s_lb[r_ld][oz2_k32_swz(r_ld, c_ld)] = lora_load_k32_u32(ptr, n_base + r_ld, rank, n_dim, r0 + c_ld * 4, rank);
        return;
    }
    // Arbitrary odd-rank fallback: stride-1 coalesced byte loads + full-mask shuffle pack (1.0x UA, 0 OOB).
    const int col = r0 + lane;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int lr = wid * 4 + sub;
        const int gr = n_base + lr;
        const uint32_t b0 = (gr < n_dim && col < rank)
            ? static_cast<uint32_t>(static_cast<uint8_t>(ptr[static_cast<size_t>(gr) * static_cast<size_t>(rank) + col]))
            : 0u;
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        if ((lane & 3) == 0) {
            const int wc = lane >> 2;
            s_lb[lr][oz2_k32_swz(lr, wc)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }
}

__device__ __forceinline__ void lora_mma_16x16_smem(
    const uint32_t s_a[16][8], const uint32_t s_b[16][8],
    int32_t acc[4], int grp, int tg, int wn
) {
    const int br = wn * 8 + grp;
    mma_s8_m16n8k32(
        acc[0], acc[1], acc[2], acc[3],
        s_a[grp][oz2_k32_swz(grp, tg)], s_a[grp + 8][oz2_k32_swz(grp + 8, tg)],
        s_a[grp][oz2_k32_swz(grp, tg + 4)], s_a[grp + 8][oz2_k32_swz(grp + 8, tg + 4)],
        s_b[br][oz2_k32_swz(br, tg)], s_b[br][oz2_k32_swz(br, tg + 4)],
        acc[0], acc[1], acc[2], acc[3]
    );
}

__device__ __forceinline__ void lora_gemm16x16_imma_s8(
    const int8_t* __restrict__ x_i8, const int8_t* __restrict__ w_i8,
    int m_base, int n_base, int m_dim, int n_dim, int k_dim,
    uint32_t s_x[16][8], uint32_t s_w[16][8],
    int32_t acc[4], int wid, int grp, int tg, int wn, int r_ld, int c_ld
) {
    for (int k0 = 0; k0 < k_dim; k0 += 32) {
        const int gk = k0 + c_ld * 4;
        const int sw = oz2_k32_swz(r_ld, c_ld);
        s_x[r_ld][sw] = lora_load_k32_u32(x_i8, m_base + r_ld, k_dim, m_dim, gk, k_dim);
        s_w[r_ld][sw] = lora_load_k32_u32(w_i8, n_base + r_ld, k_dim, n_dim, gk, k_dim);
        __syncthreads();
        if (wid < 2) {
            lora_mma_16x16_smem(s_x, s_w, acc, grp, tg, wn);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void lora_split_t_pair(
    int32_t v0, int32_t v1, bool exact_i16, float inv_t,
    uint32_t& out_hi, uint32_t& out_lo
) {
    int8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
    if (exact_i16) {
        const int32_t lo0 = (v0 << 24) >> 24;
        const int32_t lo1 = (v1 << 24) >> 24;
        h0 = static_cast<int8_t>((v0 - lo0) >> 8);
        l0 = static_cast<int8_t>(lo0);
        h1 = static_cast<int8_t>((v1 - lo1) >> 8);
        l1 = static_cast<int8_t>(lo1);
    } else {
        ozaki2_magic_split_f32(static_cast<float>(v0) * inv_t, h0, l0);
        ozaki2_magic_split_f32(static_cast<float>(v1) * inv_t, h1, l1);
    }
    const uint32_t mh = static_cast<uint32_t>(static_cast<uint8_t>(h0))
                      | (static_cast<uint32_t>(static_cast<uint8_t>(h1)) << 8u);
    const uint32_t ml = static_cast<uint32_t>(static_cast<uint8_t>(l0))
                      | (static_cast<uint32_t>(static_cast<uint8_t>(l1)) << 8u);
    const uint32_t ph = __shfl_xor_sync(0xFFFFFFFFu, mh, 1);
    const uint32_t pl = __shfl_xor_sync(0xFFFFFFFFu, ml, 1);
    out_hi = mh | (ph << 16u);
    out_lo = ml | (pl << 16u);
}

template <typename Policy>
__device__ __forceinline__ void train_lora_fused_gemm_impl(
    const int8_t* __restrict__ x_i8, const int8_t* __restrict__ w_base_i8,
    const int8_t* __restrict__ lora_a_i8, const int8_t* __restrict__ lora_b_i8,
    const float* __restrict__ x_scale, const float* __restrict__ w_scale, const float* __restrict__ lora_scale,
    // FP32_BOUNDARY(reason=training_state, proof=Fused LoRA forward output Y [M, N] in FP32; 0 DRAM intermediate for X@A)
    float* __restrict__ y_out,
    int m_dim, int n_dim, int k_dim, int rank, float alpha
) {
    constexpr int kNTiles = 4;
    __shared__ uint32_t s_x[16][8], s_w[16][8], s_th[16][8], s_tl[16][8], s_lb[16][8];
    __shared__ float s_red[4];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3, wn = wid & 1;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int n_tile_base = static_cast<int>(blockIdx.x) * (16 * kNTiles);
    const int r_ld = tid >> 3, c_ld = tid & 7;
    int32_t acc_w[kNTiles][4];
    float acc_lora[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        acc_w[nt][0] = 0; acc_w[nt][1] = 0; acc_w[nt][2] = 0; acc_w[nt][3] = 0;
        acc_lora[nt][0] = 0.0f; acc_lora[nt][1] = 0.0f; acc_lora[nt][2] = 0.0f; acc_lora[nt][3] = 0.0f;
    }

    if (w_base_i8 != nullptr) {
        for (int k0 = 0; k0 < k_dim; k0 += 32) {
            const int gk = k0 + c_ld * 4;
            const int sw = oz2_k32_swz(r_ld, c_ld);
            s_x[r_ld][sw] = lora_load_k32_u32(x_i8, m_base + r_ld, k_dim, m_dim, gk, k_dim);
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                s_w[r_ld][sw] = lora_load_k32_u32(w_base_i8, n_tile_base + nt * 16 + r_ld, k_dim, n_dim, gk, k_dim);
                __syncthreads();
                if (wid < 2) {
                    lora_mma_16x16_smem(s_x, s_w, acc_w[nt], grp, tg, wn);
                }
                __syncthreads();
            }
        }
    }

    for (int r0 = 0; r0 < rank; r0 += 32) {
        int32_t acc_t0[4] = {0, 0, 0, 0};
        int32_t acc_t1[4] = {0, 0, 0, 0};
        lora_gemm16x16_imma_s8(x_i8, lora_a_i8, m_base, r0, m_dim, rank, k_dim, s_x, s_w, acc_t0, wid, grp, tg, wn, r_ld, c_ld);
        if (r0 + 16 < rank) {
            lora_gemm16x16_imma_s8(x_i8, lora_a_i8, m_base, r0 + 16, m_dim, rank, k_dim, s_x, s_w, acc_t1, wid, grp, tg, wn, r_ld, c_ld);
        }
        uint32_t lm = 0u;
        if (wid < 2) {
            const int32_t vs[8] = {
                acc_t0[0], acc_t0[1], acc_t0[2], acc_t0[3],
                acc_t1[0], acc_t1[1], acc_t1[2], acc_t1[3],
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t av = (vs[i] < 0) ? (0u - static_cast<uint32_t>(vs[i])) : static_cast<uint32_t>(vs[i]);
                if (av > lm) { lm = av; }
            }
        }
        const float w_mx = warp_max_f32(static_cast<float>(lm));
        if (lane == 0) { s_red[wid] = w_mx; }
        __syncthreads();
        const float t_mx = fmaxf(s_red[0], s_red[1]);
        const bool exact_i16 = (t_mx <= 32639.0f);
        const float inv_t = exact_i16 ? 1.0f : ((t_mx > 1.0e-30f) ? (16383.0f * fast_rcp_f32(t_mx)) : 0.0f);
        const float sc_r = exact_i16 ? 1.0f : ((inv_t > 0.0f) ? fast_rcp_f32(inv_t) : 0.0f);

        uint32_t h0_w = 0u, l0_w = 0u, h1_w = 0u, l1_w = 0u;
        uint32_t h2_w = 0u, l2_w = 0u, h3_w = 0u, l3_w = 0u;
        // Full-mask __shfl_xor_sync runs outside if (wid < 2) (BAN-10).
        lora_split_t_pair(acc_t0[0], acc_t0[1], exact_i16, inv_t, h0_w, l0_w);
        lora_split_t_pair(acc_t0[2], acc_t0[3], exact_i16, inv_t, h1_w, l1_w);
        lora_split_t_pair(acc_t1[0], acc_t1[1], exact_i16, inv_t, h2_w, l2_w);
        lora_split_t_pair(acc_t1[2], acc_t1[3], exact_i16, inv_t, h3_w, l3_w);
        if (wid < 2 && ((tg & 1) == 0)) {
            const int wc0 = wn * 2 + (tg >> 1);
            const int wc1 = wc0 + 4;
            const int sw0 = oz2_k32_swz(grp, wc0), sw1 = oz2_k32_swz(grp + 8, wc0);
            const int sw2 = oz2_k32_swz(grp, wc1), sw3 = oz2_k32_swz(grp + 8, wc1);
            s_th[grp][sw0] = h0_w; s_tl[grp][sw0] = l0_w;
            s_th[grp + 8][sw1] = h1_w; s_tl[grp + 8][sw1] = l1_w;
            s_th[grp][sw2] = h2_w; s_tl[grp][sw2] = l2_w;
            s_th[grp + 8][sw3] = h3_w; s_tl[grp + 8][sw3] = l3_w;
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            lora_stage_b_tile(s_lb, lora_b_i8, n_tile_base + nt * 16, n_dim, r0, rank, r_ld, c_ld, wid, lane);
            __syncthreads();
            if (wid < 2) {
                int32_t lh[4] = {0, 0, 0, 0};
                int32_t ll[4] = {0, 0, 0, 0};
                lora_mma_16x16_smem(s_th, s_lb, lh, grp, tg, wn);
                lora_mma_16x16_smem(s_tl, s_lb, ll, grp, tg, wn);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_lora[nt][k] = fmaf(static_cast<float>((lh[k] << 8) + ll[k]), sc_r, acc_lora[nt][k]);
                }
            }
            __syncthreads();
        }
    }

    if (wid < 2) {
        const int c0 = wn * 8 + tg * 2, c1 = c0 + 1;
        const float ls = (lora_scale != nullptr) ? lora_scale[0] : 1.0f;
        const float a_sc = alpha * ls;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int n_base = n_tile_base + nt * 16;
#pragma unroll
            for (int rc = 0; rc < 2; ++rc) {
                const int mr = m_base + grp + rc * 8;
                const float xs = (mr < m_dim) ? x_scale[mr] : 0.0f;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int gc = n_base + ((cc == 0) ? c0 : c1);
                    if (mr < m_dim && gc < n_dim) {
                        const float base_v = static_cast<float>(acc_w[nt][rc * 2 + cc]) * xs * w_scale[gc];
                        const float lora_v = acc_lora[nt][rc * 2 + cc] * xs;
                        y_out[static_cast<size_t>(mr) * n_dim + gc] = fmaf(lora_v, a_sc, base_v);
                    }
                }
            }
        }
    }
}
// @section:end train_bwd_lora_fused

// @section:begin train_bwd_conv1d
// Causal depthwise Conv1D backward: dX + deterministic per-chunk dW reduce (0 ATOM/RED, arbitrary k_size).
template <typename Policy>
__device__ __forceinline__ void train_conv1d_bwd_impl(
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ w,
    // FP32_BOUNDARY(reason=training_state, proof=Causal depthwise Conv1D backward dX [B, D, T] in FP32)
    float* __restrict__ dx,
    // FP32_BOUNDARY(reason=training_state, proof=Causal depthwise Conv1D backward dW [D, K] in FP32; deterministic sum, 0 ATOM/RED)
    float* __restrict__ dw,
    int batch, int channels, int seq_len, int k_size
) {
    const int d = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (d >= channels || k_size <= 0) { return; }
    __shared__ float s_dw[8];
    const int wid = tid >> 5, lane = tid & 31;
    for (int k0 = 0; k0 < k_size; k0 += 16) {
        const int k_cnt = (k_size - k0 < 16) ? (k_size - k0) : 16;
        float dw_acc[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { dw_acc[k] = 0.0f; }
        for (int b = 0; b < batch; ++b) {
            const size_t base = (static_cast<size_t>(b) * channels + d) * static_cast<size_t>(seq_len);
            for (int t = tid; t < seq_len; t += Policy::kThreads) {
                float dx_v = (k0 == 0) ? 0.0f : dx[base + t];
                for (int k = 0; k < k_cnt; ++k) {
                    const int gk = k0 + k;
                    const int tp = t + gk;
                    if (tp < seq_len) {
                        const float dyv = dy[base + tp];
                        dx_v = fmaf(dyv, w[static_cast<size_t>(d) * k_size + gk], dx_v);
                        dw_acc[k] = fmaf(dyv, x[base + t], dw_acc[k]);
                    }
                }
                dx[base + t] = dx_v;
            }
        }
        for (int k = 0; k < k_cnt; ++k) {
            const float sum_k = warp_sum_f32(dw_acc[k]);
            if (lane == 0 && wid < 8) { s_dw[wid] = sum_k; }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int wi = 0; wi < (Policy::kThreads >> 5); ++wi) { tot += s_dw[wi]; }
                dw[static_cast<size_t>(d) * k_size + k0 + k] = tot;
            }
            __syncthreads();
        }
        __syncthreads();
    }
}
// @section:end train_bwd_conv1d

// @section:begin train_bwd_embed
// Deterministic bucketed embedding backward VJP (0 ATOM/RED, fixed position-order accumulation).
template <typename Policy>
__device__ __forceinline__ void train_embed_bwd_impl(
    const float* __restrict__ dy, const int32_t* __restrict__ bucket_offsets, const int32_t* __restrict__ bucket_positions,
    // FP32_BOUNDARY(reason=training_state, proof=Deterministic bucketed embedding gradient dEmbed [V, D] in FP32; 0 ATOM/RED)
    float* __restrict__ d_embed,
    int vocab_size, int d_dim
) {
    const int v = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (v >= vocab_size) { return; }
    const int p0 = bucket_offsets[v], p1 = bucket_offsets[v + 1];
    const size_t dst = static_cast<size_t>(v) * static_cast<size_t>(d_dim);
    for (int d = tid; d < d_dim; d += Policy::kThreads) {
        float acc = 0.0f;
        for (int p = p0; p < p1; ++p) {
            acc += dy[static_cast<size_t>(bucket_positions[p]) * static_cast<size_t>(d_dim) + d];
        }
        d_embed[dst + d] = acc;
    }
}
// @section:end train_bwd_embed

}  // namespace gpu_triage_cg
