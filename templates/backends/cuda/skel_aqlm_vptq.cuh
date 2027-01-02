#pragma once
// Pure-INT Additive & Residual Multi-Codebook VQ decoders (block_elems = 128, 4 codecs total):
//   - kMode == 0 (AQLM_2CB): clamp_s8(cb0[i0] + cb1[i1])
//   - kMode == 1 (VPTQ_RES): clamp_s8(cb0[i0] + ((cb1[i1] * res_shift_num + 8) >> 4))
//   - kRate == 0 (1.5 bpw):  24 bytes / 128 weights (6 uint32_t, 16 x 12-bit codes)
//   - kRate == 1 (2.0 bpw):  32 bytes / 128 weights (8 uint32_t, 16 x 16-bit codes)
//
// Geometry: 256 threads (8 warps) per CTA = 128 output rows = one 128-element i8_ue8m7 group.
//   - Codebooks cb0[256] and cb1[256] (packed int8x4) are loaded cooperatively from aux_ptr
//     into CTA __shared__ int32_t storage (never static __constant__).
//   - k_aqlm_vptq_gemv_ue8m7<kMode, kRate>: M=1 Pure-INT __dp4a GEMV (1 warp cooperatively computes 1 row).
//   - k_aqlm_vptq_imma_ue8m7<kMode, kRate>: M>=1 Pure-INT IMMA.16832.S8 SwapAB (1 warp per 16x8 sub-tile).
//
// Guarantees:
//   - Zero CUDA_ARCH preprocessor guards, zero __restrict__ on SMEM params
//   - Zero SMEM float tiles >= 256 elems, zero FFMA inside inner K-loops
//   - <= 64 REG, 0 B stack, 0 spills, 0 LDG.E.U8, 0 early break/return before __syncthreads()

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin aqlm_vptq_common
struct AqlmVptqAcc4 {
    int32_t c0;
    int32_t c1;
    int32_t c2;
    int32_t c3;
};

struct AqlmVptqPairIdx {
    uint32_t i0;
    uint32_t i1;
};

// Branchless byte-wise saturated signed int8 addition for packed int8x4 ([-128, 127]).
__device__ __forceinline__ uint32_t aqlm_add_sat_s8x4(uint32_t a, uint32_t b) {
    const uint32_t s = __vadd4(a, b);
    const uint32_t ovf_sgn = (~(a ^ b)) & (a ^ s) & 0x80808080u;
    const uint32_t ovf_bit = ovf_sgn >> 7u;
    const uint32_t ovf_mask = ovf_bit * 0xFFu;
    const uint32_t pos_ovf_bit = ((~a) & ovf_sgn) >> 7u;
    const uint32_t sat_val = (ovf_bit << 7u) - pos_ovf_bit;
    return (s & ~ovf_mask) | sat_val;
}

// Exact integer residual composition: clamp_s8(cb0 + ((cb1 * res_shift_num + 8) >> 4)).
__device__ __forceinline__ uint32_t vptq_compose_s8x4(
    uint32_t v0,
    uint32_t v1,
    int32_t res_shift_num
) {
    const int32_t a0 = static_cast<int32_t>(static_cast<int8_t>(v0 & 0xFFu));
    const int32_t a1 = static_cast<int32_t>(static_cast<int8_t>((v0 >> 8u) & 0xFFu));
    const int32_t a2 = static_cast<int32_t>(static_cast<int8_t>((v0 >> 16u) & 0xFFu));
    const int32_t a3 = static_cast<int32_t>(static_cast<int8_t>((v0 >> 24u) & 0xFFu));
    const int32_t b0 = static_cast<int32_t>(static_cast<int8_t>(v1 & 0xFFu));
    const int32_t b1 = static_cast<int32_t>(static_cast<int8_t>((v1 >> 8u) & 0xFFu));
    const int32_t b2 = static_cast<int32_t>(static_cast<int8_t>((v1 >> 16u) & 0xFFu));
    const int32_t b3 = static_cast<int32_t>(static_cast<int8_t>((v1 >> 24u) & 0xFFu));
    const int32_t r0 = a0 + ((b0 * res_shift_num + 8) >> 4);
    const int32_t r1 = a1 + ((b1 * res_shift_num + 8) >> 4);
    const int32_t r2 = a2 + ((b2 * res_shift_num + 8) >> 4);
    const int32_t r3 = a3 + ((b3 * res_shift_num + 8) >> 4);
    return pack_s8x4_sm80(r0, r1, r2, r3);
}

template <int kMode>
__device__ __forceinline__ int32_t aqlm_vptq_compose_s8x4(
    int32_t cb0_val,
    int32_t cb1_val,
    int32_t res_shift_num
) {
    if constexpr (kMode == 0) {
        return static_cast<int32_t>(aqlm_add_sat_s8x4(
            static_cast<uint32_t>(cb0_val),
            static_cast<uint32_t>(cb1_val)
        ));
    } else {
        return static_cast<int32_t>(vptq_compose_s8x4(
            static_cast<uint32_t>(cb0_val),
            static_cast<uint32_t>(cb1_val),
            res_shift_num
        ));
    }
}

// Decode (i0, i1) codebook indices for 4-element chunk q in [0, 31] from a 128-elem block.
template <int kRate>
__device__ __forceinline__ AqlmVptqPairIdx aqlm_vptq_unpack_indices(
    uint32_t code_val,
    uint32_t v,
    uint32_t half4
) {
    if constexpr (kRate == 0) {
        const uint32_t i0_6 = code_val & 0x3Fu;
        const uint32_t i1_6 = (code_val >> 6u) & 0x3Fu;
        const uint32_t hi_bits = ((v & 1u) << 6u) | (half4 << 7u);
        return AqlmVptqPairIdx{i0_6 | hi_bits, i1_6 | hi_bits};
    } else {
        const uint32_t i0_8 = code_val & 0xFFu;
        const uint32_t i1_8 = (code_val >> 8u) & 0xFFu;
        const uint32_t flip = half4 << 7u;
        return AqlmVptqPairIdx{i0_8 ^ flip, i1_8 ^ flip};
    }
}

// Quantizes 128 floats in s_out[128] into i8_ue8m7 using a 256-thread CTA (warps 0..3 active on elems).
__device__ __forceinline__ void aqlm_vptq_flush_token_ue8m7(
    float* s_out,
    float* s_wmax4,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_idx,
    int n_dim,
    int n_groups,
    int grp_idx,
    int tid
) {
    const size_t q_row_off = static_cast<size_t>(m_idx) * static_cast<size_t>(n_dim);
    const size_t sc_row_off = static_cast<size_t>(m_idx) * static_cast<size_t>(n_groups);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = (grp_idx << 7) + tid;
    const bool valid = (tid < 128) && (col < n_dim);
    const float val = valid ? s_out[tid] : 0.0f;
    const float w_mx = warp_max_f32(fabsf(val));
    if (warp < 4 && lane == 0) {
        s_wmax4[warp] = w_mx;
    }
    __syncthreads();

    const float blk_mx = fmaxf(fmaxf(s_wmax4[0], s_wmax4[1]), fmaxf(s_wmax4[2], s_wmax4[3]));
    const uint16_t sc_bits = (blk_mx > 0.0f) ? f32_to_ue8m7(__fdividef(blk_mx, 127.0f)) : 0u;
    const float sc_f32 = ue8m7_to_f32(sc_bits);
    const float inv_sc = (sc_f32 > 0.0f) ? __fdividef(1.0f, sc_f32) : 0.0f;
    if (valid) {
        d_out_q[q_row_off + static_cast<size_t>(col)] = static_cast<int8_t>(quant_s8_one(val, inv_sc));
    }
    if (tid == 0) {
        d_out_scales[sc_row_off + static_cast<size_t>(grp_idx)] = sc_bits;
    }
    __syncthreads();
}
// @section:end aqlm_vptq_common

// @section:begin aqlm_vptq_gemv_impl
template <int kMode, int kRate, int kThreads = 256>
__device__ __forceinline__ void aqlm_vptq_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w_codes,
    const int32_t* __restrict__ aux_ptr,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t res_shift_num,
    int n_dim,
    int k_dim
) {
    constexpr int kBlkWords = (kRate == 0) ? 6 : 8;
    constexpr int kRowsPerWarp = 128 / (kThreads >> 5);
    static_assert((kRowsPerWarp & 1) == 0 && kRowsPerWarp >= 2, "aqlm_vptq_gemv requires even kRowsPerWarp");
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_idx = static_cast<int>(blockIdx.x);
    const int n_blks = k_dim >> 7;
    const int row_base = (grp_idx << 7) + warp_id * kRowsPerWarp;
    const int32_t* x_words = reinterpret_cast<const int32_t*>(x_i8);

    __shared__ int32_t s_cb0[256];
    __shared__ int32_t s_cb1[256];
    __shared__ float s_out[128];
    __shared__ float s_wmax4[4];

    // Cooperative codebook staging: coalesced 32-bit loads into SMEM (0 bank conflicts).
    if (tid < 256) {
        s_cb0[tid] = static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(aux_ptr + tid)));
        s_cb1[tid] = static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(aux_ptr + 256 + tid)));
    }
    __syncthreads();

    const uint32_t v = static_cast<uint32_t>(lane_id >> 1);
    const uint32_t half4 = static_cast<uint32_t>(lane_id & 1);
    const uint32_t bit = v * 12u;
    const uint32_t wi12 = bit >> 5u;
    const uint32_t bs12 = bit & 31u;
    const uint32_t wi12_hi = (bs12 > 20u) ? (wi12 + 1u) : wi12;
    const uint32_t wi16 = v >> 1u;
    const uint32_t sh16 = (v & 1u) << 4u;

    // 2 rows/warp simultaneously reusing x4 across both rows.
    for (int r = 0; r < kRowsPerWarp; r += 2) {
        const int n0 = row_base + r;
        const int n1 = n0 + 1;
        const bool ok0 = (n0 < n_dim);
        const bool ok1 = (n1 < n_dim);
        const uint32_t* rp0 = ok0 ? (w_codes + static_cast<size_t>(n0) * static_cast<size_t>(n_blks) * static_cast<size_t>(kBlkWords)) : w_codes;
        const uint32_t* rp1 = ok1 ? (w_codes + static_cast<size_t>(n1) * static_cast<size_t>(n_blks) * static_cast<size_t>(kBlkWords)) : w_codes;
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        for (int blk = 0; blk < n_blks; ++blk) {
            const size_t boff = static_cast<size_t>(blk) * static_cast<size_t>(kBlkWords);
            const int32_t x4 = x_words[(blk << 5) + lane_id];

            uint32_t mw0 = (ok0 && lane_id < kBlkWords) ? ldg_ef_u32(rp0 + boff + lane_id) : 0u;
            uint32_t mw1 = (ok1 && lane_id < kBlkWords) ? ldg_ef_u32(rp1 + boff + lane_id) : 0u;
            uint32_t c0, c1;
            if constexpr (kRate == 0) {
                const uint32_t lo0 = __shfl_sync(0xFFFFFFFFu, mw0, static_cast<int>(wi12));
                const uint32_t hi0 = __shfl_sync(0xFFFFFFFFu, mw0, static_cast<int>(wi12_hi));
                c0 = __funnelshift_r(lo0, (bs12 > 20u) ? hi0 : 0u, bs12) & 0xFFFu;
                const uint32_t lo1 = __shfl_sync(0xFFFFFFFFu, mw1, static_cast<int>(wi12));
                const uint32_t hi1 = __shfl_sync(0xFFFFFFFFu, mw1, static_cast<int>(wi12_hi));
                c1 = __funnelshift_r(lo1, (bs12 > 20u) ? hi1 : 0u, bs12) & 0xFFFu;
            } else {
                c0 = (__shfl_sync(0xFFFFFFFFu, mw0, static_cast<int>(wi16)) >> sh16) & 0xFFFFu;
                c1 = (__shfl_sync(0xFFFFFFFFu, mw1, static_cast<int>(wi16)) >> sh16) & 0xFFFFu;
            }
            const AqlmVptqPairIdx idx0 = aqlm_vptq_unpack_indices<kRate>(c0, v, half4);
            const int32_t w4_0 = aqlm_vptq_compose_s8x4<kMode>(s_cb0[idx0.i0], s_cb1[idx0.i1], res_shift_num);
            acc0 = dp4a_s8(w4_0, x4, acc0);

            const AqlmVptqPairIdx idx1 = aqlm_vptq_unpack_indices<kRate>(c1, v, half4);
            const int32_t w4_1 = aqlm_vptq_compose_s8x4<kMode>(s_cb0[idx1.i0], s_cb1[idx1.i1], res_shift_num);
            acc1 = dp4a_s8(w4_1, x4, acc1);
        }
        acc0 = warp_sum_i32(acc0);
        acc1 = warp_sum_i32(acc1);
        if (lane_id == 0) {
            s_out[warp_id * kRowsPerWarp + r] = ok0 ? (static_cast<float>(acc0) * row_scales[n0] * x_sc) : 0.0f;
            s_out[warp_id * kRowsPerWarp + r + 1] = ok1 ? (static_cast<float>(acc1) * row_scales[n1] * x_sc) : 0.0f;
        }
    }
    __syncthreads();
    aqlm_vptq_flush_token_ue8m7(s_out, s_wmax4, d_out_q, d_out_scales, 0, n_dim, (n_dim + 127) >> 7, grp_idx, tid);
}
// @section:end aqlm_vptq_gemv_impl

// @section:begin aqlm_vptq_gemv
// M=1 Pure-INT __dp4a GEMV emitting i8_ue8m7.
// 8 warps x 16 rows = 128 output rows per CTA. Each warp cooperatively processes 128 weights/step.
// Codebooks live in CTA __shared__ int32_t s_cb0[256], s_cb1[256] (loaded once before K-loop).
// Grid: (ceil(n_dim / 128)), Block: 256 (8 warps).
template <int kMode, int kRate>
__global__ __launch_bounds__(256, 4) void k_aqlm_vptq_gemv_ue8m7(
    const uint32_t* __restrict__ w_codes,
    const int32_t* __restrict__ aux_ptr,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int32_t res_shift_num,
    int n_dim,
    int k_dim
) {
    aqlm_vptq_gemv_ue8m7_impl<kMode, kRate>(
        w_codes, aux_ptr, row_scales, x_i8, d_out_q, d_out_scales, x_sc, res_shift_num, n_dim, k_dim
    );
}
// @section:end aqlm_vptq_gemv

// @section:begin aqlm_vptq_imma_impl
template <int kRate>
__device__ __forceinline__ AqlmVptqPairIdx aqlm_vptq_read_smem_indices(
    const uint32_t* blk_ptr,
    uint32_t row_swz,
    uint32_t q
) {
    const uint32_t v = q >> 1u;
    const uint32_t half4 = q & 1u;
    uint32_t code_val;
    if constexpr (kRate == 0) {
        const uint32_t bit = v * 12u;
        const uint32_t wi = bit >> 5u;
        const uint32_t bs = bit & 31u;
        const uint32_t lo = blk_ptr[wi];
        const uint32_t hi = (bs > 20u) ? blk_ptr[wi + 1u] : 0u;
        code_val = __funnelshift_r(lo, hi, bs) & 0xFFFu;
    } else {
        const uint32_t wi = (v >> 1u) ^ row_swz;
        const uint32_t sh = (v & 1u) << 4u;
        code_val = (blk_ptr[wi] >> sh) & 0xFFFFu;
    }
    return aqlm_vptq_unpack_indices<kRate>(code_val, v, half4);
}

template <int kMode, int kRate>
__device__ __forceinline__ uint32_t aqlm_vptq_decode_smem_word(
    const uint32_t* s_blk_row,
    uint32_t row_swz,
    int32_t* s_cb0,
    int32_t* s_cb1,
    uint32_t q_idx,
    int32_t res_shift_num
) {
    const AqlmVptqPairIdx idx = aqlm_vptq_read_smem_indices<kRate>(s_blk_row, row_swz, q_idx);
    return static_cast<uint32_t>(aqlm_vptq_compose_s8x4<kMode>(
        s_cb0[idx.i0],
        s_cb1[idx.i1],
        res_shift_num
    ));
}

template <int kRate, int kBlkWords, int kLaneW>
__device__ __forceinline__ void aqlm_vptq_load_blk16_warp(
    uint32_t* s_blk_warp,
    const uint32_t* __restrict__ w_codes,
    int row_base,
    int n_dim,
    int n_blks,
    int blk_idx,
    int lane_id
) {
    // 0-BC on BOTH store and read: kRate==0 contiguous 6-word rows (gcd(6,16)=2 -> 8 distinct banks),
    // kRate==1 XOR-swizzled 8-word rows (c ^ (r & 7) -> 32 distinct banks on store, 8 distinct on read).
#pragma unroll
    for (int wi = 0; wi < kLaneW; ++wi) {
        const int idx = lane_id + (wi << 5);
        const int r = idx / kBlkWords;
        const int c = idx - r * kBlkWords;
        const int n_r = row_base + r;
        const uint32_t v = (n_r < n_dim)
            ? w_codes[(static_cast<size_t>(n_r) * static_cast<size_t>(n_blks)
                + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kBlkWords)
                + static_cast<size_t>(c)]
            : 0u;
        if constexpr (kRate == 0) {
            s_blk_warp[idx] = v;
        } else {
            s_blk_warp[(r << 3) | (c ^ (r & 7))] = v;
        }
    }
}

template <int kMode, int kRate, int kMTiles = 1>
__device__ __forceinline__ void aqlm_vptq_imma_ue8m7_impl(
    const uint32_t* __restrict__ w_codes,
    const int32_t* __restrict__ aux_ptr,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t res_shift_num,
    int m_dim,
    int n_dim,
    int k_dim
) {
    using G = R9TileGeom<kMTiles>;
    constexpr int kBlkWords = (kRate == 0) ? 6 : 8;
    constexpr int kLaneW = (16 * kBlkWords) >> 5;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, g_row = lane >> 2, g_col = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * G::kBm, k_u4 = k_dim >> 4;
    const int n_blks = k_dim >> 7, n_k64 = n_blks << 1;
    const int row_base = (static_cast<int>(blockIdx.x) << 7) + (wid << 4);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);

    // BK=64 2-stage cp.async s_x + ldmatrix.x4 + 0-BC double-buffered s_blk + flattened DRF-clean K64 loop.
    __shared__ int32_t s_cb0[256];
    __shared__ int32_t s_cb1[256];
    __shared__ uint32_t s_blk[2][8][16 * kBlkWords];
    alignas(64) __shared__ uint4 s_x[2][G::kXStageU4];

    s_cb0[tid] = aux_ptr[tid];
    s_cb1[tid] = aux_ptr[256 + tid];
    if (n_k64 > 0) {
        r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, 256>(s_x[0], x_u4, m_base, m_dim, 0, k_u4, tid);
        cp_async_commit();
        aqlm_vptq_load_blk16_warp<kRate, kBlkWords, kLaneW>(s_blk[0][wid], w_codes, row_base, n_dim, n_blks, 0, lane);
    }
    cp_async_wait_group<0>();
    __syncthreads();

    int32_t acc[kMTiles][4];
    r9_zero_acc<kMTiles>(acc);

    const uint32_t s_x_ld0 = r9_x_ldsm_base(s_x[0], lane);
    const uint32_t row_swz = static_cast<uint32_t>(g_row & 7);

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int blk_idx = k64 >> 1, half_b = k64 & 1, cur_b = blk_idx & 1, nxt_b = cur_b ^ 1;
        const uint32_t sx_cur = r9_begin_k64_step<kMTiles, 256>(s_x, x_u4, s_x_ld0, m_base, m_dim, k64, n_k64, k_u4, tid);
        if (half_b == 0 && (blk_idx + 1) < n_blks) {
            aqlm_vptq_load_blk16_warp<kRate, kBlkWords, kLaneW>(s_blk[nxt_b][wid], w_codes, row_base, n_dim, n_blks, blk_idx + 1, lane);
        }

        const uint32_t* row_lo_ptr = s_blk[cur_b][wid] + g_row * kBlkWords;
        const uint32_t* row_hi_ptr = s_blk[cur_b][wid] + (g_row + 8) * kBlkWords;
#pragma unroll 1
        for (int sb_i = 0; sb_i < 2; ++sb_i) {
            const int ks = (half_b << 1) + sb_i;
            const uint32_t q_lo = static_cast<uint32_t>((ks << 3) + g_col);
            const uint32_t q_hi = q_lo + 4u;
            const uint32_t fa0 = aqlm_vptq_decode_smem_word<kMode, kRate>(row_lo_ptr, row_swz, s_cb0, s_cb1, q_lo, res_shift_num);
            const uint32_t fa1 = aqlm_vptq_decode_smem_word<kMode, kRate>(row_hi_ptr, row_swz, s_cb0, s_cb1, q_lo, res_shift_num);
            const uint32_t fa2 = aqlm_vptq_decode_smem_word<kMode, kRate>(row_lo_ptr, row_swz, s_cb0, s_cb1, q_hi, res_shift_num);
            const uint32_t fa3 = aqlm_vptq_decode_smem_word<kMode, kRate>(row_hi_ptr, row_swz, s_cb0, s_cb1, q_hi, res_shift_num);
            r9_mma_k32_ldsm_x4<kMTiles>(acc, fa0, fa1, fa2, fa3, sx_cur, sb_i ? 32u : 0u);
        }
        cp_async_wait_group<0>();
        __syncthreads();
    }
    r9_imma_epilogue_256_ue8m7<kMTiles>(acc, &s_x[0][0], row_scales, x_scales, d_out_q, d_out_scales, m_dim, n_dim);
}
// @section:end aqlm_vptq_imma_impl

// @section:begin aqlm_vptq_imma
// M>=1 Pure-INT IMMA.16832.S8 SwapAB emitting i8_ue8m7 (8 warps x 16x8 = 128 output rows per CTA).
// Outer loop stages 16x128 raw packed codes per warp once per block (coalesced), inner loop decodes
// straight to IMMA A-fragment registers with 2-stage XOR-swizzled s_x ping-pong.
// Grid: (ceil(n_dim / 128), ceil(m_dim / 8)), Block: 256 (8 warps).
template <int kMode, int kRate>
__global__ __launch_bounds__(256, 4) void k_aqlm_vptq_imma_ue8m7(
    const uint32_t* __restrict__ w_codes,
    const int32_t* __restrict__ aux_ptr,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int32_t res_shift_num,
    int m_dim,
    int n_dim,
    int k_dim
) {
    aqlm_vptq_imma_ue8m7_impl<kMode, kRate>(
        w_codes, aux_ptr, row_scales, x_i8, x_scales, d_out_q, d_out_scales, res_shift_num, m_dim, n_dim, k_dim
    );
}
// @section:end aqlm_vptq_imma

} // namespace gpu_triage_cg
