#pragma once
// Pure-INT QTIP trellis decoders (16x16 tiles, 2/3/4 bpw, 9 codecs total):
//   - kFamily == 0 (HYB):         L=16 bitshift window -> 2D Gaussian-shaped int8x2 (Irwin-Hall order-4, 0 SMEM LUT)
//   - kFamily == 1 (3INST):       LUT-free 3-instruction bitshift hash -> int8x2
//   - kFamily == 2 (XOR_TRELLIS): XOR-folded trellis + per-tile sign decorrelation (CG_BASIS_NONE, no runtime FWHT)
//
// Geometry: 256 threads (8 warps) per CTA = 8 TILE_16X16 rows = one 128-element i8_ue8m7 output group.
//   - k_qtip_trellis_gemv_ue8m7<kFamily, kBpw>: M=1 Pure-INT __dp4a GEMV (1 warp per 16-row tile-row)
//   - k_qtip_trellis_imma_ue8m7<kFamily, kBpw>: M>=1 Pure-INT IMMA.16832.S8 SwapAB (1 warp per 16x8 sub-tile, 0 BC)
//
// Guarantees:
//   - Zero CUDA_ARCH preprocessor guards, zero __restrict__ on SMEM params
//   - Zero SMEM float tiles >= 256 elems, zero FFMA inside inner K-loops
//   - <= 64 REG, 0 B stack, 0 spills, 0 LDG.E.U8, 0 early break/return before __syncthreads()

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin qtip_trellis_common
struct QtipAcc4 {
    int32_t c0;
    int32_t c1;
    int32_t c2;
    int32_t c3;
};

template <int kBpw>
__device__ __forceinline__ void qtip_state16_pos(int step, uint32_t& w_idx, uint32_t& w_sh) {
    constexpr uint32_t kTileBits = static_cast<uint32_t>(kBpw) * 256u;
    const uint32_t bit_end = static_cast<uint32_t>(step + 1) * static_cast<uint32_t>(kBpw) * 2u;
    uint32_t bit_start = bit_end + kTileBits - 16u;
    if (bit_start >= kTileBits) {
        bit_start -= kTileBits;
    }
    w_idx = bit_start >> 5u;
    w_sh = bit_start & 31u;
}

__device__ __forceinline__ uint32_t qtip_bsum64(uint32_t p) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, 0x40404040, 0;" : "=r"(d) : "r"(p));
    return d;
}

template <int kFamily>
__device__ __forceinline__ uint32_t qtip_decode_pair_s8x2(
    uint32_t state16,
    uint32_t tile_idx,
    int step
) {
    if constexpr (kFamily == 0) {
        // HYB: L=16 bitshift state -> 2D Gaussian-shaped pair via order-4 Irwin-Hall byte sums (0 SMEM LUT, 0 SHR >> 2).
        const uint32_t h0 = state16 * 0x45D9F3Bu;
        const uint32_t h1 = (state16 ^ (state16 >> 8u)) * 0x27D4EB2Du;
        int32_t v0 = static_cast<int32_t>(qtip_bsum64(h0)) - 32512;
        int32_t v1 = static_cast<int32_t>(qtip_bsum64(h1)) - 32512;
        v0 = (v0 > 32512) ? 32512 : v0;
        v1 = (v1 > 32512) ? 32512 : v1;
        return __byte_perm(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), 0x0051u);
    } else if constexpr (kFamily == 1) {
        // 3INST: LUT-free 3-instruction bitshift hash (mul -> xor-shr -> bias via __vsub4, 0 clamp needed for [-127, 127]).
        uint32_t h = state16 * 0x3C6EF372u;
        h ^= (h >> 13u);
        const int32_t q0 = max(-127, static_cast<int32_t>((h >> 16u) & 0xFFu) - 128);
        const int32_t q1 = max(-127, static_cast<int32_t>((h >> 24u) & 0xFFu) - 128);
        return __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
    } else {
        // XOR_TRELLIS: XOR-folded state + per-tile deterministic sign decorrelation (CG_BASIS_NONE, 0 SHR >> 2).
        const uint32_t s_fold = (state16 ^ ((state16 >> 4u) & 0x0FFFu) ^ ((tile_idx * 0x27D4EB2Du) >> 16u)) & 0xFFFFu;
        const uint32_t h = s_fold * 0x83DCD12Du;
        const int32_t m0 = (static_cast<int32_t>(qtip_bsum64(h)) - 32512) >> 8;
        const int32_t m1 = (static_cast<int32_t>(qtip_bsum64(h ^ 0x5A3C96E1u)) - 32512) >> 8;
        const uint32_t flip = tile_idx ^ static_cast<uint32_t>(step);
        const int32_t q0 = ((flip & 1u) != 0u) ? -m0 : m0;
        const int32_t q1 = (((flip ^ (tile_idx >> 1u)) & 1u) != 0u) ? -m1 : m1;
        return __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
    }
}

__device__ __forceinline__ int8_t qtip_round_clamp_i8(float x) {
    const float c = fminf(fmaxf(x, -127.0f), 127.0f);
    return static_cast<int8_t>(__float_as_int(c + 12582912.0f) - 0x4B400000);
}

__device__ __forceinline__ float qtip_warp_max_f32(float mx) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
    return mx;
}

// Quantizes 128 floats in s_out[128] into i8_ue8m7 using a 256-thread (8-warp) CTA.
__device__ __forceinline__ void qtip_store_group128_ue8m7(
    float* s_out,
    float* s_wmax8,
    int8_t* __restrict__ out_q_row,
    uint16_t* __restrict__ out_sc_row,
    int grp_idx,
    int n_dim,
    int tid
) {
    const int w = tid >> 5;
    const int l = tid & 31;
    const bool active_elem = (tid < 128);
    const int col_out = (grp_idx << 7) + tid;
    const bool in_bounds = active_elem && (col_out < n_dim);
    const float val = in_bounds ? s_out[tid] : 0.0f;
    const float mx = qtip_warp_max_f32(fabsf(val));
    if (l == 0 && w < 4) {
        s_wmax8[w] = mx;
    }
    __syncthreads();

    float blk_mx = (l < 4) ? s_wmax8[l] : 0.0f;
    blk_mx = fmaxf(blk_mx, __shfl_xor_sync(0xFFFFFFFFu, blk_mx, 2));
    blk_mx = fmaxf(blk_mx, __shfl_xor_sync(0xFFFFFFFFu, blk_mx, 1));
    blk_mx = __shfl_sync(0xFFFFFFFFu, blk_mx, 0);

    const uint16_t sc_bits = (blk_mx > 0.0f) ? f32_to_ue8m7(__fdividef(blk_mx, 127.0f)) : 0u;
    const float sc_val = ue8m7_to_f32(sc_bits);
    const float inv_sc = (sc_val > 0.0f) ? __fdividef(1.0f, sc_val) : 0.0f;
    if (in_bounds) {
        out_q_row[col_out] = qtip_round_clamp_i8(val * inv_sc);
    }
    if (tid == 0) {
        out_sc_row[grp_idx] = sc_bits;
    }
    __syncthreads();
}
template <int kFamily, int kBpw>
__device__ __forceinline__ uint32_t qtip_decode_s8x4_shfl(
    uint32_t t_reg,
    uint32_t tile_idx,
    int in_row,
    int g
) {
    constexpr uint32_t kTileWords = static_cast<uint32_t>(kBpw) * 8u;
    const int s0 = (in_row << 3) + (g << 1);
    uint32_t w_idx = 0u, w_sh = 0u;
    qtip_state16_pos<kBpw>(s0, w_idx, w_sh);
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, t_reg, static_cast<int>(w_idx));
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, t_reg, static_cast<int>((w_idx + 1u == kTileWords) ? 0u : (w_idx + 1u)));
    const uint32_t win = __funnelshift_r(w0, w1, w_sh);
    const uint32_t p0 = qtip_decode_pair_s8x2<kFamily>(win & 0xFFFFu, tile_idx, s0);
    const uint32_t p1 = qtip_decode_pair_s8x2<kFamily>((win >> static_cast<uint32_t>(kBpw * 2)) & 0xFFFFu, tile_idx, s0 + 1);
    return __byte_perm(p0, p1, 0x5410u);
}
// @section:end qtip_trellis_common

// @section:begin qtip_trellis_gemv_impl

template <int kFamily, int kBpw, int kThreads = 256>
__device__ __forceinline__ void qtip_trellis_gemv_ue8m7_impl(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim
) {
    constexpr int kTileWords = kBpw * 8;
    constexpr int kSplitK = kThreads >> 8;
    static_assert(kSplitK >= 1 && (kThreads == 256 * kSplitK), "qtip_trellis_gemv requires kThreads in {256,512,1024}");
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_w = warp_id & 7;
    const int k_part = warp_id >> 3;
    const int grp_idx = static_cast<int>(blockIdx.x);
    const int tile_row = (grp_idx << 3) + tile_w;
    const int k_tiles = k_dim >> 4;
    const int in_r = lane_id >> 1;
    const int g0 = (lane_id & 1) << 1;
    const int g1 = g0 + 1;
    const int n_row = (tile_row << 4) + in_r;
    const int n_tile_rows = (n_dim + 15) >> 4;
    const bool valid_tr = (tile_row < n_tile_rows);
    const int32_t* x_words = reinterpret_cast<const int32_t*>(x_i8);

    // Pure warp-register tile staging via __shfl_sync: 100% coalesced LDG.E.EF, 0 BC, 0 BAR.SYNC in K-loop!
    __shared__ int32_t s_part[kSplitK][128];
    __shared__ float s_out[128];
    __shared__ float s_wmax8[8];

    const size_t row_tile_base = valid_tr ? (static_cast<size_t>(tile_row) * static_cast<size_t>(k_tiles)) : 0u;
    int32_t acc_row = 0;
    for (int tk = k_part; tk < k_tiles; tk += kSplitK) {
        const uint32_t t_idx = static_cast<uint32_t>(row_tile_base + static_cast<size_t>(tk));
        const uint32_t t_reg = (valid_tr && lane_id < kTileWords)
            ? ldg_ef_u32(w_tiles + static_cast<size_t>(t_idx) * static_cast<size_t>(kTileWords) + static_cast<size_t>(lane_id))
            : 0u;
        const int32_t w4_0 = static_cast<int32_t>(qtip_decode_s8x4_shfl<kFamily, kBpw>(t_reg, t_idx, in_r, g0));
        const int32_t w4_1 = static_cast<int32_t>(qtip_decode_s8x4_shfl<kFamily, kBpw>(t_reg, t_idx, in_r, g1));
        if (valid_tr && n_row < n_dim) {
            acc_row = dp4a_s8(w4_0, x_words[(tk << 2) + g0], acc_row);
            acc_row = dp4a_s8(w4_1, x_words[(tk << 2) + g1], acc_row);
        }
    }
    acc_row += __shfl_xor_sync(0xFFFFFFFFu, acc_row, 1);
    if constexpr (kSplitK == 1) {
        if ((lane_id & 1) == 0) {
            s_out[(tile_w << 4) + in_r] = (valid_tr && n_row < n_dim)
                ? (static_cast<float>(acc_row) * row_scales[n_row] * x_sc)
                : 0.0f;
        }
        __syncthreads();
    } else {
        if ((lane_id & 1) == 0) {
            s_part[k_part][(tile_w << 4) + in_r] = (valid_tr && n_row < n_dim) ? acc_row : 0;
        }
        __syncthreads();
        if (tid < 128) {
            int32_t sum = 0;
#pragma unroll
            for (int p = 0; p < kSplitK; ++p) sum += s_part[p][tid];
            const int g_row = (grp_idx << 7) + tid;
            s_out[tid] = (g_row < n_dim) ? (static_cast<float>(sum) * row_scales[g_row] * x_sc) : 0.0f;
        }
        __syncthreads();
    }
    qtip_store_group128_ue8m7(s_out, s_wmax8, d_out_q, d_out_scales, grp_idx, n_dim, tid);
}
// @section:end qtip_trellis_gemv_impl

// @section:begin qtip_trellis_gemv
// M=1 Pure-INT __dp4a GEMV emitting i8_ue8m7 (1 warp owns 1 exact 16-row TILE_16X16 row, 1x coalesced load/tile).
// Grid: (ceil(n_dim / 128)), Block: 256 (8 warps).
template <int kFamily, int kBpw>
__global__ __launch_bounds__(256, 4) void k_qtip_trellis_gemv_ue8m7(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float x_sc,
    int n_dim,
    int k_dim
) {
    qtip_trellis_gemv_ue8m7_impl<kFamily, kBpw>(w_tiles, row_scales, x_i8, d_out_q, d_out_scales, x_sc, n_dim, k_dim);
}
// @section:end qtip_trellis_gemv

// @section:begin qtip_trellis_imma_impl
template <int kFamily, int kBpw, int kMTiles = 1>
__device__ __forceinline__ void qtip_trellis_imma_ue8m7_impl(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    using G = R9TileGeom<kMTiles>;
    constexpr int kTileWords = kBpw * 8;
    const int m_base = static_cast<int>(blockIdx.y) * G::kBm;
    const int n_tile_rows = (n_dim + 15) >> 4;
    const int k_tiles = k_dim >> 4;
    const int k_u4 = k_dim >> 4;
    const int n_steps64 = (k_dim + 63) >> 6;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int grp_idx = static_cast<int>(blockIdx.x);
    const int lane_id = tid & 31;
    const int tile_row = (grp_idx << 3) | warp_id;
    const int g_row = lane_id >> 2;
    const int g_col = lane_id & 3;
    const bool valid_tr = (tile_row < n_tile_rows);
    const bool r0_ok = valid_tr && (((tile_row << 4) + g_row) < n_dim);
    const bool r1_ok = valid_tr && (((tile_row << 4) + g_row + 8) < n_dim);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);
    const size_t row_base_tk0 = valid_tr ? (static_cast<size_t>(tile_row) * static_cast<size_t>(k_tiles)) : 0u;

    // BK=64 2-stage cp.async s_x + ldmatrix.x4 + register-prefetched W + 0-BC XOR-swizzled 8-warp epilogue.
    alignas(64) __shared__ uint4 s_x[2][G::kXStageU4];

    int32_t acc[kMTiles][4];
    r9_zero_acc<kMTiles>(acc);

    uint32_t t0_reg = 0u, t1_reg = 0u;
    if (n_steps64 > 0) {
        r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, 256>(s_x[0], x_u4, m_base, m_dim, 0, k_u4, tid);
        cp_async_commit();
        const uint32_t* t_src0 = w_tiles + row_base_tk0 * static_cast<size_t>(kTileWords);
        if (valid_tr && lane_id < kTileWords) {
            t0_reg = t_src0[lane_id];
            t1_reg = t_src0[kTileWords + lane_id];
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    const uint32_t s_x_ld0 = r9_x_ldsm_base(s_x[0], lane_id);

    for (int step = 0; step < n_steps64; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const uint32_t sx_cur = s_x_ld0 + static_cast<uint32_t>(cur * G::kXStageU4 * 16);
        const bool has_sb1 = ((step << 6) + 32) < k_dim;
        const bool has_nxt = (step + 1) < n_steps64;

        // sb=0: decode prefetched tiles (0, 1) while issuing cp.async for next X stage & prefetching sb=1 tiles (2, 3).
        const uint32_t t0_idx0 = static_cast<uint32_t>(row_base_tk0 + static_cast<size_t>(step << 2));
        const uint32_t t1_idx0 = t0_idx0 + 1u;
        const uint32_t w00 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t0_reg, t0_idx0, g_row, g_col);
        const uint32_t w01 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t0_reg, t0_idx0, g_row + 8, g_col);
        const uint32_t w10 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t1_reg, t1_idx0, g_row, g_col);
        const uint32_t w11 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t1_reg, t1_idx0, g_row + 8, g_col);
        const uint32_t fa0 = r0_ok ? w00 : 0u;
        const uint32_t fa1 = r1_ok ? w01 : 0u;
        const uint32_t fa2 = r0_ok ? w10 : 0u;
        const uint32_t fa3 = r1_ok ? w11 : 0u;

        if (has_nxt) {
            r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, 256>(s_x[nxt], x_u4, m_base, m_dim, (step + 1) << 2, k_u4, tid);
            cp_async_commit();
        }
        uint32_t t2_reg = 0u, t3_reg = 0u;
        if (has_sb1 && valid_tr && lane_id < kTileWords) {
            const uint32_t* t_src1 = w_tiles + (row_base_tk0 + static_cast<size_t>((step << 2) + 2)) * static_cast<size_t>(kTileWords);
            t2_reg = t_src1[lane_id];
            t3_reg = t_src1[kTileWords + lane_id];
        }

        r9_mma_k32_ldsm_x4<kMTiles>(acc, fa0, fa1, fa2, fa3, sx_cur, 0u);

        // sb=1: decode prefetched tiles (2, 3) while prefetching next step's tiles (0, 1) behind 16 IMMAs!
        if (has_sb1) {
            const uint32_t t0_idx1 = t0_idx0 + 2u;
            const uint32_t t1_idx1 = t0_idx0 + 3u;
            const uint32_t v00 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t2_reg, t0_idx1, g_row, g_col);
            const uint32_t v01 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t2_reg, t0_idx1, g_row + 8, g_col);
            const uint32_t v10 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t3_reg, t1_idx1, g_row, g_col);
            const uint32_t v11 = qtip_decode_s8x4_shfl<kFamily, kBpw>(t3_reg, t1_idx1, g_row + 8, g_col);
            const uint32_t fb_a0 = r0_ok ? v00 : 0u;
            const uint32_t fb_a1 = r1_ok ? v01 : 0u;
            const uint32_t fb_a2 = r0_ok ? v10 : 0u;
            const uint32_t fb_a3 = r1_ok ? v11 : 0u;

            if (has_nxt && valid_tr && lane_id < kTileWords) {
                const uint32_t* t_src_n = w_tiles + (row_base_tk0 + static_cast<size_t>((step + 1) << 2)) * static_cast<size_t>(kTileWords);
                t0_reg = t_src_n[lane_id];
                t1_reg = t_src_n[kTileWords + lane_id];
            }

            r9_mma_k32_ldsm_x4<kMTiles>(acc, fb_a0, fb_a1, fb_a2, fb_a3, sx_cur, 32u);
        }
        if (has_nxt) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    r9_imma_epilogue_8w_ue8m7<kMTiles, 256>(
        acc, acc, reinterpret_cast<float*>(&s_x[0][0]), row_scales, x_scales, d_out_q, d_out_scales, 1.0f, m_dim, n_dim);
}
// @section:end qtip_trellis_imma_impl

// @section:begin qtip_trellis_imma
// M>=1 Pure-INT IMMA.16832.S8 SwapAB emitting i8_ue8m7 (8 warps x 16x8 = 128 output rows per CTA).
// Grid: (ceil(n_dim / 128), ceil(m_dim / 8)), Block: 256 (8 warps).
template <int kFamily, int kBpw>
__global__ __launch_bounds__(256, 4) void k_qtip_trellis_imma_ue8m7(
    const uint32_t* __restrict__ w_tiles,
    const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_dim,
    int n_dim,
    int k_dim
) {
    qtip_trellis_imma_ue8m7_impl<kFamily, kBpw>(
        w_tiles, row_scales, x_i8, x_scales, d_out_q, d_out_scales, m_dim, n_dim, k_dim
    );
}
// @section:end qtip_trellis_imma

} // namespace gpu_triage_cg
