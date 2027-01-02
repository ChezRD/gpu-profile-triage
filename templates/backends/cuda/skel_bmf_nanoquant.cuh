#pragma once
// Cross-rung Sub-1-bit Binary Matrix Factorization (BMF) inference skeleton (0.5-1.25 bpw).
// Computes exact bit-sliced dot products Y = alpha * U_r (V_r X_i8) compatible 1:1 with
// uint32_t bitplanes produced by skel_encode_lattice_bmf.cuh (bit=1 -> +1, bit=0 -> -1).
//
// Zero CUDA_ARCH preprocessor guards: ISA selection is strictly via compile-time template enum kIsaMode:
//   0 = SWAR_POPC       (sm_61, sm_70, sm_100a, sm_120a; zero BMMA instructions)
//   1 = BMMA_88128_XOR  (sm_75; native mma.sync.aligned.m8n8k128.xor.popc)
//   2 = BMMA_168256_XOR (sm_80, sm_86, sm_89; native mma.sync.aligned.m16n8k256.xor.popc)
//   3 = BMMA_168256_AND (sm_90a; native mma.sync.aligned.m16n8k256.and.popc, zero BMMA.*XOR)
//
// Emits pure-INT i8_ue8m7 outputs (y_q + y_sc_ue8m7) for both M=1 GEMV and M>=16 tiled inference.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin bmf_common
__device__ __forceinline__ int32_t bmf_warp_sum_i32(int32_t v) {
#pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, step);
    }
    return v;
}

__device__ __forceinline__ int32_t bmf_u_sign(const uint32_t* __restrict__ u_bits_tile, int n_local, int rank, int t) {
    const int bit_idx = n_local * rank + t;
    const uint32_t w = u_bits_tile[bit_idx >> 5];
    return (((w >> (bit_idx & 31)) & 1u) != 0u) ? 1 : -1;
}

__device__ __forceinline__ void bmf_mma_m8n8k128_xor_popc(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1}, {%2}, {%3}, {%4,%5};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(d0), "r"(d1)
    );
}

template <bool kUseAnd>
__device__ __forceinline__ void bmf_mma_m16n8k256_popc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    if constexpr (kUseAnd) {
        asm volatile(
            "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(d0), "r"(d1), "r"(d2), "r"(d3)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(d0), "r"(d1), "r"(d2), "r"(d3)
        );
    }
}

__device__ __forceinline__ int32_t bmf_swar_weighted_dot(
    const uint32_t* __restrict__ vb_row,
    const uint32_t* __restrict__ x_bits,
    size_t x_row_base,
    int k_words,
    int k_words_pad,
    int lane_start,
    int lane_stride,
    int32_t& popc_v_out
) {
    int32_t weighted = 0;
    const size_t kp = static_cast<size_t>(k_words_pad);
    for (int b = 0; b < 8; ++b) {
        const size_t x_plane = x_row_base + static_cast<size_t>(b) * kp;
        int32_t bd = 0;
        for (int kw = lane_start; kw < k_words; kw += lane_stride) {
            bd += 2 * __popc(~(vb_row[kw] ^ x_bits[x_plane + static_cast<size_t>(kw)])) - 32;
        }
        weighted += (b < 7) ? (bd << b) : -(bd << 7);
    }
    int32_t popc_v = 0;
    for (int kw = lane_start; kw < k_words; kw += lane_stride) {
        popc_v += __popc(vb_row[kw]);
    }
    popc_v_out = popc_v;
    return weighted;
}

__device__ __forceinline__ int32_t bmf_reduce_bplanes_z(int32_t acc, int32_t bsum_v) {
#pragma unroll
    for (int step = 4; step <= 16; step <<= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, step);
    }
    return (acc - bsum_v) >> 1;
}

__device__ __forceinline__ void bmf_fetch_bsum_v_pair(
    int32_t popc_v_grp, int t0, int t1, int32_t k_pad,
    int32_t& pv0, int32_t& pv1, int32_t& bsum_v0, int32_t& bsum_v1
) {
    popc_v_grp += __shfl_xor_sync(0xFFFFFFFFu, popc_v_grp, 1);
    popc_v_grp += __shfl_xor_sync(0xFFFFFFFFu, popc_v_grp, 2);
    pv0 = __shfl_sync(0xFFFFFFFFu, popc_v_grp, t0 << 2);
    pv1 = __shfl_sync(0xFFFFFFFFu, popc_v_grp, t1 << 2);
    bsum_v0 = (pv0 << 1) - k_pad;
    bsum_v1 = (pv1 << 1) - k_pad;
}

__device__ __forceinline__ int32_t bmf_reduce_rank_y(int32_t yp) {
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 1);
    yp += __shfl_xor_sync(0xFFFFFFFFu, yp, 2);
    return yp;
}

__device__ __forceinline__ void bmf_emit_tile_y_row(
    const uint32_t* __restrict__ u_bits_tile,
    int32_t* __restrict__ y_int_out,
    int m,
    int n_out,
    int n_base,
    int n_local,
    int rank,
    int lane,
    int t0,
    int t1,
    int32_t z0,
    int32_t z1
) {
    const int32_t u0 = (t0 < rank) ? bmf_u_sign(u_bits_tile, n_local, rank, t0) : 0;
    const int32_t u1 = (t1 < rank) ? bmf_u_sign(u_bits_tile, n_local, rank, t1) : 0;
    const int32_t y_val = bmf_reduce_rank_y(u0 * z0 + u1 * z1);
    if (lane == 0) {
        y_int_out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(n_base + n_local)] = y_val;
    }
}
// @section:end bmf_common

// @section:begin bmf_bitpack_x_impl
template <int kThreads>
__device__ __forceinline__ void bmf_bitpack_x_impl(
    const uint32_t* __restrict__ x_i8_u32,
    uint32_t* __restrict__ x_bits_out,
    int m_tokens,
    int k_cols,
    int k_words_pad
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_cta = tid >> 5;
    const int global_warp = static_cast<int>(blockIdx.x) * kWarps + warp_in_cta;
    const int groups_per_row = (k_words_pad + 3) >> 2;
    const int m = global_warp / groups_per_row;
    const int grp = global_warp - m * groups_per_row;
    if (m >= m_tokens) {
        return;
    }

    const int kw_base = grp << 2;
    const int k_u32 = k_cols >> 2;
    const int load_idx = (kw_base << 3) + lane;
    const uint32_t w = (load_idx < k_u32)
        ? x_i8_u32[static_cast<size_t>(m) * static_cast<size_t>(k_u32) + static_cast<size_t>(load_idx)]
        : 0u;

    const int byte_sel = lane & 3;
    const int base_src = lane >> 2;
    const uint32_t xv0 = (__shfl_sync(0xFFFFFFFFu, w, base_src) >> (byte_sel << 3)) & 0xFFu;
    const uint32_t xv1 = (__shfl_sync(0xFFFFFFFFu, w, base_src + 8) >> (byte_sel << 3)) & 0xFFu;
    const uint32_t xv2 = (__shfl_sync(0xFFFFFFFFu, w, base_src + 16) >> (byte_sel << 3)) & 0xFFu;
    const uint32_t xv3 = (__shfl_sync(0xFFFFFFFFu, w, base_src + 24) >> (byte_sel << 3)) & 0xFFu;

    const size_t row_base = static_cast<size_t>(m) * 8u * static_cast<size_t>(k_words_pad);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const uint32_t mask = 1u << b;
        const uint32_t bp0 = __ballot_sync(0xFFFFFFFFu, (xv0 & mask) != 0u);
        const uint32_t bp1 = __ballot_sync(0xFFFFFFFFu, (xv1 & mask) != 0u);
        const uint32_t bp2 = __ballot_sync(0xFFFFFFFFu, (xv2 & mask) != 0u);
        const uint32_t bp3 = __ballot_sync(0xFFFFFFFFu, (xv3 & mask) != 0u);
        if (lane < 4) {
            const int kw = kw_base + lane;
            if (kw < k_words_pad) {
                const uint32_t bp = (lane == 0) ? bp0 : (lane == 1) ? bp1 : (lane == 2) ? bp2 : bp3;
                x_bits_out[row_base + static_cast<size_t>(b) * static_cast<size_t>(k_words_pad) + static_cast<size_t>(kw)] = bp;
            }
        }
    }
}
// @section:end bmf_bitpack_x_impl

// @section:begin bmf_bitpack_x
// Packs int8 activations [m_tokens, k_cols] into 8 two's-complement bitplanes [m_tokens, 8, k_words_pad].
// Uses strictly 4-byte coalesced uint32_t loads (zero LDG.E.U8) and warp __ballot_sync (zero SMEM/BAR.SYNC).
// Trailing words in [k_words, k_words_pad) are zero-padded so padded chunks cancel identically in BMF math.
template <int kThreads>
__global__ __launch_bounds__(kThreads, 2) void k_bmf_bitpack_x(
    const uint32_t* __restrict__ x_i8_u32,
    uint32_t* __restrict__ x_bits_out,
    int m_tokens,
    int k_cols,
    int k_words_pad
) {
    bmf_bitpack_x_impl<kThreads>(x_i8_u32, x_bits_out, m_tokens, k_cols, k_words_pad);
}
// @section:end bmf_bitpack_x

// @section:begin bmf_bmma_gemm_impl
template <int kIsaMode, int kThreads>
__device__ __forceinline__ void bmf_bmma_gemm_impl(
    const uint32_t* __restrict__ u_bits,
    const uint32_t* __restrict__ v_bits,
    const uint32_t* __restrict__ x_bits,
    int32_t* __restrict__ y_int_out,
    int m_tokens,
    int n_out,
    int k_cols,
    int k_words_pad,
    int tile_rows,
    int rank
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_in_cta = tid >> 5;
    const int tile_id = static_cast<int>(blockIdx.x);
    const int n_tiles = (n_out + tile_rows - 1) / tile_rows;
    if (tile_id >= n_tiles) {
        return;
    }

    const int n_base = tile_id * tile_rows;
    const int rows = ((n_base + tile_rows) <= n_out) ? tile_rows : (n_out - n_base);
    const int k_words = (k_cols + 31) >> 5;
    const int u_words_per_tile = (tile_rows * rank + 31) >> 5;
    const uint32_t* u_bits_tile = u_bits + static_cast<size_t>(tile_id) * static_cast<size_t>(u_words_per_tile);
    const uint32_t* v_bits_tile = v_bits + static_cast<size_t>(tile_id) * static_cast<size_t>(rank) * static_cast<size_t>(k_words);

    if constexpr (kIsaMode == 0) {
        // SWAR POPC path (sm_61/70 and Blackwell sm_100a/120a): zero BMMA instructions.
        for (int m = warp_in_cta; m < m_tokens; m += kWarps) {
            const size_t x_row_base = static_cast<size_t>(m) * 8u * static_cast<size_t>(k_words_pad);
            int32_t y_lane = 0;
            for (int t = 0; t < rank; ++t) {
                const uint32_t* vb_row = v_bits_tile + static_cast<size_t>(t) * static_cast<size_t>(k_words);
                int32_t popc_v = 0;
                const int32_t weighted = bmf_swar_weighted_dot(
                    vb_row, x_bits, x_row_base, k_words, k_words_pad, lane, 32, popc_v
                );
                const int32_t num = bmf_warp_sum_i32(weighted);
                const int32_t bsum_v = 2 * bmf_warp_sum_i32(popc_v) - (k_words << 5);
                const int32_t z_t = (num - bsum_v) >> 1;
                if (lane < rows) {
                    y_lane += bmf_u_sign(u_bits_tile, lane, rank, t) * z_t;
                }
            }
            if (rows <= 32) {
                if (lane < rows) {
                    y_int_out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(n_base + lane)] = y_lane;
                }
            } else {
                for (int n_local = lane; n_local < rows; n_local += 32) {
                    int32_t y_val = 0;
                    for (int t = 0; t < rank; ++t) {
                        const uint32_t* vb_row = v_bits_tile + static_cast<size_t>(t) * static_cast<size_t>(k_words);
                        int32_t popc_v = 0;
                        const int32_t weighted = bmf_swar_weighted_dot(
                            vb_row, x_bits, x_row_base, k_words, k_words_pad, 0, 1, popc_v
                        );
                        const int32_t bsum_v = 2 * popc_v - (k_words << 5);
                        const int32_t z_t = (weighted - bsum_v) >> 1;
                        y_val += bmf_u_sign(u_bits_tile, n_local, rank, t) * z_t;
                    }
                    y_int_out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(n_base + n_local)] = y_val;
                }
            }
        }
    } else {
        // Shared BMMA lane coordinates across kIsaMode 1 (m8n8k128), 2 (m16n8k256 XOR), and 3 (m16n8k256 AND).
        const int grp = lane >> 2;
        const int tg = lane & 3;
        const int32_t w_b = (grp < 7) ? (1 << grp) : -128;
        const int t0 = tg << 1;
        const int t1 = t0 + 1;
        if constexpr (kIsaMode == 1) {
            const int n_chunks = k_words_pad >> 2;
            const int32_t k_pad = n_chunks << 7;
            for (int m = warp_in_cta; m < m_tokens; m += kWarps) {
                const size_t x_plane_base = (static_cast<size_t>(m) * 8u + static_cast<size_t>(grp)) * static_cast<size_t>(k_words_pad);
                int32_t d0 = 0;
                int32_t d1 = 0;
                int32_t popc_v_grp = 0;
                for (int c = 0; c < n_chunks; ++c) {
                    const int kw = (c << 2) + tg;
                    const uint32_t a0 = x_bits[x_plane_base + static_cast<size_t>(kw)];
                    const uint32_t b0 = (grp < rank && kw < k_words)
                        ? v_bits_tile[static_cast<size_t>(grp) * static_cast<size_t>(k_words) + static_cast<size_t>(kw)]
                        : 0u;
                    popc_v_grp += __popc(b0);
                    bmf_mma_m8n8k128_xor_popc(d0, d1, a0, b0);
                }
                int32_t pv0 = 0, pv1 = 0, bsum_v0 = 0, bsum_v1 = 0;
                bmf_fetch_bsum_v_pair(popc_v_grp, t0, t1, k_pad, pv0, pv1, bsum_v0, bsum_v1);
                const int32_t z0 = bmf_reduce_bplanes_z((k_pad - (d0 << 1)) * w_b, bsum_v0);
                const int32_t z1 = bmf_reduce_bplanes_z((k_pad - (d1 << 1)) * w_b, bsum_v1);
                for (int n_local = 0; n_local < rows; ++n_local) {
                    bmf_emit_tile_y_row(u_bits_tile, y_int_out, m, n_out, n_base, n_local, rank, lane, t0, t1, z0, z1);
                }
            }
        } else {
            const int n_chunks = k_words_pad >> 3;
            const int32_t k_pad = n_chunks << 8;
            const int n_pairs = (m_tokens + 1) >> 1;
            // Cache v_bits_tile in SMEM once per CTA (stride 132 = 4 mod 32 -> 0 BC across grp=0..7, tg=0..3).
            const bool use_smem_v = (rank <= 8 && k_words <= 128);
            __shared__ uint32_t s_v[8][132];
            __shared__ int32_t s_pv[8];
            if (use_smem_v) {
                for (int r_i = 0; r_i < rank; ++r_i) {
                    const uint32_t* v_row = v_bits_tile + static_cast<size_t>(r_i) * static_cast<size_t>(k_words);
                    for (int kw_i = tid; kw_i < k_words; kw_i += kThreads) {
                        s_v[r_i][kw_i] = v_row[kw_i];
                    }
                }
                __syncthreads();
                if (warp_in_cta == 0) {
                    int32_t pv_local = 0;
                    if (grp < rank) {
                        for (int kw = tg; kw < k_words; kw += 4) {
                            pv_local += __popc(s_v[grp][kw]);
                        }
                    }
                    pv_local += __shfl_xor_sync(0xFFFFFFFFu, pv_local, 1);
                    pv_local += __shfl_xor_sync(0xFFFFFFFFu, pv_local, 2);
                    if (tg == 0 && grp < 8) {
                        s_pv[grp] = pv_local;
                    }
                }
                __syncthreads();
            }
            for (int pair = warp_in_cta; pair < n_pairs; pair += kWarps) {
                const int m0 = pair << 1;
                const int m1 = m0 + 1;
                const bool has_m1 = (m1 < m_tokens);
                const size_t x0_plane = (static_cast<size_t>(m0) * 8u + static_cast<size_t>(grp)) * static_cast<size_t>(k_words_pad);
                const size_t x1_plane = has_m1
                    ? ((static_cast<size_t>(m1) * 8u + static_cast<size_t>(grp)) * static_cast<size_t>(k_words_pad))
                    : 0u;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                int32_t popc_v_grp = 0;
                int32_t popc_x0 = 0;
                int32_t popc_x1 = 0;
                for (int c = 0; c < n_chunks; ++c) {
                    const int kw0 = (c << 3) + tg;
                    const int kw1 = kw0 + 4;
                    const uint32_t a0 = x_bits[x0_plane + static_cast<size_t>(kw0)];
                    const uint32_t a2 = x_bits[x0_plane + static_cast<size_t>(kw1)];
                    const uint32_t a1 = has_m1 ? x_bits[x1_plane + static_cast<size_t>(kw0)] : 0u;
                    const uint32_t a3 = has_m1 ? x_bits[x1_plane + static_cast<size_t>(kw1)] : 0u;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (grp < rank) {
                        if (use_smem_v) {
                            b0 = (kw0 < k_words) ? s_v[grp][kw0] : 0u;
                            b1 = (kw1 < k_words) ? s_v[grp][kw1] : 0u;
                        } else {
                            b0 = (kw0 < k_words) ? v_bits_tile[static_cast<size_t>(grp) * static_cast<size_t>(k_words) + static_cast<size_t>(kw0)] : 0u;
                            b1 = (kw1 < k_words) ? v_bits_tile[static_cast<size_t>(grp) * static_cast<size_t>(k_words) + static_cast<size_t>(kw1)] : 0u;
                            popc_v_grp += __popc(b0) + __popc(b1);
                        }
                    }
                    if constexpr (kIsaMode == 3) {
                        popc_x0 += __popc(a0) + __popc(a2);
                        popc_x1 += __popc(a1) + __popc(a3);
                    }
                    bmf_mma_m16n8k256_popc<kIsaMode == 3>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                int32_t pv0 = 0, pv1 = 0, bsum_v0 = 0, bsum_v1 = 0;
                if (use_smem_v) {
                    pv0 = (t0 < rank) ? s_pv[t0] : 0;
                    pv1 = (t1 < rank) ? s_pv[t1] : 0;
                    bsum_v0 = (pv0 << 1) - k_pad;
                    bsum_v1 = (pv1 << 1) - k_pad;
                } else {
                    bmf_fetch_bsum_v_pair(popc_v_grp, t0, t1, k_pad, pv0, pv1, bsum_v0, bsum_v1);
                }
                int32_t bdot0, bdot1, bdot2, bdot3;
                if constexpr (kIsaMode == 3) {
                    popc_x0 = bmf_reduce_rank_y(popc_x0);
                    popc_x1 = bmf_reduce_rank_y(popc_x1);
                    bdot0 = (d0 << 2) - (pv0 << 1) - (popc_x0 << 1) + k_pad;
                    bdot1 = (d1 << 2) - (pv1 << 1) - (popc_x0 << 1) + k_pad;
                    bdot2 = (d2 << 2) - (pv0 << 1) - (popc_x1 << 1) + k_pad;
                    bdot3 = (d3 << 2) - (pv1 << 1) - (popc_x1 << 1) + k_pad;
                } else {
                    bdot0 = k_pad - (d0 << 1);
                    bdot1 = k_pad - (d1 << 1);
                    bdot2 = k_pad - (d2 << 1);
                    bdot3 = k_pad - (d3 << 1);
                }
                const int32_t z0 = bmf_reduce_bplanes_z(bdot0 * w_b, bsum_v0);
                const int32_t z1 = bmf_reduce_bplanes_z(bdot1 * w_b, bsum_v1);
                const int32_t z2 = bmf_reduce_bplanes_z(bdot2 * w_b, bsum_v0);
                const int32_t z3 = bmf_reduce_bplanes_z(bdot3 * w_b, bsum_v1);
                for (int n_local = 0; n_local < rows; ++n_local) {
                    bmf_emit_tile_y_row(u_bits_tile, y_int_out, m0, n_out, n_base, n_local, rank, lane, t0, t1, z0, z1);
                    if (has_m1) {
                        bmf_emit_tile_y_row(u_bits_tile, y_int_out, m1, n_out, n_base, n_local, rank, lane, t0, t1, z2, z3);
                    }
                }
            }
        }
    }
}
// @section:end bmf_bmma_gemm_impl

// @section:begin bmf_bmma_gemm
// Computes exact integer accumulator y_int[m, n] = sum_{t=0..r-1} U_r[n_local, t] * (V_r[t] . X_i8[m]).
// Exact bipolar identity across all 4 ISA modes:
//   z[m, t] = (sum_{b=0..6} (bdot(V_t, X_{m,b}) << b) - (bdot(V_t, X_{m,7}) << 7) - bsum_V(t)) >> 1
// where:
//   kIsaMode == 0: bdot = 2 * popc(~(v ^ x_b)) - 32 per word (zero BMMA)
//   kIsaMode == 1: bdot = k_pad - 2 * xor_popc from BMMA.88128.XOR.POPC (sm_75)
//   kIsaMode == 2: bdot = k_pad - 2 * xor_popc from BMMA.168256.XOR.POPC (sm_80..89)
//   kIsaMode == 3: bdot = 4 * and_popc - 2 * popc_v - 2 * popc_x + k_pad from BMMA.168256.AND.POPC (sm_90a)
template <int kIsaMode, int kThreads>
__global__ __launch_bounds__(kThreads, 8) void k_bmf_bmma_gemm(
    const uint32_t* __restrict__ u_bits,
    const uint32_t* __restrict__ v_bits,
    const uint32_t* __restrict__ x_bits,
    int32_t* __restrict__ y_int_out,
    int m_tokens,
    int n_out,
    int k_cols,
    int k_words_pad,
    int tile_rows,
    int rank
) {
    bmf_bmma_gemm_impl<kIsaMode, kThreads>(
        u_bits, v_bits, x_bits, y_int_out, m_tokens, n_out, k_cols, k_words_pad, tile_rows, rank
    );
}
// @section:end bmf_bmma_gemm

// @section:begin bmf_epi_ue8m7_impl
__device__ __forceinline__ float bmf_ue8m7_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t bmf_f32_to_ue8m7(float v) {
    const uint32_t raw = __float_as_uint(v);
    const uint32_t u = ((raw & 0x80000000u) != 0u || raw > 0x7F800000u) ? 0u : raw;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16u);
}

__device__ __forceinline__ int8_t bmf_round_clamp_i8(float x) {
    const float c = fminf(fmaxf(x, -127.0f), 127.0f);
    const int32_t q = __float_as_int(c + 12582912.0f) - 0x4B400000;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ float bmf_warp_max_f32(float v) {
#pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        v = (other > v) ? other : v;
    }
    return v;
}

template <int kThreads>
__device__ __forceinline__ void bmf_epi_ue8m7_impl(
    const int32_t* __restrict__ y_int,
    const float* __restrict__ alpha_tiles,
    const float* __restrict__ x_sc,
    int8_t* __restrict__ y_q_out,
    uint16_t* __restrict__ y_sc_ue8m7_out,
    int m_tokens,
    int n_out,
    int tile_rows
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int m = static_cast<int>(blockIdx.x);
    const bool valid_m = (m < m_tokens);
    const float xm_sc = valid_m ? x_sc[m] : 0.0f;
    const size_t row_off = valid_m ? (static_cast<size_t>(m) * static_cast<size_t>(n_out)) : 0u;
    const int n_groups = (n_out + 127) >> 7;

    __shared__ float s_red[32];
    __shared__ float s_amax;

    for (int g = 0; g < n_groups; ++g) {
        const int g_base = g << 7;
        float local_max = 0.0f;
        if (valid_m) {
            for (int off = tid; off < 128; off += kThreads) {
                const int n = g_base + off;
                if (n < n_out) {
                    const float yv = (alpha_tiles[n / tile_rows] * xm_sc) * static_cast<float>(y_int[row_off + static_cast<size_t>(n)]);
                    const float av = fabsf(yv);
                    local_max = (av > local_max) ? av : local_max;
                }
            }
        }
        const float wmax = bmf_warp_max_f32(local_max);
        if (lane == 0) {
            s_red[wid] = wmax;
        }
        __syncthreads();

        if (wid == 0) {
            const float v = (lane < kWarps) ? s_red[lane] : 0.0f;
            const float cmax = bmf_warp_max_f32(v);
            if (lane == 0) {
                s_amax = cmax;
            }
        }
        __syncthreads();

        const float amax = s_amax;
        const uint16_t sc_bits = (amax > 0.0f) ? bmf_f32_to_ue8m7(__fdividef(amax, 127.0f)) : 0u;
        const float inv_sc = (sc_bits != 0u) ? __fdividef(1.0f, bmf_ue8m7_to_f32(sc_bits)) : 0.0f;
        if (valid_m && tid == 0) {
            y_sc_ue8m7_out[static_cast<size_t>(m) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)] = sc_bits;
        }
        if (valid_m) {
            for (int off = tid; off < 128; off += kThreads) {
                const int n = g_base + off;
                if (n < n_out) {
                    const float yv = (alpha_tiles[n / tile_rows] * xm_sc) * static_cast<float>(y_int[row_off + static_cast<size_t>(n)]);
                    y_q_out[row_off + static_cast<size_t>(n)] = bmf_round_clamp_i8(yv * inv_sc);
                }
            }
        }
        __syncthreads();
    }
}
// @section:end bmf_epi_ue8m7_impl

// @section:begin bmf_epi_ue8m7
// Pure-INT epilogue: scales exact y_int[m, n] by (alpha[n / tile_rows] * x_sc[m]) and quantizes to i8_ue8m7.
// One CTA per token row m; CTA-uniform barriers (zero early return before __syncthreads()).
template <int kThreads>
__global__ __launch_bounds__(kThreads, 2) void k_bmf_epi_ue8m7(
    const int32_t* __restrict__ y_int,
    const float* __restrict__ alpha_tiles,
    const float* __restrict__ x_sc,
    int8_t* __restrict__ y_q_out,
    uint16_t* __restrict__ y_sc_ue8m7_out,
    int m_tokens,
    int n_out,
    int tile_rows
) {
    bmf_epi_ue8m7_impl<kThreads>(y_int, alpha_tiles, x_sc, y_q_out, y_sc_ue8m7_out, m_tokens, n_out, tile_rows);
}
// @section:end bmf_epi_ue8m7

} // namespace gpu_triage_cg
