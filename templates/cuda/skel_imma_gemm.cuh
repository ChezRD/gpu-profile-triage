#pragma once
// Canonical Policy + Stager + Scaler parameterized Batched IMMA S8 GEMM skeleton.
// Guarantees:
//   - Closed-form XOR swizzle (32B -> r>>2 & 1, 64B -> r>>1 & 3, 128B -> r & 7) -> exact 0 BC in faial
//   - Multi-stage cp.async.cg (sm_80+) with loop-counter stage index (cur = step % kStages, zero CIDD traps)
//   - Thread-uniform staging loop counters (iter = 0..kIters-1) for exact Faial BC/UA proofs
//   - Strict forbid_evict_first on batched weight/activation reuse tiles
//   - Single AccT accumulator array (int32 for kScaleK=0, float for kScaleK=32) + hoisted block scales -> 0 B stack
//   - Zero byte-wide SMEM writes (STS.128 / cp.async.16 only)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin imma_stage_u4_sm80
template <int kRows, typename Policy>
__device__ __forceinline__ void stage_u4_tile_sm80(
    uint4* smem_stage,
    const uint4* __restrict__ src_u4,
    int row_base,
    int k_base,
    int row_dim,
    int k_u4_stride,
    int tid
) {
    constexpr int kBkU4 = Policy::kBk / 16;
    constexpr int kTotalU4 = kRows * kBkU4;
    constexpr int kIters = (kTotalU4 + Policy::kThreads - 1) / Policy::kThreads;
    const int k_u4_base = k_base >> 4;
#pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
        const int idx = iter * Policy::kThreads + tid;
        if (idx < kTotalU4) {
            const int r = idx / kBkU4;
            const int c = idx % kBkU4;
            const int c_swz = swizzle_col_u4(r, c, Policy::kSwizzleShift, Policy::kSwizzleMask);
            const int gr = row_base + r;
            uint4* dst = smem_stage + r * kBkU4 + c_swz;
            if (gr < row_dim) {
                cp_async_cg_16(smem_u32_addr(dst), src_u4 + static_cast<size_t>(gr) * k_u4_stride + k_u4_base + c);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}
// @section:end imma_stage_u4_sm80

// @section:begin imma_stage_u4_sm75
template <int kRows, typename Policy>
__device__ __forceinline__ void stage_u4_tile_sm75(
    uint4* smem_stage,
    const uint4* __restrict__ src_u4,
    int row_base,
    int k_base,
    int row_dim,
    int k_u4_stride,
    int tid
) {
    constexpr int kBkU4 = Policy::kBk / 16;
    constexpr int kTotalU4 = kRows * kBkU4;
    constexpr int kIters = (kTotalU4 + Policy::kThreads - 1) / Policy::kThreads;
    const int k_u4_base = k_base >> 4;
#pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
        const int idx = iter * Policy::kThreads + tid;
        if (idx < kTotalU4) {
            const int r = idx / kBkU4;
            const int c = idx % kBkU4;
            const int c_swz = swizzle_col_u4(r, c, Policy::kSwizzleShift, Policy::kSwizzleMask);
            const int gr = row_base + r;
            smem_stage[r * kBkU4 + c_swz] = (gr < row_dim)
                ? src_u4[static_cast<size_t>(gr) * k_u4_stride + k_u4_base + c]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}
// @section:end imma_stage_u4_sm75

// @section:begin imma_b_u4_sm80
struct ImmaBStager_u4_sm80 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_u4_tile_sm80<Policy::kBn, Policy>(
            smem_b_stage, reinterpret_cast<const uint4*>(b_raw), n_base, k_base, n_dim, k_dim >> 4, tid
        );
    }
};
// @section:end imma_b_u4_sm80

// @section:begin imma_b_u4_sm75
struct ImmaBStager_u4_sm75 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_u4_tile_sm75<Policy::kBn, Policy>(
            smem_b_stage, reinterpret_cast<const uint4*>(b_raw), n_base, k_base, n_dim, k_dim >> 4, tid
        );
    }
};
// @section:end imma_b_u4_sm75

// @section:begin imma_b_subbyte_loop
template <typename Policy, typename Decoder>
__device__ __forceinline__ void stage_b_subbyte_tile(
    uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
) {
    constexpr int kBkU4 = Policy::kBk / 16;
    constexpr int kBlkPerTile = Policy::kBk / 32;
    constexpr int kTotalBlks = Policy::kBn * kBlkPerTile;
    constexpr int kIters = (kTotalBlks + Policy::kThreads - 1) / Policy::kThreads;
    const uint4* b_q4 = reinterpret_cast<const uint4*>(b_raw);
    const int k_blk_stride = k_dim >> 5;
    const int k_blk_base = k_base >> 5;
#pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
        const int idx = iter * Policy::kThreads + tid;
        if (idx < kTotalBlks) {
            const int r = idx / kBlkPerTile;
            const int blk = idx % kBlkPerTile;
            const int c0 = swizzle_col_u4(r, blk * 2, Policy::kSwizzleShift, Policy::kSwizzleMask);
            const int c1 = swizzle_col_u4(r, blk * 2 + 1, Policy::kSwizzleShift, Policy::kSwizzleMask);
            const int gn = n_base + r;
            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (gn < n_dim) {
                Decoder::decode(b_q4[static_cast<size_t>(gn) * k_blk_stride + k_blk_base + blk], v0, v1);
            }
            smem_b_stage[r * kBkU4 + c0] = v0;
            smem_b_stage[r * kBkU4 + c1] = v1;
        }
    }
}
// @section:end imma_b_subbyte_loop

// @section:begin imma_b_q4
struct ImmaDecoder_q4_0 {
    __device__ __forceinline__ static void decode(uint4 packed, uint4& v0, uint4& v1) {
        v0.x = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.x, 0u));
        v0.y = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.y, 0u));
        v0.z = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.z, 0u));
        v0.w = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.w, 0u));
        v1.x = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.x, 4u));
        v1.y = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.y, 4u));
        v1.z = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.z, 4u));
        v1.w = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed.w, 4u));
    }
};

struct ImmaBStager_q4_0 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_b_subbyte_tile<Policy, ImmaDecoder_q4_0>(smem_b_stage, b_raw, n_base, k_base, n_dim, k_dim, tid);
    }
};
// @section:end imma_b_q4

// @section:begin imma_b_mxfp4
struct ImmaDecoder_mxfp4 {
    __device__ __forceinline__ static void decode(uint4 packed, uint4& v0, uint4& v1) {
        v0.x = static_cast<uint32_t>(mxfp4_raw4_s8(packed.x & 0xFFFFu));
        v0.y = static_cast<uint32_t>(mxfp4_raw4_s8(packed.x >> 16u));
        v0.z = static_cast<uint32_t>(mxfp4_raw4_s8(packed.y & 0xFFFFu));
        v0.w = static_cast<uint32_t>(mxfp4_raw4_s8(packed.y >> 16u));
        v1.x = static_cast<uint32_t>(mxfp4_raw4_s8(packed.z & 0xFFFFu));
        v1.y = static_cast<uint32_t>(mxfp4_raw4_s8(packed.z >> 16u));
        v1.z = static_cast<uint32_t>(mxfp4_raw4_s8(packed.w & 0xFFFFu));
        v1.w = static_cast<uint32_t>(mxfp4_raw4_s8(packed.w >> 16u));
    }
};

struct ImmaBStager_mxfp4 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_b_subbyte_tile<Policy, ImmaDecoder_mxfp4>(smem_b_stage, b_raw, n_base, k_base, n_dim, k_dim, tid);
    }
};
// @section:end imma_b_mxfp4

// @section:begin imma_scaler_int8
struct ImmaScaler_int8 {
    using AccT = int32_t;
    static constexpr bool kBlockScale = false;

    __device__ __forceinline__ static float load_b_row(const void* scale_b, int gn, int n_dim) {
        return (gn < n_dim) ? reinterpret_cast<const float*>(scale_b)[gn] : 0.0f;
    }

    __device__ __forceinline__ static float load_b_k32(const void* /*sb*/, int /*gn*/, int /*n*/, int /*kb*/, int /*b*/) {
        return 1.0f;
    }

    __device__ __forceinline__ static int32_t fold_val(int32_t t, float /*sa*/, float /*sb*/, int32_t prev) {
        return prev + t;
    }
};
// @section:end imma_scaler_int8

// @section:begin imma_scaler_f16_k32
struct ImmaScaler_f16_k32 {
    using AccT = float;
    static constexpr bool kBlockScale = true;

    __device__ __forceinline__ static float load_b_row(const void* /*scale_b*/, int /*gn*/, int /*n_dim*/) {
        return 1.0f;
    }

    __device__ __forceinline__ static float load_b_k32(const void* scale_b, int gn, int n_dim, int k_blks, int blk) {
        if (gn >= n_dim) {
            return 0.0f;
        }
        const size_t off = static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + static_cast<size_t>(blk);
        return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(scale_b)[off]);
    }

    __device__ __forceinline__ static float fold_val(int32_t t, float sa, float sb, float prev) {
        return fmaf(i2f_magic(t), sa * sb, prev);
    }
};
// @section:end imma_scaler_f16_k32

// @section:begin imma_scaler_e8m0_k32
struct ImmaScaler_e8m0_k32 {
    using AccT = float;
    static constexpr bool kBlockScale = true;

    __device__ __forceinline__ static float load_b_row(const void* /*scale_b*/, int /*gn*/, int /*n_dim*/) {
        return 1.0f;
    }

    __device__ __forceinline__ static float load_b_k32(const void* scale_b, int gn, int n_dim, int k_blks, int blk) {
        if (gn >= n_dim) {
            return 0.0f;
        }
        const size_t off = static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + static_cast<size_t>(blk);
        return 0.5f * e8m0_to_f32(reinterpret_cast<const uint8_t*>(scale_b)[off]);
    }

    __device__ __forceinline__ static float fold_val(int32_t t, float sa, float sb, float prev) {
        return fmaf(i2f_magic(t), sa * sb, prev);
    }
};
// @section:end imma_scaler_e8m0_k32

// @section:begin imma_sm80
template <typename Policy, typename BStager, typename Scaler>
__device__ __forceinline__ void imma_gemm_sm80_impl(
    const uint4* __restrict__ a_u4,
    const void* __restrict__ b_raw,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    using AccT = typename Scaler::AccT;
    constexpr int kBm = Policy::kBm;
    constexpr int kBn = Policy::kBn;
    constexpr int kBk = Policy::kBk;
    constexpr int kBkU4 = kBk / 16;
    constexpr int kStages = Policy::kStages;
    constexpr int kWarpsM = Policy::kWarpsM;
    constexpr int kWarpsN = Policy::kWarpsN;
    constexpr int kWm = (kBm / kWarpsM) / 16;
    constexpr int kWn = (kBn / kWarpsN) / 8;
    constexpr int kSubSteps = kBk / 32;

    __shared__ uint4 smem_a[kStages][kBm * kBkU4];
    __shared__ uint4 smem_b[kStages][kBn * kBkU4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = warp_id / kWarpsN;
    const int wn_id = warp_id % kWarpsN;

    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int n_base = static_cast<int>(blockIdx.x) * kBn;
    const int k_tiles = k_dim / kBk;
    const int k_u4_stride = k_dim >> 4;
    const int k_blks = k_dim >> 5;

    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int warp_m0 = wm_id * (kWm * 16);
    const int warp_n0 = wn_id * (kWn * 8);

    AccT acc[kWm][kWn][4];
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[i][j][r] = static_cast<AccT>(0);
            }
        }
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < k_tiles) {
            stage_u4_tile_sm80<kBm, Policy>(smem_a[s], a_u4, m_base, s * kBk, m_dim, k_u4_stride, tid);
            BStager::template stage<Policy>(smem_b[s], b_raw, n_base, s * kBk, n_dim, k_dim, tid);
        }
        cp_async_commit();
    }

    for (int step = 0; step < k_tiles; ++step) {
        cp_async_wait_group<kStages - 2>();
        __syncthreads();

        const int cur = step % kStages;
        const int preload_step = step + (kStages - 1);
        const int nxt = preload_step % kStages;

        if (preload_step < k_tiles) {
            stage_u4_tile_sm80<kBm, Policy>(smem_a[nxt], a_u4, m_base, preload_step * kBk, m_dim, k_u4_stride, tid);
            BStager::template stage<Policy>(smem_b[nxt], b_raw, n_base, preload_step * kBk, n_dim, k_dim, tid);
        }
        cp_async_commit();

        const int k_blk_base = (step * kBk) >> 5;
#pragma unroll
        for (int ks = 0; ks < kSubSteps; ++ks) {
            uint32_t a_frag[kWm][4];
#pragma unroll
            for (int i = 0; i < kWm; ++i) {
                const int ar = warp_m0 + i * 16 + (lane & 15);
                const int ac = swizzle_col_u4(ar, ks * 2 + (lane >> 4), Policy::kSwizzleShift, Policy::kSwizzleMask);
                ldmatrix_x4(
                    a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                    smem_u32_addr(smem_a[cur] + ar * kBkU4 + ac)
                );
            }

            uint32_t b_frag[kWn][2];
#pragma unroll
            for (int j = 0; j < kWn; ++j) {
                const int br = warp_n0 + j * 8 + (lane & 7);
                const int bc = swizzle_col_u4(br, ks * 2 + ((lane >> 3) & 1), Policy::kSwizzleShift, Policy::kSwizzleMask);
                ldmatrix_x2(
                    b_frag[j][0], b_frag[j][1],
                    smem_u32_addr(smem_b[cur] + br * kBkU4 + bc)
                );
            }

            float sa0_v[kWm];
            float sa1_v[kWm];
            float sb0_v[kWn];
            float sb1_v[kWn];
            if constexpr (Scaler::kBlockScale) {
                const int blk = k_blk_base + ks;
#pragma unroll
                for (int i = 0; i < kWm; ++i) {
                    const int gm0 = m_base + warp_m0 + i * 16 + group_id;
                    const int gm1 = gm0 + 8;
                    sa0_v[i] = (gm0 < m_dim) ? scale_a[static_cast<size_t>(gm0) * k_blks + blk] : 0.0f;
                    sa1_v[i] = (gm1 < m_dim) ? scale_a[static_cast<size_t>(gm1) * k_blks + blk] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    const int gn0 = n_base + warp_n0 + j * 8 + tid4 * 2;
                    sb0_v[j] = Scaler::load_b_k32(scale_b, gn0, n_dim, k_blks, blk);
                    sb1_v[j] = Scaler::load_b_k32(scale_b, gn0 + 1, n_dim, k_blks, blk);
                }
            }

#pragma unroll
            for (int i = 0; i < kWm; ++i) {
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    if constexpr (!Scaler::kBlockScale) {
                        mma_s8_m16n8k32(
                            acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                            a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                            b_frag[j][0], b_frag[j][1],
                            acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]
                        );
                    } else {
                        int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_s8_m16n8k32(
                            t0, t1, t2, t3,
                            a_frag[i][0], a_frag[i][1], a_frag[i][2], a_frag[i][3],
                            b_frag[j][0], b_frag[j][1],
                            0, 0, 0, 0
                        );
                        acc[i][j][0] = Scaler::fold_val(t0, sa0_v[i], sb0_v[j], acc[i][j][0]);
                        acc[i][j][1] = Scaler::fold_val(t1, sa0_v[i], sb1_v[j], acc[i][j][1]);
                        acc[i][j][2] = Scaler::fold_val(t2, sa1_v[i], sb0_v[j], acc[i][j][2]);
                        acc[i][j][3] = Scaler::fold_val(t3, sa1_v[i], sb1_v[j], acc[i][j][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    cp_async_wait_group<0>();

#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int gm0 = m_base + warp_m0 + i * 16 + group_id;
        const int gm1 = gm0 + 8;
        const float sa0 = (!Scaler::kBlockScale && gm0 < m_dim) ? scale_a[gm0] : 1.0f;
        const float sa1 = (!Scaler::kBlockScale && gm1 < m_dim) ? scale_a[gm1] : 1.0f;
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int gn0 = n_base + warp_n0 + j * 8 + tid4 * 2;
            const int gn1 = gn0 + 1;
            float v0, v1, v2, v3;
            if constexpr (!Scaler::kBlockScale) {
                const float sb0 = Scaler::load_b_row(scale_b, gn0, n_dim);
                const float sb1 = Scaler::load_b_row(scale_b, gn1, n_dim);
                v0 = static_cast<float>(acc[i][j][0]) * (sa0 * sb0);
                v1 = static_cast<float>(acc[i][j][1]) * (sa0 * sb1);
                v2 = static_cast<float>(acc[i][j][2]) * (sa1 * sb0);
                v3 = static_cast<float>(acc[i][j][3]) * (sa1 * sb1);
            } else {
                v0 = static_cast<float>(acc[i][j][0]);
                v1 = static_cast<float>(acc[i][j][1]);
                v2 = static_cast<float>(acc[i][j][2]);
                v3 = static_cast<float>(acc[i][j][3]);
            }
            if (gm0 < m_dim && gn0 < n_dim) {
                d_c[static_cast<size_t>(gm0) * n_dim + gn0] = v0;
            }
            if (gm0 < m_dim && gn1 < n_dim) {
                d_c[static_cast<size_t>(gm0) * n_dim + gn1] = v1;
            }
            if (gm1 < m_dim && gn0 < n_dim) {
                d_c[static_cast<size_t>(gm1) * n_dim + gn0] = v2;
            }
            if (gm1 < m_dim && gn1 < n_dim) {
                d_c[static_cast<size_t>(gm1) * n_dim + gn1] = v3;
            }
        }
    }
}
// @section:end imma_sm80

// @section:begin imma_sm75
template <typename Policy, typename BStager, typename Scaler>
__device__ __forceinline__ void imma_gemm_sm75_impl(
    const uint4* __restrict__ a_u4,
    const void* __restrict__ b_raw,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    using AccT = typename Scaler::AccT;
    constexpr int kBm = Policy::kBm;
    constexpr int kBn = Policy::kBn;
    constexpr int kBk = Policy::kBk;
    constexpr int kBkU4 = kBk / 16;
    constexpr int kWm = (kBm / Policy::kWarpsM) / 8;
    constexpr int kWn = (kBn / Policy::kWarpsN) / 8;
    constexpr int kSubSteps = kBk / 16;

    __shared__ uint4 smem_a[2][kBm * kBkU4];
    __shared__ uint4 smem_b[2][kBn * kBkU4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m_base = static_cast<int>(blockIdx.y) * kBm;
    const int n_base = static_cast<int>(blockIdx.x) * kBn;
    const int k_tiles = k_dim / kBk;
    const int k_u4_stride = k_dim >> 4;
    const int k_blks = k_dim >> 5;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int warp_m0 = (warp_id / Policy::kWarpsN) * (kWm * 8);
    const int warp_n0 = (warp_id % Policy::kWarpsN) * (kWn * 8);

    AccT acc[kWm][kWn][2];
#pragma unroll
    for (int i = 0; i < kWm; ++i) {
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            acc[i][j][0] = static_cast<AccT>(0);
            acc[i][j][1] = static_cast<AccT>(0);
        }
    }

    for (int step = 0; step < k_tiles; ++step) {
        const int cur = step & 1;
        stage_u4_tile_sm75<kBm, Policy>(smem_a[cur], a_u4, m_base, step * kBk, m_dim, k_u4_stride, tid);
        BStager::template stage<Policy>(smem_b[cur], b_raw, n_base, step * kBk, n_dim, k_dim, tid);
        __syncthreads();

        const int k_blk_base = (step * kBk) >> 5;
#pragma unroll
        for (int ks = 0; ks < kSubSteps; ++ks) {
            uint32_t a_frag[kWm];
            uint32_t b_frag[kWn];
#pragma unroll
            for (int i = 0; i < kWm; ++i) {
                const int ar = warp_m0 + i * 8 + (lane & 7);
                const int ac = swizzle_col_u4(ar, ks, Policy::kSwizzleShift, Policy::kSwizzleMask);
                ldmatrix_x1(a_frag[i], smem_u32_addr(smem_a[cur] + ar * kBkU4 + ac));
            }
#pragma unroll
            for (int j = 0; j < kWn; ++j) {
                const int br = warp_n0 + j * 8 + (lane & 7);
                const int bc = swizzle_col_u4(br, ks, Policy::kSwizzleShift, Policy::kSwizzleMask);
                ldmatrix_x1(b_frag[j], smem_u32_addr(smem_b[cur] + br * kBkU4 + bc));
            }

            float sa0_v[kWm];
            float sb0_v[kWn];
            float sb1_v[kWn];
            if constexpr (Scaler::kBlockScale) {
                const int blk = k_blk_base + (ks >> 1);
#pragma unroll
                for (int i = 0; i < kWm; ++i) {
                    const int gm0 = m_base + warp_m0 + i * 8 + group_id;
                    sa0_v[i] = (gm0 < m_dim) ? scale_a[static_cast<size_t>(gm0) * k_blks + blk] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    const int gn0 = n_base + warp_n0 + j * 8 + tid4 * 2;
                    sb0_v[j] = Scaler::load_b_k32(scale_b, gn0, n_dim, k_blks, blk);
                    sb1_v[j] = Scaler::load_b_k32(scale_b, gn0 + 1, n_dim, k_blks, blk);
                }
            }

#pragma unroll
            for (int i = 0; i < kWm; ++i) {
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    if constexpr (!Scaler::kBlockScale) {
                        mma_s8_m8n8k16(acc[i][j][0], acc[i][j][1], a_frag[i], b_frag[j], acc[i][j][0], acc[i][j][1]);
                    } else {
                        int32_t t0 = 0, t1 = 0;
                        mma_s8_m8n8k16(t0, t1, a_frag[i], b_frag[j], 0, 0);
                        acc[i][j][0] = Scaler::fold_val(t0, sa0_v[i], sb0_v[j], acc[i][j][0]);
                        acc[i][j][1] = Scaler::fold_val(t1, sa0_v[i], sb1_v[j], acc[i][j][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int gm0 = m_base + warp_m0 + i * 8 + group_id;
        const float sa0 = (!Scaler::kBlockScale && gm0 < m_dim) ? scale_a[gm0] : 1.0f;
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int gn0 = n_base + warp_n0 + j * 8 + tid4 * 2;
            const int gn1 = gn0 + 1;
            const float v0 = Scaler::kBlockScale
                ? static_cast<float>(acc[i][j][0])
                : static_cast<float>(acc[i][j][0]) * (sa0 * Scaler::load_b_row(scale_b, gn0, n_dim));
            const float v1 = Scaler::kBlockScale
                ? static_cast<float>(acc[i][j][1])
                : static_cast<float>(acc[i][j][1]) * (sa0 * Scaler::load_b_row(scale_b, gn1, n_dim));
            if (gm0 < m_dim && gn0 < n_dim) {
                d_c[static_cast<size_t>(gm0) * n_dim + gn0] = v0;
            }
            if (gm0 < m_dim && gn1 < n_dim) {
                d_c[static_cast<size_t>(gm0) * n_dim + gn1] = v1;
            }
        }
    }
}
// @section:end imma_sm75

}  // namespace gpu_triage_cg
