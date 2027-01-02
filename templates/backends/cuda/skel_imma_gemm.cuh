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

// @section:begin imma_stage_u4_common
template <int kRows, typename Policy, typename CopyOp>
__device__ __forceinline__ void stage_u4_tile(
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
            const int safe_r = min(gr, row_dim - 1);
            uint4* dst = smem_stage + r * kBkU4 + c_swz;
            CopyOp::store(dst, src_u4 + static_cast<size_t>(safe_r) * k_u4_stride + k_u4_base + c, gr < row_dim);
        }
    }
}
// @section:end imma_stage_u4_common

// @section:begin imma_stage_u4_sm80
struct ImmaStageCopyAsync {
    __device__ __forceinline__ static void store(uint4* dst, const uint4* src, bool ok) {
        cp_async_cg_l2_16(smem_u32_addr(dst), src, ok ? 16 : 0);
    }
};

template <int kRows, typename Policy>
__device__ __forceinline__ void stage_u4_tile_sm80(
    uint4* smem_stage, const uint4* __restrict__ src_u4,
    int row_base, int k_base, int row_dim, int k_u4_stride, int tid
) {
    stage_u4_tile<kRows, Policy, ImmaStageCopyAsync>(smem_stage, src_u4, row_base, k_base, row_dim, k_u4_stride, tid);
}
// @section:end imma_stage_u4_sm80

// @section:begin imma_stage_u4_sm75
struct ImmaStageCopySync {
    __device__ __forceinline__ static void store(uint4* dst, const uint4* src, bool ok) {
        *dst = ok ? *src : make_uint4(0u, 0u, 0u, 0u);
    }
};

template <int kRows, typename Policy>
__device__ __forceinline__ void stage_u4_tile_sm75(
    uint4* smem_stage, const uint4* __restrict__ src_u4,
    int row_base, int k_base, int row_dim, int k_u4_stride, int tid
) {
    stage_u4_tile<kRows, Policy, ImmaStageCopySync>(smem_stage, src_u4, row_base, k_base, row_dim, k_u4_stride, tid);
}
// @section:end imma_stage_u4_sm75

// @section:begin imma_b_u4_sm80
struct ImmaBStagerU4Sm80 {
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
struct ImmaBStagerU4Sm75 {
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
struct ImmaDecoderQ40 {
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

struct ImmaBStagerQ40 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_b_subbyte_tile<Policy, ImmaDecoderQ40>(smem_b_stage, b_raw, n_base, k_base, n_dim, k_dim, tid);
    }
};
// @section:end imma_b_q4

// @section:begin imma_b_mxfp4
struct ImmaDecoderMxfp4 {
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

struct ImmaBStagerMxfp4 {
    template <typename Policy>
    __device__ __forceinline__ static void stage(
        uint4* smem_b_stage, const void* b_raw, int n_base, int k_base, int n_dim, int k_dim, int tid
    ) {
        stage_b_subbyte_tile<Policy, ImmaDecoderMxfp4>(smem_b_stage, b_raw, n_base, k_base, n_dim, k_dim, tid);
    }
};
// @section:end imma_b_mxfp4

// @section:begin imma_scaler_int8
struct ImmaScalerInt8 {
    using AccT = int32_t;
    static constexpr bool kBlockScale = false;
    static constexpr int kSbRowWords = 1;

    template <int /*kBn*/, int /*kWarps*/>
    __device__ __forceinline__ static void stage_sb_chunk(
        uint32_t* /*s_sb*/, const void* /*sb*/, int /*nb*/, int /*nd*/, int /*kb*/, int /*b32*/, int /*w*/, int /*l*/
    ) {}

    __device__ __forceinline__ static float read_sb_local(const uint32_t* /*s_sb*/, int /*rn*/, int /*lblk*/) {
        return 1.0f;
    }

    __device__ __forceinline__ static float load_b_row(const void* scale_b, int gn, int n_dim) {
        return (gn < n_dim) ? reinterpret_cast<const float*>(scale_b)[gn] : 0.0f;
    }

    __device__ __forceinline__ static int32_t fold_val(int32_t t, float /*sa*/, float /*sb*/, int32_t prev) {
        return prev + t;
    }

    template <int kWm, int kWn, int kMmaM>
    __device__ __forceinline__ static void load_k32_scales(
        const float* __restrict__, const uint32_t*, int, int, int, int, int, int, int, int,
        float (&)[kWm], float (&)[kWm], float (&)[kWn], float (&)[kWn]
    ) {}
};
// @section:end imma_scaler_int8

// @section:begin imma_scaler_block_base
template <typename Derived>
struct ImmaScalerBlockBase {
    using AccT = float;
    static constexpr bool kBlockScale = true;
    __device__ __forceinline__ static float load_b_row(const void* /*scale_b*/, int /*gn*/, int /*n_dim*/) {
        return 1.0f;
    }
    __device__ __forceinline__ static float fold_val(int32_t t, float sa, float sb, float prev) {
        return fmaf(static_cast<float>(t), sa * sb, prev);
    }

    template <int kWm, int kWn, int kMmaM>
    __device__ __forceinline__ static void load_k32_scales(
        const float* __restrict__ scale_a, const uint32_t* s_sb,
        int m_base, int warp_m0, int warp_n0, int m_dim, int k_blks, int blk, int group_id, int tid4,
        float (&sa0_v)[kWm], float (&sa1_v)[kWm], float (&sb0_v)[kWn], float (&sb1_v)[kWn]
    ) {
#pragma unroll
        for (int i = 0; i < kWm; ++i) {
            const int gm0 = m_base + warp_m0 + i * kMmaM + group_id;
            sa0_v[i] = (gm0 < m_dim) ? scale_a[static_cast<size_t>(gm0) * k_blks + blk] : 0.0f;
            if constexpr (kMmaM == 16) {
                const int gm1 = gm0 + 8;
                sa1_v[i] = (gm1 < m_dim) ? scale_a[static_cast<size_t>(gm1) * k_blks + blk] : 0.0f;
            }
        }
        const int lblk = blk & 31;
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int rn0 = warp_n0 + j * 8 + tid4 * 2;
            sb0_v[j] = Derived::read_sb_local(s_sb, rn0, lblk);
            sb1_v[j] = Derived::read_sb_local(s_sb, rn0 + 1, lblk);
        }
    }
};
// @section:end imma_scaler_block_base

// @section:begin imma_scaler_f16_k32
struct ImmaScalerF16K32 : ImmaScalerBlockBase<ImmaScalerF16K32> {
    static constexpr int kSbRowWords = 17;  // 16 u32 + 1 pad (gcd(17,32)=1 -> 0 BC)

    template <int kBn, int kWarps>
    __device__ __forceinline__ static void stage_sb_chunk(
        uint32_t* s_sb, const void* scale_b, int n_base, int n_dim, int k_blks, int blk_base32, int warp_id, int lane
    ) {
        // Coalesced warp-per-row load: 32 contiguous fp16 scales packed into 16 u32 (0 STS.U16, 0 LDS.U16, 0 BC).
        const uint16_t* sb_u16 = reinterpret_cast<const uint16_t*>(scale_b);
        for (int r = warp_id; r < kBn; r += kWarps) {
            const int gn = n_base + r;
            const int gb = blk_base32 + lane;
            const uint32_t v0 = (gn < n_dim && gb < k_blks) ? static_cast<uint32_t>(sb_u16[static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + static_cast<size_t>(gb)]) : 0u;
            const uint32_t v1 = __shfl_down_sync(0xFFFFFFFFu, v0, 1);
            if ((lane & 1) == 0) {
                s_sb[r * kSbRowWords + (lane >> 1)] = v0 | (v1 << 16u);
            }
        }
    }

    __device__ __forceinline__ static float read_sb_local(const uint32_t* s_sb, int rn, int lblk) {
        const uint32_t w = s_sb[rn * kSbRowWords + (lblk >> 1)];
        return f16_bits_to_f32(static_cast<uint16_t>((w >> ((lblk & 1) * 16)) & 0xFFFFu));
    }
};
// @section:end imma_scaler_f16_k32

// @section:begin imma_scaler_e8m0_k32
struct ImmaScalerE8m0K32 : ImmaScalerBlockBase<ImmaScalerE8m0K32> {
    static constexpr int kSbRowWords = 9;  // 8 u32 + 1 pad (gcd(9,32)=1 -> 0 BC)

    template <int kBn, int kWarps>
    __device__ __forceinline__ static void stage_sb_chunk(
        uint32_t* s_sb, const void* scale_b, int n_base, int n_dim, int k_blks, int blk_base32, int warp_id, int lane
    ) {
        // Coalesced warp-per-row load: 32 contiguous e8m0 bytes = 1 sector (1.0x), packed into 8 u32 (0 STS.U8, 0 LDS.U8, 0 BC).
        // Kept single-path (branching uint32_t fast-path spilled 16B on s2_lean and regressed s3 +12.79%: 1.814 -> 2.046 ms at 2535 MHz).
        const uint8_t* sb_u8 = reinterpret_cast<const uint8_t*>(scale_b);
        for (int r = warp_id; r < kBn; r += kWarps) {
            const int gn = n_base + r;
            const int gb = blk_base32 + lane;
            const uint32_t b0 = (gn < n_dim && gb < k_blks) ? static_cast<uint32_t>(sb_u8[static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + static_cast<size_t>(gb)]) : 0u;
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
            if ((lane & 3) == 0) {
                s_sb[r * kSbRowWords + (lane >> 2)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }
    }

    __device__ __forceinline__ static float read_sb_local(const uint32_t* s_sb, int rn, int lblk) {
        const uint32_t w = s_sb[rn * kSbRowWords + (lblk >> 2)];
        return 0.5f * e8m0_to_f32((w >> ((lblk & 3) * 8)) & 0xFFu);
    }
};
// @section:end imma_scaler_e8m0_k32

// @section:begin imma_sm80
template <typename Policy, typename BStager, typename Scaler>
__device__ __forceinline__ void imma_gemm_sm80_body(
    uint32_t* s_sb,
    const uint4* __restrict__ a_u4, const void* __restrict__ b_raw, const float* __restrict__ scale_a, const void* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim) {
    using AccT = typename Scaler::AccT;
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = Policy::kBk, kBkU4 = kBk / 16, kStages = Policy::kStages;
    constexpr int kWarpsM = Policy::kWarpsM, kWarpsN = Policy::kWarpsN, kWm = (kBm / kWarpsM) / 16, kWn = (kBn / kWarpsN) / 8, kSubSteps = kBk / 32;

    __shared__ uint4 smem_a[kStages][kBm * kBkU4];
    __shared__ uint4 smem_b[kStages][kBn * kBkU4];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3;
    int tm = 0, tn = 0;
    cta_swizzle_2d_pow2<Policy::kGroupM>(static_cast<int>(gridDim.y), static_cast<int>(gridDim.x), tm, tn);
    const int m_base = tm * kBm, n_base = tn * kBn;
    const int k_tiles = k_dim / kBk, k_u4_stride = k_dim >> 4;
    const int warp_m0 = (wid / kWarpsN) * (kWm * 16), warp_n0 = (wid % kWarpsN) * (kWn * 8);

    AccT acc[kWm][kWn][4];
    zero_acc_3d(acc);

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < k_tiles) {
            stage_u4_tile_sm80<kBm, Policy>(smem_a[s], a_u4, m_base, s * kBk, m_dim, k_u4_stride, tid);
            BStager::template stage<Policy>(smem_b[s], b_raw, n_base, s * kBk, n_dim, k_dim, tid);
        }
        cp_async_commit();
    }

    for (int step = 0; step < k_tiles; ++step) {
        if constexpr (Scaler::kBlockScale) {
            const int k_blk_base = (step * kBk) >> 5;
            if ((k_blk_base & 31) == 0) {
                Scaler::template stage_sb_chunk<kBn, kWarpsM * kWarpsN>(s_sb, scale_b, n_base, n_dim, k_dim >> 5, k_blk_base, wid, lane);
            }
        }
        cp_async_wait_group<kStages - 2>();
        __syncthreads();

        const int cur = step % kStages;
        const int preload_step = step + (kStages - 1);
        const int nxt = preload_step % kStages;

        if constexpr (kSubSteps < 2) {
            if (preload_step < k_tiles) {
                stage_u4_tile_sm80<kBm, Policy>(smem_a[nxt], a_u4, m_base, preload_step * kBk, m_dim, k_u4_stride, tid);
                BStager::template stage<Policy>(smem_b[nxt], b_raw, n_base, preload_step * kBk, n_dim, k_dim, tid);
            }
            cp_async_commit();
        }

#pragma unroll
        for (int ks = 0; ks < kSubSteps; ++ks) {
            uint32_t b_frag[kWn][2];
            if constexpr ((kWn & 1) == 0) {
#pragma unroll
                for (int j = 0; j < kWn; j += 2) {
                    const int br = warp_n0 + (j + (lane >> 4)) * 8 + (lane & 7);
                    const int bc = swizzle_col_u4(br, ks * 2 + ((lane >> 3) & 1), Policy::kSwizzleShift, Policy::kSwizzleMask);
                    ldmatrix_x4(
                        b_frag[j][0], b_frag[j][1], b_frag[j + 1][0], b_frag[j + 1][1],
                        smem_u32_addr(smem_b[cur] + br * kBkU4 + bc)
                    );
                }
            } else {
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    const int br = warp_n0 + j * 8 + (lane & 7);
                    const int bc = swizzle_col_u4(br, ks * 2 + ((lane >> 3) & 1), Policy::kSwizzleShift, Policy::kSwizzleMask);
                    ldmatrix_x2(
                        b_frag[j][0], b_frag[j][1],
                        smem_u32_addr(smem_b[cur] + br * kBkU4 + bc)
                    );
                }
            }

            if constexpr (kSubSteps >= 2) {
                if (ks == 0) {
                    if (preload_step < k_tiles) {
                        stage_u4_tile_sm80<kBm, Policy>(smem_a[nxt], a_u4, m_base, preload_step * kBk, m_dim, k_u4_stride, tid);
                    }
                } else if (ks == 1) {
                    if (preload_step < k_tiles) {
                        BStager::template stage<Policy>(smem_b[nxt], b_raw, n_base, preload_step * kBk, n_dim, k_dim, tid);
                    }
                    cp_async_commit();
                }
            }

            float sa0_v[kWm], sa1_v[kWm], sb0_v[kWn], sb1_v[kWn];
            if constexpr (Scaler::kBlockScale) Scaler::template load_k32_scales<kWm, kWn, 16>(scale_a, s_sb, m_base, warp_m0, warp_n0, m_dim, k_dim >> 5, ((step * kBk) >> 5) + ks, grp, tg, sa0_v, sa1_v, sb0_v, sb1_v);

#pragma unroll
            for (int i = 0; i < kWm; ++i) {
                uint32_t a0, a1, a2, a3;
                const int ar = warp_m0 + i * 16 + (lane & 15);
                const int ac = swizzle_col_u4(ar, ks * 2 + (lane >> 4), Policy::kSwizzleShift, Policy::kSwizzleMask);
                ldmatrix_x4(a0, a1, a2, a3, smem_u32_addr(smem_a[cur] + ar * kBkU4 + ac));
#pragma unroll
                for (int j = 0; j < kWn; ++j) {
                    if constexpr (!Scaler::kBlockScale) {
                        mma_s8_m16n8k32(
                            acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                            a0, a1, a2, a3,
                            b_frag[j][0], b_frag[j][1],
                            acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]
                        );
                    } else {
                        int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        mma_s8_m16n8k32(
                            t0, t1, t2, t3,
                            a0, a1, a2, a3,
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
        if constexpr (Scaler::kBlockScale) __syncthreads();
    }

    cp_async_wait_group<0>();
    __syncthreads();

    // Reuse freed smem_a for a 0-BC swizzled, fully coalesced row-major global store epilogue.
    constexpr int kWarpsTot = kWarpsM * kWarpsN;
    constexpr int kEpiRows = kWarpsM * 8;
    static_assert(kStages * kBm * kBkU4 * 4 >= kEpiRows * kBn, "smem_a too small for coalesced epilogue");
    float* s_out = reinterpret_cast<float*>(&smem_a[0][0]);
    const int wr_swz = ((grp & 3) << 3) | ((grp >> 2) & 1);
    const int r_epi_w = (wid / kWarpsN) * 8 + grp;

#pragma unroll
    for (int i = 0; i < kWm; ++i) {
        const int gm0 = m_base + warp_m0 + i * 16 + grp;
        const int gm1 = gm0 + 8;
        const float sa0 = (!Scaler::kBlockScale && gm0 < m_dim) ? scale_a[gm0] : 1.0f;
        const float sa1 = (!Scaler::kBlockScale && gm1 < m_dim) ? scale_a[gm1] : 1.0f;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
            for (int j = 0; j < kWn; ++j) {
                const int c0 = warp_n0 + j * 8 + tg * 2;
                const int gn0 = n_base + c0;
                const int gn1 = gn0 + 1;
                float v0, v1;
                if constexpr (!Scaler::kBlockScale) {
                    const float sa = (rh == 0) ? sa0 : sa1;
                    const float sb0 = Scaler::load_b_row(scale_b, gn0, n_dim);
                    const float sb1 = Scaler::load_b_row(scale_b, gn1, n_dim);
                    v0 = static_cast<float>(acc[i][j][rh * 2]) * (sa * sb0);
                    v1 = static_cast<float>(acc[i][j][rh * 2 + 1]) * (sa * sb1);
                } else {
                    v0 = static_cast<float>(acc[i][j][rh * 2]);
                    v1 = static_cast<float>(acc[i][j][rh * 2 + 1]);
                }
                s_out[r_epi_w * kBn + (c0 ^ wr_swz)] = v0;
                s_out[r_epi_w * kBn + ((c0 + 1) ^ wr_swz)] = v1;
            }
            __syncthreads();
            for (int r_loc = wid; r_loc < kEpiRows; r_loc += kWarpsTot) {
                const int gm = m_base + (r_loc >> 3) * (kWm * 16) + i * 16 + rh * 8 + (r_loc & 7);
                if (gm < m_dim) {
                    const int rd_swz = ((r_loc & 3) << 3) | ((r_loc >> 2) & 1);
                    const size_t row_off = static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base);
                    for (int c = lane; c < kBn; c += 32) {
                        if (n_base + c < n_dim) {
                            d_c[row_off + static_cast<size_t>(c)] = s_out[r_loc * kBn + (c ^ rd_swz)];
                        }
                    }
                }
            }
            if (i * 2 + rh + 1 < kWm * 2) {
                __syncthreads();
            }
        }
    }
}

template <typename Policy, typename BStager, typename Scaler>
__device__ __forceinline__ void imma_gemm_sm80_impl(const uint4* __restrict__ a_u4, const void* __restrict__ b_raw, const float* __restrict__ scale_a, const void* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim) {
    if constexpr (Scaler::kBlockScale) {
        __shared__ uint32_t s_sb[Policy::kBn * Scaler::kSbRowWords];
        imma_gemm_sm80_body<Policy, BStager, Scaler>(s_sb, a_u4, b_raw, scale_a, scale_b, d_c, m_dim, n_dim, k_dim);
    } else {
        imma_gemm_sm80_body<Policy, BStager, Scaler>(nullptr, a_u4, b_raw, scale_a, scale_b, d_c, m_dim, n_dim, k_dim);
    }
}
// @section:end imma_sm80

// @section:begin imma_mxfp4_swapab_sm80
__device__ __forceinline__ uint32_t mxfp4_read_u32_sb_aligned(const uint8_t* base, size_t off, size_t total) {
    if (off >= total) return 0u;
    const size_t lo = off & ~size_t(3);
    const uint32_t sh = static_cast<uint32_t>((off & 3u) * 8u);
    if (sh == 0u) return *reinterpret_cast<const uint32_t*>(base + lo);
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(base + lo);
    const uint32_t w1 = (lo + 4u < total) ? *reinterpret_cast<const uint32_t*>(base + lo + 4u) : 0u;
    return __funnelshift_r(w0, w1, sh);
}

template <int kRows, int kStride, int kWarps>
__device__ __forceinline__ void mxfp4_stage_sb_u32(
    uint32_t s_sb[kRows * kStride], const uint8_t* sb, int r_base, int r_dim, int k_blks, int blk_base, int wid, int lane
) {
    const int row_in_w = lane >> 3;
    const int col = lane & 7;
    constexpr int kRowsPerPass = kWarps * 4;
    constexpr int kIters = (kRows + kRowsPerPass - 1) / kRowsPerPass;
    if ((k_blks & 3) == 0 && (reinterpret_cast<uintptr_t>(sb) & 3u) == 0u) {
        const uint32_t* sb32 = reinterpret_cast<const uint32_t*>(sb);
        const int kw = k_blks >> 2;
        const int wb = blk_base >> 2;
        uint32_t vals[kIters];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int r = wid * 4 + it * kRowsPerPass + row_in_w;
            const int gr = r_base + r;
            const int gw = wb + col;
            vals[it] = (r < kRows && gr < r_dim && gw < kw)
                ? sb32[static_cast<size_t>(gr) * static_cast<size_t>(kw) + gw]
                : 0u;
        }
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int r = wid * 4 + it * kRowsPerPass + row_in_w;
            if (r < kRows) {
                s_sb[r * kStride + (col ^ (r & 7))] = vals[it];
            }
        }
    } else {
        const size_t total = static_cast<size_t>(r_dim) * static_cast<size_t>(k_blks);
        for (int r0 = wid * 4; r0 < kRows; r0 += kRowsPerPass) {
            const int r = r0 + row_in_w;
            if (r < kRows) {
                const int gr = r_base + r;
                const int gb = blk_base + col * 4;
                s_sb[r * kStride + (col ^ (r & 7))] = (gr < r_dim && gb < k_blks)
                    ? mxfp4_read_u32_sb_aligned(sb, static_cast<size_t>(gr) * static_cast<size_t>(k_blks) + gb, total)
                    : 0u;
            }
        }
    }
}

__device__ __forceinline__ void mxfp4_mma_accum_pair(
    float acc0[4], float acc1[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    float s0_a, float s1_a, float s0_b, float s1_b, float sb0, float sb1
) {
    int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    mma_s8_m16n8k32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
    mma_s8_m16n8k32(u0, u1, u2, u3, a0, a1, a2, a3, b2, b3, 0, 0, 0, 0);
    acc0[0] = fmaf(static_cast<float>(t0), s0_a * sb0, acc0[0]);
    acc0[1] = fmaf(static_cast<float>(t1), s1_a * sb0, acc0[1]);
    acc0[2] = fmaf(static_cast<float>(t2), s0_a * sb1, acc0[2]);
    acc0[3] = fmaf(static_cast<float>(t3), s1_a * sb1, acc0[3]);
    acc1[0] = fmaf(static_cast<float>(u0), s0_b * sb0, acc1[0]);
    acc1[1] = fmaf(static_cast<float>(u1), s1_b * sb0, acc1[1]);
    acc1[2] = fmaf(static_cast<float>(u2), s0_b * sb1, acc1[2]);
    acc1[3] = fmaf(static_cast<float>(u3), s1_b * sb1, acc1[3]);
}

template <int kSbStr>
__device__ __forceinline__ void mxfp4_load_w_sb_pair(
    const uint4* s_w_cur, const uint32_t* s_sb,
    int rn0, int ks, int w_word_lo, uint32_t w_nib_sh, int sb_col, int sb_sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, float& sb0, float& sb1
) {
    const int rn1 = rn0 + 8;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s_w_cur[rn0 * 4 + (ks ^ ((rn0 >> 1) & 3))]);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s_w_cur[rn1 * 4 + (ks ^ ((rn1 >> 1) & 3))]);
    a0 = static_cast<uint32_t>(mxfp4_raw4_s8((p0[w_word_lo] >> w_nib_sh) & 0xFFFFu));
    a1 = static_cast<uint32_t>(mxfp4_raw4_s8((p1[w_word_lo] >> w_nib_sh) & 0xFFFFu));
    a2 = static_cast<uint32_t>(mxfp4_raw4_s8((p0[w_word_lo + 2] >> w_nib_sh) & 0xFFFFu));
    a3 = static_cast<uint32_t>(mxfp4_raw4_s8((p1[w_word_lo + 2] >> w_nib_sh) & 0xFFFFu));
    sb0 = e8m0_to_f32(static_cast<uint8_t>((s_sb[rn0 * kSbStr + (sb_col ^ (rn0 & 7))] >> sb_sh) & 0xFFu));
    sb1 = e8m0_to_f32(static_cast<uint8_t>((s_sb[rn1 * kSbStr + (sb_col ^ (rn1 & 7))] >> sb_sh) & 0xFFu));
}

template <typename Policy>
__device__ __forceinline__ void imma_mxfp4_swapab_sm80_impl(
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
    // General arbitrary-spread MXFP4 (E2M1 + E8M0 per-K32) SwapAB IMMA.16832.S8:
    // - Row-major XOR 0-BC s_w, 32-blk XOR 0-BC s_sb, 32B-coalesced 0-BC s_sa0..3 (<256f 1D scale vectors, 0 SHFL).
    // - 4-op mxfp4_raw4_s8, L2-bounded CTA swizzle, split cp.async overlap, 1-barrier pipelining, 0 B spill.
    using G = SwapAbTileGeom<Policy>;
    constexpr int kBk = Policy::kBk;
    constexpr int kBkU4 = kBk / 16;
    constexpr int kWBlk = kBk / 32;
    constexpr int kStages = Policy::kStages;
    constexpr int kSbStr = 8;
    constexpr int kWarps = Policy::kWarpsM * Policy::kWarpsN;
    static_assert(G::kBm == 64 && kWBlk == 4, "mxfp4_swapab requires kBm == 64 and kBk == 128");

    __shared__ uint4 s_x[kStages][G::kBm * kBkU4];
    __shared__ uint4 s_w[kStages][G::kBn * kWBlk];
    __shared__ uint32_t s_sb[G::kBn * kSbStr];
    __shared__ float s_sa0[128];
    __shared__ float s_sa1[128];
    __shared__ float s_sa2[128];
    __shared__ float s_sa3[128];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    int tm = 0, tn = 0;
    cta_swizzle_2d_pow2<Policy::kGroupM>(static_cast<int>(gridDim.y), static_cast<int>(gridDim.x), tm, tn);
    const int m_base = tm * G::kBm, n_base = tn * G::kBn;
    const int k_tiles = k_dim / kBk;
    const int k_u4_str = k_dim >> 4;
    const int k_blks = k_dim >> 5;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(b_raw);
    const uint8_t* sb_u8 = reinterpret_cast<const uint8_t*>(scale_b);

    float acc[G::kNSub][G::kG][4];
    zero_acc_3d(acc);

    auto stage_x = [&](int slot, int st) {
        stage_u4_tile_sm80<G::kBm, Policy>(s_x[slot], a_u4, m_base, st * kBk, m_dim, k_u4_str, tid);
    };
    auto stage_w = [&](int slot, int st) {
        const int kw0 = (st * kBk) >> 5;
        constexpr int kWTotal = G::kBn * kWBlk;
        constexpr int kWIters = (kWTotal + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int iter = 0; iter < kWIters; ++iter) {
            const int idx = iter * Policy::kThreads + tid;
            if (idx < kWTotal) {
                const int r = idx >> 2;
                const int c = idx & 3;
                const int gn = n_base + r;
                const int c_swz = c ^ ((r >> 1) & 3);
                uint4* dst = &s_w[slot][r * 4 + c_swz];
                if (gn < n_dim) {
                    cp_async_cg_16(smem_u32_addr(dst), w_u4 + static_cast<size_t>(gn) * static_cast<size_t>(k_blks) + kw0 + c);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    const int kw8 = k_blks >> 3;
    const bool sa_aligned8 = ((k_blks & 7) == 0);
    auto stage_sa8 = [&](int kb_b) {
        // 8 contiguous floats/row (32 B/row = 1.0x coalesced); XOR swz hits all 32 SMEM banks with 0-BC.
        const size_t row_str = sa_aligned8 ? (static_cast<size_t>(kw8) << 3) : static_cast<size_t>(k_blks);
        constexpr int kSaTotal = G::kBm * 8;
        constexpr int kSaIters = (kSaTotal + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
        for (int it = 0; it < kSaIters; ++it) {
            const int idx = it * Policy::kThreads + tid;
            if (idx < kSaTotal) {
                const int r = idx >> 3;
                const int c8 = idx & 7;
                const int gr = m_base + r;
                const int gb = kb_b + c8;
                const float v = (gr < m_dim && gb < k_blks)
                    ? scale_a[static_cast<size_t>(gr) * row_str + gb]
                    : 0.0f;
                const int swz = ((c8 & 3) << 3) | ((c8 >> 2) << 2);
                const int off = (c8 & 1) * 64 + (r ^ swz);
                float* dst = ((c8 & 4) == 0) ? (((c8 & 2) == 0) ? s_sa0 : s_sa1) : (((c8 & 2) == 0) ? s_sa2 : s_sa3);
                dst[off] = v;
            }
        }
    };

    if (k_tiles > 0) {
        stage_x(0, 0);
        stage_w(0, 0);
    }
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    const int mat = lane >> 3;
    const int lr = lane & 7;
    const int xr_ld = wm * G::kMPerW + ((mat >> 1) << 3) + lr;
    const uint32_t sx_ld0 = smem_u32_addr(s_x[0] + xr_ld * kBkU4 + swizzle_col_u4(xr_ld, mat & 1, Policy::kSwizzleShift, Policy::kSwizzleMask));

    for (int step = 0; step < k_tiles; ++step) {
        const int kb_base = (step * kBk) >> 5;
        const bool need_sa = ((kb_base & 7) == 0);
        const bool need_sb = ((kb_base & 31) == 0);
        if (need_sa) {
            stage_sa8(kb_base);
        }
        if (need_sb) {
            mxfp4_stage_sb_u32<G::kBn, kSbStr, kWarps>(s_sb, sb_u8, n_base, n_dim, k_blks, kb_base, wid, lane);
        }
        if (need_sa || need_sb) {
            __syncthreads();
        }

        const int cur = step & 1;
        const int ps = step + 1;
        const int nxt = ps & 1;
        const bool has_nxt = (ps < k_tiles);

        const uint32_t sx_cur = sx_ld0 + static_cast<uint32_t>(cur * G::kBm * kBkU4 * 16);
        const float* sa_lo = (cur == 0) ? s_sa0 : s_sa2;
        const float* sa_hi = (cur == 0) ? s_sa1 : s_sa3;
        const int sa_half_swz = cur << 2;
        const int lblk_base = kb_base & 31;
        const int w_word_lo = tg >> 1;
        const uint32_t w_nib_sh = (tg & 1) ? 16u : 0u;

#pragma unroll
        for (int ks = 0; ks < kWBlk; ++ks) {
            if (has_nxt && ks == 0) {
                stage_x(nxt, ps);
            }
            if (has_nxt && ks == 2) {
                stage_w(nxt, ps);
                cp_async_commit();
            }
            const int lblk = lblk_base + ks;
            const int sb_col = lblk >> 2;
            const int sb_sh = (lblk & 3) * 8;
            const float* sa_k = ((ks < 2) ? sa_lo : sa_hi) + (ks & 1) * 64;
            const int sa_swz = (ks << 3) | sa_half_swz;
            if constexpr (G::kNSub == 1) {
                uint32_t a0, a1, a2, a3;
                float sb0, sb1;
                mxfp4_load_w_sb_pair<kSbStr>(s_w[cur], s_sb, wn * G::kNPerW + grp, ks, w_word_lo, w_nib_sh, sb_col, sb_sh, a0, a1, a2, a3, sb0, sb1);
#pragma unroll
                for (int mp = 0; mp < G::kMp; ++mp) {
                    uint32_t b0, b1, b2, b3;
                    const uint32_t addr = (sx_cur + static_cast<uint32_t>(mp * 16 * kBkU4 * 16)) ^ static_cast<uint32_t>(ks * 32);
                    ldmatrix_x4(b0, b1, b2, b3, addr);
                    const int mr0 = wm * G::kMPerW + mp * 16 + tg * 2;
                    const float2 f0 = *reinterpret_cast<const float2*>(&sa_k[mr0 ^ sa_swz]);
                    const float2 f1 = *reinterpret_cast<const float2*>(&sa_k[(mr0 + 8) ^ sa_swz]);
                    mxfp4_mma_accum_pair(
                        acc[0][mp * 2], acc[0][mp * 2 + 1], a0, a1, a2, a3, b0, b1, b2, b3,
                        f0.x, f0.y, f1.x, f1.y, sb0, sb1
                    );
                }
            } else {
                uint32_t b_frag[G::kMp][4];
                float sa0_a[G::kMp], sa1_a[G::kMp], sa0_b[G::kMp], sa1_b[G::kMp];
#pragma unroll
                for (int mp = 0; mp < G::kMp; ++mp) {
                    const uint32_t addr = (sx_cur + static_cast<uint32_t>(mp * 16 * kBkU4 * 16)) ^ static_cast<uint32_t>(ks * 32);
                    ldmatrix_x4(b_frag[mp][0], b_frag[mp][1], b_frag[mp][2], b_frag[mp][3], addr);
                    const int mr0 = wm * G::kMPerW + mp * 16 + tg * 2;
                    const float2 f0 = *reinterpret_cast<const float2*>(&sa_k[mr0 ^ sa_swz]);
                    const float2 f1 = *reinterpret_cast<const float2*>(&sa_k[(mr0 + 8) ^ sa_swz]);
                    sa0_a[mp] = f0.x;
                    sa1_a[mp] = f0.y;
                    sa0_b[mp] = f1.x;
                    sa1_b[mp] = f1.y;
                }
#pragma unroll
                for (int ns = 0; ns < G::kNSub; ++ns) {
                    uint32_t a0, a1, a2, a3;
                    float sb0, sb1;
                    mxfp4_load_w_sb_pair<kSbStr>(s_w[cur], s_sb, wn * G::kNPerW + ns * 16 + grp, ks, w_word_lo, w_nib_sh, sb_col, sb_sh, a0, a1, a2, a3, sb0, sb1);
#pragma unroll
                    for (int mp = 0; mp < G::kMp; ++mp) {
                        mxfp4_mma_accum_pair(
                            acc[ns][mp * 2], acc[ns][mp * 2 + 1], a0, a1, a2, a3,
                            b_frag[mp][0], b_frag[mp][1], b_frag[mp][2], b_frag[mp][3],
                            sa0_a[mp], sa1_a[mp], sa0_b[mp], sa1_b[mp], sb0, sb1
                        );
                    }
                }
            }
        }
        if (has_nxt) {
            cp_async_wait_group<0>();
        }
        __syncthreads();
    }

#pragma unroll
    for (int ns = 0; ns < G::kNSub; ++ns) {
        const int c0 = n_base + wn * G::kNPerW + ns * 16 + grp;
        const int c1 = c0 + 8;
#pragma unroll
        for (int g = 0; g < G::kG; ++g) {
            const int r0 = m_base + wm * G::kMPerW + g * 8 + tg * 2;
            const int r1 = r0 + 1;
            if (r0 < m_dim && c0 < n_dim) d_c[static_cast<size_t>(r0) * static_cast<size_t>(n_dim) + c0] = 0.5f * acc[ns][g][0];
            if (r1 < m_dim && c0 < n_dim) d_c[static_cast<size_t>(r1) * static_cast<size_t>(n_dim) + c0] = 0.5f * acc[ns][g][1];
            if (r0 < m_dim && c1 < n_dim) d_c[static_cast<size_t>(r0) * static_cast<size_t>(n_dim) + c1] = 0.5f * acc[ns][g][2];
            if (r1 < m_dim && c1 < n_dim) d_c[static_cast<size_t>(r1) * static_cast<size_t>(n_dim) + c1] = 0.5f * acc[ns][g][3];
        }
    }
}
// @section:end imma_mxfp4_swapab_sm80

// @section:begin imma_sm75
template <typename Policy, typename BStager, typename Scaler>
__device__ __forceinline__ void imma_gemm_sm75_impl(
    const uint4* __restrict__ a_u4, const void* __restrict__ b_raw, const float* __restrict__ scale_a, const void* __restrict__ scale_b,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    using AccT = typename Scaler::AccT;
    constexpr int kBm = Policy::kBm, kBn = Policy::kBn, kBk = Policy::kBk;
    constexpr int kBkU4 = kBk / 16, kWm = (kBm / Policy::kWarpsM) / 8, kWn = (kBn / Policy::kWarpsN) / 8;
    constexpr int kSubSteps = kBk / 16;

    __shared__ uint4 smem_a[2][kBm * kBkU4];
    __shared__ uint4 smem_b[2][kBn * kBkU4];
    __shared__ uint32_t s_sb[Scaler::kBlockScale ? (kBn * Scaler::kSbRowWords) : 1];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * kBm, n_base = static_cast<int>(blockIdx.x) * kBn;
    const int k_tiles = k_dim / kBk, k_u4_stride = k_dim >> 4, k_blks = k_dim >> 5;
    const int warp_m0 = wm * (kWm * 8), warp_n0 = wn * (kWn * 8);

    AccT acc[kWm][kWn][2];
    zero_acc_3d(acc);

    for (int step = 0; step < k_tiles; ++step) {
        const int cur = step & 1;
        stage_u4_tile_sm75<kBm, Policy>(smem_a[cur], a_u4, m_base, step * kBk, m_dim, k_u4_stride, tid);
        BStager::template stage<Policy>(smem_b[cur], b_raw, n_base, step * kBk, n_dim, k_dim, tid);
        __syncthreads();

        const int k_blk_base = (step * kBk) >> 5;
        if constexpr (Scaler::kBlockScale) {
            if ((k_blk_base & 31) == 0) {
                Scaler::template stage_sb_chunk<kBn, Policy::kWarpsM * Policy::kWarpsN>(s_sb, scale_b, n_base, n_dim, k_blks, k_blk_base, wid, lane);
                __syncthreads();
            }
        }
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

            float sa0_v[kWm], sb0_v[kWn], sb1_v[kWn];
            if constexpr (Scaler::kBlockScale) {
                Scaler::template load_k32_scales<kWm, kWn, 8>(
                    scale_a, s_sb, m_base, warp_m0, warp_n0, m_dim, k_blks,
                    k_blk_base + (ks >> 1), grp, tg, sa0_v, sa0_v, sb0_v, sb1_v
                );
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
        const int gm0 = m_base + warp_m0 + i * 8 + grp;
        const float sa0 = (!Scaler::kBlockScale && gm0 < m_dim) ? scale_a[gm0] : 1.0f;
#pragma unroll
        for (int j = 0; j < kWn; ++j) {
            const int gn0 = n_base + warp_n0 + j * 8 + tg * 2;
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
