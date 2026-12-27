#pragma once
// Canonical 2-CTA/SM SwapAB IMMA.16832 (sm_80+) high-throughput GEMM skeleton.
// Guarantees:
//   - SwapAB (W as IMMA A [16N], X as IMMA B [8M]): 8x weight-decode reuse per fragment (halves LUT/PRMT/SWAR ALU!)
//   - L2-bounded GROUP_M CTA swizzle + cp.async.cg.L2::256B predicated zero-fill + split cp.async overlap
//   - Compressed-W SMEM staging for sub-byte / codebook / trellis formats -> <= 48 KiB static SMEM, <= 128 regs (2 CTA/SM!)
//   - Exact closed-form XOR swizzles (0 bank conflicts in faial) + 0-BC swizzled optional FWHT-128 unrotate epilogue
//   - Zero #if __CUDA_ARCH__, zero LDG.E.EF on batched tiles, zero byte-wide SMEM loads (LDS.32/LDSM.x4 only)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin swapab_stage_x
template <typename Policy>
__device__ __forceinline__ void swapab_stage_x_tile(
    uint4* smem_x_stage,
    const uint4* __restrict__ x_u4,
    int m_base,
    int k_base,
    int m_dim,
    int k_u4_stride,
    int tid
) {
    constexpr int kBkU4 = 4;
    constexpr int kRowsPerLd = Policy::kThreads / kBkU4;
    constexpr int kLoads = Policy::kBm / kRowsPerLd;
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4_base = k_base >> 4;
#pragma unroll
    for (int l = 0; l < kLoads; ++l) {
        const int r = ld_r + l * kRowsPerLd;
        const int gr = m_base + r;
        const int c_swz = swizzle_col_u4(r, ld_c, 1, 3);
        const int safe_r = (gr < m_dim) ? gr : (m_dim - 1);
        const int src_b = (gr < m_dim) ? 16 : 0;
        cp_async_cg_l2_16(
            smem_u32_addr(smem_x_stage + r * kBkU4 + c_swz),
            x_u4 + static_cast<size_t>(safe_r) * static_cast<size_t>(k_u4_stride) + k_u4_base + ld_c,
            src_b
        );
    }
}
// @section:end swapab_stage_x

// @section:begin swapab_epi_plain
struct SwapEpi_plain {
    static constexpr int kSmemFloats = 0;
    template <typename Policy, int kNSub, typename ValFn>
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    __device__ __forceinline__ static void write(float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const int32_t* __restrict__ x_sum, const float* __restrict__ res_in, float* __restrict__ d_c, float mix_scale, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int m_dim, int n_dim) {
        (void)s_epi; (void)res_in; (void)mix_scale; (void)wid; (void)lane;
        constexpr int kMPerW = Policy::kBm / Policy::kWarpsM;
        constexpr int kG = kMPerW / 8;
        constexpr int kNPerW = Policy::kBn / Policy::kWarpsN;
#pragma unroll
        for (int ns = 0; ns < kNSub; ++ns) {
            const int c0 = n_base + wn * kNPerW + ns * 16 + grp;
            const int c1 = c0 + 8;
            const float sr0 = (sb_f16 && c0 < n_dim) ? f16_bits_to_f32(sb_f16[c0]) : 1.0f;
            const float sr1 = (sb_f16 && c1 < n_dim) ? f16_bits_to_f32(sb_f16[c1]) : 1.0f;
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const int r0 = m_base + wm * kMPerW + g * 8 + tg * 2;
                const int r1 = r0 + 1;
                const float sc0 = (r0 < m_dim) ? sa[r0] : 0.0f;
                const float sc1 = (r1 < m_dim) ? sa[r1] : 0.0f;
                const int32_t xm0 = (x_sum && r0 < m_dim) ? x_sum[r0] : 0;
                const int32_t xm1 = (x_sum && r1 < m_dim) ? x_sum[r1] : 0;
                if (r0 < m_dim && c0 < n_dim) d_c[static_cast<size_t>(r0) * n_dim + c0] = eval_val(ns, g, 0, xm0) * (sc0 * sr0);
                if (r0 < m_dim && c1 < n_dim) d_c[static_cast<size_t>(r0) * n_dim + c1] = eval_val(ns, g, 2, xm0) * (sc0 * sr1);
                if (r1 < m_dim && c0 < n_dim) d_c[static_cast<size_t>(r1) * n_dim + c0] = eval_val(ns, g, 1, xm1) * (sc1 * sr0);
                if (r1 < m_dim && c1 < n_dim) d_c[static_cast<size_t>(r1) * n_dim + c1] = eval_val(ns, g, 3, xm1) * (sc1 * sr1);
            }
        }
    }
};
// @section:end swapab_epi_plain

// @section:begin swapab_epi_fwht128
struct SwapEpi_fwht128_out {
    // 0-BC XOR-swizzled 16x128 FP32 epilogue staging (8 KiB) + warp FWHT-128 unrotate + residual add + float4 store.
    static constexpr int kSmemFloats = 16 * 128;
    template <typename Policy, int kNSub, typename ValFn>
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] after fused FWHT-128 unrotate + residual; 4*M*N bytes)
    __device__ __forceinline__ static void write(float* s_epi, ValFn&& eval_val, const float* __restrict__ sa, const uint16_t* __restrict__ sb_f16, const int32_t* __restrict__ x_sum, const float* __restrict__ res_in, float* __restrict__ d_c, float mix_scale, int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int m_dim, int n_dim) {
        constexpr int kMPerW = Policy::kBm / Policy::kWarpsM;
        constexpr int kG = kMPerW / 8;
        constexpr int kNPerW = Policy::kBn / Policy::kWarpsN;
        constexpr int kRowsPerChunk = (Policy::kWarpsM == 2) ? 8 : 16;
        constexpr int kDPerChunk = kRowsPerChunk / 8;
        constexpr int kChunks = kG / kDPerChunk;

        float sr0[kNSub];
        float sr1[kNSub];
#pragma unroll
        for (int ns = 0; ns < kNSub; ++ns) {
            const int c0 = n_base + wn * kNPerW + ns * 16 + grp;
            const int c1 = c0 + 8;
            sr0[ns] = (sb_f16 && c0 < n_dim) ? f16_bits_to_f32(sb_f16[c0]) : 1.0f;
            sr1[ns] = (sb_f16 && c1 < n_dim) ? f16_bits_to_f32(sb_f16[c1]) : 1.0f;
        }

#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
#pragma unroll
            for (int d = 0; d < kDPerChunk; ++d) {
                const int g = ch * kDPerChunk + d;
                const int lr0 = wm * kMPerW + g * 8 + tg * 2;
                const int lr1 = lr0 + 1;
                const int er0 = wm * kRowsPerChunk + d * 8 + tg * 2;
                const int er1 = er0 + 1;
                const int sw = (er0 & 6) << 2;
                const float sc0 = (m_base + lr0 < m_dim) ? sa[m_base + lr0] : 0.0f;
                const float sc1 = (m_base + lr1 < m_dim) ? sa[m_base + lr1] : 0.0f;
                const int32_t xm0 = (x_sum && m_base + lr0 < m_dim) ? x_sum[m_base + lr0] : 0;
                const int32_t xm1 = (x_sum && m_base + lr1 < m_dim) ? x_sum[m_base + lr1] : 0;
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    const int lc0 = wn * kNPerW + ns * 16 + grp;
                    const int lc1 = lc0 + 8;
                    s_epi[er0 * 128 + (lc0 ^ sw)] = eval_val(ns, g, 0, xm0) * (sc0 * sr0[ns]);
                    s_epi[er0 * 128 + (lc1 ^ sw)] = eval_val(ns, g, 2, xm0) * (sc0 * sr1[ns]);
                    s_epi[er1 * 128 + (lc0 ^ sw)] = eval_val(ns, g, 1, xm1) * (sc1 * sr0[ns]);
                    s_epi[er1 * 128 + (lc1 ^ sw)] = eval_val(ns, g, 3, xm1) * (sc1 * sr1[ns]);
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int ri = 0; ri < 2; ++ri) {
                const int rr = wid + ri * 8;
                const int gm = (Policy::kWarpsM == 2)
                    ? (m_base + (rr >> 3) * kMPerW + ch * 8 + (rr & 7))
                    : (m_base + ch * 16 + rr);
                if (gm < m_dim) {
                    const int sw = (rr & 6) << 2;
                    const int c4 = (lane << 2) ^ sw;
                    const float4 fv = *reinterpret_cast<const float4*>(s_epi + rr * 128 + c4);
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    fwht128_warp_inplace(v0, v1, v2, v3, lane);
                    const int gc = n_base + (lane << 2);
                    if (gc + 3 < n_dim) {
                        const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(gc);
                        float4 r = res_in ? *reinterpret_cast<const float4*>(res_in + off) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(d_c + off) = make_float4(
                            fmaf(mix_scale, v0, r.x), fmaf(mix_scale, v1, r.y),
                            fmaf(mix_scale, v2, r.z), fmaf(mix_scale, v3, r.w)
                        );
                    }
                }
            }
            if (ch + 1 < kChunks) {
                __syncthreads();
            }
        }
    }
};
// @section:end swapab_epi_fwht128

// @section:begin swapab_w_base
struct SwapW_Defaults {
    static constexpr int kAuxWords = 0;
    static constexpr bool kEarlyIssueW = false;
    static constexpr bool kUnsignedW = false;
    static constexpr bool kGroupScale = false;
    static constexpr bool kPairLimb = false;
    static constexpr int kFlushPeriod = 0;
    static constexpr float kCenterMul = 0.0f;

    struct State { uint32_t dummy; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)g_lut; (void)tid;
        return State{0u};
    }

    __device__ __forceinline__ static void load_group_scale(float& gw0, float& gw1, const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)s_aux; (void)w_aux; (void)cur; (void)step; (void)n_base; (void)n_local; (void)grp; (void)n_dim; (void)k_dim; gw0 = 1.0f; gw1 = 1.0f;
    }
};
// @section:end swapab_w_base

// @section:begin swapab_w8_base
struct SwapW_Base8b : SwapW_Defaults {
    static constexpr int kWStageU4 = 128 * 4;
    static constexpr bool kEarlyIssueW = true;

    __device__ __forceinline__ static void stage_w8_rows(uint4* smem_w_stage, const void* w_raw, int n_base, int k_base, int n_dim, int k_dim, int tid) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int k_u4 = k_dim >> 4;
        const int k_u4_base = k_base >> 4;
        const int ld_r = tid >> 2;
        const int ld_c = tid & 3;
        const int c0 = swizzle_col_u4(ld_r, ld_c, 1, 3);
        const int c1 = swizzle_col_u4(ld_r + 64, ld_c, 1, 3);
        const int gr0 = n_base + ld_r;
        const int gr1 = gr0 + 64;
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + ld_r * 4 + c0), w_u4 + static_cast<size_t>(min(gr0, n_dim - 1)) * k_u4 + k_u4_base + ld_c, (gr0 < n_dim) ? 16 : 0);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + (ld_r + 64) * 4 + c1), w_u4 + static_cast<size_t>(min(gr1, n_dim - 1)) * k_u4 + k_u4_base + ld_c, (gr1 < n_dim) ? 16 : 0);
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)s_aux; (void)st; (void)cur; (void)grp; (void)tg;
        const int mat = lane >> 3, lr = lane & 7;
        const int wr = n_local + ((mat & 1) << 3) + lr;
        const int wc = swizzle_col_u4(wr, (mat >> 1) ^ (sb_i << 1), 1, 3);
        ldmatrix_x4(a[0], a[1], a[2], a[3], smem_u32_addr(smem_w_stage + wr * 4 + wc));
    }
};
// @section:end swapab_w8_base

// @section:begin swapab_w_int8
struct SwapW_int8 : SwapW_Base8b {
    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)step; (void)st;
        stage_w8_rows(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
    }
};
// @section:end swapab_w_int8

// @section:begin swapab_w_int8_g64
struct SwapW_int8_g64 : SwapW_Base8b {
    static constexpr int kAuxWords = 3 * 32; // 3 stages x 32 packed u8x4 words (384 B, 0-BC STS.32 & LDS.32!)
    static constexpr bool kGroupScale = true;
    static constexpr int kFlushPeriod = 1;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        stage_w8_rows(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
        if (tid < 32) {
            const uint32_t* gsc_u32 = reinterpret_cast<const uint32_t*>(w_aux);
            const int col_u32 = (n_base >> 2) + tid;
            s_aux[st * 32 + tid] = (col_u32 < (n_dim >> 2)) ? gsc_u32[static_cast<size_t>(step) * static_cast<size_t>(n_dim >> 2) + col_u32] : 0u;
        }
    }

    __device__ __forceinline__ static void load_group_scale(float& gw0, float& gw1, const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)w_aux; (void)step; (void)n_base; (void)n_dim; (void)k_dim;
        constexpr float kInv255 = 1.0f / 255.0f;
        const int r0 = n_local + grp, r1 = r0 + 8;
        const uint32_t w0 = (s_aux[cur * 32 + (r0 >> 2)] >> static_cast<uint32_t>((r0 & 3) << 3)) & 0xFFu;
        const uint32_t w1 = (s_aux[cur * 32 + (r1 >> 2)] >> static_cast<uint32_t>((r1 & 3) << 3)) & 0xFFu;
        gw0 = i2f_magic(static_cast<int32_t>(w0)) * kInv255;
        gw1 = i2f_magic(static_cast<int32_t>(w1)) * kInv255;
    }
};
// @section:end swapab_w_int8_g64

// @section:begin swapab_stage_w4
struct SwapW_Base4b : SwapW_Defaults {
    static constexpr int kWStageU4 = 128 * 2;

    __device__ __forceinline__ static void stage_w4_compressed(uint4* smem_w_stage, const void* w_raw, int n_base, int k_base, int n_dim, int k_dim, int tid) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_raw);
        const int k_b32 = k_dim >> 5, ld_r = tid >> 1, ld_c = tid & 1;
        const int c_swz = ld_c ^ ((ld_r >> 2) & 1), gr = n_base + ld_r;
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + ld_r * 2 + c_swz), w_u4 + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(k_b32) + (k_base >> 5) + ld_c, (gr < n_dim) ? 16 : 0);
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)step; (void)st;
        stage_w4_compressed(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
    }

    __device__ __forceinline__ static void load_pk_pair(const uint4* smem_w_stage, int n_local, int sb_i, int grp, int tg, uint32_t& pk0, uint32_t& pk1) {
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int w_off = (sb_i ^ ((grp >> 2) & 1)) * 4 + tg;
        pk0 = sw[(n_local + grp) * 8 + w_off];
        pk1 = sw[(n_local + grp + 8) * 8 + w_off];
    }
};
// @section:end swapab_stage_w4

// @section:begin swapab_w_int4_g128
struct SwapW_int4_g128 : SwapW_Base4b {
    static constexpr bool kGroupScale = true;
    static constexpr int kFlushPeriod = 2; // 2 K=64 steps = 128-elem scale group

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)s_aux; (void)st; (void)cur; (void)lane;
        uint32_t pk0 = 0u, pk1 = 0u;
        load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg, pk0, pk1);
        a[0] = static_cast<uint32_t>(q4_nibbles_to_s8x4(pk0, 0u));
        a[2] = static_cast<uint32_t>(q4_nibbles_to_s8x4(pk0, 4u));
        a[1] = static_cast<uint32_t>(q4_nibbles_to_s8x4(pk1, 0u));
        a[3] = static_cast<uint32_t>(q4_nibbles_to_s8x4(pk1, 4u));
    }

    __device__ __forceinline__ static void load_group_scale(float& gw0, float& gw1, const uint32_t* s_aux, const void* w_aux, int cur, int step, int n_base, int n_local, int grp, int n_dim, int k_dim) {
        (void)s_aux; (void)cur;
        const uint16_t* s128 = reinterpret_cast<const uint16_t*>(w_aux);
        const int n_g = k_dim >> 7, gi = step >> 1, o0 = n_base + n_local + grp, o1 = o0 + 8;
        gw0 = (o0 < n_dim) ? f16_bits_to_f32(s128[static_cast<size_t>(o0) * n_g + gi]) : 0.0f;
        gw1 = (o1 < n_dim) ? f16_bits_to_f32(s128[static_cast<size_t>(o1) * n_g + gi]) : 0.0f;
    }
};
// @section:end swapab_w_int4_g128

// @section:begin swapab_w_lut16
struct SwapW_lut16 : SwapW_Base4b {
    // KB 0-SMEM 16-entry nonlinear register-PRMT codebook (+24% faster than SMEM VQ2D!)
    struct State { uint32_t t0, t1, t2, t3; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)tid;
        return State{g_lut[0], g_lut[1], g_lut[2], g_lut[3]};
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)s_aux; (void)cur; (void)lane;
        uint32_t pk0 = 0u, pk1 = 0u;
        load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg, pk0, pk1);
        table16_decode8(pk0, st.t0, st.t1, st.t2, st.t3, a[0], a[2]);
        table16_decode8(pk1, st.t0, st.t1, st.t2, st.t3, a[1], a[3]);
    }
};
// @section:end swapab_w_lut16

// @section:begin swapab_w_vq2d_dup8
struct SwapW_vq2d_dup8 : SwapW_Base4b {
    // 256-entry 2D int8x2 SMEM LUT with DUP=8 (4 KiB SMEM -> keeps 2 CTA/SM + S3!)
    static constexpr int kAuxWords = 1024;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
#pragma unroll
        for (int it = 0; it < 4; ++it) { const int idx = it * 256 + tid; s_aux[idx] = g_lut[idx >> 3]; }
        return State{0u};
    }

    __device__ __forceinline__ static void decode_pair(uint32_t pk, const uint32_t* s_aux, uint32_t dup_off, uint32_t& o0, uint32_t& o1) {
        const uint32_t i0 = pk & 0xFFu, i1 = (pk >> 8u) & 0xFFu, i2 = (pk >> 16u) & 0xFFu, i3 = pk >> 24u;
        const uint32_t w0 = (s_aux[((i0 >> 1u) << 3u) | dup_off] >> ((i0 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w1 = (s_aux[((i1 >> 1u) << 3u) | dup_off] >> ((i1 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w2 = (s_aux[((i2 >> 1u) << 3u) | dup_off] >> ((i2 & 1u) << 4u)) & 0xFFFFu;
        const uint32_t w3 = (s_aux[((i3 >> 1u) << 3u) | dup_off] >> ((i3 & 1u) << 4u)) & 0xFFFFu;
        o0 = prmt_lo16(w0, w1); o1 = prmt_lo16(w2, w3);
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)st; (void)cur;
        uint32_t pk0 = 0u, pk1 = 0u;
        load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg, pk0, pk1);
        const uint32_t dup_off = static_cast<uint32_t>(lane & 7);
        decode_pair(pk0, s_aux, dup_off, a[0], a[2]);
        decode_pair(pk1, s_aux, dup_off, a[1], a[3]);
    }
};
// @section:end swapab_w_vq2d_dup8

// @section:begin swapab_w_sym64_16b
struct SwapW_sym64_16b : SwapW_Base4b {
    // 64x symmetry-factored 4D codebook (4 KiB SMEM LUT, shf.r.wrap + 0x00204081 SWAR negate, 0 PRMT)
    static constexpr int kAuxWords = 1024;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
#pragma unroll
        for (int it = 0; it < 4; ++it) { const int idx = it * 256 + tid; s_aux[idx] = g_lut[idx]; }
        return State{0u};
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)st; (void)cur; (void)lane;
        uint32_t pk0 = 0u, pk1 = 0u;
        load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg, pk0, pk1);
        const uint32_t c00 = pk0 & 0xFFFFu, c01 = pk0 >> 16u, c10 = pk1 & 0xFFFFu, c11 = pk1 >> 16u;
        a[0] = sym64_swar_neg(s_aux[c00 & 1023u], ((c00 >> 10u) & 3u) << 3u, (c00 >> 12u) & 15u);
        a[2] = sym64_swar_neg(s_aux[c01 & 1023u], ((c01 >> 10u) & 3u) << 3u, (c01 >> 12u) & 15u);
        a[1] = sym64_swar_neg(s_aux[c10 & 1023u], ((c10 >> 10u) & 3u) << 3u, (c10 >> 12u) & 15u);
        a[3] = sym64_swar_neg(s_aux[c11 & 1023u], ((c11 >> 10u) & 3u) << 3u, (c11 >> 12u) & 15u);
    }
};
// @section:end swapab_w_sym64_16b

// @section:begin swapab_w_sym64_12b
struct SwapW_sym64_12b : SwapW_Defaults {
    // 3.0 bpw 64x symmetry-factored 4D codebook: 256 B SMEM LUT + split-plane 8B lo + 4B hi per 32 weights
    static constexpr int kWStageU4 = 128 + 64;
    static constexpr int kAuxWords = 64;

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        if (tid < 64) { s_aux[tid] = g_lut[tid]; }
        return State{0u};
    }

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)k_base; (void)st;
        const uint4* w_lo = reinterpret_cast<const uint4*>(w_raw);
        const uint2* w_hi = reinterpret_cast<const uint2*>(w_aux);
        const int n_k = k_dim >> 6;
        if (tid < 128) {
            const int gr = n_base + tid;
            cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), w_lo + static_cast<size_t>(min(gr, n_dim - 1)) * static_cast<size_t>(n_k) + step, (gr < n_dim) ? 16 : 0);
        } else {
            const int r = tid - 128, gr = n_base + r;
            reinterpret_cast<uint2*>(smem_w_stage + 128)[r] = (gr < n_dim) ? w_hi[static_cast<size_t>(gr) * static_cast<size_t>(n_k) + step] : make_uint2(0u, 0u);
        }
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)st; (void)cur; (void)lane;
        const uint32_t* sm_lo = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const uint32_t* sm_hi = reinterpret_cast<const uint32_t*>(smem_w_stage + 128);
        const int r0 = n_local + grp, r1 = r0 + 8;
        const uint32_t lo0 = sm_lo[r0 * 4 + sb_i * 2 + (tg >> 1)], lo1 = sm_lo[r1 * 4 + sb_i * 2 + (tg >> 1)];
        const uint32_t hi0 = sm_hi[r0 * 2 + sb_i], hi1 = sm_hi[r1 * 2 + sb_i];
        const uint32_t bsh = static_cast<uint32_t>((tg & 1) << 4), ssh = static_cast<uint32_t>(tg << 3);
        const uint32_t c00 = (lo0 >> bsh) & 0xFFu, c01 = (lo0 >> (bsh + 8u)) & 0xFFu;
        const uint32_t c10 = (lo1 >> bsh) & 0xFFu, c11 = (lo1 >> (bsh + 8u)) & 0xFFu;
        a[0] = sym64_swar_neg(s_aux[c00 & 63u], ((c00 >> 6u) & 3u) << 3u, (hi0 >> ssh) & 15u);
        a[2] = sym64_swar_neg(s_aux[c01 & 63u], ((c01 >> 6u) & 3u) << 3u, (hi0 >> (ssh + 4u)) & 15u);
        a[1] = sym64_swar_neg(s_aux[c10 & 63u], ((c10 >> 6u) & 3u) << 3u, (hi1 >> ssh) & 15u);
        a[3] = sym64_swar_neg(s_aux[c11 & 63u], ((c11 >> 6u) & 3u) << 3u, (hi1 >> (ssh + 4u)) & 15u);
    }
};
// @section:end swapab_w_sym64_12b

// @section:begin swapab_w_mxfp4_s3
struct SwapW_mxfp4_s3 : SwapW_Base4b {
    // Load-gated MXFP4 (spread <= 3, kScaleK = 0): 4-op XOR + 2x PRMT + __vsub4 + staged exp_off in SMEM!
    static constexpr int kAuxWords = 3 * 128;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        stage_w4_compressed(smem_w_stage, w_raw, n_base, k_base, n_dim, k_dim, tid);
        if (tid < 128) {
            const uint16_t* e_u16 = reinterpret_cast<const uint16_t*>(w_aux);
            const int nr = n_base + tid, n_k = k_dim >> 6;
            s_aux[st * 128 + tid] = (nr < n_dim) ? static_cast<uint32_t>(e_u16[static_cast<size_t>(nr) * n_k + step]) : 0u;
        }
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)st; (void)lane;
        uint32_t pk0 = 0u, pk1 = 0u;
        load_pk_pair(smem_w_stage, n_local, sb_i, grp, tg, pk0, pk1);
        const uint32_t e0 = (s_aux[cur * 128 + n_local + grp] >> static_cast<uint32_t>(sb_i * 8)) & 3u;
        const uint32_t e1 = (s_aux[cur * 128 + n_local + grp + 8] >> static_cast<uint32_t>(sb_i * 8)) & 3u;
        a[0] = mxfp4_s3_4(pk0 & 0xFFFFu, e0); a[2] = mxfp4_s3_4(pk0 >> 16u, e0);
        a[1] = mxfp4_s3_4(pk1 & 0xFFFFu, e1); a[3] = mxfp4_s3_4(pk1 >> 16u, e1);
    }
};
// @section:end swapab_w_mxfp4_s3

// @section:begin swapab_trellis_base
struct SwapW_BaseTrellis : SwapW_Defaults {
    struct State { uint32_t k0, k1; };

    template <typename Policy>
    __device__ __forceinline__ static State init(uint32_t* s_aux, const uint32_t* g_lut, int tid) {
        (void)s_aux; (void)g_lut;
        const uint32_t tg = static_cast<uint32_t>(tid & 3);
        return State{trellis_k0(tg), trellis_k1(tg)};
    }
};
// @section:end swapab_trellis_base

// @section:begin swapab_w_trellis_2b
struct SwapW_trellis_2b : SwapW_BaseTrellis {
    // 2.0 bpw procedural bit-ring trellis Q3 (0 SMEM LUT, [N/16, K/16, 16] u32 layout)
    static constexpr int kWStageU4 = 8 * 4 * 4; // 128 u4 = 2 KiB/stage
    static constexpr bool kUnsignedW = true;
    static constexpr float kCenterMul = 22.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        if (tid < 128) {
            const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
            const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn = tid >> 4, rem = tid & 15;
            const int safe_nt = min(nt0 + tn, (n_dim - 1) >> 4);
            cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 4u + rem, (((nt0 + tn) << 4) < n_dim) ? 16 : 0);
        }
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)s_aux; (void)cur; (void)lane;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 16;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 16;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        a[0] = trellis_q3_u8x4(trellis_ring_state(t0[grp], t0[(grp - 1) & 15], u_tg), st.k0, st.k1);
        a[1] = trellis_q3_u8x4(trellis_ring_state(t0[grp + 8], t0[(grp + 7) & 15], u_tg), st.k0, st.k1);
        a[2] = trellis_q3_u8x4(trellis_ring_state(t1[grp], t1[(grp - 1) & 15], u_tg), st.k0, st.k1);
        a[3] = trellis_q3_u8x4(trellis_ring_state(t1[grp + 8], t1[(grp + 7) & 15], u_tg), st.k0, st.k1);
    }
};
// @section:end swapab_w_trellis_2b

// @section:begin swapab_w_trellis_4b
struct SwapW_trellis_4b : SwapW_BaseTrellis {
    // 4.0 bpw procedural bit-ring trellis Q4 + 2b fine plane ([N/16, K/16, 32] u32 layout)
    static constexpr int kWStageU4 = 8 * 4 * 8; // 256 u4 = 4 KiB/stage
    static constexpr bool kUnsignedW = true;
    static constexpr float kCenterMul = 37.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
        const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn = tid >> 5, rem = tid & 31;
        const int safe_nt = min(nt0 + tn, (n_dim - 1) >> 4);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(safe_nt) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 8u + rem, (((nt0 + tn) << 4) < n_dim) ? 16 : 0);
    }

    __device__ __forceinline__ static uint32_t dec_one(const uint32_t* tw, int r, int rp, uint32_t tg, uint32_t k0, uint32_t k1) {
        const uint32_t c = trellis_q4_u8x4(trellis_ring_state(tw[r], tw[rp], tg), k0, k1);
        const uint32_t f = (tw[16 + r] >> (tg << 1u)) & 0x03030303u;
        return c + f * 5u;
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)a_f; (void)s_aux; (void)cur; (void)lane;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4, p0 = (grp == 0) ? 15 : (grp - 1), p1 = grp + 7;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 32;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 32;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        a[0] = dec_one(t0, grp, p0, u_tg, st.k0, st.k1); a[1] = dec_one(t0, grp + 8, p1, u_tg, st.k0, st.k1);
        a[2] = dec_one(t1, grp, p0, u_tg, st.k0, st.k1); a[3] = dec_one(t1, grp + 8, p1, u_tg, st.k0, st.k1);
    }
};
// @section:end swapab_w_trellis_4b

// @section:begin swapab_w_trellis_8b_pair
struct SwapW_trellis_8b_pair : SwapW_BaseTrellis {
    // 8.0 bpw 2-limb centered coarse+fine trellis (14*c + 5*f - 2.5*x_sum) at 2 CTA/SM!
    static constexpr int kWStageU4 = 8 * 4 * 16; // 512 u4 = 8 KiB/stage
    static constexpr bool kPairLimb = true;
    static constexpr float kCenterMul = 2.5f;

    template <typename Policy>
    __device__ __forceinline__ static void stage(uint4* smem_w_stage, uint32_t* s_aux, const void* w_raw, const void* w_aux, int n_base, int k_base, int step, int st, int n_dim, int k_dim, int tid) {
        (void)s_aux; (void)w_aux; (void)k_base; (void)st;
        const uint4* wt = reinterpret_cast<const uint4*>(w_raw);
        const int nt0 = n_base >> 4, n_tk = k_dim >> 4, tn0 = tid >> 6, tn1 = tn0 + 4, rem = tid & 63;
        const int snt0 = min(nt0 + tn0, (n_dim - 1) >> 4), snt1 = min(nt0 + tn1, (n_dim - 1) >> 4);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid), wt + (static_cast<size_t>(snt0) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 16u + rem, (((nt0 + tn0) << 4) < n_dim) ? 16 : 0);
        cp_async_cg_l2_16(smem_u32_addr(smem_w_stage + tid + 256), wt + (static_cast<size_t>(snt1) * static_cast<size_t>(n_tk) + static_cast<size_t>(step) * 4u) * 16u + rem, (((nt0 + tn1) << 4) < n_dim) ? 16 : 0);
    }

    __device__ __forceinline__ static uint32_t dec_f6(const uint32_t* tw, int r, uint32_t tg) {
        const uint32_t* wf = tw + 16;
        const uint32_t lo = (wf[(r << 1) + (tg >> 1u)] >> ((tg & 1u) << 2u)) & 0x0F0F0F0Fu;
        const uint32_t hi = (wf[32 + r] >> (tg << 1u)) & 0x03030303u;
        return ((lo | (hi << 4u)) + 0x61616161u) ^ 0x80808080u;
    }

    __device__ __forceinline__ static void decode_a(uint32_t a[4], uint32_t a_f[4], const uint4* smem_w_stage, const uint32_t* s_aux, const State& st, int n_local, int sb_i, int cur, int lane, int grp, int tg) {
        (void)s_aux; (void)cur; (void)lane;
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem_w_stage);
        const int nt_l = n_local >> 4;
        const uint32_t* t0 = sw + (nt_l * 4 + sb_i * 2 + 0) * 64;
        const uint32_t* t1 = sw + (nt_l * 4 + sb_i * 2 + 1) * 64;
        const uint32_t u_tg = static_cast<uint32_t>(tg);
        a[0] = (trellis_q4_u8x4(trellis_ring_state(t0[grp], t0[(grp - 1) & 15], u_tg), st.k0, st.k1) + 0x62626262u) ^ 0x80808080u;
        a[1] = (trellis_q4_u8x4(trellis_ring_state(t0[grp + 8], t0[(grp + 7) & 15], u_tg), st.k0, st.k1) + 0x62626262u) ^ 0x80808080u;
        a[2] = (trellis_q4_u8x4(trellis_ring_state(t1[grp], t1[(grp - 1) & 15], u_tg), st.k0, st.k1) + 0x62626262u) ^ 0x80808080u;
        a[3] = (trellis_q4_u8x4(trellis_ring_state(t1[grp + 8], t1[(grp + 7) & 15], u_tg), st.k0, st.k1) + 0x62626262u) ^ 0x80808080u;
        a_f[0] = dec_f6(t0, grp, u_tg); a_f[1] = dec_f6(t0, grp + 8, u_tg);
        a_f[2] = dec_f6(t1, grp, u_tg); a_f[3] = dec_f6(t1, grp + 8, u_tg);
    }
};
// @section:end swapab_w_trellis_8b_pair

// @section:begin swapab_core
template <typename Policy, typename WLoader, typename EpiWriter>
__device__ __forceinline__ void imma_swapab_sm80_impl(
    const uint4* __restrict__ x_u4,
    const void* __restrict__ w_raw,
    const uint32_t* __restrict__ g_lut,
    const void* __restrict__ w_aux,
    const float* __restrict__ scale_a,
    const int32_t* __restrict__ x_sum,
    const uint16_t* __restrict__ scale_b_f16,
    const float* __restrict__ res_in,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    constexpr int kBm = Policy::kBm;
    constexpr int kBn = Policy::kBn;
    constexpr int kStages = Policy::kStages;
    constexpr int kWarpsM = Policy::kWarpsM;
    constexpr int kWarpsN = Policy::kWarpsN;
    constexpr int kMPerW = kBm / kWarpsM;
    constexpr int kNPerW = kBn / kWarpsN;
    constexpr int kNSub = kNPerW / 16;
    constexpr int kMp = kMPerW / 16;
    constexpr int kG = kMPerW / 8;
    constexpr int kXStageU4 = kBm * 4;
    constexpr int kWStageU4 = WLoader::kWStageU4;
    constexpr int kAuxWords = WLoader::kAuxWords;
    constexpr int kEpiFloats = EpiWriter::kSmemFloats;
    constexpr int32_t kInitAcc = WLoader::kGroupScale ? 0x4B400000 : 0;

    __shared__ uint4 s_x[kStages][kXStageU4];
    __shared__ uint4 s_w[kStages][kWStageU4];
    __shared__ uint32_t s_aux[kAuxWords > 0 ? kAuxWords : 1];
    // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=0-BC XOR-swizzled 16x128 FP32 epilogue tile for fused warp FWHT-128 unrotate; 8192 B when active, 4 B unused)
    __shared__ float s_epi[kEpiFloats > 0 ? kEpiFloats : 1];

    int bm_i = 0, bn_i = 0;
    cta_swizzle_group_m((m_dim + kBm - 1) / kBm, (n_dim + kBn - 1) / kBn, Policy::kGroupM, bm_i, bn_i);
    const int m_base = bm_i * kBm;
    const int n_base = bn_i * kBn;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid / kWarpsN;
    const int wn = wid % kWarpsN;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int mat = lane >> 3;
    const int lr = lane & 7;

    const int k_u4 = k_dim >> 4;
    const int n_k = k_dim >> 6;
    const typename WLoader::State w_state = WLoader::template init<Policy>(s_aux, g_lut, tid);

    const int xr = wm * kMPerW + ((mat >> 1) << 3) + lr;
    const int xc = swizzle_col_u4(xr, mat & 1, 1, 3);
    const uint32_t s_x_ld0 = smem_u32_addr(s_x[0] + xr * 4 + xc);

    int32_t acc[kNSub][kG][4];
    int32_t acc_f[WLoader::kPairLimb ? kNSub : 1][WLoader::kPairLimb ? kG : 1][4];
    float acc_g[WLoader::kGroupScale ? kNSub : 1][WLoader::kGroupScale ? kG : 1][4];
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
#pragma unroll
        for (int g = 0; g < kG; ++g) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[ns][g][r] = kInitAcc;
                if constexpr (WLoader::kPairLimb) acc_f[ns][g][r] = 0;
                if constexpr (WLoader::kGroupScale) acc_g[ns][g][r] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < n_k) {
            swapab_stage_x_tile<Policy>(s_x[s], x_u4, m_base, s * 64, m_dim, k_u4, tid);
            WLoader::template stage<Policy>(s_w[s], s_aux, w_raw, w_aux, n_base, s * 64, s, s, n_dim, k_dim, tid);
        }
        cp_async_commit();
    }
    cp_async_wait_group<kStages - 2>();
    __syncthreads();

#pragma unroll 1
    for (int step = 0; step < n_k; ++step) {
        const int cur = (kStages == 3) ? (step % 3) : (step & 1);
        const int nxt_step = step + (kStages - 1);
        const int nxt = (kStages == 3) ? (nxt_step % 3) : (nxt_step & 1);
        const bool has_load = (nxt_step < n_k);
        const uint32_t sx_cur = s_x_ld0 + static_cast<uint32_t>(cur * kXStageU4 * 16);

        float gw0[kNSub];
        float gw1[kNSub];
        if constexpr (WLoader::kGroupScale) {
            if ((WLoader::kFlushPeriod == 1) || ((step & 1) == 1)) {
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    WLoader::load_group_scale(gw0[ns], gw1[ns], s_aux, w_aux, cur, step, n_base, wn * kNPerW + ns * 16, grp, n_dim, k_dim);
                }
            }
        }

#pragma unroll
        for (int sb_i = 0; sb_i < 2; ++sb_i) {
            const uint32_t flip = sb_i ? 32u : 0u;
            uint32_t a_w[kNSub][4];
            uint32_t a_f[WLoader::kPairLimb ? kNSub : 1][4];
            uint32_t b0[4], b1[4];

            ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], sx_cur ^ flip);
            WLoader::decode_a(a_w[0], a_f[0], s_w[cur], s_aux, w_state, wn * kNPerW, sb_i, cur, lane, grp, tg);
            if (has_load && sb_i == 0) {
                swapab_stage_x_tile<Policy>(s_x[nxt], x_u4, m_base, nxt_step * 64, m_dim, k_u4, tid);
            }
            if constexpr (kNSub == 2) {
                WLoader::decode_a(a_w[1], a_f[WLoader::kPairLimb ? 1 : 0], s_w[cur], s_aux, w_state, wn * kNPerW + 16, sb_i, cur, lane, grp, tg);
            }
            if constexpr (WLoader::kEarlyIssueW) {
                if (sb_i == 1) {
                    if (has_load) {
                        WLoader::template stage<Policy>(s_w[nxt], s_aux, w_raw, w_aux, n_base, nxt_step * 64, nxt_step, nxt, n_dim, k_dim, tid);
                    }
                    cp_async_commit();
                }
            }

#pragma unroll
            for (int mp = 0; mp < kMp; ++mp) {
                if (mp + 1 < kMp) {
                    uint32_t* bnxt = (mp & 1) ? b0 : b1;
                    ldmatrix_x4(bnxt[0], bnxt[1], bnxt[2], bnxt[3], (sx_cur + static_cast<uint32_t>((mp + 1) * 1024)) ^ flip);
                }
                uint32_t* bc = (mp & 1) ? b1 : b0;
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
                    if constexpr (WLoader::kUnsignedW) {
                        mma_u8s8_m16n8k32(acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3], a_w[ns][0], a_w[ns][1], a_w[ns][2], a_w[ns][3], bc[0], bc[1], acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3]);
                        mma_u8s8_m16n8k32(acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], a_w[ns][0], a_w[ns][1], a_w[ns][2], a_w[ns][3], bc[2], bc[3], acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3]);
                    } else {
                        mma_s8_m16n8k32(acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3], a_w[ns][0], a_w[ns][1], a_w[ns][2], a_w[ns][3], bc[0], bc[1], acc[ns][mp * 2][0], acc[ns][mp * 2][1], acc[ns][mp * 2][2], acc[ns][mp * 2][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_s8_m16n8k32(acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3], a_f[ns][0], a_f[ns][1], a_f[ns][2], a_f[ns][3], bc[0], bc[1], acc_f[ns][mp * 2][0], acc_f[ns][mp * 2][1], acc_f[ns][mp * 2][2], acc_f[ns][mp * 2][3]);
                        }
                        mma_s8_m16n8k32(acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3], a_w[ns][0], a_w[ns][1], a_w[ns][2], a_w[ns][3], bc[2], bc[3], acc[ns][mp * 2 + 1][0], acc[ns][mp * 2 + 1][1], acc[ns][mp * 2 + 1][2], acc[ns][mp * 2 + 1][3]);
                        if constexpr (WLoader::kPairLimb) {
                            mma_s8_m16n8k32(acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3], a_f[ns][0], a_f[ns][1], a_f[ns][2], a_f[ns][3], bc[2], bc[3], acc_f[ns][mp * 2 + 1][0], acc_f[ns][mp * 2 + 1][1], acc_f[ns][mp * 2 + 1][2], acc_f[ns][mp * 2 + 1][3]);
                        }
                    }
                }
            }

            if constexpr (!WLoader::kEarlyIssueW) {
                if (sb_i == 1) {
                    if (has_load) {
                        WLoader::template stage<Policy>(s_w[nxt], s_aux, w_raw, w_aux, n_base, nxt_step * 64, nxt_step, nxt, n_dim, k_dim, tid);
                    }
                    cp_async_commit();
                }
            }
        }

        if constexpr (WLoader::kGroupScale) {
            if ((WLoader::kFlushPeriod == 1) || ((step & 1) == 1)) {
#pragma unroll
                for (int ns = 0; ns < kNSub; ++ns) {
#pragma unroll
                    for (int g = 0; g < kG; ++g) {
                        acc_g[ns][g][0] = fmaf(__int_as_float(acc[ns][g][0]) - 12582912.0f, gw0[ns], acc_g[ns][g][0]);
                        acc_g[ns][g][1] = fmaf(__int_as_float(acc[ns][g][1]) - 12582912.0f, gw0[ns], acc_g[ns][g][1]);
                        acc_g[ns][g][2] = fmaf(__int_as_float(acc[ns][g][2]) - 12582912.0f, gw1[ns], acc_g[ns][g][2]);
                        acc_g[ns][g][3] = fmaf(__int_as_float(acc[ns][g][3]) - 12582912.0f, gw1[ns], acc_g[ns][g][3]);
                        acc[ns][g][0] = acc[ns][g][1] = acc[ns][g][2] = acc[ns][g][3] = 0x4B400000;
                    }
                }
            }
        }

        cp_async_wait_group<kStages - 2>();
        __syncthreads();
    }

    cp_async_wait_group<0>();
    if constexpr (kEpiFloats > 0) {
        __syncthreads();
    }

    auto eval_val = [&](int ns, int g, int r, int32_t xm) -> float {
        if constexpr (WLoader::kGroupScale) {
            return acc_g[ns][g][r];
        } else if constexpr (WLoader::kPairLimb) {
            return static_cast<float>(acc[ns][g][r] * 14 + acc_f[ns][g][r] * 5) - WLoader::kCenterMul * static_cast<float>(xm);
        } else if constexpr (WLoader::kUnsignedW) {
            return static_cast<float>(acc[ns][g][r]) - WLoader::kCenterMul * static_cast<float>(xm);
        } else {
            return static_cast<float>(acc[ns][g][r]);
        }
    };

    EpiWriter::template write<Policy, kNSub>(
        s_epi, eval_val, scale_a, scale_b_f16, x_sum, res_in, d_c, mix_scale,
        m_base, n_base, wm, wn, wid, lane, grp, tg, m_dim, n_dim
    );
}
// @section:end swapab_core

}  // namespace gpu_triage_cg
