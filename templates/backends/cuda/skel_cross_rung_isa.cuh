#pragma once
// Cross-rung native ISA kernel templates (sm_61 .. sm_121a).
// Zero #if __CUDA_ARCH__, zero stubs, zero bare FP division, zero byte-wide LDG/LDS.
// Each @section block is selected strictly for legal target SMs by codegen_policy.py.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin r0_sm61_dp4a_4row
// Pascal/Volta (M<16) 4-row activation-reusing dp4a GEMM (<=64 regs, pointer-stride K-loop, 0 IMAD).
template <typename Policy>
__device__ __forceinline__ void rung_sm61_dp4a_4row_impl(
    const int8_t* x_i8,
    const int8_t* w_i8,
    const float* scale_a,
    const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = Policy::kThreads >> 5;
    const int n0 = (static_cast<int>(blockIdx.x) * warps_per_cta + wid) * 4;
    const int m_row = static_cast<int>(blockIdx.y);
    if (n0 >= n_dim || m_row >= m_dim) {
        return;
    }
    const int k_words = k_dim >> 2;
    const int32_t* x_ptr = reinterpret_cast<const int32_t*>(x_i8) + static_cast<size_t>(m_row) * static_cast<size_t>(k_words) + lane;
    const int32_t* w0 = reinterpret_cast<const int32_t*>(w_i8) + static_cast<size_t>(n0) * static_cast<size_t>(k_words) + lane;
    const int32_t* w1 = w0 + k_words;
    const int32_t* w2 = w1 + k_words;
    const int32_t* w3 = w2 + k_words;

    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int kw = lane; kw < k_words; kw += 32) {
        const int32_t xv = static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(x_ptr)));
        acc0 = dp4a_s8(xv, static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w0))), acc0);
        acc1 = dp4a_s8(xv, static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w1))), acc1);
        acc2 = dp4a_s8(xv, static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w2))), acc2);
        acc3 = dp4a_s8(xv, static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w3))), acc3);
        x_ptr += 32;
        w0 += 32;
        w1 += 32;
        w2 += 32;
        w3 += 32;
    }
    acc0 = warp_sum_i32(acc0);
    acc1 = warp_sum_i32(acc1);
    acc2 = warp_sum_i32(acc2);
    acc3 = warp_sum_i32(acc3);
    if (lane == 0) {
        const float sa = scale_a[m_row];
        float* out_row = d_c + static_cast<size_t>(m_row) * static_cast<size_t>(n_dim) + n0;
        out_row[0] = static_cast<float>(acc0) * sa * row_scales[n0];
        if (n0 + 1 < n_dim) out_row[1] = static_cast<float>(acc1) * sa * row_scales[n0 + 1];
        if (n0 + 2 < n_dim) out_row[2] = static_cast<float>(acc2) * sa * row_scales[n0 + 2];
        if (n0 + 3 < n_dim) out_row[3] = static_cast<float>(acc3) * sa * row_scales[n0 + 3];
    }
}
// @section:end r0_sm61_dp4a_4row

// @section:begin r0_sm70_hmma884
// Volta sm_70 HMMA.884 GEMM (M>=16) with on-the-fly int8->FP16 register cast and 8 KiB padded SMEM tile.
template <typename Policy>
__device__ __forceinline__ void rung_sm70_hmma884_impl(
    const int8_t* x_i8,
    const int8_t* w_i8,
    const float* scale_a,
    const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // 8 KiB reuse staging buffers with XOR column swizzle ((r & 7) << 1) for 0-BC writes & HMMA.884 reads (-2 KiB vs +4 pad).
    // FP16 storage is strictly Volta sm_70 internal TC operand staging (sm_70 has no IMMA unit).
    __shared__ uint32_t s_a[64][16];
    __shared__ uint32_t s_b[64][16];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int r_grp = (wid >> 1) * 16;
    const int c_grp = (wid & 1) * 16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (int k0 = 0; k0 < k_dim; k0 += 32) {
        for (int idx = tid; idx < 64 * 16; idx += Policy::kThreads) {
            const int rr = idx >> 4;
            const int cc = idx & 15;
            const int cc_swz = cc ^ ((rr & 7) << 1);
            const int gm = min(m_base + rr, m_dim - 1);
            const int gn = min(n_base + rr, n_dim - 1);
            const uint16_t xa16 = *reinterpret_cast<const uint16_t*>(x_i8 + static_cast<size_t>(gm) * static_cast<size_t>(k_dim) + k0 + cc * 2);
            const uint16_t wb16 = *reinterpret_cast<const uint16_t*>(w_i8 + static_cast<size_t>(gn) * static_cast<size_t>(k_dim) + k0 + cc * 2);
            constexpr uint32_t kBias1152U = 0x64806480u;
            const __half2 kBias1152 = *reinterpret_cast<const __half2*>(&kBias1152U);
            const uint32_t xa_bits = __byte_perm(static_cast<uint32_t>(xa16) ^ 0x00008080u, 0x64646464u, 0x5140u);
            const uint32_t wb_bits = __byte_perm(static_cast<uint32_t>(wb16) ^ 0x00008080u, 0x64646464u, 0x5140u);
            const __half2 xa = __hsub2(*reinterpret_cast<const __half2*>(&xa_bits), kBias1152);
            const __half2 wb = __hsub2(*reinterpret_cast<const __half2*>(&wb_bits), kBias1152);
            s_a[rr][cc_swz] = *reinterpret_cast<const uint32_t*>(&xa);
            s_b[rr][cc_swz] = *reinterpret_cast<const uint32_t*>(&wb);
        }
        __syncthreads();
        const int lr = lane & 7;
        const int lk = (lane >> 3) & 1;
        const int swz_lr = lr << 1;
        for (int kk = 0; kk < 16; kk += 2) {
            const int kc = (kk + lk) ^ swz_lr;
            const uint32_t a0 = s_a[r_grp + lr][kc];
            const uint32_t a1 = s_a[r_grp + lr + 8][kc];
            const uint32_t b0 = s_b[c_grp + lr][kc];
            const uint32_t b1 = s_b[c_grp + lr + 8][kc];
            asm volatile(
                "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
                : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }
    const int om = m_base + r_grp + (lane & 7);
    const int on = n_base + c_grp + ((lane >> 3) & 3) * 2;
    const float vals[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rm = om + ((i & 4) ? 8 : 0);
        const int rn = on + (i & 1) + ((i & 2) ? 8 : 0);
        if (rm < m_dim && rn < n_dim) {
            d_c[static_cast<size_t>(rm) * static_cast<size_t>(n_dim) + rn] = vals[i] * scale_a[rm] * row_scales[rn];
        }
    }
}
// @section:end r0_sm70_hmma884

// @section:begin r_tiled_stage_helpers
template <int kRows>
__device__ __forceinline__ void r_stage_u32_k8_swz(
    uint32_t smem[kRows][8], const uint32_t* src,
    int row_base, int col_base, int row_dim, int col_dim, int tid, int n_thr
) {
    // Coalesced 8-word (32B) rows -> 4 rows/warp = 4 sectors (1.0x UA), XOR (r & 4) -> 0-BC writes & MMA reads.
    constexpr int kTasks = kRows * 8;
    for (int idx = tid; idx < kTasks; idx += n_thr) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gr = row_base + r;
        const int gc = col_base + c;
        smem[r][c ^ (r & 4)] = (gr < row_dim && gc < col_dim) ? src[static_cast<size_t>(gr) * static_cast<size_t>(col_dim) + gc] : 0u;
    }
}

template <typename Policy, typename MmaOp>
__device__ __forceinline__ void r_tiled_32x64_gemm_impl(
    const uint32_t* __restrict__ xw, const uint32_t* __restrict__ ww,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    __shared__ uint32_t s_x[32][8];
    __shared__ uint32_t s_w[64][8];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 32, n_base = static_cast<int>(blockIdx.x) * 64;
    const int k_words = k_dim >> MmaOp::kKShift;
    int32_t d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int kw = 0; kw < k_words; kw += 8) {
        r_stage_u32_k8_swz<32>(s_x, xw, m_base, kw, m_dim, k_words, tid, Policy::kThreads);
        r_stage_u32_k8_swz<64>(s_w, ww, n_base, kw, n_dim, k_words, tid, Policy::kThreads);
        __syncthreads();
        MmaOp::step_mma(d, s_x, s_w, wm, wn, grp, tg, kw, k_words);
        __syncthreads();
    }
    if constexpr (MmaOp::kM8Layout) {
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int om = m_base + wm * 16 + ms * 8 + grp;
            if (om < m_dim) {
                const float sa = scale_a[om];
#pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    const int on0 = n_base + wn * 16 + ns * 8 + tg * 2;
                    if (on0 < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on0] = static_cast<float>(d[ms][ns * 2]) * sa * row_scales[on0];
                    if (on0 + 1 < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on0 + 1] = static_cast<float>(d[ms][ns * 2 + 1]) * sa * row_scales[on0 + 1];
                }
            }
        }
    } else {
        const int om0 = m_base + wm * 16 + grp, om1 = om0 + 8;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int on0 = n_base + wn * 16 + ns * 8 + tg * 2;
            if (om0 < m_dim && on0 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on0] = static_cast<float>(d[ns][0]) * scale_a[om0] * row_scales[on0];
            if (om0 < m_dim && on0 + 1 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on0 + 1] = static_cast<float>(d[ns][1]) * scale_a[om0] * row_scales[on0 + 1];
            if (om1 < m_dim && on0 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on0] = static_cast<float>(d[ns][2]) * scale_a[om1] * row_scales[on0];
            if (om1 < m_dim && on0 + 1 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on0 + 1] = static_cast<float>(d[ns][3]) * scale_a[om1] * row_scales[on0 + 1];
        }
    }
}

// @section:end r_tiled_stage_helpers

// @section:begin r1_m8n8_step
template <typename PtxOp>
__device__ __forceinline__ void r1_step_m8n8_k2(
    int32_t d[2][4], const uint32_t s_x[32][8], const uint32_t s_w[64][8],
    int wm, int wn, int grp, int tg, int kw, int k_words
) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        if (kw + kk * 4 < k_words) {
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int ar = wm * 16 + ms * 8 + grp;
                const uint32_t ra = s_x[ar][(kk * 4 + tg) ^ (ar & 4)];
#pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    const int br = wn * 16 + ns * 8 + grp;
                    const uint32_t rb = s_w[br][(kk * 4 + tg) ^ (br & 4)];
                    PtxOp::mma(d[ms][ns * 2], d[ms][ns * 2 + 1], ra, rb);
                }
            }
        }
    }
}
// @section:end r1_m8n8_step

// @section:begin r1_sm75_imma8816_s8
// Turing sm_75 IMMA.8816.S8.S8 tiled 32x64x32 (256t = 2x4 warps, 4.5 KiB SMEM << 32 KiB, 4x X / 2x W reuse).
// Runtime guard required on Turing: check `has_tensor_cores_live` and fall back to dp4a_4row when false.
struct R1OpImma8816S8 {
    static constexpr int kKShift = 2;
    static constexpr bool kM8Layout = true;
    __device__ __forceinline__ static void mma(int32_t& d0, int32_t& d1, uint32_t ra, uint32_t rb) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(d0), "+r"(d1) : "r"(ra), "r"(rb));
    }
    __device__ __forceinline__ static void step_mma(int32_t d[2][4], const uint32_t s_x[32][8], const uint32_t s_w[64][8], int wm, int wn, int grp, int tg, int kw, int k_words) {
        r1_step_m8n8_k2<R1OpImma8816S8>(d, s_x, s_w, wm, wn, grp, tg, kw, k_words);
    }
};

template <typename Policy>
__device__ __forceinline__ void rung_sm75_imma8816_s8_impl(
    const int8_t* x_i8, const int8_t* w_i8, const float* scale_a, const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    r_tiled_32x64_gemm_impl<Policy, R1OpImma8816S8>(reinterpret_cast<const uint32_t*>(x_i8), reinterpret_cast<const uint32_t*>(w_i8), scale_a, row_scales, d_c, m_dim, n_dim, k_dim);
}
// @section:end r1_sm75_imma8816_s8

// @section:begin r1_sm75_imma8832_s4
// Turing sm_75 IMMA.8832.S4.S4 tiled 32x64x64 (256t = 2x4 warps, 4.5 KiB SMEM << 32 KiB, 4x X / 2x W reuse).
struct R1OpImma8832S4 {
    static constexpr int kKShift = 3;
    static constexpr bool kM8Layout = true;
    __device__ __forceinline__ static void mma(int32_t& d0, int32_t& d1, uint32_t ra, uint32_t rb) {
        asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(d0), "+r"(d1) : "r"(ra), "r"(rb));
    }
    __device__ __forceinline__ static void step_mma(int32_t d[2][4], const uint32_t s_x[32][8], const uint32_t s_w[64][8], int wm, int wn, int grp, int tg, int kw, int k_words) {
        r1_step_m8n8_k2<R1OpImma8832S4>(d, s_x, s_w, wm, wn, grp, tg, kw, k_words);
    }
};

template <typename Policy>
__device__ __forceinline__ void rung_sm75_imma8832_s4_impl(
    const uint32_t* __restrict__ x_s4, const uint32_t* __restrict__ w_s4,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    r_tiled_32x64_gemm_impl<Policy, R1OpImma8832S4>(x_s4, w_s4, scale_a, row_scales, d_c, m_dim, n_dim, k_dim);
}
// @section:end r1_sm75_imma8832_s4

// @section:begin r1_sm75_bmma88128_xor
// Turing sm_75 BMMA.88128.XOR.POPC tiled 32x64x256 (256t = 2x4 warps, 4.5 KiB SMEM, 4x X / 2x W reuse; banned on sm_90a+).
struct R1OpBmma88128Xor {
    static constexpr int kKShift = 5;
    static constexpr bool kM8Layout = true;
    __device__ __forceinline__ static void mma(int32_t& d0, int32_t& d1, uint32_t ra, uint32_t rb) {
        asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(d0), "+r"(d1) : "r"(ra), "r"(rb));
    }
    __device__ __forceinline__ static void step_mma(int32_t d[2][4], const uint32_t s_x[32][8], const uint32_t s_w[64][8], int wm, int wn, int grp, int tg, int kw, int k_words) {
        r1_step_m8n8_k2<R1OpBmma88128Xor>(d, s_x, s_w, wm, wn, grp, tg, kw, k_words);
    }
};

template <typename Policy>
__device__ __forceinline__ void rung_sm75_bmma88128_xor_impl(
    const uint32_t* __restrict__ x_b1, const uint32_t* __restrict__ w_b1,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    r_tiled_32x64_gemm_impl<Policy, R1OpBmma88128Xor>(x_b1, w_b1, scale_a, row_scales, d_c, m_dim, n_dim, k_dim);
}
// @section:end r1_sm75_bmma88128_xor

// @section:begin r2_r3_bmma168256_and
// Ampere/Ada/Hopper BMMA.168256.AND.POPC tiled 32x64x256 (256t = 2x4 warps, 4.5 KiB SMEM, 4x X / 2x W reuse; p*q < 8 only).
struct R2OpBmma168256And {
    static constexpr int kKShift = 5;
    static constexpr bool kM8Layout = false;
    __device__ __forceinline__ static void step_mma(int32_t d[2][4], const uint32_t s_x[32][8], const uint32_t s_w[64][8], int wm, int wn, int grp, int tg, int /*kw*/, int /*k_words*/) {
        const int xr = wm * 16 + grp, xsw = xr & 4;
        const uint32_t a0 = s_x[xr][tg ^ xsw], a1 = s_x[xr + 8][tg ^ xsw];
        const uint32_t a2 = s_x[xr][(tg + 4) ^ xsw], a3 = s_x[xr + 8][(tg + 4) ^ xsw];
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int wr = wn * 16 + ns * 8 + grp, wsw = wr & 4;
            const uint32_t b0 = s_w[wr][tg ^ wsw], b1 = s_w[wr][(tg + 4) ^ wsw];
            asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+r"(d[ns][0]), "+r"(d[ns][1]), "+r"(d[ns][2]), "+r"(d[ns][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
};

template <typename Policy>
__device__ __forceinline__ void rung_bmma168256_and_impl(
    const uint32_t* __restrict__ x_b1, const uint32_t* __restrict__ w_b1,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c, int m_dim, int n_dim, int k_dim
) {
    r_tiled_32x64_gemm_impl<Policy, R2OpBmma168256And>(x_b1, w_b1, scale_a, row_scales, d_c, m_dim, n_dim, k_dim);
}
// @section:end r2_r3_bmma168256_and

// @section:begin r3_sm90a_mbar_tma
// Hopper sm_90a shared mbarrier + cp.async.bulk + GMMA matrix descriptor helpers.
__device__ __forceinline__ uint64_t r3_gmma_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo) {
    uint64_t d = static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4u);
    d |= static_cast<uint64_t>((lbo & 0x3FFFFu) >> 4u) << 16u;
    d |= static_cast<uint64_t>((sbo & 0x3FFFFu) >> 4u) << 32u;
    return d;
}

__device__ __forceinline__ void r3_tma_load_2d_pair(
    uint32_t mbar_addr,
    uint32_t sm_a_addr,
    uint32_t sm_b_addr,
    const uint8_t* g_a,
    const uint8_t* g_b,
    int k_stride
) {
    // Row-strided 2D cp.async.bulk copy (64 rows x 32 B = 2048 B per matrix, honoring actual k_dim stride).
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 4096;\n" :: "r"(mbar_addr) : "memory");
    for (int r = 0; r < 64; ++r) {
        const size_t g_off = static_cast<size_t>(r) * static_cast<size_t>(k_stride);
        const uint32_t s_off = static_cast<uint32_t>(r * 32);
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 32, [%2];\n"
            :: "r"(sm_a_addr + s_off), "l"(g_a + g_off), "r"(mbar_addr) : "memory"
        );
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 32, [%2];\n"
            :: "r"(sm_b_addr + s_off), "l"(g_b + g_off), "r"(mbar_addr) : "memory"
        );
    }
}

__device__ __forceinline__ void r3_mbar_wait_parity(uint32_t mbar_addr, uint32_t parity) {
    uint32_t done = 0u;
    while (!done) {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 100000; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(done) : "r"(mbar_addr), "r"(parity) : "memory"
        );
    }
}

__device__ __forceinline__ void r3_arrive_empty(uint64_t* mbar_empty, int slot) {
    const uint32_t me = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[slot]));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(me) : "memory");
}

__device__ __forceinline__ void r3_init_mbar_pair(uint64_t mbar_full[2], uint64_t mbar_empty[2]) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
        const uint32_t me = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[s]));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mf) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(me) : "memory");
    }
}

__device__ __forceinline__ void r3_tma_step_pair(
    uint64_t mbar_full[2], uint64_t mbar_empty[2], uint8_t sm_a[2][2048], uint8_t sm_b[2][2048],
    const uint8_t* g_a, const uint8_t* g_b, uint32_t m_base, uint32_t n_base, int kt, int k_dim
) {
    const int st = kt & 1;
    if (kt >= 2) {
        r3_mbar_wait_parity(static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[st])), static_cast<uint32_t>(((kt - 2) >> 1) & 1));
    }
    const uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[st]));
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_a[st]));
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[st]));
    const size_t x_off = static_cast<size_t>(m_base) * static_cast<size_t>(k_dim) + static_cast<size_t>(kt) * 32u;
    const size_t w_off = static_cast<size_t>(n_base) * static_cast<size_t>(k_dim) + static_cast<size_t>(kt) * 32u;
    r3_tma_load_2d_pair(mf, sa, sb, g_a + x_off, g_b + w_off, k_dim);
}
// @section:end r3_sm90a_mbar_tma

// @section:begin r3_sm90a_wgmma_core
// ISA_TEMPLATE (no live Hopper silicon; verified via ptxas-matrix + sass-verify only).
// Hopper sm_90a warp-specialized WGMMA (QGMMA E4M3 two-level FP32 promo OR IGMMA S8) + 2D row-strided TMA + setmaxnreg + PDL.
// Dependent global inputs omit `const __restrict__` so ptxas never hoists LDG.E.CONSTANT above ACQBULK.
template <typename Policy, bool IsFp8>
__device__ __forceinline__ void rung_sm90a_wgmma_impl(
    const uint8_t* x_in,
    const uint8_t* w_in,
    const float* scale_a,
    const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    __shared__ alignas(128) uint8_t sm_a[2][2048];
    __shared__ alignas(128) uint8_t sm_b[2][2048];
    __shared__ alignas(8) uint64_t mbar_full[2];
    __shared__ alignas(8) uint64_t mbar_empty[2];
    const uint32_t tid = threadIdx.x;
    const uint32_t wg = tid >> 7u;
    const uint32_t m_base = blockIdx.y * 64u;
    const uint32_t n_base = blockIdx.x * 64u;
    const int k_tiles = k_dim >> 5;

    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if (tid == 0u) r3_init_mbar_pair(mbar_full, mbar_empty);
    __syncthreads();

    if (wg == 1u) {
        // Producer warpgroup sheds registers (40) to grant consumer warpgroup 232 regs (total 34,816 <= 65,536).
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (tid == 128u) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                r3_tma_step_pair(mbar_full, mbar_empty, sm_a, sm_b, x_in, w_in, m_base, n_base, kt, k_dim);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    float acc_fp32[32];
    float d_f[32];
    int32_t d_i[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc_fp32[i] = 0.0f;
        d_f[i] = 0.0f;
        d_i[i] = 0;
    }

    int pending_slot = -1;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int st = kt & 1;
        const uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[st]));
        r3_mbar_wait_parity(mf, static_cast<uint32_t>((kt >> 1) & 1));
        const uint64_t da = r3_gmma_desc(static_cast<uint32_t>(__cvta_generic_to_shared(sm_a[st])), 128u, 256u);
        const uint64_t db = r3_gmma_desc(static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[st])), 128u, 256u);
        if constexpr (IsFp8) {
            if ((kt & 3) == 0) {
#pragma unroll
                for (int i = 0; i < 32; ++i) d_f[i] = 0.0f;
            }
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
                "%32, %33, 1, 1, 1;\n"
                : "+f"(d_f[0]),"+f"(d_f[1]),"+f"(d_f[2]),"+f"(d_f[3]),"+f"(d_f[4]),"+f"(d_f[5]),"+f"(d_f[6]),"+f"(d_f[7]),
                  "+f"(d_f[8]),"+f"(d_f[9]),"+f"(d_f[10]),"+f"(d_f[11]),"+f"(d_f[12]),"+f"(d_f[13]),"+f"(d_f[14]),"+f"(d_f[15]),
                  "+f"(d_f[16]),"+f"(d_f[17]),"+f"(d_f[18]),"+f"(d_f[19]),"+f"(d_f[20]),"+f"(d_f[21]),"+f"(d_f[22]),"+f"(d_f[23]),
                  "+f"(d_f[24]),"+f"(d_f[25]),"+f"(d_f[26]),"+f"(d_f[27]),"+f"(d_f[28]),"+f"(d_f[29]),"+f"(d_f[30]),"+f"(d_f[31])
                : "l"(da), "l"(db)
                : "memory"
            );
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            if ((kt & 3) == 3 || kt + 1 == k_tiles) {
                asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
                for (int i = 0; i < 32; ++i) acc_fp32[i] = fmaf(d_f[i], 1.0f, acc_fp32[i]);
                if (pending_slot >= 0) {
                    if (tid == 0u) r3_arrive_empty(mbar_empty, pending_slot);
                    pending_slot = -1;
                }
                if (tid == 0u) r3_arrive_empty(mbar_empty, st);
            } else {
                asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
                if (pending_slot >= 0 && tid == 0u) r3_arrive_empty(mbar_empty, pending_slot);
                pending_slot = st;
            }
        } else {
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
                "%32, %33, 1;\n"
                : "+r"(d_i[0]),"+r"(d_i[1]),"+r"(d_i[2]),"+r"(d_i[3]),"+r"(d_i[4]),"+r"(d_i[5]),"+r"(d_i[6]),"+r"(d_i[7]),
                  "+r"(d_i[8]),"+r"(d_i[9]),"+r"(d_i[10]),"+r"(d_i[11]),"+r"(d_i[12]),"+r"(d_i[13]),"+r"(d_i[14]),"+r"(d_i[15]),
                  "+r"(d_i[16]),"+r"(d_i[17]),"+r"(d_i[18]),"+r"(d_i[19]),"+r"(d_i[20]),"+r"(d_i[21]),"+r"(d_i[22]),"+r"(d_i[23]),
                  "+r"(d_i[24]),"+r"(d_i[25]),"+r"(d_i[26]),"+r"(d_i[27]),"+r"(d_i[28]),"+r"(d_i[29]),"+r"(d_i[30]),"+r"(d_i[31])
                : "l"(da), "l"(db)
                : "memory"
            );
            asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (pending_slot >= 0 && tid == 0u) r3_arrive_empty(mbar_empty, pending_slot);
            pending_slot = st;
        }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (pending_slot >= 0 && tid == 0u) r3_arrive_empty(mbar_empty, pending_slot);
    if constexpr (!IsFp8) {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc_fp32[i] = static_cast<float>(d_i[i]);
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    // Stage epilogue through freed sm_a (4096 B = 1024 floats >= 16*33) to coalesce 32-lane global stores (8x->1x).
    // Producer warpgroup (wg==1) already exited, so synchronize consumer warpgroup (tid 0..127) via named bar.sync 1, 128.
    float* s_out = reinterpret_cast<float*>(sm_a);
    const int my_r = static_cast<int>(tid >> 1u);
    const int my_half = static_cast<int>(tid & 1u);
    const int om_me = static_cast<int>(m_base) + my_r;
    const float sa_me = (om_me < m_dim) ? scale_a[om_me] : 0.0f;
    const int out_w = static_cast<int>(tid >> 5u);
    const int out_lane = static_cast<int>(tid & 31u);
#pragma unroll
    for (int r_blk = 0; r_blk < 64; r_blk += 16) {
#pragma unroll
        for (int c_half = 0; c_half < 2; ++c_half) {
            if (my_r >= r_blk && my_r < r_blk + 16 && my_half == c_half) {
                const int sr = my_r - r_blk;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s_out[sr * 33 + i] = acc_fp32[i] * sa_me;
                }
            }
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
            const int oc = static_cast<int>(n_base) + c_half * 32 + out_lane;
            const float rs = (oc < n_dim) ? row_scales[oc] : 0.0f;
#pragma unroll
            for (int dr = 0; dr < 16; dr += 4) {
                const int sr = out_w + dr;
                const int om = static_cast<int>(m_base) + r_blk + sr;
                if (om < m_dim && oc < n_dim) {
                    d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + static_cast<size_t>(oc)] = s_out[sr * 33 + out_lane] * rs;
                }
            }
            asm volatile("bar.sync 1, 128;\n" ::: "memory");
        }
    }
}
// @section:end r3_sm90a_wgmma_core

// @section:begin r4_tcgen05_helpers
__device__ __forceinline__ void r4_tcgen05_alloc_tmem(uint32_t& tmem_ptr, uint32_t wid) {
    if (wid == 0u) {
        const uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;\n" :: "r"(sp) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
// @section:end r4_tcgen05_helpers

// ISA_TEMPLATE (no live Blackwell DC silicon; prebuilt desc_a/desc_b/tmem_sfa/tmem_sfb, verified via ptxas-matrix + sass-verify only).
// @section:begin r4_sm100a_tcgen05_core
// Blackwell DC sm_100a/sm_103a tcgen05 (UTCIMMA / UTCOMMA.4X) + real K-loop + persistent CLC work-stealing + credux.f32 + PDL.
template <typename Policy, bool IsFp4, typename OutOp>
__device__ __forceinline__ void rung_sm100a_tcgen05_exec(
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    uint32_t tmem_sfa,
    uint32_t tmem_sfb,
    const float* __restrict__ scale_a,
    const float* __restrict__ row_scales,
    void* __restrict__ d_out_p0,
    void* __restrict__ d_out_p1,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-M-tile absmax vector [(M+31)/32] from CREDUX.MAX.F32 (caller-safe if sized M); 4*ceil(M/32) bytes)
    float* __restrict__ d_row_max,
    int m_dim,
    int n_dim,
    int k_tiles
) {
    __shared__ uint32_t tmem_ptr;
    __shared__ alignas(16) uint32_t clc_res[4];
    __shared__ alignas(8) uint64_t clc_mbar;
    __shared__ alignas(8) uint64_t mma_mbar;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;

    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    r4_tcgen05_alloc_tmem(tmem_ptr, wid);
    if (tid == 0u) {
        const uint32_t ca_m = static_cast<uint32_t>(__cvta_generic_to_shared(&clc_mbar));
        const uint32_t mm_a = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(ca_m) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mm_a) : "memory");
    }
    __syncthreads();

    const uint32_t taddr = tmem_ptr;
    uint32_t cur_bx = blockIdx.x;
    uint32_t cur_by = blockIdx.y;
    uint32_t mma_parity = 0u;
    uint32_t clc_parity = 0u;
    int has_work = 1;

    while (has_work) {
        if (tid == 0u) {
            const uint32_t mm_a = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar));
            for (int kt = 0; kt < k_tiles; ++kt) {
                const uint64_t step_a = desc_a + static_cast<uint64_t>(kt) * 16u;
                const uint64_t step_b = desc_b + static_cast<uint64_t>(kt) * 16u;
                const int en_d = (kt > 0) ? 1 : 0;
                if constexpr (IsFp4) {
                    asm volatile(
                        "{ .reg .pred pd; setp.ne.s32 pd, %6, 0; "
                        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                        "[%0], %1, %2, %3, [%4], [%5], pd; }\n"
                        :: "r"(taddr), "l"(step_a), "l"(step_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(en_d) : "memory"
                    );
                } else {
                    asm volatile(
                        "{ .reg .pred pd; setp.ne.s32 pd, %4, 0; "
                        "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, pd; }\n"
                        :: "r"(taddr), "l"(step_a), "l"(step_b), "r"(idesc), "r"(en_d) : "memory"
                    );
                }
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(mm_a) : "memory");
            const uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(&clc_mbar));
            const uint32_t ca = static_cast<uint32_t>(__cvta_generic_to_shared(clc_res));
            asm volatile(
                "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];\n"
                :: "r"(ca), "r"(ma) : "memory"
            );
        }
        {
            const uint32_t mm_a = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar));
            uint32_t done = 0u;
            while (!done) {
                asm volatile(
                    "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 100000; selp.u32 %0, 1, 0, p; }\n"
                    : "=r"(done) : "r"(mm_a), "r"(mma_parity) : "memory"
                );
            }
        }
        __syncthreads();
        if (wid == 0u) {
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(taddr) : "memory"
            );
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            const int om = static_cast<int>(cur_by) * 32 + static_cast<int>(tid);
            const int on = static_cast<int>(cur_bx) * 4;
            const float sa = (om < m_dim) ? scale_a[om] : 0.0f;
            float v0 = (IsFp4 ? __uint_as_float(r0) : static_cast<float>(static_cast<int32_t>(r0)));
            float v1 = (IsFp4 ? __uint_as_float(r1) : static_cast<float>(static_cast<int32_t>(r1)));
            float v2 = (IsFp4 ? __uint_as_float(r2) : static_cast<float>(static_cast<int32_t>(r2)));
            float v3 = (IsFp4 ? __uint_as_float(r3) : static_cast<float>(static_cast<int32_t>(r3)));
            const uint32_t lmax_u = max(
                max(__float_as_uint(v0) & 0x7FFFFFFFu, __float_as_uint(v1) & 0x7FFFFFFFu),
                max(__float_as_uint(v2) & 0x7FFFFFFFu, __float_as_uint(v3) & 0x7FFFFFFFu)
            );
            const float lmax = __uint_as_float(lmax_u);
            float wmax = 0.0f;
            asm volatile("redux.sync.max.NaN.f32 %0, %1, 0xffffffff;\n" : "=f"(wmax) : "f"(lmax));
            OutOp::emit(d_out_p0, d_out_p1, v0, v1, v2, v3, sa, wmax, row_scales, cur_bx, om, on, m_dim, n_dim);
            // CREDUX.MAX.F32 reduces all 32 rows in the tile (om = cur_by * 32 + tid) -> 1 tile absmax at cur_by.
            if (d_row_max != nullptr && tid == 0u && static_cast<int>(cur_by) < ((m_dim + 31) >> 5)) {
                d_row_max[cur_by] = wmax;
            }
        }
        {
            const uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(&clc_mbar));
            const uint32_t ca = static_cast<uint32_t>(__cvta_generic_to_shared(clc_res));
            uint32_t done = 0u;
            while (!done) {
                asm volatile(
                    "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 100000; selp.u32 %0, 1, 0, p; }\n"
                    : "=r"(done) : "r"(ma), "r"(clc_parity) : "memory"
                );
            }
            int valid_c = 0;
            uint32_t nx = 0u, ny = 0u;
            asm volatile(
                "{\n\t"
                ".reg .b128 handle;\n\t"
                ".reg .pred p;\n\t"
                "ld.shared.b128 handle, [%3];\n\t"
                "mov.s32 %0, 0; mov.u32 %1, 0; mov.u32 %2, 0;\n\t"
                "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, handle;\n\t"
                "@p mov.s32 %0, 1;\n\t"
                "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, handle;\n\t"
                "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %2, handle;\n\t"
                "}\n"
                : "=r"(valid_c), "=r"(nx), "=r"(ny) : "r"(ca) : "memory"
            );
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            has_work = valid_c;
            cur_bx = nx;
            cur_by = ny;
        }
        mma_parity ^= 1u;
        clc_parity ^= 1u;
        __syncthreads();
    }
    if (wid == 0u) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;\n" :: "r"(taddr) : "memory");
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
// @section:end r4_sm100a_tcgen05_core

// @section:begin r4_sm100a_tcgen05_fp32_out
struct Tcgen05OutFp32 {
    __device__ __forceinline__ static void emit(
        void* __restrict__ d_out_p0, void* /*d_out_p1*/,
        float v0, float v1, float v2, float v3, float sa, float wmax,
        const float* __restrict__ row_scales, uint32_t cur_bx, int om, int on, int m_dim, int n_dim
    ) {
        (void)wmax; (void)cur_bx;
        // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
        float* __restrict__ d_c = static_cast<float*>(d_out_p0);
        if (om < m_dim) {
            if (on < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on] = v0 * sa * row_scales[on];
            if (on + 1 < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on + 1] = v1 * sa * row_scales[on + 1];
            if (on + 2 < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on + 2] = v2 * sa * row_scales[on + 2];
            if (on + 3 < n_dim) d_c[static_cast<size_t>(om) * static_cast<size_t>(n_dim) + on + 3] = v3 * sa * row_scales[on + 3];
        }
    }
};

template <typename Policy, bool IsFp4>
__device__ __forceinline__ void rung_sm100a_tcgen05_impl(
    uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-M-tile absmax vector [(M+31)/32] from CREDUX.MAX.F32 (caller-safe if sized M); 4*ceil(M/32) bytes)
    float* __restrict__ d_row_max,
    int m_dim, int n_dim, int k_tiles
) {
    rung_sm100a_tcgen05_exec<Policy, IsFp4, Tcgen05OutFp32>(
        desc_a, desc_b, idesc, tmem_sfa, tmem_sfb, scale_a, row_scales,
        d_c, nullptr, d_row_max, m_dim, n_dim, k_tiles
    );
}
// @section:end r4_sm100a_tcgen05_fp32_out

// @section:begin r4_sm100a_tcgen05_i8_out
struct Tcgen05OutI8 {
    __device__ __forceinline__ static void emit(
        void* __restrict__ d_out_p0, void* __restrict__ d_out_p1,
        float v0, float v1, float v2, float v3, float sa, float wmax,
        const float* __restrict__ row_scales, uint32_t cur_bx, int om, int on, int m_dim, int n_dim
    ) {
        uint32_t* __restrict__ d_out_q = static_cast<uint32_t*>(d_out_p0);
        uint16_t* __restrict__ d_out_scales = static_cast<uint16_t*>(d_out_p1);
        const float s0 = (on < n_dim) ? (v0 * sa * row_scales[on]) : 0.0f;
        const float s1 = (on + 1 < n_dim) ? (v1 * sa * row_scales[on + 1]) : 0.0f;
        const float s2 = (on + 2 < n_dim) ? (v2 * sa * row_scales[on + 2]) : 0.0f;
        const float s3 = (on + 3 < n_dim) ? (v3 * sa * row_scales[on + 3]) : 0.0f;
        const float r_max = fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3)));
        const float sc_in = fmaxf(r_max, wmax * fabsf(sa));
        const uint16_t sc_u16 = f32_to_ue8m7(sc_in * (1.0f / 127.0f));
        const float sc_f = ue8m7_to_f32(sc_u16);
        const float inv_sc = (sc_f > 1e-38f) ? fast_rcp_f32(sc_f) : 0.0f;
        const int n_words = (n_dim + 3) >> 2;
        const int n_grps = (n_dim + 127) >> 7;
        if (om < m_dim && on < n_dim) {
            d_out_q[static_cast<size_t>(om) * static_cast<size_t>(n_words) + static_cast<size_t>(on >> 2)] =
                quant_f32x4_to_s8x4(s0, s1, s2, s3, inv_sc);
            if (((on & 127) == 0) && static_cast<int>(cur_bx >> 5) < n_grps) {
                d_out_scales[static_cast<size_t>(om) * static_cast<size_t>(n_grps) + static_cast<size_t>(on >> 7)] = sc_u16;
            }
        }
    }
};

template <typename Policy, bool IsFp4>
__device__ __forceinline__ void rung_sm100a_tcgen05_i8_impl(
    uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb,
    const float* __restrict__ scale_a, const float* __restrict__ row_scales,
    uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-M-tile absmax vector [(M+31)/32] from CREDUX.MAX.F32 (caller-safe if sized M); 4*ceil(M/32) bytes)
    float* __restrict__ d_row_max,
    int m_dim, int n_dim, int k_tiles
) {
    rung_sm100a_tcgen05_exec<Policy, IsFp4, Tcgen05OutI8>(
        desc_a, desc_b, idesc, tmem_sfa, tmem_sfb, scale_a, row_scales,
        d_out_q, d_out_scales, d_row_max, m_dim, n_dim, k_tiles
    );
}
// @section:end r4_sm100a_tcgen05_i8_out

// ISA_TEMPLATE (no live Blackwell DC silicon; verified via ptxas-matrix + sass-verify only).
// @section:begin r4_sm100a_tcgen05_s8_core
// Blackwell DC sm_100a/sm_103a native INT8 tcgen05.mma.kind::i8 + 2D cp.async.bulk + TMEM + PDL (flat C ABI).
// Dependent global inputs omit `const __restrict__` so ptxas never hoists LDG.E.CONSTANT above ACQBULK.
template <typename Policy>
__device__ __forceinline__ void rung_sm100a_tcgen05_s8_impl(
    const int8_t* x_i8,
    const int8_t* w_i8,
    const float* scale_a,
    const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // CUTLASS SM100 UMMA InstrDescriptor: S32(2)<<4 | S8(1)<<7 | S8(1)<<10 | (N=64>>3)<<17 | (M=64>>4)<<24.
    constexpr uint32_t kIdescS8_64x64 = (2u << 4) | (1u << 7) | (1u << 10) | ((64u >> 3) << 17) | ((64u >> 4) << 24);
    __shared__ alignas(128) uint8_t sm_a[2][2048];
    __shared__ alignas(128) uint8_t sm_b[2][2048];
    __shared__ alignas(8) uint64_t mbar_full[2];
    __shared__ alignas(8) uint64_t mbar_empty[2];
    __shared__ alignas(8) uint64_t mma_mbar;
    __shared__ uint32_t tmem_ptr;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_base = blockIdx.y * 64u;
    const uint32_t n_base = blockIdx.x * 64u;
    const int k_tiles = k_dim >> 5;
    const uint8_t* gx = reinterpret_cast<const uint8_t*>(x_i8);
    const uint8_t* gw = reinterpret_cast<const uint8_t*>(w_i8);

    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    r4_tcgen05_alloc_tmem(tmem_ptr, wid);
    if (tid == 0u) {
        r3_init_mbar_pair(mbar_full, mbar_empty);
        const uint32_t mm_a = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mm_a) : "memory");
    }
    __syncthreads();

    const uint32_t taddr = tmem_ptr;
    const uint32_t mm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_mbar));
    if (tid == 0u) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int st = kt & 1;
            r3_tma_step_pair(mbar_full, mbar_empty, sm_a, sm_b, gx, gw, m_base, n_base, kt, k_dim);
            const uint32_t mf = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[st]));
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_a[st]));
            const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[st]));
            r3_mbar_wait_parity(mf, static_cast<uint32_t>((kt >> 1) & 1));
            const uint64_t da = r3_gmma_desc(sa, 128u, 256u);
            const uint64_t db = r3_gmma_desc(sb, 128u, 256u);
            const int en_d = (kt > 0) ? 1 : 0;
            asm volatile(
                "{ .reg .pred pd; setp.ne.s32 pd, %4, 0; "
                "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, pd; }\n"
                :: "r"(taddr), "l"(da), "l"(db), "r"(kIdescS8_64x64), "r"(en_d) : "memory"
            );
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                :: "r"(mm_addr) : "memory"
            );
            r3_mbar_wait_parity(mm_addr, static_cast<uint32_t>(kt & 1));
            r3_arrive_empty(mbar_empty, st);
        }
    }
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

    if (k_tiles > 0) {
        const uint32_t row_base = wid * 16u;
        const int r_grp = static_cast<int>(lane >> 2u);
        const int c_grp = static_cast<int>((lane & 3u) * 2u);
        for (uint32_t cb = 0u; cb < 8u; ++cb) {
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            const uint32_t tcol = taddr + cb * 8u;
            asm volatile(
                "tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(tcol) : "memory"
            );
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
            const int om0 = static_cast<int>(m_base + row_base) + r_grp;
            const int om1 = om0 + 8;
            const int on0 = static_cast<int>(n_base + cb * 8u) + c_grp;
            const int on1 = on0 + 1;
            const float v0 = static_cast<float>(static_cast<int32_t>(r0));
            const float v1 = static_cast<float>(static_cast<int32_t>(r1));
            const float v2 = static_cast<float>(static_cast<int32_t>(r2));
            const float v3 = static_cast<float>(static_cast<int32_t>(r3));
            if (om0 < m_dim) {
                const float sa0 = scale_a[om0];
                if (on0 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on0] = v0 * sa0 * row_scales[on0];
                if (on1 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on1] = v1 * sa0 * row_scales[on1];
            }
            if (om1 < m_dim) {
                const float sa1 = scale_a[om1];
                if (on0 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on0] = v2 * sa1 * row_scales[on0];
                if (on1 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on1] = v3 * sa1 * row_scales[on1];
            }
        }
    }
    __syncthreads();
    if (wid == 0u) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;\n" :: "r"(taddr) : "memory");
    }
}
// @section:end r4_sm100a_tcgen05_s8_core

// @section:begin r5_sm120a_omma_sf_accum
// ISA_TEMPLATE (no live Blackwell RTX silicon; verified via ptxas-matrix + sass-verify only).
// Consumer Blackwell sm_120a/sm_121a native OMMA.SF K=64 (NVFP4 UE4M3.4X / MXFP4 UE8M0.2X) + real LDSM.8.MT1616.
// b_fp4 layout per (n_tile16, k_tile64): K-major [K/2=32, N=16] bytes (512 B = 128 u32).
// ldmatrix.m16n16.x2.trans.b8 returns {b0_n0, b0_n1, b1_n0, b1_n1} for N=0..7 and N=8..15 (2x A reuse!).
template <bool IsNvfp4>
__device__ __forceinline__ void r5_omma_sf_accum_16x16(
    uint8_t sm_b[2][512],
    const uint32_t* __restrict__ a_fp4,
    const uint32_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ sfa_words,
    const uint32_t* __restrict__ sfb_words,
    int n_tile, int m_tile, int k_tiles, int lane,
    float& d0, float& d1, float& d2, float& d3,
    float& d4, float& d5, float& d6, float& d7
) {
    // 2-stage cp.async.cg 16B pipeline (32 lanes x 16B = 512B/tile, 0 FENCE.VIEW.ASYNC.S).
    const size_t b_tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles) * 128u;
    {
        const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[0] + lane * 16));
        const void* g0 = b_fp4 + b_tile_base + static_cast<size_t>(lane) * 4u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s0), "l"(g0) : "memory");
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = 0.0f;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            const uint32_t sn = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[nxt] + lane * 16));
            const void* gn = b_fp4 + b_tile_base + static_cast<size_t>(kt + 1) * 128u + static_cast<size_t>(lane) * 4u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sn), "l"(gn) : "memory");
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        const size_t a_base = (static_cast<size_t>(m_tile) * static_cast<size_t>(k_tiles) + kt) * 128u;
        const uint32_t a0 = a_fp4[a_base + lane];
        const uint32_t a1 = a_fp4[a_base + lane + 32];
        const uint32_t a2 = a_fp4[a_base + lane + 64];
        const uint32_t a3 = a_fp4[a_base + lane + 96];
        const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sm_b[cur] + lane * 16));
        uint32_t b0_n0 = 0u, b0_n1 = 0u, b1_n0 = 0u, b1_n1 = 0u;
        asm volatile(
            "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(b0_n0), "=r"(b0_n1), "=r"(b1_n0), "=r"(b1_n1) : "r"(sa) : "memory"
        );
        const uint32_t sfa = sfa_words[static_cast<size_t>(m_tile) * static_cast<size_t>(k_tiles) + kt];
        const size_t sfb_off = (static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles) + kt) * 2u;
        const uint32_t sfb0 = sfb_words[sfb_off];
        const uint32_t sfb1 = sfb_words[sfb_off + 1u];
        if constexpr (IsNvfp4) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_n0), "r"(b1_n0), "r"(sfa), "r"(sfb0)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                : "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_n1), "r"(b1_n1), "r"(sfa), "r"(sfb1)
            );
        } else {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_n0), "r"(b1_n0), "r"(sfa), "r"(sfb0)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
                : "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_n1), "r"(b1_n1), "r"(sfa), "r"(sfb1)
            );
        }
        __syncthreads();
    }
}
// @section:end r5_sm120a_omma_sf_accum

// @section:begin r5_sm120a_omma_sf_core
template <typename Policy, bool IsNvfp4>
__device__ __forceinline__ void rung_sm120a_omma_sf_impl(
    const uint32_t* __restrict__ a_fp4,
    const uint32_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ sfa_words,
    const uint32_t* __restrict__ sfb_words,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    __shared__ alignas(128) uint8_t sm_b[2][512];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 16, n_base = static_cast<int>(blockIdx.x) * 16;
    const int k_tiles = k_dim >> 6;
    if (k_tiles <= 0) {
        return;
    }
    float d0, d1, d2, d3, d4, d5, d6, d7;
    r5_omma_sf_accum_16x16<IsNvfp4>(
        sm_b, a_fp4, b_fp4, sfa_words, sfb_words,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), k_tiles, lane,
        d0, d1, d2, d3, d4, d5, d6, d7
    );
    const int om0 = m_base + grp, om1 = om0 + 8;
    const int on0 = n_base + tg * 2, on1 = on0 + 8;
    if (om0 < m_dim && on0 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on0] = d0;
    if (om0 < m_dim && on0 + 1 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on0 + 1] = d1;
    if (om1 < m_dim && on0 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on0] = d2;
    if (om1 < m_dim && on0 + 1 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on0 + 1] = d3;
    if (om0 < m_dim && on1 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on1] = d4;
    if (om0 < m_dim && on1 + 1 < n_dim) d_c[static_cast<size_t>(om0) * static_cast<size_t>(n_dim) + on1 + 1] = d5;
    if (om1 < m_dim && on1 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on1] = d6;
    if (om1 < m_dim && on1 + 1 < n_dim) d_c[static_cast<size_t>(om1) * static_cast<size_t>(n_dim) + on1 + 1] = d7;
}
// @section:end r5_sm120a_omma_sf_core

// @section:begin r5_sm120a_omma_sf_i8_out
template <typename Policy, bool IsNvfp4>
__device__ __forceinline__ void rung_sm120a_omma_sf_i8_impl(
    const uint32_t* __restrict__ a_fp4,
    const uint32_t* __restrict__ b_fp4,
    const uint32_t* __restrict__ sfa_words,
    const uint32_t* __restrict__ sfb_words,
    const uint32_t* __restrict__ res_q_in,
    const uint16_t* __restrict__ res_scales_in,
    uint32_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim
) {
    // Zero-FP32 16x128 register-only OMMA.SF epilogue (0 B extra SMEM, 0 BC): 1 warp processes 8 x 16-col subtiles.
    __shared__ alignas(128) uint8_t sm_b[2][512];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp = lane >> 2, tg = lane & 3;
    const int g = static_cast<int>(blockIdx.x);
    const int m_tile = static_cast<int>(blockIdx.y);
    const int m_base = m_tile * 16;
    const int n_cta = g * 128;
    const int k_tiles = k_dim >> 6;
    if (k_tiles <= 0) {
        return;
    }
    const int n_words = (n_dim + 3) >> 2, n_grps = (n_dim + 127) >> 7;
    const bool has_res = (res_q_in != nullptr && res_scales_in != nullptr);
    const int om0 = m_base + grp, om1 = om0 + 8;
    const float rsc0 = (has_res && om0 < m_dim) ? ue8m7_to_f32(res_scales_in[static_cast<size_t>(om0) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)]) : 0.0f;
    const float rsc1 = (has_res && om1 < m_dim) ? ue8m7_to_f32(res_scales_in[static_cast<size_t>(om1) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)]) : 0.0f;
    float r0a[8], r0b[8], r1a[8], r1b[8], r0c[8], r0d[8], r1c[8], r1d[8];
    uint32_t lm0 = 0u, lm1 = 0u;
    auto fold_res = [&](int gm, int lc, float val, float rsc, uint32_t& lmax) -> float {
        const int gn = n_cta + lc;
        if (gm >= m_dim || gn >= n_dim) return 0.0f;
        const int32_t rq = (rsc != 0.0f)
            ? static_cast<int32_t>(static_cast<int8_t>((res_q_in[static_cast<size_t>(gm) * static_cast<size_t>(n_words) + static_cast<size_t>(gn >> 2)] >> ((gn & 3) * 8)) & 0xFFu))
            : 0;
        const float out_v = fmaf(val, mix_scale, static_cast<float>(rq) * rsc);
        const uint32_t ab = __float_as_uint(out_v) & 0x7FFFFFFFu;
        lmax = (ab > lmax) ? ab : lmax;
        return out_v;
    };
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float d0, d1, d2, d3, d4, d5, d6, d7;
        r5_omma_sf_accum_16x16<IsNvfp4>(
            sm_b, a_fp4, b_fp4, sfa_words, sfb_words,
            g * 8 + nt, m_tile, k_tiles, lane,
            d0, d1, d2, d3, d4, d5, d6, d7
        );
        const int c0 = nt * 16 + tg * 2;
        const int c1 = c0 + 8;
        r0a[nt] = fold_res(om0, c0, d0, rsc0, lm0);
        r0b[nt] = fold_res(om0, c0 + 1, d1, rsc0, lm0);
        r1a[nt] = fold_res(om1, c0, d2, rsc1, lm1);
        r1b[nt] = fold_res(om1, c0 + 1, d3, rsc1, lm1);
        r0c[nt] = fold_res(om0, c1, d4, rsc0, lm0);
        r0d[nt] = fold_res(om0, c1 + 1, d5, rsc0, lm0);
        r1c[nt] = fold_res(om1, c1, d6, rsc1, lm1);
        r1d[nt] = fold_res(om1, c1 + 1, d7, rsc1, lm1);
    }
    auto shfl_max_tg = [&](uint32_t lm) -> uint16_t {
        uint32_t o1 = __shfl_xor_sync(0xFFFFFFFFu, lm, 1);
        lm = (o1 > lm) ? o1 : lm;
        uint32_t o2 = __shfl_xor_sync(0xFFFFFFFFu, lm, 2);
        lm = (o2 > lm) ? o2 : lm;
        return f32_to_ue8m7(__uint_as_float(lm) * (1.0f / 127.0f));
    };
    const uint16_t sc0_u16 = shfl_max_tg(lm0);
    const uint16_t sc1_u16 = shfl_max_tg(lm1);
    const float sc0_f = ue8m7_to_f32(sc0_u16), sc1_f = ue8m7_to_f32(sc1_u16);
    const float inv0 = (sc0_f > 1e-38f) ? fast_rcp_f32(sc0_f) : 0.0f;
    const float inv1 = (sc1_f > 1e-38f) ? fast_rcp_f32(sc1_f) : 0.0f;
    if (tg == 0) {
        if (om0 < m_dim) d_out_scales[static_cast<size_t>(om0) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)] = sc0_u16;
        if (om1 < m_dim) d_out_scales[static_cast<size_t>(om1) * static_cast<size_t>(n_grps) + static_cast<size_t>(g)] = sc1_u16;
    }
    auto pack_pair_st = [&](int gm, int gn, float v0, float v1, float inv_s) {
        const uint32_t q_lo = quant_f32x4_to_s8x4(v0, v1, 0.0f, 0.0f, inv_s) & 0xFFFFu;
        const uint32_t q_sh = q_lo << ((tg & 1) * 16);
        const uint32_t pk = q_sh | __shfl_xor_sync(0xFFFFFFFFu, q_sh, 1);
        if ((tg & 1) == 0 && gm < m_dim && gn < n_dim) {
            d_out_q[static_cast<size_t>(gm) * static_cast<size_t>(n_words) + static_cast<size_t>(gn >> 2)] = pk;
        }
    };
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int gn0 = n_cta + nt * 16 + tg * 2;
        const int gn1 = gn0 + 8;
        pack_pair_st(om0, gn0, r0a[nt], r0b[nt], inv0);
        pack_pair_st(om1, gn0, r1a[nt], r1b[nt], inv1);
        pack_pair_st(om0, gn1, r0c[nt], r0d[nt], inv0);
        pack_pair_st(om1, gn1, r1c[nt], r1d[nt], inv1);
    }
}
// @section:end r5_sm120a_omma_sf_i8_out

// @section:begin r5_sm120a_transposed_imma
// Transposed small-M tiled 32x64x64 SwapAB IMMA.16832.S8.S8 (256t = 2x4 warps, 6 KiB 0-BC XOR SMEM, coalesced 64B LDG & 128B STG).
template <int kRows>
__device__ __forceinline__ void r_stage_u32_k16_swz(
    uint32_t smem[kRows][16], const uint32_t* src,
    int row_base, int col_base, int row_dim, int col_dim, int tid, int n_thr
) {
    // Coalesced 16-word (64B) rows -> 2 rows/warp = 4 sectors (1.0x UA), XOR ((r & 6) << 1) -> 0-BC writes & MMA reads.
    constexpr int kTasks = kRows * 16;
    for (int idx = tid; idx < kTasks; idx += n_thr) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gr = row_base + r;
        const int gc = col_base + c;
        smem[r][c ^ ((r & 6) << 1)] = (gr < row_dim && gc < col_dim)
            ? src[static_cast<size_t>(gr) * static_cast<size_t>(col_dim) + gc]
            : 0u;
    }
}

template <typename Policy>
__device__ __forceinline__ void rung_transposed_imma_s8_impl(
    const int8_t* x_i8,
    const int8_t* w_i8,
    const float* scale_a,
    const float* row_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=GEMM FP32 output matrix [M, N] consumed by host/downstream consumer; 4*M*N bytes)
    float* __restrict__ d_c,
    int m_dim,
    int n_dim,
    int k_dim
) {
    __shared__ uint32_t s_x[32][16];
    __shared__ uint32_t s_w[64][16];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid >> 2, wn = wid & 3, grp = lane >> 2, tg = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * 32, n_base = static_cast<int>(blockIdx.x) * 64;
    const int k_words = k_dim >> 2;
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* ww = reinterpret_cast<const uint32_t*>(w_i8);

    int32_t c[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int kw = 0; kw < k_words; kw += 16) {
        r_stage_u32_k16_swz<32>(s_x, xw, m_base, kw, m_dim, k_words, tid, Policy::kThreads);
        r_stage_u32_k16_swz<64>(s_w, ww, n_base, kw, n_dim, k_words, tid, Policy::kThreads);
        __syncthreads();
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            if (kw + ch * 8 < k_words) {
                const int wr = wn * 16 + grp;
                const int sw0 = (wr & 6) << 1;
                const int sw8 = ((wr + 8) & 6) << 1;
                const uint32_t a0 = s_w[wr][(ch * 8 + tg) ^ sw0];
                const uint32_t a1 = s_w[wr + 8][(ch * 8 + tg) ^ sw8];
                const uint32_t a2 = s_w[wr][(ch * 8 + tg + 4) ^ sw0];
                const uint32_t a3 = s_w[wr + 8][(ch * 8 + tg + 4) ^ sw8];
#pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const int mr = wm * 16 + ms * 8 + grp;
                    const int msw = (mr & 6) << 1;
                    const uint32_t b0 = s_x[mr][(ch * 8 + tg) ^ msw];
                    const uint32_t b1 = s_x[mr][(ch * 8 + tg + 4) ^ msw];
                    mma_s8_m16n8k32(c[ms][0], c[ms][1], c[ms][2], c[ms][3], a0, a1, a2, a3, b0, b1, c[ms][0], c[ms][1], c[ms][2], c[ms][3]);
                }
            }
        }
        __syncthreads();
    }
    // Reuse freed s_w (64x16 u32 = 4096 B) as 16x64 int32 XOR-swizzled tile for 0-BC writes & coalesced 128B row STG.
    static_assert(sizeof(s_w) == 16 * 64 * sizeof(int32_t), "s_w size mismatch for coalesced epilogue");
    int32_t* s_out = reinterpret_cast<int32_t*>(&s_w[0][0]);
    const int r_epi = wm * 8 + tg * 2;
    const int c_epi0 = wn * 16 + grp;
    const int wr_swz = tg << 3;
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        s_out[r_epi * 64 + (c_epi0 ^ wr_swz)] = c[ms][0];
        s_out[(r_epi + 1) * 64 + (c_epi0 ^ wr_swz)] = c[ms][1];
        s_out[r_epi * 64 + ((c_epi0 + 8) ^ wr_swz)] = c[ms][2];
        s_out[(r_epi + 1) * 64 + ((c_epi0 + 8) ^ wr_swz)] = c[ms][3];
        __syncthreads();
        for (int r_loc = wid; r_loc < 16; r_loc += 8) {
            const int gm = m_base + (r_loc >> 3) * 16 + ms * 8 + (r_loc & 7);
            if (gm < m_dim) {
                const float sa = scale_a[gm];
                const int rd_swz = ((r_loc >> 1) & 3) << 3;
                const size_t row_off = static_cast<size_t>(gm) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_base);
                for (int col = lane; col < 64; col += 32) {
                    const int gn = n_base + col;
                    if (gn < n_dim) {
                        d_c[row_off + static_cast<size_t>(col)] = static_cast<float>(s_out[r_loc * 64 + (col ^ rd_swz)]) * sa * row_scales[gn];
                    }
                }
            }
        }
        if (ms == 0) {
            __syncthreads();
        }
    }
}
// @section:end r5_sm120a_transposed_imma

}  // namespace gpu_triage_cg
