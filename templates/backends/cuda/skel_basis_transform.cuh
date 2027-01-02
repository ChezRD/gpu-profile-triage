#pragma once
// Streaming orthogonal/invertible basis transform skeleton (4 bases):
//   1) FWHT-128 (+ optional sign vector S for S*H_128 / H_128*S inverse)
//   2) Kronecker-FWHT (Q_m x H_128 over arbitrary k_cols = m * 128, e.g. 256/384/768/1280)
//   3) RHAD-256 (deterministic rad_seed Rademacher signs + 256-pt orthonormal FWHT)
//   4) FlatQuant Kronecker ((P_L x P_R) vec(X) = vec(P_L X P_R^T), p_l_dim * p_r_dim == k_cols)
//
// Guarantees:
//   - 0 B static SMEM, 0 BAR.SYNC, <= 64 REG, 0 B stack, 0 spills
//   - Zero __restrict__ on __shared__ parameters, zero early break before barriers
//   - Coalesced float4 streaming loads/stores where k_cols is a multiple of 4

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin basis_common
[[maybe_unused]] constexpr float kBasisInvSqrt128 = 0.08838834764831845f;
[[maybe_unused]] constexpr float kBasisInvSqrt256 = 0.0625f;

__device__ __forceinline__ uint64_t basis_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float basis_rademacher_sign(uint64_t seed, uint64_t idx) {
    return (basis_splitmix64(seed ^ (idx * 0xD6E8FEB86659FD93ULL)) & 1ULL) ? -1.0f : 1.0f;
}

template <int kVec>
__device__ __forceinline__ void basis_warp_wht_inplace(float (&v)[kVec], int lane, float norm_scale) {
#pragma unroll
    for (int span = 1; span < kVec; span <<= 1) {
#pragma unroll
        for (int i = 0; i < kVec; i += (span << 1)) {
#pragma unroll
            for (int j = 0; j < span; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + span];
                v[i + j] = a + b;
                v[i + j + span] = a - b;
            }
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float sgn = (lane & step) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], step);
            v[i] = fmaf(sgn, v[i], peer);
        }
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
        v[i] *= norm_scale;
    }
}

__device__ __forceinline__ size_t basis_row_base_f4(int row, int k_f4) {
    return static_cast<size_t>(row) * static_cast<size_t>(k_f4);
}
// @section:end basis_common

// @section:begin basis_fwht128
template <int kThreads>
__device__ __forceinline__ void basis_fwht128_slab_impl(
    const float* __restrict__ in_slab,
    const float* __restrict__ signs,
    float* __restrict__ out_slab,
    int row_offset,
    int slab_rows,
    int k_cols,
    int is_inverse
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || (k_cols & 127) != 0) return;

    const int n_chunks = k_cols >> 7;
    const int k_f4 = k_cols >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(in_slab) + basis_row_base_f4(row, k_f4);
    float4* dst4 = reinterpret_cast<float4*>(out_slab) + basis_row_base_f4(row, k_f4);
    const float4* sgn4 = (signs != nullptr) ? reinterpret_cast<const float4*>(signs) : nullptr;
    (void)row_offset;

    for (int ch = wid; ch < n_chunks; ch += kWarps) {
        const int idx4 = ch * 32 + lane;
        const float4 xv = src4[idx4];
        const float4 sv = (sgn4 != nullptr) ? sgn4[idx4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float v[4] = { xv.x, xv.y, xv.z, xv.w };
        if (is_inverse == 0) {
            v[0] *= sv.x;
            v[1] *= sv.y;
            v[2] *= sv.z;
            v[3] *= sv.w;
        }
        basis_warp_wht_inplace<4>(v, lane, kBasisInvSqrt128);
        if (is_inverse != 0) {
            v[0] *= sv.x;
            v[1] *= sv.y;
            v[2] *= sv.z;
            v[3] *= sv.w;
        }
        dst4[idx4] = make_float4(v[0], v[1], v[2], v[3]);
    }
}
// @section:end basis_fwht128

// @section:begin basis_kron_fwht
template <int kThreads>
__device__ __forceinline__ void basis_kron_fwht_slab_impl(
    const float* __restrict__ in_slab,
    const float* __restrict__ q_mat,
    float* __restrict__ out_slab,
    int row_offset,
    int slab_rows,
    int k_cols,
    int kron_m,
    int is_inverse
) {
    // Orthogonal Kronecker transform Q_m (x) H_128 over k_cols = kron_m * 128.
    // Forward applies Q_m; inverse applies Q_m^T (since Q_m is orthogonal and H_128 is symmetric orthonormal).
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || kron_m <= 0 || k_cols != kron_m * 128) return;
    constexpr int kWarps = kThreads >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const size_t rbase = basis_row_base_f4(row, k_cols >> 2);
    const float4* src4 = reinterpret_cast<const float4*>(in_slab) + rbase;
    float4* dst4 = reinterpret_cast<float4*>(out_slab) + rbase;
    (void)row_offset;

    for (int r_out = wid; r_out < kron_m; r_out += kWarps) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int c_in = 0; c_in < kron_m; ++c_in) {
            const float qv = (q_mat != nullptr)
                ? q_mat[is_inverse ? (c_in * kron_m + r_out) : (r_out * kron_m + c_in)]
                : ((c_in == r_out) ? 1.0f : 0.0f);
            const float4 xv = src4[c_in * 32 + lane];
            float v[4] = { xv.x, xv.y, xv.z, xv.w };
            basis_warp_wht_inplace<4>(v, lane, kBasisInvSqrt128);
            acc[0] = fmaf(qv, v[0], acc[0]);
            acc[1] = fmaf(qv, v[1], acc[1]);
            acc[2] = fmaf(qv, v[2], acc[2]);
            acc[3] = fmaf(qv, v[3], acc[3]);
        }
        dst4[r_out * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
}
// @section:end basis_kron_fwht

// @section:begin basis_rhad256
template <int kThreads>
__device__ __forceinline__ void basis_rhad256_slab_impl(
    const float* __restrict__ in_slab,
    float* __restrict__ out_slab,
    uint64_t rad_seed,
    int row_offset,
    int slab_rows,
    int k_cols,
    int is_inverse
) {
    // 256-pt randomized Hadamard: forward = H_256(S * x), inverse = S * H_256(y) where S = +/-1 from rad_seed.
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || (k_cols & 255) != 0) return;
    const size_t rbase = basis_row_base_f4(row, k_cols >> 2);
    const int n_chunks = k_cols >> 8;
    const float4* src4 = reinterpret_cast<const float4*>(in_slab) + rbase;
    float4* dst4 = reinterpret_cast<float4*>(out_slab) + rbase;
    (void)row_offset;

    for (int ch = wid; ch < n_chunks; ch += kWarps) {
        // Coalesced stride-1 float4 loads: lo half = cols [0..127], hi half = cols [128..255].
        const int lo_idx = ch * 64 + lane;
        const int hi_idx = lo_idx + 32;
        const float4 a = src4[lo_idx];
        const float4 b = src4[hi_idx];
        float v_lo[4] = { a.x, a.y, a.z, a.w };
        float v_hi[4] = { b.x, b.y, b.z, b.w };
        const uint64_t col_lo = static_cast<uint64_t>(lo_idx) * 4ULL;
        const uint64_t col_hi = static_cast<uint64_t>(hi_idx) * 4ULL;
        float s_lo[4], s_hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_lo[i] = basis_rademacher_sign(rad_seed, col_lo + static_cast<uint64_t>(i));
            s_hi[i] = basis_rademacher_sign(rad_seed, col_hi + static_cast<uint64_t>(i));
            if (is_inverse == 0) {
                v_lo[i] *= s_lo[i];
                v_hi[i] *= s_hi[i];
            }
        }
        basis_warp_wht_inplace<4>(v_lo, lane, kBasisInvSqrt256);
        basis_warp_wht_inplace<4>(v_hi, lane, kBasisInvSqrt256);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = v_lo[i];
            const float y = v_hi[i];
            v_lo[i] = x + y;
            v_hi[i] = x - y;
            if (is_inverse != 0) {
                v_lo[i] *= s_lo[i];
                v_hi[i] *= s_hi[i];
            }
        }
        dst4[lo_idx] = make_float4(v_lo[0], v_lo[1], v_lo[2], v_lo[3]);
        dst4[hi_idx] = make_float4(v_hi[0], v_hi[1], v_hi[2], v_hi[3]);
    }
}
// @section:end basis_rhad256

// @section:begin basis_flatquant_kron
template <int kThreads>
__device__ __forceinline__ void basis_flatquant_kron_slab_impl(
    const float* __restrict__ in_slab,
    const float* __restrict__ p_l,
    const float* __restrict__ p_r,
    float* __restrict__ out_slab,
    int row_offset,
    int slab_rows,
    int k_cols,
    int p_l_dim,
    int p_r_dim
) {
    // Learned invertible Kronecker transform: vec(Y) = (P_L x P_R) vec(X) = vec(P_L X P_R^T).
    // Row-major layout: X[i, j] = in[i * p_r_dim + j], P_L[l, i] = p_l[l * p_l_dim + i], P_R[r, j] = p_r[r * p_r_dim + j].
    // Inverse passes (P_L^-1, P_R^-1) into the exact same formula.
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || p_l_dim <= 0 || p_r_dim <= 0 || p_l_dim * p_r_dim != k_cols) return;

    const float* x_row = in_slab + static_cast<size_t>(row) * static_cast<size_t>(k_cols);
    float* y_row = out_slab + static_cast<size_t>(row) * static_cast<size_t>(k_cols);
    (void)row_offset;

    for (int col = tid; col < k_cols; col += kThreads) {
        const int l = col / p_r_dim;
        const int r = col - l * p_r_dim;
        float acc = 0.0f;
        for (int i = 0; i < p_l_dim; ++i) {
            const float pl_li = p_l[l * p_l_dim + i];
            float inner = 0.0f;
            for (int j = 0; j < p_r_dim; ++j) {
                inner = fmaf(x_row[i * p_r_dim + j], p_r[r * p_r_dim + j], inner);
            }
            acc = fmaf(pl_li, inner, acc);
        }
        y_row[col] = acc;
    }
}
// @section:end basis_flatquant_kron

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_basis_fwht128(
    const float* in_slab, const float* signs, float* out_slab,
    int row_offset, int slab_rows, int k_cols, int is_inverse
) {
    basis_fwht128_slab_impl<kThreads>(in_slab, signs, out_slab, row_offset, slab_rows, k_cols, is_inverse);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_basis_kron_fwht(
    const float* in_slab, const float* q_mat, float* out_slab,
    int row_offset, int slab_rows, int k_cols, int kron_m, int is_inverse
) {
    basis_kron_fwht_slab_impl<kThreads>(in_slab, q_mat, out_slab, row_offset, slab_rows, k_cols, kron_m, is_inverse);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_basis_rhad256(
    const float* in_slab, float* out_slab, uint64_t rad_seed,
    int row_offset, int slab_rows, int k_cols, int is_inverse
) {
    basis_rhad256_slab_impl<kThreads>(in_slab, out_slab, rad_seed, row_offset, slab_rows, k_cols, is_inverse);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_basis_flatquant_kron(
    const float* in_slab, const float* p_l, const float* p_r, float* out_slab,
    int row_offset, int slab_rows, int k_cols, int p_l_dim, int p_r_dim
) {
    basis_flatquant_kron_slab_impl<kThreads>(in_slab, p_l, p_r, out_slab, row_offset, slab_rows, k_cols, p_l_dim, p_r_dim);
}

} // namespace gpu_triage_cg
