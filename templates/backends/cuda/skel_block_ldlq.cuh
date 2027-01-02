#pragma once
// Universal FP64-prepped BlockLDLQ + GPTAQ + FOEM + optional 2-sided YAQA (--op block_ldlq).
// Zero __shared__ double, zero __restrict__ on SMEM params, zero early return/break before __syncthreads().

#include <cmath>
#include <cstdint>

namespace gpu_triage_cg {

// @section:begin ldlq_math
// Full-precision FP64 reciprocal via rcp.approx.ftz.f64 + 2 Newton-Raphson steps (0 slowpath calls).
__device__ __forceinline__ double ldlq_rcp_f64(double x) {
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = y * fma(-x, y, 2.0);
    y = y * fma(-x, y, 2.0);
    return y;
}
// @section:end ldlq_math

// @section:begin ldlq_tile8
// In-register 8x8 FP64 warp-shuffle symmetrize (sym=true) or transpose-swap (sym=false).
// Zero SMEM, zero __shared__ double, 1.0x coalesced 64B row reads/writes.
template <typename Policy, bool kSym>
__device__ __forceinline__ void ldlq_tile8_xform(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 matrix [k_cols, k_cols] symmetrized or transposed in place)
    double* __restrict__ mat,
    bool active,
    int k_cols
) {
    if (active) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_sub = lane >> 3;
        const int c_sub = lane & 7;
        const size_t n_k = static_cast<size_t>(k_cols);
        const int n_tiles = (k_cols + 7) >> 3;
        const int src0 = ((c_sub & 3) << 3) | r_sub;
        const int src1 = ((c_sub & 3) << 3) | (r_sub + 4);
        const bool pick_lo = (c_sub & 4) == 0;

        for (int ti = 0; ti < n_tiles; ++ti) {
            const int bi = ti << 3;
            for (int tj = ti; tj < n_tiles; ++tj) {
                if (warp == 0) {
                    const int bj = tj << 3;
                    const bool v_a0 = (bi + r_sub < k_cols) && (bj + c_sub < k_cols);
                    const bool v_a1 = (bi + r_sub + 4 < k_cols) && (bj + c_sub < k_cols);
                    const bool v_b0 = (bj + r_sub < k_cols) && (bi + c_sub < k_cols);
                    const bool v_b1 = (bj + r_sub + 4 < k_cols) && (bi + c_sub < k_cols);
                    const size_t idx_a0 = static_cast<size_t>(bi + r_sub) * n_k + static_cast<size_t>(bj + c_sub);
                    const size_t idx_a1 = static_cast<size_t>(bi + r_sub + 4) * n_k + static_cast<size_t>(bj + c_sub);
                    const size_t idx_b0 = static_cast<size_t>(bj + r_sub) * n_k + static_cast<size_t>(bi + c_sub);
                    const size_t idx_b1 = static_cast<size_t>(bj + r_sub + 4) * n_k + static_cast<size_t>(bi + c_sub);
                    const double a0 = v_a0 ? mat[idx_a0] : 0.0;
                    const double a1 = v_a1 ? mat[idx_a1] : 0.0;
                    const double b0 = (ti == tj) ? a0 : (v_b0 ? mat[idx_b0] : 0.0);
                    const double b1 = (ti == tj) ? a1 : (v_b1 ? mat[idx_b1] : 0.0);
                    const double bt0_lo = __shfl_sync(0xFFFFFFFFu, b0, src0);
                    const double bt0_hi = __shfl_sync(0xFFFFFFFFu, b1, src0);
                    const double bt1_lo = __shfl_sync(0xFFFFFFFFu, b0, src1);
                    const double bt1_hi = __shfl_sync(0xFFFFFFFFu, b1, src1);
                    const double bt0 = pick_lo ? bt0_lo : bt0_hi;
                    const double bt1 = pick_lo ? bt1_lo : bt1_hi;
                    const double at0_lo = __shfl_sync(0xFFFFFFFFu, a0, src0);
                    const double at0_hi = __shfl_sync(0xFFFFFFFFu, a1, src0);
                    const double at1_lo = __shfl_sync(0xFFFFFFFFu, a0, src1);
                    const double at1_hi = __shfl_sync(0xFFFFFFFFu, a1, src1);
                    const double at0 = pick_lo ? at0_lo : at0_hi;
                    const double at1 = pick_lo ? at1_lo : at1_hi;
                    const double out_a0 = kSym ? (0.5 * (a0 + bt0)) : bt0;
                    const double out_a1 = kSym ? (0.5 * (a1 + bt1)) : bt1;
                    if (v_a0) mat[idx_a0] = out_a0;
                    if (v_a1) mat[idx_a1] = out_a1;
                    if (ti != tj) {
                        const double out_b0 = kSym ? (0.5 * (b0 + at0)) : at0;
                        const double out_b1 = kSym ? (0.5 * (b1 + at1)) : at1;
                        if (v_b0) mat[idx_b0] = out_b0;
                        if (v_b1) mat[idx_b1] = out_b1;
                    }
                }
            }
        }
    }
    __syncthreads();
}
// @section:end ldlq_tile8

// @section:begin ldlq_quant
__device__ __forceinline__ float ldlq_quant_sym4(float x, float s, float inv_s) {
    if (s <= 0.0f) {
        return 0.0f;
    }
    const float q = rintf(fminf(fmaxf(x * inv_s, -7.0f), 7.0f));
    return q * s;
}
// @section:end ldlq_quant

// @section:begin ldlq_hessian_prep
template <typename Policy>
__device__ __forceinline__ void ldlq_hessian_prep_run(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 calibration Hessian matrix [k_cols, k_cols] symmetrized and normalized in place)
    double* __restrict__ h_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 GPTAQ cross-covariance matrix [k_cols, k_cols] dead-channel decoupled and normalized)
    double* __restrict__ dxxt_mat,
    int* __restrict__ dead_mask,
    // FP32_BOUNDARY(reason=host_boundary, proof=Single FP64 scalar output mean(diag(H_live)) written by thread 0)
    double* __restrict__ out_mean_diag,
    double damp,
    int k_cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t n_k = static_cast<size_t>(k_cols);

    // 1. Symmetrize H = 0.5 * (H + H^T) via in-register 8x8 warp-shuffle (1.0x coalesced, 0 SMEM).
    ldlq_tile8_xform<Policy, true>(h_mat, true, k_cols);

    // 2. Detect dead channels (diag <= 0) before any normalization (thread 0 avoids 4x diag stride).
    if (tid == 0) {
        for (int i = 0; i < k_cols; ++i) {
            const double d = h_mat[static_cast<size_t>(i) * n_k + static_cast<size_t>(i)];
            dead_mask[i] = (!(d > 0.0) || !isfinite(d)) ? 1 : 0;
        }
        __threadfence_block();
    }
    __syncthreads();

    // 3. Decouple dead rows and columns in BOTH H and dXXT BEFORE computing mean(diag(H_live)).
    const volatile int* dead_v = const_cast<const volatile int*>(dead_mask);
    for (int i = 0; i < k_cols; ++i) {
        const bool dead_i = (dead_v[i] != 0);
        const size_t row_i = static_cast<size_t>(i) * n_k;
        for (int j = tid; j < k_cols; j += Policy::kThreads) {
            if (dead_i || dead_v[j] != 0) {
                const size_t ij = row_i + static_cast<size_t>(j);
                h_mat[ij] = 0.0;
                if (dxxt_mat != nullptr) {
                    dxxt_mat[ij] = 0.0;
                }
            }
        }
    }
    __syncthreads();

    // 4. Deterministic ascending FP64 mean over live diagonals (0 __shared__ double, 0 atomics).
    if (tid == 0) {
        double sum_d = 0.0;
        int n_live = 0;
        for (int i = 0; i < k_cols; ++i) {
            if (dead_v[i] == 0) {
                sum_d += h_mat[static_cast<size_t>(i) * n_k + static_cast<size_t>(i)];
                ++n_live;
            }
        }
        *const_cast<volatile double*>(out_mean_diag) = (n_live > 0 && sum_d > 0.0) ? (sum_d * ldlq_rcp_f64(static_cast<double>(n_live))) : 1.0;
        __threadfence_block();
    }
    __syncthreads();

    // 5. Normalize live H (and dXXT) by mean(diag(H_live)), add damp*I on live, set diag(H_dead)=1.
    const double mean_d = *const_cast<const volatile double*>(out_mean_diag);
    const double inv_mean = (mean_d > 0.0) ? ldlq_rcp_f64(mean_d) : 1.0;
    const double eff_damp = (damp > 0.0) ? damp : 0.05;
    for (int i = 0; i < k_cols; ++i) {
        const bool dead_i = (dead_v[i] != 0);
        const size_t row_i = static_cast<size_t>(i) * n_k;
        for (int j = tid; j < k_cols; j += Policy::kThreads) {
            const size_t ij = row_i + static_cast<size_t>(j);
            if (dead_i || dead_v[j] != 0) {
                h_mat[ij] = (i == j) ? 1.0 : 0.0;
            } else {
                h_mat[ij] = h_mat[ij] * inv_mean + ((i == j) ? eff_damp : 0.0);
                if (dxxt_mat != nullptr) {
                    dxxt_mat[ij] *= inv_mean;
                }
            }
        }
    }
}
// @section:end ldlq_hessian_prep

// @section:begin ldlq_chol_inv
__device__ __forceinline__ double ldlq_sqrt_f64(double x) {
    double y;
    asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = y * fma(-0.5 * x, y * y, 1.5);
    y = y * fma(-0.5 * x, y * y, 1.5);
    return x * y;
}

// Right-looking upper Cholesky mat = R^T * R in place (100% coalesced row-major j=tid).
template <typename Policy>
__device__ __forceinline__ void ldlq_chol_upper_inplace(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 symmetric SPD matrix [k_cols, k_cols] factored to upper R in place)
    double* __restrict__ mat,
    int* s_fail_ptr,
    int* s_solved_ptr,
    int k_cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t n_k = static_cast<size_t>(k_cols);
    for (int k = 0; k < k_cols; ++k) {
        const size_t rk = static_cast<size_t>(k) * n_k;
        if (tid == 0 && s_solved_ptr[0] == 0 && s_fail_ptr[0] == 0) {
            const double diag = mat[rk + static_cast<size_t>(k)];
            if (!(diag > 0.0) || !isfinite(diag)) {
                s_fail_ptr[0] = 1;
            } else {
                mat[rk + static_cast<size_t>(k)] = ldlq_sqrt_f64(diag);
            }
        }
        __syncthreads();
        if (s_solved_ptr[0] == 0 && s_fail_ptr[0] == 0) {
            const double rkk_inv = ldlq_rcp_f64(mat[rk + static_cast<size_t>(k)]);
            for (int j = k + 1 + tid; j < k_cols; j += Policy::kThreads) {
                mat[rk + static_cast<size_t>(j)] *= rkk_inv;
            }
        }
        __syncthreads();
        if (s_solved_ptr[0] == 0 && s_fail_ptr[0] == 0) {
            for (int i = k + 1; i < k_cols; ++i) {
                const double r_ki = mat[rk + static_cast<size_t>(i)];
                const size_t ri = static_cast<size_t>(i) * n_k;
                for (int j = i + tid; j < k_cols; j += Policy::kThreads) {
                    mat[ri + static_cast<size_t>(j)] -= r_ki * mat[rk + static_cast<size_t>(j)];
                }
            }
        }
        __syncthreads();
    }
    if (s_solved_ptr[0] == 0 && s_fail_ptr[0] == 0) {
        for (int i = 0; i < k_cols; ++i) {
            const size_t ri = static_cast<size_t>(i) * n_k;
            for (int j = tid; j < i; j += Policy::kThreads) {
                mat[ri + static_cast<size_t>(j)] = 0.0;
            }
        }
    }
    __syncthreads();
}

template <typename Policy>
__device__ __forceinline__ void ldlq_chol_inv_run(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 normalized damped Hessian matrix [k_cols, k_cols])
    const double* __restrict__ h_norm,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 normalized GPTAQ cross-covariance [k_cols, k_cols])
    const double* __restrict__ dxxt_norm,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 Cholesky factor and inverse scratch [k_cols, k_cols])
    double* __restrict__ work_l,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 upper Cholesky inverse U with H^-1 = U^T U [k_cols, k_cols])
    double* __restrict__ u_out,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 GPTAQ upper triangular matrix P [k_cols, k_cols])
    double* __restrict__ p_out,
    int* __restrict__ out_status,
    // FP32_BOUNDARY(reason=host_boundary, proof=Single FP64 scalar output recording final effective damp used)
    double* __restrict__ out_used_damp,
    double base_damp,
    double alpha,
    int flags,
    int k_cols
) {
    __shared__ int s_fail;
    __shared__ int s_solved;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t n_k = static_cast<size_t>(k_cols);
    const double d0 = (base_damp > 0.0) ? base_damp : 0.05;
    double used_damp = d0;
    if (tid == 0) {
        s_solved = 0;
        s_fail = 0;
    }
    __syncthreads();

    for (int att = 0; att < 4; ++att) {
        const double mult = (att == 0) ? 1.0 : ((att == 1) ? 5.0 : ((att == 2) ? 10.0 : 50.0));
        const double extra = (mult - 1.0) * d0;
        if (tid == 0 && s_solved == 0) {
            s_fail = 0;
        }
        __syncthreads();

        if (s_solved == 0) {
            for (int i = 0; i < k_cols; ++i) {
                const size_t row_i = static_cast<size_t>(i) * n_k;
                for (int j = tid; j < k_cols; j += Policy::kThreads) {
                    const size_t ij = row_i + static_cast<size_t>(j);
                    work_l[ij] = h_norm[ij] + ((i == j) ? extra : 0.0);
                }
            }
        }
        __syncthreads();

        ldlq_chol_upper_inplace<Policy>(work_l, &s_fail, &s_solved, k_cols);

        // Back-substitute upper R^-1 into u_out (row-major coalesced j=tid).
        for (int i = k_cols - 1; i >= 0; --i) {
            if (s_solved == 0 && s_fail == 0) {
                const size_t ri = static_cast<size_t>(i) * n_k;
                const double rii_inv = ldlq_rcp_f64(work_l[ri + static_cast<size_t>(i)]);
                for (int j = tid; j < k_cols; j += Policy::kThreads) {
                    if (j < i) {
                        u_out[ri + static_cast<size_t>(j)] = 0.0;
                    } else if (j == i) {
                        u_out[ri + static_cast<size_t>(j)] = rii_inv;
                    } else {
                        double acc = 0.0;
                        for (int p = i + 1; p <= j; ++p) {
                            acc -= work_l[ri + static_cast<size_t>(p)] *
                                   u_out[static_cast<size_t>(p) * n_k + static_cast<size_t>(j)];
                        }
                        u_out[ri + static_cast<size_t>(j)] = acc * rii_inv;
                    }
                }
            }
            __syncthreads();
        }

        // Transpose u_out (upper R^-1 -> lower L^-1 = R^-T) so H_inv dot is 1.0x coalesced.
        ldlq_tile8_xform<Policy, false>(u_out, s_solved == 0 && s_fail == 0, k_cols);

        // Form H_inv = (L^-1)^T * (L^-1) into work_l (100% coalesced row-major j=tid).
        if (s_solved == 0 && s_fail == 0) {
            for (int i = 0; i < k_cols; ++i) {
                const size_t ri = static_cast<size_t>(i) * n_k;
                for (int j = tid; j < k_cols; j += Policy::kThreads) {
                    if (j >= i) {
                        double acc = 0.0;
                        for (int p = i; p < k_cols; ++p) {
                            const size_t rp = static_cast<size_t>(p) * n_k;
                            acc += u_out[rp + static_cast<size_t>(i)] * u_out[rp + static_cast<size_t>(j)];
                        }
                        work_l[ri + static_cast<size_t>(j)] = acc;
                    } else {
                        work_l[ri + static_cast<size_t>(j)] = 0.0;
                    }
                }
            }
        }
        __syncthreads();

        // Right-looking upper Cholesky of H_inv = U^T * U directly into work_l.
        ldlq_chol_upper_inplace<Policy>(work_l, &s_fail, &s_solved, k_cols);

        if (s_solved == 0 && s_fail == 0) {
            for (int i = 0; i < k_cols; ++i) {
                const size_t ri = static_cast<size_t>(i) * n_k;
                for (int j = tid; j < k_cols; j += Policy::kThreads) {
                    u_out[ri + static_cast<size_t>(j)] = (i <= j) ? work_l[ri + static_cast<size_t>(j)] : 0.0;
                }
            }
            used_damp = mult * d0;
        }
        const int was_solved = s_solved;
        const int did_fail = s_fail;
        __syncthreads();
        if (tid == 0 && was_solved == 0 && did_fail == 0) {
            s_solved = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (out_status != nullptr) {
            out_status[0] = (s_solved != 0) ? 0 : -1;
        }
        if (out_used_damp != nullptr) {
            out_used_damp[0] = used_damp;
        }
    }

    const bool compute_p = (p_out != nullptr) && (s_solved != 0) && ((flags & 1) == 0) && (dxxt_norm != nullptr) && (alpha != 0.0);
    if (p_out != nullptr && !compute_p) {
        for (int i = 0; i < k_cols; ++i) {
            const size_t row_i = static_cast<size_t>(i) * n_k;
            for (int j = tid; j < k_cols; j += Policy::kThreads) {
                p_out[row_i + static_cast<size_t>(j)] = 0.0;
            }
        }
    }
    if (compute_p) {
        // Store U^T into p_out temporarily (1.0x coalesced), then T = triu_1(dXXT * U^T) into work_l.
        for (int i = 0; i < k_cols; ++i) {
            const size_t row_i = static_cast<size_t>(i) * n_k;
            for (int j = tid; j < k_cols; j += Policy::kThreads) {
                p_out[row_i + static_cast<size_t>(j)] = u_out[row_i + static_cast<size_t>(j)];
            }
        }
    }
    __syncthreads();
    ldlq_tile8_xform<Policy, false>(p_out, compute_p, k_cols);
    // Strictly upper triangular matmul helper (avoids duplication between T and P steps; 1.0x coalesced).
    auto triu1_mm = [&](const double* a_mat, const double* b_mat, double* c_mat, double scale_c) {
        for (int i = 0; i < k_cols; ++i) {
            const size_t row_i = static_cast<size_t>(i) * n_k;
            for (int j = tid; j < k_cols; j += Policy::kThreads) {
                if (i < j) {
                    double acc = 0.0;
                    for (int m = i; m < k_cols; ++m) {
                        acc += a_mat[row_i + static_cast<size_t>(m)] * b_mat[static_cast<size_t>(m) * n_k + static_cast<size_t>(j)];
                    }
                    c_mat[row_i + static_cast<size_t>(j)] = scale_c * acc;
                } else {
                    c_mat[row_i + static_cast<size_t>(j)] = 0.0;
                }
            }
        }
    };
    if (compute_p) {
        triu1_mm(dxxt_norm, p_out, work_l, 1.0);
    }
    __syncthreads();
    if (compute_p) {
        triu1_mm(work_l, u_out, p_out, alpha);
    }
}
// @section:end ldlq_chol_inv

// @section:begin ldlq_step_scalar
template <typename Policy>
__device__ __forceinline__ void ldlq_step_scalar_run(
    // FP32_BOUNDARY(reason=host_boundary, proof=Original un-mutated weight matrix [n_out, k_cols] for FOEM and GPTAQ)
    const float* __restrict__ w_raw,
    // FP32_BOUNDARY(reason=host_boundary, proof=Mutable working weight matrix [n_out, k_cols] updated in place by LDLQ)
    float* __restrict__ w_work,
    // FP32_BOUNDARY(reason=host_boundary, proof=Quantized output weight matrix [n_out, k_cols])
    float* __restrict__ q_out,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 upper Cholesky inverse U [k_cols, k_cols])
    const double* __restrict__ u_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 GPTAQ matrix P [k_cols, k_cols], nullptr disables P)
    const double* __restrict__ p_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-row symmetric INT4 quantization scales [n_out])
    const float* __restrict__ row_scale,
    float beta,
    int flags,
    int n_out,
    int k_cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (tid >> 5);
    const bool row_valid = (row < n_out);
    const size_t n_k = static_cast<size_t>(k_cols);
    const size_t r_off = row_valid ? (static_cast<size_t>(row) * n_k) : 0u;
    const float s = row_valid ? row_scale[row] : 0.0f;
    const float inv_s = (s > 0.0f) ? __fdividef(1.0f, s) : 0.0f;
    const bool p_active = (p_mat != nullptr) && ((flags & 1) == 0);
    const double beta_d = static_cast<double>(beta);

    // 1 warp per output row, coalesced j = c + 1 + lane (0 SMEM, 0 BAR.SYNC, 1.0x sectors).
    for (int c = 0; c < k_cols; ++c) {
        const size_t c_idx = r_off + static_cast<size_t>(c);
        double e_c = 0.0;
        float w_raw_c = 0.0f;
        if (row_valid && lane == 0) {
            // Capture W1_pre strictly BEFORE mutating column c.
            const float w1_pre = w_work[c_idx];
            w_raw_c = w_raw[c_idx];
            const float q_c = ldlq_quant_sym4(w1_pre, s, inv_s);
            q_out[c_idx] = q_c;
            w_work[c_idx] = q_c;
            const double u_cc_inv = ldlq_rcp_f64(u_mat[static_cast<size_t>(c) * n_k + static_cast<size_t>(c)]);
            e_c = (static_cast<double>(w1_pre - q_c) - beta_d * static_cast<double>(w1_pre - w_raw_c)) * u_cc_inv;
        }
        e_c = __shfl_sync(0xFFFFFFFFu, e_c, 0);
        w_raw_c = __shfl_sync(0xFFFFFFFFu, w_raw_c, 0);
        if (row_valid && c + 1 < k_cols) {
            const size_t row_c = static_cast<size_t>(c) * n_k;
            for (int j = c + 1 + lane; j < k_cols; j += 32) {
                const size_t cj = row_c + static_cast<size_t>(j);
                double upd = -e_c * u_mat[cj];
                if (p_active) {
                    upd += static_cast<double>(w_raw_c) * p_mat[cj];
                }
                const size_t rj = r_off + static_cast<size_t>(j);
                float wn = static_cast<float>(static_cast<double>(w_work[rj]) + upd);
                // Mandatory FOEM boundary pullback on column c + 1.
                if (beta != 0.0f && j == c + 1) {
                    wn = wn - beta * (wn - w_raw[rj]);
                }
                w_work[rj] = wn;
            }
        }
        __syncthreads();
    }
}
// @section:end ldlq_step_scalar

// @section:begin ldlq_step_tile16
__device__ __forceinline__ void ldlq_row_tile16_step(
    // FP32_BOUNDARY(reason=host_boundary, proof=Original un-mutated weight matrix [n_out, k_cols] for FOEM and GPTAQ)
    const float* __restrict__ w_raw,
    // FP32_BOUNDARY(reason=host_boundary, proof=Mutable working weight matrix [n_out, k_cols] updated in place)
    float* __restrict__ w_work,
    // FP32_BOUNDARY(reason=host_boundary, proof=Quantized output weight matrix [n_out, k_cols])
    float* __restrict__ q_out,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 upper Cholesky inverse U [k_cols, k_cols])
    const double* __restrict__ u_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 GPTAQ matrix P [k_cols, k_cols])
    const double* __restrict__ p_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-row symmetric INT4 quantization scales [n_out])
    const float* __restrict__ row_scale,
    int row_idx,
    bool row_valid,
    float beta,
    bool p_active,
    int k_cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane16 = tid & 15;
    const int half_base = tid & 16;
    const double beta_d = static_cast<double>(beta);
    const size_t n_k = static_cast<size_t>(k_cols);
    const size_t r_off = row_valid ? (static_cast<size_t>(row_idx) * n_k) : 0u;
    const float s = row_valid ? row_scale[row_idx] : 0.0f;
    const float inv_s = (s > 0.0f) ? __fdividef(1.0f, s) : 0.0f;

    for (int c = 0; c < k_cols; c += 16) {
        const int b_cur = ((c + 16) <= k_cols) ? 16 : (k_cols - c);
        const bool c_valid = row_valid && (lane16 < b_cur);
        const size_t c_idx = r_off + static_cast<size_t>(c + lane16);
        float w_cur = c_valid ? w_work[c_idx] : 0.0f;
        const float w_raw_val = c_valid ? w_raw[c_idx] : 0.0f;
        double e_val = 0.0;

        // Inner-block sequential quantization (exact within-block GPTQ/GPTAQ/FOEM).
        for (int k_in = 0; k_in < b_cur; ++k_in) {
            double e_k = 0.0;
            if (c_valid && lane16 == k_in) {
                const float w1_pre = w_cur;
                const float q_k = ldlq_quant_sym4(w1_pre, s, inv_s);
                q_out[c_idx] = q_k;
                w_work[c_idx] = q_k;
                w_cur = q_k;
                const double u_kk_inv = ldlq_rcp_f64(u_mat[static_cast<size_t>(c + k_in) * n_k + static_cast<size_t>(c + k_in)]);
                e_k = (static_cast<double>(w1_pre - q_k) - beta_d * static_cast<double>(w1_pre - w_raw_val)) * u_kk_inv;
                e_val = e_k;
            }
            const double e_b = __shfl_sync(0xFFFFFFFFu, e_k, half_base | k_in);
            const float wr_b = __shfl_sync(0xFFFFFFFFu, w_raw_val, half_base | k_in);
            if (c_valid && lane16 > k_in) {
                const size_t ij = static_cast<size_t>(c + k_in) * n_k + static_cast<size_t>(c + lane16);
                double upd = -e_b * u_mat[ij];
                if (p_active) {
                    upd += static_cast<double>(wr_b) * p_mat[ij];
                }
                w_cur = static_cast<float>(static_cast<double>(w_cur) + upd);
            }
        }

        // Block-level trailing propagation: W[:, ce:] -= E * U[c:ce, ce:] (+ GPTAQ P).
        const int ce = c + b_cur;
        for (int j = ce; j < k_cols; ++j) {
            double term = 0.0;
            if (c_valid) {
                const size_t ij = static_cast<size_t>(c + lane16) * n_k + static_cast<size_t>(j);
                term = -e_val * u_mat[ij];
                if (p_active) {
                    term += static_cast<double>(w_raw_val) * p_mat[ij];
                }
            }
            term += __shfl_xor_sync(0xFFFFFFFFu, term, 8);
            term += __shfl_xor_sync(0xFFFFFFFFu, term, 4);
            term += __shfl_xor_sync(0xFFFFFFFFu, term, 2);
            term += __shfl_xor_sync(0xFFFFFFFFu, term, 1);
            if (row_valid && lane16 == 0) {
                const size_t rj = r_off + static_cast<size_t>(j);
                float wn = static_cast<float>(static_cast<double>(w_work[rj]) + term);
                // Mandatory FOEM boundary pullback on W[:, ce : ce + 16].
                if (beta != 0.0f && j < ce + 16) {
                    wn = wn - beta * (wn - w_raw[rj]);
                }
                w_work[rj] = wn;
            }
        }
        __syncthreads();
    }
}

template <typename Policy>
__device__ __forceinline__ void ldlq_step_tile16_run(
    // FP32_BOUNDARY(reason=host_boundary, proof=Original un-mutated weight matrix [n_out, k_cols] for FOEM, GPTAQ, YAQA)
    const float* __restrict__ w_raw,
    // FP32_BOUNDARY(reason=host_boundary, proof=Mutable working weight matrix [n_out, k_cols] updated by BlockLDLQ b=16)
    float* __restrict__ w_work,
    // FP32_BOUNDARY(reason=host_boundary, proof=Quantized output weight matrix [n_out, k_cols])
    float* __restrict__ q_out,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 upper Cholesky inverse U [k_cols, k_cols])
    const double* __restrict__ u_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline FP64 GPTAQ matrix P [k_cols, k_cols], nullptr disables P)
    const double* __restrict__ p_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional offline FP64 YAQA output Hessian [n_out, n_out], nullptr disables)
    const double* __restrict__ h_out_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-row symmetric INT4 quantization scales [n_out])
    const float* __restrict__ row_scale,
    float beta,
    int flags,
    int n_out,
    int k_cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const bool p_active = (p_mat != nullptr) && ((flags & 1) == 0);
    const size_t n_k = static_cast<size_t>(k_cols);

    if (h_out_ptr == nullptr) {
        // 1-sided BlockLDLQ (b=16): warp-cooperative 16 lanes per row, multi-CTA.
        const int row_iter = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 4) + (tid >> 4);
        ldlq_row_tile16_step(w_raw, w_work, q_out, u_mat, p_mat, row_scale, row_iter, row_iter < n_out, beta, p_active, k_cols);
    } else {
        // 2-sided YAQA (grid=(1,1,1)): apply H_out cross-row compensation then b=16 BlockLDLQ (H_in + P + beta) per row.
        const size_t n_o = static_cast<size_t>(n_out);
        for (int r_cur = 0; r_cur < n_out; ++r_cur) {
            const double h_rr = h_out_ptr[static_cast<size_t>(r_cur) * n_o + static_cast<size_t>(r_cur)];
            const double inv_hrr = (h_rr > 0.0) ? ldlq_rcp_f64(h_rr) : 0.0;
            const size_t r_off = static_cast<size_t>(r_cur) * n_k;
            for (int col = tid; col < k_cols; col += Policy::kThreads) {
                double acc = 0.0;
                for (int sv = 0; sv < r_cur; ++sv) {
                    const double h_rs = h_out_ptr[static_cast<size_t>(r_cur) * n_o + static_cast<size_t>(sv)];
                    const size_t s_idx = static_cast<size_t>(sv) * n_k + static_cast<size_t>(col);
                    acc += (h_rs * inv_hrr) * static_cast<double>(w_raw[s_idx] - q_out[s_idx]);
                }
                w_work[r_off + static_cast<size_t>(col)] =
                    static_cast<float>(static_cast<double>(w_raw[r_off + static_cast<size_t>(col)]) + acc);
            }
            __syncthreads();
            ldlq_row_tile16_step(w_raw, w_work, q_out, u_mat, p_mat, row_scale, r_cur, tid < 16, beta, p_active, k_cols);
            __syncthreads();
        }
    }
}
// @section:end ldlq_step_tile16

}  // namespace gpu_triage_cg
