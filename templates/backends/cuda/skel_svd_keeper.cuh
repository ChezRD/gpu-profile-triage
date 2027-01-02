#pragma once
// Two-pass streaming GPU Randomized HMT SVD and salient keeper extraction skeleton.
// Guarantees:
//   - Zero __shared__ FP64/FP16/float tiles and zero __float_as_uint SMEM bitcast smuggling
//   - Zero __restrict__ on __shared__ pointer parameters (nvcc 13.5 safe)
//   - Zero early break/return before __syncthreads() (pure warp-shuffle reductions, 0 BAR.SYNC)
//   - Exact FP64 accumulation across slabs so 1-slab == multi-slab (< 1e-6)
//   - Deterministic lowest-index tie-break in salient keeper top-K selection

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin svd_keeper_helpers
__device__ __forceinline__ double svd_rcp_f64(double b) {
    // 53-bit Newton-Raphson reciprocal avoiding __cuda_sm20_div_rn_f64_full slowpath CALLs.
    if (b == 0.0) return 0.0;
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(b));
    y = y * fma(-b, y, 2.0);
    y = y * fma(-b, y, 2.0);
    y = y * fma(-b, y, 2.0);
    return y;
}

__device__ __forceinline__ double svd_rsqrt_f64(double x) {
    // 53-bit Newton-Raphson rsqrt avoiding __cuda_sm20_dsqrt_rn_f64_mediumpath_v1 slowpath CALLs.
    if (x <= 0.0) return 0.0;
    double y;
    asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    const double hx = 0.5 * x;
    y = y * fma(-hx * y, y, 1.5);
    y = y * fma(-hx * y, y, 1.5);
    y = y * fma(-hx * y, y, 1.5);
    return y;
}

__device__ __forceinline__ double svd_sqrt_f64(double x) {
    return (x > 0.0) ? (x * svd_rsqrt_f64(x)) : 0.0;
}

__device__ __forceinline__ double svd_warp_sum_f64(double val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ void svd_jacobi_rotate(
    double* mat, double* evec, int q_dim, int p, int q
) {
    const double app = mat[p * q_dim + p];
    const double aqq = mat[q * q_dim + q];
    const double apq = mat[p * q_dim + q];
    if (fabs(apq) <= 1e-15 * (fabs(app) + fabs(aqq) + 1.0)) {
        return;
    }
    const double tau = (aqq - app) * svd_rcp_f64(2.0 * apq);
    const double sgn = (tau >= 0.0) ? 1.0 : -1.0;
    const double t = sgn * svd_rcp_f64(fabs(tau) + svd_sqrt_f64(1.0 + tau * tau));
    const double c = svd_rsqrt_f64(1.0 + t * t);
    const double s = t * c;

    mat[p * q_dim + p] = app - t * apq;
    mat[q * q_dim + q] = aqq + t * apq;
    mat[p * q_dim + q] = 0.0;
    mat[q * q_dim + p] = 0.0;
    for (int k = 0; k < q_dim; ++k) {
        if (k != p && k != q) {
            const double akp = mat[k * q_dim + p];
            const double akq = mat[k * q_dim + q];
            const double np = c * akp - s * akq;
            const double nq = s * akp + c * akq;
            mat[k * q_dim + p] = np;
            mat[p * q_dim + k] = np;
            mat[k * q_dim + q] = nq;
            mat[q * q_dim + k] = nq;
        }
    }
    for (int k = 0; k < q_dim; ++k) {
        const double ekp = evec[k * q_dim + p];
        const double ekq = evec[k * q_dim + q];
        evec[k * q_dim + p] = c * ekp - s * ekq;
        evec[k * q_dim + q] = s * ekp + c * ekq;
    }
}
__device__ __forceinline__ double svd_col_norm_f64(
    const double* q_buf, int k_cols, int j, int lane
) {
    double s = 0.0;
    const size_t col_off = static_cast<size_t>(j) * static_cast<size_t>(k_cols);
    for (int k = lane; k < k_cols; k += 32) {
        const double val = q_buf[col_off + static_cast<size_t>(k)];
        s += val * val;
    }
    return svd_sqrt_f64(svd_warp_sum_f64(s));
}
// @section:end svd_keeper_helpers

// @section:begin svd_sketch_slab
template <int kThreads>
__device__ __forceinline__ void svd_sketch_y_slab_impl(
    const float* __restrict__ w_slab,
    const float* __restrict__ omega,
    double* __restrict__ y_slab,
    int slab_rows,
    int k_cols,
    int q_dim
) {
    // Pass 1a: compute Y_s = W_s * Omega [slab_rows, q_dim] in FP64.
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= slab_rows || c >= q_dim) {
        return;
    }
    const size_t w_base = static_cast<size_t>(r) * static_cast<size_t>(k_cols);
    double acc = 0.0;
    for (int k = 0; k < k_cols; ++k) {
        acc += static_cast<double>(w_slab[w_base + static_cast<size_t>(k)]) *
               static_cast<double>(omega[static_cast<size_t>(k) * static_cast<size_t>(q_dim) + static_cast<size_t>(c)]);
    }
    y_slab[static_cast<size_t>(r) * static_cast<size_t>(q_dim) + static_cast<size_t>(c)] = acc;
}

template <int kThreads>
__device__ __forceinline__ void svd_sketch_g_slab_impl(
    const float* __restrict__ w_slab,
    const double* __restrict__ y_slab,
    double* __restrict__ g_accum,
    int slab_rows,
    int k_cols,
    int q_dim
) {
    // Pass 1b: accumulate G[k, c] += sum_r W_s[r, k] * Y_s[r, c] in FP64 (1-slab == multi-slab).
    const int c = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    if (k >= k_cols || c >= q_dim) {
        return;
    }
    double acc = 0.0;
    for (int r = 0; r < slab_rows; ++r) {
        acc += static_cast<double>(w_slab[static_cast<size_t>(r) * static_cast<size_t>(k_cols) + static_cast<size_t>(k)]) *
               y_slab[static_cast<size_t>(r) * static_cast<size_t>(q_dim) + static_cast<size_t>(c)];
    }
    atomicAdd(&g_accum[static_cast<size_t>(k) * static_cast<size_t>(q_dim) + static_cast<size_t>(c)], acc);
}
// @section:end svd_sketch_slab

// @section:begin svd_finalize_v
__device__ __forceinline__ void svd_finalize_v_impl(
    const double* __restrict__ g_accum,
    double* __restrict__ q_buf,
    double* __restrict__ r_buf,
    double* __restrict__ sym_buf,
    double* __restrict__ evec_buf,
    double* __restrict__ v_out,
    int k_cols,
    int q_dim,
    int rank
) {
    // Single-warp active (CTA=64 for 64-reg cap) exact FP64 2-pass MGS orthonormalization + Jacobi eigensolver on R*R^T.
    // q_buf is column-major [q_dim, k_cols] for 1.0x coalesced warp reads; all barriers are CTA-uniform __syncthreads().
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const bool active_cta = (static_cast<int>(blockIdx.x) == 0);
    const bool active_w = active_cta && (tid < 32);

    if (active_cta && tid == 0) {
        // Scalar transpose G[k_cols, q_dim] -> column-major Q[q_dim, k_cols] (zero 4x uncoalesced warp scatter)
        for (int k = 0; k < k_cols; ++k) {
            for (int j = 0; j < q_dim; ++j) {
                q_buf[static_cast<size_t>(j) * static_cast<size_t>(k_cols) + static_cast<size_t>(k)] =
                    g_accum[static_cast<size_t>(k) * static_cast<size_t>(q_dim) + static_cast<size_t>(j)];
            }
        }
        for (int i = 0; i < q_dim * q_dim; ++i) {
            r_buf[i] = 0.0;
        }
    }
    __syncthreads();

    if (active_w) {
        // Determine max column norm for rank-deficiency threshold.
        double max_nrm = 0.0;
        for (int j = 0; j < q_dim; ++j) {
            const double nrm = svd_col_norm_f64(q_buf, k_cols, j, lane);
            if (nrm > max_nrm) max_nrm = nrm;
        }
        const double eps_nrm = 1e-13 * max_nrm;

        // 2-pass Modified Gram-Schmidt recording upper-triangular R = Q^T * G directly (1.0x coalesced Q).
        for (int j = 0; j < q_dim; ++j) {
            const size_t col_j = static_cast<size_t>(j) * static_cast<size_t>(k_cols);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < j; ++i) {
                    const size_t col_i = static_cast<size_t>(i) * static_cast<size_t>(k_cols);
                    double dot_l = 0.0;
                    for (int k = lane; k < k_cols; k += 32) {
                        dot_l += q_buf[col_i + static_cast<size_t>(k)] * q_buf[col_j + static_cast<size_t>(k)];
                    }
                    const double dot = svd_warp_sum_f64(dot_l);
                    if (lane == 0) {
                        r_buf[i * q_dim + j] += dot;
                    }
                    for (int k = lane; k < k_cols; k += 32) {
                        q_buf[col_j + static_cast<size_t>(k)] -= dot * q_buf[col_i + static_cast<size_t>(k)];
                    }
                }
            }
            const double nrm = svd_col_norm_f64(q_buf, k_cols, j, lane);
            if (nrm > eps_nrm && nrm > 0.0) {
                if (lane == 0) {
                    r_buf[j * q_dim + j] = nrm;
                }
                const double inv_n = svd_rcp_f64(nrm);
                for (int k = lane; k < k_cols; k += 32) {
                    q_buf[col_j + static_cast<size_t>(k)] *= inv_n;
                }
            } else {
                for (int k = lane; k < k_cols; k += 32) {
                    q_buf[col_j + static_cast<size_t>(k)] = 0.0;
                }
            }
        }
    }
    __syncthreads();

    // Lane 0: build sym_buf = R * R^T, initialize evec_buf = I, run cyclic Jacobi, sort descending.
    if (active_cta && tid == 0) {
#pragma unroll 1
        for (int i = 0; i < q_dim; ++i) {
#pragma unroll 1
            for (int j = 0; j < q_dim; ++j) {
                double s = 0.0;
#pragma unroll 1
                for (int t = 0; t < q_dim; ++t) {
                    s += r_buf[i * q_dim + t] * r_buf[j * q_dim + t];
                }
                sym_buf[i * q_dim + j] = s;
                evec_buf[i * q_dim + j] = (i == j) ? 1.0 : 0.0;
            }
        }
#pragma unroll 1
        for (int sw = 0; sw < 16; ++sw) {
#pragma unroll 1
            for (int p = 0; p < q_dim; ++p) {
#pragma unroll 1
                for (int q = p + 1; q < q_dim; ++q) {
                    svd_jacobi_rotate(sym_buf, evec_buf, q_dim, p, q);
                }
            }
        }
#pragma unroll 1
        for (int i = 0; i < q_dim; ++i) {
            int best = i;
            double best_ev = sym_buf[i * q_dim + i];
            for (int j = i + 1; j < q_dim; ++j) {
                const double ev = sym_buf[j * q_dim + j];
                if (ev > best_ev) {
                    best_ev = ev;
                    best = j;
                }
            }
            if (best != i) {
                const double tmp_ev = sym_buf[i * q_dim + i];
                sym_buf[i * q_dim + i] = sym_buf[best * q_dim + best];
                sym_buf[best * q_dim + best] = tmp_ev;
                for (int t = 0; t < q_dim; ++t) {
                    const double tmp_e = evec_buf[t * q_dim + i];
                    evec_buf[t * q_dim + i] = evec_buf[t * q_dim + best];
                    evec_buf[t * q_dim + best] = tmp_e;
                }
            }
        }
    }
    __syncthreads();

    // V[r, k] = sum_t Q[t, k] * E[t, r] (column-major [rank, k_cols] -> 1.0x coalesced everywhere).
    if (active_w) {
        for (int r = 0; r < rank; ++r) {
            const size_t v_col = static_cast<size_t>(r) * static_cast<size_t>(k_cols);
            for (int k = lane; k < k_cols; k += 32) {
                double s = 0.0;
                for (int t = 0; t < q_dim; ++t) {
                    s += q_buf[static_cast<size_t>(t) * static_cast<size_t>(k_cols) + static_cast<size_t>(k)] *
                         evec_buf[t * q_dim + r];
                }
                v_out[v_col + static_cast<size_t>(k)] = s;
            }
        }
    }
}
// @section:end svd_finalize_v

// @section:begin svd_subtract_slab
template <int kThreads>
__device__ __forceinline__ void svd_compute_u_slab_impl(
    const float* __restrict__ w_slab,
    const double* __restrict__ v_mat,
    double* __restrict__ u_slab,
    int slab_rows,
    int k_cols,
    int rank
) {
    // Pass 2a: compute U_s = W_s * V [slab_rows, rank] in FP64.
    const int j = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= slab_rows || j >= rank) {
        return;
    }
    const size_t w_base = static_cast<size_t>(r) * static_cast<size_t>(k_cols);
    double acc = 0.0;
    for (int k = 0; k < k_cols; ++k) {
        acc += static_cast<double>(w_slab[w_base + static_cast<size_t>(k)]) *
               v_mat[static_cast<size_t>(j) * static_cast<size_t>(k_cols) + static_cast<size_t>(k)];
    }
    u_slab[static_cast<size_t>(r) * static_cast<size_t>(rank) + static_cast<size_t>(j)] = acc;
}

template <int kThreads>
__device__ __forceinline__ void svd_subtract_res_slab_impl(
    const float* __restrict__ w_slab,
    const double* __restrict__ u_slab,
    const double* __restrict__ v_mat,
    float* __restrict__ w_res_slab,
    int slab_rows,
    int k_cols,
    int rank
) {
    // Pass 2b: write exact residual W_res_s = W_s - U_s * V^T [slab_rows, k_cols].
    const int k = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= slab_rows || k >= k_cols) {
        return;
    }
    const size_t u_base = static_cast<size_t>(r) * static_cast<size_t>(rank);
    double approx = 0.0;
    for (int j = 0; j < rank; ++j) {
        approx += u_slab[u_base + static_cast<size_t>(j)] *
                  v_mat[static_cast<size_t>(j) * static_cast<size_t>(k_cols) + static_cast<size_t>(k)];
    }
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(k_cols) + static_cast<size_t>(k);
    w_res_slab[idx] = static_cast<float>(static_cast<double>(w_slab[idx]) - approx);
}
// @section:end svd_subtract_slab

// @section:begin keeper_saliency
template <int kThreads>
__device__ __forceinline__ void keeper_saliency_slab_impl(
    const float* __restrict__ w_slab,
    double* __restrict__ col_norm2,
    int slab_rows,
    int k_cols
) {
    // Accumulate column squared norms sum_i W[i, j]^2 in FP64 across slabs (1-slab == multi-slab).
    const int j = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    if (j >= k_cols) {
        return;
    }
    double acc = 0.0;
    for (int r = 0; r < slab_rows; ++r) {
        const double w = static_cast<double>(w_slab[static_cast<size_t>(r) * static_cast<size_t>(k_cols) + static_cast<size_t>(j)]);
        acc += w * w;
    }
    atomicAdd(&col_norm2[static_cast<size_t>(j)], acc);
}

__device__ __forceinline__ void keeper_select_topk_impl(
    const double* __restrict__ col_norm2,
    const float* __restrict__ diag_inv,
    double* __restrict__ out_scores,
    uint8_t* __restrict__ out_selected_mask,
    int32_t* __restrict__ out_keeper_idx,
    int k_cols,
    int keeper_cols
) {
    // Deterministic single-thread selector: S_j = col_norm2[j] / max(diag_inv[j], 1e-12), lowest-index tie-break, sorted ascending.
    if (static_cast<int>(blockIdx.x) != 0 || static_cast<int>(threadIdx.x) != 0) {
        return;
    }
    for (int j = 0; j < k_cols; ++j) {
        const double d_inv = static_cast<double>(diag_inv[j]);
        const double denom = (d_inv > 1e-12) ? d_inv : 1e-12;
        out_scores[j] = col_norm2[j] * svd_rcp_f64(denom);
        out_selected_mask[j] = 0u;
    }
    const int eff_k = (keeper_cols < k_cols) ? keeper_cols : k_cols;
    for (int s = 0; s < eff_k; ++s) {
        int best_j = -1;
        double best_sc = -1.0;
        for (int j = 0; j < k_cols; ++j) {
            if (out_selected_mask[j] != 0u) {
                continue;
            }
            const double sc = out_scores[j];
            if (best_j < 0 || sc > best_sc) {
                best_sc = sc;
                best_j = j;
            }
        }
        out_selected_mask[best_j] = 1u;
        out_keeper_idx[s] = best_j;
    }
    // Sort selected indices ascending via insertion sort for deterministic contiguous packing.
    for (int i = 1; i < eff_k; ++i) {
        const int32_t key = out_keeper_idx[i];
        int p = i - 1;
        while (p >= 0 && out_keeper_idx[p] > key) {
            out_keeper_idx[p + 1] = out_keeper_idx[p];
            --p;
        }
        out_keeper_idx[p + 1] = key;
    }
}

template <int kThreads>
__device__ __forceinline__ void keeper_extract_slab_impl(
    const float* __restrict__ w_slab,
    const int32_t* __restrict__ keeper_idx,
    const uint8_t* __restrict__ selected_mask,
    float* __restrict__ keeper_w_slab,
    float* __restrict__ w_res_slab,
    int slab_rows,
    int k_cols,
    int keeper_cols,
    int zero_in_res
) {
    // Pack keeper columns [slab_rows, keeper_cols] and optionally copy W_slab -> W_res_slab with keeper cols zeroed.
    const int tid = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= slab_rows) {
        return;
    }
    const size_t w_base = static_cast<size_t>(r) * static_cast<size_t>(k_cols);
    const size_t k_base = static_cast<size_t>(r) * static_cast<size_t>(keeper_cols);
    if (tid < keeper_cols) {
        keeper_w_slab[k_base + static_cast<size_t>(tid)] = w_slab[w_base + static_cast<size_t>(keeper_idx[tid])];
    }
    if (w_res_slab != nullptr && tid < k_cols) {
        const bool is_keeper = (zero_in_res != 0) && (selected_mask[tid] != 0u);
        w_res_slab[w_base + static_cast<size_t>(tid)] = is_keeper ? 0.0f : w_slab[w_base + static_cast<size_t>(tid)];
    }
}
// @section:end keeper_saliency

}  // namespace gpu_triage_cg
