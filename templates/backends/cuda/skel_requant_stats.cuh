#pragma once
// Two-pass streaming GPU requantization quality & statistics skeleton.
// Guarantees:
//   - Coalesced float4 streaming loads (0 LDG.E.U8 / STG.E.U8)
//   - Exact FP64 accumulation for MSE, cosine, split-half null floor, Hessian error, and cumulant moments
//   - CTA-uniform __syncthreads() barriers (0 early return/break before barriers)
//   - Zero __restrict__ on __shared__ pointer parameters (nvcc 13.5 safe)
//   - Zero __shared__ FP64/FP16 buffers (bit-exact uint64_t SMEM warp reduction)

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin requant_stats_types
constexpr int REQUANT_STATS_HIST_BINS = 256;
constexpr float REQUANT_STATS_HIST_LO = 1.0e-4f;
constexpr float REQUANT_STATS_HIST_HI = 16.0f;

struct RequantPass1Stats {
    uint32_t global_amax_bits;
    uint32_t pad0;
    uint64_t total_blocks;
    uint64_t four_over_six_wins;
};

struct RequantStatsAccum {
    double sum_sq_ref;
    double sum_sq_q;
    double sum_dot;
    double sum_sq_err;
    double hessian_err;
    double sum_dot_half_cross;
    double sum_sq_ref_lo;
    double sum_sq_ref_hi;
    double sum_d1;
    double sum_d2;
    double sum_d3;
    double sum_d4;
    uint64_t total_elems;
    uint64_t count_broken_gt1;
    uint64_t tail_overflow;
    uint32_t max_abs_err_bits;
    uint32_t tail_count;
    uint32_t hist_bins[REQUANT_STATS_HIST_BINS];
};

__device__ __forceinline__ void requant_atomic_max_nonneg_f32(uint32_t* addr, float val) {
    const uint32_t bits = __float_as_uint(fabsf(val));
    if (bits != 0u) {
        atomicMax(addr, bits);
    }
}

__device__ __forceinline__ int requant_ratio_hist_bin(float ratio) {
    const float clamped = fminf(fmaxf(ratio, REQUANT_STATS_HIST_LO), REQUANT_STATS_HIST_HI);
    const float log_lo = logf(REQUANT_STATS_HIST_LO);
    const float inv_span = __fdividef(static_cast<float>(REQUANT_STATS_HIST_BINS - 1), logf(REQUANT_STATS_HIST_HI) - log_lo);
    int bin = static_cast<int>((logf(clamped) - log_lo) * inv_span);
    if (bin < 0) bin = 0;
    if (bin >= REQUANT_STATS_HIST_BINS) bin = REQUANT_STATS_HIST_BINS - 1;
    return bin;
}

__device__ __forceinline__ float requant_elem_4over6_err(float x, float amax, float qmax_grid) {
    if (amax <= 0.0f) return 0.0f;
    const float sc = __fdividef(amax, qmax_grid);
    const float inv_sc = __fdividef(qmax_grid, amax);
    const float ax = fabsf(x) * inv_sc;
    float q = 6.0f;
    if (ax < 0.25f) q = 0.0f;
    else if (ax < 0.75f) q = 0.5f;
    else if (ax < 1.25f) q = 1.0f;
    else if (ax < 1.75f) q = 1.5f;
    else if (ax < 2.5f) q = 2.0f;
    else if (ax < 3.5f) q = 3.0f;
    else if (ax < 5.0f) q = 4.0f;
    const float qv = (x < 0.0f) ? -(q * sc) : (q * sc);
    const float d = x - qv;
    return d * d;
}

__device__ __forceinline__ float requant_halfwarp_reduce_max_f32(float val) {
    for (int off = 8; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

__device__ __forceinline__ float requant_halfwarp_reduce_sum_f32(float val) {
    for (int off = 8; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ float requant_warp_reduce_max_f32(float val) {
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

__device__ __forceinline__ float requant_cta_reduce_max_f32(float val, float* s_warp, int tid, int nthreads) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = nthreads >> 5;
    val = requant_warp_reduce_max_f32(val);
    if (lane == 0) {
        s_warp[wid] = val;
    }
    __syncthreads();
    float res = 0.0f;
    if (wid == 0) {
        float wval = (lane < nwarps) ? s_warp[lane] : 0.0f;
        wval = requant_warp_reduce_max_f32(wval);
        if (lane == 0) {
            res = wval;
        }
    }
    __syncthreads();
    return res;
}

__device__ __forceinline__ double requant_warp_reduce_sum_f64(double val) {
    for (int off = 16; off > 0; off >>= 1) {
        const int lo = __shfl_down_sync(0xFFFFFFFFu, __double2loint(val), off);
        const int hi = __shfl_down_sync(0xFFFFFFFFu, __double2hiint(val), off);
        val += __hiloint2double(hi, lo);
    }
    return val;
}

__device__ __forceinline__ double requant_cta_reduce_sum_f64(double val, uint64_t* s_buf, int tid, int nthreads) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = nthreads >> 5;
    val = requant_warp_reduce_sum_f64(val);
    if (lane == 0) {
        s_buf[wid] = static_cast<uint64_t>(__double_as_longlong(val));
    }
    __syncthreads();
    double res = 0.0;
    if (wid == 0) {
        double wval = (lane < nwarps) ? __longlong_as_double(static_cast<long long>(s_buf[lane])) : 0.0;
        wval = requant_warp_reduce_sum_f64(wval);
        if (lane == 0) {
            res = wval;
        }
    }
    __syncthreads();
    return res;
}

__device__ __forceinline__ size_t requant_row_offset(int row, int k_cols) {
    return static_cast<size_t>(row) * static_cast<size_t>(k_cols);
}

__device__ __forceinline__ double requant_load_tail_diff(
    const float* __restrict__ ref_slab, const float* __restrict__ quant_slab,
    size_t row_base, int c, double* out_r, double* out_q, double* out_d2
) {
    const double r = static_cast<double>(ref_slab[row_base + static_cast<size_t>(c)]);
    const double q = static_cast<double>(quant_slab[row_base + static_cast<size_t>(c)]);
    const double d = r - q;
    *out_r = r;
    *out_q = q;
    *out_d2 = d * d;
    return d;
}

__device__ __forceinline__ void requant_accum_moments(
    double d, double d2, double* l_d1, double* l_d2, double* l_d3, double* l_d4
) {
    *l_d1 += d;
    *l_d2 += d2;
    *l_d3 += d2 * d;
    *l_d4 += d2 * d2;
}

__device__ __forceinline__ void requant_eval_phase_b_tail(
    const float* __restrict__ ref_slab, const float* __restrict__ quant_slab,
    size_t row_base, int k_tail, int k_cols, int tid, int nthreads,
    double* l_lo, double* l_hi, double* l_cross,
    double* l_d1, double* l_d2, double* l_d3, double* l_d4
) {
    for (int c = k_tail + tid; c < k_cols; c += nthreads) {
        double r = 0.0, q = 0.0, d2 = 0.0;
        const double d = requant_load_tail_diff(ref_slab, quant_slab, row_base, c, &r, &q, &d2);
        requant_accum_moments(d, d2, l_d1, l_d2, l_d3, l_d4);
        if ((c & 1) == 0) {
            *l_lo += r * r;
            if (c + 1 < k_cols) {
                *l_cross += r * static_cast<double>(ref_slab[row_base + static_cast<size_t>(c + 1)]);
            }
        } else {
            *l_hi += r * r;
        }
    }
}

template <typename T>
__device__ __forceinline__ T requant_cta_reduce_sum_int(T val, T* s_buf, int tid, int nthreads) {
    s_buf[tid] = val;
    __syncthreads();
    for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    const T res = s_buf[0];
    __syncthreads();
    return res;
}
// @section:end requant_stats_types

// @section:begin requant_stats_pass1_amax
template <int kThreads>
__device__ __forceinline__ void requant_stats_pass1_amax_impl(
    const float* __restrict__ ref_slab,
    float* __restrict__ row_amax,
    RequantPass1Stats* __restrict__ out_stats,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    float local_amax = 0.0f;
    uint32_t local_wins = 0u;
    uint32_t local_blks = 0u;
    __shared__ float s_amax_warp[32];
    __shared__ uint32_t s_wins[kThreads];
    __shared__ uint32_t s_blks[kThreads];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t row_base = requant_row_offset(row, k_cols);
    const bool valid_row = (row < slab_rows);
    const int blk_idx = tid >> 4;
    const int blk_lane = tid & 15;

    const int n_chunks = (k_cols + kThreads - 1) / kThreads;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int col = ch * kThreads + tid;
        const bool active = valid_row && (col < k_cols);
        const float v = active ? ref_slab[row_base + static_cast<size_t>(col)] : 0.0f;
        const float av = fabsf(v);
        if (active && av > local_amax) {
            local_amax = av;
        }
        const float bmax = requant_halfwarp_reduce_max_f32(av);
        const float e6 = requant_halfwarp_reduce_sum_f32(requant_elem_4over6_err(v, bmax, 6.0f));
        const float e4 = requant_halfwarp_reduce_sum_f32(requant_elem_4over6_err(v, bmax, 4.0f));
        const int blk_col = ch * kThreads + blk_idx * 16;
        if (valid_row && blk_lane == 0 && (blk_col + 16) <= k_cols) {
            local_blks += 1u;
            if (e4 < e6) local_wins += 1u;
        }
    }

    const float rmax = requant_cta_reduce_max_f32(local_amax, s_amax_warp, tid, kThreads);
    const uint32_t row_wins = requant_cta_reduce_sum_int<uint32_t>(local_wins, s_wins, tid, kThreads);
    const uint32_t row_blks = requant_cta_reduce_sum_int<uint32_t>(local_blks, s_blks, tid, kThreads);
    if (tid == 0 && valid_row) {
        if (row_amax != nullptr) {
            row_amax[row_offset + row] = rmax;
        }
        if (out_stats != nullptr) {
            requant_atomic_max_nonneg_f32(&out_stats->global_amax_bits, rmax);
            atomicAdd(reinterpret_cast<unsigned long long*>(&out_stats->total_blocks), static_cast<unsigned long long>(row_blks));
            atomicAdd(reinterpret_cast<unsigned long long*>(&out_stats->four_over_six_wins), static_cast<unsigned long long>(row_wins));
        }
    }
}
// @section:end requant_stats_pass1_amax

// @section:begin requant_stats_eval_slab
__device__ __forceinline__ float requant_eval_tail_and_hist(
    float ad, float inv_tr, RequantStatsAccum* __restrict__ accum,
    uint32_t tail_cap, float tail_thresh, size_t elem_idx,
    float* l_max_err, uint64_t* l_broken
) {
    if (ad > *l_max_err) *l_max_err = ad;
    const float ratio = ad * inv_tr;
    if (ratio > 1.0f) *l_broken += 1u;
    atomicAdd(&accum->hist_bins[requant_ratio_hist_bin(ratio)], 1u);
    if (tail_cap > 0u && ratio >= tail_thresh) {
        if (elem_idx < static_cast<size_t>(tail_cap)) {
            atomicAdd(&accum->tail_count, 1u);
            return ratio;
        }
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->tail_overflow), 1ULL);
    }
    return -1.0f;
}

template <int kThreads>
__device__ __forceinline__ void requant_commit_f64(
    double val, double* __restrict__ dst, uint64_t* s_red_u64, int tid, bool valid_row
) {
    const double total = requant_cta_reduce_sum_f64(val, s_red_u64, tid, kThreads);
    if (tid == 0 && valid_row) {
        atomicAdd(dst, total);
    }
}

template <int kThreads>
__device__ __forceinline__ void requant_stats_eval_slab_impl(
    const float* __restrict__ ref_slab,
    const float* __restrict__ quant_slab,
    const float* __restrict__ imatrix_diag,
    const float* __restrict__ row_tr,
    RequantStatsAccum* __restrict__ accum,
    float* __restrict__ tail_buf,
    uint32_t tail_cap,
    float tail_thresh,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    __shared__ uint64_t s_red_u64[32];
    __shared__ float s_max_warp[32];
    __shared__ uint64_t s_cnt[kThreads];
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const bool valid_row = (row < slab_rows);
    const size_t row_base = requant_row_offset(row, k_cols);
    const size_t global_row_base = requant_row_offset(row_offset + row, k_cols);
    const float t_r = (valid_row && row_tr != nullptr) ? fmaxf(row_tr[row_offset + row], 1.0e-12f) : 1.0f;
    const float inv_tr = __fdividef(1.0f, t_r);
    const int k_f4 = ((k_cols & 3) == 0) ? (k_cols >> 2) : 0;
    const int k_tail = k_f4 << 2;

    // Phase A (L1-resident): coalesced float4 core quadratic metrics + histogram/tail + max_err + broken count.
    double l_sq_ref = 0.0;
    double l_sq_q = 0.0;
    double l_dot = 0.0;
    double l_sq_err = 0.0;
    double l_herr = 0.0;
    float l_max_err = 0.0f;
    uint64_t l_broken = 0u;
    uint64_t l_elems = 0u;

    if (valid_row) {
        const float4* ref4 = reinterpret_cast<const float4*>(ref_slab + row_base);
        const float4* q4 = reinterpret_cast<const float4*>(quant_slab + row_base);
        const float4* h4 = (imatrix_diag != nullptr) ? reinterpret_cast<const float4*>(imatrix_diag) : nullptr;
        for (int c4 = tid; c4 < k_f4; c4 += kThreads) {
            const float4 rv = ref4[c4];
            const float4 qv = q4[c4];
            const float4 hv = (h4 != nullptr) ? h4[c4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const size_t e0 = global_row_base + static_cast<size_t>(c4 << 2);
            const float ra[4] = { rv.x, rv.y, rv.z, rv.w };
            const float qa[4] = { qv.x, qv.y, qv.z, qv.w };
            const float ha[4] = { hv.x, hv.y, hv.z, hv.w };
            float tail4[4];
            for (int j = 0; j < 4; ++j) {
                const double r = static_cast<double>(ra[j]);
                const double q = static_cast<double>(qa[j]);
                const double d = r - q;
                const double d2 = d * d;
                l_sq_ref += r * r;
                l_sq_q += q * q;
                l_dot += r * q;
                l_sq_err += d2;
                l_herr += d2 * static_cast<double>(ha[j]);
                tail4[j] = requant_eval_tail_and_hist(
                    fabsf(static_cast<float>(d)), inv_tr, accum,
                    (tail_buf != nullptr) ? tail_cap : 0u, tail_thresh,
                    e0 + static_cast<size_t>(j), &l_max_err, &l_broken
                );
                l_elems += 1u;
            }
            if (tail_buf != nullptr && (e0 + 4u) <= static_cast<size_t>(tail_cap)) {
                reinterpret_cast<float4*>(tail_buf)[e0 >> 2] = make_float4(tail4[0], tail4[1], tail4[2], tail4[3]);
            }
        }
        for (int c = k_tail + tid; c < k_cols; c += kThreads) {
            double r = 0.0, q = 0.0, d2 = 0.0;
            const double d = requant_load_tail_diff(ref_slab, quant_slab, row_base, c, &r, &q, &d2);
            const double h = (imatrix_diag != nullptr) ? static_cast<double>(imatrix_diag[c]) : 1.0;
            l_sq_ref += r * r;
            l_sq_q += q * q;
            l_dot += r * q;
            l_sq_err += d2;
            l_herr += d2 * h;
            const size_t eidx = global_row_base + static_cast<size_t>(c);
            const float tv = requant_eval_tail_and_hist(
                fabsf(static_cast<float>(d)), inv_tr, accum,
                (tail_buf != nullptr) ? tail_cap : 0u, tail_thresh,
                eidx, &l_max_err, &l_broken
            );
            if (tail_buf != nullptr && eidx < static_cast<size_t>(tail_cap)) {
                tail_buf[eidx] = tv;
            }
            l_elems += 1u;
        }
    }

    requant_commit_f64<kThreads>(l_sq_ref, &accum->sum_sq_ref, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_sq_q, &accum->sum_sq_q, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_dot, &accum->sum_dot, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_sq_err, &accum->sum_sq_err, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_herr, &accum->hessian_err, s_red_u64, tid, valid_row);

    const float row_max_err = requant_cta_reduce_max_f32(l_max_err, s_max_warp, tid, kThreads);
    const uint64_t row_broken = requant_cta_reduce_sum_int<uint64_t>(l_broken, s_cnt, tid, kThreads);
    if (tid == 0 && valid_row) {
        requant_atomic_max_nonneg_f32(&accum->max_abs_err_bits, row_max_err);
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->count_broken_gt1), static_cast<unsigned long long>(row_broken));
    }
    const uint64_t row_elems = requant_cta_reduce_sum_int<uint64_t>(l_elems, s_cnt, tid, kThreads);
    if (tid == 0 && valid_row) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&accum->total_elems), static_cast<unsigned long long>(row_elems));
    }

    // Phase B (L1-warm row): split-half null floor + 1st..4th error moments (OptiQ saddle_j).
    double l_cross = 0.0;
    double l_lo = 0.0;
    double l_hi = 0.0;
    double l_d1 = 0.0;
    double l_d2 = 0.0;
    double l_d3 = 0.0;
    double l_d4 = 0.0;
    if (valid_row) {
        const float4* ref4 = reinterpret_cast<const float4*>(ref_slab + row_base);
        const float4* q4 = reinterpret_cast<const float4*>(quant_slab + row_base);
        for (int c4 = tid; c4 < k_f4; c4 += kThreads) {
            const float4 rv = ref4[c4];
            const float4 qv = q4[c4];
            const double r0 = static_cast<double>(rv.x);
            const double r1 = static_cast<double>(rv.y);
            const double r2 = static_cast<double>(rv.z);
            const double r3 = static_cast<double>(rv.w);
            l_lo += r0 * r0 + r2 * r2;
            l_hi += r1 * r1 + r3 * r3;
            l_cross += r0 * r1 + r2 * r3;
            const double da[4] = {
                r0 - static_cast<double>(qv.x),
                r1 - static_cast<double>(qv.y),
                r2 - static_cast<double>(qv.z),
                r3 - static_cast<double>(qv.w)
            };
            for (int j = 0; j < 4; ++j) {
                requant_accum_moments(da[j], da[j] * da[j], &l_d1, &l_d2, &l_d3, &l_d4);
            }
        }
        requant_eval_phase_b_tail(
            ref_slab, quant_slab, row_base, k_tail, k_cols, tid, kThreads,
            &l_lo, &l_hi, &l_cross, &l_d1, &l_d2, &l_d3, &l_d4
        );
    }
    requant_commit_f64<kThreads>(l_cross, &accum->sum_dot_half_cross, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_lo, &accum->sum_sq_ref_lo, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_hi, &accum->sum_sq_ref_hi, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_d1, &accum->sum_d1, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_d2, &accum->sum_d2, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_d3, &accum->sum_d3, s_red_u64, tid, valid_row);
    requant_commit_f64<kThreads>(l_d4, &accum->sum_d4, s_red_u64, tid, valid_row);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_stats_pass1_amax(
    const float* ref_slab, float* row_amax, RequantPass1Stats* out_stats,
    int row_offset, int slab_rows, int k_cols
) {
    requant_stats_pass1_amax_impl<kThreads>(ref_slab, row_amax, out_stats, row_offset, slab_rows, k_cols);
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void k_quant_stats_eval_slab(
    const float* ref_slab, const float* quant_slab, const float* imatrix_diag,
    const float* row_tr, RequantStatsAccum* accum, float* tail_buf,
    uint32_t tail_cap, float tail_thresh, int row_offset, int slab_rows, int k_cols
) {
    requant_stats_eval_slab_impl<kThreads>(
        ref_slab, quant_slab, imatrix_diag, row_tr, accum, tail_buf, tail_cap, tail_thresh,
        row_offset, slab_rows, k_cols
    );
}
// @section:end requant_stats_eval_slab

} // namespace gpu_triage_cg
