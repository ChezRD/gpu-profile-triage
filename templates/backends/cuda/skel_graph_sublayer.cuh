#pragma once
// L2 device-autonomy & sublayer megakernel skeletons:
//   - cuda_graph_while   : DEVICE_LOOP_PRIMITIVE (CUDA 12.4+ Conditional WHILE mapped-ring step + control; 0 H2D, 0 per-step D2H;
//                          note: CUDA 13.5 initcheck --initcheck-address-space all exhibits a known driver/tool flake under cudaGraphCondTypeWhile)
//   - gate_up_act_i8out  : Fused FFN gate+up dp4a -> SiLU/SqReLU/GELU -> packed int8x4 + UE8M7 (0 global gate/up buf)
//   - down_resadd_norm   : Fused FFN down dp4a + residual add + RMSNorm + INT8 re-quant (1 global weight pass)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin l2_cuda_graph_while
struct L2CondLoopState {
    int32_t step;
    int32_t max_steps;
    int32_t stop_flag;
    int32_t active_m;
    uint32_t seed;
};

__device__ __forceinline__ void l2_while_step_impl(
    L2CondLoopState* __restrict__ st,
    uint32_t* __restrict__ d_ring_out,
    const int32_t* __restrict__ d_m_ptr,
    int ring_cap
) {
    // DEVICE_LOOP_PRIMITIVE (mapped-ring step, not a full Transformer sublayer megakernel): 0 H2D, 0 per-step D2H, dynamic active_m via *d_m_ptr.
    // Publishes payload via system-scope release fence before incrementing step so host polling sees ordered data.
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int32_t stop_v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(stop_v) : "l"(&st->stop_flag) : "memory");
    const int32_t cur = st->step;
    if (stop_v != 0 || cur >= st->max_steps) {
        return;
    }
    const int32_t eff_m = d_m_ptr ? *d_m_ptr : st->active_m;
    const int slot = cur & (ring_cap - 1);
    const uint32_t payload = st->seed ^ (static_cast<uint32_t>(cur) * 0x9E3779B9u) ^ static_cast<uint32_t>(eff_m);
    d_ring_out[slot] = payload;
    __threadfence_system();
    const int32_t next_step = cur + 1;
    asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(&st->step), "r"(next_step) : "memory");
}

__device__ __forceinline__ void l2_while_ctrl_impl(
    const L2CondLoopState* __restrict__ st,
    cudaGraphConditionalHandle handle
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int32_t stop_v = 0;
    int32_t step_v = 0;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(stop_v) : "l"(&st->stop_flag) : "memory");
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];\n" : "=r"(step_v) : "l"(&st->step) : "memory");
    const unsigned int cont = (stop_v == 0 && step_v < st->max_steps) ? 1u : 0u;
    cudaGraphSetConditional(handle, cont);
}
// @section:end l2_cuda_graph_while

// @section:begin l2_pack4_warp
// Warp-shuffle pack of 4 adjacent lane int8 values [-127..127] into 1 uint32_t (0 SMEM, 0 LDS.U8, 0 F2I).
__device__ __forceinline__ uint32_t l2_quant_pack4_lanes(float v, float inv_sc, int lane) {
    const int32_t q = __float_as_int(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    const uint32_t q0 = static_cast<uint32_t>(q & 0xFF);
    const uint32_t q1 = static_cast<uint32_t>(__shfl_down_sync(0xFFFFFFFFu, q, 1) & 0xFF);
    const uint32_t q2 = static_cast<uint32_t>(__shfl_down_sync(0xFFFFFFFFu, q, 2) & 0xFF);
    const uint32_t q3 = static_cast<uint32_t>(__shfl_down_sync(0xFFFFFFFFu, q, 3) & 0xFF);
    (void)lane;
    return q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
}

// Store packed int8x4 word when full, or write exact tail bytes without dropping n_dim % 4 != 0.
__device__ __forceinline__ void l2_store_pack4_safe(
    uint32_t* out_q, uint32_t pk, float v, float inv_sc, int lane, int col, int n_dim
) {
    if ((lane & 3) == 0 && col + 3 < n_dim) {
        out_q[col >> 2] = pk;
    } else if (col < n_dim && ((col & ~3) + 3) >= n_dim) {
        const int32_t q = __float_as_int(fminf(fmaxf(v * inv_sc, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
        reinterpret_cast<int8_t*>(out_q)[col] = static_cast<int8_t>(q);
    }
}
// @section:end l2_pack4_warp

// @section:begin l2_gate_up_act_i8out
template <typename Policy>
__device__ __forceinline__ void l2_gate_up_act_i8out_impl(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ w_gate_q,
    const float* __restrict__ w_gate_scale,
    const uint32_t* __restrict__ w_up_q,
    const float* __restrict__ w_up_scale,
    uint32_t* __restrict__ out_q,
    uint16_t* __restrict__ out_scales,
    int m_dim,
    int n_dim,
    int k_dim,
    int act_mode
) {
    // 1 CTA computes 4 rows x 128 output channels (exact 1 UE8M7 group per row), reusing w_gate/w_up 4x in registers.
    // Zero global intermediate for gate or up; act_mode: 0=silu, 1=sqrelu, 2=gelu.
    constexpr int kThreads = Policy::kThreads;
    constexpr int kWarps = kThreads / 32;
    constexpr int kRowTile = 4;
    static_assert(kThreads == 128, "gate_up_act_i8out requires 128 threads/CTA (1 UE8M7 group)");
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int grp = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int col = grp * 128 + tid;
    if (row0 >= m_dim) {
        return;
    }
    const int k_words = k_dim >> 2;
    __shared__ int32_t s_x[kRowTile][256];
    __shared__ float s_max[kWarps];

    int32_t g_acc[kRowTile] = {0, 0, 0, 0};
    int32_t u_acc[kRowTile] = {0, 0, 0, 0};
    const int n_chunks = (k_words + 255) >> 8;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int kb = ch << 8;
        const int cnt = min(256, k_words - kb);
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            const int rm = row0 + r;
            if (rm < m_dim) {
                const uint32_t* x_row = x_q + static_cast<size_t>(rm) * static_cast<size_t>(k_words) + kb;
                if (tid < cnt) s_x[r][tid] = static_cast<int32_t>(x_row[tid]);
                if (tid + 128 < cnt) s_x[r][tid + 128] = static_cast<int32_t>(x_row[tid + 128]);
            }
        }
        __syncthreads();
        if (col < n_dim) {
            for (int ki = 0; ki < cnt; ++ki) {
                const size_t w_off = static_cast<size_t>(kb + ki) * static_cast<size_t>(n_dim) + static_cast<size_t>(col);
                const int32_t wg = static_cast<int32_t>(w_gate_q[w_off]);
                const int32_t wu = static_cast<int32_t>(w_up_q[w_off]);
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (row0 + r < m_dim) {
                        const int32_t xv = s_x[r][ki];
                        g_acc[r] = dp4a_s8(xv, wg, g_acc[r]);
                        u_acc[r] = dp4a_s8(xv, wu, u_acc[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float sg = (col < n_dim) ? w_gate_scale[col] : 0.0f;
    const float su = (col < n_dim) ? w_up_scale[col] : 0.0f;
    const int n_out_w = (n_dim + 3) >> 2;
    const int n_grps = (n_dim + 127) >> 7;
#pragma unroll
    for (int r = 0; r < kRowTile; ++r) {
        const int row = row0 + r;
        const bool valid_r = (row < m_dim);
        float y = 0.0f;
        if (valid_r && col < n_dim) {
            const float sx = x_scale[row];
            const float gv = static_cast<float>(g_acc[r]) * (sx * sg);
            const float uv = static_cast<float>(u_acc[r]) * (sx * su);
            const float ag = (act_mode == 1) ? fast_sqrelu_f32(gv) : ((act_mode == 2) ? fast_gelu_f32(gv) : fast_silu_f32(gv));
            y = ag * uv;
        }
        const float wmax = warp_max_nonneg_f32(fabsf(y));
        if (lane == 0) {
            s_max[wid] = wmax;
        }
        __syncthreads();
        float gmax = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            gmax = fmaxf(gmax, s_max[w]);
        }
        const uint16_t sc_u16 = f32_to_ue8m7(gmax * (1.0f / 127.0f));
        const float inv_sc = (sc_u16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(sc_u16)) : 0.0f;
        const uint32_t pk = l2_quant_pack4_lanes(y, inv_sc, lane);
        if (valid_r) {
            l2_store_pack4_safe(out_q + static_cast<size_t>(row) * static_cast<size_t>(n_out_w), pk, y, inv_sc, lane, col, n_dim);
            if (tid == 0) {
                out_scales[static_cast<size_t>(row) * static_cast<size_t>(n_grps) + static_cast<size_t>(grp)] = sc_u16;
            }
        }
        __syncthreads();
    }
}
// @section:end l2_gate_up_act_i8out

// @section:begin l2_down_common
constexpr int kL2MaxCachedChunks = 8;

template <int kWarps>
struct L2DnSmem {
    int32_t x[256];
    float sum[kWarps];
    uint32_t max_u[kWarps];
};

struct L2DnState {
    float nw_cache[kL2MaxCachedChunks];
    float sum_sq;
    uint32_t lmax_u;
    bool use_cache;
};

__device__ __forceinline__ L2DnState l2_dn_state_init(int n_chunks) {
    L2DnState st = {};
    st.use_cache = (n_chunks <= kL2MaxCachedChunks);
    return st;
}

__device__ __forceinline__ int l2_load_x_chunk(
    int32_t* s_x, const uint32_t* x_row, int kb, int k_words, int tid
) {
    const int cnt = min(256, k_words - kb);
    if (tid < cnt) s_x[tid] = static_cast<int32_t>(x_row[kb + tid]);
    if (tid + 128 < cnt) s_x[tid + 128] = static_cast<int32_t>(x_row[kb + tid + 128]);
    __syncthreads();
    return cnt;
}

__device__ __forceinline__ void l2_dn_cache_store(float nw_cache[kL2MaxCachedChunks], int nc, float nw) {
#pragma unroll
    for (int c = 0; c < kL2MaxCachedChunks; ++c) {
        if (c == nc) nw_cache[c] = nw;
    }
}

__device__ __forceinline__ float l2_dn_cache_load(const float nw_cache[kL2MaxCachedChunks], int nc) {
    float nv = 0.0f;
#pragma unroll
    for (int c = 0; c < kL2MaxCachedChunks; ++c) {
        if (c == nc) nv = nw_cache[c];
    }
    return nv;
}

__device__ __forceinline__ void l2_dn_accum(
    L2DnState& st, int nc, float rv, float g_val
) {
    const float nw = rv * g_val;
    if (st.use_cache) l2_dn_cache_store(st.nw_cache, nc, nw);
    st.sum_sq = fmaf(rv, rv, st.sum_sq);
    st.lmax_u = absmax_bits_u32(st.lmax_u, nw);
}

template <int kWarps>
__device__ __forceinline__ float l2_dn_finish_norm_quant(
    float* s_sum, uint32_t* s_max, float sum_sq, uint32_t lmax_u,
    float* out_scale, int row, int n_dim, float eps, int tid, int wid, int lane
) {
    const EpiSumMax sm = epi_cta_sum_absmax_f32<kWarps>(s_sum, s_max, sum_sq, lmax_u, wid, lane);
    const float inv_rms = rsqrtf(sm.sum * fast_rcp_f32(static_cast<float>(n_dim)) + eps);
    const float absmax = sm.absmax * inv_rms;
    const float inv_sc = (absmax > 1e-30f) ? (127.0f * fast_rcp_f32(absmax)) : 0.0f;
    if (tid == 0) {
        out_scale[row] = absmax * (1.0f / 127.0f);
    }
    return inv_rms * inv_sc;
}
// @section:end l2_down_common

// @section:begin l2_down_resadd_norm
template <typename Policy>
__device__ __forceinline__ void l2_down_resadd_norm_impl(
    const uint32_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ w_down_q,
    const float* __restrict__ w_down_scale,
    // FP32_BOUNDARY(reason=residual_fp32, proof=Fused L2 down+resadd+RMSNorm residual stream [M, N]; 4*M*N bytes)
    float* __restrict__ res_io,
    const float* __restrict__ gamma,
    uint32_t* __restrict__ out_q,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ out_scale,
    int m_dim,
    int n_dim,
    int k_dim,
    float eps
) {
    // 1 CTA per row: fused down dp4a + in-place resadd + RMSNorm + symmetric INT8 re-quant (registers cache N <= 1024).
    constexpr int kThreads = Policy::kThreads;
    constexpr int kWarps = kThreads / 32;
    static_assert(kThreads == 128, "down_resadd_norm requires 128 threads/CTA");
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, row = static_cast<int>(blockIdx.x);
    if (row >= m_dim) return;
    const int k_words = k_dim >> 2, n_chunks = (n_dim + 127) >> 7, k_chunks = (k_words + 255) >> 8;
    const uint32_t* x_row = x_q + static_cast<size_t>(row) * static_cast<size_t>(k_words);
    float* res_row = res_io + static_cast<size_t>(row) * static_cast<size_t>(n_dim);
    const float sx = x_scale[row];
    __shared__ L2DnSmem<kWarps> sm;
    L2DnState st = l2_dn_state_init(n_chunks);
    for (int nc = 0; nc < n_chunks; ++nc) {
        const int col = nc * 128 + tid;
        int32_t acc = 0;
        for (int ch = 0; ch < k_chunks; ++ch) {
            const int kb = ch << 8;
            const int cnt = l2_load_x_chunk(sm.x, x_row, kb, k_words, tid);
            if (col < n_dim) {
                for (int ki = 0; ki < cnt; ++ki) {
                    const size_t w_off = static_cast<size_t>(kb + ki) * static_cast<size_t>(n_dim) + static_cast<size_t>(col);
                    acc = dp4a_s8(sm.x[ki], static_cast<int32_t>(w_down_q[w_off]), acc);
                }
            }
            __syncthreads();
        }
        if (col < n_dim) {
            const float rv = fmaf(static_cast<float>(acc), sx * w_down_scale[col], res_row[col]);
            res_row[col] = rv;
            l2_dn_accum(st, nc, rv, gamma[col]);
        }
    }
    const float q_mul = l2_dn_finish_norm_quant<kWarps>(sm.sum, sm.max_u, st.sum_sq, st.lmax_u, out_scale, row, n_dim, eps, tid, wid, lane);
    uint32_t* y_row = out_q + static_cast<size_t>(row) * static_cast<size_t>((n_dim + 3) >> 2);
    for (int nc = 0; nc < n_chunks; ++nc) {
        const int col = nc * 128 + tid;
        const float nv = (col < n_dim) ? (st.use_cache ? l2_dn_cache_load(st.nw_cache, nc) : (res_row[col] * gamma[col])) : 0.0f;
        l2_store_pack4_safe(y_row, l2_quant_pack4_lanes(nv, q_mul, lane), nv, q_mul, lane, col, n_dim);
    }
}
// @section:end l2_down_resadd_norm

// @section:begin l2_down_resadd_norm_i8
template <typename Policy>
__device__ __forceinline__ void l2_down_resadd_norm_i8_impl(
    const uint32_t* __restrict__ x_q,
    const uint16_t* __restrict__ x_scales,
    const uint32_t* __restrict__ w_down_q,
    const float* __restrict__ w_down_scale,
    uint32_t* __restrict__ res_q_io,
    uint16_t* __restrict__ res_scales_io,
    const float* __restrict__ gamma,
    uint32_t* __restrict__ out_q,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-row quantization scale vector [M] paired with packed int8x4 output; 4*M bytes)
    float* __restrict__ out_scale,
    int m_dim,
    int n_dim,
    int k_dim,
    float eps
) {
    // Zero-FP32-residual L2 down dp4a (per-128-K UE8M7 x_scales) + in-place i8_ue8m7 resadd + RMSNorm + INT8 re-quant.
    constexpr int kThreads = Policy::kThreads;
    constexpr int kWarps = kThreads / 32;
    static_assert(kThreads == 128, "down_resadd_norm_i8 requires 128 threads/CTA");
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5, row = static_cast<int>(blockIdx.x);
    if (row >= m_dim) return;
    const int k_words = k_dim >> 2, k_grps = (k_dim + 127) >> 7, n_chunks = (n_dim + 127) >> 7;
    const int n_words = (n_dim + 3) >> 2, k_chunks = (k_words + 255) >> 8;
    const uint32_t* x_row = x_q + static_cast<size_t>(row) * static_cast<size_t>(k_words);
    const uint16_t* x_sc_row = x_scales + static_cast<size_t>(row) * static_cast<size_t>(k_grps);
    uint32_t* res_q_row = res_q_io + static_cast<size_t>(row) * static_cast<size_t>(n_words);
    uint16_t* res_sc_row = res_scales_io + static_cast<size_t>(row) * static_cast<size_t>(n_chunks);
    __shared__ L2DnSmem<kWarps> sm;
    L2DnState st = l2_dn_state_init(n_chunks);
    for (int nc = 0; nc < n_chunks; ++nc) {
        const int col = nc * 128 + tid;
        float acc_f = 0.0f;
        for (int ch = 0; ch < k_chunks; ++ch) {
            const int kb = ch << 8;
            const int cnt = l2_load_x_chunk(sm.x, x_row, kb, k_words, tid);
            if (col < n_dim) {
                int32_t g_acc = 0;
                for (int ki = 0; ki < cnt; ++ki) {
                    const size_t w_off = static_cast<size_t>(kb + ki) * static_cast<size_t>(n_dim) + static_cast<size_t>(col);
                    g_acc = dp4a_s8(sm.x[ki], static_cast<int32_t>(w_down_q[w_off]), g_acc);
                    if ((ki & 31) == 31 || ki + 1 == cnt) {
                        acc_f = fmaf(static_cast<float>(g_acc), ue8m7_to_f32(x_sc_row[(kb + ki) >> 5]), acc_f);
                        g_acc = 0;
                    }
                }
            }
            __syncthreads();
        }
        const float old_res_sc = ue8m7_to_f32(res_sc_row[nc]);
        float rv = 0.0f;
        if (col < n_dim) {
            const int32_t r_q = static_cast<int32_t>(static_cast<int8_t>((res_q_row[col >> 2] >> ((col & 3) * 8)) & 0xFFu));
            rv = fmaf(acc_f, w_down_scale[col], static_cast<float>(r_q) * old_res_sc);
            l2_dn_accum(st, nc, rv, gamma[col]);
        }
        const uint32_t r_wmax_u = warp_reduce_absmax_nan_u32(absmax_bits_u32(0u, rv));
        if (lane == 0) sm.max_u[wid] = r_wmax_u;
        __syncthreads();
        uint32_t r_gmax_u = 0u;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) r_gmax_u = (sm.max_u[w] > r_gmax_u) ? sm.max_u[w] : r_gmax_u;
        const uint16_t rsc_u16 = f32_to_ue8m7(__uint_as_float(r_gmax_u) * (1.0f / 127.0f));
        const float inv_rsc = (rsc_u16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(rsc_u16)) : 0.0f;
        l2_store_pack4_safe(res_q_row, l2_quant_pack4_lanes(rv, inv_rsc, lane), rv, inv_rsc, lane, col, n_dim);
        if (tid == 0) res_sc_row[nc] = rsc_u16;
        __syncthreads();
    }
    const float q_mul = l2_dn_finish_norm_quant<kWarps>(sm.sum, sm.max_u, st.sum_sq, st.lmax_u, out_scale, row, n_dim, eps, tid, wid, lane);
    uint32_t* y_row = out_q + static_cast<size_t>(row) * static_cast<size_t>(n_words);
    for (int nc = 0; nc < n_chunks; ++nc) {
        const int col = nc * 128 + tid;
        const float res_sc = st.use_cache ? 0.0f : ue8m7_to_f32(res_sc_row[nc]);
        float nv = 0.0f;
        if (col < n_dim) {
            if (st.use_cache) {
                nv = l2_dn_cache_load(st.nw_cache, nc);
            } else {
                const int32_t r_q = static_cast<int32_t>(static_cast<int8_t>((res_q_row[col >> 2] >> ((col & 3) * 8)) & 0xFFu));
                nv = static_cast<float>(r_q) * res_sc * gamma[col];
            }
        }
        l2_store_pack4_safe(y_row, l2_quant_pack4_lanes(nv, q_mul, lane), nv, q_mul, lane, col, n_dim);
    }
}
// @section:end l2_down_resadd_norm_i8

}  // namespace gpu_triage_cg
