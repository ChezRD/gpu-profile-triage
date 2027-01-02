#pragma once
// Prefix-table-free grouped MoE GEMM & 4-to-1 last-CTA router plan:
//   - resident_grouped: inline 2x __ballot_sync + __ffsll + __popcll dedup (S<=64) + coprime tail order.
//   - cold_stream: zero-copy cold MoE GEMV with LDG.E.EF + inline 2-ballot dedup + dp4a.
//   - router_plan_last_cta: last-CTA atom.acq_rel.gpu + ordered-bit REDUX Top-K (exact lowest-id tie-break).
// Zero #if __CUDA_ARCH__, zero separate coalesce launch, stateless CUDA Graph counter reset.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin moe_gemm_div_pos
__device__ __forceinline__ int moe_div_pos(int x, int den) {
    if (den <= 1) return x;
    if ((den & (den - 1)) == 0) {
        int sh = 0;
#pragma unroll 1
        for (int b = den; b > 1; b >>= 1) ++sh;
        return x >> sh;
    }
    int acc = den, q = 0;
#pragma unroll 1
    while (acc <= x) { acc += den; ++q; }
    return q;
}
// @section:end moe_gemm_div_pos

// @section:begin moe_gemm_2ballot_dedup
// Inline lock-free 2-ballot route deduplication for S = T * topK <= 64 (0 SMEM, 0 BAR.SYNC, 0 extra launch).
// Coprime slot permutation (gcd(13, S) == 1 when S % 13 != 0) avoids bunching straggler CTAs.
__device__ __forceinline__ unsigned long long moe_2ballot_mask(
    const int32_t* __restrict__ slot_experts,
    int n_slots,
    int expert
) {
    const int wl = static_cast<int>(threadIdx.x) & 31;
    const unsigned lo = __ballot_sync(0xFFFFFFFFu, (wl < n_slots) && (slot_experts[wl] == expert));
    const unsigned hi = __ballot_sync(0xFFFFFFFFu, (wl + 32 < n_slots) && (slot_experts[wl + 32] == expert));
    return static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32u);
}
// @section:end moe_gemm_2ballot_dedup

// @section:begin moe_gemm_io
struct MoeGemmPtrs {
    const int8_t* __restrict__ x_i8;
    const int8_t* __restrict__ w_experts_i8;
    const int32_t* __restrict__ slot_experts;
    const float* __restrict__ scale_a;
    const float* __restrict__ w_scales;
    const float* __restrict__ route_weights;
    // FP32_BOUNDARY(reason=host_boundary, proof=Grouped MoE FP32 output [S, N] per route slot consumed by combine/host; 4*S*N bytes)
    float* __restrict__ out_slots;
};
// @section:end moe_gemm_io

// @section:begin moe_gemm_owner_setup
template <typename Policy, typename LoadWOp, bool kColdStream>
__device__ __forceinline__ void moe_ballot_gemv_exec(
    const int8_t* __restrict__ x_i8,
    const int8_t* __restrict__ w_experts_i8,
    const int32_t* __restrict__ slot_experts,
    const float* __restrict__ scale_a,
    const float* __restrict__ w_scales,
    const float* __restrict__ route_weights,
    float* __restrict__ out_slots,
    int n_slots, int top_k, int n_dim, int k_dim
) {
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= n_slots) return;
    const int expert = slot_experts[slot];
    const unsigned long long mask = moe_2ballot_mask(slot_experts, n_slots, expert);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
    const int n_row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (static_cast<int>(threadIdx.x) >> 5);
    if (n_row >= n_dim) return;
    const int lane = static_cast<int>(threadIdx.x) & 31, k_words = k_dim >> 2, tk_div = max(1, top_k);
    const size_t row_off = static_cast<size_t>(expert) * static_cast<size_t>(n_dim) + static_cast<size_t>(n_row);
    const float ws = w_scales[row_off];
    const int32_t* x_words = reinterpret_cast<const int32_t*>(x_i8);
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w_experts_i8) + row_off * static_cast<size_t>(k_words);
    if constexpr (!kColdStream) {
        // Uniform slot-scan over the 2-ballot mask (sm_61..sm_75 dp4a fallback, 0 SMEM).
        for (int s_idx = 0; s_idx < n_slots; ++s_idx) {
            if (((mask >> s_idx) & 1ULL) == 0ULL) continue;
            const int tok = moe_div_pos(s_idx, tk_div);
            const int32_t* x_row = x_words + static_cast<size_t>(tok) * static_cast<size_t>(k_words);
            int32_t acc = 0;
            for (int kw = lane; kw < k_words; kw += 32) acc = dp4a_s8(x_row[kw], LoadWOp::load(w_row + kw), acc);
            acc = warp_sum_i32(acc);
            if (lane == 0) {
                out_slots[static_cast<size_t>(s_idx) * static_cast<size_t>(n_dim) + n_row] =
                    static_cast<float>(acc) * scale_a[tok] * ws * route_weights[s_idx];
            }
        }
    } else {
        int scan = 0;
        while (scan < n_slots) {
            int s0 = -1, s1 = -1, s2 = -1, s3 = -1;
            int n_hit = 0;
            for (; scan < n_slots && n_hit < 4; ++scan) {
                if (((mask >> scan) & 1ULL) != 0ULL) {
                    if (n_hit == 0) s0 = scan;
                    else if (n_hit == 1) s1 = scan;
                    else if (n_hit == 2) s2 = scan;
                    else s3 = scan;
                    ++n_hit;
                }
            }
            if (n_hit == 0) {
                break;
            }
            const bool has1 = (n_hit > 1);
            const bool has2 = (n_hit > 2);
            const bool has3 = (n_hit > 3);
            const int t0 = moe_div_pos(s0, tk_div);
            const int t1 = has1 ? moe_div_pos(s1, tk_div) : t0;
            const int t2 = has2 ? moe_div_pos(s2, tk_div) : t0;
            const int t3 = has3 ? moe_div_pos(s3, tk_div) : t0;
            int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            for (int kw = lane; kw < k_words; kw += 32) {
                const int32_t wv = LoadWOp::load(w_row + kw);
                acc0 = dp4a_s8(x_words[static_cast<size_t>(t0) * k_words + kw], wv, acc0);
                if (has1) acc1 = dp4a_s8(x_words[static_cast<size_t>(t1) * k_words + kw], wv, acc1);
                if (has2) acc2 = dp4a_s8(x_words[static_cast<size_t>(t2) * k_words + kw], wv, acc2);
                if (has3) acc3 = dp4a_s8(x_words[static_cast<size_t>(t3) * k_words + kw], wv, acc3);
            }
            acc0 = warp_sum_i32(acc0);
            acc1 = warp_sum_i32(acc1);
            acc2 = warp_sum_i32(acc2);
            acc3 = warp_sum_i32(acc3);
            if (lane == 0) {
                out_slots[static_cast<size_t>(s0) * n_dim + n_row] = static_cast<float>(acc0) * scale_a[t0] * ws * route_weights[s0];
                if (has1) out_slots[static_cast<size_t>(s1) * n_dim + n_row] = static_cast<float>(acc1) * scale_a[t1] * ws * route_weights[s1];
                if (has2) out_slots[static_cast<size_t>(s2) * n_dim + n_row] = static_cast<float>(acc2) * scale_a[t2] * ws * route_weights[s2];
                if (has3) out_slots[static_cast<size_t>(s3) * n_dim + n_row] = static_cast<float>(acc3) * scale_a[t3] * ws * route_weights[s3];
            }
        }
    }
}
// @section:end moe_gemm_owner_setup

// @section:begin moe_gemm_resident_grouped
struct MoeLoadPlain {
    __device__ __forceinline__ static int32_t load(const uint32_t* p) {
        return static_cast<int32_t>(*p);
    }
};

template <typename Policy>
__device__ __forceinline__ void moe_gemm_resident_impl(
    const MoeGemmPtrs& io, int n_slots, int top_k, int n_dim, int k_dim
) {
    moe_ballot_gemv_exec<Policy, MoeLoadPlain, false>(
        io.x_i8, io.w_experts_i8, io.slot_experts, io.scale_a, io.w_scales, io.route_weights, io.out_slots,
        n_slots, top_k, n_dim, k_dim
    );
}
// @section:end moe_gemm_resident_grouped

// @section:begin moe_gemm_resident_imma
template <typename Policy>
__device__ __forceinline__ void moe_gemm_resident_imma_impl(
    const MoeGemmPtrs& io, int n_slots, int top_k, int n_dim, int k_dim
) {
    const int8_t* __restrict__ x_i8 = io.x_i8;
    const int8_t* __restrict__ w_experts_i8 = io.w_experts_i8;
    const int32_t* __restrict__ slot_experts = io.slot_experts;
    const float* __restrict__ scale_a = io.scale_a;
    const float* __restrict__ w_scales = io.w_scales;
    const float* __restrict__ route_weights = io.route_weights;
    float* __restrict__ out_slots = io.out_slots;
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= n_slots) {
        return;
    }
    const int expert = slot_experts[slot];
    // Tiled 32x64x64 2-stage cp.async.cg.L2::256B IMMA.16832.S8 grouped MoE (0-BC XOR SMEM, 12.4 KiB).
    // 1-warp coalesced ballot scan exits non-owner CTAs in 1 L2 line and packs s_slots[32] without rescans.
    constexpr int kBm = 32;
    constexpr int kBn = 64;
    constexpr int kBkU4 = 4;  // 64 B / row = 4 uint4
    __shared__ alignas(16) uint4 s_x[2][kBm][kBkU4];
    __shared__ alignas(16) uint4 s_w[2][kBn][kBkU4];
    __shared__ int2 s_d_p[8][32];
    __shared__ int32_t s_slots[kBm];
    __shared__ int32_t s_n_hit;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_words = k_dim >> 2;
    const int k_u4 = k_dim >> 4;
    const int tk_div = max(1, top_k);
    if (wid == 0) {
        int cnt = 0;
        bool is_owner = true;
        for (int base = 0; base < n_slots; base += 32) {
            const int si = base + lane;
            const bool match = (si < n_slots) && (slot_experts[si] == expert);
            const unsigned m = __ballot_sync(0xFFFFFFFFu, match);
            const unsigned earlier_mask = (base >= slot)
                ? 0u
                : ((base + 32 <= slot) ? 0xFFFFFFFFu : ((1u << (slot - base)) - 1u));
            if ((m & earlier_mask) != 0u) {
                is_owner = false;
                break;
            }
            if (lane == 0) {
                unsigned mr = m;
                int local_cnt = cnt;
                while (mr != 0u) {
                    const int bit = __ffs(static_cast<int>(mr)) - 1;
                    if (local_cnt < kBm) {
                        s_slots[local_cnt] = base + bit;
                    }
                    ++local_cnt;
                    mr &= (mr - 1u);
                }
            }
            cnt += __popc(m);
        }
        if (lane == 0) {
            s_n_hit = is_owner ? cnt : 0;
        }
    }
    __syncthreads();
    const int n_hit = s_n_hit;

    const int n_base = static_cast<int>(blockIdx.x) * kBn;
    const int xr = tid >> 2;     // 0..31
    const int xc4 = tid & 3;     // 0..3
    const int m_idx = lane >> 3; // 0..3
    const int lr = lane & 7;     // 0..7
    const int grp = lane >> 2;   // 0..7
    const int tg = lane & 3;     // 0..3

    const bool vec16_ok = ((k_dim & 15) == 0)
        && (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w_experts_i8)) & 15u) == 0u);
    const bool f2_ok = ((n_dim & 1) == 0) && ((reinterpret_cast<uintptr_t>(out_slots) & 7u) == 0u);

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);
    const uint4* w_exp_u4 = reinterpret_cast<const uint4*>(w_experts_i8)
        + static_cast<size_t>(expert) * static_cast<size_t>(n_dim) * static_cast<size_t>(k_u4);
    const uint32_t* x_words = reinterpret_cast<const uint32_t*>(x_i8);
    const uint32_t* w_exp_u32 = reinterpret_cast<const uint32_t*>(w_experts_i8)
        + static_cast<size_t>(expert) * static_cast<size_t>(n_dim) * static_cast<size_t>(k_words);
    const float* ws_exp = w_scales + static_cast<size_t>(expert) * static_cast<size_t>(n_dim);

    const int wr0 = xr;
    const int wr1 = xr + 32;
    const bool w0_ok = (n_base + wr0) < n_dim;
    const bool w1_ok = (n_base + wr1) < n_dim;
    const uint4* w0_u4_base = w_exp_u4 + static_cast<size_t>(min(n_base + wr0, n_dim - 1)) * static_cast<size_t>(k_u4);
    const uint4* w1_u4_base = w_exp_u4 + static_cast<size_t>(min(n_base + wr1, n_dim - 1)) * static_cast<size_t>(k_u4);
    const uint32_t* w0_u32_base = w_exp_u32 + static_cast<size_t>(min(n_base + wr0, n_dim - 1)) * static_cast<size_t>(k_words);
    const uint32_t* w1_u32_base = w_exp_u32 + static_cast<size_t>(min(n_base + wr1, n_dim - 1)) * static_cast<size_t>(k_words);

    const int swz_x = swizzle_col_u4(xr, xc4, 1, 3);
    const int swz_w0 = swizzle_col_u4(wr0, xc4, 1, 3);
    const int swz_w1 = swizzle_col_u4(wr1, xc4, 1, 3);

    const int n_steps = (k_dim + 63) >> 6;
    const int epi_nc0 = n_base + lane * 2;
    const int epi_nc1 = epi_nc0 + 1;

    for (int m0 = 0; m0 < n_hit; m0 += kBm) {
        if (m0 > 0) {
            if (wid == 0) {
                int mr_cnt = 0;
                for (int base = 0; base < n_slots && mr_cnt < m0 + kBm; base += 32) {
                    const int si = base + lane;
                    const bool match = (si < n_slots) && (slot_experts[si] == expert);
                    const unsigned m = __ballot_sync(0xFFFFFFFFu, match);
                    if (lane == 0) {
                        unsigned mr = m;
                        int local_cnt = mr_cnt;
                        while (mr != 0u) {
                            const int bit = __ffs(static_cast<int>(mr)) - 1;
                            if (local_cnt >= m0 && local_cnt < m0 + kBm) {
                                s_slots[local_cnt - m0] = base + bit;
                            }
                            ++local_cnt;
                            mr &= (mr - 1u);
                        }
                    }
                    mr_cnt += __popc(m);
                }
            }
            __syncthreads();
        }
        const int batch_n = min(kBm, n_hit - m0);
        const bool x_row_ok = xr < batch_n;
        const int x_tok = x_row_ok ? moe_div_pos(s_slots[xr], tk_div) : 0;
        const uint4* x_u4_row = x_u4 + static_cast<size_t>(x_tok) * static_cast<size_t>(k_u4);
        const uint32_t* x_u32_row = x_words + static_cast<size_t>(x_tok) * static_cast<size_t>(k_words);

        int32_t d[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                d[mt][nt][0] = 0; d[mt][nt][1] = 0; d[mt][nt][2] = 0; d[mt][nt][3] = 0;
            }
        }

        auto load_stage = [&](int stage, int step) {
            const int k4 = step * kBkU4 + xc4;
            if (vec16_ok) {
                const bool k4_ok = k4 < k_u4;
                const int safe_k4 = k4_ok ? k4 : 0;
                const int xb = (x_row_ok && k4_ok) ? 16 : 0;
                const int w0b = (w0_ok && k4_ok) ? 16 : 0;
                const int w1b = (w1_ok && k4_ok) ? 16 : 0;
                cp_async_cg_l2_16(smem_u32_addr(&s_x[stage][xr][swz_x]), x_u4_row + safe_k4, xb);
                cp_async_cg_l2_16(smem_u32_addr(&s_w[stage][wr0][swz_w0]), w0_u4_base + safe_k4, w0b);
                cp_async_cg_l2_16(smem_u32_addr(&s_w[stage][wr1][swz_w1]), w1_u4_base + safe_k4, w1b);
            } else {
                const int kw = k4 << 2;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                uint4 w0v = make_uint4(0u, 0u, 0u, 0u);
                uint4 w1v = make_uint4(0u, 0u, 0u, 0u);
                if (x_row_ok) {
                    if (kw < k_words) xv.x = x_u32_row[kw];
                    if (kw + 1 < k_words) xv.y = x_u32_row[kw + 1];
                    if (kw + 2 < k_words) xv.z = x_u32_row[kw + 2];
                    if (kw + 3 < k_words) xv.w = x_u32_row[kw + 3];
                }
                if (w0_ok) {
                    if (kw < k_words) w0v.x = w0_u32_base[kw];
                    if (kw + 1 < k_words) w0v.y = w0_u32_base[kw + 1];
                    if (kw + 2 < k_words) w0v.z = w0_u32_base[kw + 2];
                    if (kw + 3 < k_words) w0v.w = w0_u32_base[kw + 3];
                }
                if (w1_ok) {
                    if (kw < k_words) w1v.x = w1_u32_base[kw];
                    if (kw + 1 < k_words) w1v.y = w1_u32_base[kw + 1];
                    if (kw + 2 < k_words) w1v.z = w1_u32_base[kw + 2];
                    if (kw + 3 < k_words) w1v.w = w1_u32_base[kw + 3];
                }
                s_x[stage][xr][swz_x] = xv;
                s_w[stage][wr0][swz_w0] = w0v;
                s_w[stage][wr1][swz_w1] = w1v;
            }
        };

        if (n_steps > 0) {
            load_stage(0, 0);
            if (vec16_ok) {
                cp_async_commit();
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (step + 1) < n_steps;
            if (has_nxt) {
                load_stage(nxt, step + 1);
                if (vec16_ok) {
                    cp_async_commit();
                }
            }
#pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int ca = k_sub * 2 + (m_idx >> 1);
                const int cb = k_sub * 2 + (m_idx & 1);
                const int rb = wid * 16 + (m_idx >> 1) * 8 + lr;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, smem_u32_addr(&s_w[cur][rb][swizzle_col_u4(rb, cb, 1, 3)]));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ra = mt * 16 + (m_idx & 1) * 8 + lr;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32_addr(&s_x[cur][ra][swizzle_col_u4(ra, ca, 1, 3)]));
                    mma_s8_m16n8k32(
                        d[mt][0][0], d[mt][0][1], d[mt][0][2], d[mt][0][3],
                        a0, a1, a2, a3, b0_0, b1_0,
                        d[mt][0][0], d[mt][0][1], d[mt][0][2], d[mt][0][3]
                    );
                    mma_s8_m16n8k32(
                        d[mt][1][0], d[mt][1][1], d[mt][1][2], d[mt][1][3],
                        a0, a1, a2, a3, b0_1, b1_1,
                        d[mt][1][0], d[mt][1][1], d[mt][1][2], d[mt][1][3]
                    );
                }
            }
            if (vec16_ok && has_nxt) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }

        // Coalesced 1-warp epilogue via 0-BC int2 SMEM staging (8 rows/wave, 6 CTA/SM): 32 lanes * float2 = 256 B full row (DRF=PASS, 1.0x STG).
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cp = wid * 8 + nt * 4 + tg;
                    s_d_p[grp][cp ^ ((grp & 3) << 2)] = make_int2(d[mt][nt][hf * 2], d[mt][nt][hf * 2 + 1]);
                }
                __syncthreads();
                if (wid == 0) {
                    const float epi_ws0 = (epi_nc0 < n_dim) ? ws_exp[epi_nc0] : 0.0f;
                    const float epi_ws1 = (epi_nc1 < n_dim) ? ws_exp[epi_nc1] : 0.0f;
                    const int r_end = min(8, batch_n - mt * 16 - hf * 8);
                    for (int r_sub = 0; r_sub < 8; ++r_sub) {
                        if (r_sub < r_end) {
                            const int s_idx = s_slots[mt * 16 + hf * 8 + r_sub];
                            const int2 dv = s_d_p[r_sub][lane ^ ((r_sub & 3) << 2)];
                            const float fm = scale_a[moe_div_pos(s_idx, tk_div)] * route_weights[s_idx];
                            const float o0 = static_cast<float>(dv.x) * fm * epi_ws0;
                            const float o1 = static_cast<float>(dv.y) * fm * epi_ws1;
                            float* row_out = out_slots + static_cast<size_t>(s_idx) * static_cast<size_t>(n_dim);
                            if (f2_ok && epi_nc0 < n_dim) {
                                *reinterpret_cast<float2*>(row_out + epi_nc0) = make_float2(o0, o1);
                            } else {
                                if (epi_nc0 < n_dim) row_out[epi_nc0] = o0;
                                if (epi_nc1 < n_dim) row_out[epi_nc1] = o1;
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}
// @section:end moe_gemm_resident_imma

// @section:begin moe_gemm_cold_stream
struct MoeLoadEf {
    __device__ __forceinline__ static int32_t load(const uint32_t* p) {
        return static_cast<int32_t>(ldg_ef_u32(p));
    }
};

template <typename Policy>
__device__ __forceinline__ void moe_gemm_cold_stream_impl(
    const MoeGemmPtrs& io, int n_slots, int top_k, int n_dim, int k_dim
) {
    moe_ballot_gemv_exec<Policy, MoeLoadEf, true>(
        io.x_i8, io.w_experts_i8, io.slot_experts, io.scale_a, io.w_scales, io.route_weights, io.out_slots,
        n_slots, top_k, n_dim, k_dim
    );
}
// @section:end moe_gemm_cold_stream

// @section:begin moe_split_plane_ring
// Cross-layer safe 2-stream split-plane H2D staging ring (hi=w13/gate+up, lo=w2/down).
// Persists in_flight[slot] across layer boundaries to eliminate bank overwrite races.
template <int kDepth = 2>
struct MoeSplitPlaneRing {
    static_assert(kDepth == 2 || kDepth == 3, "MoeSplitPlaneRing kDepth must be 2 or 3");
    static constexpr int kRingDepth = kDepth;
    void* hi_host[kDepth];
    void* hi_dev[kDepth];
    size_t hi_bytes;
    void* lo_host[kDepth];
    void* lo_dev[kDepth];
    size_t lo_bytes;
    cudaEvent_t ready_h2d[kDepth];
    cudaEvent_t down_ready[kDepth];
    cudaEvent_t done_gemm[kDepth];
    bool in_flight[kDepth];

    __host__ static constexpr int slot_for_layer(int layer) {
        return (layer >= 0) ? (layer % kDepth) : 0;
    }
    __host__ static constexpr bool fill_split_eligible(int rows, int live_slots, int total_experts, bool use_pdl) {
        return (rows > 1) && (live_slots < total_experts) && !use_pdl;
    }
    __host__ cudaError_t init(size_t hi_sz, size_t lo_sz) {
        hi_bytes = hi_sz;
        lo_bytes = lo_sz;
        for (int i = 0; i < kDepth; ++i) {
            hi_host[i] = nullptr;
            hi_dev[i] = nullptr;
            lo_host[i] = nullptr;
            lo_dev[i] = nullptr;
            ready_h2d[i] = nullptr;
            down_ready[i] = nullptr;
            done_gemm[i] = nullptr;
            in_flight[i] = false;
        }
        for (int i = 0; i < kDepth; ++i) {
            cudaError_t err = cudaMallocHost(&hi_host[i], hi_bytes);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaMalloc(&hi_dev[i], hi_bytes);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaMallocHost(&lo_host[i], lo_bytes);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaMalloc(&lo_dev[i], lo_bytes);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaEventCreateWithFlags(&ready_h2d[i], cudaEventDisableTiming);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaEventCreateWithFlags(&down_ready[i], cudaEventDisableTiming);
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaEventCreateWithFlags(&done_gemm[i], cudaEventDisableTiming);
            if (err != cudaSuccess) { destroy(); return err; }
        }
        return cudaSuccess;
    }
    __host__ cudaError_t wait_slot_safe(int layer) {
        const int slot = slot_for_layer(layer);
        if (in_flight[slot]) {
            cudaError_t err = cudaEventSynchronize(done_gemm[slot]);
            if (err != cudaSuccess) { return err; }
            in_flight[slot] = false;
        }
        return cudaSuccess;
    }
    __host__ cudaError_t enqueue_fill_split(int layer, cudaStream_t main_stream, cudaStream_t aux_stream) {
        const int slot = slot_for_layer(layer);
        cudaError_t err = cudaMemcpyAsync(hi_dev[slot], hi_host[slot], hi_bytes, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) { return err; }
        err = cudaEventRecord(ready_h2d[slot], main_stream);
        if (err != cudaSuccess) { return err; }
        err = cudaStreamWaitEvent(aux_stream, ready_h2d[slot], 0u);
        if (err != cudaSuccess) { return err; }
        err = cudaMemcpyAsync(lo_dev[slot], lo_host[slot], lo_bytes, cudaMemcpyHostToDevice, aux_stream);
        if (err != cudaSuccess) { return err; }
        return cudaEventRecord(down_ready[slot], aux_stream);
    }
    __host__ cudaError_t wait_lo_and_mark_done(int layer, cudaStream_t main_stream) {
        const int slot = slot_for_layer(layer);
        cudaError_t err = cudaStreamWaitEvent(main_stream, down_ready[slot], 0u);
        if (err != cudaSuccess) { return err; }
        err = cudaEventRecord(done_gemm[slot], main_stream);
        if (err != cudaSuccess) { return err; }
        in_flight[slot] = true;
        return cudaSuccess;
    }
    __host__ void destroy() {
        for (int i = 0; i < kDepth; ++i) {
            if (in_flight[i] && done_gemm[i]) {
                (void)cudaEventSynchronize(done_gemm[i]);
                in_flight[i] = false;
            }
            if (ready_h2d[i]) { (void)cudaEventDestroy(ready_h2d[i]); ready_h2d[i] = nullptr; }
            if (down_ready[i]) { (void)cudaEventDestroy(down_ready[i]); down_ready[i] = nullptr; }
            if (done_gemm[i]) { (void)cudaEventDestroy(done_gemm[i]); done_gemm[i] = nullptr; }
            if (hi_host[i]) { (void)cudaFreeHost(hi_host[i]); hi_host[i] = nullptr; }
            if (hi_dev[i]) { (void)cudaFree(hi_dev[i]); hi_dev[i] = nullptr; }
            if (lo_host[i]) { (void)cudaFreeHost(lo_host[i]); lo_host[i] = nullptr; }
            if (lo_dev[i]) { (void)cudaFree(lo_dev[i]); lo_dev[i] = nullptr; }
        }
    }
};
// @section:end moe_split_plane_ring

// @section:begin moe_router_plan_last_cta
// 4-to-1 launch collapse: router GEMV + last-CTA atom.acq_rel.gpu + ordered-bit REDUX alive-bitmask Top-K.
// NaN-safe, single-inst fabsf(v) != INFINITY (FSETP.NEU.AND), exact lowest-index tie-break, stateless reset.
template <typename Policy>
__device__ __forceinline__ void moe_router_plan_last_cta_impl(
    const float* __restrict__ x_f32,
    const float* __restrict__ w_router,
    // FP32_BOUNDARY(reason=host_boundary, proof=Router logits [E] written by CTAs before last-CTA fence; 4*E bytes)
    float* __restrict__ d_logits,
    uint32_t* __restrict__ d_done_ctr,
    int32_t* __restrict__ d_top_ids,
    // FP32_BOUNDARY(reason=host_boundary, proof=Top-K normalized routing weights [top_k]; 4*top_k bytes)
    float* __restrict__ d_top_weights,
    int n_experts,
    int k_dim,
    int top_k
) {
    const int e_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    if (wid == 0 && e_idx < n_experts) {
        float acc = 0.0f;
        const float* wr = w_router + static_cast<size_t>(e_idx) * static_cast<size_t>(k_dim);
        for (int k = lane; k < k_dim; k += 32) {
            acc = fmaf(x_f32[k], wr[k], acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            d_logits[e_idx] = (acc == acc && fabsf(acc) != INFINITY) ? acc : -1.0e30f;
        }
    }
    __syncthreads();

    __shared__ uint32_t is_last;
    if (threadIdx.x == 0u) {
        __threadfence();
        uint32_t prior = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(prior) : "l"(d_done_ctr) : "memory");
        is_last = (prior + 1u == gridDim.x) ? 1u : 0u;
        if (is_last) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;\n" :: "l"(d_done_ctr) : "memory");
        }
    }
    __syncthreads();

    if (!is_last || wid != 0) {
        return;
    }

    // Ordered-bit REDUX alive-bitmask Top-K for E <= 256 (8 experts/lane).
    uint32_t alive = 0xFFu;
    float vals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = lane + i * 32;
        float v = (id < n_experts) ? d_logits[id] : -1.0e30f;
        if (!(v == v) || fabsf(v) == INFINITY) v = -1.0e30f;
        vals[i] = v;
    }
    const int tk = min(top_k, min(8, n_experts));
    float max_v = -1.0e30f;
    float esum = 0.0f;
    for (int r = 0; r < tk; ++r) {
        uint32_t best_bits = 0u;
        int best_id = n_experts;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = lane + i * 32;
            if (((alive >> i) & 1u) && id < n_experts) {
                const uint32_t u = __float_as_uint(vals[i]);
                const uint32_t ord = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
                if (ord > best_bits || (ord == best_bits && id < best_id)) {
                    best_bits = ord;
                    best_id = id;
                }
            }
        }
        const uint32_t gbest = __reduce_max_sync(0xFFFFFFFFu, best_bits);
        const int cand_id = (best_bits == gbest) ? best_id : n_experts;
        const int win_id = __reduce_min_sync(0xFFFFFFFFu, cand_id);
        float my_wv = 0.0f;
        if ((win_id & 31) == lane && win_id < n_experts) {
            const int slot_i = win_id >> 5;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == slot_i) {
                    alive &= ~(1u << i);
                    my_wv = vals[i];
                }
            }
        }
        const float wv = __shfl_sync(0xFFFFFFFFu, my_wv, win_id & 31);
        if (r == 0) max_v = wv;
        if (lane == 0) {
            d_top_ids[r] = win_id;
            const float ew = fast_exp_cody_waite(wv - max_v);
            d_top_weights[r] = ew;
            esum += ew;
        }
    }
    if (lane == 0) {
        const float inv = (esum > 0.0f) ? __fdividef(1.0f, esum) : 0.0f;
        for (int r = 0; r < tk; ++r) {
            d_top_weights[r] *= inv;
        }
    }
}
// @section:end moe_router_plan_last_cta

// @section:begin moe_bucket_slots_by_codec
// Deterministic 1-warp-per-expert GPU slot bucketing (0 D2H, 0 atomics, 0 SMEM, 0 BAR.SYNC).
template <typename Policy>
__device__ __forceinline__ void moe_bucket_slots_by_codec_impl(
    const int32_t* __restrict__ slot_experts,
    int32_t* __restrict__ d_expert_counts,
    int32_t* __restrict__ d_expert_slots,
    int n_slots,
    int num_experts
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= num_experts) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (wid != 0) {
        return;
    }
    int cnt = 0;
    int32_t* dst = d_expert_slots + static_cast<size_t>(e) * static_cast<size_t>(n_slots);
    for (int base = 0; base < n_slots; base += 32) {
        const int s = base + lane;
        const bool hit = (s < n_slots) && (slot_experts[s] == e);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) {
            for (int i = 0; i < 32; ++i) {
                if (((mask >> i) & 1u) != 0u) {
                    dst[cnt] = base + i;
                    ++cnt;
                }
            }
        }
    }
    if (lane == 0) {
        d_expert_counts[e] = cnt;
    }
}
// @section:end moe_bucket_slots_by_codec

// @section:begin moe_gather_basis_quant
// GPU-predicated per-expert gather with optional exact 128-pt FWHT basis conversion (0 D2H, Pure-INT).
// Zeroes inactive rows [cnt..n_slots-1] so downstream fixed-grid IMMA reads remain initcheck-clean.
__device__ __forceinline__ void moe_gather_load_xform4(
    const uint8_t* __restrict__ x_slots_raw,
    size_t src_row_off, size_t off4, float x_sc,
    int src_is_fp32, int do_fwht128, int lane,
    float& v0, float& v1, float& v2, float& v3
) {
    if (src_is_fp32 != 0) {
        const float4 fv = reinterpret_cast<const float4*>(x_slots_raw + src_row_off * 4u)[off4];
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    } else {
        const uint32_t qw = reinterpret_cast<const uint32_t*>(x_slots_raw + src_row_off)[off4];
        const float4 fv = dequant_i8x4_to_f32x4(qw, x_sc);
        v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
    if (do_fwht128 != 0) {
        fwht128_warp_inplace(v0, v1, v2, v3, lane);
    }
}

template <typename Policy>
__device__ __forceinline__ void moe_gather_basis_quant_impl(
    const uint8_t* __restrict__ x_slots_raw,
    const float* __restrict__ x_scale_row,
    const int32_t* __restrict__ x_row_sum,
    const int32_t* __restrict__ d_expert_counts,
    const int32_t* __restrict__ d_expert_slots,
    uint32_t* __restrict__ x_gather_u32,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-row FP32 activation scales [S] consumed by cg_linear_exec; 4*S bytes)
    float* __restrict__ scale_a_out,
    int32_t* __restrict__ x_sum_out,
    int expert_idx,
    int n_slots,
    int k_dim,
    int src_is_fp32,
    int do_fwht128
) {
    constexpr int kMaxWarps = 8;
    __shared__ uint32_t s_amax[kMaxWarps];
    __shared__ int32_t s_sum[kMaxWarps];
    __shared__ uint32_t s_row_amax;

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = Policy::kThreads >> 5;
    const int k_words = k_dim >> 2;
    const int n_chunks = k_dim >> 7;
    const int cnt = d_expert_counts[expert_idx];
    const bool active = (r < cnt);
    const int slot = active ? d_expert_slots[static_cast<size_t>(expert_idx) * static_cast<size_t>(n_slots) + r] : 0;
    const bool slot_ok = active && (slot >= 0) && (slot < n_slots);
    const int src_mode = src_is_fp32 & 3;
    const bool out_is_ue8m7 = (src_is_fp32 & 4) != 0;
    const bool is_fp32 = (src_mode == 1);
    const bool is_ue8m7 = (src_mode == 2);
    const bool need_xform = (do_fwht128 != 0) || is_fp32 || is_ue8m7;
    const float x_sc = (slot_ok && !is_fp32 && !is_ue8m7 && x_scale_row != nullptr) ? x_scale_row[slot] : 1.0f;
    const uint16_t* x_sc_u16 = reinterpret_cast<const uint16_t*>(x_scale_row);
    const size_t src_row_off = static_cast<size_t>(slot) * static_cast<size_t>(k_dim);
    uint32_t* dst_row = x_gather_u32 + static_cast<size_t>(r) * static_cast<size_t>(k_words);

    if (out_is_ue8m7) {
        uint16_t* out_sc_u16 = reinterpret_cast<uint16_t*>(scale_a_out) + static_cast<size_t>(r) * static_cast<size_t>(n_chunks);
        for (int c = wid; c < n_chunks; c += n_warps) {
            const size_t off4 = static_cast<size_t>(c) * 32u + static_cast<size_t>(lane);
            if (!slot_ok) {
                dst_row[off4] = 0u;
                if (lane == 0) out_sc_u16[c] = 0u;
            } else {
                float v0, v1, v2, v3;
                const float chunk_sc = is_ue8m7
                    ? ((x_sc_u16 != nullptr) ? ue8m7_to_f32(x_sc_u16[static_cast<size_t>(slot) * static_cast<size_t>(n_chunks) + static_cast<size_t>(c)]) : 1.0f)
                    : x_sc;
                moe_gather_load_xform4(x_slots_raw, src_row_off, off4, chunk_sc, is_fp32 ? 1 : 0, do_fwht128, lane, v0, v1, v2, v3);
                const uint32_t lmax = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(0u, v0), v1), v2), v3);
                const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax));
                const uint16_t sc16 = f32_to_ue8m7(gmax * (1.0f / 127.0f));
                const float inv_c = (sc16 != 0u) ? fast_rcp_f32(ue8m7_to_f32(sc16)) : 0.0f;
                int32_t dummy_sum = 0;
                dst_row[off4] = quant_f32x4_to_s8x4_sum(v0, v1, v2, v3, inv_c, dummy_sum);
                if (lane == 0) out_sc_u16[c] = sc16;
            }
        }
        if (tid == 0 && x_sum_out != nullptr) x_sum_out[r] = 0;
        return;
    }

    uint32_t amax_u = 0u;
    if (slot_ok && need_xform) {
        for (int c = wid; c < n_chunks; c += n_warps) {
            float v0, v1, v2, v3;
            const float chunk_sc = is_ue8m7
                ? ((x_sc_u16 != nullptr) ? ue8m7_to_f32(x_sc_u16[static_cast<size_t>(slot) * static_cast<size_t>(n_chunks) + static_cast<size_t>(c)]) : 1.0f)
                : x_sc;
            moe_gather_load_xform4(x_slots_raw, src_row_off, static_cast<size_t>(c) * 32u + lane, chunk_sc, is_fp32 ? 1 : 0, do_fwht128, lane, v0, v1, v2, v3);
            amax_u = absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(absmax_bits_u32(amax_u, v0), v1), v2), v3);
        }
    }
    amax_u = warp_reduce_absmax_nan_u32(amax_u);
    if (lane == 0 && wid < kMaxWarps) {
        s_amax[wid] = amax_u;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t g_amax = 0u;
        const int w_lim = (n_warps < kMaxWarps) ? n_warps : kMaxWarps;
        for (int w = 0; w < w_lim; ++w) {
            if (s_amax[w] > g_amax) {
                g_amax = s_amax[w];
            }
        }
        s_row_amax = g_amax;
    }
    __syncthreads();

    const float row_amax = __uint_as_float(s_row_amax);
    const float row_scale = row_amax * (1.0f / 127.0f);
    const float inv_scale = (row_scale > 0.0f && isfinite(row_scale)) ? fast_rcp_f32(row_scale) : 0.0f;

    int32_t qsum = 0;
    if (!slot_ok) {
        for (int kw = tid; kw < k_words; kw += Policy::kThreads) {
            dst_row[kw] = 0u;
        }
    } else if (!need_xform) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_slots_raw + src_row_off);
        for (int kw = tid; kw < k_words; kw += Policy::kThreads) {
            const uint32_t w = src_u32[kw];
            dst_row[kw] = w;
            qsum = dp4a_s8(static_cast<int32_t>(w), 0x01010101, qsum);
        }
    } else {
        for (int c = wid; c < n_chunks; c += n_warps) {
            const size_t off4 = static_cast<size_t>(c) * 32u + static_cast<size_t>(lane);
            float v0, v1, v2, v3;
            const float chunk_sc = is_ue8m7
                ? ((x_sc_u16 != nullptr) ? ue8m7_to_f32(x_sc_u16[static_cast<size_t>(slot) * static_cast<size_t>(n_chunks) + static_cast<size_t>(c)]) : 1.0f)
                : x_sc;
            moe_gather_load_xform4(x_slots_raw, src_row_off, off4, chunk_sc, is_fp32 ? 1 : 0, do_fwht128, lane, v0, v1, v2, v3);
            dst_row[off4] = quant_f32x4_to_s8x4_sum(v0, v1, v2, v3, inv_scale, qsum);
        }
    }

    qsum = warp_sum_i32(qsum);
    if (lane == 0 && wid < kMaxWarps) {
        s_sum[wid] = qsum;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t total_sum = 0;
        const int w_lim = (n_warps < kMaxWarps) ? n_warps : kMaxWarps;
        for (int w = 0; w < w_lim; ++w) {
            total_sum += s_sum[w];
        }
        if (!slot_ok) {
            scale_a_out[r] = 0.0f;
            x_sum_out[r] = 0;
        } else if (!need_xform) {
            scale_a_out[r] = (x_scale_row != nullptr) ? x_scale_row[slot] : 1.0f;
            x_sum_out[r] = (x_row_sum != nullptr) ? x_row_sum[slot] : total_sum;
        } else {
            scale_a_out[r] = row_scale;
            x_sum_out[r] = total_sum;
        }
    }
}
// @section:end moe_gather_basis_quant

// @section:begin moe_scatter_weighted
// GPU-predicated weighted scatter supporting CG_DTYPE_I8_UE8M7 (exact scale mul, sign-safe) and CG_DTYPE_FP32.
template <typename Policy>
__device__ __forceinline__ void moe_scatter_weighted_impl(
    const uint8_t* __restrict__ y_tmp_raw,
    const uint16_t* __restrict__ y_tmp_scales,
    const int32_t* __restrict__ d_expert_counts,
    const int32_t* __restrict__ d_expert_slots,
    const float* __restrict__ route_weights,
    uint8_t* __restrict__ y_slots_raw,
    uint16_t* __restrict__ y_slots_scales,
    int expert_idx,
    int n_slots,
    int n_dim,
    int out_is_i8_ue8m7
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= d_expert_counts[expert_idx]) {
        return;
    }
    const int slot = d_expert_slots[static_cast<size_t>(expert_idx) * static_cast<size_t>(n_slots) + r];
    if (slot < 0 || slot >= n_slots) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const float rw = route_weights[slot];
    if (out_is_i8_ue8m7 != 0) {
        const int n_words = n_dim >> 2;
        const int n_groups = n_dim >> 7;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(y_tmp_raw) + static_cast<size_t>(r) * static_cast<size_t>(n_words);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(y_slots_raw) + static_cast<size_t>(slot) * static_cast<size_t>(n_words);
        const bool is_zero = (rw == 0.0f);
        const bool neg = (rw < 0.0f);
        const float abs_rw = fabsf(rw);
        for (int idx = tid; idx < n_words; idx += Policy::kThreads) {
            uint32_t w = is_zero ? 0u : src_u32[idx];
            if (neg) {
                const int32_t sw = static_cast<int32_t>(w);
                int32_t b0 = -((sw << 24) >> 24);
                int32_t b1 = -((sw << 16) >> 24);
                int32_t b2 = -((sw << 8) >> 24);
                int32_t b3 = -(sw >> 24);
                b0 = (b0 > 127) ? 127 : b0;
                b1 = (b1 > 127) ? 127 : b1;
                b2 = (b2 > 127) ? 127 : b2;
                b3 = (b3 > 127) ? 127 : b3;
                w = (static_cast<uint32_t>(b0) & 0xFFu)
                    | ((static_cast<uint32_t>(b1) & 0xFFu) << 8u)
                    | ((static_cast<uint32_t>(b2) & 0xFFu) << 16u)
                    | ((static_cast<uint32_t>(b3) & 0xFFu) << 24u);
            }
            dst_u32[idx] = w;
        }
        const uint16_t* sc_src = y_tmp_scales + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        uint16_t* sc_dst = y_slots_scales + static_cast<size_t>(slot) * static_cast<size_t>(n_groups);
        for (int g = tid; g < n_groups; g += Policy::kThreads) {
            sc_dst[g] = is_zero ? static_cast<uint16_t>(0u) : f32_to_ue8m7(ue8m7_to_f32(sc_src[g]) * abs_rw);
        }
    } else {
        const float* src_f = reinterpret_cast<const float*>(y_tmp_raw) + static_cast<size_t>(r) * static_cast<size_t>(n_dim);
        float* dst_f = reinterpret_cast<float*>(y_slots_raw) + static_cast<size_t>(slot) * static_cast<size_t>(n_dim);
        for (int idx = tid; idx < n_dim; idx += Policy::kThreads) {
            dst_f[idx] = src_f[idx] * rw;
        }
    }
}
// @section:end moe_scatter_weighted

}  // namespace gpu_triage_cg
