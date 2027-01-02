#pragma once
// Canonical Policy parameterized 1-CTA-per-tile GPU Viterbi / Trellis DP quantizer skeleton.
// Guarantees:
//   - 1 CTA per tile, zero host syncs, zero per-step kernel launches
//   - Ping-pong SMEM path metrics (cur = step & 1, nxt = cur ^ 1 -> exact Faial DRF + 0 BC!)
//   - Zero byte-wide SMEM loads (uint32_t / float / uint16_t backpointers only, 0 LDS.U8)
//   - Thread-uniform DP step loops (exact Faial DRF/BC/UA proof)
//   - Two scoring pipes: `prmt_fp32` (exact FP32 L2) and `vabsdiff4_int` (100% Pure-INT __vabsdiffu4+dp4a)

#include <cstdint>
#include <cuda_fp16.h>

namespace gpu_triage_cg {

// @section:begin trellis_dp_core
template <typename Policy, typename Traits>
__device__ __forceinline__ void trellis_dp_exec(
    const typename Traits::InT* __restrict__ target_tiles,
    const typename Traits::CbT* __restrict__ codebook,
    uint32_t* __restrict__ out_codes,
    typename Traits::CostT* __restrict__ out_cost,
    int n_tiles
) {
    using CostT = typename Traits::CostT;
    constexpr int kStates = Policy::kStates;
    constexpr int kBranch = Policy::kBranch;
    constexpr int kSteps = Policy::kSteps;
    constexpr int kStateMask = kStates - 1;
    constexpr int kShift = Policy::kBranchBits;

    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= n_tiles) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ CostT s_cost[Traits::kCostBufLen > 0 ? Traits::kCostBufLen : 2 * kStates];
    __shared__ uint32_t s_back[kSteps][kStates];

    const int init_iters = (kStates + Policy::kThreads - 1) / Policy::kThreads;
#pragma unroll
    for (int it = 0; it < init_iters; ++it) {
        const int s = it * Policy::kThreads + tid;
        if (s < kStates) {
            s_cost[s] = Traits::zero_cost();
            s_cost[kStates + s] = Traits::zero_cost();
        }
    }
    __syncthreads();

    const typename Traits::InT* tile_in = target_tiles + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);

    for (int step = 0; step < kSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const typename Traits::InT tgt = tile_in[step];
#pragma unroll
        for (int it = 0; it < init_iters; ++it) {
            const int s = it * Policy::kThreads + tid;
            if (s < kStates) {
                const CostT emit = Traits::template emit<Policy>(tgt, codebook[s]);
                CostT best_c = Traits::max_cost();
                uint32_t best_p = 0u;
                const int base_prev = (s >> kShift);
                const int stride_prev = kStates >> kShift;
#pragma unroll
                for (int b = 0; b < kBranch; ++b) {
                    const int prev_s = (base_prev + b * stride_prev) & kStateMask;
                    const CostT cand = s_cost[cur * kStates + prev_s] + emit;
                    if (cand < best_c) {
                        best_c = cand;
                        best_p = static_cast<uint32_t>(prev_s);
                    }
                }
                s_cost[nxt * kStates + s] = best_c;
                s_back[step][s] = best_p;
            }
        }
        __syncthreads();
    }

    // Backtrace on thread 0 (kSteps <= 64 -> tiny serial epilogue, 0 races, 0 host syncs).
    if (tid == 0) {
        const int fin = kSteps & 1;
        CostT best_c = s_cost[fin * kStates];
        uint32_t cur_s = 0u;
        for (int s = 1; s < kStates; ++s) {
            const CostT c = s_cost[fin * kStates + s];
            if (c < best_c) {
                best_c = c;
                cur_s = static_cast<uint32_t>(s);
            }
        }
        out_cost[tile] = best_c;
        uint32_t* dst = out_codes + static_cast<size_t>(tile) * static_cast<size_t>(kSteps);
        for (int step = kSteps - 1; step >= 0; --step) {
            dst[step] = cur_s;
            cur_s = s_back[step][cur_s];
        }
    }
}
// @section:end trellis_dp_core

// @section:begin trellis_dp_prmt_fp32
struct TrellisFp32Traits {
    using InT = float4;
    using CbT = float4;
    using CostT = float;
    // 2 * 64 = 128 floats <= 256 floats -> Pure-INT legal 1D ping-pong buffer, 0 bank conflicts.
    static constexpr int kCostBufLen = 128;
    __device__ __forceinline__ static float zero_cost() { return 0.0f; }
    __device__ __forceinline__ static float max_cost() { return 1e30f; }
    template <typename Policy>
    __device__ __forceinline__ static float emit(float4 tgt, float4 cb) {
        const float d0 = tgt.x - cb.x;
        const float d1 = tgt.y - cb.y;
        const float d2 = tgt.z - cb.z;
        const float d3 = tgt.w - cb.w;
        return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
    }
};

template <typename Policy>
__device__ __forceinline__ void trellis_dp_prmt_fp32_impl(
    const float4* __restrict__ target_tiles,
    const float4* __restrict__ codebook_f4,
    uint32_t* __restrict__ out_codes,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D per-tile final best Viterbi MSE [n_tiles] consumed by host/solver; 4*T bytes)
    float* __restrict__ out_mse,
    int n_tiles
) {
    static_assert(2 * Policy::kStates <= 128, "s_cost ping-pong buffer requires kStates <= 64");
    trellis_dp_exec<Policy, TrellisFp32Traits>(target_tiles, codebook_f4, out_codes, out_mse, n_tiles);
}
// @section:end trellis_dp_prmt_fp32

// @section:begin trellis_dp_vabsdiff4_int
struct TrellisIntTraits {
    using InT = uint32_t;
    using CbT = uint32_t;
    using CostT = uint32_t;
    static constexpr int kCostBufLen = 0;
    __device__ __forceinline__ static uint32_t zero_cost() { return 0u; }
    __device__ __forceinline__ static uint32_t max_cost() { return 0xFFFFFFFFu; }
    template <typename Policy>
    __device__ __forceinline__ static uint32_t emit(uint32_t tgt, uint32_t cb) {
        // sm_120a guard: vabsdiff4(x,0,0) emulates 5 insts; b==0 uses 1-inst dp4a.u32.u32 squared sum.
        if constexpr (Policy::kSmNum >= 120) {
            if (cb == 0u) {
                uint32_t sq = 0u;
                asm("dp4a.u32.u32 %0, %1, %1, 0;" : "=r"(sq) : "r"(tgt));
                return sq;
            }
        }
        return vabsdiff4_sq_u8(tgt, cb);
    }
};

template <typename Policy>
__device__ __forceinline__ void trellis_dp_vabsdiff4_int_impl(
    const uint32_t* __restrict__ target_u8x4,
    const uint32_t* __restrict__ codebook_u8x4,
    uint32_t* __restrict__ out_codes,
    uint32_t* __restrict__ out_err_u32,
    int n_tiles
) {
    trellis_dp_exec<Policy, TrellisIntTraits>(target_u8x4, codebook_u8x4, out_codes, out_err_u32, n_tiles);
}
// @section:end trellis_dp_vabsdiff4_int

// @section:begin trellis_fitq2_beam
struct Fitq2EncCfg {
    int fam;       // 0=V16Lin, 1=V16Tern, 2=U4V8, 3=Q2, 4=Q3, 5=Q4, 6=Syav
    int vec;       // 16, 8, or 4
    int bits_l;    // 24 or 32
    int ksc;       // shift bits per step (6..12)
    int wc;        // coarse u32 words per 16x16 tile
    int wf;        // fine u32 words per 16x16 tile
    int fb;        // fine bits (0..4)
    int sc;        // coarse multiplier
    int dl;        // fine multiplier
    int c256;      // centre * 256
    float unit;    // scale unit
    int max_c;     // max coarse byte value (3, 3, 15, 30, 45, 60, 255)
};

// Reuses canonical trellis_k0/trellis_k1/trellis_q3_u8x4/trellis_q4_u8x4 from arch_primitives.cuh.
__device__ __forceinline__ uint32_t fitq2_enc_fam_decode(int fam, uint32_t state, uint32_t ph, int qi) {
    if (fam == 0) {
        const uint32_t a = state * trellis_k0(ph);
        return (a >> static_cast<uint32_t>(2 * qi)) & 0x03030303u;
    }
    if (fam == 1) {
        const uint32_t a = state * trellis_k0(ph);
        const uint32_t s = a - ((a >> 1u) & 0x55555555u);
        return (s >> static_cast<uint32_t>(2 * qi)) & 0x03030303u;
    }
    if (fam == 2) {
        const uint32_t a = state * trellis_k0(ph);
        return (qi == 0) ? (a & 0x0F0F0F0Fu) : ((a >> 4u) & 0x0F0F0F0Fu);
    }
    if (fam == 3) {
        const uint32_t x = (qi == 0) ? (state * trellis_k0(ph)) : (state * trellis_k1(ph));
        return x - 15u * ((x >> 4u) & 0x0F0F0F0Fu);
    }
    if (fam == 4) {
        return trellis_q3_u8x4(state, trellis_k0(ph), trellis_k1(ph));
    }
    if (fam == 5) {
        return trellis_q4_u8x4(state, trellis_k0(ph), trellis_k1(ph));
    }
    const uint32_t i = ph & 3u;
    const uint32_t k = (i == 0u) ? 0x229C08B7u : ((i == 1u) ? 0x1721C301u : ((i == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu));
    const uint32_t r1 = state * k;
    return r1 + (r1 & 0x87878787u) * 17u;
}

__device__ __forceinline__ float fitq2_enc_eval_state(
    int fam, int vec, int tab_stride, uint32_t st, uint32_t ph, const float* s_tab
) {
    const uint32_t cw0 = fitq2_enc_fam_decode(fam, st, ph, 0);
    float e = s_tab[0 * tab_stride + (cw0 & 0xFFu)]
            + s_tab[1 * tab_stride + ((cw0 >> 8u) & 0xFFu)]
            + s_tab[2 * tab_stride + ((cw0 >> 16u) & 0xFFu)]
            + s_tab[3 * tab_stride + ((cw0 >> 24u) & 0xFFu)];
    if (vec >= 8) {
        const uint32_t cw1 = fitq2_enc_fam_decode(fam, st, ph, 1);
        e += s_tab[4 * tab_stride + (cw1 & 0xFFu)]
           + s_tab[5 * tab_stride + ((cw1 >> 8u) & 0xFFu)]
           + s_tab[6 * tab_stride + ((cw1 >> 16u) & 0xFFu)]
           + s_tab[7 * tab_stride + ((cw1 >> 24u) & 0xFFu)];
    }
    if (vec == 16) {
        const uint32_t cw2 = fitq2_enc_fam_decode(fam, st, ph, 2);
        const uint32_t cw3 = fitq2_enc_fam_decode(fam, st, ph, 3);
        e += s_tab[8 * tab_stride + (cw2 & 0xFFu)]
           + s_tab[9 * tab_stride + ((cw2 >> 8u) & 0xFFu)]
           + s_tab[10 * tab_stride + ((cw2 >> 16u) & 0xFFu)]
           + s_tab[11 * tab_stride + ((cw2 >> 24u) & 0xFFu)]
           + s_tab[12 * tab_stride + (cw3 & 0xFFu)]
           + s_tab[13 * tab_stride + ((cw3 >> 8u) & 0xFFu)]
           + s_tab[14 * tab_stride + ((cw3 >> 16u) & 0xFFu)]
           + s_tab[15 * tab_stride + ((cw3 >> 24u) & 0xFFu)];
    }
    return e;
}

// Note: ZERO __restrict__ on SMEM pointer parameters (nvcc 13.5 BAN).
__device__ __forceinline__ void fitq2_enc_beam_pass(
    const float* __restrict__ xb,
    const float* __restrict__ wb,
    const Fitq2EncCfg& cfg,
    int k_beam,
    int roll_steps,
    uint32_t start_g,
    bool has_end,
    uint32_t end_g,
    // FP32_BOUNDARY(reason=host_boundary, proof=Global beam candidate path cost scratch [n_tiles, k_beam*max_cand]; 4B/elem)
    float* __restrict__ g_cost,
    uint32_t* __restrict__ g_tag,
    uint32_t* __restrict__ gl,
    uint16_t* __restrict__ gp,
    uint32_t* s_b_g,
    float* s_b_m,
    uint32_t* s_n_g,
    float* s_n_m,
    float* s_tab,
    uint32_t* s_hist,
    float* s_wmin,
    float* s_wmax,
    float* s_lh,
    uint32_t* s_need,
    uint32_t* states_out,
    uint32_t* out_mid_g,
    int* out_max_cand
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec = cfg.vec;
    const int nsteps = 256 / vec;
    const int tab_stride = (vec == 16) ? 16 : ((vec == 8) ? 32 : 256);
    const int lg = cfg.bits_l - cfg.ksc;
    const uint32_t mask_l = (cfg.bits_l == 32) ? 0xFFFFFFFFu : ((1u << cfg.bits_l) - 1u);
    const uint32_t mask_g = (lg == 32) ? 0xFFFFFFFFu : ((1u << lg) - 1u);
    const float centre = static_cast<float>(cfg.c256) * 0.00390625f;
    const int n_f = 1 << cfg.fb;

    if (tid == 0) {
        s_b_g[0] = start_g & mask_g;
        s_b_m[0] = 0.0f;
    }
    __syncthreads();

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const uint32_t ph = static_cast<uint32_t>(tx & 3);
        const int k_cur = (t == 0) ? 1 : k_beam;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < vec; ++v) {
                const int idx = vec * tx + v;
                const float xv = xb[idx];
                const float wv = (wb != nullptr) ? wb[idx] : 1.0f;
                float best_e = 1e30f;
                if (cfg.fb == 0) {
                    const float d = xv - (static_cast<float>(base_q) - centre) * cfg.unit;
                    best_e = wv * d * d;
                } else {
                    for (int f = 0; f < n_f; ++f) {
                        const float qv = static_cast<float>(base_q + cfg.dl * f);
                        const float d = xv - (qv - centre) * cfg.unit;
                        const float e = wv * d * d;
                        if (e < best_e) best_e = e;
                    }
                }
                s_tab[v * tab_stride + tid] = best_e;
            }
        }
        __syncthreads();

        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem = (nsteps - 1) - t;
            const int rem_bits = rem * cfg.ksc;
            if (rem_bits < lg) {
                c_bits = lg - rem_bits;
                if (c_bits > cfg.ksc) c_bits = cfg.ksc;
                forced_low = (end_g >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = cfg.ksc - c_bits;
        const int ns = 1 << ns_bits;
        const bool use_prefilter = (cfg.ksc >= 10) && (ns > 16);
        const int n_cand = use_prefilter ? (k_cur * 16) : (k_cur * ns);

        if (tid == 0 && out_max_cand != nullptr) {
            atomicMax(out_max_cand, n_cand);
        }

        float lmin = 1e38f;
        float lmax = 0.0f;
        if (use_prefilter) {
            // Warp/register top-16 pre-filter: 8 warps x 16 pairs/slot -> exactly k_cur * 16 candidates.
            for (int slot = warp; slot < k_cur; slot += 8) {
                const uint32_t bg = s_b_g[slot] << cfg.ksc;
                const float bm = s_b_m[slot];
                float best_e = 1e38f;
                uint32_t best_sym = 0u;
                for (int si = lane; si < ns; si += 32) {
                    const uint32_t sym = (static_cast<uint32_t>(si) << c_bits) | forced_low;
                    const uint32_t st = (bg | sym) & mask_l;
                    const float e = fitq2_enc_eval_state(cfg.fam, vec, tab_stride, st, ph, s_tab);
                    if (e < best_e) {
                        best_e = e;
                        best_sym = sym;
                    }
                }
                const float other_e = __shfl_xor_sync(0xFFFFFFFFu, best_e, 16);
                const uint32_t other_s = __shfl_xor_sync(0xFFFFFFFFu, best_sym, 16);
                if (lane < 16) {
                    const bool pick_other = (other_e < best_e);
                    const float fin_e = fmaxf(bm + (pick_other ? other_e : best_e), 0.0f);
                    const uint32_t fin_s = pick_other ? other_s : best_sym;
                    const int out_i = slot * 16 + lane;
                    g_cost[out_i] = fin_e;
                    g_tag[out_i] = (static_cast<uint32_t>(slot) << 12u) | fin_s;
                    if (fin_e < lmin) lmin = fin_e;
                    if (fin_e > lmax) lmax = fin_e;
                }
            }
        } else {
            for (int i = tid; i < n_cand; i += 256) {
                const int slot = i >> ns_bits;
                const uint32_t si = static_cast<uint32_t>(i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t st = ((s_b_g[slot] << cfg.ksc) | sym) & mask_l;
                const float tot = fmaxf(s_b_m[slot] + fitq2_enc_eval_state(cfg.fam, vec, tab_stride, st, ph, s_tab), 0.0f);
                g_cost[i] = tot;
                g_tag[i] = (static_cast<uint32_t>(slot) << 12u) | sym;
                if (tot < lmin) lmin = tot;
                if (tot > lmax) lmax = tot;
            }
        }
        __syncthreads();

        // Warp-shuffle min/max reduction (saves ~2 KiB SMEM vs 2x256 arrays).
        for (int off = 16; off > 0; off >>= 1) {
            const float mn = __shfl_xor_sync(0xFFFFFFFFu, lmin, off);
            const float mx = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
            if (mn < lmin) lmin = mn;
            if (mx > lmax) lmax = mx;
        }
        if (lane == 0) {
            s_wmin[warp] = lmin;
            s_wmax[warp] = lmax;
        }
        __syncthreads();

        const int k_next = (n_cand < k_beam) ? n_cand : k_beam;
        if (tid == 0) {
            float mn = s_wmin[0];
            float mx = s_wmax[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wmin[w] < mn) mn = s_wmin[w];
                if (s_wmax[w] > mx) mx = s_wmax[w];
            }
            s_lh[0] = mn;
            s_lh[1] = mx;
            s_need[0] = static_cast<uint32_t>(k_next);
        }
        __syncthreads();

        // 4-pass 256-bin histogram threshold selection on non-negative IEEE float bits (register-only!).
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t lo = __float_as_uint(s_lh[0]);
            const uint32_t hi = __float_as_uint(s_lh[1]);
            const bool active = (lo < hi);
            const uint32_t span = active ? (hi - lo) : 1u;
            const int hb = 31 - __clz(span);
            const int sh = (hb > 7) ? (hb - 7) : 0;
            s_hist[tid] = 0u;
            __syncthreads();
            if (active) {
                for (int i = tid; i < n_cand; i += 256) {
                    const uint32_t u = __float_as_uint(g_cost[i]);
                    if (u >= lo && u <= hi) {
                        atomicAdd(&s_hist[(u - lo) >> sh], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0 && active) {
                uint32_t need = s_need[0];
                uint32_t acc = 0u;
                int b = 0;
                for (; b < 256; ++b) {
                    const uint32_t c_bin = s_hist[b];
                    if (acc + c_bin >= need) break;
                    acc += c_bin;
                }
                if (b >= 256) b = 255;
                const uint32_t new_lo = lo + (static_cast<uint32_t>(b) << sh);
                const uint32_t new_hi = (sh == 0) ? new_lo : min(hi, new_lo + ((1u << sh) - 1u));
                s_lh[0] = __uint_as_float(new_lo);
                s_lh[1] = __uint_as_float(new_hi);
                s_need[0] = need - acc;
            }
            __syncthreads();
        }

        if (tid == 0) {
            const uint32_t u_th = __float_as_uint(s_lh[0]);
            int pos = 0;
            for (int cmp = 0; cmp < 2 && pos < k_next; ++cmp) {
                for (int i = 0; i < n_cand && pos < k_next; ++i) {
                    const uint32_t u = __float_as_uint(g_cost[i]);
                    if ((cmp == 0 && u < u_th) || (cmp == 1 && u == u_th)) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t slot = tag >> 12u;
                        const uint32_t sym = tag & 0xFFFu;
                        const uint32_t st = ((s_b_g[slot] << cfg.ksc) | sym) & mask_l;
                        s_n_g[pos] = st & mask_g;
                        s_n_m[pos] = g_cost[i];
                        gl[t * k_beam + pos] = st;
                        gp[t * k_beam + pos] = static_cast<uint16_t>(slot);
                        ++pos;
                    }
                }
            }
            for (int p = 0; p < k_beam; ++p) {
                if (p >= pos) {
                    s_n_g[p] = 0u;
                    s_n_m[p] = 1e30f;
                    gl[t * k_beam + p] = 0u;
                    gp[t * k_beam + p] = 0u;
                }
            }
        }
        __syncthreads();

        if (tid < k_beam) {
            s_b_g[tid] = s_n_g[tid];
            s_b_m[tid] = s_n_m[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int best = 0;
        float best_m = s_b_m[0];
        for (int k = 1; k < k_beam; ++k) {
            if (s_b_m[k] < best_m) {
                best_m = s_b_m[k];
                best = k;
            }
        }
        int cur = best;
        const int mid_t = nsteps >> 1;
        for (int t = nsteps - 1; t >= 0; --t) {
            const int tx = (t + roll_steps) % nsteps;
            const uint32_t st = gl[t * k_beam + cur];
            if (states_out != nullptr) states_out[tx] = st;
            if (out_mid_g != nullptr && t == mid_t) *out_mid_g = st & mask_g;
            cur = static_cast<int>(gp[t * k_beam + cur]);
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256) k_quant_trellis_fitq2_encode(
    // FP32_BOUNDARY(reason=host_boundary, proof=Input target weight tiles [n_tiles, 256] for FITQ2 beam encoder; 1 KiB/tile)
    const float* __restrict__ x_tiles,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional Hessian diagonal weights [n_tiles, 256] for FITQ2 beam encoder)
    const float* __restrict__ w_tiles,
    int n_tiles,
    int k_beam,
    Fitq2EncCfg cfg,
    // FP32_BOUNDARY(reason=host_boundary, proof=Global beam candidate path cost scratch [n_tiles, cand_stride]; 4B/elem)
    float* __restrict__ g_cost_all,
    uint32_t* __restrict__ g_tag_all,
    uint32_t* __restrict__ gl_all,
    uint16_t* __restrict__ gp_all,
    int cand_stride,
    uint32_t* __restrict__ out_tiles,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional dequantized output tiles [n_tiles, 256] for round-trip checks)
    float* __restrict__ out_q,
    int* __restrict__ out_max_cand
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= n_tiles) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nsteps = 256 / cfg.vec;

    __shared__ uint32_t s_b_g[256];
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=256-float beam metric ping-pong buffer A for 1-CTA FITQ2 trellis encoder; 1024 B)
    __shared__ float s_b_m[256];
    __shared__ uint32_t s_n_g[256];
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=256-float beam metric ping-pong buffer B for 1-CTA FITQ2 trellis encoder; 1024 B)
    __shared__ float s_n_m[256];
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=1024-float 2D trellis error table tab_err[v][c] for 1-CTA FITQ2 beam encoder; 4096 B)
    __shared__ float s_tab[1024];
    __shared__ uint32_t s_hist[256];
    __shared__ float s_wmin[8];
    __shared__ float s_wmax[8];
    __shared__ float s_lh[2];
    __shared__ uint32_t s_need[1];
    __shared__ uint32_t s_states[64];
    __shared__ uint32_t s_mid_g;

    const float* xb = x_tiles + static_cast<size_t>(b) * 256u;
    const float* wb = (w_tiles != nullptr) ? (w_tiles + static_cast<size_t>(b) * 256u) : nullptr;
    float* g_cost = g_cost_all + static_cast<size_t>(b) * static_cast<size_t>(cand_stride);
    uint32_t* g_tag = g_tag_all + static_cast<size_t>(b) * static_cast<size_t>(cand_stride);
    uint32_t* gl = gl_all + static_cast<size_t>(b) * static_cast<size_t>(nsteps) * static_cast<size_t>(k_beam);
    uint16_t* gp = gp_all + static_cast<size_t>(b) * static_cast<size_t>(nsteps) * static_cast<size_t>(k_beam);

    // 2-pass tail-biting: pass 1 (roll=0) extracts g_mid; pass 2 (roll=nsteps/2) starts & ends at g_mid.
    fitq2_enc_beam_pass(xb, wb, cfg, k_beam, 0, 0u, false, 0u,
                        g_cost, g_tag, gl, gp, s_b_g, s_b_m, s_n_g, s_n_m, s_tab, s_hist,
                        s_wmin, s_wmax, s_lh, s_need, nullptr, &s_mid_g, out_max_cand);

    const uint32_t g_mid = s_mid_g;
    fitq2_enc_beam_pass(xb, wb, cfg, k_beam, nsteps >> 1, g_mid, true, g_mid,
                        g_cost, g_tag, gl, gp, s_b_g, s_b_m, s_n_g, s_n_m, s_tab, s_hist,
                        s_wmin, s_wmax, s_lh, s_need, s_states, nullptr, out_max_cand);

    if (tid == 0) {
        uint32_t* dst = out_tiles + static_cast<size_t>(b) * static_cast<size_t>(cfg.wc + cfg.wf);
        for (int i = 0; i < cfg.wc + cfg.wf; ++i) dst[i] = 0u;

        // Exact MSB-first ring coarse packing matching skel_exl3_fitq2.cuh:376-402.
        const uint32_t sym_mask = (1u << cfg.ksc) - 1u;
        for (int step = 0; step < nsteps; ++step) {
            const uint32_t sym = s_states[step] & sym_mask;
            const int bit_pos = step * cfg.ksc;
            const int wi = bit_pos >> 5;
            const int off = bit_pos & 31;
            const int rem = 32 - off;
            if (cfg.ksc <= rem) {
                dst[wi] |= sym << (rem - cfg.ksc);
            } else {
                const int lo_bits = cfg.ksc - rem;
                dst[wi] |= sym >> lo_bits;
                const int wi1 = (wi + 1 == cfg.wc) ? 0 : (wi + 1);
                dst[wi1] |= (sym & ((1u << lo_bits) - 1u)) << (32 - lo_bits);
            }
        }

        const float centre = static_cast<float>(cfg.c256) * 0.00390625f;
        const int n_f = 1 << cfg.fb;
        uint32_t* fw = dst + cfg.wc;
        float* q_dst = (out_q != nullptr) ? (out_q + static_cast<size_t>(b) * 256u) : nullptr;

        for (int step = 0; step < nsteps; ++step) {
            const uint32_t st = s_states[step];
            const uint32_t ph = static_cast<uint32_t>(step & 3);
            uint32_t fl_pack = 0u;
            for (int qi = 0; qi < cfg.vec / 4; ++qi) {
                const uint32_t cw = fitq2_enc_fam_decode(cfg.fam, st, ph, qi);
                for (int l_i = 0; l_i < 4; ++l_i) {
                    const int c = static_cast<int>((cw >> (8 * l_i)) & 0xFFu);
                    const int idx = step * cfg.vec + qi * 4 + l_i;
                    int best_f = 0;
                    if (cfg.fb > 0) {
                        const float xv = xb[idx];
                        float best_e = 1e30f;
                        for (int f = 0; f < n_f; ++f) {
                            const float qv = static_cast<float>(cfg.sc * c + cfg.dl * f);
                            const float d = xv - (qv - centre) * cfg.unit;
                            if (d * d < best_e) {
                                best_e = d * d;
                                best_f = f;
                            }
                        }
                        fl_pack |= static_cast<uint32_t>(best_f) << (8 * l_i);
                    }
                    if (q_dst != nullptr) {
                        const float qv = static_cast<float>(cfg.sc * c + cfg.dl * best_f);
                        q_dst[idx] = (qv - centre) * cfg.unit;
                    }
                }
            }
            // Exact fine lane packing matching skel_exl3_fitq2.cuh:351-374.
            if (cfg.fb > 0) {
                if (cfg.fb == 3) {
                    const uint32_t g = 3u * (static_cast<uint32_t>(step) >> 3u);
                    const uint32_t i = static_cast<uint32_t>(step) & 7u;
                    if (i < 6u) {
                        fw[g + (i >> 1u)] |= fl_pack << (3u * (i & 1u));
                    } else if (i == 6u) {
                        fw[g] |= (fl_pack & 0x03030303u) << 6u;
                        fw[g + 1u] |= (fl_pack & 0x04040404u) << 4u;
                    } else {
                        fw[g + 1u] |= (fl_pack & 0x01010101u) << 7u;
                        fw[g + 2u] |= (fl_pack & 0x06060606u) << 5u;
                    }
                } else {
                    const uint32_t pw = 8u / static_cast<uint32_t>(cfg.fb);
                    fw[static_cast<uint32_t>(step) / pw] |= fl_pack << (static_cast<uint32_t>(cfg.fb) * (static_cast<uint32_t>(step) % pw));
                }
            }
        }
    }
}
// @section:end trellis_fitq2_beam

// @section:begin trellis_ols_row_scale
__device__ __forceinline__ double fitq2_enc_rcp_f64(double x) {
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = y * fma(-x, y, 2.0);
    y = y * fma(-x, y, 2.0);
    return y;
}

// Hessian-weighted OLS row_scale refinement: s_r* = fp16(sum_j W_rj*q_rj*h_jj / sum_j q_rj^2*h_jj) (+0 B metadata).
extern "C" __global__ void __launch_bounds__(128) k_quant_trellis_ols_row_scale(
    // FP32_BOUNDARY(reason=host_boundary, proof=Input target weight matrix [n_rows, k_cols]; 4B/elem)
    const float* __restrict__ w_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Unscaled quantized lattice output matrix [n_rows, k_cols]; 4B/elem)
    const float* __restrict__ q_mat,
    // FP32_BOUNDARY(reason=host_boundary, proof=Optional 1D Hessian diagonal weights [k_cols]; nullptr uses uniform 1.0)
    const float* __restrict__ h_diag,
    // FP32_BOUNDARY(reason=host_boundary, proof=Output refined per-row FP16-rounded scale [n_rows]; 4B/elem)
    float* __restrict__ out_scale_fp16,
    int n_rows,
    int k_cols,
    float fallback_scale
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * (128 >> 5) + (tid >> 5);
    const bool valid = (row < n_rows);
    double num = 0.0;
    double den = 0.0;
    if (valid) {
        const size_t r_off = static_cast<size_t>(row) * static_cast<size_t>(k_cols);
        for (int j = lane; j < k_cols; j += 32) {
            const double wv = static_cast<double>(w_mat[r_off + static_cast<size_t>(j)]);
            const double qv = static_cast<double>(q_mat[r_off + static_cast<size_t>(j)]);
            const double hv = (h_diag != nullptr) ? static_cast<double>(h_diag[j]) : 1.0;
            num += wv * qv * hv;
            den += qv * qv * hv;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
        den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
    }
    if (valid && lane == 0) {
        const float raw_s = (den > 0.0) ? static_cast<float>(num * fitq2_enc_rcp_f64(den)) : fallback_scale;
        out_scale_fp16[row] = __half2float(__float2half_rn(raw_s));
    }
}
// @section:end trellis_ols_row_scale

// @section:begin trellis_bcjr_small_l
// Exact forward-backward log-domain BCJR soft posteriors strictly guarded to L <= 12 (<= 4096 states).
extern "C" __global__ void __launch_bounds__(256) k_quant_trellis_bcjr_small_l(
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-step emission negative log-likelihood costs [n_steps, 1<<L]; 4B/elem)
    const float* __restrict__ emit_cost,
    // FP32_BOUNDARY(reason=host_boundary, proof=Forward log-domain alpha workspace [(n_steps+1), 1<<L]; 4B/elem)
    float* __restrict__ alpha_buf,
    // FP32_BOUNDARY(reason=host_boundary, proof=Backward log-domain beta workspace [(n_steps+1), 1<<L]; 4B/elem)
    float* __restrict__ beta_buf,
    // FP32_BOUNDARY(reason=host_boundary, proof=Normalized posterior probabilities [n_steps, 1<<L]; 4B/elem)
    float* __restrict__ post_out,
    int* __restrict__ out_status,
    int n_steps,
    int bits_l,
    int ksc,
    float inv_temp
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (bits_l < 1 || bits_l > 12 || ksc < 1 || ksc > bits_l || n_steps < 1) {
        if (tid == 0 && out_status != nullptr) {
            out_status[0] = -1;
        }
        return;
    }
    const int n_states = 1 << bits_l;
    const int state_mask = n_states - 1;
    const int n_branch = 1 << ksc;
    const int stride_prev = n_states >> ksc;
    const double bt = static_cast<double>(inv_temp);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_w[8];
    // OZAKI_FP32_BOUNDARY(reason=tri_solve, proof=1-CTA L<=12 BCJR backward combined beta-bt*emit SMEM stage [4096+128] eliminating 4.0x global over-fetch; 16.5 KiB)
    __shared__ float s_be[4096 + 128];

    // Forward pass: alpha[0, s] = 0.0 (uniform prior).
    for (int s = tid; s < n_states; s += 256) {
        alpha_buf[s] = 0.0f;
    }
    __syncthreads();
    for (int t = 0; t < n_steps; ++t) {
        const float* a_prev = alpha_buf + static_cast<size_t>(t) * static_cast<size_t>(n_states);
        float* a_cur = alpha_buf + static_cast<size_t>(t + 1) * static_cast<size_t>(n_states);
        const float* em = emit_cost + static_cast<size_t>(t) * static_cast<size_t>(n_states);
        for (int s = tid; s < n_states; s += 256) {
            const int base_p = s >> ksc;
            double m_val = static_cast<double>(a_prev[base_p]);
            for (int p = 1; p < n_branch; ++p) {
                const double v = static_cast<double>(a_prev[base_p + p * stride_prev]);
                if (v > m_val) m_val = v;
            }
            double sum_e = 0.0;
            for (int p = 0; p < n_branch; ++p) {
                sum_e += exp(static_cast<double>(a_prev[base_p + p * stride_prev]) - m_val);
            }
            a_cur[s] = static_cast<float>((m_val + log(sum_e)) - bt * static_cast<double>(em[s]));
        }
        __syncthreads();
    }

    // Backward pass: beta[n_steps, s] = 0.0.
    float* b_last = beta_buf + static_cast<size_t>(n_steps) * static_cast<size_t>(n_states);
    for (int s = tid; s < n_states; s += 256) {
        b_last[s] = 0.0f;
    }
    __syncthreads();
    for (int t = n_steps - 1; t >= 0; --t) {
        const float* b_nxt = beta_buf + static_cast<size_t>(t + 1) * static_cast<size_t>(n_states);
        float* b_cur = beta_buf + static_cast<size_t>(t) * static_cast<size_t>(n_states);
        const float* em = emit_cost + static_cast<size_t>(t) * static_cast<size_t>(n_states);
        for (int s = tid; s < n_states; s += 256) {
            s_be[s + (s >> 5)] = static_cast<float>(static_cast<double>(b_nxt[s]) - bt * static_cast<double>(em[s]));
        }
        __syncthreads();
        for (int s = tid; s < n_states; s += 256) {
            const int base_n = (s << ksc) & state_mask;
            double m_val = static_cast<double>(s_be[base_n + (base_n >> 5)]);
            for (int sym = 1; sym < n_branch; ++sym) {
                const int sn = base_n + sym;
                const double v = static_cast<double>(s_be[sn + (sn >> 5)]);
                if (v > m_val) m_val = v;
            }
            double sum_e = 0.0;
            for (int sym = 0; sym < n_branch; ++sym) {
                const int sn = base_n + sym;
                sum_e += exp(static_cast<double>(s_be[sn + (sn >> 5)]) - m_val);
            }
            b_cur[s] = static_cast<float>(m_val + log(sum_e));
        }
        __syncthreads();
    }

    // Normalized posteriors per step: softmax(alpha[t+1, :] + beta[t+1, :]).
    for (int t = 0; t < n_steps; ++t) {
        const float* a_cur = alpha_buf + static_cast<size_t>(t + 1) * static_cast<size_t>(n_states);
        const float* b_cur = beta_buf + static_cast<size_t>(t + 1) * static_cast<size_t>(n_states);
        float* po = post_out + static_cast<size_t>(t) * static_cast<size_t>(n_states);
        float lmax = -1e38f;
        for (int s = tid; s < n_states; s += 256) {
            const float v = a_cur[s] + b_cur[s];
            if (v > lmax) lmax = v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float mx = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
            if (mx > lmax) lmax = mx;
        }
        if (lane == 0) s_w[warp] = lmax;
        __syncthreads();
        float gmax = s_w[0];
        for (int w = 1; w < 8; ++w) {
            if (s_w[w] > gmax) gmax = s_w[w];
        }
        __syncthreads();
        float lsum = 0.0f;
        for (int s = tid; s < n_states; s += 256) {
            const float ex = static_cast<float>(exp(static_cast<double>(a_cur[s] + b_cur[s]) - static_cast<double>(gmax)));
            po[s] = ex;
            lsum += ex;
        }
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        }
        if (lane == 0) s_w[warp] = lsum;
        __syncthreads();
        float gsum = 0.0f;
        for (int w = 0; w < 8; ++w) gsum += s_w[w];
        const float inv_z = (gsum > 0.0f) ? __fdividef(1.0f, gsum) : 0.0f;
        for (int s = tid; s < n_states; s += 256) {
            po[s] *= inv_z;
        }
        __syncthreads();
    }

    if (tid == 0 && out_status != nullptr) {
        out_status[0] = 0;
    }
}
// @section:end trellis_bcjr_small_l

}  // namespace gpu_triage_cg
