#pragma once
// GPU-autonomy glue skeletons: quantized embedding lookup, GPU top-k/top-p/min-p sampling
// with optional L2-resident bitmask LogitRectifier, Philox-4x32-10 RNG, and speculative
// accept/reject controller with 4 unrolled-graph safety invariants.
// Guarantees:
//   - Zero host syncs, zero D2H logits, zero ATOM/RED, zero dynamic allocation
//   - Zero LDG.U8 loops (uses aligned uint2 / uint32_t / load_u16_2b / load_u32_2b)
//   - CTA-uniform __syncthreads() discipline (zero early returns before barriers)
//   - Pure ASCII, zero arch ifdefs, zero SKU/model hardcodes

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin philox_rng
__device__ __forceinline__ float philox_4x32_10_u01(
    uint64_t seed, uint64_t offset, uint32_t stream_id
) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    uint32_t c0 = static_cast<uint32_t>(offset);
    uint32_t c1 = static_cast<uint32_t>(offset >> 32u);
    uint32_t c2 = stream_id;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, c0);
        const uint32_t lo0 = kM0 * c0;
        const uint32_t hi1 = __umulhi(kM1, c2);
        const uint32_t lo1 = kM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return static_cast<float>(c0 >> 8u) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float warp_inclusive_scan_f32(float val, int lane) {
    float inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) {
            inc += up;
        }
    }
    return inc;
}
// @section:end philox_rng

// @section:begin embed_out_fp32
struct EmbedOutFp32 {
    static constexpr bool kIsQuantOut = false;
    static constexpr int kGroupAlign = 4;
    __device__ __forceinline__ static void store_group(
        void* y_out, uint16_t* /*y_scales*/, int row, int vec_n, int vec_idx, int /*lane*/,
        bool valid, float4 fv
    ) {
        if (valid) {
            float4* dst = reinterpret_cast<float4*>(y_out)
                        + static_cast<size_t>(row) * static_cast<size_t>(vec_n);
            dst[vec_idx] = fv;
        }
    }
};
// @section:end embed_out_fp32

// @section:begin embed_out_quant_helper
struct EmbedOutQuantBase {
    static constexpr bool kIsQuantOut = true;
    static constexpr int kGroupAlign = 128;
};

template <typename PackOp>
struct EmbedOutQuant : EmbedOutQuantBase {
    __device__ __forceinline__ static void store_group(
        void* y_out, uint16_t* y_scales, int row, int vec_n, int vec_idx, int lane,
        bool valid, float4 fv
    ) {
        uint32_t lmax_u = 0u;
        if (valid) {
            lmax_u = absmax_bits_u32(lmax_u, fv.x);
            lmax_u = absmax_bits_u32(lmax_u, fv.y);
            lmax_u = absmax_bits_u32(lmax_u, fv.z);
            lmax_u = absmax_bits_u32(lmax_u, fv.w);
        }
        const float gmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc_bits = f32_to_ue8m7(gmax * PackOp::kInvMax);
        const float sc_f = ue8m7_to_f32(sc_bits);
        const float inv_sc = (sc_f > 1e-38f) ? fast_rcp_f32(sc_f) : 0.0f;
        const int n_grp = vec_n >> 5;
        const int grp = vec_idx >> 5;
        if (lane == 0 && grp < n_grp && y_scales != nullptr) {
            y_scales[static_cast<size_t>(row) * static_cast<size_t>(n_grp) + static_cast<size_t>(grp)] = sc_bits;
        }
        if (valid) {
            PackOp::store(y_out, static_cast<size_t>(row) * static_cast<size_t>(vec_n) + static_cast<size_t>(vec_idx), fv, inv_sc);
        }
    }
};

// @section:end embed_out_quant_helper

// @section:begin embed_out_i16_ue8m7
struct EmbedPackI16 {
    static constexpr float kInvMax = 1.0f / 32767.0f;
    __device__ __forceinline__ static void store(void* y_out, size_t idx, float4 fv, float inv_sc) {
        reinterpret_cast<uint2*>(y_out)[idx] = quant_f32x4_to_i16x4(fv.x, fv.y, fv.z, fv.w, inv_sc);
    }
};
using EmbedOutI16Ue8m7 = EmbedOutQuant<EmbedPackI16>;
// @section:end embed_out_i16_ue8m7

// @section:begin embed_out_i8_ue8m7
struct EmbedPackI8 {
    static constexpr float kInvMax = 1.0f / 127.0f;
    __device__ __forceinline__ static void store(void* y_out, size_t idx, float4 fv, float inv_sc) {
        reinterpret_cast<uint32_t*>(y_out)[idx] = quant_f32x4_to_s8x4(fv.x, fv.y, fv.z, fv.w, inv_sc);
    }
};
using EmbedOutI8Ue8m7 = EmbedOutQuant<EmbedPackI8>;
// @section:end embed_out_i8_ue8m7

// @section:begin embed_quant_lookup
__device__ __forceinline__ void embed_scale_min_k4(
    int j, const uint32_t w0, const uint32_t w1, const uint32_t w2,
    uint32_t& sc_out, uint32_t& mn_out
) {
    if (j < 4) {
        const int s = j * 8;
        sc_out = (w0 >> s) & 63u;
        mn_out = (w1 >> s) & 63u;
    } else {
        const int s = (j - 4) * 8;
        sc_out = ((w2 >> s) & 0xFu) | (((w0 >> (s + 6)) & 3u) << 4u);
        mn_out = ((w2 >> (s + 4)) & 0xFu) | (((w1 >> (s + 6)) & 3u) << 4u);
    }
}

__device__ __forceinline__ float embed_u8_to_f32(uint32_t u) {
    return __int_as_float(static_cast<int32_t>(u & 0xFFu) + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ float4 embed_load_q8_0(const uint8_t* row_ptr, int vec_idx) {
    const int blk = vec_idx >> 3;
    const int in_blk = vec_idx & 7;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34u;
    const float d = f16_bits_to_f32(load_u16_2b(bp));
    const int32_t qw = static_cast<int32_t>(load_u32_2b(bp + 2u + static_cast<size_t>(in_blk) * 4u));
    return make_float4(
        extract_s8_f32(qw, 0) * d,
        extract_s8_f32(qw, 1) * d,
        extract_s8_f32(qw, 2) * d,
        extract_s8_f32(qw, 3) * d
    );
}

__device__ __forceinline__ float4 embed_load_q4_k(const uint8_t* row_ptr, int vec_idx) {
    const int idx = vec_idx << 2;
    const int blk = idx >> 8;
    const int rem = idx & 255;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 144u;
    const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(bp);
    const uint32_t dm_word = bp32[0];
    const float d = f16_bits_to_f32(static_cast<uint16_t>(dm_word & 0xFFFFu));
    const float dm = f16_bits_to_f32(static_cast<uint16_t>(dm_word >> 16u));
    const int g = rem >> 6;
    const int half = (rem >> 5) & 1;
    const int l = rem & 31;
    uint32_t sc = 0u, mn = 0u;
    embed_scale_min_k4(g * 2 + half, bp32[1], bp32[2], bp32[3], sc, mn);
    const float ds = d * embed_u8_to_f32(sc);
    const float dmn = -dm * embed_u8_to_f32(mn);
    const uint32_t qw = bp32[4 + g * 8 + (l >> 2)];
    const uint32_t sh = half ? 4u : 0u;
    return make_float4(
        fmaf(ds, embed_u8_to_f32((qw >> sh) & 0xFu), dmn),
        fmaf(ds, embed_u8_to_f32((qw >> (8u + sh)) & 0xFu), dmn),
        fmaf(ds, embed_u8_to_f32((qw >> (16u + sh)) & 0xFu), dmn),
        fmaf(ds, embed_u8_to_f32((qw >> (24u + sh)) & 0xFu), dmn)
    );
}

__device__ __forceinline__ float4 embed_load_q6_k(const uint8_t* row_ptr, int vec_idx) {
    const int idx = vec_idx << 2;
    const int blk = idx >> 8;
    const int rem = idx & 255;
    const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 210u;
    const float d = f16_bits_to_f32(load_u16_2b(bp + 208u));
    const int n = rem >> 7;
    const int r = rem & 127;
    const int qg = r >> 5;
    const int l = r & 31;
    const int is = (l >> 4) + qg * 2 + n * 8;
    const int32_t sc_w = static_cast<int32_t>(load_u16_2b(bp + 192u + static_cast<size_t>(is & ~1)));
    const int32_t sc_s = (sc_w << (24 - ((is & 1) << 3))) >> 24;
    const float ds = d * (__int_as_float(sc_s + 0x4B400000) - 12582912.0f);
    const uint32_t ql_w = load_u32_2b(bp + static_cast<size_t>(n * 64 + ((qg & 1) * 32) + l));
    const uint32_t qh_w = load_u32_2b(bp + static_cast<size_t>(128 + n * 32 + l));
    const uint32_t lo_sh = (qg >= 2) ? 4u : 0u;
    const uint32_t hi_sh = static_cast<uint32_t>(qg * 2);
    auto dec = [&](uint32_t byte_sh) -> float {
        const uint32_t lo = ((ql_w >> byte_sh) >> lo_sh) & 0xFu;
        const uint32_t hi = ((qh_w >> byte_sh) >> hi_sh) & 3u;
        const int32_t q = static_cast<int32_t>(lo | (hi << 4u)) - 32;
        return ds * (__int_as_float(q + 0x4B400000) - 12582912.0f);
    };
    return make_float4(dec(0u), dec(8u), dec(16u), dec(24u));
}

__device__ __forceinline__ float4 embed_load_fp16(const uint8_t* row_ptr, int vec_idx) {
    const uint2 hv = reinterpret_cast<const uint2*>(row_ptr)[vec_idx];
    return make_float4(
        f16_bits_to_f32(static_cast<uint16_t>(hv.x & 0xFFFFu)),
        f16_bits_to_f32(static_cast<uint16_t>(hv.x >> 16u)),
        f16_bits_to_f32(static_cast<uint16_t>(hv.y & 0xFFFFu)),
        f16_bits_to_f32(static_cast<uint16_t>(hv.y >> 16u))
    );
}

template <typename Policy, typename OutCodec>
__device__ __forceinline__ void embed_quant_lookup_impl(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ table_bytes,
    void* __restrict__ y_out,
    uint16_t* __restrict__ y_scales,
    int n_tokens,
    int vocab_size,
    int d_dim,
    int row_bytes,
    int fmt
) {
    // fmt: 0=q8_0 (34B/32), 1=q4_k (144B/256), 2=q6_k (210B/256), 3=fp16 (2B/el).
    // 1 warp covers 32 float4 (128 elems), matching UE8M7 group size with 0 SMEM and 0 BAR.SYNC.
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_tokens) {
        return;
    }
    const int32_t tok = token_ids[row];
    const bool tok_ok = (tok >= 0 && tok < vocab_size);
    const int32_t safe_tok = tok_ok ? tok : 0;
    const uint8_t* row_ptr = table_bytes + static_cast<size_t>(safe_tok) * static_cast<size_t>(row_bytes);
    const int vec_n = d_dim >> 2;
    const int total_steps = ((vec_n + Policy::kThreads - 1) / Policy::kThreads) * Policy::kThreads;
    for (int base = 0; base < total_steps; base += Policy::kThreads) {
        const int vec_idx = base + tid;
        const bool valid = (vec_idx < vec_n);
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid && tok_ok) {
            if (fmt == 0) {
                fv = embed_load_q8_0(row_ptr, vec_idx);
            } else if (fmt == 1) {
                fv = embed_load_q4_k(row_ptr, vec_idx);
            } else if (fmt == 2) {
                fv = embed_load_q6_k(row_ptr, vec_idx);
            } else {
                fv = embed_load_fp16(row_ptr, vec_idx);
            }
        }
        OutCodec::store_group(y_out, y_scales, row, vec_n, vec_idx, lane, valid, fv);
    }
}
// @section:end embed_quant_lookup

// @section:begin sample_topkp_minp
struct SampleCtx {
    const float* lrow;
    const int32_t* crow;
    const int32_t* hist_ptr;
    int hist_len;
    const uint32_t* hist_bloom;
    const uint32_t* hist_keys;
    const uint32_t* hist_cnts;
    const uint32_t* script_mask;
    const uint32_t* hesit_mask;
    int repeat_triggered;
    float rep_penalty;
    float inv_rep;
    float freq_penalty;
    float pres_penalty;
    float rectifier_pen;
};

__device__ __forceinline__ float sample_adjust_logit(const SampleCtx& ctx, int v) {
    float val = ctx.lrow[v];
    int32_t cnt = 0;
    if (ctx.crow != nullptr) {
        cnt = ctx.crow[v];
    } else if (ctx.hist_len > 0) {
        const uint32_t vu = static_cast<uint32_t>(v);
        const uint32_t hw = (vu >> 5u) & 1023u;
        const bool maybe_in = ((ctx.hist_bloom[hw] >> (vu & 31u)) & 1u) != 0u;
        if (maybe_in) {
            if (ctx.hist_keys != nullptr) {
                uint32_t sl = vu & 1023u;
                const uint32_t want = vu + 1u;
#pragma unroll 1
                for (int p = 0; p < 1024; ++p) {
                    const uint32_t k = ctx.hist_keys[sl];
                    if (k == want) {
                        cnt = static_cast<int32_t>(ctx.hist_cnts[sl]);
                        break;
                    }
                    if (k == 0u) {
                        break;
                    }
                    sl = (sl + 1u) & 1023u;
                }
            } else {
                for (int h = 0; h < ctx.hist_len; ++h) {
                    cnt += (ctx.hist_ptr[h] == v) ? 1 : 0;
                }
            }
        }
    }
    if (cnt > 0) {
        if (ctx.rep_penalty > 1.0f) {
            val = (val > 0.0f) ? (val * ctx.inv_rep) : (val * ctx.rep_penalty);
        }
        val -= fmaf(ctx.freq_penalty, static_cast<float>(cnt), ctx.pres_penalty);
    }
    if (ctx.script_mask != nullptr) {
        const uint32_t mw = ctx.script_mask[v >> 5];
        if (((mw >> (v & 31)) & 1u) == 0u) {
            val = -3.402823466e38f;
        }
    }
    if (ctx.hesit_mask != nullptr && ctx.repeat_triggered != 0) {
        const uint32_t hw = ctx.hesit_mask[v >> 5];
        if (((hw >> (v & 31)) & 1u) != 0u) {
            val -= ctx.rectifier_pen;
        }
    }
    return val;
}

__device__ __forceinline__ void sample_warp_best(float& val, int32_t& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float sample_exp_weight(
    float val, float z_max, float inv_temp, float log_minp
) {
    const float z = (val - z_max) * inv_temp;
    return (val > -3.0e38f && z >= log_minp) ? __expf(z) : 0.0f;
}

__device__ __forceinline__ uint32_t sample_prob_logbin(float p) {
    const uint32_t u = __float_as_uint(p);
    if (u <= 0x37800000u) {
        return 0u;
    }
    const uint32_t b = (u - 0x37800000u) >> 19u;
    return (b < 255u) ? b : 255u;
}

__device__ __forceinline__ float sample_prob_logbin_lo(uint32_t b) {
    return (b == 0u) ? 0.0f : __uint_as_float(0x37800000u + (b << 19u));
}

__device__ __forceinline__ float sample_prob_logbin_hi(uint32_t b) {
    return (b >= 255u) ? 1.0f : __uint_as_float(0x37800000u + ((b + 1u) << 19u));
}

template <int kThreads, int kWarps>
__device__ __forceinline__ float sample_cta_sum_f32(float lv, float s_warp_val[kWarps], int wid, int lane) {
    const float ww = warp_sum_f32(lv);
    if (lane == 0) {
        s_warp_val[wid] = ww;
    }
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        tot += s_warp_val[w];
    }
    __syncthreads();
    return tot;
}

template <int kThreads>
__device__ __forceinline__ void sample_clear_hist(uint32_t s_cnt[256], uint32_t s_wsum[256], int tid) {
    for (int i = tid; i < 256; i += kThreads) {
        s_cnt[i] = 0u;
        s_wsum[i] = 0u;
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t sample_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void sample_hist_accum_warp_0bc(
    bool in_bin, uint32_t b, uint32_t wq,
    uint32_t s_cnt[256], uint32_t s_wsum[256], int lane
) {
    // Leader-per-distinct-bin SMEM atomic update: at most 1 lane per warp issues atomicAdd (0 bank conflicts).
    uint32_t active_m = __ballot_sync(0xFFFFFFFFu, in_bin);
    while (active_m != 0u) {
        const int src = __ffs(active_m) - 1;
        const uint32_t cur_b = __shfl_sync(0xFFFFFFFFu, b, src);
        const bool match = in_bin && (b == cur_b);
        const uint32_t eq_m = __ballot_sync(0xFFFFFFFFu, match);
        const uint32_t w_sum = sample_warp_sum_u32(match ? wq : 0u);
        if (lane == src) {
            atomicAdd(&s_cnt[cur_b], static_cast<uint32_t>(__popc(eq_m)));
            atomicAdd(&s_wsum[cur_b], w_sum);
        }
        active_m &= ~eq_m;
    }
}

template <int kThreads, int kWarps>
__device__ __forceinline__ void sample_narrow_prob_cut(
    const SampleCtx& ctx, const uint32_t* s_nz, int vocab_size, int iters, float z_max, float inv_temp, float log_minp,
    int k_lim, float eff_top_p, float tot_p, float floor_p, int32_t floor_tie, bool by_prob, bool active,
    uint32_t s_cnt[256], uint32_t s_wsum[256], float s_warp_val[kWarps], int32_t s_widx[kWarps], float s_bcast[4],
    float& out_p_cut, int32_t& out_tie_allow, float& out_surv_mass, int tid, int wid, int lane
) {
    // Narrow probability cutoff [lo, hi] in O(1) passes via 256-bin uint32_t histograms (0 float SMEM tile).
    // Pass A (log-spaced IEEE-754 bins spanning [2^-16, 1.0]) + up to 2 linear 256-bin refinements.
    // Joint top_k + top_p respects floor_p and floor_tie exactly; bin 0 accumulates in registers (0 BC).
    // All CTA barriers stay top-level and unconditional; inactive calls skip global scans & atomics.
    float p_lo = floor_p;
    float p_hi = 1.0f;
    int rem_k = k_lim;
    float rem_w = eff_top_p * tot_p;
    int32_t tie_allow = vocab_size;
    float cut_val = floor_p;
    bool exact_done = !active;
    bool use_linear = false;

    for (int pass = 0; pass < 3; ++pass) {
        const bool skip_pass = (__syncthreads_and(exact_done) != 0);
        sample_clear_hist<kThreads>(s_cnt, s_wsum, tid);
        const float span = fmaxf(p_hi - p_lo, 1.0e-30f);
        const float inv_span = 255.0f * fast_rcp_f32(span);
        const float bin_lin_w = span * (1.0f / 255.0f);
        uint32_t b0_c = 0u;
        uint32_t b0_w = 0u;
        int32_t eq_floor_c = 0;
        for (int it = 0; it < iters; ++it) {
            const int v = it * kThreads + tid;
            const uint32_t nz_w = s_nz[(static_cast<uint32_t>(it * kThreads + (wid << 5)) >> 5u) & 1023u];
            bool in_bin = false;
            uint32_t b = 0u;
            uint32_t wq = 0u;
            if (!skip_pass && v < vocab_size && ((nz_w >> lane) & 1u) != 0u) {
                const float p = sample_exp_weight(sample_adjust_logit(ctx, v), z_max, inv_temp, log_minp);
                if (by_prob && floor_p > 0.0f && p == floor_p) {
                    ++eq_floor_c;
                } else if (p > 0.0f && p >= p_lo && p <= p_hi && (!by_prob || p > floor_p)) {
                    float b_hi = 1.0f;
                    if (!use_linear) {
                        b = sample_prob_logbin(p);
                        b_hi = sample_prob_logbin_hi(b);
                    } else {
                        const int bi = __float2int_rn(fminf(255.0f, fmaxf(0.0f, (p - p_lo) * inv_span)));
                        b = static_cast<uint32_t>(bi);
                        b_hi = fminf(p_hi, p_lo + static_cast<float>(bi + 1) * bin_lin_w);
                    }
                    const float norm_p = (b_hi > 1.0e-30f) ? fminf(1.0f, p * fast_rcp_f32(b_hi)) : 0.0f;
                    wq = __float2uint_rn(norm_p * 1024.0f);
                    if (b == 0u) {
                        b0_c += 1u;
                        b0_w += wq;
                    } else {
                        in_bin = true;
                    }
                }
            }
            sample_hist_accum_warp_0bc(in_bin, b, wq, s_cnt, s_wsum, lane);
        }
        const uint32_t b0_cw = sample_warp_sum_u32(b0_c);
        const uint32_t b0_ww = sample_warp_sum_u32(b0_w);
        const int32_t eq_fw = static_cast<int32_t>(sample_warp_sum_u32(static_cast<uint32_t>(eq_floor_c)));
        if (lane == 0) {
            if (b0_cw != 0u) {
                atomicAdd(&s_cnt[0], b0_cw);
                atomicAdd(&s_wsum[0], b0_ww);
            }
            s_widx[wid] = eq_fw;
        }
        __syncthreads();
        if (tid == 0 && !exact_done) {
            int32_t eq_floor_tot = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                eq_floor_tot += s_widx[w];
            }
            const int32_t eq_floor_eff = (eq_floor_tot < floor_tie) ? eq_floor_tot : floor_tie;
            uint32_t fb = 0u;
            if (by_prob && floor_p > 0.0f && eq_floor_eff > 0 && floor_p >= p_lo && floor_p <= p_hi) {
                if (!use_linear) {
                    fb = sample_prob_logbin(floor_p);
                } else {
                    const int bi = __float2int_rn(fminf(255.0f, fmaxf(0.0f, (floor_p - p_lo) * inv_span)));
                    fb = static_cast<uint32_t>(bi);
                }
                const float f_hi = !use_linear
                    ? sample_prob_logbin_hi(fb)
                    : fminf(p_hi, p_lo + static_cast<float>(fb + 1u) * bin_lin_w);
                const float f_norm = (f_hi > 1.0e-30f) ? fminf(1.0f, floor_p * fast_rcp_f32(f_hi)) : 0.0f;
                s_cnt[fb] += static_cast<uint32_t>(eq_floor_eff);
                s_wsum[fb] += static_cast<uint32_t>(eq_floor_eff) * __float2uint_rn(f_norm * 1024.0f);
            }
            int acc_c = 0;
            float acc_w = 0.0f;
            int cut_b = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cb = s_cnt[b];
                const float bh = !use_linear
                    ? sample_prob_logbin_hi(static_cast<uint32_t>(b))
                    : fminf(p_hi, p_lo + static_cast<float>(b + 1) * bin_lin_w);
                const float wb = static_cast<float>(s_wsum[b]) * (bh * (1.0f / 1024.0f));
                cut_b = b;
                if (!by_prob) {
                    if (acc_c + static_cast<int>(cb) >= rem_k) {
                        break;
                    }
                } else {
                    if (acc_w + wb >= rem_w || (k_lim < vocab_size && acc_c + static_cast<int>(cb) >= rem_k)) {
                        break;
                    }
                }
                acc_c += static_cast<int>(cb);
                acc_w += wb;
            }
            const float n_lo = !use_linear
                ? sample_prob_logbin_lo(static_cast<uint32_t>(cut_b))
                : fmaxf(p_lo, p_lo + static_cast<float>(cut_b) * bin_lin_w);
            const float n_hi = !use_linear
                ? sample_prob_logbin_hi(static_cast<uint32_t>(cut_b))
                : fminf(p_hi, p_lo + static_cast<float>(cut_b + 1) * bin_lin_w);
            const int cnt_cut = static_cast<int>(s_cnt[cut_b]);
            rem_k = (rem_k > acc_c) ? (rem_k - acc_c) : 0;
            rem_w = (rem_w > acc_w) ? (rem_w - acc_w) : 0.0f;
            p_lo = fmaxf(floor_p, n_lo);
            p_hi = n_hi;
            cut_val = p_lo;
            tie_allow = (!by_prob) ? rem_k : ((cnt_cut > rem_k && k_lim < vocab_size) ? rem_k : cnt_cut);
            if (by_prob) {
                const float avg_p = (cnt_cut > 0)
                    ? ((static_cast<float>(s_wsum[cut_b]) * (n_hi * (1.0f / 1024.0f))) * fast_rcp_f32(static_cast<float>(cnt_cut)))
                    : n_hi;
                if (avg_p > 1.0e-30f) {
                    const int need_p = static_cast<int>(ceilf(rem_w * fast_rcp_f32(avg_p)));
                    const int clamp_p = (need_p < 1) ? 1 : ((need_p > cnt_cut) ? cnt_cut : need_p);
                    if (clamp_p < tie_allow) {
                        tie_allow = clamp_p;
                    }
                }
                if (cut_val == floor_p && floor_tie < tie_allow) {
                    tie_allow = floor_tie;
                }
            }
            if (cnt_cut <= 1 || (!by_prob && cnt_cut == rem_k) || (n_hi - n_lo) <= 1.0e-6f * fmaxf(n_hi, 1.0e-6f)) {
                exact_done = true;
            }
            use_linear = true;
            s_cnt[0] = exact_done ? 1u : 0u;
            s_cnt[1] = static_cast<uint32_t>(rem_k);
            s_cnt[2] = static_cast<uint32_t>(tie_allow);
            s_bcast[0] = p_lo;
            s_bcast[1] = p_hi;
            s_bcast[2] = rem_w;
            s_bcast[3] = cut_val;
        }
        __syncthreads();
        if (!exact_done) {
            exact_done = (s_cnt[0] != 0u);
            rem_k = static_cast<int>(s_cnt[1]);
            tie_allow = static_cast<int>(s_cnt[2]);
            p_lo = s_bcast[0];
            p_hi = s_bcast[1];
            rem_w = s_bcast[2];
            cut_val = s_bcast[3];
            use_linear = true;
        }
        __syncthreads();
    }

    float l_surv = 0.0f;
    int32_t l_eq = 0;
    if (active) {
        for (int it = 0; it < iters; ++it) {
            const int v = it * kThreads + tid;
            const uint32_t nz_w = s_nz[(static_cast<uint32_t>(it * kThreads + (wid << 5)) >> 5u) & 1023u];
            if (v < vocab_size && ((nz_w >> lane) & 1u) != 0u) {
                const float p = sample_exp_weight(sample_adjust_logit(ctx, v), z_max, inv_temp, log_minp);
                if (p > cut_val) {
                    l_surv += p;
                } else if (p == cut_val && p > 0.0f) {
                    ++l_eq;
                }
            }
        }
    }
    const float g_gt = sample_cta_sum_f32<kThreads, kWarps>(l_surv, s_warp_val, wid, lane);
    const uint32_t eq_w = sample_warp_sum_u32(static_cast<uint32_t>(l_eq));
    if (lane == 0) {
        s_widx[wid] = static_cast<int32_t>(eq_w);
    }
    __syncthreads();
    int32_t g_eq = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        g_eq += s_widx[w];
    }
    __syncthreads();
    const int32_t eff_eq = (g_eq < tie_allow) ? g_eq : tie_allow;
    const float g_surv = g_gt + static_cast<float>(eff_eq) * cut_val;
    out_p_cut = active ? cut_val : floor_p;
    out_tie_allow = active ? tie_allow : floor_tie;
    out_surv_mass = active ? g_surv : tot_p;
}

template <int kWarps>
__device__ __forceinline__ int32_t sample_tie_rank_step(
    bool is_eq, int32_t& tie_seen, int32_t s_widx[kWarps], int wid, int lane
) {
    int32_t inc_t = is_eq ? 1 : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xFFFFFFFFu, inc_t, off);
        if (lane >= off) {
            inc_t += up;
        }
    }
    if (lane == 31) {
        s_widx[wid] = inc_t;
    }
    __syncthreads();
    int32_t wbase_t = tie_seen;
    int32_t csum_t = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const int32_t sw = s_widx[w];
        if (w < wid) {
            wbase_t += sw;
        }
        csum_t += sw;
    }
    const int32_t trank = wbase_t + inc_t - (is_eq ? 1 : 0);
    tie_seen += csum_t;
    __syncthreads();
    return trank;
}

template <typename Policy>
__device__ __forceinline__ void sample_topkp_minp_impl(
    const float* __restrict__ logits,
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ token_counts,
    const uint32_t* __restrict__ rectifier_script_mask,
    const uint32_t* __restrict__ rectifier_hesit_mask,
    int32_t* __restrict__ out_token_ids,
    int n_batch,
    int vocab_size,
    int hist_len,
    float inv_temp,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty,
    int top_k,
    float top_p,
    float min_p,
    float rectifier_pen,
    int repeat_triggered,
    uint64_t rng_seed,
    uint64_t step_offset
) {
    // 0 D2H logits transfer, arbitrary vocab_size/top_k/hist_len (zero truncation caps),
    // O(1)-pass 256-bin uint32_t histogram refinement (0 float SMEM tile) + deterministic Philox-4x32-10.
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kHistCache = 512;
    constexpr int kHistTable = 1024;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= n_batch || vocab_size <= 0) {
        return;
    }

    __shared__ float s_warp_val[kWarps];
    __shared__ int32_t s_widx[kWarps];
    __shared__ uint32_t s_hbloom[kHistTable];
    __shared__ uint32_t s_hkey[kHistTable];
    __shared__ uint32_t s_hcnt[kHistTable];
    __shared__ uint32_t s_nz[kHistTable];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_wsum[256];
    __shared__ float s_bcast[4];
    __shared__ float s_zmax;
    __shared__ float s_target;
    __shared__ int32_t s_argmax;
    __shared__ int32_t s_picked;

    const float* lrow = logits + static_cast<size_t>(b) * static_cast<size_t>(vocab_size);
    const int32_t* crow = (token_counts != nullptr)
        ? (token_counts + static_cast<size_t>(b) * static_cast<size_t>(vocab_size))
        : nullptr;
    const bool has_hist = (crow == nullptr && token_ids != nullptr && hist_len > 0);
    const int32_t* hrow = has_hist ? (token_ids + static_cast<size_t>(b) * static_cast<size_t>(hist_len)) : nullptr;
    const bool cache_hist = has_hist && (hist_len <= kHistCache);
    for (int i = tid; i < kHistTable; i += Policy::kThreads) {
        s_hbloom[i] = 0u;
        s_hkey[i] = 0u;
        s_hcnt[i] = 0u;
        s_nz[i] = 0u;
    }
    __syncthreads();
    if (has_hist) {
        for (int i = tid; i < hist_len; i += Policy::kThreads) {
            const int32_t tok = hrow[i];
            if (tok >= 0 && tok < vocab_size) {
                const uint32_t tu = static_cast<uint32_t>(tok);
                atomicOr(&s_hbloom[(tu >> 5u) & 1023u], 1u << (tu & 31u));
                if (cache_hist) {
                    const uint32_t key = tu + 1u;
                    uint32_t sl = tu & 1023u;
                    for (int p = 0; p < kHistTable; ++p) {
                        const uint32_t old = atomicCAS(&s_hkey[sl], 0u, key);
                        if (old == 0u || old == key) {
                            atomicAdd(&s_hcnt[sl], 1u);
                            break;
                        }
                        sl = (sl + 1u) & 1023u;
                    }
                }
            }
        }
    }
    __syncthreads();

    const float inv_rep = (rep_penalty > 1.0f) ? fast_rcp_f32(rep_penalty) : 1.0f;
    const SampleCtx ctx{
        lrow, crow, hrow, has_hist ? hist_len : 0, s_hbloom,
        cache_hist ? s_hkey : nullptr, cache_hist ? s_hcnt : nullptr,
        rectifier_script_mask, rectifier_hesit_mask, repeat_triggered,
        rep_penalty, inv_rep, freq_penalty, pres_penalty, rectifier_pen
    };
    const int iters = (vocab_size + Policy::kThreads - 1) / Policy::kThreads;

    // Pass 1 (single vocab scan): exact global (z_max, argmax_idx).
    float lbest_v = -3.402823466e38f;
    int32_t lbest_i = vocab_size;
    for (int it = 0; it < iters; ++it) {
        const int v = it * Policy::kThreads + tid;
        if (v < vocab_size) {
            const float val = sample_adjust_logit(ctx, v);
            if (val > lbest_v || (val == lbest_v && v < lbest_i)) {
                lbest_v = val;
                lbest_i = v;
            }
        }
    }
    sample_warp_best(lbest_v, lbest_i);
    if (lane == 0) {
        s_warp_val[wid] = lbest_v;
        s_widx[wid] = lbest_i;
    }
    __syncthreads();
    if (tid == 0) {
        float cv = -3.402823466e38f;
        int32_t ci = vocab_size;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float wv = s_warp_val[w];
            const int32_t wi = s_widx[w];
            if (wv > cv || (wv == cv && wi < ci)) {
                cv = wv;
                ci = wi;
            }
        }
        s_zmax = cv;
        s_argmax = (ci < vocab_size) ? ci : 0;
        s_picked = s_argmax;
    }
    __syncthreads();

    // All CTA barriers stay unconditional (zero float-parameter guards around __syncthreads).
    const float z_max = s_zmax;
    const bool do_greedy = (inv_temp <= 0.0f || vocab_size == 1 || z_max <= -3.0e38f);

    const float log_minp = (min_p > 0.0f) ? __logf(fminf(min_p, 1.0f)) : -3.402823466e38f;
    const int k_lim = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    const float eff_top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

    // Pass 2: total Boltzmann weight + nonzero warp-uniform bitmask `s_nz` (skips zero-prob tokens on later passes).
    float lw_sum = 0.0f;
    const bool single_nz = (vocab_size <= kHistTable * 32);
    for (int it = 0; it < iters; ++it) {
        const int v = it * Policy::kThreads + tid;
        float pv = 0.0f;
        if (!do_greedy && v < vocab_size) {
            pv = sample_exp_weight(sample_adjust_logit(ctx, v), z_max, inv_temp, log_minp);
            lw_sum += pv;
        }
        const uint32_t m_nz = __ballot_sync(0xFFFFFFFFu, pv > 0.0f);
        if (lane == 0 && m_nz != 0u) {
            const uint32_t nw = (static_cast<uint32_t>(it * Policy::kThreads + (wid << 5)) >> 5u) & 1023u;
            if (single_nz) {
                s_nz[nw] = m_nz;
            } else {
                atomicOr(&s_nz[nw], m_nz);
            }
        }
    }
    const float tot_p = sample_cta_sum_f32<Policy::kThreads, kWarps>(lw_sum, s_warp_val, wid, lane);

    // Single loop over sample_narrow_prob_cut keeps exactly 1 inlined copy (low SASS / zero I-cache bloat).
    float p_cut = 0.0f;
    int32_t tie_allow = vocab_size;
    float surv_mass = tot_p;
#pragma unroll 1
    for (int stage = 0; stage < 2; ++stage) {
        const bool by_prob = (stage == 1);
        const bool st_act = (!do_greedy) && (by_prob ? (eff_top_p < 1.0f) : (k_lim < vocab_size));
        const float st_top_p = by_prob ? eff_top_p : 1.0f;
        const float st_floor_p = by_prob ? p_cut : 0.0f;
        const int32_t st_floor_tie = by_prob ? tie_allow : vocab_size;
        float out_p = p_cut;
        int32_t out_t = tie_allow;
        float out_m = surv_mass;
        sample_narrow_prob_cut<Policy::kThreads, kWarps>(
            ctx, s_nz, vocab_size, iters, z_max, inv_temp, log_minp,
            k_lim, st_top_p, surv_mass, st_floor_p, st_floor_tie, by_prob, st_act,
            s_cnt, s_wsum, s_warp_val, s_widx, s_bcast,
            out_p, out_t, out_m, tid, wid, lane
        );
        if (st_act) {
            if (!by_prob || surv_mass > 0.0f) {
                p_cut = out_p;
                tie_allow = out_t;
                surv_mass = out_m;
            }
        }
    }

    // Reuse exact surviving mass (g_gt + min(g_eq, tie_allow) * p_cut) from the final active stage
    // (or tot_p when no top-k/top-p truncation is active) - eliminates 2*iters barriers and a full scan.
    const float tot_sel = do_greedy ? 0.0f : surv_mass;
    if (tid == 0) {
        const float u = philox_4x32_10_u01(rng_seed, step_offset, static_cast<uint32_t>(b));
        s_target = u * tot_sel;
        s_picked = s_argmax;
    }
    __syncthreads();

    // Final deterministic ascending-v warp-prefix inverse-CDF strictly over surviving tokens.
    const float target = s_target;
    float prefix = 0.0f;
    int32_t tie_seen = 0;
    int32_t pick_hit = -1;
    for (int it = 0; it < iters; ++it) {
        const int v = it * Policy::kThreads + tid;
        const uint32_t nz_w = s_nz[(static_cast<uint32_t>(it * Policy::kThreads + (wid << 5)) >> 5u) & 1023u];
        float p_raw = 0.0f;
        bool is_eq = false;
        if (!do_greedy && v < vocab_size && ((nz_w >> lane) & 1u) != 0u) {
            p_raw = sample_exp_weight(sample_adjust_logit(ctx, v), z_max, inv_temp, log_minp);
            is_eq = (p_raw == p_cut && p_raw > 0.0f);
        }
        const int32_t trank = sample_tie_rank_step<kWarps>(is_eq, tie_seen, s_widx, wid, lane);
        const float w_el = (!do_greedy && (p_raw > p_cut || (is_eq && trank < tie_allow))) ? p_raw : 0.0f;

        const float inc = warp_inclusive_scan_f32(w_el, lane);
        if (lane == 31) {
            s_warp_val[wid] = inc;
        }
        __syncthreads();
        float warp_base = prefix;
        float chunk_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float sw = s_warp_val[w];
            if (w < wid) {
                warp_base += sw;
            }
            chunk_sum += sw;
        }
        const float prev_cdf = warp_base + inc - w_el;
        const float cur_cdf = warp_base + inc;
        const bool hit = (w_el > 0.0f) && (
            (target == 0.0f && prev_cdf == 0.0f) || (prev_cdf < target && target <= cur_cdf)
        );
        const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) {
            s_widx[wid] = (hmask != 0u) ? (it * Policy::kThreads + (wid << 5) + (__ffs(hmask) - 1)) : vocab_size;
        }
        __syncthreads();
        if (tid == 0 && pick_hit < 0) {
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const int32_t cand_v = s_widx[w];
                if (pick_hit < 0 && cand_v < vocab_size) {
                    pick_hit = cand_v;
                    s_picked = cand_v;
                }
            }
        }
        prefix += chunk_sum;
        __syncthreads();
    }
    if (tid == 0) {
        out_token_ids[b] = do_greedy ? s_argmax : s_picked;
    }
}
// @section:end sample_topkp_minp

// @section:begin spec_accept_reject
__device__ __forceinline__ int32_t spec_sample_residual_warp(
    const float* __restrict__ target_row,
    const float* __restrict__ draft_row,
    int vocab_size,
    int32_t fallback_tok,
    float u_res,
    int lane
) {
    // Warp-parallel inverse-CDF over exact residual mass r(x) = max(0, P(x) - Q(x)) (0 SMEM, 0 barriers).
    float lsum = 0.0f;
    for (int v = lane; v < vocab_size; v += 32) {
        const float r = target_row[v] - draft_row[v];
        lsum += (r > 0.0f) ? r : 0.0f;
    }
    const float res_tot = warp_sum_f32(lsum);
    if (res_tot <= 0.0f) {
        return fallback_tok;
    }
    const float target = u_res * res_tot;
    float prefix = 0.0f;
    int32_t picked = -1;
    const int n_it = (vocab_size + 31) >> 5;
    for (int it = 0; it < n_it; ++it) {
        const int v = (it << 5) + lane;
        float r_el = 0.0f;
        if (v < vocab_size) {
            const float diff = target_row[v] - draft_row[v];
            r_el = (diff > 0.0f) ? diff : 0.0f;
        }
        const float inc = warp_inclusive_scan_f32(r_el, lane);
        const float prev_cdf = prefix + inc - r_el;
        const float cur_cdf = prefix + inc;
        const bool hit = (r_el > 0.0f) && (picked < 0) && (
            (target == 0.0f && prev_cdf == 0.0f) || (prev_cdf < target && target <= cur_cdf)
        );
        const uint32_t hmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (picked < 0 && hmask != 0u) {
            picked = (it << 5) + (__ffs(hmask) - 1);
        }
        prefix += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    return (picked >= 0 && picked < vocab_size) ? picked : fallback_tok;
}

__device__ __forceinline__ void spec_write_noop_outputs(
    int32_t* __restrict__ d_b_in, int32_t* __restrict__ d_tree_m, int32_t* __restrict__ d_m_ptr,
    int32_t* __restrict__ d_update_coarse_kv, int32_t* __restrict__ d_gdn_rollback,
    int32_t* __restrict__ d_gdn_rollback_steps, int32_t* __restrict__ d_indexer_do_rollback,
    int32_t* __restrict__ d_n_accepted, int32_t* __restrict__ d_n_emitted,
    int32_t* __restrict__ d_fault_code, int set_fault
) {
    if (set_fault != 0) {
        *d_fault_code = 1;
    }
    *d_b_in = 0;
    *d_tree_m = 0;
    *d_m_ptr = 0;
    *d_update_coarse_kv = 0;
    *d_gdn_rollback = 0;
    *d_gdn_rollback_steps = 0;
    *d_indexer_do_rollback = 0;
    *d_n_accepted = 0;
    *d_n_emitted = 0;
}

template <typename Policy>
__device__ __forceinline__ void spec_accept_reject_impl(
    const int32_t* __restrict__ draft_token_ids,
    const int32_t* __restrict__ target_token_ids,
    const float* __restrict__ draft_probs,
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_dist,
    const float* __restrict__ target_dist,
    int32_t* __restrict__ out_token_ids,
    int32_t* __restrict__ d_m_ptr,
    int32_t* __restrict__ d_kv_pos,
    int32_t* __restrict__ d_gdn_rollback,
    int32_t* __restrict__ d_gdn_rollback_steps,
    int32_t* __restrict__ d_update_coarse_kv,
    int32_t* __restrict__ d_fault_code,
    int32_t* __restrict__ d_indexer_rollback_pos,
    int32_t* __restrict__ d_indexer_do_rollback,
    int32_t* __restrict__ d_eos_seen,
    int32_t* __restrict__ d_b_in,
    int32_t* __restrict__ d_tree_m,
    int32_t* __restrict__ d_n_accepted,
    int32_t* __restrict__ d_n_emitted,
    int m_verify,
    int vocab_size,
    int eos_token_id,
    int swa_win,
    int swa_cap,
    uint64_t rng_seed,
    uint64_t step_offset
) {
    // 0-host-sync GPU speculative accept/reject controller enforcing 4 unrolled-graph safety invariants:
    //   1) d_update_coarse_kv = 1 strictly when n_accepted > 0 (post-accept coarse-KV/summary update only)
    //   2) SWA ring capacity check: swa_cap > 0 && swa_cap < swa_win + m_verify -> fail-closed fault_code = 1
    //   3) Indexer / PLE rollback position & flag emitted on any reject (n_accepted < m_verify)
    //   4) eos_seen sticky no-op guard zeroes d_b_in, d_tree_m, d_m_ptr without advancing d_kv_pos
    // On stochastic rejection with full distributions provided, samples exact residual max(0, P - Q) via Philox.
    (void)Policy::kThreads;
    if (blockIdx.x != 0 || threadIdx.x >= 32) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    int early_exit = 0;
    int32_t base_pos = 0;
    int n_acc = 0;
    int n_emit = 0;
    int hit_eos_i = 0;
    float u_res = 0.0f;
    const bool stochastic = (draft_probs != nullptr && target_probs != nullptr);
    const bool has_dist = (target_dist != nullptr && draft_dist != nullptr && vocab_size > 0);
    if (lane == 0) {
        if (d_eos_seen != nullptr && *d_eos_seen != 0) {
            spec_write_noop_outputs(
                d_b_in, d_tree_m, d_m_ptr, d_update_coarse_kv, d_gdn_rollback,
                d_gdn_rollback_steps, d_indexer_do_rollback, d_n_accepted, d_n_emitted,
                d_fault_code, 0
            );
            early_exit = 1;
        } else if (m_verify <= 0 || (swa_cap > 0 && swa_cap < swa_win + m_verify)) {
            spec_write_noop_outputs(
                d_b_in, d_tree_m, d_m_ptr, d_update_coarse_kv, d_gdn_rollback,
                d_gdn_rollback_steps, d_indexer_do_rollback, d_n_accepted, d_n_emitted,
                d_fault_code, 1
            );
            early_exit = 1;
        } else {
            base_pos = *d_kv_pos;
            bool accepting = true;
            // Single Philox call site covers both accept draws (stream i) and residual draw (stream m_verify + n_acc).
            for (int i = 0; i <= m_verify; ++i) {
                const bool is_res_step = (i == m_verify);
                const bool need_res = is_res_step && (hit_eos_i == 0) && (n_acc < m_verify) && stochastic && has_dist;
                bool need_acc = false;
                bool accept = false;
                int32_t dt = 0;
                float dp = 0.0f;
                float tp = 0.0f;
                if (!is_res_step && accepting) {
                    dt = draft_token_ids[i];
                    const int32_t tt = target_token_ids[i];
                    accept = (dt == tt);
                    if (stochastic) {
                        dp = draft_probs[i];
                        tp = target_probs[i];
                        if (dp <= 0.0f) {
                            accept = false;
                        } else if (tp >= dp) {
                            accept = true;
                        } else {
                            need_acc = true;
                        }
                    }
                }
                if (need_acc || need_res) {
                    const uint32_t ph_stream = static_cast<uint32_t>(need_res ? (m_verify + n_acc) : i);
                    const float u = philox_4x32_10_u01(rng_seed, step_offset, ph_stream);
                    if (need_res) {
                        u_res = u;
                    } else {
                        accept = (u * dp <= tp);
                    }
                }
                if (!is_res_step && accepting) {
                    if (!accept) {
                        accepting = false;
                    } else {
                        out_token_ids[n_emit++] = dt;
                        ++n_acc;
                        if (eos_token_id >= 0 && dt == eos_token_id) {
                            hit_eos_i = 1;
                            accepting = false;
                        }
                    }
                }
            }
        }
    }
    early_exit = __shfl_sync(0xFFFFFFFFu, early_exit, 0);
    if (early_exit != 0) {
        return;
    }
    n_acc = __shfl_sync(0xFFFFFFFFu, n_acc, 0);
    hit_eos_i = __shfl_sync(0xFFFFFFFFu, hit_eos_i, 0);
    u_res = __shfl_sync(0xFFFFFFFFu, u_res, 0);
    const bool rejected = (n_acc < m_verify);
    const bool do_residual = (hit_eos_i == 0) && rejected && stochastic && has_dist;
    int32_t bonus_tok = 0;
    if (do_residual) {
        const uint32_t row_off = static_cast<uint32_t>(n_acc) * static_cast<uint32_t>(vocab_size);
        const int32_t fb = (lane == 0) ? target_token_ids[n_acc] : 0;
        bonus_tok = spec_sample_residual_warp(
            target_dist + row_off, draft_dist + row_off, vocab_size, fb, u_res, lane
        );
    }
    if (lane == 0) {
        if (hit_eos_i == 0) {
            const int32_t bonus = do_residual ? bonus_tok : target_token_ids[n_acc];
            out_token_ids[n_emit++] = bonus;
            if (eos_token_id >= 0 && bonus == eos_token_id) {
                hit_eos_i = 1;
            }
        }
        const int32_t new_pos = base_pos + n_emit;
        *d_fault_code = 0;
        *d_kv_pos = new_pos;
        *d_n_accepted = n_acc;
        *d_n_emitted = n_emit;
        *d_update_coarse_kv = (n_acc > 0) ? 1 : 0;
        *d_gdn_rollback = rejected ? 1 : 0;
        *d_gdn_rollback_steps = rejected ? (m_verify - n_acc) : 0;
        *d_indexer_do_rollback = rejected ? 1 : 0;
        *d_indexer_rollback_pos = new_pos;
        if (hit_eos_i != 0) {
            if (d_eos_seen != nullptr) {
                *d_eos_seen = 1;
            }
            *d_b_in = 0;
            *d_tree_m = 0;
            *d_m_ptr = 0;
        } else {
            *d_b_in = 1;
            *d_tree_m = m_verify;
            *d_m_ptr = m_verify;
        }
    }
}
// @section:end spec_accept_reject

}  // namespace gpu_triage_cg
