#pragma once
// Absorbed MLA decode (D_c=512 + rope64), circular SWA ring-buffer (pos % win_len),
// Gemma-style tanh logit softcapping (softcap), and virtual attention sinks (sinks_ptr).
// Reuses AttnPlaneView, AttnScale_*, AttnExp_*, KvBits_*, attn_merge_warps_to_regs, and
// attn_splitkv_reduce_impl from skel_attn_decode.cuh (0 duplicated decoders or merge logic).
// Zero #if __CUDA_ARCH__, zero ATOM/RED, zero FP16/BF16 KV, 0 BAR.SYNC inside KV loop.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_mla_swa_helpers
__device__ __forceinline__ float attn_apply_softcap(float score, float softcap, float inv_softcap) {
    return (softcap > 0.0f) ? (softcap * fast_tanh_f32(score * inv_softcap)) : score;
}

__device__ __forceinline__ int attn_ring_slot(int tok, int win_len) {
    if (win_len <= 0) return tok;
    return ((win_len & (win_len - 1)) == 0) ? (tok & (win_len - 1)) : (tok - div_pos_i32(tok, win_len) * win_len);
}

__device__ __forceinline__ void attn_sink_init(
    const float* sinks_ptr,
    int q_head,
    int split_idx,
    int warp_id,
    float& m_i,
    float& l_i
) {
    // Virtual attention sink contributes exp(s_h - m) to denominator only (0 V mass).
    // Applied strictly once on (split_idx == 0 && warp_id == 0) so Split-KV/warps never multiply it.
    if (sinks_ptr != nullptr && split_idx == 0 && warp_id == 0) {
        m_i = sinks_ptr[q_head];
        l_i = 1.0f;
    } else {
        m_i = -1.0e30f;
        l_i = 0.0f;
    }
}

__device__ __forceinline__ int attn_mla_split_tps(int win_count, int n_splits, int split_size_tok) {
    const int eff_splits = max(1, n_splits);
    return (split_size_tok > 0) ? split_size_tok : div_pos_i32(win_count + eff_splits - 1, eff_splits);
}

#define ATTN_MLA_KV_PARAMS \
    const int32_t* __restrict__ q_nope_i8, const void* __restrict__ q_nope_sc, \
    const int32_t* __restrict__ q_rope_i8, const void* __restrict__ q_rope_sc, \
    const int32_t* __restrict__ c_kv_i8, const void* __restrict__ c_kv_sc, \
    const int32_t* __restrict__ k_rope_i8, const void* __restrict__ k_rope_sc

#define ATTN_MLA_SCALAR_PARAMS \
    float* __restrict__ part_m, float* __restrict__ part_l, \
    int n_tok, int n_q_heads, int seq_len, int pos_end, int win_len, \
    int n_splits, int split_size_tok, float inv_sqrt_d, float softcap, \
    const float* __restrict__ sinks_ptr
// @section:end attn_mla_swa_helpers

// @section:begin attn_mla_swa_dp4a_helpers
template <int kWordsPerLane, int kWordsPerHead, bool kSplitStage1>
__device__ __forceinline__ void attn_mla_swa_emit_row(
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention FP32 output [T, H_q, D] written directly when Split-KV off; 4*T*H*D bytes)
    float* __restrict__ d_out,
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float merged[kWordsPerLane][4],
    float m_global,
    float l_global,
    size_t bh,
    size_t ml_idx,
    int lane
) {
    if constexpr (kSplitStage1) {
        attn_store_split_row<kWordsPerLane, kWordsPerHead>(part_o, part_m, part_l, merged, m_global, l_global, ml_idx, lane);
    } else {
        float4* dst = reinterpret_cast<float4*>(d_out) + bh * static_cast<size_t>(kWordsPerHead);
#pragma unroll
        for (int wi = 0; wi < kWordsPerLane; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWordsPerHead) {
                dst[w_idx] = make_float4(merged[wi][0], merged[wi][1], merged[wi][2], merged[wi][3]);
            }
        }
    }
}

template <int kWpl>
__device__ __forceinline__ void attn_mla_swa_zero_o(float o_reg[kWpl][4]) {
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        o_reg[wi][0] = 0.0f;
        o_reg[wi][1] = 0.0f;
        o_reg[wi][2] = 0.0f;
        o_reg[wi][3] = 0.0f;
    }
}

template <typename ExpOp>
__device__ __forceinline__ void attn_mla_swa_online_step(
    float raw_score,
    float softcap,
    float inv_softcap,
    float& m_i,
    float& l_i,
    float& alpha,
    float& p
) {
    const float score = attn_apply_softcap(raw_score, softcap, inv_softcap);
    const float m_new = fmaxf(m_i, score);
    alpha = (l_i > 0.0f) ? ExpOp::eval(m_i - m_new) : 0.0f;
    p = ExpOp::eval(score - m_new);
    m_i = m_new;
    l_i = fmaf(l_i, alpha, p);
}

template <typename Policy, typename ExpOp, int kWpl, int kWph, bool kSplitStage1>
__device__ __forceinline__ void attn_mla_swa_finalize(
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention FP32 output [T, H_q, D] written directly when Split-KV off; 4*T*H*D bytes)
    float* __restrict__ d_out,
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float o_reg[kWpl][4],
    float m_i,
    float l_i,
    int warp_id,
    int lane,
    size_t bh,
    size_t ml_idx
) {
    float merged[kWpl][4];
    float m_global = -1.0e30f;
    float l_global = 0.0f;
    attn_merge_warps_to_regs<Policy, ExpOp, kWpl>(o_reg, merged, m_i, l_i, m_global, l_global, warp_id, lane);
    if (warp_id == 0) {
        attn_mla_swa_emit_row<kWpl, kWph, kSplitStage1>(
            d_out, part_o, part_m, part_l, merged, m_global, l_global, bh, ml_idx, lane
        );
    }
}

template <int kWpl, int kWph>
__device__ __forceinline__ void attn_mla_swa_load_q_i32(
    const int32_t* __restrict__ q_src, size_t bh, int lane, int32_t q_reg[kWpl]
) {
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        const int w_idx = wi * 32 + lane;
        q_reg[wi] = (w_idx < kWph) ? q_src[bh * static_cast<size_t>(kWph) + static_cast<size_t>(w_idx)] : 0;
    }
}

struct AttnMlaSwaOut {
    // FP32_BOUNDARY(reason=host_boundary, proof=Attention FP32 output [T, H_q, D] written directly when Split-KV off; 4*T*H*D bytes)
    float* __restrict__ d_out;
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV partial O [S, T*H_q, D/4] merged deterministically by Stage-2)
    float4* __restrict__ part_o;
    float* __restrict__ part_m;
    float* __restrict__ part_l;
    const float* __restrict__ sinks_ptr;
};

template <typename Policy, typename ExpOp, int kWpl, int kWph, bool kSplitStage1, typename KvStep>
__device__ __forceinline__ void attn_mla_swa_decode_core(
    const KvStep& kv,
    const AttnMlaSwaOut& out,
    int n_tok,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    int pos_end,
    int win_len,
    int n_splits,
    int split_size_tok,
    float inv_sqrt_d,
    float softcap
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int q_head = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int tok_idx = static_cast<int>(blockIdx.z);
    if (q_head >= n_q_heads || split_idx >= n_splits || tok_idx >= n_tok) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int tok_p = max(0, pos_end + (tok_idx - (n_tok - 1)));
    const int q_pos_end = (win_len > 0) ? tok_p : min(seq_len, tok_p);
    const int win_start = (win_len > 0) ? max(0, q_pos_end - win_len) : 0;
    int tok_start = win_start;
    int tok_end = q_pos_end;
    if constexpr (kSplitStage1) {
        const int tps = attn_mla_split_tps(max(0, q_pos_end - win_start), n_splits, split_size_tok);
        tok_start = win_start + split_idx * tps;
        tok_end = min(q_pos_end, tok_start + tps);
    }
    const size_t bh = static_cast<size_t>(tok_idx) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_head);
    const size_t ml_idx = static_cast<size_t>(split_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads) + bh;

    float o_reg[kWpl][4];
    attn_mla_swa_zero_o<kWpl>(o_reg);
    float m_i = -1.0e30f;
    float l_i = 0.0f;
    attn_sink_init(out.sinks_ptr, q_head, split_idx, warp_id, m_i, l_i);
    const float inv_softcap = (softcap > 0.0f) ? fast_rcp_f32(softcap) : 0.0f;

    if (tok_start < tok_end) {
        int32_t q_reg[kWpl];
        int32_t qr_reg = 0;
        float qs_a = 0.0f;
        float qs_b = 0.0f;
        int kv_head = q_head;
        int kv_cap = (win_len > 0) ? win_len : seq_len;
        kv.prepare(q_head, n_q_heads, n_kv_heads, bh, lane, inv_sqrt_d, q_reg, qr_reg, qs_a, qs_b, kv_head);
        const int tok_iters = ((tok_end - tok_start) + kWarps - 1) / kWarps;

        for (int it = 0; it < tok_iters; ++it) {
            const int tok = tok_start + it * kWarps + warp_id;
            if (tok >= tok_end) continue;
            const int slot = attn_ring_slot(tok, win_len);
            kv.template step<ExpOp>(
                slot, kv_head, kv_cap, lane, q_reg, qr_reg, qs_a, qs_b, softcap, inv_softcap, o_reg, m_i, l_i
            );
        }
    }

    attn_mla_swa_finalize<Policy, ExpOp, kWpl, kWph, kSplitStage1>(
        out.d_out, out.part_o, out.part_m, out.part_l, o_reg, m_i, l_i, warp_id, lane, bh, ml_idx
    );
}
// @section:end attn_mla_swa_dp4a_helpers

// @section:begin attn_mla_decode
template <typename ScaleOp, int kWpl, int kWph, int kWpr>
struct AttnMlaKvStep {
    const int32_t* __restrict__ q_nope_i8;
    const void* __restrict__ q_nope_sc;
    const int32_t* __restrict__ q_rope_i8;
    const void* __restrict__ q_rope_sc;
    const int32_t* __restrict__ c_kv_i8;
    const void* __restrict__ c_kv_sc;
    const int32_t* __restrict__ k_rope_i8;
    const void* __restrict__ k_rope_sc;

    __device__ __forceinline__ void prepare(
        int q_head, int, int, size_t bh, int lane, float inv_sqrt_d,
        int32_t q_reg[kWpl], int32_t& qr_reg, float& qn_sc, float& qr_sc, int& kv_head
    ) const {
        kv_head = q_head;
        qn_sc = ScaleOp::load(q_nope_sc, bh) * inv_sqrt_d;
        qr_sc = ScaleOp::load(q_rope_sc, bh) * inv_sqrt_d;
        attn_mla_swa_load_q_i32<kWpl, kWph>(q_nope_i8, bh, lane, q_reg);
        qr_reg = (lane < kWpr) ? q_rope_i8[bh * static_cast<size_t>(kWpr) + static_cast<size_t>(lane)] : 0;
    }

    template <typename ExpOp>
    __device__ __forceinline__ void step(
        int slot, int, int, int lane, const int32_t qn_reg[kWpl], int32_t qr_reg,
        float qn_sc, float qr_sc, float softcap, float inv_softcap,
        float o_reg[kWpl][4], float& m_i, float& l_i
    ) const {
        const size_t c_base = static_cast<size_t>(slot) * static_cast<size_t>(kWph);
        const size_t r_base = static_cast<size_t>(slot) * static_cast<size_t>(kWpr);
        const float c_sc = ScaleOp::load(c_kv_sc, static_cast<size_t>(slot));
        const float kr_sc = ScaleOp::load(k_rope_sc, static_cast<size_t>(slot));
        int32_t dot_c = 0;
        int32_t c_val[kWpl];
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            const int32_t cw = (w_idx < kWph) ? static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(c_kv_i8 + c_base + w_idx))) : 0;
            c_val[wi] = cw;
            dot_c = dp4a_s8(qn_reg[wi], cw, dot_c);
        }
        const int32_t krw = (lane < kWpr) ? static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(k_rope_i8 + r_base + lane))) : 0;
        const int32_t dot_r = dp4a_s8(qr_reg, krw, 0);
        const float sum_c = static_cast<float>(warp_sum_i32(dot_c));
        const float sum_r = static_cast<float>(warp_sum_i32(dot_r));
        const float raw_score = fmaf(sum_c, qn_sc * c_sc, sum_r * (qr_sc * kr_sc));
        float alpha = 0.0f;
        float p = 0.0f;
        attn_mla_swa_online_step<ExpOp>(raw_score, softcap, inv_softcap, m_i, l_i, alpha, p);
        const float pv = p * c_sc;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                attn_v_accum_s8x4(o_reg[wi], c_val[wi], pv, alpha);
            }
        }
    }
};

template <typename Policy, typename ScaleOp, typename ExpOp, bool kSplitStage1>
__device__ __forceinline__ void attn_mla_decode_impl(
    ATTN_MLA_KV_PARAMS,
    // FP32_BOUNDARY(reason=host_boundary, proof=Absorbed MLA latent output [T, H_q, D_c] when Split-KV disabled; 4*T*H*D bytes)
    float* __restrict__ d_out,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV partial O [S, T*H_q, D_c/4] merged deterministically by Stage-2)
    float4* __restrict__ part_o,
    ATTN_MLA_SCALAR_PARAMS
) {
    // Portable dp4a absorbed MLA decode for sm_61..sm_75; reuses attn_mla_swa_decode_core.
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kRopeDim = 64;
    constexpr int kWph = kHeadDim / 4;
    constexpr int kWpr = kRopeDim / 4;
    constexpr int kWpl = (kWph + 31) / 32;
    const AttnMlaKvStep<ScaleOp, kWpl, kWph, kWpr> kv{
        q_nope_i8, q_nope_sc, q_rope_i8, q_rope_sc, c_kv_i8, c_kv_sc, k_rope_i8, k_rope_sc
    };
    const AttnMlaSwaOut out{d_out, part_o, part_m, part_l, sinks_ptr};
    attn_mla_swa_decode_core<Policy, ExpOp, kWpl, kWph, kSplitStage1>(
        kv, out, n_tok, n_q_heads, n_q_heads, seq_len, pos_end, win_len, n_splits, split_size_tok, inv_sqrt_d, softcap
    );
}
// @section:end attn_mla_decode

// @section:begin attn_mla_decode_imma
__device__ __forceinline__ int mla_rope_swz(int r, int c) {
    return c ^ ((r >> 1) & 3);
}

__device__ __forceinline__ uint32_t mla_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ float mla_hw_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float mla_lds_f32_vol(const float* p) {
    float r;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(r) : "r"(smem_u32_addr(p)));
    return r;
}

__device__ __forceinline__ uint32_t mla_lds_u32_vol(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(smem_u32_addr(p)));
    return r;
}

template <typename ScaleOp>
__device__ __forceinline__ float mla_load_sc_raw(const uint4* raw, int idx) {
    if constexpr (ScaleOp::kBytes == 2) {
        return ScaleOp::decode_bits(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(raw)[idx]));
    } else {
        return ScaleOp::decode_bits(static_cast<uint32_t>(reinterpret_cast<const uint8_t*>(raw)[idx]));
    }
}

__device__ __forceinline__ uint32_t mla_q_u8_fma(float p, float sc_mul) {
    return static_cast<uint32_t>(__float_as_int(fminf(12583167.0f, fmaf(p, sc_mul, 12582912.0f))) - 0x4B400000);
}

__device__ __forceinline__ float mla_fold_rope_score(
    bool vh, int tok, int tok_end, float base, int32_t sr, float qrs, float rs, float softcap, float inv_sc
) {
    if (!vh || tok >= tok_end) return -1.0e30f;
    return attn_apply_softcap(fmaf(static_cast<float>(sr), qrs * rs, base), softcap, inv_sc);
}

template <typename ScaleOp, int kHalfKv, int kDcU4, int kDrU4, int kWarps, int kSlots>
__device__ __forceinline__ void mla_issue_half_async(
    int half_idx,
    int slot,
    int tok_start,
    int tok_end,
    int seq_len,
    int win_len,
    const int32_t* __restrict__ c_kv_i8,
    const void* __restrict__ c_kv_sc,
    const int32_t* __restrict__ k_rope_i8,
    const void* __restrict__ k_rope_sc,
    uint4* s_kv,
    uint4* s_r,
    uint4 s_cs_raw[kSlots][4],
    uint4 s_rs_raw[kSlots][4]
) {
    int wl = win_len;
    int ts_h = tok_start;
    int te_h = tok_end;
    int sl_h = seq_len;
    asm volatile("" : "+r"(wl), "+r"(slot), "+r"(ts_h), "+r"(te_h), "+r"(sl_h));
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint4* ck_u4 = reinterpret_cast<const uint4*>(c_kv_i8);
    const uint4* kr_u4 = reinterpret_cast<const uint4*>(k_rope_i8);
    const int kv_cap_m1 = max(0, ((wl > 0) ? wl : sl_h) - 1);
    const int h_base_tok = ts_h + half_idx * kHalfKv;
    const int sub_d = lane & 7;
    const int sub_r = (lane >> 3) & 3;
    constexpr int kRPasses = kHalfKv / (kWarps * 4);
#pragma unroll
    for (int rp = 0; rp < kRPasses; ++rp) {
        const int tk = rp * (kWarps * 4) + wid * 4 + sub_r;
        const int tok = h_base_tok + tk;
        const bool g_ok = (tok < te_h);
        const int sl_idx = g_ok ? attn_ring_slot(tok, wl) : 0;
        const uint4* row = ck_u4 + static_cast<size_t>(min(sl_idx, kv_cap_m1)) * static_cast<size_t>(kDcU4);
        const int sz = tk & 7;
        const int nb = g_ok ? 16 : 0;
        uint4* dst = s_kv + (slot * kHalfKv + tk) * kDcU4;
        cp_async_cg_l2_16(smem_u32_addr(dst + (sub_d ^ sz)), row + sub_d, nb);
        cp_async_cg_l2_16(smem_u32_addr(dst + ((8 + sub_d) ^ sz)), row + 8 + sub_d, nb);
        cp_async_cg_l2_16(smem_u32_addr(dst + ((16 + sub_d) ^ sz)), row + 16 + sub_d, nb);
        cp_async_cg_l2_16(smem_u32_addr(dst + ((24 + sub_d) ^ sz)), row + 24 + sub_d, nb);
    }
    if (tid < kHalfKv * kDrU4) {
        const int rtk = tid >> 2;
        const int rc = tid & 3;
        const int rtok = h_base_tok + rtk;
        const bool r_ok = (rtok < te_h);
        const int rslot = r_ok ? attn_ring_slot(rtok, wl) : 0;
        cp_async_cg_l2_16(
            smem_u32_addr(s_r + (slot * kHalfKv + rtk) * kDrU4 + mla_rope_swz(rtk, rc)),
            kr_u4 + static_cast<size_t>(min(rslot, kv_cap_m1)) * static_cast<size_t>(kDrU4) + rc,
            r_ok ? 16 : 0
        );
    }
    const bool use_async = (wl <= 0) && ((ts_h & 15) == 0) && (h_base_tok + kHalfKv <= te_h);
    if (use_async) {
        constexpr int kScU4 = (kHalfKv * ScaleOp::kBytes) / 16;
        if (tid < kScU4) {
            cp_async_cg_l2_16(
                smem_u32_addr(&s_cs_raw[slot][tid]),
                reinterpret_cast<const uint8_t*>(c_kv_sc) + static_cast<size_t>(h_base_tok) * ScaleOp::kBytes + static_cast<size_t>(tid) * 16,
                16
            );
        } else if (tid < 2 * kScU4) {
            const int s4 = tid - kScU4;
            cp_async_cg_l2_16(
                smem_u32_addr(&s_rs_raw[slot][s4]),
                reinterpret_cast<const uint8_t*>(k_rope_sc) + static_cast<size_t>(h_base_tok) * ScaleOp::kBytes + static_cast<size_t>(s4) * 16,
                16
            );
        }
    }
    cp_async_commit();
    if (!use_async && tid < kHalfKv) {
        const int t0 = h_base_tok + tid;
        const bool ok = (t0 < te_h);
        const size_t sl = static_cast<size_t>(ok ? attn_ring_slot(t0, wl) : 0);
        if constexpr (ScaleOp::kBytes == 2) {
            reinterpret_cast<uint16_t*>(s_cs_raw[slot])[tid] = ok ? __ldg(reinterpret_cast<const uint16_t*>(c_kv_sc) + sl) : 0u;
            reinterpret_cast<uint16_t*>(s_rs_raw[slot])[tid] = ok ? __ldg(reinterpret_cast<const uint16_t*>(k_rope_sc) + sl) : 0u;
        } else {
            reinterpret_cast<uint8_t*>(s_cs_raw[slot])[tid] = ok ? __ldg(reinterpret_cast<const uint8_t*>(c_kv_sc) + sl) : 0u;
            reinterpret_cast<uint8_t*>(s_rs_raw[slot])[tid] = ok ? __ldg(reinterpret_cast<const uint8_t*>(k_rope_sc) + sl) : 0u;
        }
    }
}

__device__ __forceinline__ float mla_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

template <int kBm, int kDSlicesW, int kKWarps>
__device__ __forceinline__ float mla_rescale_o_row(
    int pr,
    int ml_bit,
    int dsw,
    int tg,
    float vs_max,
    float* s_mrun,
    float* s_lrun,
    const float* s_lmax,
    const float* s_lsum,
    float oa[kDSlicesW],
    float ob[kDSlicesW]
) {
    constexpr float kLog2e = 1.44269504f;
    const int pr_rd = ml_bit * kBm + pr;
    const float mr = mla_lds_f32_vol(&s_mrun[pr_rd]);
    float lm = fmaxf(mla_lds_f32_vol(&s_lmax[pr]), mla_lds_f32_vol(&s_lmax[kBm + pr]));
    if constexpr (kKWarps == 4) {
        lm = fmaxf(lm, fmaxf(mla_lds_f32_vol(&s_lmax[2 * kBm + pr]), mla_lds_f32_vol(&s_lmax[3 * kBm + pr])));
    }
    const float nm = fmaxf(mr, lm);
    const float nnm = -nm * kLog2e;
    const float al = (mr < -1.0e20f) ? 0.0f : mla_hw_exp2f(fmaf(mr, kLog2e, nnm));
    const float tsc = (lm < -1.0e20f) ? 0.0f : mla_hw_exp2f(fmaf(lm, kLog2e, nnm));
    if (dsw == 0 && tg == 0) {
        const float lr = mla_lds_f32_vol(&s_lrun[pr]);
        float ts = mla_lds_f32_vol(&s_lsum[pr]) + mla_lds_f32_vol(&s_lsum[kBm + pr]);
        if constexpr (kKWarps == 4) {
            ts += mla_lds_f32_vol(&s_lsum[2 * kBm + pr]) + mla_lds_f32_vol(&s_lsum[3 * kBm + pr]);
        }
        s_mrun[pr_rd ^ kBm] = nm;
        s_lrun[pr] = fmaf(lr, al, ts * tsc);
    }
    const float rv = vs_max * (1.0f / 255.0f) * tsc;
    const float nb = -25165824.0f * rv;
#pragma unroll
    for (int s = 0; s < kDSlicesW; ++s) {
        oa[s] = fmaf(oa[s], al, nb);
        ob[s] = fmaf(ob[s], al, nb);
    }
    return rv;
}

template <typename Policy, typename ScaleOp, typename ExpOp, bool kSplitStage1>
__device__ __forceinline__ void attn_mla_decode_imma_impl(
    ATTN_MLA_KV_PARAMS,
    // FP32_BOUNDARY(reason=host_boundary, proof=Absorbed MLA latent output [T, H_q, D_c] when Split-KV disabled; 4*T*H*D bytes)
    float* __restrict__ d_out,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV partial O [S, T*H_q, D_c/4] merged deterministically by Stage-2)
    float4* __restrict__ part_o,
    ATTN_MLA_SCALAR_PARAMS
) {
    // Policy-parameterized zero-transpose absorbed MLA IMMA decode (sm_80..sm_120a):
    //   - 256t (V0): BM=64, kTileKv=64, 3-slot prefetch ring (92.2 KiB dyn, 255r, 1 CTA/SM, 2x KV L2 reuse).
    //   - 128t (V1): BM=16, kTileKv=64, 2-slot prefetch ring (46.1 KiB dyn, 128r, 2 CTA/SM, high occupancy).
    constexpr int kDc = Policy::kHeadDim;
    constexpr int kDr = 64;
    constexpr int kDcU4 = kDc / 16;
    constexpr int kDrU4 = kDr / 16;
    constexpr int kHalfKv = 32;
    constexpr int kTileKv = 64;
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr bool kWideBm = (kWarps == 8);
    constexpr int kBm = kWideBm ? 64 : 16;
    constexpr int kSlots = kWideBm ? 3 : 2;
    constexpr int kKWarps = kWideBm ? 2 : 4;
    constexpr int kDPairs = 8;
    constexpr int kDSlicesW = kDPairs * 2;
    constexpr int kDvW = kDSlicesW * 8;
    constexpr int kPStride = 20;
    static_assert(kDc == 512 && (kWarps == 8 || kWarps == 4), "MLA IMMA requires D_c=512 and 128 or 256 threads");

    extern __shared__ uint4 s_dyn[];
    uint4* s_q = s_dyn;
    uint4* s_kv = s_q + kBm * kDcU4;
    uint4* s_qr = s_kv + kSlots * kHalfKv * kDcU4;
    uint4* s_r = s_qr + kBm * kDrU4;
    __shared__ uint32_t s_p[kBm][kPStride];
    alignas(16) __shared__ uint4 s_cs_raw[kSlots][4];
    alignas(16) __shared__ uint4 s_rs_raw[kSlots][4];
    __shared__ float s_qn_sc[kBm];
    __shared__ float s_qr_sc[kBm];
    __shared__ float s_lmax[128];
    __shared__ float s_lsum[128];
    __shared__ float s_mrun[2 * kBm];
    __shared__ float s_lrun[kBm];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3;
    const int qg = kWideBm ? (wid >> 1) : 0;
    const int sw = kWideBm ? (wid & 1) : (wid >> 1);
    const int sh = kWideBm ? 0 : (wid & 1);
    const int k_slot_id = kWideBm ? sw : wid;
    const int qsg = kWideBm ? (wid >> 2) : 0;
    const int dsw = wid & 3;
    const int h_base = static_cast<int>(blockIdx.x) * kBm;
    const int split_idx = static_cast<int>(blockIdx.y);
    const int tok_idx = static_cast<int>(blockIdx.z);
    if (split_idx >= n_splits || tok_idx >= n_tok) return;

    const int q_pos_end = (win_len > 0) ? max(0, pos_end + (tok_idx - (n_tok - 1))) : min(seq_len, max(0, pos_end + (tok_idx - (n_tok - 1))));
    const int tok_start_base = (win_len > 0) ? max(0, q_pos_end - win_len) : 0;
    int tok_start = tok_start_base;
    int tok_end = q_pos_end;
    if constexpr (kSplitStage1) {
        const int tps = attn_mla_split_tps(max(0, q_pos_end - tok_start_base), n_splits, split_size_tok);
        tok_start = tok_start_base + split_idx * tps;
        tok_end = min(q_pos_end, tok_start + tps);
    }
    const int b_off = tok_idx * n_q_heads;

    {
        const uint4* qn_u4 = reinterpret_cast<const uint4*>(q_nope_i8);
        const uint4* qr_u4 = reinterpret_cast<const uint4*>(q_rope_i8);
        for (int idx = tid; idx < kBm * kDcU4; idx += Policy::kThreads) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int qh = h_base + r;
            s_q[r * kDcU4 + (c ^ (r & 7))] = (qh < n_q_heads)
                ? __ldg(qn_u4 + (static_cast<size_t>(b_off) + static_cast<size_t>(qh)) * static_cast<size_t>(kDcU4) + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kBm * kDrU4) {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int qh = h_base + r;
            s_qr[r * kDrU4 + mla_rope_swz(r, c)] = (qh < n_q_heads)
                ? __ldg(qr_u4 + (static_cast<size_t>(b_off) + static_cast<size_t>(qh)) * static_cast<size_t>(kDrU4) + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kBm) {
            const int qh_s = h_base + tid;
            const bool ok_s = (qh_s < n_q_heads);
            const size_t sl_s = static_cast<size_t>(b_off) + static_cast<size_t>(qh_s);
            s_qn_sc[tid] = ok_s ? (ScaleOp::load(q_nope_sc, sl_s) * inv_sqrt_d) : 0.0f;
            s_qr_sc[tid] = ok_s ? (ScaleOp::load(q_rope_sc, sl_s) * inv_sqrt_d) : 0.0f;
            float mr = -1.0e30f;
            float lr = 0.0f;
            if (ok_s) {
                attn_sink_init(sinks_ptr, qh_s, split_idx, 0, mr, lr);
            }
            s_mrun[tid] = mr;
            s_lrun[tid] = lr;
        }
    }
    __syncthreads();

    float o0_a[kDSlicesW], o0_b[kDSlicesW], o1_a[kDSlicesW], o1_b[kDSlicesW];
    float o2_a[kWideBm ? kDSlicesW : 1], o2_b[kWideBm ? kDSlicesW : 1];
    float o3_a[kWideBm ? kDSlicesW : 1], o3_b[kWideBm ? kDSlicesW : 1];
#pragma unroll
    for (int s = 0; s < kDSlicesW; ++s) {
        o0_a[s] = 0.0f; o0_b[s] = 0.0f; o1_a[s] = 0.0f; o1_b[s] = 0.0f;
        if constexpr (kWideBm) {
            o2_a[s] = 0.0f; o2_b[s] = 0.0f; o3_a[s] = 0.0f; o3_b[s] = 0.0f;
        }
    }

    const int n_tiles = (tok_end > tok_start) ? ((tok_end - tok_start + kTileKv - 1) / kTileKv) : 0;

    if (n_tiles > 0) {
#pragma unroll 1
        for (int ph = 0; ph < kSlots; ++ph) {
            if (ph < n_tiles * 2) {
                mla_issue_half_async<ScaleOp, kHalfKv, kDcU4, kDrU4, kWarps, kSlots>(
                    ph, ph, tok_start, tok_end, seq_len, win_len,
                    c_kv_i8, c_kv_sc, k_rope_i8, k_rope_sc, s_kv, s_r, s_cs_raw, s_rs_raw
                );
            }
        }
        if constexpr (kSlots == 3) {
            if (n_tiles > 1) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int kv_base = tok_start + ti * kTileKv;
        const int s0 = kWideBm ? ((ti * 2) % 3) : 0;
        const int s1 = kWideBm ? ((s0 == 2) ? 0 : (s0 + 1)) : 1;
        const int sw_slot = (sw == 0) ? s0 : s1;
        const int kv_half_base = kv_base + sw * kHalfKv;

        const int lds_swz = lane & 7;
        const int a_col_h = lane >> 4;
        const int kv_r0 = ((lane >> 4) * 8) + (lane & 7);
        const int kv_r1 = kv_r0 + 16;
        const int kv_c_h = (lane >> 3) & 1;
        const uint32_t s_q_ld0 = smem_u32_addr(s_q + (qg * 16 + (lane & 15)) * kDcU4);
        const uint32_t s_k0_ld = smem_u32_addr(s_kv + (sw_slot * kHalfKv + (kWideBm ? kv_r0 : (sh * 16 + kv_r0))) * kDcU4);
        int32_t sc0[4] = {0, 0, 0, 0}, sc1[4] = {0, 0, 0, 0};
        int32_t sc2[4] = {0, 0, 0, 0}, sc3[4] = {0, 0, 0, 0};
#pragma unroll 2
        for (int du4 = 0; du4 < kDcU4; du4 += 2) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            const uint32_t k_off = static_cast<uint32_t>(((du4 + kv_c_h) ^ lds_swz) << 4);
            ldmatrix_x4(a0, a1, a2, a3, s_q_ld0 + static_cast<uint32_t>(((du4 + a_col_h) ^ lds_swz) << 4));
            ldmatrix_x4(b0, b1, b2, b3, s_k0_ld + k_off);
            mma_s8_m16n8k32(sc0[0], sc0[1], sc0[2], sc0[3], a0, a1, a2, a3, b0, b1, sc0[0], sc0[1], sc0[2], sc0[3]);
            mma_s8_m16n8k32(sc1[0], sc1[1], sc1[2], sc1[3], a0, a1, a2, a3, b2, b3, sc1[0], sc1[1], sc1[2], sc1[3]);
            if constexpr (kWideBm) {
                ldmatrix_x4(b0, b1, b2, b3, s_k0_ld + 8192u + k_off);
                mma_s8_m16n8k32(sc2[0], sc2[1], sc2[2], sc2[3], a0, a1, a2, a3, b0, b1, sc2[0], sc2[1], sc2[2], sc2[3]);
                mma_s8_m16n8k32(sc3[0], sc3[1], sc3[2], sc3[3], a0, a1, a2, a3, b2, b3, sc3[0], sc3[1], sc3[2], sc3[3]);
            }
        }

        const int r0 = qg * 16 + grp;
        const int r1 = r0 + 8;
        const bool vh0 = (h_base + r0 < n_q_heads);
        const bool vh1 = (h_base + r1 < n_q_heads);
        const float qn_sc0 = mla_lds_f32_vol(&s_qn_sc[r0]), qn_sc1 = mla_lds_f32_vol(&s_qn_sc[r1]);
        const int lt0 = tg * 2 + (kWideBm ? 0 : (sh * 16));
        const uint4* cs_slot = s_cs_raw[sw_slot];
        const uint4* rs_slot = s_rs_raw[sw_slot];
        constexpr int kNS = kWideBm ? 8 : 4;
        float s_r0[kNS], s_r1[kNS];
        {
            const float ca0 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 0), cb0 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 1);
            s_r0[0] = static_cast<float>(sc0[0]) * (qn_sc0 * ca0); s_r1[0] = static_cast<float>(sc0[2]) * (qn_sc1 * ca0);
            s_r0[1] = static_cast<float>(sc0[1]) * (qn_sc0 * cb0); s_r1[1] = static_cast<float>(sc0[3]) * (qn_sc1 * cb0);
            const float ca1 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 8), cb1 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 9);
            s_r0[2] = static_cast<float>(sc1[0]) * (qn_sc0 * ca1); s_r1[2] = static_cast<float>(sc1[2]) * (qn_sc1 * ca1);
            s_r0[3] = static_cast<float>(sc1[1]) * (qn_sc0 * cb1); s_r1[3] = static_cast<float>(sc1[3]) * (qn_sc1 * cb1);
            if constexpr (kWideBm) {
                const float ca2 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 16), cb2 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 17);
                s_r0[4] = static_cast<float>(sc2[0]) * (qn_sc0 * ca2); s_r1[4] = static_cast<float>(sc2[2]) * (qn_sc1 * ca2);
                s_r0[5] = static_cast<float>(sc2[1]) * (qn_sc0 * cb2); s_r1[5] = static_cast<float>(sc2[3]) * (qn_sc1 * cb2);
                const float ca3 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 24), cb3 = mla_load_sc_raw<ScaleOp>(cs_slot, lt0 + 25);
                s_r0[6] = static_cast<float>(sc3[0]) * (qn_sc0 * ca3); s_r1[6] = static_cast<float>(sc3[2]) * (qn_sc1 * ca3);
                s_r0[7] = static_cast<float>(sc3[1]) * (qn_sc0 * cb3); s_r1[7] = static_cast<float>(sc3[3]) * (qn_sc1 * cb3);
            }
        }
        {
            const uint32_t s_qr_ld0 = smem_u32_addr(s_qr + (qg * 16 + (lane & 15)) * kDrU4);
            const int qr_rsw = ((qg * 16 + (lane & 15)) >> 1) & 3;
            const int kr_rsw = (kv_r0 >> 1) & 3;
            const float qr_sc0 = mla_lds_f32_vol(&s_qr_sc[r0]), qr_sc1 = mla_lds_f32_vol(&s_qr_sc[r1]);
            const float inv_sc = (softcap > 0.0f) ? fast_rcp_f32(softcap) : 0.0f;
            constexpr int kRH = kWideBm ? 2 : 1;
#pragma unroll
            for (int rh = 0; rh < kRH; ++rh) {
                const int kv_rr = kWideBm ? (rh == 0 ? kv_r0 : kv_r1) : (sh * 16 + kv_r0);
                const uint32_t s_rh_ld = smem_u32_addr(s_r + (sw_slot * kHalfKv + kv_rr) * kDrU4);
                int32_t sra[4] = {0, 0, 0, 0}, srb[4] = {0, 0, 0, 0};
#pragma unroll
                for (int du4 = 0; du4 < kDrU4; du4 += 2) {
                    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, s_rh_ld + static_cast<uint32_t>(((du4 + kv_c_h) ^ kr_rsw) << 4));
                    ldmatrix_x4(a0, a1, a2, a3, s_qr_ld0 + static_cast<uint32_t>(((du4 + a_col_h) ^ qr_rsw) << 4));
                    mma_s8_m16n8k32(sra[0], sra[1], sra[2], sra[3], a0, a1, a2, a3, b0, b1, sra[0], sra[1], sra[2], sra[3]);
                    mma_s8_m16n8k32(srb[0], srb[1], srb[2], srb[3], a0, a1, a2, a3, b2, b3, srb[0], srb[1], srb[2], srb[3]);
                }
                const int b = rh * 4;
                const int lb = lt0 + rh * 16;
                const float rs0 = mla_load_sc_raw<ScaleOp>(rs_slot, lb + 0), rs1 = mla_load_sc_raw<ScaleOp>(rs_slot, lb + 1);
                const float rs2 = mla_load_sc_raw<ScaleOp>(rs_slot, lb + 8), rs3 = mla_load_sc_raw<ScaleOp>(rs_slot, lb + 9);
                s_r0[b + 0] = mla_fold_rope_score(vh0, kv_half_base + lb + 0, tok_end, s_r0[b + 0], sra[0], qr_sc0, rs0, softcap, inv_sc);
                s_r0[b + 1] = mla_fold_rope_score(vh0, kv_half_base + lb + 1, tok_end, s_r0[b + 1], sra[1], qr_sc0, rs1, softcap, inv_sc);
                s_r0[b + 2] = mla_fold_rope_score(vh0, kv_half_base + lb + 8, tok_end, s_r0[b + 2], srb[0], qr_sc0, rs2, softcap, inv_sc);
                s_r0[b + 3] = mla_fold_rope_score(vh0, kv_half_base + lb + 9, tok_end, s_r0[b + 3], srb[1], qr_sc0, rs3, softcap, inv_sc);
                s_r1[b + 0] = mla_fold_rope_score(vh1, kv_half_base + lb + 0, tok_end, s_r1[b + 0], sra[2], qr_sc1, rs0, softcap, inv_sc);
                s_r1[b + 1] = mla_fold_rope_score(vh1, kv_half_base + lb + 1, tok_end, s_r1[b + 1], sra[3], qr_sc1, rs1, softcap, inv_sc);
                s_r1[b + 2] = mla_fold_rope_score(vh1, kv_half_base + lb + 8, tok_end, s_r1[b + 2], srb[2], qr_sc1, rs2, softcap, inv_sc);
                s_r1[b + 3] = mla_fold_rope_score(vh1, kv_half_base + lb + 9, tok_end, s_r1[b + 3], srb[3], qr_sc1, rs3, softcap, inv_sc);
            }
        }

        float m0_raw = fmaxf(fmaxf(s_r0[0], s_r0[1]), fmaxf(s_r0[2], s_r0[3]));
        float m1_raw = fmaxf(fmaxf(s_r1[0], s_r1[1]), fmaxf(s_r1[2], s_r1[3]));
        if constexpr (kWideBm) {
            m0_raw = fmaxf(m0_raw, fmaxf(fmaxf(s_r0[4], s_r0[5]), fmaxf(s_r0[6], s_r0[7])));
            m1_raw = fmaxf(m1_raw, fmaxf(fmaxf(s_r1[4], s_r1[5]), fmaxf(s_r1[6], s_r1[7])));
        }
        const float lm0 = mla_quad_max_f32(m0_raw);
        const float lm1 = mla_quad_max_f32(m1_raw);
        if (tg == 0) {
            s_lmax[k_slot_id * kBm + r0] = lm0;
            s_lmax[k_slot_id * kBm + r1] = lm1;
        }
        float vs_max = fmaxf(mla_load_sc_raw<ScaleOp>(s_cs_raw[s0], lane), mla_load_sc_raw<ScaleOp>(s_cs_raw[s1], lane));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vs_max = fmaxf(vs_max, __shfl_xor_sync(0xFFFFFFFFu, vs_max, off));
        }
        __syncthreads();

        constexpr float kLog2e = 1.44269504f;
        const float inv_vsm = (vs_max > 0.0f) ? (255.0f * fast_rcp_f32(vs_max)) : 0.0f;
        {
            float m_all0 = fmaxf(mla_lds_f32_vol(&s_lmax[r0]), mla_lds_f32_vol(&s_lmax[kBm + r0]));
            float m_all1 = fmaxf(mla_lds_f32_vol(&s_lmax[r1]), mla_lds_f32_vol(&s_lmax[kBm + r1]));
            if constexpr (kKWarps == 4) {
                m_all0 = fmaxf(m_all0, fmaxf(mla_lds_f32_vol(&s_lmax[2 * kBm + r0]), mla_lds_f32_vol(&s_lmax[3 * kBm + r0])));
                m_all1 = fmaxf(m_all1, fmaxf(mla_lds_f32_vol(&s_lmax[2 * kBm + r1]), mla_lds_f32_vol(&s_lmax[3 * kBm + r1])));
            }
            const float nlm0 = -m_all0 * kLog2e;
            const float nlm1 = -m_all1 * kLog2e;
            float ls0 = 0.0f, ls1 = 0.0f;
            constexpr int kKH = kWideBm ? 2 : 1;
#pragma unroll
            for (int kh = 0; kh < kKH; ++kh) {
                const int b = kh * 4;
                const int ltb = lt0 + kh * 16;
                const float cs0 = mla_load_sc_raw<ScaleOp>(cs_slot, ltb + 0) * inv_vsm;
                const float cs1 = mla_load_sc_raw<ScaleOp>(cs_slot, ltb + 1) * inv_vsm;
                const float cs2 = mla_load_sc_raw<ScaleOp>(cs_slot, ltb + 8) * inv_vsm;
                const float cs3 = mla_load_sc_raw<ScaleOp>(cs_slot, ltb + 9) * inv_vsm;
                const bool t0_ok = (kv_half_base + ltb < tok_end);
                const bool t1_ok = (kv_half_base + ltb + 1 < tok_end);
                const bool t2_ok = (kv_half_base + ltb + 8 < tok_end);
                const bool t3_ok = (kv_half_base + ltb + 9 < tok_end);
                const float a0 = (vh0 && t0_ok) ? mla_hw_exp2f(fmaf(s_r0[b + 0], kLog2e, nlm0)) : 0.0f;
                const float a1 = (vh0 && t1_ok) ? mla_hw_exp2f(fmaf(s_r0[b + 1], kLog2e, nlm0)) : 0.0f;
                const float a2 = (vh0 && t2_ok) ? mla_hw_exp2f(fmaf(s_r0[b + 2], kLog2e, nlm0)) : 0.0f;
                const float a3 = (vh0 && t3_ok) ? mla_hw_exp2f(fmaf(s_r0[b + 3], kLog2e, nlm0)) : 0.0f;
                ls0 += (a0 + a1) + (a2 + a3);
                const int p_col = sw * 8 + (kWideBm ? kh : sh) * 4 + tg;
                s_p[r0][p_col] = mla_q_u8_fma(a0, cs0) | (mla_q_u8_fma(a1, cs1) << 8u) | (mla_q_u8_fma(a2, cs2) << 16u) | (mla_q_u8_fma(a3, cs3) << 24u);
                const float b0 = (vh1 && t0_ok) ? mla_hw_exp2f(fmaf(s_r1[b + 0], kLog2e, nlm1)) : 0.0f;
                const float b1 = (vh1 && t1_ok) ? mla_hw_exp2f(fmaf(s_r1[b + 1], kLog2e, nlm1)) : 0.0f;
                const float b2 = (vh1 && t2_ok) ? mla_hw_exp2f(fmaf(s_r1[b + 2], kLog2e, nlm1)) : 0.0f;
                const float b3 = (vh1 && t3_ok) ? mla_hw_exp2f(fmaf(s_r1[b + 3], kLog2e, nlm1)) : 0.0f;
                ls1 += (b0 + b1) + (b2 + b3);
                s_p[r1][p_col] = mla_q_u8_fma(b0, cs0) | (mla_q_u8_fma(b1, cs1) << 8u) | (mla_q_u8_fma(b2, cs2) << 16u) | (mla_q_u8_fma(b3, cs3) << 24u);
            }
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            if (tg == 0) {
                s_lsum[k_slot_id * kBm + r0] = ls0;
                s_lsum[k_slot_id * kBm + r1] = ls1;
            }
        }
        __syncthreads();

        const int p_r0 = qsg * 32 + grp;
        const int ml_bit = ti & 1;
        const float rv0 = mla_rescale_o_row<kBm, kDSlicesW, kKWarps>(p_r0, ml_bit, dsw, tg, vs_max, s_mrun, s_lrun, s_lmax, s_lsum, o0_a, o0_b);
        const float rv1 = mla_rescale_o_row<kBm, kDSlicesW, kKWarps>(p_r0 + 8, ml_bit, dsw, tg, vs_max, s_mrun, s_lrun, s_lmax, s_lsum, o1_a, o1_b);
        float rv2 = 0.0f, rv3 = 0.0f;
        if constexpr (kWideBm) {
            rv2 = mla_rescale_o_row<kBm, kDSlicesW, kKWarps>(p_r0 + 16, ml_bit, dsw, tg, vs_max, s_mrun, s_lrun, s_lmax, s_lsum, o2_a, o2_b);
            rv3 = mla_rescale_o_row<kBm, kDSlicesW, kKWarps>(p_r0 + 24, ml_bit, dsw, tg, vs_max, s_mrun, s_lrun, s_lmax, s_lsum, o3_a, o3_b);
        }

#pragma unroll 1
        for (int vh = 0; vh < 2; ++vh) {
            const int v_slot = kWideBm ? ((ti * 2 + vh) % 3) : vh;
            const uint32_t* sp_base = &s_p[p_r0][vh * 8 + tg];
            const uint32_t pa0 = mla_lds_u32_vol(sp_base);
            const uint32_t pa1 = mla_lds_u32_vol(sp_base + 8 * kPStride);
            const uint32_t pa2 = mla_lds_u32_vol(sp_base + 4);
            const uint32_t pa3 = mla_lds_u32_vol(sp_base + 8 * kPStride + 4);
            uint32_t pb0 = 0u, pb1 = 0u, pb2 = 0u, pb3 = 0u;
            if constexpr (kWideBm) {
                pb0 = mla_lds_u32_vol(sp_base + 16 * kPStride);
                pb1 = mla_lds_u32_vol(sp_base + 24 * kPStride);
                pb2 = mla_lds_u32_vol(sp_base + 16 * kPStride + 4);
                pb3 = mla_lds_u32_vol(sp_base + 24 * kPStride + 4);
            }
            const uint32_t s_v_ld0 = smem_u32_addr(s_kv + (v_slot * kHalfKv + lane) * kDcU4);
            {
                uint32_t m0, m1, m2, m3;
                ldmatrix_x4_trans(m0, m1, m2, m3, s_v_ld0 + static_cast<uint32_t>(((dsw * kDPairs) ^ (lane & 7)) << 4));
#pragma unroll
                for (int dp = 0; dp < kDPairs; ++dp) {
                    const int ds_ev = dp * 2;
                    const int ds_od = dp * 2 + 1;
                    int32_t h0 = 0x4B400000, h1 = 0x4B400000, h2 = 0x4B400000, h3 = 0x4B400000;
                    uint32_t vb0 = mla_prmt_b32(m0, m1, 0x6420u), vb1 = mla_prmt_b32(m2, m3, 0x6420u);
                    mma_u8s8_m16n8k32(h0, h1, h2, h3, pa0, pa1, pa2, pa3, vb0, vb1, h0, h1, h2, h3);
                    o0_a[ds_ev] = fmaf(__int_as_float(h0), rv0, o0_a[ds_ev]); o0_b[ds_ev] = fmaf(__int_as_float(h1), rv0, o0_b[ds_ev]);
                    o1_a[ds_ev] = fmaf(__int_as_float(h2), rv1, o1_a[ds_ev]); o1_b[ds_ev] = fmaf(__int_as_float(h3), rv1, o1_b[ds_ev]);
                    if constexpr (kWideBm) {
                        int32_t g0 = 0x4B400000, g1 = 0x4B400000, g2 = 0x4B400000, g3 = 0x4B400000;
                        mma_u8s8_m16n8k32(g0, g1, g2, g3, pb0, pb1, pb2, pb3, vb0, vb1, g0, g1, g2, g3);
                        o2_a[ds_ev] = fmaf(__int_as_float(g0), rv2, o2_a[ds_ev]); o2_b[ds_ev] = fmaf(__int_as_float(g1), rv2, o2_b[ds_ev]);
                        o3_a[ds_ev] = fmaf(__int_as_float(g2), rv3, o3_a[ds_ev]); o3_b[ds_ev] = fmaf(__int_as_float(g3), rv3, o3_b[ds_ev]);
                    }
                    h0 = 0x4B400000; h1 = 0x4B400000; h2 = 0x4B400000; h3 = 0x4B400000;
                    vb0 = mla_prmt_b32(m0, m1, 0x7531u); vb1 = mla_prmt_b32(m2, m3, 0x7531u);
                    if (dp + 1 < kDPairs) {
                        const uint32_t ncol_off = static_cast<uint32_t>(((dsw * kDPairs + dp + 1) ^ (lane & 7)) << 4);
                        ldmatrix_x4_trans(m0, m1, m2, m3, s_v_ld0 + ncol_off);
                    }
                    mma_u8s8_m16n8k32(h0, h1, h2, h3, pa0, pa1, pa2, pa3, vb0, vb1, h0, h1, h2, h3);
                    o0_a[ds_od] = fmaf(__int_as_float(h0), rv0, o0_a[ds_od]); o0_b[ds_od] = fmaf(__int_as_float(h1), rv0, o0_b[ds_od]);
                    o1_a[ds_od] = fmaf(__int_as_float(h2), rv1, o1_a[ds_od]); o1_b[ds_od] = fmaf(__int_as_float(h3), rv1, o1_b[ds_od]);
                    if constexpr (kWideBm) {
                        int32_t g0 = 0x4B400000, g1 = 0x4B400000, g2 = 0x4B400000, g3 = 0x4B400000;
                        mma_u8s8_m16n8k32(g0, g1, g2, g3, pb0, pb1, pb2, pb3, vb0, vb1, g0, g1, g2, g3);
                        o2_a[ds_od] = fmaf(__int_as_float(g0), rv2, o2_a[ds_od]); o2_b[ds_od] = fmaf(__int_as_float(g1), rv2, o2_b[ds_od]);
                        o3_a[ds_od] = fmaf(__int_as_float(g2), rv3, o3_a[ds_od]); o3_b[ds_od] = fmaf(__int_as_float(g3), rv3, o3_b[ds_od]);
                    }
                }
            }
            if constexpr (kSlots == 3) {
                if (vh == 1 && ti + 1 < n_tiles) {
                    cp_async_wait_group<0>();
                }
            }
            __syncthreads();
            const int nxt_h = 2 * ti + kSlots + vh;
            if (nxt_h < n_tiles * 2) {
                mla_issue_half_async<ScaleOp, kHalfKv, kDcU4, kDrU4, kWarps, kSlots>(
                    nxt_h, v_slot, tok_start, tok_end, seq_len, win_len,
                    c_kv_i8, c_kv_sc, k_rope_i8, k_rope_sc, s_kv, s_r, s_cs_raw, s_rs_raw
                );
                if constexpr (kSlots == 3) {
                    if (vh == 0) {
                        cp_async_wait_group<2>();
                    } else {
                        cp_async_wait_group<1>();
                    }
                } else {
                    if (vh == 0) {
                        cp_async_wait_group<1>();
                    } else {
                        cp_async_wait_group<0>();
                        __syncthreads();
                    }
                }
            } else if constexpr (kSlots == 2) {
                if (vh == 1 && ti + 1 < n_tiles) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                }
            }
        }
    }

    int e_tid = static_cast<int>(threadIdx.x);
    int e_h_base = static_cast<int>(blockIdx.x) * kBm;
    int e_split_idx = static_cast<int>(blockIdx.y);
    int e_tok_idx = static_cast<int>(blockIdx.z);
    asm volatile("" : "+r"(e_tid), "+r"(e_h_base), "+r"(e_split_idx), "+r"(e_tok_idx));
    const int e_wid = e_tid >> 5, e_lane = e_tid & 31, e_grp = e_lane >> 2, e_tg = e_lane & 3;
    const int e_qsg = kWideBm ? (e_wid >> 2) : 0;
    const int e_dsw = e_wid & 3;
    const int e_b_off = e_tok_idx * n_q_heads;
    const int p_r0 = e_qsg * 32 + e_grp;
    const int p_r1 = p_r0 + 8;
    const int p_r2 = kWideBm ? (p_r0 + 16) : 0;
    const int p_r3 = kWideBm ? (p_r0 + 24) : 0;
    const bool p_vh0 = (e_h_base + p_r0 < n_q_heads);
    const bool p_vh1 = (e_h_base + p_r1 < n_q_heads);
    const bool p_vh2 = kWideBm && (e_h_base + p_r2 < n_q_heads);
    const bool p_vh3 = kWideBm && (e_h_base + p_r3 < n_q_heads);
    const float lr0_f = mla_lds_f32_vol(&s_lrun[p_r0]);
    const float lr1_f = mla_lds_f32_vol(&s_lrun[p_r1]);
    const float lr2_f = kWideBm ? mla_lds_f32_vol(&s_lrun[p_r2]) : 0.0f;
    const float lr3_f = kWideBm ? mla_lds_f32_vol(&s_lrun[p_r3]) : 0.0f;
    const float inv_l0 = (lr0_f > 1.0e-30f) ? fast_rcp_f32(lr0_f) : 0.0f;
    const float inv_l1 = (lr1_f > 1.0e-30f) ? fast_rcp_f32(lr1_f) : 0.0f;
    const float inv_l2 = (kWideBm && lr2_f > 1.0e-30f) ? fast_rcp_f32(lr2_f) : 0.0f;
    const float inv_l3 = (kWideBm && lr3_f > 1.0e-30f) ? fast_rcp_f32(lr3_f) : 0.0f;
    float* s_out = reinterpret_cast<float*>(s_kv);
    constexpr int kHFrags = kWideBm ? 4 : 2;
#pragma unroll
    for (int hf = 0; hf < kHFrags; ++hf) {
        const bool vh = (hf == 0) ? p_vh0 : ((hf == 1) ? p_vh1 : ((hf == 2) ? p_vh2 : p_vh3));
        const float il = (hf == 0) ? inv_l0 : ((hf == 1) ? inv_l1 : ((hf == 2) ? inv_l2 : inv_l3));
        if (vh) {
            const int wr_sw = ((e_grp & 1) << 4) | (e_grp >> 1);
            float* s_row = s_out + ((e_qsg * 4 + e_dsw) * 8 + e_grp) * kDvW;
#pragma unroll
            for (int dp = 0; dp < kDPairs; ++dp) {
                const int c0 = dp * 16 + e_tg * 4;
                const int ds_ev = dp * 2;
                const int ds_od = dp * 2 + 1;
                float va_e = (hf == 0) ? o0_a[ds_ev] : o1_a[ds_ev];
                float va_o = (hf == 0) ? o0_a[ds_od] : o1_a[ds_od];
                float vb_e = (hf == 0) ? o0_b[ds_ev] : o1_b[ds_ev];
                float vb_o = (hf == 0) ? o0_b[ds_od] : o1_b[ds_od];
                if constexpr (kWideBm) {
                    if (hf == 2) { va_e = o2_a[ds_ev]; va_o = o2_a[ds_od]; vb_e = o2_b[ds_ev]; vb_o = o2_b[ds_od]; }
                    else if (hf == 3) { va_e = o3_a[ds_ev]; va_o = o3_a[ds_od]; vb_e = o3_b[ds_ev]; vb_o = o3_b[ds_od]; }
                }
                s_row[(c0 + 0) ^ wr_sw] = va_e * il;
                s_row[(c0 + 1) ^ wr_sw] = va_o * il;
                s_row[(c0 + 2) ^ wr_sw] = vb_e * il;
                s_row[(c0 + 3) ^ wr_sw] = vb_o * il;
            }
        }
        __syncthreads();
        for (int r = 0; r < 8; ++r) {
            const int qh = e_h_base + e_qsg * 32 + hf * 8 + r;
            if (qh < n_q_heads) {
                const size_t bh = static_cast<size_t>(e_b_off) + static_cast<size_t>(qh);
                const size_t ml_idx = static_cast<size_t>(e_split_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads) + bh;
                float* dst = kSplitStage1
                    ? (reinterpret_cast<float*>(part_o) + ml_idx * static_cast<size_t>(kDc))
                    : (d_out + bh * static_cast<size_t>(kDc));
                const int rd_sw = ((r & 1) << 4) | ((r & 4) >> 1);
                const bool swp = (r & 2) != 0;
                const float* s_row = s_out + ((e_qsg * 4 + e_dsw) * 8 + r) * kDvW;
                float2* dst2 = reinterpret_cast<float2*>(dst + e_dsw * kDvW);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int lc = k * 32 + e_lane;
                    const float2 fv = *reinterpret_cast<const float2*>(s_row + ((lc * 2) ^ rd_sw));
                    dst2[lc] = swp ? make_float2(fv.y, fv.x) : fv;
                }
            }
        }
        __syncthreads();
    }
    if constexpr (kSplitStage1) {
        if (e_tid < kBm && e_h_base + e_tid < n_q_heads) {
            const size_t ml = static_cast<size_t>(e_split_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads)
                + static_cast<size_t>(e_b_off) + static_cast<size_t>(e_h_base + e_tid);
            part_m[ml] = mla_lds_f32_vol(&s_mrun[(n_tiles & 1) * kBm + e_tid]);
            part_l[ml] = mla_lds_f32_vol(&s_lrun[e_tid]);
        }
    }
}
// @section:end attn_mla_decode_imma

// @section:begin attn_swa_softcap_decode
template <typename Widths, typename KBits, typename VBits, typename ScaleOp, int kWpl, int kWph>
struct AttnSwaKvStep {
    const int32_t* __restrict__ q_q;
    const void* __restrict__ q_scales;
    const void* __restrict__ k_data;
    const void* __restrict__ k_lo;
    const void* __restrict__ k_scales;
    const void* __restrict__ v_data;
    const void* __restrict__ v_lo;
    const void* __restrict__ v_scales;

    __device__ __forceinline__ void prepare(
        int q_head, int n_q_heads, int n_kv_heads, size_t bh, int lane, float inv_sqrt_d,
        int32_t q_reg[kWpl], int32_t& qr_reg, float& qs_scaled, float& unused_b, int& kv_head
    ) const {
        const int gqa_group = (n_kv_heads > 0) ? (n_q_heads / n_kv_heads) : 1;
        kv_head = (gqa_group > 1) ? (q_head / gqa_group) : q_head;
        qs_scaled = ScaleOp::load(q_scales, bh) * inv_sqrt_d * KBits::scale_mul();
        unused_b = 0.0f;
        qr_reg = 0;
        attn_mla_swa_load_q_i32<kWpl, kWph>(q_q, bh, lane, q_reg);
    }

    template <typename ExpOp>
    __device__ __forceinline__ void step(
        int slot, int kv_head, int kv_cap, int lane, const int32_t q_reg[kWpl], int32_t,
        float qs_scaled, float, float softcap, float inv_softcap,
        float o_reg[kWpl][4], float& m_i, float& l_i
    ) const {
        const size_t row = static_cast<size_t>(kv_head) * static_cast<size_t>(kv_cap) + static_cast<size_t>(slot);
        const AttnPlaneView kp{
            reinterpret_cast<const uint32_t*>(k_data) + row * static_cast<size_t>(Widths::kK0W),
            (Widths::kK1W > 0 && k_lo != nullptr) ? (reinterpret_cast<const uint32_t*>(k_lo) + row * static_cast<size_t>(Widths::kK1W)) : nullptr,
            k_scales,
            row,
        };
        const float ks = ScaleOp::load(kp.scales, kp.scale_idx);
        int32_t dot = 0;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                dot = dp4a_s8(q_reg[wi], KBits::decode(kp, w_idx), dot);
            }
        }
        const float raw_score = static_cast<float>(warp_sum_i32(dot)) * (qs_scaled * ks);
        float alpha = 0.0f;
        float p = 0.0f;
        attn_mla_swa_online_step<ExpOp>(raw_score, softcap, inv_softcap, m_i, l_i, alpha, p);

        const AttnPlaneView vp{
            reinterpret_cast<const uint32_t*>(v_data) + row * static_cast<size_t>(Widths::kV0W),
            (Widths::kV1W > 0 && v_lo != nullptr) ? (reinterpret_cast<const uint32_t*>(v_lo) + row * static_cast<size_t>(Widths::kV1W)) : nullptr,
            v_scales,
            row,
        };
        const float pv = p * (ScaleOp::load(vp.scales, vp.scale_idx) * VBits::scale_mul());
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                attn_v_accum_s8x4(o_reg[wi], VBits::decode(vp, w_idx), pv, alpha);
            }
        }
    }
};

template <typename Policy, typename KBits, typename VBits, typename ScaleOp, typename ExpOp, bool kSplitStage1>
__device__ __forceinline__ void attn_swa_softcap_decode_impl(
    const int32_t* __restrict__ q_q,
    const void* __restrict__ q_scales,
    const void* __restrict__ k_data,
    const void* __restrict__ k_lo,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_data,
    const void* __restrict__ v_lo,
    const void* __restrict__ v_scales,
    // FP32_BOUNDARY(reason=host_boundary, proof=SWA/softcap/sinks decode output [T, H_q, D] when Split-KV off; 4*T*H*D bytes)
    float* __restrict__ d_out,
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV partial O [S, T*H_q, D/4] merged deterministically by Stage-2)
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_tok,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    int pos_end,
    int win_len,
    int n_splits,
    int split_size_tok,
    float inv_sqrt_d,
    float softcap,
    const float* __restrict__ sinks_ptr
) {
    // Circular SWA ring-buffer (pos % win_len) + Gemma-style tanh softcap + virtual attention sinks.
    // Reuses KvBits_*, AttnScale_*, AttnExp_*, attn_merge_warps_to_regs; 0 BAR.SYNC inside KV loop.
    using W = AttnKvWidths<Policy::kHeadDim, KBits, VBits>;
    constexpr int kWph = W::kWph;
    constexpr int kWpl = (kWph + 31) / 32;
    const AttnSwaKvStep<W, KBits, VBits, ScaleOp, kWpl, kWph> kv{
        q_q, q_scales, k_data, k_lo, k_scales, v_data, v_lo, v_scales
    };
    const AttnMlaSwaOut out{d_out, part_o, part_m, part_l, sinks_ptr};
    attn_mla_swa_decode_core<Policy, ExpOp, kWpl, kWph, kSplitStage1>(
        kv, out, n_tok, n_q_heads, n_kv_heads, seq_len, pos_end, win_len, n_splits, split_size_tok, inv_sqrt_d, softcap
    );
}
// @section:end attn_swa_softcap_decode

}  // namespace gpu_triage_cg
