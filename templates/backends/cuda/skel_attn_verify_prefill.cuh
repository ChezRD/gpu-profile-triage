#pragma once
// Quantized Attention Verify Parity, Page Retrieval & Varlen/Bidir Prefill Extensions.
// Reuses KvBits_*, AttnScale_*, AttnPack_* from skel_attn_decode.cuh (0 duplicated bit-plane decoders).
//   - attn_verify_paged_stage1_impl / attn_verify_paged_reduce_impl: k4v2..q8 (incl. k5v5_peel_hi4),
//     paged_4k + block_tables + active_pages + prefix_len, unified quantized q_q/q_sc_ue8m7, 1-read
//     multi-query reuse, lossless -18.0f CTA-uniform V-Skip, lazy binade rebase, and deterministic
//     Split-KV partials (fp32 | i16_ue8m7 part_o_i16/part_o_sc | Q15.16 part_out_q16/part_lse_q16).
//   - attn_verify_k5v5_imma_impl: 1-Read k5v5 IMMA.16832.S8 verify across M<=24 x GQA (sm_80+, 0 ATOM/RED).
//   - attn_retrieve_2stage_impl: 2-stage VRAM page retrieval (1b XNOR page-max -> 4b Q4 -> 257-bin hist
//     with mandatory sink/recent reserved first; 0 duplicates, 0 global ATOM).
//   - attn_prefill_varlen_bidir_impl: D=64..512, ragged cu_seqlens, 3-mode bidir + Warp-Split-Q + mask_cut.
// Zero #if __CUDA_ARCH__, zero ATOM/RED, zero FP16/BF16 KV, CTA-uniform barriers (BAN-10).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_verify_imma_rowmap
__device__ __forceinline__ void attn_verify_map_row_indices(
    int m_base, int r_loc, int gqa, int kv_h, int n_q_heads, int n_tok, int split_idx,
    size_t& out_row, size_t& ml_idx
) {
    const int r_glb = m_base + r_loc;
    const int tq = r_glb / gqa;
    const int qh = kv_h * gqa + (r_glb - tq * gqa);
    out_row = static_cast<size_t>(tq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
    ml_idx = static_cast<size_t>(split_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads) + out_row;
}
// @section:end attn_verify_imma_rowmap

// @section:begin attn_verify_vskip_helpers
__device__ __forceinline__ float attn_hw_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int kThreads, int kPageU32, int kPgWords>
__device__ __forceinline__ bool attn_verify_stage_page_smem(
    uint32_t* s_pg,
    const uint32_t* __restrict__ kv_pages,
    const int32_t* __restrict__ block_tables,
    int kv_h, int lpid, int lpid_start, int lpid_end, int max_pages, int pages_per_head,
    bool pg_u4_ok, int tid
) {
    const int ppid = (block_tables != nullptr && lpid < max_pages)
        ? block_tables[static_cast<size_t>(kv_h) * static_cast<size_t>(max_pages) + static_cast<size_t>(lpid)]
        : lpid;
    const bool pg_ok = (lpid >= lpid_start) && (lpid <= lpid_end) && (ppid >= 0 && ppid < pages_per_head);
    if (pg_ok) {
        const uint32_t* pg = kv_pages
            + (static_cast<size_t>(kv_h) * static_cast<size_t>(pages_per_head) + static_cast<size_t>(ppid))
            * static_cast<size_t>(kPageU32);
        if (pg_u4_ok) {
            constexpr int kPgVec4 = kPgWords >> 2;
            const uint4* src4 = reinterpret_cast<const uint4*>(pg);
            uint4* dst4 = reinterpret_cast<uint4*>(s_pg);
            for (int base = 0; base < kPgVec4; base += kThreads) {
                const int i = base + tid;
                if (i < kPgVec4) dst4[i] = src4[i];
            }
        } else {
            for (int base = 0; base < kPgWords; base += kThreads) {
                const int i = base + tid;
                if (i < kPgWords) s_pg[i] = pg[i];
            }
        }
    }
    return pg_ok;
}

__device__ __forceinline__ int32_t attn_q15_16_pack(float v) {
    const float sc = fminf(fmaxf(v * 65536.0f, -2147483520.0f), 2147483520.0f);
    return __float2int_rn(sc);
}

template <int kHeadDim, int kWpl>
__device__ __forceinline__ void attn_store_f32_row(
    float* __restrict__ dst_base,
    const float (&vals)[kWpl][4],
    float inv_l,
    int lane
) {
    constexpr int kWph = kHeadDim / 4;
    float4* dst = reinterpret_cast<float4*>(dst_base);
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        const int w_idx = wi * 32 + lane;
        if (w_idx < kWph) {
            dst[w_idx] = make_float4(
                vals[wi][0] * inv_l,
                vals[wi][1] * inv_l,
                vals[wi][2] * inv_l,
                vals[wi][3] * inv_l
            );
        }
    }
}

template <int kHeadDim, int kPartMode, int kWpl, typename OutOp>
__device__ __forceinline__ void attn_emit_verify_row(
    typename OutOp::PtrT __restrict__ out_ptr, uint16_t* __restrict__ out_scales,
    float* __restrict__ part_o_f32,
    int16_t* __restrict__ part_o_i16, uint16_t* __restrict__ part_o_sc,
    int32_t* __restrict__ part_out_q16, int32_t* __restrict__ part_lse_q16,
    float* __restrict__ part_m, float* __restrict__ part_l,
    const float (&flat_o)[kWpl][4], int n_splits, size_t out_row, size_t ml_idx,
    float m_val, float l_val, int lane
) {
    constexpr int kWph = kHeadDim / 4;
    const float inv_l = (l_val > 0.0f) ? fast_rcp_f32(l_val) : 0.0f;
    if (n_splits == 1 && out_ptr != nullptr) {
        OutOp::template store<kHeadDim, kWpl>(out_ptr, out_scales, flat_o, inv_l, out_row, lane);
        return;
    }
    if constexpr (kPartMode == 1) {
        uint32_t lmax_u = 0u;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            if (wi * 32 + lane < kWph) {
#pragma unroll
                for (int c = 0; c < 4; ++c) lmax_u = absmax_bits_u32(lmax_u, flat_o[wi][c] * inv_l);
            }
        }
        const float wmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const float raw_sc = (wmax > 1e-30f) ? (wmax * fast_rcp_f32(32767.0f)) : 0.0f;
        float q_sc = 0.0f;
        if (lane == 0) {
            const uint16_t sb = f32_to_ue8m7(raw_sc);
            part_o_sc[ml_idx] = sb;
            q_sc = ue8m7_to_f32(sb);
        }
        q_sc = __shfl_sync(0xFFFFFFFFu, q_sc, 0);
        const float inv_sc = (q_sc > 1e-30f) ? fast_rcp_f32(q_sc) : 0.0f;
        short4* dst = reinterpret_cast<short4*>(part_o_i16 + ml_idx * static_cast<size_t>(kHeadDim));
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                dst[w_idx] = make_short4(
                    static_cast<int16_t>(__float2int_rn(fminf(fmaxf(flat_o[wi][0] * inv_l * inv_sc, -32767.0f), 32767.0f))),
                    static_cast<int16_t>(__float2int_rn(fminf(fmaxf(flat_o[wi][1] * inv_l * inv_sc, -32767.0f), 32767.0f))),
                    static_cast<int16_t>(__float2int_rn(fminf(fmaxf(flat_o[wi][2] * inv_l * inv_sc, -32767.0f), 32767.0f))),
                    static_cast<int16_t>(__float2int_rn(fminf(fmaxf(flat_o[wi][3] * inv_l * inv_sc, -32767.0f), 32767.0f)))
                );
            }
        }
    } else if constexpr (kPartMode == 2) {
        int4* dst = reinterpret_cast<int4*>(part_out_q16 + ml_idx * static_cast<size_t>(kHeadDim));
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                dst[w_idx] = make_int4(
                    attn_q15_16_pack(flat_o[wi][0] * inv_l),
                    attn_q15_16_pack(flat_o[wi][1] * inv_l),
                    attn_q15_16_pack(flat_o[wi][2] * inv_l),
                    attn_q15_16_pack(flat_o[wi][3] * inv_l)
                );
            }
        }
        if (lane == 0) {
            const float lse_v = (l_val > 0.0f) ? (m_val + 0.6931471805599453f * __log2f(l_val)) : -32767.0f;
            part_lse_q16[ml_idx] = (l_val > 0.0f) ? attn_q15_16_pack(lse_v) : -2147483520;
        }
    } else {
        attn_store_f32_row<kHeadDim, kWpl>(part_o_f32 + ml_idx * static_cast<size_t>(kHeadDim), flat_o, inv_l, lane);
    }
    if (lane == 0) {
        part_m[ml_idx] = (l_val > 0.0f) ? m_val : -1.0e30f;
        part_l[ml_idx] = l_val;
    }
}

struct AttnVerifyPartOut {
    // FP32_BOUNDARY(reason=split_partial, proof=Split-KV FP32 partial O [S, T, H_q, D] when part_mode==0)
    float* __restrict__ part_o_f32;
    int16_t* __restrict__ part_o_i16;
    uint16_t* __restrict__ part_o_sc;
    int32_t* __restrict__ part_out_q16;
    int32_t* __restrict__ part_lse_q16;
    float* __restrict__ part_m;
    float* __restrict__ part_l;
};

template <int kHeadDim, int kPageTokens>
__device__ __forceinline__ void attn_verify_split_bounds(
    const int32_t* __restrict__ active_pages, int kv_h, int seq_len, int split_size_tok, int n_splits, int split_idx,
    int& t_start, int& t_end, float& rebase_th
) {
    const int eff_kv = (active_pages != nullptr)
        ? min(seq_len, max(0, active_pages[kv_h]) * kPageTokens)
        : seq_len;
    const int ns = max(1, n_splits);
    const int tps = (split_size_tok > 0) ? split_size_tok : div_pos_i32(eff_kv + ns - 1, ns);
    t_start = split_idx * tps;
    t_end = min(eff_kv, t_start + tps);
    rebase_th = fast_sqrt_f32(static_cast<float>(kHeadDim)) * 0.69314718f;
}

template <typename ScaleOp>
__device__ __forceinline__ float attn_load_scale_smem_u32(const uint32_t* sc_u32, int slot) {
    if constexpr (ScaleOp::kBytes == 2) {
        return ScaleOp::decode_bits(sc_u32[slot >> 1] >> static_cast<uint32_t>((slot & 1) << 4));
    } else {
        return ScaleOp::decode_bits(sc_u32[slot >> 2] >> static_cast<uint32_t>((slot & 3) << 3));
    }
}
// @section:end attn_verify_vskip_helpers

// @section:begin attn_verify_simt_helpers
__device__ __forceinline__ bool attn_should_lazy_rebase(float m_old, float m_new, float rebase_thresh) {
    return (m_old < -1.0e20f) || ((m_new - m_old) >= rebase_thresh);
}

__device__ __forceinline__ float attn_s8_to_f32_magic(int32_t packed, int byte_idx) {
    // Exact signed int8 -> float via 0x4B400000 magic bias (0 I2F.S16 / 0 MUFU XU stalls).
    const uint32_t u = (((static_cast<uint32_t>(packed) >> (byte_idx << 3)) & 0xFFu) ^ 0x80u) | 0x4B400000u;
    return __uint_as_float(u) - 12583040.0f;
}

__device__ __forceinline__ void attn_v_unpack_magic4(int32_t vq, float& v0, float& v1, float& v2, float& v3) {
    v0 = attn_s8_to_f32_magic(vq, 0);
    v1 = attn_s8_to_f32_magic(vq, 1);
    v2 = attn_s8_to_f32_magic(vq, 2);
    v3 = attn_s8_to_f32_magic(vq, 3);
}

template <typename KBits, typename VBits, typename ScaleOp, int kHeadDim, int kPageTokens, int kUsePaged4k>
__device__ __forceinline__ AttnPlaneView attn_verify_plane_view(
    const void* k_data, const void* k_lo, const void* k_scales,
    const void* v_data, const void* v_lo, const void* v_scales,
    const uint32_t* kv_pages, const int32_t* block_tables,
    int kv_head, int tok, int seq_len, int max_pages, bool is_v
) {
    using W = AttnKvWidths<kHeadDim, KBits, VBits>;
    const int w0 = is_v ? W::kV0W : W::kK0W;
    const int w1 = is_v ? W::kV1W : W::kK1W;
    if constexpr (kUsePaged4k != 0) {
        using G = KvPaged4kGeom<kPageTokens, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleOp::kBytes>;
        const int pages_per_head = (seq_len + kPageTokens - 1) / kPageTokens;
        const int lpid = tok / kPageTokens;
        const int slot = tok & (kPageTokens - 1);
        const int ppid = (block_tables != nullptr && lpid < max_pages)
            ? block_tables[static_cast<size_t>(kv_head) * static_cast<size_t>(max_pages) + static_cast<size_t>(lpid)]
            : lpid;
        if (ppid < 0 || ppid >= pages_per_head) {
            return AttnPlaneView{nullptr, nullptr, nullptr, 0u};
        }
        const uint32_t* pg = kv_pages
            + (static_cast<size_t>(kv_head) * static_cast<size_t>(pages_per_head) + static_cast<size_t>(ppid))
            * static_cast<size_t>(G::kPageU32);
        const int off0 = is_v ? G::kOffV0 : G::kOffK0;
        const int off1 = is_v ? G::kOffV1 : G::kOffK1;
        const int offs = is_v ? G::kOffVs : G::kOffKs;
        return AttnPlaneView{pg + off0 + slot * w0, (w1 > 0) ? (pg + off1 + slot * w1) : nullptr, pg + offs, static_cast<size_t>(slot)};
    } else {
        const size_t row = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok);
        const void* p0_raw = is_v ? v_data : k_data;
        const void* p1_raw = is_v ? v_lo : k_lo;
        const void* sc_raw = is_v ? v_scales : k_scales;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(p0_raw) + row * static_cast<size_t>(w0);
        const uint32_t* p1 = (w1 > 0 && p1_raw != nullptr) ? (reinterpret_cast<const uint32_t*>(p1_raw) + row * static_cast<size_t>(w1)) : nullptr;
        return AttnPlaneView{p0, p1, sc_raw, row};
    }
}
// @section:end attn_verify_simt_helpers

// @section:begin attn_verify_out_fp32
struct VerifyOutFp32 {
    using PtrT = float*;
    template <int kHeadDim, int kWpl>
    __device__ __forceinline__ static void store(
        float* __restrict__ dst_f32, uint16_t* __restrict__ /*unused_sc*/,
        const float (&vals)[kWpl][4], float inv_l, size_t out_row, int lane
    ) {
        attn_store_f32_row<kHeadDim, kWpl>(dst_f32 + out_row * static_cast<size_t>(kHeadDim), vals, inv_l, lane);
    }
};
// @section:end attn_verify_out_fp32

// @section:begin attn_verify_out_i8
struct VerifyOutI8 {
    using PtrT = uint32_t*;
    __device__ __forceinline__ static float group_inv_scale(uint32_t lmax_u, uint16_t* __restrict__ out_sc_slot, int lane) {
        const float wmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc_u16 = f32_to_ue8m7(wmax * (1.0f / 127.0f));
        const float sc_f = ue8m7_to_f32(sc_u16);
        if (lane == 0) *out_sc_slot = sc_u16;
        return (sc_f > 1e-38f) ? fast_rcp_f32(sc_f) : 0.0f;
    }
    template <int kHeadDim, int kWpl>
    __device__ __forceinline__ static void store(
        uint32_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
        const float (&vals)[kWpl][4], float inv_l, size_t out_row, int lane
    ) {
        constexpr int kWph = kHeadDim / 4;
        constexpr int kNGrps = (kHeadDim + 127) / 128;
        uint32_t* out_q_row = d_out_q + out_row * static_cast<size_t>(kWph);
        uint16_t* out_sc_row = d_out_scales + out_row * static_cast<size_t>(kNGrps);
        uint32_t all_lmax = 0u;
        if constexpr (kNGrps == 1) {
#pragma unroll
            for (int wi = 0; wi < kWpl; ++wi) {
                if (wi * 32 + lane < kWph) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) all_lmax = absmax_bits_u32(all_lmax, vals[wi][c] * inv_l);
                }
            }
        }
        const float shared_comb = (kNGrps == 1) ? (inv_l * group_inv_scale(all_lmax, out_sc_row, lane)) : 0.0f;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            float comb = shared_comb;
            if constexpr (kNGrps > 1) {
                uint32_t gm = 0u;
#pragma unroll
                for (int c = 0; c < 4; ++c) gm = absmax_bits_u32(gm, vals[wi][c] * inv_l);
                comb = inv_l * group_inv_scale(gm, out_sc_row + wi, lane);
            }
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                out_q_row[w_idx] = quant_f32x4_to_s8x4(
                    vals[wi][0] * comb, vals[wi][1] * comb,
                    vals[wi][2] * comb, vals[wi][3] * comb, 1.0f
                );
            }
        }
    }
};
// @section:end attn_verify_out_i8

// @section:begin attn_verify_paged
__device__ __forceinline__ void attn_v_fma_row4(float o[4], float pv, float v0, float v1, float v2, float v3) {
    o[0] = fmaf(pv, v0, o[0]);
    o[1] = fmaf(pv, v1, o[1]);
    o[2] = fmaf(pv, v2, o[2]);
    o[3] = fmaf(pv, v3, o[3]);
}

template <typename KBits, typename VBits, typename ScaleOp, int kHeadDim, int kMaxTokTile, int kWpl, bool kFromSmem>
__device__ __forceinline__ void attn_verify_paged_tok_step(
    const AttnPlaneView& kp, const uint32_t* s_kp0, const uint32_t* s_kp1, float ks,
    const AttnPlaneView& vp, const uint32_t* s_vp0, const uint32_t* s_vp1,
    const uint32_t* s_vs_u32, int vs_slot,
    const int32_t (&q_reg)[kMaxTokTile][kWpl], const float* qs_row, const uint32_t* tm_row,
    float (&m_i)[kMaxTokTile], float (&l_i)[kMaxTokTile], float (&o_reg)[kMaxTokTile][kWpl][4],
    int tok, int prefix_len, int t_cnt, bool g_ok, float rebase_th_log2e, int lane
) {
    constexpr int kWph = kHeadDim / 4;
    int32_t k_dec[kWpl];
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        const int w_idx = wi * 32 + lane;
        if constexpr (kFromSmem) {
            k_dec[wi] = (w_idx < kWph) ? KBits::decode_smem(s_kp0, s_kp1, w_idx) : 0;
        } else {
            k_dec[wi] = (w_idx < kWph) ? KBits::decode(kp, w_idx) : 0;
        }
    }
    int32_t dots[kMaxTokTile];
#pragma unroll
    for (int qt = 0; qt < kMaxTokTile; ++qt) {
        int32_t dot = 0;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            dot = dp4a_s8(q_reg[qt][wi], k_dec[wi], dot);
        }
        dots[qt] = dot;
    }
    // Pipelined 5-stage butterfly across all kMaxTokTile dots (cuts serial SHFL short_sb stalls up to 8x).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int qt = 0; qt < kMaxTokTile; ++qt) {
            dots[qt] += __shfl_xor_sync(0xFFFFFFFFu, dots[qt], off);
        }
    }
    float p_save[kMaxTokTile];
    float a_save[kMaxTokTile];
    uint32_t keep_mask = 0u;
    uint32_t reb_mask = 0u;
    const bool is_prefix = (tok < prefix_len);
    const int dt = tok - prefix_len;
#pragma unroll
    for (int qt = 0; qt < kMaxTokTile; ++qt) {
        p_save[qt] = 0.0f;
        a_save[qt] = 1.0f;
        const bool vis = g_ok && (qt < t_cnt) && (is_prefix || (dt < 32 && (((tm_row[qt] >> dt) & 1u) != 0u)));
        const float score_l2 = static_cast<float>(dots[qt]) * (qs_row[qt] * ks);
        // -18.0f * log2(e) = -25.968511f (lossless V-Skip threshold in base-2 domain).
        if (vis && (score_l2 - m_i[qt]) >= -25.968511f) {
            keep_mask |= (1u << qt);
            if (attn_should_lazy_rebase(m_i[qt], score_l2, rebase_th_log2e)) {
                const float m_new = fmaxf(m_i[qt], score_l2);
                const float alpha = (l_i[qt] > 0.0f) ? attn_hw_exp2f(m_i[qt] - m_new) : 0.0f;
                l_i[qt] *= alpha;
                m_i[qt] = m_new;
                reb_mask |= (1u << qt);
                a_save[qt] = alpha;
            }
            const float p = attn_hw_exp2f(score_l2 - m_i[qt]);
            l_i[qt] += p;
            p_save[qt] = p;
        }
    }
    if (keep_mask == 0u) {
        return;
    }
    const float vs_mul = (kFromSmem ? attn_load_scale_smem_u32<ScaleOp>(s_vs_u32, vs_slot) : ScaleOp::load(vp.scales, vp.scale_idx)) * VBits::scale_mul();
#pragma unroll
    for (int qt = 0; qt < kMaxTokTile; ++qt) {
        p_save[qt] *= vs_mul;
    }
    constexpr uint32_t kAllMask = (1u << kMaxTokTile) - 1u;
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        const int w_idx = wi * 32 + lane;
        if (w_idx < kWph) {
            const int32_t vq = kFromSmem ? VBits::decode_smem(s_vp0, s_vp1, w_idx) : VBits::decode(vp, w_idx);
            float v0, v1, v2, v3;
            attn_v_unpack_magic4(vq, v0, v1, v2, v3);
            if (reb_mask == 0u && keep_mask == kAllMask) {
#pragma unroll
                for (int qt = 0; qt < kMaxTokTile; ++qt) {
                    attn_v_fma_row4(o_reg[qt][wi], p_save[qt], v0, v1, v2, v3);
                }
            } else if (reb_mask == 0u) {
#pragma unroll
                for (int qt = 0; qt < kMaxTokTile; ++qt) {
                    if ((keep_mask >> qt) & 1u) {
                        attn_v_fma_row4(o_reg[qt][wi], p_save[qt], v0, v1, v2, v3);
                    }
                }
            } else {
#pragma unroll
                for (int qt = 0; qt < kMaxTokTile; ++qt) {
                    if ((keep_mask >> qt) & 1u) {
                        const float al = a_save[qt];
                        o_reg[qt][wi][0] *= al;
                        o_reg[qt][wi][1] *= al;
                        o_reg[qt][wi][2] *= al;
                        o_reg[qt][wi][3] *= al;
                        attn_v_fma_row4(o_reg[qt][wi], p_save[qt], v0, v1, v2, v3);
                    }
                }
            }
        }
    }
}

template <typename Policy, typename KBits, typename VBits, typename ScaleOp, typename OutOp>
__device__ __forceinline__ void attn_verify_paged_stage1_impl(
    const int32_t* __restrict__ q_q, const uint16_t* __restrict__ q_sc_ue8m7, const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ k_data, const void* __restrict__ k_lo, const void* __restrict__ k_scales,
    const void* __restrict__ v_data, const void* __restrict__ v_lo, const void* __restrict__ v_scales,
    const uint32_t* __restrict__ kv_pages, const int32_t* __restrict__ block_tables, const int32_t* __restrict__ active_pages,
    typename OutOp::PtrT __restrict__ out_ptr, uint16_t* __restrict__ out_scales, const AttnVerifyPartOut& part,
    int n_tok, int n_q_heads, int n_kv_heads, int seq_len, int max_pages, int prefix_len, int n_splits, int split_size_tok, float inv_sqrt_d
) {
    // 1-Read multi-query KV verify with full attn_decode ABI parity (k4v2..q8, paged_4k, block_tables, ue8m7/ue5m3/f16/e8m0).
    // Grid: (n_kv_heads, n_splits, 1), block: Policy::kThreads; cooperative uint4 SMEM page staging cuts barriers 16x & removes .EF thrash.
    using W = AttnKvWidths<Policy::kHeadDim, KBits, VBits>;
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kPageTokens = Policy::kPageTokens;
    constexpr int kUsePaged4k = Policy::kUsePaged4k;
    constexpr int kPartMode = Policy::kPartMode;  // 0=fp32, 1=i16_ue8m7, 2=q15_16
    constexpr int kWph = kHeadDim / 4;
    constexpr int kWpl = (kWph + 31) / 32;
    constexpr int kMaxTokTile = (kHeadDim >= 512) ? 2 : ((kHeadDim <= 128 && Policy::kMaxRegs >= 96) ? 8 : 4);
    using G = KvPaged4kGeom<kPageTokens, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleOp::kBytes>;
    constexpr int kPgWords = G::kOffVs + G::kScaleU32;
    constexpr bool kUseSmemPage = (kUsePaged4k != 0) && (kPgWords <= 2176);

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;
    constexpr int kWarps = Policy::kThreads >> 5;
    const int kv_h = static_cast<int>(blockIdx.x), split_idx = static_cast<int>(blockIdx.y);
    if (kv_h >= n_kv_heads || split_idx >= n_splits) return;
    int t_start = 0, t_end = 0;
    float rebase_th = 0.0f;
    attn_verify_split_bounds<kHeadDim, kPageTokens>(active_pages, kv_h, seq_len, split_size_tok, n_splits, split_idx, t_start, t_end, rebase_th);
    const float rebase_th_l2 = rebase_th * 1.44269504f;
    const int kv_d = max(1, n_kv_heads);
    const int gqa = max(1, div_pos_i32(n_q_heads, kv_d));
    const int pages_per_head = (seq_len + kPageTokens - 1) / kPageTokens;
    const int lpid_start = (t_start < t_end) ? (t_start / kPageTokens) : 0;
    const int lpid_end = (t_start < t_end) ? ((t_end - 1) / kPageTokens) : -1;
    const bool pg_u4_ok = ((kPgWords & 3) == 0) && ((reinterpret_cast<uintptr_t>(kv_pages) & 15u) == 0u);
    __shared__ alignas(16) uint32_t s_pg[kUseSmemPage ? kPgWords : 4];
    __shared__ float s_qs[64];
    __shared__ uint32_t s_tm[kMaxTokTile];
    const int g_stride = kWarps * kv_d;

    for (int g_step = 0, g_base = 0; g_step < n_q_heads; g_step += g_stride, g_base += kWarps) {
        const int g_off = g_base + wid;
        const bool g_ok = (g_off < gqa);
        const int q_h = kv_h * gqa + (g_ok ? g_off : 0);
        for (int t_blk = 0; t_blk < n_tok; t_blk += kMaxTokTile) {
            const int t_cnt = min(kMaxTokTile, n_tok - t_blk);
            if (lane == 0) {
#pragma unroll 1
                for (int qt = 0; qt < kMaxTokTile; ++qt) {
                    const bool ok_q = g_ok && (qt < t_cnt);
                    const int tok_q = t_blk + qt;
                    const size_t bh = static_cast<size_t>(ok_q ? tok_q : 0) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
                    s_qs[wid * kMaxTokTile + qt] = ok_q ? (ue8m7_to_f32(q_sc_ue8m7[bh]) * inv_sqrt_d * KBits::scale_mul() * 1.44269504f) : 0.0f;
                    if (wid == 0) {
                        s_tm[qt] = (qt < t_cnt && tree_mask != nullptr) ? tree_mask[tok_q] : 0xFFFFFFFFu;
                    }
                }
            }
            int32_t q_reg[kMaxTokTile][kWpl];
            float m_i[kMaxTokTile];
            float l_i[kMaxTokTile];
            float o_reg[kMaxTokTile][kWpl][4];
#pragma unroll
            for (int qt = 0; qt < kMaxTokTile; ++qt) {
                const bool ok_q = g_ok && (qt < t_cnt);
                const int tok_q = t_blk + qt;
                const size_t bh = static_cast<size_t>(ok_q ? tok_q : 0) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
                m_i[qt] = -1.0e30f;
                l_i[qt] = 0.0f;
#pragma unroll
                for (int wi = 0; wi < kWpl; ++wi) {
                    const int w_idx = wi * 32 + lane;
                    q_reg[qt][wi] = (ok_q && w_idx < kWph) ? q_q[bh * static_cast<size_t>(kWph) + static_cast<size_t>(w_idx)] : 0;
                    o_reg[qt][wi][0] = 0.0f;
                    o_reg[qt][wi][1] = 0.0f;
                    o_reg[qt][wi][2] = 0.0f;
                    o_reg[qt][wi][3] = 0.0f;
                }
            }
            __syncthreads();
            if constexpr (kUseSmemPage) {
                const int ns_p = max(1, n_splits);
                const int tps_param = (split_size_tok > 0) ? split_size_tok : ((seq_len + ns_p - 1) / ns_p);
                const int p_begin = (active_pages == nullptr || split_size_tok > 0) ? ((split_idx * tps_param) / kPageTokens) : 0;
                const int p_end_param = min(pages_per_head - 1, (min(seq_len, (split_idx + 1) * tps_param) - 1) / kPageTokens);
                for (int lpid = p_begin; lpid <= p_end_param; ++lpid) {
                    const bool pg_ok = attn_verify_stage_page_smem<Policy::kThreads, G::kPageU32, kPgWords>(
                        s_pg, kv_pages, block_tables, kv_h, lpid, lpid_start, lpid_end, max_pages, pages_per_head, pg_u4_ok, tid
                    );
                    __syncthreads();
                    if (pg_ok) {
                        const int tok_pg_base = lpid * kPageTokens;
                        const int s_lo = max(0, t_start - tok_pg_base);
                        const int s_hi = min(kPageTokens, t_end - tok_pg_base);
                        const AttnPlaneView dummy_pv{nullptr, nullptr, nullptr, 0u};
                        for (int slot = 0; slot < kPageTokens; ++slot) {
                            if (slot < s_lo || slot >= s_hi) continue;
                            const float ks = attn_load_scale_smem_u32<ScaleOp>(s_pg + G::kOffKs, slot);
                            attn_verify_paged_tok_step<KBits, VBits, ScaleOp, kHeadDim, kMaxTokTile, kWpl, true>(
                                dummy_pv, s_pg + G::kOffK0 + slot * W::kK0W, (W::kK1W > 0) ? (s_pg + G::kOffK1 + slot * W::kK1W) : nullptr, ks,
                                dummy_pv, s_pg + G::kOffV0 + slot * W::kV0W, (W::kV1W > 0) ? (s_pg + G::kOffV1 + slot * W::kV1W) : nullptr,
                                s_pg + G::kOffVs, slot,
                                q_reg, s_qs + wid * kMaxTokTile, s_tm, m_i, l_i, o_reg, tok_pg_base + slot, prefix_len, t_cnt, g_ok, rebase_th_l2, lane
                            );
                        }
                    }
                    __syncthreads();
                }
            } else {
                for (int tok = t_start; tok < t_end; ++tok) {
                    const AttnPlaneView kp = attn_verify_plane_view<KBits, VBits, ScaleOp, kHeadDim, kPageTokens, kUsePaged4k>(
                        k_data, k_lo, k_scales, v_data, v_lo, v_scales, kv_pages, block_tables, kv_h, tok, seq_len, max_pages, false
                    );
                    if (kp.p0 == nullptr) continue;
                    const AttnPlaneView vp = attn_verify_plane_view<KBits, VBits, ScaleOp, kHeadDim, kPageTokens, kUsePaged4k>(
                        k_data, k_lo, k_scales, v_data, v_lo, v_scales, kv_pages, block_tables, kv_h, tok, seq_len, max_pages, true
                    );
                    const float ks = ScaleOp::load(kp.scales, kp.scale_idx);
                    attn_verify_paged_tok_step<KBits, VBits, ScaleOp, kHeadDim, kMaxTokTile, kWpl, false>(
                        kp, nullptr, nullptr, ks, vp, nullptr, nullptr, nullptr, 0,
                        q_reg, s_qs + wid * kMaxTokTile, s_tm, m_i, l_i, o_reg, tok, prefix_len, t_cnt, g_ok, rebase_th_l2, lane
                    );
                }
            }
#pragma unroll
            for (int qt = 0; qt < kMaxTokTile; ++qt) {
                if (g_ok && qt < t_cnt) {
                    const int tok_q = t_blk + qt;
                    const size_t out_row = static_cast<size_t>(tok_q) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
                    const size_t ml_idx = static_cast<size_t>(split_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads) + out_row;
                    attn_emit_verify_row<kHeadDim, kPartMode, kWpl, OutOp>(
                        out_ptr, out_scales, part.part_o_f32, part.part_o_i16, part.part_o_sc, part.part_out_q16, part.part_lse_q16, part.part_m, part.part_l,
                        o_reg[qt], n_splits, out_row, ml_idx, m_i[qt] * 0.6931471805599453f, l_i[qt], lane
                    );
                }
            }
            __syncthreads();
        }
    }
}
// @section:end attn_verify_paged

// @section:begin attn_verify_paged_imma
__device__ __forceinline__ float attn_verify_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ int av_imma_vt_swz(int tk_w, int d_w) {
    return tk_w ^ ((d_w & 1) << 2) ^ ((d_w >> 1) & 3);
}

__device__ __forceinline__ uint32_t av_pack_u16_limb_pair(uint32_t q_a, uint32_t q_b, int tg, int shift) {
    const uint32_t lo = (((q_a >> shift) & 0xFFu) | (((q_b >> shift) & 0xFFu) << 8u)) << ((tg & 1) * 16);
    return lo | __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
}

template <typename Policy, typename KBits, typename VBits, typename ScaleOp, typename OutOp>
__device__ __forceinline__ void attn_verify_paged_imma32_stage1_impl(
    const int32_t* __restrict__ q_q, const uint16_t* __restrict__ q_sc_ue8m7, const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ /*k_data*/, const void* __restrict__ /*k_lo*/, const void* __restrict__ /*k_scales*/,
    const void* __restrict__ /*v_data*/, const void* __restrict__ /*v_lo*/, const void* __restrict__ /*v_scales*/,
    const uint32_t* __restrict__ kv_pages, const int32_t* __restrict__ block_tables, const int32_t* __restrict__ active_pages,
    typename OutOp::PtrT __restrict__ out_ptr, uint16_t* __restrict__ out_scales, const AttnVerifyPartOut& part,
    int n_tok, int n_q_heads, int n_kv_heads, int seq_len, int max_pages, int prefix_len, int n_splits, int split_size_tok, float inv_sqrt_d
) {
    // 1-Read IMMA.16832.S8 QK^T + 2-Limb IMMA.16832.U8.S8 P@V paged verify (D=128, PTOK=32, BM=32, 256t=8 warps).
    // Grid: (n_kv_heads, n_splits, 1), block: 256 (2 Q-groups x 4 sub-warps). 0 BC, 0 ATOM/RED, 0 float SMEM >=256.
    static_assert(Policy::kHeadDim == 128 && Policy::kPageTokens == 32 && Policy::kThreads == 256 && Policy::kUsePaged4k != 0,
                  "attn_verify_paged_imma requires D=128, PTOK=32, 256t, paged_4k");
    using W = AttnKvWidths<128, KBits, VBits>;
    using G = KvPaged4kGeom<32, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleOp::kBytes>;
    constexpr int kPartMode = Policy::kPartMode;
    constexpr int kPgWords = G::kOffVs + G::kScaleU32;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tg = lane & 3, qg = wid >> 2, sw = wid & 3;
    const int kv_h = static_cast<int>(blockIdx.x), split_idx = static_cast<int>(blockIdx.y);
    if (kv_h >= n_kv_heads || split_idx >= n_splits) return;
    int t_start = 0, t_end = 0;
    float rebase_th = 0.0f;
    attn_verify_split_bounds<128, 32>(active_pages, kv_h, seq_len, split_size_tok, n_splits, split_idx, t_start, t_end, rebase_th);
    (void)rebase_th;
    const int kv_d = max(1, n_kv_heads);
    const int gqa = max(1, n_q_heads / kv_d);
    const int q_rows_tot = n_tok * gqa;
    const int pages_per_head = (seq_len + 31) >> 5;
    const int lpid_start = (t_start < t_end) ? (t_start >> 5) : 0;
    const int lpid_end = (t_start < t_end) ? ((t_end - 1) >> 5) : -1;
    const int ns_p = max(1, n_splits);
    const int tps_param = (split_size_tok > 0) ? split_size_tok : ((seq_len + ns_p - 1) / ns_p);
    const int p_begin = (active_pages == nullptr || split_size_tok > 0) ? ((split_idx * tps_param) >> 5) : 0;
    const int p_end_param = min(pages_per_head - 1, (min(seq_len, (split_idx + 1) * tps_param) - 1) >> 5);
    const bool pg_u4_ok = ((kPgWords & 3) == 0);

    alignas(16) __shared__ uint32_t s_pg[kPgWords];
    alignas(16) __shared__ uint32_t s_q[32][32];
    alignas(16) __shared__ uint32_t s_kv[32][32];
    __shared__ uint32_t s_p[2][32][12];
    __shared__ float s_lmax[128];
    __shared__ float s_lsum[128];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ float s_qs[32];
    __shared__ uint32_t s_tm[32];

    uint4 (*s_vt)[8] = reinterpret_cast<uint4 (*)[8]>(s_kv);
    const uint32_t* s_vt_u32 = reinterpret_cast<const uint32_t*>(s_kv);
    const int r0 = qg * 16 + grp;
    const int r1 = r0 + 8;
    const int tk_r = sw * 8 + grp;
    const int r0_xor = (grp & 7) << 2;
    const int b_xor = (tk_r & 7) << 2;
    const int sub_d = lane & 7;
    const int sub_r = (lane >> 3) & 3;
    const int lt0 = sw * 8 + tg * 2;
    const int lt1 = lt0 + 1;

    for (int m_base = 0; m_base < q_rows_tot; m_base += 32) {
        const int m_cnt = min(32, q_rows_tot - m_base);
        if (tid < 32) {
            const bool rok = (tid < m_cnt);
            const int r_glb = m_base + (rok ? tid : 0);
            const int tq = r_glb / gqa;
            const int go = r_glb - tq * gqa;
            const int qh = kv_h * gqa + go;
            const size_t bh = static_cast<size_t>(tq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
            s_qs[tid] = rok ? (ue8m7_to_f32(q_sc_ue8m7[bh]) * inv_sqrt_d * KBits::scale_mul() * 1.44269504f) : 0.0f;
            s_tm[tid] = (rok && tree_mask != nullptr) ? tree_mask[tq] : 0xFFFFFFFFu;
        }
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 256 + tid;
            const int qr = idx >> 5;
            const int qw = idx & 31;
            const bool rok = (qr < m_cnt);
            uint32_t qv = 0u;
            if (rok) {
                const int r_glb = m_base + qr;
                const int tq = r_glb / gqa;
                const int go = r_glb - tq * gqa;
                const int qh = kv_h * gqa + go;
                const size_t bh = static_cast<size_t>(tq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
                qv = static_cast<uint32_t>(q_q[bh * 32u + static_cast<size_t>(qw)]);
            }
            s_q[qr][qw ^ ((qr & 7) << 2)] = qv;
        }
        __syncthreads();

        const bool vh0 = (r0 < m_cnt);
        const bool vh1 = (r1 < m_cnt);
        const float qs0 = s_qs[r0];
        const float qs1 = s_qs[r1];

        float m_run0 = -1.0e30f;
        float m_run1 = -1.0e30f;
        float l_run0 = 0.0f;
        float l_run1 = 0.0f;
        float o0_a[4], o0_b[4], o1_a[4], o1_b[4];
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            o0_a[ds] = 0.0f; o0_b[ds] = 0.0f; o1_a[ds] = 0.0f; o1_b[ds] = 0.0f;
        }

        for (int lpid = p_begin; lpid <= p_end_param; ++lpid) {
            const bool pg_ok = attn_verify_stage_page_smem<256, G::kPageU32, kPgWords>(
                s_pg, kv_pages, block_tables, kv_h, lpid, lpid_start, lpid_end, max_pages, pages_per_head, pg_u4_ok, tid
            );
            __syncthreads();

            const int tok_pg_base = lpid << 5;
            const int s_lo = pg_ok ? max(0, t_start - tok_pg_base) : 32;
            const int s_hi = pg_ok ? min(32, t_end - tok_pg_base) : 0;

            if (pg_ok) {
#pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int idx = pass * 256 + tid;
                    const int tk = idx >> 5;
                    const int kw = idx & 31;
                    const int32_t kd = (tk >= s_lo && tk < s_hi)
                        ? KBits::decode_smem(s_pg + G::kOffK0 + tk * W::kK0W, (W::kK1W > 0) ? (s_pg + G::kOffK1 + tk * W::kK1W) : nullptr, kw)
                        : 0;
                    s_kv[tk][kw ^ ((tk & 7) << 2)] = static_cast<uint32_t>(kd);
                }
                if (tid < 32) {
                    s_ks[tid] = (tid >= s_lo && tid < s_hi) ? attn_load_scale_smem_u32<ScaleOp>(s_pg + G::kOffKs, tid) : 0.0f;
                } else if (tid < 64) {
                    const int s = tid - 32;
                    s_vs[s] = (s >= s_lo && s < s_hi) ? (attn_load_scale_smem_u32<ScaleOp>(s_pg + G::kOffVs, s) * VBits::scale_mul()) : 0.0f;
                }
            }
            __syncthreads();

            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            if (pg_ok) {
#pragma unroll
                for (int dw = 0; dw < 32; dw += 8) {
                    const int w0 = dw + tg;
                    const int w1 = w0 + 4;
                    mma_s8_m16n8k32(
                        sc0, sc1, sc2, sc3,
                        s_q[r0][w0 ^ r0_xor], s_q[r1][w0 ^ r0_xor],
                        s_q[r0][w1 ^ r0_xor], s_q[r1][w1 ^ r0_xor],
                        s_kv[tk_r][w0 ^ b_xor], s_kv[tk_r][w1 ^ b_xor],
                        sc0, sc1, sc2, sc3
                    );
                }
            }

            const int tok0 = tok_pg_base + lt0;
            const int tok1 = tok_pg_base + lt1;
            const bool t0_in = pg_ok && (lt0 >= s_lo && lt0 < s_hi);
            const bool t1_in = pg_ok && (lt1 >= s_lo && lt1 < s_hi);
            const int dt0 = tok0 - prefix_len;
            const int dt1 = tok1 - prefix_len;
            const uint32_t tm0 = s_tm[r0];
            const uint32_t tm1 = s_tm[r1];
            const bool vis00 = vh0 && t0_in && (tok0 < prefix_len || (dt0 >= 0 && dt0 < 32 && (((tm0 >> dt0) & 1u) != 0u)));
            const bool vis01 = vh0 && t1_in && (tok1 < prefix_len || (dt1 >= 0 && dt1 < 32 && (((tm0 >> dt1) & 1u) != 0u)));
            const bool vis10 = vh1 && t0_in && (tok0 < prefix_len || (dt0 >= 0 && dt0 < 32 && (((tm1 >> dt0) & 1u) != 0u)));
            const bool vis11 = vh1 && t1_in && (tok1 < prefix_len || (dt1 >= 0 && dt1 < 32 && (((tm1 >> dt1) & 1u) != 0u)));

            const float ks0 = pg_ok ? s_ks[lt0] : 0.0f;
            const float ks1 = pg_ok ? s_ks[lt1] : 0.0f;
            const float vs0 = pg_ok ? s_vs[lt0] : 0.0f;
            const float vs1 = pg_ok ? s_vs[lt1] : 0.0f;
            const float s0 = vis00 ? (static_cast<float>(sc0) * (qs0 * ks0)) : -1.0e30f;
            const float s1 = vis01 ? (static_cast<float>(sc1) * (qs0 * ks1)) : -1.0e30f;
            const float s2 = vis10 ? (static_cast<float>(sc2) * (qs1 * ks0)) : -1.0e30f;
            const float s3 = vis11 ? (static_cast<float>(sc3) * (qs1 * ks1)) : -1.0e30f;

            const float lm0 = attn_verify_quad_max_f32(fmaxf(s0, s1));
            const float lm1 = attn_verify_quad_max_f32(fmaxf(s2, s3));
            if (tg == 0) {
                s_lmax[qg * 64 + sw * 16 + grp] = lm0;
                s_lmax[qg * 64 + sw * 16 + grp + 8] = lm1;
            }
            float vs_max = pg_ok ? s_vs[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vs_max = fmaxf(vs_max, __shfl_xor_sync(0xFFFFFFFFu, vs_max, off));
            }
            __syncthreads();

            const int qg_off = qg * 64;
            const float tm_0 = fmaxf(fmaxf(s_lmax[qg_off + grp], s_lmax[qg_off + 16 + grp]),
                                     fmaxf(s_lmax[qg_off + 32 + grp], s_lmax[qg_off + 48 + grp]));
            const float tm_1 = fmaxf(fmaxf(s_lmax[qg_off + grp + 8], s_lmax[qg_off + 16 + grp + 8]),
                                     fmaxf(s_lmax[qg_off + 32 + grp + 8], s_lmax[qg_off + 48 + grp + 8]));
            const float nm0 = fmaxf(m_run0, tm_0);
            const float nm1 = fmaxf(m_run1, tm_1);
            const float alpha0 = (l_run0 > 0.0f && nm0 > -1.0e20f) ? attn_hw_exp2f(m_run0 - nm0) : 0.0f;
            const float alpha1 = (l_run1 > 0.0f && nm1 > -1.0e20f) ? attn_hw_exp2f(m_run1 - nm1) : 0.0f;
            const float p0 = (vis00 && nm0 > -1.0e20f) ? attn_hw_exp2f(s0 - nm0) : 0.0f;
            const float p1 = (vis01 && nm0 > -1.0e20f) ? attn_hw_exp2f(s1 - nm0) : 0.0f;
            const float p2 = (vis10 && nm1 > -1.0e20f) ? attn_hw_exp2f(s2 - nm1) : 0.0f;
            const float p3 = (vis11 && nm1 > -1.0e20f) ? attn_hw_exp2f(s3 - nm1) : 0.0f;

            float ls0 = p0 + p1;
            float ls1 = p2 + p3;
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            if (tg == 0) {
                s_lsum[qg_off + sw * 16 + grp] = ls0;
                s_lsum[qg_off + sw * 16 + grp + 8] = ls1;
            }

            const float inv_vsm = (vs_max > 0.0f) ? (65025.0f * fast_rcp_f32(vs_max)) : 0.0f;
            const float tile_vs_sc = vs_max * (1.0f / 65025.0f);
            const float vs0_s = vs0 * inv_vsm;
            const float vs1_s = vs1 * inv_vsm;
            const uint32_t q0 = static_cast<uint32_t>(__float_as_int(fminf(65025.0f, p0 * vs0_s) + 12582912.0f) - 0x4B400000);
            const uint32_t q1 = static_cast<uint32_t>(__float_as_int(fminf(65025.0f, p1 * vs1_s) + 12582912.0f) - 0x4B400000);
            const uint32_t q2 = static_cast<uint32_t>(__float_as_int(fminf(65025.0f, p2 * vs0_s) + 12582912.0f) - 0x4B400000);
            const uint32_t q3 = static_cast<uint32_t>(__float_as_int(fminf(65025.0f, p3 * vs1_s) + 12582912.0f) - 0x4B400000);
            const uint32_t wh0 = av_pack_u16_limb_pair(q0, q1, tg, 8);
            const uint32_t wl0 = av_pack_u16_limb_pair(q0, q1, tg, 0);
            const uint32_t wh1 = av_pack_u16_limb_pair(q2, q3, tg, 8);
            const uint32_t wl1 = av_pack_u16_limb_pair(q2, q3, tg, 0);
            if ((tg & 1) == 0) {
                const int col_w = sw * 2 + (tg >> 1);
                s_p[0][r0][col_w] = wh0;
                s_p[1][r0][col_w] = wl0;
                s_p[0][r1][col_w] = wh1;
                s_p[1][r1][col_w] = wl1;
            }

            // Decode V from s_pg and transpose 32x128 -> s_vt (reuses s_kv, 0 extra SMEM, 0 BC).
            const int v_tk = wid * 4 + sub_r;
            const bool v_ok = pg_ok && (v_tk >= s_lo && v_tk < s_hi);
            const uint32_t* vp0_row = s_pg + G::kOffV0 + v_tk * W::kV0W;
            const uint32_t* vp1_row = (W::kV1W > 0) ? (s_pg + G::kOffV1 + v_tk * W::kV1W) : nullptr;
#pragma unroll
            for (int blk_d = 0; blk_d < 4; ++blk_d) {
                const int dw_idx = blk_d * 8 + sub_d;
                uint32_t vq = 0u;
                if (sub_r < 2) {
                    vq = v_ok ? static_cast<uint32_t>(VBits::decode_smem(vp0_row, vp1_row, dw_idx)) : 0u;
                } else {
                    vq = v_ok ? static_cast<uint32_t>(VBits::decode_smem(vp0_row, vp1_row, dw_idx)) : 0u;
                }
                const uint4 tr = transpose_4x4_u8_warp(vq, sub_d);
                if (sub_r == 0) {
                    s_vt[dw_idx][av_imma_vt_swz(wid, dw_idx)] = tr;
                }
            }
            __syncthreads();

            l_run0 = fmaf(l_run0, alpha0, s_lsum[qg_off + grp] + s_lsum[qg_off + 16 + grp] + s_lsum[qg_off + 32 + grp] + s_lsum[qg_off + 48 + grp]);
            l_run1 = fmaf(l_run1, alpha1, s_lsum[qg_off + grp + 8] + s_lsum[qg_off + 16 + grp + 8] + s_lsum[qg_off + 32 + grp + 8] + s_lsum[qg_off + 48 + grp + 8]);
            m_run0 = nm0;
            m_run1 = nm1;

            if (pg_ok) {
                const uint32_t ph0 = s_p[0][r0][tg], ph1 = s_p[0][r1][tg], ph2 = s_p[0][r0][tg + 4], ph3 = s_p[0][r1][tg + 4];
                const uint32_t pl0 = s_p[1][r0][tg], pl1 = s_p[1][r1][tg], pl2 = s_p[1][r0][tg + 4], pl3 = s_p[1][r1][tg + 4];
#pragma unroll
                for (int ds = 0; ds < 4; ++ds) {
                    const int d_col = (sw * 4 + ds) * 8 + grp;
                    const int d_w = d_col >> 2;
                    const int vt_j = d_col & 3;
                    const int vt_rot = av_imma_vt_swz(0, d_w);
                    const uint32_t vb0 = s_vt_u32[d_w * 32 + (tg ^ vt_rot) * 4 + vt_j];
                    const uint32_t vb1 = s_vt_u32[d_w * 32 + ((tg + 4) ^ vt_rot) * 4 + vt_j];
                    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                    int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
                    mma_u8s8_m16n8k32(h0, h1, h2, h3, ph0, ph1, ph2, ph3, vb0, vb1, 0, 0, 0, 0);
                    mma_u8s8_m16n8k32(l0, l1, l2, l3, pl0, pl1, pl2, pl3, vb0, vb1, 0, 0, 0, 0);
                    o0_a[ds] = fmaf(static_cast<float>((h0 << 8) + l0), tile_vs_sc, o0_a[ds] * alpha0);
                    o0_b[ds] = fmaf(static_cast<float>((h1 << 8) + l1), tile_vs_sc, o0_b[ds] * alpha0);
                    o1_a[ds] = fmaf(static_cast<float>((h2 << 8) + l2), tile_vs_sc, o1_a[ds] * alpha1);
                    o1_b[ds] = fmaf(static_cast<float>((h3 << 8) + l3), tile_vs_sc, o1_b[ds] * alpha1);
                }
            }
            __syncthreads();
        }

        __syncthreads();
        if (sw == 0 && tg == 0) {
            s_qs[r0] = m_run0;
            s_qs[r1] = m_run1;
            s_ks[r0] = l_run0;
            s_ks[r1] = l_run1;
        }
        float* s_out = reinterpret_cast<float*>(s_kv);
        for (int qg_e = 0; qg_e < 2; ++qg_e) {
            for (int hf = 0; hf < 2; ++hf) {
                if (qg == qg_e) {
                    const int wr_sw = ((grp & 3) << 3) | ((grp & 4) >> 2);
#pragma unroll
                    for (int ds = 0; ds < 4; ++ds) {
                        const int c0 = sw * 32 + ds * 8 + tg * 2;
                        s_out[grp * 128 + (c0 ^ wr_sw)] = (hf == 0) ? o0_a[ds] : o1_a[ds];
                        s_out[grp * 128 + ((c0 + 1) ^ wr_sw)] = (hf == 0) ? o0_b[ds] : o1_b[ds];
                    }
                }
                __syncthreads();
                const int r_loc = qg_e * 16 + hf * 8 + wid;
                if (r_loc < m_cnt) {
                    const int rd_sw = (wid & 3) << 3;
                    const float4 fv = *reinterpret_cast<const float4*>(s_out + wid * 128 + ((lane * 4) ^ rd_sw));
                    const bool swp = (wid & 4) != 0;
                    float flat_o[1][4];
                    flat_o[0][0] = swp ? fv.y : fv.x;
                    flat_o[0][1] = swp ? fv.x : fv.y;
                    flat_o[0][2] = swp ? fv.w : fv.z;
                    flat_o[0][3] = swp ? fv.z : fv.w;
                    size_t out_row = 0u, ml_idx = 0u;
                    attn_verify_map_row_indices(m_base, r_loc, gqa, kv_h, n_q_heads, n_tok, split_idx, out_row, ml_idx);
                    attn_emit_verify_row<128, kPartMode, 1, OutOp>(
                        out_ptr, out_scales, part.part_o_f32, part.part_o_i16, part.part_o_sc, part.part_out_q16, part.part_lse_q16, part.part_m, part.part_l,
                        flat_o, n_splits, out_row, ml_idx, s_qs[r_loc] * 0.6931471805599453f, s_ks[r_loc], lane
                    );
                }
                __syncthreads();
            }
        }
    }
}
// @section:end attn_verify_paged_imma

// @section:begin attn_verify_paged_reduce
__device__ __forceinline__ float attn_q15_16_unpack(int32_t q) {
    return static_cast<float>(q) * 1.52587890625e-5f;
}

__device__ __forceinline__ float attn_s16_to_f32_magic(int16_t v) {
    // Exact signed int16 -> float via 0x4B400000 magic bias (0 I2F.S16 / 0 MUFU XU stalls).
    const uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(v) + 32768) | 0x4B400000u;
    return __uint_as_float(u) - 12615680.0f;
}

template <typename Policy, typename OutOp>
__device__ __forceinline__ void attn_verify_paged_reduce_impl(
    const float* __restrict__ part_o_f32,
    const int16_t* __restrict__ part_o_i16,
    const uint16_t* __restrict__ part_o_sc,
    const int32_t* __restrict__ part_out_q16,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    typename OutOp::PtrT __restrict__ out_ptr,
    uint16_t* __restrict__ out_scales,
    int n_tok,
    int n_q_heads,
    int n_splits
) {
    // Deterministic Stage-2 Split-KV merge supporting fp32 / i16_ue8m7 / Q15.16 partials (0 ATOM/RED).
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kPartMode = Policy::kPartMode;
    constexpr int kWph = kHeadDim / 4;
    constexpr int kWpl = (kWph + 31) / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int q_h = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (q_h >= n_q_heads || tok >= n_tok) return;

    const size_t stride_s = static_cast<size_t>(n_tok) * static_cast<size_t>(n_q_heads);
    const size_t bh = static_cast<size_t>(tok) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_h);
    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float o_acc[kWpl][4];
#pragma unroll
    for (int wi = 0; wi < kWpl; ++wi) {
        o_acc[wi][0] = 0.0f; o_acc[wi][1] = 0.0f; o_acc[wi][2] = 0.0f; o_acc[wi][3] = 0.0f;
    }
    for (int s = 0; s < n_splits; ++s) {
        const size_t ml_idx = static_cast<size_t>(s) * stride_s + bh;
        const float ls = part_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float ms = part_m[ml_idx];
        const float m_new = fmaxf(m_run, ms);
        const float alpha = (l_run > 0.0f) ? fast_exp2_cody_waite((m_run - m_new) * 1.44269504f) : 0.0f;
        const float beta = ls * fast_exp2_cody_waite((ms - m_new) * 1.44269504f);
        l_run = fmaf(l_run, alpha, beta);
        m_run = m_new;
        const float sc_i16 = (kPartMode == 1) ? ue8m7_to_f32(part_o_sc[ml_idx]) : 1.0f;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWph) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if constexpr (kPartMode == 1) {
                    const short4 sv = reinterpret_cast<const short4*>(part_o_i16 + ml_idx * static_cast<size_t>(kHeadDim))[w_idx];
                    p0 = attn_s16_to_f32_magic(sv.x) * sc_i16;
                    p1 = attn_s16_to_f32_magic(sv.y) * sc_i16;
                    p2 = attn_s16_to_f32_magic(sv.z) * sc_i16;
                    p3 = attn_s16_to_f32_magic(sv.w) * sc_i16;
                } else if constexpr (kPartMode == 2) {
                    const int4 qv = reinterpret_cast<const int4*>(part_out_q16 + ml_idx * static_cast<size_t>(kHeadDim))[w_idx];
                    p0 = attn_q15_16_unpack(qv.x);
                    p1 = attn_q15_16_unpack(qv.y);
                    p2 = attn_q15_16_unpack(qv.z);
                    p3 = attn_q15_16_unpack(qv.w);
                } else {
                    const float4 fv = reinterpret_cast<const float4*>(part_o_f32 + ml_idx * static_cast<size_t>(kHeadDim))[w_idx];
                    p0 = fv.x; p1 = fv.y; p2 = fv.z; p3 = fv.w;
                }
                o_acc[wi][0] = fmaf(p0, beta, o_acc[wi][0] * alpha);
                o_acc[wi][1] = fmaf(p1, beta, o_acc[wi][1] * alpha);
                o_acc[wi][2] = fmaf(p2, beta, o_acc[wi][2] * alpha);
                o_acc[wi][3] = fmaf(p3, beta, o_acc[wi][3] * alpha);
            }
        }
    }
    const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
    OutOp::template store<kHeadDim, kWpl>(out_ptr, out_scales, o_acc, inv_l, bh, lane);
}
// @section:end attn_verify_paged_reduce

// @section:begin attn_verify_imma
__device__ __forceinline__ int attn_vskip_cta_keep(float score_minus_m) {
    // Lossless Softmax V-Skip: exp(-18.0f) < 1.53e-8 (< FP32 ULP); CTA-uniform __syncthreads_or (BAN-10).
    return __syncthreads_or(score_minus_m >= -18.0f);
}

__device__ __forceinline__ bool attn_vskip_block_skip(float block_upper, float m_i, float sigma_eff) {
    return (block_upper + 4.0f * sigma_eff - m_i) < -18.0f;
}

template <typename Policy, typename ScaleOp, typename OutOp>
__device__ __forceinline__ void attn_verify_k5v5_imma_impl(
    const int32_t* __restrict__ q_q, const uint16_t* __restrict__ q_sc_ue8m7, const uint32_t* __restrict__ tree_mask,
    const void* __restrict__ k_data, const void* __restrict__ k_lo, const void* __restrict__ k_scales,
    const void* __restrict__ v_data, const void* __restrict__ v_lo, const void* __restrict__ v_scales,
    const uint32_t* __restrict__ kv_pages, const int32_t* __restrict__ block_tables, const int32_t* __restrict__ active_pages,
    typename OutOp::PtrT __restrict__ out_ptr, uint16_t* __restrict__ out_scales, const AttnVerifyPartOut& part,
    int n_tok, int n_q_heads, int n_kv_heads, int seq_len, int max_pages, int prefix_len, int n_splits, int split_size_tok, float inv_sqrt_d
) {
    // 1-Read k5v5 IMMA.16832.S8 verify across M<=24 x GQA (grid=(n_kv_heads, n_splits, ceil(M*gqa/16)), block=128).
    // All SMEM buffers are XOR-swizzled power-of-two arrays proven 0-BC on write AND read (4032 B total, 0 ATOM/RED).
    static_assert(Policy::kThreads == 128, "attn_verify_k5v5_imma requires 128 threads (4 warps)");
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kPageTokens = Policy::kPageTokens;
    constexpr int kUsePaged4k = Policy::kUsePaged4k;
    constexpr int kPartMode = Policy::kPartMode;
    constexpr int kWph = kHeadDim / 4;
    constexpr int kWpl = (kWph + 31) / 32;

    __shared__ int32_t s_q[16][8];     // swz: c ^ (r & 4)
    __shared__ int32_t s_k[32][8];     // swz: c ^ (r & 4)
    __shared__ int32_t s_dot[16][32];  // swz: c ^ ((r & 3) << 3) ^ ((r & 4) >> 2)
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int m_blk = static_cast<int>(blockIdx.z);
    if (kv_h >= n_kv_heads || split_idx >= n_splits) return;

    const int gqa = max(1, n_q_heads / max(1, n_kv_heads));
    const int q_rows_tot = n_tok * gqa;
    const int m_base = m_blk * 16;
    if (m_base >= q_rows_tot) return;
    const int m_cnt = min(16, q_rows_tot - m_base);

    int t_start = 0, t_end = 0;
    float rebase_th = 0.0f;
    attn_verify_split_bounds<kHeadDim, kPageTokens>(
        active_pages, kv_h, seq_len, split_size_tok, n_splits, split_idx, t_start, t_end, rebase_th
    );

    float qs_r[4];
    uint32_t tm_r[4];
    float m_i[4];
    float l_i[4];
    float o_reg[4][kWpl][4];
    bool r_ok[4];
#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        const int r = wid + 4 * rs;
        r_ok[rs] = (r < m_cnt);
        const int r_glb = m_base + r;
        const int tq = r_glb / gqa;
        const int go = r_glb - tq * gqa;
        const int qh = kv_h * gqa + go;
        const size_t bh = static_cast<size_t>(tq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
        qs_r[rs] = r_ok[rs] ? (ue8m7_to_f32(q_sc_ue8m7[bh]) * inv_sqrt_d) : 0.0f;
        tm_r[rs] = (r_ok[rs] && tree_mask != nullptr) ? tree_mask[tq] : 0xFFFFFFFFu;
        m_i[rs] = -1.0e30f;
        l_i[rs] = 0.0f;
#pragma unroll
        for (int wi = 0; wi < kWpl; ++wi) {
            o_reg[rs][wi][0] = 0.0f;
            o_reg[rs][wi][1] = 0.0f;
            o_reg[rs][wi][2] = 0.0f;
            o_reg[rs][wi][3] = 0.0f;
        }
    }

    const int ld_r = tid >> 3;  // 0..15
    const int ld_c = tid & 7;   // 0..7
    const bool q_ld_ok = (ld_r < m_cnt);
    const int q_ld_glb = m_base + ld_r;
    const int q_ld_tq = q_ld_glb / gqa;
    const int q_ld_qh = kv_h * gqa + (q_ld_glb - q_ld_tq * gqa);
    const size_t q_ld_bh = static_cast<size_t>(q_ld_tq) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(q_ld_qh);

    const int ns_p = max(1, n_splits);
    const int tps_param = (split_size_tok > 0) ? split_size_tok : ((seq_len + ns_p - 1) / ns_p);
    const int tb_begin = (n_splits <= 1 || split_size_tok > 0) ? (split_idx * tps_param) : 0;
    const int tb_end = min(seq_len, (split_idx + 1) * tps_param);
    for (int t_base = tb_begin; t_base < tb_end; t_base += 32) {
        const int t_lo = max(0, t_start - t_base);
        const int t_hi = min(32, max(0, t_end - t_base));
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int d_slice = 0; d_slice < kHeadDim; d_slice += 32) {
            const int w_col = (d_slice >> 2) + ld_c;
            s_q[ld_r][ld_c ^ (ld_r & 4)] = (q_ld_ok && w_col < kWph)
                ? q_q[q_ld_bh * static_cast<size_t>(kWph) + static_cast<size_t>(w_col)]
                : 0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int kt_loc = half * 16 + ld_r;
                const bool kt_ok = (kt_loc >= t_lo) && (kt_loc < t_hi);
                int32_t kv_w = 0;
                if (kt_ok && w_col < kWph) {
                    const AttnPlaneView kp = attn_verify_plane_view<KvBits5, KvBits5, ScaleOp, kHeadDim, kPageTokens, kUsePaged4k>(
                        k_data, k_lo, k_scales, v_data, v_lo, v_scales, kv_pages, block_tables,
                        kv_h, t_base + kt_loc, seq_len, max_pages, false
                    );
                    if (kp.p0 != nullptr) {
                        kv_w = KvBits5::decode(kp, w_col);
                        if (d_slice == 0 && ld_c == 0) s_ks[kt_loc] = ScaleOp::load(kp.scales, kp.scale_idx);
                    } else if (d_slice == 0 && ld_c == 0) {
                        s_ks[kt_loc] = 0.0f;
                    }
                } else if (d_slice == 0 && ld_c == 0) {
                    s_ks[kt_loc] = 0.0f;
                }
                s_k[kt_loc][ld_c ^ (kt_loc & 4)] = kv_w;
            }
            if (d_slice == 0 && tid < 32) {
                if (tid >= t_lo && tid < t_hi) {
                    const AttnPlaneView vp0 = attn_verify_plane_view<KvBits5, KvBits5, ScaleOp, kHeadDim, kPageTokens, kUsePaged4k>(
                        k_data, k_lo, k_scales, v_data, v_lo, v_scales, kv_pages, block_tables,
                        kv_h, t_base + tid, seq_len, max_pages, true
                    );
                    s_vs[tid] = (vp0.p0 != nullptr) ? ScaleOp::load(vp0.scales, vp0.scale_idx) : 0.0f;
                } else {
                    s_vs[tid] = 0.0f;
                }
            }
            __syncthreads();
            const uint32_t a0 = static_cast<uint32_t>(s_q[gid][tid4 ^ (gid & 4)]);
            const uint32_t a1 = static_cast<uint32_t>(s_q[gid + 8][tid4 ^ ((gid + 8) & 4)]);
            const uint32_t a2 = static_cast<uint32_t>(s_q[gid][(tid4 + 4) ^ (gid & 4)]);
            const uint32_t a3 = static_cast<uint32_t>(s_q[gid + 8][(tid4 + 4) ^ ((gid + 8) & 4)]);
            const int bk_r = wid * 8 + gid;
            const uint32_t b0 = static_cast<uint32_t>(s_k[bk_r][tid4 ^ (bk_r & 4)]);
            const uint32_t b1 = static_cast<uint32_t>(s_k[bk_r][(tid4 + 4) ^ (bk_r & 4)]);
            mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            __syncthreads();
        }
        const int c_base = wid * 8 + tid4 * 2;
        const int sw0 = ((gid & 3) << 3) ^ ((gid & 4) >> 2);
        const int r1 = gid + 8;
        const int sw1 = ((r1 & 3) << 3) ^ ((r1 & 4) >> 2);
        s_dot[gid][c_base ^ sw0] = d0;
        s_dot[gid][(c_base + 1) ^ sw0] = d1;
        s_dot[r1][c_base ^ sw1] = d2;
        s_dot[r1][(c_base + 1) ^ sw1] = d3;
        __syncthreads();

        float p_vs_reg[4];
        float max_delta_cta = -1.0e30f;
#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            const int r = wid + 4 * rs;
            const int rsw = ((r & 3) << 3) ^ ((r & 4) >> 2);
            const int tok = t_base + lane;
            bool vis = r_ok[rs] && (lane >= t_lo) && (lane < t_hi) && (s_ks[lane] != 0.0f);
            if (tok >= prefix_len) {
                const int dt = tok - prefix_len;
                vis = vis && (dt < 32) && (((tm_r[rs] >> dt) & 1u) != 0u);
            }
            const float score = vis ? (static_cast<float>(s_dot[r][lane ^ rsw]) * qs_r[rs] * s_ks[lane]) : -1.0e30f;
            const float m_tile = warp_max_f32(score);
            const bool need_r = r_ok[rs] && (m_tile > -1.0e20f) && !attn_vskip_block_skip(m_tile, m_i[rs], 0.0f);
            const bool do_reb = need_r && attn_should_lazy_rebase(m_i[rs], m_tile, rebase_th);
            const float m_new = do_reb ? fmaxf(m_i[rs], m_tile) : m_i[rs];
            const float alpha = need_r ? ((l_i[rs] > 0.0f) ? (do_reb ? exp2f((m_i[rs] - m_new) * 1.44269504f) : 1.0f) : 0.0f) : 1.0f;
            const float p = (need_r && vis) ? exp2f((score - m_new) * 1.44269504f) : 0.0f;
            // Full-mask warp reduction strictly outside conditional branch (BAN-10).
            const float p_sum = warp_sum_f32(p);
            if (need_r) {
                const float d_cur = (m_i[rs] < -1.0e20f) ? 0.0f : (m_tile - m_i[rs]);
                max_delta_cta = fmaxf(max_delta_cta, d_cur);
                l_i[rs] = fmaf(l_i[rs], alpha, p_sum);
                m_i[rs] = m_new;
#pragma unroll
                for (int wi = 0; wi < kWpl; ++wi) {
                    o_reg[rs][wi][0] *= alpha;
                    o_reg[rs][wi][1] *= alpha;
                    o_reg[rs][wi][2] *= alpha;
                    o_reg[rs][wi][3] *= alpha;
                }
            }
            p_vs_reg[rs] = p * s_vs[lane];
        }
        // Level-2 CTA-uniform lossless V-Skip + 1-Read V across 4 rows/warp (BAN-10: uniform __shfl_sync).
        if (attn_vskip_cta_keep(max_delta_cta)) {
            for (int tk = 0; tk < 32; ++tk) {
                if (tk < t_lo || tk >= t_hi) continue;  // CTA-uniform tail guard (keeps compile-time loop bound [0, 32))
                const AttnPlaneView vp = attn_verify_plane_view<KvBits5, KvBits5, ScaleOp, kHeadDim, kPageTokens, kUsePaged4k>(
                    k_data, k_lo, k_scales, v_data, v_lo, v_scales, kv_pages, block_tables,
                    kv_h, t_base + tk, seq_len, max_pages, true
                );
                if (vp.p0 == nullptr) continue;  // CTA-uniform
                float pv_b[4];
#pragma unroll
                for (int rs = 0; rs < 4; ++rs) {
                    pv_b[rs] = __shfl_sync(0xFFFFFFFFu, p_vs_reg[rs], tk);
                }
#pragma unroll
                for (int wi = 0; wi < kWpl; ++wi) {
                    const int w_idx = wi * 32 + lane;
                    if (w_idx < kWph) {
                        const int32_t vq = KvBits5::decode(vp, w_idx);
                        float v0, v1, v2, v3;
                        attn_v_unpack_magic4(vq, v0, v1, v2, v3);
#pragma unroll
                        for (int rs = 0; rs < 4; ++rs) {
                            o_reg[rs][wi][0] = fmaf(pv_b[rs], v0, o_reg[rs][wi][0]);
                            o_reg[rs][wi][1] = fmaf(pv_b[rs], v1, o_reg[rs][wi][1]);
                            o_reg[rs][wi][2] = fmaf(pv_b[rs], v2, o_reg[rs][wi][2]);
                            o_reg[rs][wi][3] = fmaf(pv_b[rs], v3, o_reg[rs][wi][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        const int r = wid + 4 * rs;
        if (r < m_cnt) {
            size_t out_row = 0u, ml_idx = 0u;
            attn_verify_map_row_indices(m_base, r, gqa, kv_h, n_q_heads, n_tok, split_idx, out_row, ml_idx);
            attn_emit_verify_row<kHeadDim, kPartMode, kWpl, OutOp>(
                out_ptr, out_scales, part.part_o_f32, part.part_o_i16, part.part_o_sc, part.part_out_q16, part.part_lse_q16, part.part_m, part.part_l,
                o_reg[rs], n_splits, out_row, ml_idx, m_i[rs], l_i[rs], lane
            );
        }
    }
}
// @section:end attn_verify_imma

// @section:begin attn_retrieve_2stage
__device__ __forceinline__ uint32_t attn_retrieve_page_max(
    const uint32_t* __restrict__ q_sign,
    const uint32_t* __restrict__ k_b1,
    int kv_h,
    int pid,
    int page_tokens,
    int total_tok,
    int d_bit,
    int head_dim,
    int hd_sh,
    int lane,
    int& best_tok_out
) {
    int best_match = -1;
    int best_tok = pid * page_tokens;
    for (int t_off = lane; t_off < page_tokens; t_off += 32) {
        const int tok = pid * page_tokens + t_off;
        int ham = 0;
        for (int w = 0; w < d_bit; ++w) {
            const size_t q_off = static_cast<size_t>(kv_h) * static_cast<size_t>(d_bit) + static_cast<size_t>(w);
            const size_t k_off = q_off * static_cast<size_t>(total_tok) + static_cast<size_t>(tok);
            ham += __popc(q_sign[q_off] ^ k_b1[k_off]);
        }
        const int match = max(0, head_dim - ham);
        if (match > best_match) {
            best_match = match;
            best_tok = tok;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int om = __shfl_xor_sync(0xFFFFFFFFu, best_match, off);
        const int ot = __shfl_xor_sync(0xFFFFFFFFu, best_tok, off);
        if (om > best_match || (om == best_match && ot < best_tok)) {
            best_match = om;
            best_tok = ot;
        }
    }
    best_tok_out = best_tok;
    const int raw_b = (hd_sh >= 0) ? ((best_match << 8) >> hd_sh) : ((best_match * 256) / max(1, head_dim));
    return static_cast<uint32_t>(min(256, max(0, raw_b)));
}

template <int kWarps>
__device__ __forceinline__ void attn_retrieve_compact_wave(
    const uint32_t s_wave_sel[32], int32_t& s_opt_kept, int32_t* __restrict__ out_page_ids,
    size_t out_base, int mand_count, int opt_budget, int base, int tid
) {
    __syncthreads();
    if (tid == 0) {
        int kept = s_opt_kept;
        for (int w = 0; w < kWarps; ++w) {
            if (s_wave_sel[w] != 0u && kept < opt_budget) {
                out_page_ids[out_base + static_cast<size_t>(mand_count + kept)] = base + w;
                ++kept;
            }
        }
        s_opt_kept = kept;
    }
    __syncthreads();
}

template <typename Policy>
__device__ __forceinline__ void attn_retrieve_2stage_impl(
    const uint32_t* __restrict__ q_sign,
    const int32_t* __restrict__ q_i8,
    const uint32_t* __restrict__ k_b1,
    const uint32_t* __restrict__ k_hi4,
    int32_t* __restrict__ out_page_ids,
    int32_t* __restrict__ out_n_selected,
    int n_kv_heads,
    int n_pages,
    int page_tokens,
    int head_dim,
    int top_k_pages,
    int n_sink_pages,
    int n_recent_pages
) {
    // Two-stage VRAM page retrieval:
    //   Pass 1: coalesced 1-bit XNOR page-max Hamming match across contiguous tokens -> 257-bin SMEM hist.
    //   Pass 2: mandatory sink/recent emitted first (guaranteed survival), then 4-bit Q4 refine over
    //           survivors (bin >= s_thresh) emitting unique optional page IDs (0 global ATOM, 0 duplicates).
    constexpr int kThreads = Policy::kThreads;
    constexpr int kWarps = kThreads / 32;
    constexpr int kStage1Cap = 2048;
    __shared__ uint32_t s_hist[257];
    __shared__ int32_t s_thresh;
    __shared__ int32_t s_opt_kept;
    __shared__ uint32_t s_wave_sel[32];
    // Packed (bin << 16) | (best_tok_offset & 0xFFFFu) caches up to 2048 pages in 8 KiB (1x k_b1 read).
    __shared__ uint32_t s_stage1[kStage1Cap];
    static_assert(kWarps <= 32, "attn_retrieve_2stage supports <= 1024 threads");

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kv_h = static_cast<int>(blockIdx.x);
    if (kv_h >= n_kv_heads || n_pages <= 0) return;

    const int d_bit = head_dim >> 5;
    const int d_nib = head_dim >> 3;
    const int total_tok = n_pages * page_tokens;
    const int sink_cnt = min(n_pages, max(0, n_sink_pages));
    const int recent_start = max(sink_cnt, n_pages - max(0, n_recent_pages));
    const int recent_cnt = max(0, n_pages - recent_start);
    const int mand_count = min(n_pages, sink_cnt + recent_cnt);
    const int budget = max(mand_count, min(top_k_pages, n_pages));
    const int opt_budget = max(0, budget - mand_count);
    const int hd_sh = (head_dim == 64) ? 6 : ((head_dim == 128) ? 7 : ((head_dim == 256) ? 8 : ((head_dim == 512) ? 9 : -1)));

    for (int i = tid; i < 257; i += kThreads) s_hist[i] = 0u;
    if (tid == 0) {
        s_thresh = 257;
        s_opt_kept = 0;
    }
    __syncthreads();

    for (int pid = wid; pid < n_pages; pid += kWarps) {
        if (pid < sink_cnt || pid >= recent_start) continue;
        int best_tok = 0;
        const uint32_t bin = attn_retrieve_page_max(q_sign, k_b1, kv_h, pid, page_tokens, total_tok, d_bit, head_dim, hd_sh, lane, best_tok);
        if (lane == 0) {
            atomicAdd(&s_hist[bin], 1u);
            if (pid < kStage1Cap) {
                const uint32_t t_off = static_cast<uint32_t>(best_tok - pid * page_tokens) & 0xFFFFu;
                s_stage1[pid] = (bin << 16u) | t_off;
            }
        }
    }
    const size_t out_base = static_cast<size_t>(kv_h) * static_cast<size_t>(top_k_pages);
    for (int i = tid; i < sink_cnt; i += kThreads) {
        if (i < budget) out_page_ids[out_base + static_cast<size_t>(i)] = i;
    }
    for (int i = tid; i < recent_cnt; i += kThreads) {
        if (sink_cnt + i < budget) out_page_ids[out_base + static_cast<size_t>(sink_cnt + i)] = recent_start + i;
    }
    __syncthreads();

    if (tid == 0 && opt_budget > 0) {
        int acc = 0;
        int cut = 256;
        for (int b = 256; b >= 0; --b) {
            acc += static_cast<int>(s_hist[b]);
            cut = b;
            if (acc >= opt_budget) break;
        }
        s_thresh = cut;
    }
    __syncthreads();

    if (opt_budget > 0) {
        // Subpass 2A: emit strictly-above-threshold pages in deterministic ascending pid order (0 atomicAdd).
        for (int base = sink_cnt; base < recent_start; base += kWarps) {
            const int pid = base + wid;
            bool sel = false;
            if (s_opt_kept < opt_budget && pid < recent_start) {
                int unused_tok = 0;
                const uint32_t bin = (pid < kStage1Cap)
                    ? (s_stage1[pid] >> 16u)
                    : attn_retrieve_page_max(q_sign, k_b1, kv_h, pid, page_tokens, total_tok, d_bit, head_dim, hd_sh, lane, unused_tok);
                sel = (static_cast<int>(bin) > s_thresh);
            }
            if (lane == 0) s_wave_sel[wid] = sel ? 1u : 0u;
            attn_retrieve_compact_wave<kWarps>(s_wave_sel, s_opt_kept, out_page_ids, out_base, mand_count, opt_budget, base, tid);
        }
    }
    __syncthreads();
    const int kept_2a = s_opt_kept;
    __syncthreads();
    if (opt_budget > 0 && kept_2a < opt_budget) {
        // Subpass 2B: refine remaining budget strictly over tie bin == s_thresh via 4-bit Q4 dot product (deterministic order).
        const int32_t* qr = q_i8 + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim >> 2);
        for (int base = sink_cnt; base < recent_start; base += kWarps) {
            const int pid = base + wid;
            const bool active = (s_opt_kept < opt_budget) && (pid < recent_start);
            int rep_tok = pid * page_tokens;
            uint32_t bin = 0u;
            if (active) {
                if (pid < kStage1Cap) {
                    const uint32_t pk = s_stage1[pid];
                    bin = pk >> 16u;
                    rep_tok = pid * page_tokens + static_cast<int>(pk & 0xFFFFu);
                } else {
                    bin = attn_retrieve_page_max(q_sign, k_b1, kv_h, pid, page_tokens, total_tok, d_bit, head_dim, hd_sh, lane, rep_tok);
                }
            }
            const bool is_tie = active && (static_cast<int>(bin) == s_thresh);
            int32_t q4_dot = 0;
            if (is_tie) {
                const uint32_t* kh = k_hi4
                    + (static_cast<size_t>(kv_h) * static_cast<size_t>(total_tok) + static_cast<size_t>(rep_tok))
                    * static_cast<size_t>(d_nib);
                for (int dn = lane; dn < d_nib; dn += 32) {
                    const uint32_t w = kh[dn];
                    q4_dot = dp4a_s8(qr[dn * 2 + 0], q4_nibbles_to_s8x4(w, 0u), q4_dot);
                    q4_dot = dp4a_s8(qr[dn * 2 + 1], q4_nibbles_to_s8x4(w, 4u), q4_dot);
                }
            }
            // Full-mask warp reduction outside data-dependent branch (BAN-10).
            const int32_t q4_sum = warp_sum_i32(q4_dot);
            if (lane == 0) s_wave_sel[wid] = (is_tie && q4_sum >= 0) ? 1u : 0u;
            attn_retrieve_compact_wave<kWarps>(s_wave_sel, s_opt_kept, out_page_ids, out_base, mand_count, opt_budget, base, tid);
        }
    }
    __syncthreads();
    if (tid == 0) {
        out_n_selected[kv_h] = min(budget, mand_count + s_opt_kept);
    }
}
// @section:end attn_retrieve_2stage

// @section:begin attn_prefill_stage_kv
template <int kTileKv, int kDW, int kDWShift, int kDWMask, int kDS, int kThreads, int kWph>
__device__ __forceinline__ void attn_prefill_stage_kv_tile(
    int32_t (&dst_s)[kTileKv][kDS],
    const int8_t* __restrict__ src_i8,
    int seq_start,
    int kv_base,
    int kv_cnt,
    int n_kv_heads,
    int kv_h,
    int dw0,
    int tid
) {
    for (int idx = tid; idx < kTileKv * kDW; idx += kThreads) {
        const int tk = idx >> kDWShift;
        const int dw = idx & kDWMask;
        const bool ok_t = (tk < kv_cnt);
        const size_t row = static_cast<size_t>(seq_start + kv_base + (ok_t ? tk : 0)) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h);
        dst_s[tk][dw] = ok_t ? reinterpret_cast<const int32_t*>(src_i8)[row * static_cast<size_t>(kWph) + static_cast<size_t>(dw0 + dw)] : 0;
    }
}
// @section:end attn_prefill_stage_kv

// @section:begin attn_prefill_qk_imma
template <int kHeadDim, int kTileKv, int kGqaTile, int kDW, int kDWShift, int kDWMask, int kDS, int kDChunks, int kThreads, int kWph>
__device__ __forceinline__ void attn_prefill_bidir_qk(
    const int8_t* __restrict__ q_i8, const int8_t* __restrict__ k_i8,
    int seq_start, int seq_len, int q_cut, int q_tok_base, int kv_base, int kv_cnt,
    int n_q_heads, int n_kv_heads, int kv_h, int q_h0, int g_base, int g_cnt,
    const int32_t (&/*q_reg*/)[1][kDChunks],
    int32_t (&/*s_kv*/)[kTileKv][kDS],
    int32_t (&s_q)[16][8], int32_t (&s_k_mma)[16][8], int32_t (&s_s)[16][16],
    float (&/*scores*/)[1][1], int tid, int wid, int lane
) {
    // 2 warps (wid=0,1) execute mma_s8_m16n8k32 across the 16-key KV tile in parallel (2x MMA throughput, 0 BC).
    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const int ld_tq = q_tok_base + (ld_r >> 2);
    const int ld_g = ld_r & 3;
    const bool q_ld_ok = (ld_tq < q_cut) && (ld_g < g_cnt);
    const int ld_qh = q_h0 + g_base + (ld_g < g_cnt ? ld_g : 0);
    const size_t q_ld_row = static_cast<size_t>(seq_start + min(ld_tq, seq_len - 1)) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(ld_qh);
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const bool k_ld_ok = (ld_r < kv_cnt);
    const size_t k_ld_row = static_cast<size_t>(seq_start + kv_base + (k_ld_ok ? ld_r : 0)) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h);
    for (int d_slice = 0; d_slice < kHeadDim; d_slice += 32) {
        const int w_col = (d_slice >> 2) + ld_c;
        const int sw = ld_c ^ (ld_r & 4);
        s_q[ld_r][sw] = (q_ld_ok && w_col < kWph)
            ? reinterpret_cast<const int32_t*>(q_i8)[q_ld_row * static_cast<size_t>(kWph) + static_cast<size_t>(w_col)]
            : 0;
        s_k_mma[ld_r][sw] = (k_ld_ok && w_col < kWph)
            ? reinterpret_cast<const int32_t*>(k_i8)[k_ld_row * static_cast<size_t>(kWph) + static_cast<size_t>(w_col)]
            : 0;
        __syncthreads();
        if (wid < 2) {
            const uint32_t a0 = static_cast<uint32_t>(s_q[gid][tid4 ^ (gid & 4)]);
            const uint32_t a1 = static_cast<uint32_t>(s_q[gid + 8][tid4 ^ ((gid + 8) & 4)]);
            const uint32_t a2 = static_cast<uint32_t>(s_q[gid][(tid4 + 4) ^ (gid & 4)]);
            const uint32_t a3 = static_cast<uint32_t>(s_q[gid + 8][(tid4 + 4) ^ ((gid + 8) & 4)]);
            const int bk_r = wid * 8 + gid;
            const uint32_t b0 = static_cast<uint32_t>(s_k_mma[bk_r][tid4 ^ (bk_r & 4)]);
            const uint32_t b1 = static_cast<uint32_t>(s_k_mma[bk_r][(tid4 + 4) ^ (bk_r & 4)]);
            mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        __syncthreads();
    }
    if (wid < 2) {
        const int c0 = wid * 8 + tid4 * 2;
        const int c1 = c0 + 1;
        const int rsw0 = (((gid >> 1) & 1) << 3) ^ ((gid >> 2) & 1);
        const int rsw1 = ((((gid + 8) >> 1) & 1) << 3) ^ (((gid + 8) >> 2) & 1);
        s_s[gid][c0 ^ rsw0] = d0;
        s_s[gid][c1 ^ rsw0] = d1;
        s_s[gid + 8][c0 ^ rsw1] = d2;
        s_s[gid + 8][c1 ^ rsw1] = d3;
    }
    __syncthreads();
}
// @section:end attn_prefill_qk_imma

// @section:begin attn_prefill_qk_dp4a
template <int kHeadDim, int kTileKv, int kGqaTile, int kDW, int kDWShift, int kDWMask, int kDS, int kDChunks, int kThreads, int kWph>
__device__ __forceinline__ void attn_prefill_bidir_qk(
    const int8_t* __restrict__ /*q_i8*/, const int8_t* __restrict__ k_i8,
    int seq_start, int /*seq_len*/, int /*q_cut*/, int /*q_tok_base*/, int kv_base, int kv_cnt,
    int /*n_q_heads*/, int n_kv_heads, int kv_h, int /*q_h0*/, int /*g_base*/, int /*g_cnt*/,
    const int32_t (&q_reg)[kGqaTile][kDChunks],
    int32_t (&s_kv)[kTileKv][kDS],
    int32_t (&/*s_q*/)[1][8], int32_t (&/*s_k_mma*/)[1][8], int32_t (&/*s_s*/)[1][16],
    float (&scores)[kGqaTile][kTileKv], int tid, int /*wid*/, int lane
) {
#pragma unroll
    for (int dc = 0; dc < kDChunks; ++dc) {
        attn_prefill_stage_kv_tile<kTileKv, kDW, kDWShift, kDWMask, kDS, kThreads, kWph>(
            s_kv, k_i8, seq_start, kv_base, kv_cnt, n_kv_heads, kv_h, dc * kDW, tid
        );
        __syncthreads();
#pragma unroll
        for (int tk = 0; tk < kTileKv; ++tk) {
            if (tk < kv_cnt) {
                const int32_t kw = (lane < kDW) ? s_kv[tk][lane] : 0;
#pragma unroll
                for (int g = 0; g < kGqaTile; ++g) {
                    const int32_t dot = (lane < kDW) ? dp4a_s8(q_reg[g][dc], kw, 0) : 0;
                    scores[g][tk] += static_cast<float>(warp_sum_i32(dot));
                }
            }
        }
        __syncthreads();
    }
}
// @section:end attn_prefill_qk_dp4a

// @section:begin attn_prefill_varlen_bidir
template <int kTileKv, int BidirMode, bool kUseImma>
__device__ __forceinline__ float attn_prefill_bidir_row_max(
    const int32_t s_s[kUseImma ? 16 : 1][16], int srow, int rsw,
    const float s_ks[kTileKv], float qs_g, float m_prev, float l_prev,
    bool hg_ok, int kv_base, int kv_cnt, int prefix_len, int q_tok_local,
    float (&row_sc)[kTileKv], float& m_tile_out
) {
    float m_tile = m_prev;
#pragma unroll
    for (int tk = 0; tk < kTileKv; ++tk) {
        if (tk < kv_cnt) {
            const int kt = kv_base + tk;
            bool vis = hg_ok;
            if constexpr (BidirMode == 1) {
                vis = vis && (kt < prefix_len);
            } else if constexpr (BidirMode == 2) {
                vis = vis && (kt < prefix_len || kt <= q_tok_local);
            }
            const float raw_s = kUseImma ? static_cast<float>(s_s[srow][tk ^ rsw]) : row_sc[tk];
            const float sv = vis ? (raw_s * qs_g * s_ks[tk]) : -1.0e30f;
            row_sc[tk] = sv;
            m_tile = fmaxf(m_tile, sv);
        } else if constexpr (kUseImma) {
            row_sc[tk] = -1.0e30f;
        }
    }
    m_tile_out = m_tile;
    return (l_prev > 0.0f) ? fast_exp_cody_waite(m_prev - m_tile) : 0.0f;
}

__device__ __forceinline__ void attn_prefill_bidir_accum_v(
    float (&o_vec)[4], float pv, int32_t vw
) {
    o_vec[0] = fmaf(pv, extract_s8_f32(vw, 0), o_vec[0]);
    o_vec[1] = fmaf(pv, extract_s8_f32(vw, 1), o_vec[1]);
    o_vec[2] = fmaf(pv, extract_s8_f32(vw, 2), o_vec[2]);
    o_vec[3] = fmaf(pv, extract_s8_f32(vw, 3), o_vec[3]);
}

template <typename Policy, int BidirMode>
__device__ __forceinline__ void attn_prefill_varlen_bidir_impl(
    const int8_t* __restrict__ q_i8,
    const int8_t* __restrict__ k_i8,
    const int8_t* __restrict__ v_i8,
    const float* __restrict__ q_scales,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ cu_seqlens,
    // FP32_BOUNDARY(reason=host_boundary, proof=Ragged/bidir prefill FP32 output [total_q, H_q, D]; 4*total_q*H*D bytes)
    float* __restrict__ out_f32,
    int n_batches,
    int n_q_heads,
    int n_kv_heads,
    int prefix_len,
    int mask_cut,
    float inv_sqrt_d
) {
    // Ragged cu_seqlens + 3-mode bidirectional attention + Warp-Split-Q (kvh-outer L2 grid, <=5.3 KiB SMEM).
    // GQA heads are tiled INSIDE the KV loop (up to 4 heads share 1 K/V DRAM load -> up to 4x less K/V bandwidth).
    // On sm_80+ (Policy::kUseImma), Q@K^T executes on bit-exact IMMA.16832.S8 (16 query rows = 4 tok x 4 GQA).
    // BidirMode: 0 = FULL_BIDIR, 1 = STATE_NO_Q (prefix-fork: query reads prefix only), 2 = STATE_ALL_Q (prefix + causal tail).
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr bool kUseImma = Policy::kUseImma;
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256 || kHeadDim == 512, "head_dim in {64,128,256,512}");
    constexpr int kTileKv = kUseImma ? 16 : 8;
    constexpr int kGqaTile = 4;
    constexpr int kDTile = (kHeadDim == 64) ? 64 : 128;
    constexpr int kDW = kDTile / 4;      // 16 (D=64) or 32 (D=128..512)
    constexpr int kDWShift = (kDW == 16) ? 4 : 5;
    constexpr int kDWMask = kDW - 1;
    constexpr int kDS = (kDW == 16) ? 16 : 33;
    constexpr int kDChunks = kHeadDim / kDTile;
    constexpr int kThreads = Policy::kThreads;
    constexpr int kWarps = kThreads / 32;
    constexpr int kWph = kHeadDim / 4;
    static_assert(!kUseImma || kThreads == 128, "IMMA varlen bidir prefill requires 128 threads (4 warps)");

    __shared__ int32_t s_kv[kTileKv][kDS];
    __shared__ float s_ks[kTileKv];
    __shared__ float s_vs[kTileKv];
    __shared__ int32_t s_q[kUseImma ? 16 : 1][8];
    __shared__ int32_t s_k_mma[kUseImma ? 16 : 1][8];
    __shared__ int32_t s_s[kUseImma ? 16 : 1][16];
    __shared__ int32_t s_p_q30[(kUseImma && kDChunks > 1) ? 16 : 1][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b_idx = static_cast<int>(blockIdx.z);
    const int kv_h = static_cast<int>(blockIdx.y);
    if (b_idx >= n_batches || kv_h >= n_kv_heads) return;

    const int seq_start = cu_seqlens[b_idx];
    const int seq_end = cu_seqlens[b_idx + 1];
    const int seq_len = seq_end - seq_start;
    if (seq_len <= 0) return;

    const int q_cut = (mask_cut > 0 && mask_cut < seq_len) ? mask_cut : seq_len;
    const int q_tok_base = static_cast<int>(blockIdx.x) * kWarps;
    const int q_tok_local = q_tok_base + wid;
    const bool q_ok = (q_tok_local < q_cut);
    const int gqa = max(1, n_q_heads / max(1, n_kv_heads));
    const int q_h0 = kv_h * gqa;
    const int kv_limit = (BidirMode == 1) ? min(seq_len, max(0, prefix_len)) : seq_len;

    for (int g_base = 0; g_base < gqa; g_base += kGqaTile) {
        const int g_cnt = min(kGqaTile, gqa - g_base);
        float qs[kGqaTile];
        float m_i[kGqaTile];
        float l_i[kGqaTile];
        int32_t q_reg[kUseImma ? 1 : kGqaTile][kDChunks];
        float o_reg[kGqaTile][kDChunks][4];
#pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
            const bool hg_ok = q_ok && (g < g_cnt);
            const int cur_qh = q_h0 + g_base + (g < g_cnt ? g : 0);
            const size_t q_row = static_cast<size_t>(seq_start + min(q_tok_local, seq_len - 1)) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(cur_qh);
            qs[g] = hg_ok ? (q_scales[q_row] * inv_sqrt_d) : 0.0f;
            m_i[g] = -1.0e30f;
            l_i[g] = 0.0f;
#pragma unroll
            for (int dc = 0; dc < kDChunks; ++dc) {
                if constexpr (!kUseImma) {
                    const int w_idx = dc * kDW + lane;
                    q_reg[g][dc] = (hg_ok && lane < kDW && w_idx < kWph)
                        ? reinterpret_cast<const int32_t*>(q_i8)[q_row * static_cast<size_t>(kWph) + static_cast<size_t>(w_idx)]
                        : 0;
                }
                o_reg[g][dc][0] = 0.0f;
                o_reg[g][dc][1] = 0.0f;
                o_reg[g][dc][2] = 0.0f;
                o_reg[g][dc][3] = 0.0f;
            }
        }
        if constexpr (kUseImma) {
            q_reg[0][0] = 0;
        }

        for (int kv_base = 0; kv_base < kv_limit; kv_base += kTileKv) {
            const int kv_cnt = min(kTileKv, kv_limit - kv_base);
            if (tid < kTileKv) {
                const bool in_kv = (tid < kv_cnt);
                const size_t kv_srow = static_cast<size_t>(seq_start + kv_base + (in_kv ? tid : 0)) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h);
                s_ks[tid] = in_kv ? k_scales[kv_srow] : 0.0f;
                s_vs[tid] = in_kv ? v_scales[kv_srow] : 0.0f;
            }
            float scores[kUseImma ? 1 : kGqaTile][kUseImma ? 1 : kTileKv];
            if constexpr (!kUseImma) {
#pragma unroll
                for (int g = 0; g < kGqaTile; ++g) {
#pragma unroll
                    for (int t = 0; t < kTileKv; ++t) {
                        scores[g][t] = 0.0f;
                    }
                }
            } else {
                scores[0][0] = 0.0f;
            }
            attn_prefill_bidir_qk<kHeadDim, kTileKv, kGqaTile, kDW, kDWShift, kDWMask, kDS, kDChunks, kThreads, kWph>(
                q_i8, k_i8, seq_start, seq_len, q_cut, q_tok_base, kv_base, kv_cnt,
                n_q_heads, n_kv_heads, kv_h, q_h0, g_base, g_cnt,
                q_reg, s_kv, s_q, s_k_mma, s_s, scores, tid, wid, lane
            );

            if constexpr (kUseImma && kDChunks == 1) {
                attn_prefill_stage_kv_tile<kTileKv, kDW, kDWShift, kDWMask, kDS, kThreads, kWph>(
                    s_kv, v_i8, seq_start, kv_base, kv_cnt, n_kv_heads, kv_h, 0, tid
                );
                __syncthreads();
#pragma unroll
                for (int g = 0; g < kGqaTile; ++g) {
                    const int srow = wid * kGqaTile + g, rsw = (((srow >> 1) & 1) << 3) ^ ((srow >> 2) & 1);
                    float row_sc[kTileKv], m_tile = m_i[g];
                    const float alpha = attn_prefill_bidir_row_max<kTileKv, BidirMode, true>(
                        s_s, srow, rsw, s_ks, qs[g], m_i[g], l_i[g], q_ok && (g < g_cnt), kv_base, kv_cnt, prefix_len, q_tok_local, row_sc, m_tile
                    );
                    float l_add = 0.0f;
                    o_reg[g][0][0] *= alpha;
                    o_reg[g][0][1] *= alpha;
                    o_reg[g][0][2] *= alpha;
                    o_reg[g][0][3] *= alpha;
#pragma unroll
                    for (int tk = 0; tk < kTileKv; ++tk) {
                        if (tk < kv_cnt) {
                            const float pv = (row_sc[tk] > -1.0e20f) ? fast_exp_cody_waite(row_sc[tk] - m_tile) : 0.0f;
                            l_add += pv;
                            if (lane < kDW) {
                                attn_prefill_bidir_accum_v(o_reg[g][0], pv * s_vs[tk], s_kv[tk][lane]);
                            }
                        }
                    }
                    l_i[g] = fmaf(l_i[g], alpha, l_add);
                    m_i[g] = m_tile;
                }
                __syncthreads();
            } else {
                constexpr float kPScaleQ30 = 1073741824.0f;
                constexpr float kPInvQ30 = 9.313225746154785e-10f;
#pragma unroll
                for (int g = 0; g < kGqaTile; ++g) {
                    const int srow = wid * kGqaTile + g, rsw = (((srow >> 1) & 1) << 3) ^ ((srow >> 2) & 1);
                    float row_sc[kUseImma ? kTileKv : 1], m_tile = m_i[g];
                    float alpha = 0.0f;
                    if constexpr (kUseImma) {
                        alpha = attn_prefill_bidir_row_max<kTileKv, BidirMode, true>(
                            s_s, srow, rsw, s_ks, qs[g], m_i[g], l_i[g], q_ok && (g < g_cnt), kv_base, kv_cnt, prefix_len, q_tok_local, row_sc, m_tile
                        );
                    } else {
                        alpha = attn_prefill_bidir_row_max<kTileKv, BidirMode, false>(
                            s_s, srow, rsw, s_ks, qs[g], m_i[g], l_i[g], q_ok && (g < g_cnt), kv_base, kv_cnt, prefix_len, q_tok_local, scores[g], m_tile
                        );
                    }
                    float l_add = 0.0f;
#pragma unroll
                    for (int tk = 0; tk < kTileKv; ++tk) {
                        if (tk < kv_cnt) {
                            if constexpr (kUseImma) {
                                const float pv = (row_sc[tk] > -1.0e20f) ? fast_exp_cody_waite(row_sc[tk] - m_tile) : 0.0f;
                                if (lane == 0) {
                                    s_p_q30[srow][tk ^ rsw] = __float2int_rn(fminf(fmaxf(pv * kPScaleQ30, 0.0f), kPScaleQ30));
                                }
                                l_add += pv;
                            } else {
                                const float pv = (scores[g][tk] > -1.0e20f) ? fast_exp_cody_waite(scores[g][tk] - m_tile) : 0.0f;
                                scores[g][tk] = pv * s_vs[tk];
                                l_add += pv;
                            }
                        } else if constexpr (kUseImma) {
                            if (lane == 0) {
                                s_p_q30[srow][tk ^ rsw] = 0;
                            }
                        }
                    }
                    l_i[g] = fmaf(l_i[g], alpha, l_add);
                    m_i[g] = m_tile;
#pragma unroll
                    for (int dc = 0; dc < kDChunks; ++dc) {
                        o_reg[g][dc][0] *= alpha;
                        o_reg[g][dc][1] *= alpha;
                        o_reg[g][dc][2] *= alpha;
                        o_reg[g][dc][3] *= alpha;
                    }
                }
#pragma unroll
                for (int dc = 0; dc < kDChunks; ++dc) {
                    attn_prefill_stage_kv_tile<kTileKv, kDW, kDWShift, kDWMask, kDS, kThreads, kWph>(
                        s_kv, v_i8, seq_start, kv_base, kv_cnt, n_kv_heads, kv_h, dc * kDW, tid
                    );
                    __syncthreads();
                    if (lane < kDW) {
#pragma unroll
                        for (int tk = 0; tk < kTileKv; ++tk) {
                            if (tk < kv_cnt) {
                                const int32_t vw = s_kv[tk][lane];
                                const float v0 = extract_s8_f32(vw, 0);
                                const float v1 = extract_s8_f32(vw, 1);
                                const float v2 = extract_s8_f32(vw, 2);
                                const float v3 = extract_s8_f32(vw, 3);
                                const float vs_tk = kUseImma ? (s_vs[tk] * kPInvQ30) : 1.0f;
#pragma unroll
                                for (int g = 0; g < kGqaTile; ++g) {
                                    float pv = 0.0f;
                                    if constexpr (kUseImma) {
                                        const int srow = wid * kGqaTile + g;
                                        const int rsw = (((srow >> 1) & 1) << 3) ^ ((srow >> 2) & 1);
                                        pv = static_cast<float>(s_p_q30[srow][tk ^ rsw]) * vs_tk;
                                    } else {
                                        pv = scores[g][tk];
                                    }
                                    o_reg[g][dc][0] = fmaf(pv, v0, o_reg[g][dc][0]);
                                    o_reg[g][dc][1] = fmaf(pv, v1, o_reg[g][dc][1]);
                                    o_reg[g][dc][2] = fmaf(pv, v2, o_reg[g][dc][2]);
                                    o_reg[g][dc][3] = fmaf(pv, v3, o_reg[g][dc][3]);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if (q_ok) {
#pragma unroll
            for (int g = 0; g < kGqaTile; ++g) {
                if (g < g_cnt) {
                    const int cur_qh = q_h0 + g_base + g;
                    const size_t q_row = static_cast<size_t>(seq_start + q_tok_local) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(cur_qh);
                    const float inv_l = (l_i[g] > 0.0f) ? fast_rcp_f32(l_i[g]) : 0.0f;
                    float4* dst = reinterpret_cast<float4*>(out_f32 + q_row * static_cast<size_t>(kHeadDim));
#pragma unroll
                    for (int dc = 0; dc < kDChunks; ++dc) {
                        const int w_idx = dc * kDW + lane;
                        if (lane < kDW && w_idx < kWph) {
                            dst[w_idx] = make_float4(o_reg[g][dc][0] * inv_l, o_reg[g][dc][1] * inv_l, o_reg[g][dc][2] * inv_l, o_reg[g][dc][3] * inv_l);
                        }
                    }
                }
            }
        }
    }
}
// @section:end attn_prefill_varlen_bidir

}  // namespace gpu_triage_cg
