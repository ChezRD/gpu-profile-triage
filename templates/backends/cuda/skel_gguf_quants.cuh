#pragma once
// Canonical GGUF K-Quant, I-Quant, Ternary (TQ1/TQ2/Trit5/PTQ1), and 1-bit (Q1_0_G128) skeleton.
// Covers all 19 formats with exact GGML block sizes and layouts:
//   K-quants (256 elems): q2_k (84B), q3_k (110B), q4_k (144B), q5_k (176B), q6_k (210B)
//   I-quants:             iq4_nl (18B/32), iq4_xs (136B/256), iq3_s (110B/256), iq3_xxs (98B/256),
//                         iq2_s (82B/256), iq2_xs (74B/256), iq2_xxs (66B/256), iq1_s (50B/256), iq1_m (56B/256)
//   Ternary / 1-bit:      tq1_0 (54B/256), tq2_0 (66B/256), trit5 (28B/128), ptq1_0 (28B/128), q1_0_g128 (18B/128)
// Guarantees:
//   - Zero LDG.E.U8 byte-load storms (all even-stride blocks read via load_u16_2b / load_u32_2b!)
//   - Zero divergent __constant__ LUTs (iq4_nl/iq4_xs use 4-reg branchless PRMT table16; iq1..3 read global g_lut!)
//   - Shared driver templates for GEMV (`gguf_gemv_impl`) and IMMA (`gguf_imma_impl`, direct/coalesced ternary) - 0 emitted clones!
//   - Zero #if __CUDA_ARCH__, zero FP16/BF16 global intermediates.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin gguf_hlp_scale_k4
__device__ __forceinline__ void gguf_scale_min_k4(int j, const uint8_t* sc, uint32_t& d_out, uint32_t& m_out) {
    const uint32_t w0 = load_u32_2b(sc);
    const uint32_t w1 = load_u32_2b(sc + 4);
    const uint32_t w2 = load_u32_2b(sc + 8);
    if (j < 4) {
        d_out = (w0 >> (j * 8)) & 63u;
        m_out = (w1 >> (j * 8)) & 63u;
    } else {
        const int s = (j - 4) * 8;
        d_out = ((w2 >> s) & 0xFu) | (((w0 >> (s + 6)) & 3u) << 4u);
        m_out = ((w2 >> (s + 4)) & 0xFu) | (((w1 >> (s + 6)) & 3u) << 4u);
    }
}
// @section:end gguf_hlp_scale_k4

// @section:begin gguf_hlp_dot_generic
template <typename Codec>
__device__ __forceinline__ float gguf_dot_block_generic(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
    float acc = 0.0f;
    for (int i = 0; i < Codec::kBlockElems; ++i) {
        acc = fmaf(Codec::load_elem(bp, i, g_lut), xb[i], acc);
    }
    return acc;
}
// @section:end gguf_hlp_dot_generic

// @section:begin gguf_hlp_idx256
struct GgufIdx256 {
    int n, r, j, half, l;
};
__device__ __forceinline__ GgufIdx256 gguf_idx256(int idx) {
    const int n = idx >> 7;
    const int r = idx & 127;
    return GgufIdx256{n, r, r >> 5, (r >> 4) & 1, r & 15};
}
// @section:end gguf_hlp_idx256

// @section:begin gguf_hlp_k45
struct GgufK45Hdr {
    float d, dm;
    int g, half, l;
    uint32_t sc, mn;
};
__device__ __forceinline__ GgufK45Hdr gguf_k45_hdr(const uint8_t* bp, int idx) {
    const float d = f16_bits_to_f32(load_u16_2b(bp));
    const float dm = f16_bits_to_f32(load_u16_2b(bp + 2));
    const int g = idx >> 6;
    const int half = (idx >> 5) & 1;
    uint32_t sc = 0u, mn = 0u;
    gguf_scale_min_k4(g * 2 + half, bp + 4, sc, mn);
    return GgufK45Hdr{d, dm, g, half, idx & 31, sc, mn};
}
// @section:end gguf_hlp_k45

// @section:begin gguf_hlp_q3k_sw
__device__ __forceinline__ uint32_t gguf_q3k_unpack_sw(uint32_t a0, uint32_t a1, uint32_t tmp, int sw_sel) {
    const uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
    return (sw_sel == 0) ? ((a0 & km2) | ((tmp & km1) << 4u))
        : ((sw_sel == 1) ? ((a1 & km2) | (((tmp >> 2u) & km1) << 4u))
        : ((sw_sel == 2) ? (((a0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u))
        : (((a1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u))));
}
// @section:end gguf_hlp_q3k_sw

// @section:begin gguf_hlp_iq_idx
struct GgufIqIdx {
    int ib, r, l, j;
};
__device__ __forceinline__ GgufIqIdx gguf_iq_idx32(int idx) {
    const int r = idx & 31;
    return GgufIqIdx{idx >> 5, r, r >> 3, r & 7};
}
// @section:end gguf_hlp_iq_idx

// @section:begin gguf_hlp_iq_ksign
__device__ __forceinline__ uint32_t gguf_iq_ksign_byte(const uint32_t* g_lut, int lut_off, uint32_t s_idx) {
    return (g_lut[lut_off + (s_idx >> 2)] >> ((s_idx & 3u) * 8u)) & 0xFFu;
}
// @section:end gguf_hlp_iq_ksign

// @section:begin gguf_hlp_iq3_dq
__device__ __forceinline__ float gguf_iq3_dequant(
    float db, const uint32_t* g_lut, uint32_t q_idx, uint32_t signs, int pair, int j
) {
    const uint32_t gword = __ldg(g_lut + q_idx);
    const float mag = static_cast<float>((gword >> (j * 8)) & 0xFFu);
    return db * mag * ((signs & (1u << (pair * 4 + j))) ? -1.0f : 1.0f);
}
// @section:end gguf_hlp_iq3_dq

// @section:begin gguf_hlp_iq2_dq
__device__ __forceinline__ float gguf_iq2_dequant(
    float db, const uint32_t* g_lut, uint32_t g_idx, uint32_t signs, int j
) {
    const uint32_t gword = __ldg(g_lut + g_idx * 2u + (j >> 2));
    const float mag = static_cast<float>((gword >> ((j & 3) * 8)) & 0xFFu);
    return db * mag * ((signs & (1u << j)) ? -1.0f : 1.0f);
}
// @section:end gguf_hlp_iq2_dq

// @section:begin gguf_hlp_iq1_dq
__device__ __forceinline__ float gguf_iq1_dequant(
    float dl, float delta, const uint32_t* g_lut, uint32_t g_idx, int j
) {
    const uint32_t gcode = __ldg(g_lut + g_idx);
    const int trit = static_cast<int>((gcode >> (j * 2)) & 3u) - 1;
    return dl * (static_cast<float>(trit) + delta);
}
// @section:end gguf_hlp_iq1_dq

// @section:begin gguf_hlp_trit_step
__device__ __forceinline__ float gguf_trit_step_dequant(uint32_t b, int n_step, float d) {
    uint32_t v = b & 0xFFu;
    uint32_t t = 0u;
    for (int s = 0; s <= n_step; ++s) {
        const uint32_t w = v * 3u;
        t = w >> 8u;
        v = w & 0xFFu;
    }
    return static_cast<float>(static_cast<int>(t) - 1) * d;
}
// @section:end gguf_hlp_trit_step

// @section:begin gguf_hlp_byte_u32
__device__ __forceinline__ uint32_t gguf_byte_from_u32(uint32_t w, int idx) {
    return (w >> ((idx & 3) * 8)) & 0xFFu;
}
// @section:end gguf_hlp_byte_u32

// @section:begin gguf_hlp_read_byte
__device__ __forceinline__ uint32_t gguf_read_byte_2b(const uint8_t* p, int off) {
    const uint16_t w = load_u16_2b(p + (off & ~1));
    return (off & 1) ? static_cast<uint32_t>(w >> 8u) : static_cast<uint32_t>(w & 0xFFu);
}
// @section:end gguf_hlp_read_byte

// @section:begin gguf_hlp_dot_u8
__device__ __forceinline__ float gguf_dot_u8_f32_4(uint32_t q4_s8, const float* xp) {
    const float f0 = extract_s8_f32(static_cast<int32_t>(q4_s8), 0);
    const float f1 = extract_s8_f32(static_cast<int32_t>(q4_s8), 1);
    const float f2 = extract_s8_f32(static_cast<int32_t>(q4_s8), 2);
    const float f3 = extract_s8_f32(static_cast<int32_t>(q4_s8), 3);
    return fmaf(f0, xp[0], fmaf(f1, xp[1], fmaf(f2, xp[2], f3 * xp[3])));
}
// @section:end gguf_hlp_dot_u8

// @section:begin gguf_hlp_dot_4w
template <typename StepOp>
__device__ __forceinline__ float gguf_dot_block_4w(const uint8_t* bp, const float* xb) {
    const float d = f16_bits_to_f32(load_u16_2b(bp));
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        acc += StepOp::step(w, load_u32_2b(bp + 2 + w * 4), xb);
    }
    return acc * d;
}
// @section:end gguf_hlp_dot_4w

// @section:begin gguf_hlp_iq4_elem
__device__ __forceinline__ int8_t gguf_iq4_nl_elem(uint32_t idx) {
    const uint32_t i = idx & 15u;
    const uint32_t t0 = 0xBFAD9881u;
    const uint32_t t1 = 0xF6EADDCFu;
    const uint32_t t2 = 0x26190D01u;
    const uint32_t t3 = 0x71594535u;
    const uint32_t word = (i < 4u) ? t0 : ((i < 8u) ? t1 : ((i < 12u) ? t2 : t3));
    return static_cast<int8_t>((word >> ((i & 3u) * 8u)) & 0xFFu);
}
// @section:end gguf_hlp_iq4_elem

// @section:begin gguf_codec_q2_k
struct GgufQ2K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 84;
    // scales[16], qs[64], d(f16), dmin(f16)
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 80));
        const float dm = f16_bits_to_f32(load_u16_2b(bp + 82));
        float acc = 0.0f;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* q = bp + 16 + (n >> 2);
            for (int j = 0; j < 4; ++j) {
                const int sh = j * 2;
                const uint32_t sc0 = gguf_read_byte_2b(bp, is++);
                const float dl0 = d * static_cast<float>(sc0 & 0xFu);
                const float ml0 = dm * static_cast<float>(sc0 >> 4u);
                float s0 = 0.0f, xs0 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float x = xb[n + j * 32 + l];
                    s0 = fmaf(static_cast<float>((gguf_read_byte_2b(q, l) >> sh) & 3u), x, s0);
                    xs0 += x;
                }
                acc = fmaf(dl0, s0, fmaf(-ml0, xs0, acc));
                const uint32_t sc1 = gguf_read_byte_2b(bp, is++);
                const float dl1 = d * static_cast<float>(sc1 & 0xFu);
                const float ml1 = dm * static_cast<float>(sc1 >> 4u);
                float s1 = 0.0f, xs1 = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float x = xb[n + j * 32 + 16 + l];
                    s1 = fmaf(static_cast<float>((gguf_read_byte_2b(q, l + 16) >> sh) & 3u), x, s1);
                    xs1 += x;
                }
                acc = fmaf(dl1, s1, fmaf(-ml1, xs1, acc));
            }
        }
        return acc;
    }
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 80));
        const float dm = f16_bits_to_f32(load_u16_2b(bp + 82));
        const GgufIdx256 ix = gguf_idx256(idx);
        const uint32_t sc = gguf_read_byte_2b(bp, ix.n * 8 + ix.j * 2 + ix.half);
        const uint32_t qb = gguf_read_byte_2b(bp + 16 + ix.n * 32, ix.half * 16 + ix.l);
        const int q = static_cast<int>((qb >> (ix.j * 2)) & 3u);
        return d * static_cast<float>(sc & 0xFu) * static_cast<float>(q) - dm * static_cast<float>(sc >> 4u);
    }
};
// @section:end gguf_codec_q2_k

// @section:begin gguf_codec_q3_k
struct GgufQ3K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 110;
    // hmask[32], qs[64], scales[12], d(f16)
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d_all = f16_bits_to_f32(load_u16_2b(bp + 108));
        const GgufIdx256 ix = gguf_idx256(idx);
        const int is = ix.n * 8 + ix.j * 2 + ix.half;
        const uint32_t sw = gguf_q3k_unpack_sw(load_u32_2b(bp + 96), load_u32_2b(bp + 100), load_u32_2b(bp + 104), is >> 2);
        const int sc_i = static_cast<int>(gguf_byte_from_u32(sw, is & 3)) - 32;
        const uint32_t qb = gguf_read_byte_2b(bp + 32 + ix.n * 32, ix.half * 16 + ix.l);
        const uint32_t hb = gguf_read_byte_2b(bp, ix.half * 16 + ix.l);
        const uint32_t m_bit = 1u << (ix.n * 4 + ix.j);
        const int q = static_cast<int>((qb >> (ix.j * 2)) & 3u) - ((hb & m_bit) ? 0 : 4);
        return d_all * static_cast<float>(sc_i) * static_cast<float>(q);
    }
    __device__ __forceinline__ static void load_k32_i8(const uint8_t* bp, int k_in, int tg, uint32_t& a0, uint32_t& a2, float& s0) {
        // SMEM-staged 110B Q3_K -> exact unsigned u8 (q*sc_i + 124 in [0, 252], 0 FMNMX/div/re-quant).
        s0 = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(bp + 108));
        const int n = k_in >> 7;
        const int j = (k_in & 127) >> 5;
        const int is0 = n * 8 + j * 2;
        const uint32_t sw = gguf_q3k_unpack_sw(
            *reinterpret_cast<const uint32_t*>(bp + 96),
            *reinterpret_cast<const uint32_t*>(bp + 100),
            *reinterpret_cast<const uint32_t*>(bp + 104),
            is0 >> 2
        );
        const int sc0 = static_cast<int>(gguf_byte_from_u32(sw, is0 & 3)) - 32;
        const int sc1 = static_cast<int>(gguf_byte_from_u32(sw, (is0 + 1) & 3)) - 32;
        const uint32_t q_w0 = *reinterpret_cast<const uint32_t*>(bp + 32 + n * 32 + tg * 4);
        const uint32_t q_w1 = *reinterpret_cast<const uint32_t*>(bp + 32 + n * 32 + 16 + tg * 4);
        const uint32_t h_w0 = *reinterpret_cast<const uint32_t*>(bp + tg * 4);
        const uint32_t h_w1 = *reinterpret_cast<const uint32_t*>(bp + 16 + tg * 4);
        const int m_shift = n * 4 + j;
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q0 = static_cast<int>((q_w0 >> (c * 8 + j * 2)) & 3u) - (((h_w0 >> (c * 8 + m_shift)) & 1u) ? 0 : 4);
            const int q1 = static_cast<int>((q_w1 >> (c * 8 + j * 2)) & 3u) - (((h_w1 >> (c * 8 + m_shift)) & 1u) ? 0 : 4);
            p0 |= static_cast<uint32_t>(q0 * sc0 + 124) << (c * 8);
            p1 |= static_cast<uint32_t>(q1 * sc1 + 124) << (c * 8);
        }
        a0 = p0;
        a2 = p1;
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufQ3K>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_q3_k

// @section:begin gguf_codec_q4_k
struct GgufQ4K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 144;
    // d(f16), dmin(f16), scales[12], qs[128]
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const GgufK45Hdr h = gguf_k45_hdr(bp, idx);
        const uint32_t qb = gguf_read_byte_2b(bp + 16 + h.g * 32, h.l);
        const int q = static_cast<int>(h.half ? (qb >> 4u) : (qb & 0xFu));
        return h.d * static_cast<float>(h.sc) * static_cast<float>(q) - h.dm * static_cast<float>(h.mn);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufQ4K>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_q4_k

// @section:begin gguf_codec_q5_k
struct GgufQ5K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 176;
    // d(f16), dmin(f16), scales[12], qh[32], qs[128]
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const GgufK45Hdr h = gguf_k45_hdr(bp, idx);
        const uint32_t ql = gguf_read_byte_2b(bp + 48 + h.g * 32, h.l);
        const uint32_t qh = gguf_read_byte_2b(bp + 16, h.l);
        const uint32_t hb = (qh >> (h.g * 2 + h.half)) & 1u;
        const int q = static_cast<int>((h.half ? (ql >> 4u) : (ql & 0xFu)) + (hb << 4u));
        return h.d * static_cast<float>(h.sc) * static_cast<float>(q) - h.dm * static_cast<float>(h.mn);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufQ5K>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_q5_k

// @section:begin gguf_codec_q6_k
struct GgufQ6K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 210;
    // ql[128], qh[64], scales[16] (int8), d(f16) | KB guard: J <= 32 register tier!
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 208));
        const int n = idx >> 7;
        const int r = idx & 127;
        const int qg = r >> 5;  // 0, 1, 2, 3
        const int l = r & 31;
        const int is = (l >> 4) + qg * 2 + n * 8;
        const int8_t sc = static_cast<int8_t>(gguf_read_byte_2b(bp + 192, is));
        const uint32_t ql_b = gguf_read_byte_2b(bp + n * 64, ((qg & 1) * 32) + l);
        const uint32_t qh_b = gguf_read_byte_2b(bp + 128 + n * 32, l);
        const uint32_t lo = (qg >= 2) ? (ql_b >> 4u) : (ql_b & 0xFu);
        const uint32_t hi = (qh_b >> (qg * 2)) & 3u;
        const int q = static_cast<int>(lo | (hi << 4u)) - 32;
        return d * static_cast<float>(sc) * static_cast<float>(q);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufQ6K>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_q6_k

// @section:begin gguf_codec_iq4_nl
struct GgufIq4Nl {
    static constexpr int kBlockElems = 32;
    static constexpr int kBlockBytes = 18;
    // d(f16), qs[16] using branchless 8-nibble PRMT table16 (0 SMEM, 0 LDC)!
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const uint32_t qb = gguf_read_byte_2b(bp + 2, idx & 15);
        const uint32_t nib = (idx >= 16) ? (qb >> 4u) : (qb & 0xFu);
        return d * static_cast<float>(gguf_iq4_nl_elem(nib));
    }
    __device__ __forceinline__ static void load_k32_i8(const uint8_t* bp, int /*k_in*/, int tg, uint32_t& a_lo, uint32_t& a_hi, float& scale) {
        scale = f16_bits_to_f32(load_u16_2b(bp));
        decode_iq4_nl_8(load_u32_2b(bp + 2 + tg * 4), a_lo, a_hi);
    }
    struct DotStep {
        __device__ __forceinline__ static float step(int w, uint32_t pk, const float* x) {
            uint32_t ev = 0u, od = 0u;
            decode_iq4_nl_8(pk, ev, od);
            return gguf_dot_u8_f32_4(ev, x + w * 4) + gguf_dot_u8_f32_4(od, x + w * 4 + 16);
        }
    };
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* /*g_lut*/) {
        return gguf_dot_block_4w<DotStep>(bp, xb);
    }
};
// @section:end gguf_codec_iq4_nl

// @section:begin gguf_codec_iq4_xs
struct GgufIq4Xs {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 136;
    // d(f16), scales_h(u16), scales_l[4], qs[128]
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const uint32_t sh = load_u16_2b(bp + 2);
        const int ib = idx >> 5;
        const int r = idx & 31;
        const uint32_t sl_b = gguf_read_byte_2b(bp + 4, ib >> 1);
        const int ls = static_cast<int>(((sl_b >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (ib * 2)) & 3u) << 4u));
        const uint32_t qb = gguf_read_byte_2b(bp + 8 + ib * 16, r & 15);
        const uint32_t nib = (r >= 16) ? (qb >> 4u) : (qb & 0xFu);
        return d * static_cast<float>(ls - 32) * static_cast<float>(gguf_iq4_nl_elem(nib));
    }
    __device__ __forceinline__ static void load_k32_i8(const uint8_t* bp, int k_in, int tg, uint32_t& a_lo, uint32_t& a_hi, float& scale) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const uint32_t sh = load_u16_2b(bp + 2);
        const int ib = k_in >> 5;
        const uint32_t sl_b = gguf_read_byte_2b(bp + 4, ib >> 1);
        const int ls = static_cast<int>(((sl_b >> ((ib & 1) * 4)) & 0xFu) | (((sh >> (ib * 2)) & 3u) << 4u));
        scale = d * static_cast<float>(ls - 32);
        decode_iq4_nl_8(load_u32_2b(bp + 8 + ib * 16 + tg * 4), a_lo, a_hi);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq4Xs>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq4_xs

// @section:begin gguf_codec_iq3_xxs
struct GgufIq3Xxs {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 98;
    // d(f16), qs[64], scales_and_signs[32]. g_lut layout: [0..255]=iq3xxs_grid(u32), [256..287]=ksigns_iq2xs(128B packed).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const int pair = (ix.r >> 2) & 1;
        const int j = ix.r & 3;
        const uint32_t aux = load_u32_2b(bp + 66 + ix.ib * 4);
        const float db = d * (0.5f + static_cast<float>(aux >> 28u)) * 0.5f;
        const uint32_t signs = gguf_iq_ksign_byte(g_lut, 256, (aux >> (7 * ix.l)) & 127u);
        const uint32_t q_idx = gguf_read_byte_2b(bp + 2 + ix.ib * 8, 2 * ix.l + pair);
        return gguf_iq3_dequant(db, g_lut, q_idx, signs, pair, j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq3Xxs>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq3_xxs

// @section:begin gguf_codec_iq3_s
struct GgufIq3S {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 110;
    // d(f16), qs[64], qh[8], signs[32], scales[4]. g_lut: [0..511]=iq3s_grid(u32).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const int pair = (ix.r >> 2) & 1;
        const int j = ix.r & 3;
        const uint32_t sc_b = gguf_read_byte_2b(bp + 106, ix.ib >> 1);
        const uint32_t sc_n = (ix.ib & 1) ? (sc_b >> 4u) : (sc_b & 0xFu);
        const float db = d * static_cast<float>(1u + 2u * sc_n);
        const uint32_t qh_b = gguf_read_byte_2b(bp + 66, ix.ib);
        const uint32_t qs_b = gguf_read_byte_2b(bp + 2 + ix.ib * 8, 2 * ix.l + pair);
        const uint32_t q_idx = qs_b | ((qh_b << (8 - 2 * ix.l - pair)) & 256u);
        const uint32_t signs = gguf_read_byte_2b(bp + 74 + ix.ib * 4, ix.l);
        return gguf_iq3_dequant(db, g_lut, q_idx, signs, pair, j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq3S>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq3_s

// @section:begin gguf_codec_iq2_xxs
struct GgufIq2Xxs {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 66;
    // d(f16), qs[64]. g_lut: [0..511]=iq2xxs_grid(256 x u64 as u32 pairs), [512..543]=ksigns_iq2xs(128B).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const uint32_t a0 = load_u32_2b(bp + 2 + ix.ib * 8);
        const uint32_t a1 = load_u32_2b(bp + 6 + ix.ib * 8);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28u)) * 0.25f;
        const uint32_t signs = gguf_iq_ksign_byte(g_lut, 512, (a1 >> (7 * ix.l)) & 127u);
        return gguf_iq2_dequant(db, g_lut, gguf_byte_from_u32(a0, ix.l), signs, ix.j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq2Xxs>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq2_xxs

// @section:begin gguf_codec_iq2_xs
struct GgufIq2Xs {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 74;
    // d(f16), qs[32 x u16], scales[8]. g_lut: [0..1023]=iq2xs_grid(512 x u64), [1024..1055]=ksigns_iq2xs(128B).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const uint32_t sc_b = gguf_read_byte_2b(bp + 66, ix.ib);
        const uint32_t sc_n = (ix.l >= 2) ? (sc_b >> 4u) : (sc_b & 0xFu);
        const float db = d * (0.5f + static_cast<float>(sc_n)) * 0.25f;
        const uint32_t q16 = load_u16_2b(bp + 2 + (ix.ib * 4 + ix.l) * 2);
        const uint32_t signs = gguf_iq_ksign_byte(g_lut, 1024, q16 >> 9u);
        return gguf_iq2_dequant(db, g_lut, q16 & 511u, signs, ix.j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq2Xs>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq2_xs

// @section:begin gguf_codec_iq2_s
struct GgufIq2S {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 82;
    // d(f16), qs[64] (idx[0..31] + signs[32..63]), qh[8], scales[8]. g_lut: [0..2047]=iq2s_grid(1024 x u64).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const uint32_t sc_b = gguf_read_byte_2b(bp + 74, ix.ib);
        const uint32_t sc_n = (ix.l >= 2) ? (sc_b >> 4u) : (sc_b & 0xFu);
        const float db = d * (0.5f + static_cast<float>(sc_n)) * 0.25f;
        const uint32_t qh_b = gguf_read_byte_2b(bp + 66, ix.ib);
        const uint32_t q_lo = gguf_read_byte_2b(bp + 2, ix.ib * 4 + ix.l);
        const uint32_t q_idx = q_lo | ((qh_b << (8 - 2 * ix.l)) & 0x300u);
        const uint32_t signs = gguf_read_byte_2b(bp + 34, ix.ib * 4 + ix.l);
        return gguf_iq2_dequant(db, g_lut, q_idx, signs, ix.j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq2S>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq2_s

// @section:begin gguf_codec_iq1_s
struct GgufIq1S {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 50;
    // d(f16), qs[32], qh[8 x u16]. g_lut: [0..2047]=iq1s_grid_gpu(u32 packed 8 int8 trits -> 16-bit nibs or 8 bytes).
    // Uses compact 4-bit-per-trit encoding in g_lut (each u32 holds 8 signed 2-bit codes: 0=-1, 1=0, 2=+1).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const uint32_t qh = load_u16_2b(bp + 34 + ix.ib * 2);
        const float dl = d * static_cast<float>(2u * ((qh >> 12u) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t q_lo = gguf_read_byte_2b(bp + 2, ix.ib * 4 + ix.l);
        const uint32_t g_idx = q_lo | (((qh >> (3 * ix.l)) & 7u) << 8u);
        return gguf_iq1_dequant(dl, delta, g_lut, g_idx, ix.j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq1S>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq1_s

// @section:begin gguf_codec_iq1_m
struct GgufIq1M {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 56;
    // qs[32], qh[16], scales[8] (4 x u16 packing both f16 d and 3-bit sub-block scales).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* g_lut) {
        const uint32_t s0 = load_u16_2b(bp + 48);
        const uint32_t s1 = load_u16_2b(bp + 50);
        const uint32_t s2 = load_u16_2b(bp + 52);
        const uint32_t s3 = load_u16_2b(bp + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u));
        const float d = f16_bits_to_f32(d_bits);
        const GgufIqIdx ix = gguf_iq_idx32(idx);
        const uint32_t sw = load_u16_2b(bp + 48 + (ix.ib >> 1) * 2);
        const int sh_sc = (ix.ib & 1) * 6 + ((ix.l >= 2) ? 3 : 0);
        const float dl = d * static_cast<float>(2u * ((sw >> sh_sc) & 7u) + 1u);
        const uint32_t qh_b = gguf_read_byte_2b(bp + 32, ix.ib * 2 + (ix.l >> 1));
        const uint32_t q_lo = gguf_read_byte_2b(bp, ix.ib * 4 + ix.l);
        const uint32_t g_idx = q_lo | (((qh_b >> ((ix.l & 1) * 4)) & 7u) << 8u);
        const float delta = ((qh_b >> ((ix.l & 1) * 4 + 3)) & 1u) ? -0.125f : 0.125f;
        return gguf_iq1_dequant(dl, delta, g_lut, g_idx, ix.j);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufIq1M>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_iq1_m

// @section:begin gguf_codec_tq1_0
struct GgufTq10 {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 54;
    // qs[48] (5 trits/byte via (k*256+242)/243 -> 240 elems), qh[4] (4 trits/byte -> 16 elems), d(f16).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 52));
        uint32_t b = 0u;
        int n_step = 0;
        if (idx < 160) {
            n_step = idx >> 5;
            b = gguf_read_byte_2b(bp, idx & 31);
        } else if (idx < 240) {
            const int rem = idx - 160;
            n_step = rem >> 4;
            b = gguf_read_byte_2b(bp, 32 + (rem & 15));
        } else {
            const int rem = idx - 240;
            n_step = rem >> 2;
            b = gguf_read_byte_2b(bp, 48 + (rem & 3));
        }
        return gguf_trit_step_dequant(b, n_step, d);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufTq10>(bp, xb, g_lut);
    }
    __device__ __forceinline__ static uint32_t trit_unpack4(uint32_t pk, int n_step) {
        uint32_t lo_v = __byte_perm(pk, 0u, 0x4140u);
        uint32_t hi_v = __byte_perm(pk, 0u, 0x4342u);
        uint32_t t = 0u;
        for (int s = 0; s <= n_step; ++s) {
            t = trit5_step4(lo_v, hi_v);
        }
        return __vsub4(t, 0x01010101u);
    }
    __device__ __forceinline__ static void load_k32_i8(const uint8_t* bp, int k_in, int tg, uint32_t& a_lo, uint32_t& a_hi, float& scale) {
        scale = f16_bits_to_f32(load_u16_2b(bp + 52));
        if (k_in < 160) {
            const int st = k_in >> 5;
            a_lo = trit_unpack4(load_u32_2b(bp + tg * 4), st);
            a_hi = trit_unpack4(load_u32_2b(bp + 16 + tg * 4), st);
        } else if (k_in < 224) {
            const uint32_t pk = load_u32_2b(bp + 32 + tg * 4);
            const int st = (k_in - 160) >> 4;
            a_lo = trit_unpack4(pk, st);
            a_hi = trit_unpack4(pk, st + 1);
        } else {
            a_lo = trit_unpack4(load_u32_2b(bp + 32 + tg * 4), 4);
            a_hi = trit_unpack4(load_u32_2b(bp + 48), tg);
        }
    }
};
// @section:end gguf_codec_tq1_0

// @section:begin gguf_codec_tq2_0
struct GgufTq20 {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 66;
    // qs[64] (2 bits/elem, code - 1 in {-1, 0, +1}), d(f16).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 64));
        const int j = idx >> 7;
        const int r = idx & 127;
        const int l = r >> 5;
        const int m = r & 31;
        const int q = static_cast<int>((gguf_read_byte_2b(bp, j * 32 + m) >> (l * 2)) & 3u) - 1;
        return static_cast<float>(q) * d;
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufTq20>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_tq2_0

// @section:begin gguf_codec_ptq1_0
struct GgufPtq10 {
    static constexpr int kBlockElems = 128;
    static constexpr int kBlockBytes = 28;
    // qs[24] (stages 16, 8 -> 120 trits), qh[2] (8 trits), d(f16).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 26));
        uint32_t b = 0u;
        int n_step = 0;
        if (idx < 80) {
            n_step = idx >> 4;
            b = gguf_read_byte_2b(bp, idx & 15);
        } else if (idx < 120) {
            const int rem = idx - 80;
            n_step = rem >> 3;
            b = gguf_read_byte_2b(bp, 16 + (rem & 7));
        } else {
            const int rem = idx - 120;
            n_step = rem >> 1;
            b = gguf_read_byte_2b(bp, 24 + (rem & 1));
        }
        return gguf_trit_step_dequant(b, n_step, d);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        return gguf_dot_block_generic<GgufPtq10>(bp, xb, g_lut);
    }
};
// @section:end gguf_codec_ptq1_0

// @section:begin gguf_codec_trit5
struct GgufTrit5 {
    static constexpr int kBlockElems = 128;
    static constexpr int kBlockBytes = 28;
    // Register-only 5-trit/byte * 3 + PRMT + unsigned dp4a.u32.s32 + exact int32 isum subtraction!
    // Layout: qs[24] (6 x u32 = 120 trits, byte j holds 5 sequential trits encoded via (k*256+242)/243), qh[2] (8 trits), d(f16).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 26));
        const int b_idx = (idx < 120) ? (idx / 5) : (24 + ((idx - 120) >> 2));
        const int step = (idx < 120) ? (idx % 5) : ((idx - 120) & 3);
        return gguf_trit_step_dequant(gguf_read_byte_2b(bp, b_idx), step, d);
    }
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* g_lut) {
        const float d = f16_bits_to_f32(load_u16_2b(bp + 26));
        if (d == 0.0f) {
            return 0.0f;
        }
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < 6; ++q) {
            const uint32_t pk = load_u32_2b(bp + q * 4);
            uint32_t lo_v = __byte_perm(pk, 0u, 0x4140u);
            uint32_t hi_v = __byte_perm(pk, 0u, 0x4342u);
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const uint32_t tr4 = trit5_step4(lo_v, hi_v);
                const int t0 = static_cast<int>(tr4 & 0xFFu) - 1;
                const int t1 = static_cast<int>((tr4 >> 8u) & 0xFFu) - 1;
                const int t2 = static_cast<int>((tr4 >> 16u) & 0xFFu) - 1;
                const int t3 = static_cast<int>((tr4 >> 24u) & 0xFFu) - 1;
                const int base = q * 20;
                acc = fmaf(static_cast<float>(t0), xb[base + 0 + s], acc);
                acc = fmaf(static_cast<float>(t1), xb[base + 5 + s], acc);
                acc = fmaf(static_cast<float>(t2), xb[base + 10 + s], acc);
                acc = fmaf(static_cast<float>(t3), xb[base + 15 + s], acc);
            }
        }
        uint32_t hv0 = gguf_read_byte_2b(bp, 24);
        uint32_t hv1 = gguf_read_byte_2b(bp, 25);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t w0 = hv0 * 3u;
            const uint32_t w1 = hv1 * 3u;
            hv0 = w0 & 0xFFu;
            hv1 = w1 & 0xFFu;
            acc = fmaf(static_cast<float>(static_cast<int>(w0 >> 8u) - 1), xb[120 + s], acc);
            acc = fmaf(static_cast<float>(static_cast<int>(w1 >> 8u) - 1), xb[124 + s], acc);
        }
        (void)g_lut;
        return acc * d;
    }
};
// @section:end gguf_codec_trit5

// @section:begin gguf_codec_q1_0_g128
struct GgufQ10G128 {
    static constexpr int kBlockElems = 128;
    static constexpr int kBlockBytes = 18;
    // d(f16), qs[16] (1-bit weights {0->-d, 1->+d} expanded via spread1_pm1_s8x4!).
    __device__ __forceinline__ static float load_elem(const uint8_t* bp, int idx, const uint32_t* /*g_lut*/) {
        const float d = f16_bits_to_f32(load_u16_2b(bp));
        const uint32_t bit = (gguf_read_byte_2b(bp + 2, idx >> 3) >> (idx & 7)) & 1u;
        return bit ? d : -d;
    }
    struct DotStep {
        __device__ __forceinline__ static float step(int w, uint32_t pk, const float* x) {
            float sub = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                sub += gguf_dot_u8_f32_4(spread1_pm1_s8x4((pk >> (c * 4)) & 15u), x + w * 32 + c * 4);
            }
            return sub;
        }
    };
    __device__ __forceinline__ static float dot_block(const uint8_t* bp, const float* xb, const uint32_t* /*g_lut*/) {
        return gguf_dot_block_4w<DotStep>(bp, xb);
    }
    __device__ __forceinline__ static void load_k32_i8(const uint8_t* bp, int k_in, int tg, uint32_t& a_lo, uint32_t& a_hi, float& scale) {
        scale = f16_bits_to_f32(load_u16_2b(bp));
        const uint32_t pk = load_u32_2b(bp + 2 + (k_in >> 3));
        a_lo = spread1_pm1_s8x4((pk >> (tg * 4)) & 15u);
        a_hi = spread1_pm1_s8x4((pk >> (16 + tg * 4)) & 15u);
    }
};
// @section:end gguf_codec_q1_0_g128

// @section:begin gguf_gemv_core
template <typename Policy, typename Codec>
__device__ __forceinline__ void gguf_gemv_impl(
    const uint8_t* __restrict__ w_blocks,
    const uint32_t* __restrict__ g_lut,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int n_dim,
    int k_dim
) {
    // 1 warp per output row cooperative over block elements: exact 1.0x coalesced x_f32 & uniform L1 block reads.
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + (tid >> 5);
    if (row >= n_dim) {
        return;
    }
    const int n_blk = k_dim / Codec::kBlockElems;
    const uint8_t* row_p = w_blocks + static_cast<size_t>(row) * static_cast<size_t>(n_blk) * static_cast<size_t>(Codec::kBlockBytes);
    float acc = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const uint8_t* bp = row_p + static_cast<size_t>(b) * static_cast<size_t>(Codec::kBlockBytes);
        const float* xb = x_f32 + static_cast<size_t>(b) * static_cast<size_t>(Codec::kBlockElems);
        for (int i = lane; i < Codec::kBlockElems; i += 32) {
            acc = fmaf(Codec::load_elem(bp, i, g_lut), xb[i], acc);
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        y_out[row] = acc;
    }
}
// @section:end gguf_gemv_core

// @section:begin gguf_imma_x_stage
template <typename Policy>
__device__ __forceinline__ void gguf_stage_x_u4(
    uint4* s_x_stage, const uint4* __restrict__ x_u4,
    int m_base, int k0, int m_dim, int k_u4, int tid
) {
    // 64B/row (4 x uint4) XOR swizzle (shift=1, mask=3): exact 0-BC for cp.async 16B & LDS.32.
    constexpr int kBkU4 = 4;
    constexpr int kRowsPerLd = Policy::kThreads / kBkU4;
    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int k_u4_base = k0 >> 4;
    for (int r = ld_r; r < Policy::kBm; r += kRowsPerLd) {
        const int gr = m_base + r;
        const int c_swz = swizzle_col_u4(r, ld_c, 1, 3);
        const bool valid = (gr < m_dim) && (k_u4_base + ld_c < k_u4);
        const int safe_r = (gr < m_dim) ? gr : max(0, m_dim - 1);
        const int safe_c = (k_u4_base + ld_c < k_u4) ? (k_u4_base + ld_c) : max(0, k_u4 - 1);
        cp_async_cg_l2_16(
            smem_u32_addr(s_x_stage + r * kBkU4 + c_swz),
            x_u4 + static_cast<size_t>(safe_r) * static_cast<size_t>(k_u4) + safe_c,
            valid ? 16 : 0
        );
    }
}

template <typename Policy>
__device__ __forceinline__ void gguf_prefetch_x_u4(
    uint4* s_x_nxt, const uint4* __restrict__ x_u4,
    int m_base, int st, int st_end, int eff_m, int k_u4, int tid
) {
    if (st + 1 < st_end) {
        gguf_stage_x_u4<Policy>(s_x_nxt, x_u4, m_base, (st + 1) * 64, eff_m, k_u4, tid);
        cp_async_commit();
    }
}

__device__ __forceinline__ void gguf_wait_x_u4(int st, int st_end) {
    if (st + 1 < st_end) {
        cp_async_wait_group<0>();
    }
    __syncthreads();
}
// @section:end gguf_imma_x_stage

// @section:begin gguf_imma_x_acc
__device__ __forceinline__ uint32_t gguf_load_x_u32(
    const uint4* s_x_stage, int mr, int c4_raw, int tg
) {
    const int c_swz = swizzle_col_u4(mr, c4_raw, 1, 3);
    return reinterpret_cast<const uint32_t*>(s_x_stage + mr * 4 + c_swz)[tg];
}

template <typename Policy, typename MmaOp, int kNSub, int kG>
__device__ __forceinline__ void gguf_imma_acc_ms(
    float acc[kNSub][kG][4], const uint4* s_x_cur, int ns, int ch,
    int wm, int grp, int tg,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float s0, float s1
) {
    constexpr int kMPerW = Policy::kBm / Policy::kWarpsM;
#pragma unroll
    for (int ms = 0; ms < kG; ++ms) {
        const int mr = wm * kMPerW + ms * 8 + grp;
        const uint32_t b0 = gguf_load_x_u32(s_x_cur, mr, ch * 2, tg);
        const uint32_t b1 = gguf_load_x_u32(s_x_cur, mr, ch * 2 + 1, tg);
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        MmaOp::run(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, tg);
        acc[ns][ms][0] = fmaf(static_cast<float>(c0), s0, acc[ns][ms][0]);
        acc[ns][ms][1] = fmaf(static_cast<float>(c1), s0, acc[ns][ms][1]);
        acc[ns][ms][2] = fmaf(static_cast<float>(c2), s1, acc[ns][ms][2]);
        acc[ns][ms][3] = fmaf(static_cast<float>(c3), s1, acc[ns][ms][3]);
    }
}
// @section:end gguf_imma_x_acc

// @section:begin gguf_imma_emit_epi
template <int kElems, bool kPreload>
struct GgufRunBase {
    static constexpr int kBlockElems = kElems;
    static constexpr bool kPreloadX = kPreload;
};

template <int kBlockElems>
__device__ __forceinline__ uint64_t gguf_split_bounds(
    int k_dim, int split_idx, int n_splits, bool is_splitk
) {
    const int n_k64 = (k_dim + 63) >> 6;
    if (!is_splitk || n_splits <= 1) {
        return static_cast<uint64_t>(n_k64);
    }
    constexpr int kAlign = (kBlockElems > 64) ? (kBlockElems >> 6) : 1;
    const int n_chunks = max(1, (n_k64 + kAlign - 1) / kAlign);
    const int base_ch = n_chunks / n_splits;
    const int rem_ch = n_chunks % n_splits;
    const int ch_start = split_idx * base_ch + min(split_idx, rem_ch);
    const int ch_cnt = base_ch + ((split_idx < rem_ch) ? 1 : 0);
    const int st_begin = ch_start * kAlign;
    const int st_end = (ch_start + ch_cnt >= n_chunks) ? n_k64 : ((ch_start + ch_cnt) * kAlign);
    return (static_cast<uint64_t>(static_cast<uint32_t>(st_begin)) << 32u)
         | static_cast<uint64_t>(static_cast<uint32_t>(st_end));
}

template <int kBlockElems, int kBlockBytes>
__device__ __forceinline__ size_t gguf_row_bytes(int k_dim) {
    return static_cast<size_t>(k_dim / kBlockElems) * static_cast<size_t>(kBlockBytes);
}

template <typename Policy, typename EpiWriter, bool kSplitK, int kNSub, int kG>
__device__ __forceinline__ void gguf_emit_epilogue(
    float* s_epi, const float acc[kNSub][kG][4], const float* __restrict__ sa,
    const void* __restrict__ res_in, const uint16_t* __restrict__ res_scales,
    void* __restrict__ d_c, uint16_t* __restrict__ d_c_scales, float mix_scale,
    int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg,
    int eff_m, int m_dim, int n_dim, int split_idx
) {
    auto eval_val = [&](int ns, int g, int q, int32_t /*xm*/) -> float { return acc[ns][g][q]; };
    if constexpr (kSplitK) {
        EpiWriter::template write<Policy, kNSub>(
            s_epi, eval_val, sa, nullptr, nullptr, nullptr,
            res_in, res_scales, d_c, d_c_scales, mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim, split_idx, m_dim
        );
    } else {
        (void)split_idx; (void)m_dim;
        EpiWriter::template write<Policy, kNSub>(
            s_epi, eval_val, sa, nullptr, nullptr, nullptr,
            res_in, res_scales, d_c, d_c_scales, mix_scale,
            m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, n_dim
        );
    }
}
// @section:end gguf_imma_emit_epi

// @section:begin gguf_imma_w_stager
__host__ __device__ constexpr int gguf_w_stride_u16(int stage_bytes) {
    const int w = (stage_bytes + 3) / 4;
    int s = ((w + 3) / 4) * 4;
    if ((s / 4) % 2 == 0) s += 4;
    return s * 2;
}

template <int kBn, int kThreads, int kStageBytes, int kStride16>
__device__ __forceinline__ void gguf_stage_w_block(
    uint16_t* s_w,
    const uint8_t* __restrict__ w_blocks,
    size_t row_bytes,
    int n_base,
    size_t block_byte_off,
    int n_dim,
    int tid
) {
    // 1 warp per row contiguous u16 load (0 LDG.E.U8, 0-BC on 4*odd u32 stride, 2x wm-warp reuse).
    constexpr int kWarps = kThreads / 32;
    constexpr int kHalfs = kStageBytes / 2;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    for (int r = wid; r < kBn; r += kWarps) {
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(
            w_blocks + static_cast<size_t>(ok ? gn : (n_dim - 1)) * row_bytes + block_byte_off
        );
        for (int c = lane; c < kHalfs; c += 32) {
            s_w[r * kStride16 + c] = ok ? wp[c] : static_cast<uint16_t>(0);
        }
    }
}
// @section:end gguf_imma_w_stager

// @section:begin gguf_mma_s8
struct DirectMmaS8 {
    __device__ __forceinline__ static void run(
        int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int /*tg*/
    ) {
        mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
    }
};
// @section:end gguf_mma_s8

// @section:begin gguf_imma_core
template <typename Policy, typename Codec>
__device__ __forceinline__ void gguf_imma_load_w_ch(
    uint32_t s_wq[Policy::kBn][8], float s_ws[128],
    const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ g_lut,
    size_t row_bytes, int n_base, int n_dim, int k0, int wid, int lane
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int b_idx = k0 / Codec::kBlockElems;
    const int k_in = k0 - b_idx * Codec::kBlockElems;
    for (int r = wid; r < Policy::kBn; r += kWarps) {
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        const uint8_t* bp = w_blocks + static_cast<size_t>(ok ? gn : (n_dim - 1)) * row_bytes
                          + static_cast<size_t>(b_idx) * static_cast<size_t>(Codec::kBlockBytes);
        const float wv = ok ? Codec::load_elem(bp, k_in + lane, g_lut) : 0.0f;
        float mx = fabsf(wv);
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
        const float sc = (mx > 0.0f) ? (mx * __fdividef(1.0f, 127.0f)) : 0.0f;
        const float inv = (mx > 0.0f) ? __fdividef(127.0f, mx) : 0.0f;
        const float w0 = __shfl_sync(0xFFFFFFFFu, wv, lane & ~3);
        const float w1 = __shfl_sync(0xFFFFFFFFu, wv, (lane & ~3) | 1);
        const float w2 = __shfl_sync(0xFFFFFFFFu, wv, (lane & ~3) | 2);
        const float w3 = __shfl_sync(0xFFFFFFFFu, wv, (lane & ~3) | 3);
        if ((lane & 3) == 0) {
            s_wq[r][(lane >> 2) ^ (r & 4)] = quant_f32x4_to_s8x4(w0, w1, w2, w3, inv);
        }
        if (lane == 0) {
            s_ws[r] = sc;
        }
    }
}

template <typename Policy, int kNSub, int kG>
__device__ __forceinline__ void gguf_imma_mma_ch(
    float acc[kNSub][kG][4], const uint4* s_x_cur,
    const uint32_t s_wq[Policy::kBn][8], const float s_ws[128],
    int ch, int wm, int wn, int grp, int tg
) {
    constexpr int kNPerW = Policy::kBn / Policy::kWarpsN;
#pragma unroll
    for (int ns = 0; ns < kNSub; ++ns) {
        const int nr0 = wn * kNPerW + ns * 16 + grp;
        const int nr1 = nr0 + 8;
        const int sw = nr0 & 4;
        const uint32_t a0 = s_wq[nr0][tg ^ sw];
        const uint32_t a2 = s_wq[nr0][(tg + 4) ^ sw];
        const uint32_t a1 = s_wq[nr1][tg ^ sw];
        const uint32_t a3 = s_wq[nr1][(tg + 4) ^ sw];
        gguf_imma_acc_ms<Policy, DirectMmaS8, kNSub, kG>(acc, s_x_cur, ns, ch, wm, grp, tg, a0, a1, a2, a3, s_ws[nr0], s_ws[nr1]);
    }
}

template <typename Codec>
struct GgufRunCore : GgufRunBase<Codec::kBlockElems, true> {
    template <typename Policy, int kBm, int kNSub, int kG>
    __device__ __forceinline__ static void run(
        float (&acc)[kNSub][kG][4], uint4* s_x_base,
        const uint4* __restrict__ x_u4, const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ g_lut,
        int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int tid,
        int eff_m, int n_dim, int k_dim, int st_begin, int st_end
    ) {
        using G = SwapAbTileGeom<Policy>;
        static_assert(G::kBn <= 128, "s_ws capacity");
        __shared__ uint32_t s_wq[G::kBn][8];
        __shared__ float s_ws[128];
        const size_t row_bytes = gguf_row_bytes<Codec::kBlockElems, Codec::kBlockBytes>(k_dim);
        for (int st = st_begin; st < st_end; ++st) {
            const int cur = st & 1, nxt = cur ^ 1;
            gguf_imma_load_w_ch<Policy, Codec>(s_wq, s_ws, w_blocks, g_lut, row_bytes, n_base, n_dim, st * 64, wid, lane);
            __syncthreads();
            gguf_imma_mma_ch<Policy, kNSub, kG>(acc, s_x_base + cur * (kBm * 4), s_wq, s_ws, 0, wm, wn, grp, tg);
            __syncthreads();
            gguf_imma_load_w_ch<Policy, Codec>(s_wq, s_ws, w_blocks, g_lut, row_bytes, n_base, n_dim, st * 64 + 32, wid, lane);
            __syncthreads();
            gguf_prefetch_x_u4<Policy>(s_x_base + nxt * (kBm * 4), x_u4, m_base, st, st_end, eff_m, k_dim >> 4, tid);
            gguf_imma_mma_ch<Policy, kNSub, kG>(acc, s_x_base + cur * (kBm * 4), s_wq, s_ws, 1, wm, wn, grp, tg);
            gguf_wait_x_u4(st, st_end);
        }
    }
};
// @section:end gguf_imma_core

// @section:begin gguf_imma_direct_core
template <typename Policy, typename Codec, typename MmaOp, int kBm, int kNSub, int kG>
__device__ __forceinline__ void gguf_direct_step_ch(
    float (&acc)[kNSub][kG][4], const uint4* s_x_cur, const uint16_t* s_w_base,
    int k_stride16, int st, int k_dim, int wm, int wn, int grp, int tg
) {
    using G = SwapAbTileGeom<Policy>;
    constexpr int kBlocksPerSt = (Codec::kBlockElems < 64) ? (64 / Codec::kBlockElems) : 1;
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        const int k0 = st * 64 + ch * 32;
        if (k0 < k_dim) {
            const int b_idx = k0 / Codec::kBlockElems, k_in = k0 - b_idx * Codec::kBlockElems;
            const int b_off = ((kBlocksPerSt > 1) ? (b_idx % kBlocksPerSt) : 0) * (Codec::kBlockBytes / 2);
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) {
                const int nr0 = wn * G::kNPerW + ns * 16 + grp;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float s0 = 0.0f, s1 = 0.0f;
                Codec::load_k32_i8(reinterpret_cast<const uint8_t*>(s_w_base + nr0 * k_stride16 + b_off), k_in, tg, a0, a2, s0);
                Codec::load_k32_i8(reinterpret_cast<const uint8_t*>(s_w_base + (nr0 + 8) * k_stride16 + b_off), k_in, tg, a1, a3, s1);
                gguf_imma_acc_ms<Policy, MmaOp, kNSub, kG>(acc, s_x_cur, ns, ch, wm, grp, tg, a0, a1, a2, a3, s0, s1);
            }
        }
    }
}

template <typename Codec, typename MmaOp>
struct GgufRunDirect : GgufRunBase<Codec::kBlockElems, true> {
    template <typename Policy, int kBm, int kNSub, int kG>
    __device__ __forceinline__ static void run(
        float (&acc)[kNSub][kG][4], uint4* s_x_base,
        const uint4* __restrict__ x_u4, const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ /*g_lut*/,
        int m_base, int n_base, int wm, int wn, int /*wid*/, int /*lane*/, int grp, int tg, int tid,
        int eff_m, int n_dim, int k_dim, int st_begin, int st_end
    ) {
        constexpr int kBn = Policy::kBn;
        constexpr int kBlocksPerSt = (Codec::kBlockElems < 64) ? (64 / Codec::kBlockElems) : 1;
        constexpr int kStageBytes = Codec::kBlockBytes * kBlocksPerSt;
        constexpr int kStride16 = gguf_w_stride_u16(kStageBytes);
        __shared__ uint16_t s_w[kBn * kStride16];
        const size_t row_bytes = gguf_row_bytes<Codec::kBlockElems, Codec::kBlockBytes>(k_dim);
        constexpr int kStPerBlk = (Codec::kBlockElems > 64) ? (Codec::kBlockElems / 64) : 1;
        for (int st = st_begin; st < st_end; ++st) {
            const int cur = st & 1, nxt = cur ^ 1;
            if (kStPerBlk == 1 || ((st & (kStPerBlk - 1)) == 0)) {
                gguf_stage_w_block<kBn, Policy::kThreads, kStageBytes, kStride16>(
                    s_w, w_blocks, row_bytes, n_base, static_cast<size_t>((st * 64) / Codec::kBlockElems) * static_cast<size_t>(Codec::kBlockBytes), n_dim, tid
                );
                __syncthreads();
            }
            gguf_prefetch_x_u4<Policy>(s_x_base + nxt * (kBm * 4), x_u4, m_base, st, st_end, eff_m, k_dim >> 4, tid);
            gguf_direct_step_ch<Policy, Codec, MmaOp, kBm, kNSub, kG>(acc, s_x_base + cur * (kBm * 4), s_w, kStride16, st, k_dim, wm, wn, grp, tg);
            gguf_wait_x_u4(st, st_end);
        }
    }
};
// @section:end gguf_imma_direct_core

// @section:begin gguf_imma_tq2_0_core
struct GgufRunTq20 : GgufRunBase<256, true> {
    template <typename Policy, int kBm, int kNSub, int kG>
    __device__ __forceinline__ static void run(
        float (&acc)[kNSub][kG][4], uint4* s_x_base,
        const uint4* __restrict__ x_u4, const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ /*g_lut*/,
        int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int tid,
        int eff_m, int n_dim, int k_dim, int st_begin, int st_end
    ) {
        using G = SwapAbTileGeom<Policy>;
        static_assert(G::kBn <= 128, "s_wd capacity");
        __shared__ uint32_t s_wq[2][G::kBn][8];
        __shared__ float s_wd[128];
        const size_t row_bytes = gguf_row_bytes<256, 66>(k_dim);
        const int lo_src = ((grp & 3) << 3) | tg, hi_src = ((grp & 3) << 3) | (tg + 4);
        const int s_row = lane >> 3, s_col = lane & 7;
        constexpr int kWarps = Policy::kThreads / 32;
        for (int st = st_begin; st < st_end; ++st) {
            const int cur = st & 1, nxt = cur ^ 1, sub64 = st & 3;
            if (sub64 == 0) {
                const size_t b_off = static_cast<size_t>(st >> 2) * 66u;
                for (int r = wid; r < G::kBn; r += kWarps) {
                    const int gn = n_base + r;
                    const bool ok = (gn < n_dim);
                    const uint16_t* wp = reinterpret_cast<const uint16_t*>(
                        w_blocks + static_cast<size_t>(ok ? gn : (n_dim - 1)) * row_bytes + b_off
                    );
                    if (lane < 8) {
                        s_wq[0][r][lane] = ok ? (static_cast<uint32_t>(wp[lane * 2]) | (static_cast<uint32_t>(wp[lane * 2 + 1]) << 16u)) : 0u;
                    } else if (lane < 16) {
                        const int c = lane - 8;
                        s_wq[1][r][c] = ok ? (static_cast<uint32_t>(wp[16 + c * 2]) | (static_cast<uint32_t>(wp[16 + c * 2 + 1]) << 16u)) : 0u;
                    } else if (lane == 16) {
                        s_wd[r] = ok ? f16_bits_to_f32(wp[32]) : 0.0f;
                    }
                }
                __syncthreads();
            }
            gguf_prefetch_x_u4<Policy>(s_x_base + nxt * (kBm * 4), x_u4, m_base, st, st_end, eff_m, k_dim >> 4, tid);
            const int j = sub64 >> 1, l_base = (sub64 & 1) * 2;
#pragma unroll
            for (int ns = 0; ns < kNSub; ++ns) {
                const int nb_l = wn * G::kNPerW + ns * 16;
                const float s0 = s_wd[nb_l + grp], s1 = s_wd[nb_l + 8 + grp];
                const uint32_t u0a = s_wq[j][nb_l + s_row][s_col], u0b = s_wq[j][nb_l + 4 + s_row][s_col];
                const uint32_t u1a = s_wq[j][nb_l + 8 + s_row][s_col], u1b = s_wq[j][nb_l + 12 + s_row][s_col];
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const uint32_t sh = static_cast<uint32_t>((l_base + ch) * 2);
                    const uint32_t q0a = __vsub4((u0a >> sh) & 0x03030303u, 0x01010101u);
                    const uint32_t q0b = __vsub4((u0b >> sh) & 0x03030303u, 0x01010101u);
                    const uint32_t q1a = __vsub4((u1a >> sh) & 0x03030303u, 0x01010101u);
                    const uint32_t q1b = __vsub4((u1b >> sh) & 0x03030303u, 0x01010101u);
                    const uint32_t q0a_lo = __shfl_sync(0xFFFFFFFFu, q0a, lo_src), q0b_lo = __shfl_sync(0xFFFFFFFFu, q0b, lo_src);
                    const uint32_t q0a_hi = __shfl_sync(0xFFFFFFFFu, q0a, hi_src), q0b_hi = __shfl_sync(0xFFFFFFFFu, q0b, hi_src);
                    const uint32_t q1a_lo = __shfl_sync(0xFFFFFFFFu, q1a, lo_src), q1b_lo = __shfl_sync(0xFFFFFFFFu, q1b, lo_src);
                    const uint32_t q1a_hi = __shfl_sync(0xFFFFFFFFu, q1a, hi_src), q1b_hi = __shfl_sync(0xFFFFFFFFu, q1b, hi_src);
                    const uint32_t a0 = (grp < 4) ? q0a_lo : q0b_lo, a2 = (grp < 4) ? q0a_hi : q0b_hi;
                    const uint32_t a1 = (grp < 4) ? q1a_lo : q1b_lo, a3 = (grp < 4) ? q1a_hi : q1b_hi;
                    gguf_imma_acc_ms<Policy, DirectMmaS8, kNSub, kG>(acc, s_x_base + cur * (kBm * 4), ns, ch, wm, grp, tg, a0, a1, a2, a3, s0, s1);
                }
            }
            gguf_wait_x_u4(st, st_end);
        }
    }
};
// @section:end gguf_imma_tq2_0_core

// @section:begin gguf_imma_q4_k_core
__device__ __forceinline__ int gguf_q4k_swz(int r, int c) {
    return c ^ (((r & 3) << 3) | (r & 4));
}

template <int kBn, int kThreads>
__device__ __forceinline__ void gguf_stage_q4k_block(
    uint32_t s_hdr[kBn][4], uint32_t s_qs[kBn][32],
    const uint8_t* __restrict__ w_blocks, size_t row_bytes,
    int n_base, int b_idx, int n_dim, int tid
) {
    // 5 x 32B (8 x u32) coalesced loads per 144B block_q4_k -> 1.0x..1.5x sectors, 0-BC XOR-swizzled SMEM.
    constexpr int kRowsPerLd = kThreads / 8;
    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;
    const size_t b_off = static_cast<size_t>(b_idx) * 144u;
    for (int r = ld_r; r < kBn; r += kRowsPerLd) {
        const int gn = n_base + r;
        const bool ok = (gn < n_dim);
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(
            w_blocks + static_cast<size_t>(ok ? gn : (n_dim - 1)) * row_bytes + b_off
        );
        const int qsw = ((r & 3) << 3) | (r & 4);
        const uint32_t v0 = ok ? bp[ld_c] : 0u;
        if (ld_c < 4) {
            s_hdr[r][ld_c] = v0;
        } else {
            s_qs[r][(ld_c - 4) ^ qsw] = v0;
        }
        s_qs[r][(4 + ld_c) ^ qsw] = ok ? bp[8 + ld_c] : 0u;
        s_qs[r][(12 + ld_c) ^ qsw] = ok ? bp[16 + ld_c] : 0u;
        s_qs[r][(20 + ld_c) ^ qsw] = ok ? bp[24 + ld_c] : 0u;
        const uint32_t v4 = ok ? bp[28 + ld_c] : 0u;
        if (ld_c >= 4) {
            s_qs[r][(24 + ld_c) ^ qsw] = v4;
        }
    }
}

__device__ __forceinline__ void gguf_q4k_scale_min_smem(
    const uint32_t hdr[4], int j, float& dl_out, float& ml_out
) {
    const float d = f16_bits_to_f32(static_cast<uint16_t>(hdr[0] & 0xFFFFu));
    const float dm = f16_bits_to_f32(static_cast<uint16_t>(hdr[0] >> 16u));
    const uint32_t w0 = hdr[1], w1 = hdr[2], w2 = hdr[3];
    uint32_t sc = 0u, mn = 0u;
    if (j < 4) {
        sc = (w0 >> (j * 8)) & 63u;
        mn = (w1 >> (j * 8)) & 63u;
    } else {
        const int s = (j - 4) * 8;
        sc = ((w2 >> s) & 0xFu) | (((w0 >> (s + 6)) & 3u) << 4u);
        mn = ((w2 >> (s + 4)) & 0xFu) | (((w1 >> (s + 6)) & 3u) << 4u);
    }
    dl_out = d * static_cast<float>(sc);
    ml_out = dm * static_cast<float>(mn);
}

__device__ __forceinline__ void gguf_q4k_quant_pair(
    const uint32_t s_hdr[4], uint32_t pk_lo, uint32_t pk_hi, int j, int ch,
    uint32_t& a_lo, uint32_t& a_hi, float& sc_out
) {
    float dl = 0.0f, ml = 0.0f;
    gguf_q4k_scale_min_smem(s_hdr, j, dl, ml);
    const uint32_t sh = ch ? 4u : 0u;
    const uint32_t qlo = (pk_lo >> sh) & 0x0F0F0F0Fu;
    const uint32_t qhi = (pk_hi >> sh) & 0x0F0F0F0Fu;
    float wl[4], wh[4];
    uint32_t mx_u = 0u;
    const auto abs_max_u = [](uint32_t acc, float v) {
        const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
        return (ab > acc) ? ab : acc;
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wl[i] = fmaf(dl, static_cast<float>((qlo >> (i * 8)) & 0xFu), -ml);
        wh[i] = fmaf(dl, static_cast<float>((qhi >> (i * 8)) & 0xFu), -ml);
        mx_u = abs_max_u(mx_u, wl[i]);
        mx_u = abs_max_u(mx_u, wh[i]);
    }
    mx_u = max(mx_u, __shfl_xor_sync(0xFFFFFFFFu, mx_u, 1));
    mx_u = max(mx_u, __shfl_xor_sync(0xFFFFFFFFu, mx_u, 2));
    const float mx = __uint_as_float(mx_u);
    sc_out = (mx_u > 0x7F800000u) ? mx : ((mx > 0.0f) ? (mx * __fdividef(1.0f, 127.0f)) : 0.0f);
    const float inv = (mx > 0.0f) ? __fdividef(127.0f, mx) : 0.0f;
    a_lo = quant_f32x4_to_s8x4(wl[0], wl[1], wl[2], wl[3], inv);
    a_hi = quant_f32x4_to_s8x4(wh[0], wh[1], wh[2], wh[3], inv);
}

template <typename Policy, int kNSub, int kG>
__device__ __forceinline__ void gguf_q4k_step_sub(
    float (&acc)[kNSub][kG][4], const uint4* s_x_cur,
    const uint32_t s_hdr[Policy::kBn][4], const uint32_t s_qs[Policy::kBn][32],
    int sub, int wm, int wn, int grp, int tg
) {
    constexpr int kNPerW = Policy::kBn / Policy::kWarpsN;
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        const int j = sub * 2 + ch, c_lo = sub * 8 + tg;
#pragma unroll
        for (int ns = 0; ns < kNSub; ++ns) {
            const int r0 = wn * kNPerW + ns * 16 + grp;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float s0 = 0.0f, s1 = 0.0f;
            gguf_q4k_quant_pair(s_hdr[r0], s_qs[r0][gguf_q4k_swz(r0, c_lo)], s_qs[r0][gguf_q4k_swz(r0, c_lo + 4)], j, ch, a0, a2, s0);
            gguf_q4k_quant_pair(s_hdr[r0 + 8], s_qs[r0 + 8][gguf_q4k_swz(r0 + 8, c_lo)], s_qs[r0 + 8][gguf_q4k_swz(r0 + 8, c_lo + 4)], j, ch, a1, a3, s1);
            gguf_imma_acc_ms<Policy, DirectMmaS8, kNSub, kG>(acc, s_x_cur, ns, ch, wm, grp, tg, a0, a1, a2, a3, s0, s1);
        }
    }
}

struct GgufRunQ4k : GgufRunBase<256, true> {
    template <typename Policy, int kBm, int kNSub, int kG>
    __device__ __forceinline__ static void run(
        float (&acc)[kNSub][kG][4], uint4* s_x_base,
        const uint4* __restrict__ x_u4, const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ /*g_lut*/,
        int m_base, int n_base, int wm, int wn, int /*wid*/, int /*lane*/, int grp, int tg, int tid,
        int eff_m, int n_dim, int k_dim, int st_begin, int st_end
    ) {
        __shared__ uint32_t s_hdr[Policy::kBn][4];
        __shared__ uint32_t s_qs[Policy::kBn][32];
        const size_t row_bytes = gguf_row_bytes<256, 144>(k_dim);
        for (int st = st_begin; st < st_end; ++st) {
            const int cur = st & 1, nxt = cur ^ 1, sub = st & 3;
            if (sub == 0) { gguf_stage_q4k_block<Policy::kBn, Policy::kThreads>(s_hdr, s_qs, w_blocks, row_bytes, n_base, st >> 2, n_dim, tid); __syncthreads(); }
            gguf_prefetch_x_u4<Policy>(s_x_base + nxt * (kBm * 4), x_u4, m_base, st, st_end, eff_m, k_dim >> 4, tid);
            gguf_q4k_step_sub<Policy, kNSub, kG>(acc, s_x_base + cur * (kBm * 4), s_hdr, s_qs, sub, wm, wn, grp, tg);
            gguf_wait_x_u4(st, st_end);
        }
    }
};
// @section:end gguf_imma_q4_k_core

// @section:begin gguf_imma_q3_k_core
__device__ __forceinline__ uint32_t gguf_q3k_pack_swar(uint32_t q_w, uint32_t h_w, int j, int m_shift, int sc) {
    const uint32_t u = ((q_w >> (j * 2)) & 0x03030303u) | (((h_w >> m_shift) & 0x01010101u) << 2u);
    const uint32_t a_abs = static_cast<uint32_t>(sc < 0 ? -sc : sc);
    const uint32_t b_base = static_cast<uint32_t>(124 - 4 * sc) * 0x01010101u;
    return (sc >= 0) ? (b_base + u * a_abs) : (b_base - u * a_abs);
}

struct GgufRunQ3k : GgufRunBase<256, false> {
    template <typename Policy, int kBm, int kNSub, int kG>
    __device__ __forceinline__ static void run(
        float (&acc)[kNSub][kG][4], uint4* s_x_base,
        const uint4* __restrict__ x_u4, const uint8_t* __restrict__ w_blocks, const uint32_t* __restrict__ /*g_lut*/,
        int m_base, int n_base, int wm, int wn, int wid, int lane, int grp, int tg, int tid,
        int eff_m, int n_dim, int k_dim, int st_begin, int st_end
    ) {
        using G = SwapAbTileGeom<Policy>;
        constexpr int kWWords = 28, kRowsPerW = G::kBn / 8;
        __shared__ uint32_t s_w[2][G::kBn][kWWords];
        __shared__ int32_t s_xsum[2][8][G::kMPerW];
        const size_t row_bytes = gguf_row_bytes<256, 110>(k_dim);
        const size_t total_w_bytes = static_cast<size_t>(n_dim) * row_bytes;
        const int blk_begin = st_begin >> 2, blk_end = st_end >> 2, k_u4 = k_dim >> 4;

        auto stage_w_batched = [&](int slot, int b_idx) {
            constexpr int kB = (G::kBn > 64 && kRowsPerW >= 2) ? 2 : 1;
            constexpr int kBaseUnroll = (G::kBn > 64) ? 2 : 1;
#pragma unroll kBaseUnroll
            for (int base = 0; base < kRowsPerW; base += kB) {
                uint32_t w0[kB], sh[kB];
                bool ok[kB];
#pragma unroll
                for (int i = 0; i < kB; ++i) {
                    const int r = wid + (base + i) * 8;
                    const int gn = n_base + r;
                    ok[i] = (gn < n_dim);
                    const size_t row_off = static_cast<size_t>(ok[i] ? gn : 0) * row_bytes + static_cast<size_t>(b_idx) * 110u;
                    sh[i] = static_cast<uint32_t>(row_off & 3u) * 8u;
                    const size_t base4 = (row_off & ~size_t(3)) + static_cast<size_t>(lane) * 4u;
                    w0[i] = (ok[i] && lane < 29 && base4 + 4u <= total_w_bytes)
                        ? *reinterpret_cast<const uint32_t*>(w_blocks + base4)
                        : 0u;
                }
#pragma unroll
                for (int i = 0; i < kB; ++i) {
                    const int r = wid + (base + i) * 8;
                    const uint32_t w1 = __shfl_down_sync(0xFFFFFFFFu, w0[i], 1);
                    if (lane < kWWords) {
                        s_w[slot][r][lane] = ok[i] ? ((sh[i] == 0u) ? w0[i] : __funnelshift_r(w0[i], w1, sh[i])) : 0u;
                    }
                }
            }
        };

        const int mat = lane >> 3, lr = lane & 7;
        const int xr_ld = wm * G::kMPerW + ((mat >> 1) << 3) + lr;
        const uint32_t sx_ld0 = smem_u32_addr(s_x_base + xr_ld * 4 + swizzle_col_u4(xr_ld, mat & 1, 1, 3));
        if (st_begin < st_end) {
            gguf_stage_x_u4<Policy>(s_x_base + (st_begin & 1) * (kBm * 4), x_u4, m_base, st_begin * 64, eff_m, k_u4, tid);
            stage_w_batched(blk_begin & 1, blk_begin);
            cp_async_commit();
            cp_async_wait_group<0>();
            __syncthreads();
        }

        for (int blk = blk_begin; blk < blk_end; ++blk) {
            const int w_cur = blk & 1, w_nxt = w_cur ^ 1;
            int32_t ic[kNSub][kG][4];
            zero_acc_3d(ic);

            constexpr int kSubUnroll = (G::kBn > 64) ? 4 : 1;
            constexpr int kChUnroll = (G::kBn > 64) ? 2 : 1;
#pragma unroll kSubUnroll
            for (int sub = 0; sub < 4; ++sub) {
                const int st = blk * 4 + sub, cur = st & 1, nxt = cur ^ 1;
                gguf_prefetch_x_u4<Policy>(s_x_base + nxt * (kBm * 4), x_u4, m_base, st, st_end, eff_m, k_u4, tid);
                if (sub == 0 && blk + 1 < blk_end) stage_w_batched(w_nxt, blk + 1);
                const uint32_t sx_cur = sx_ld0 + static_cast<uint32_t>(cur * G::kBm * 64);
                const int n_half = sub >> 1, j_base = (sub & 1) * 2, sw_idx = n_half * 2 + (sub & 1);

#pragma unroll kChUnroll
                for (int ch = 0; ch < 2; ++ch) {
                    const int j = j_base + ch, m_sh = n_half * 4 + j;
                    uint32_t b0[4], b1[4];
                    ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], sx_cur ^ static_cast<uint32_t>(ch * 32));
                    uint32_t a_f[G::kNSub][4];
#pragma unroll
                    for (int ns = 0; ns < G::kNSub; ++ns) {
                        const int nr0 = wn * G::kNPerW + ns * 16 + grp, nr1 = nr0 + 8;
                        const uint32_t sw0 = gguf_q3k_unpack_sw(s_w[w_cur][nr0][24], s_w[w_cur][nr0][25], s_w[w_cur][nr0][26], sw_idx);
                        const uint32_t sw1 = gguf_q3k_unpack_sw(s_w[w_cur][nr1][24], s_w[w_cur][nr1][25], s_w[w_cur][nr1][26], sw_idx);
                        const int sc0_lo = static_cast<int>((sw0 >> (ch * 16)) & 0xFFu) - 32;
                        const int sc0_hi = static_cast<int>((sw0 >> (ch * 16 + 8)) & 0xFFu) - 32;
                        const int sc1_lo = static_cast<int>((sw1 >> (ch * 16)) & 0xFFu) - 32;
                        const int sc1_hi = static_cast<int>((sw1 >> (ch * 16 + 8)) & 0xFFu) - 32;
                        const int q_off = 8 + n_half * 8 + tg;
                        a_f[ns][0] = gguf_q3k_pack_swar(s_w[w_cur][nr0][q_off], s_w[w_cur][nr0][tg], j, m_sh, sc0_lo);
                        a_f[ns][2] = gguf_q3k_pack_swar(s_w[w_cur][nr0][q_off + 4], s_w[w_cur][nr0][tg + 4], j, m_sh, sc0_hi);
                        a_f[ns][1] = gguf_q3k_pack_swar(s_w[w_cur][nr1][q_off], s_w[w_cur][nr1][tg], j, m_sh, sc1_lo);
                        a_f[ns][3] = gguf_q3k_pack_swar(s_w[w_cur][nr1][q_off + 4], s_w[w_cur][nr1][tg + 4], j, m_sh, sc1_hi);
                    }
#pragma unroll
                    for (int mp = 0; mp < G::kMp; ++mp) {
                        ldmatrix_x4_next(b0, b1, mp, G::kMp, sx_cur, static_cast<uint32_t>(16 * 64), static_cast<uint32_t>(ch * 32));
                        uint32_t* bc = (mp & 1) ? b1 : b0;
#pragma unroll
                        for (int hf = 0; hf < 2; ++hf) {
                            int32_t xsl = dp4a_s8(0x01010101, static_cast<int32_t>(bc[hf * 2]), dp4a_s8(0x01010101, static_cast<int32_t>(bc[hf * 2 + 1]), 0));
                            xsl += __shfl_xor_sync(0xFFFFFFFFu, xsl, 1);
                            xsl += __shfl_xor_sync(0xFFFFFFFFu, xsl, 2);
                            if (tg == 0) {
                                const int xi = mp * 16 + hf * 8 + grp;
                                if (sub == 0 && ch == 0) s_xsum[w_cur][wid][xi] = xsl;
                                else s_xsum[w_cur][wid][xi] += xsl;
                            }
                        }
#pragma unroll
                        for (int ns = 0; ns < G::kNSub; ++ns) {
                            mma_u8s8_m16n8k32(
                                ic[ns][mp * 2][0], ic[ns][mp * 2][1], ic[ns][mp * 2][2], ic[ns][mp * 2][3],
                                a_f[ns][0], a_f[ns][1], a_f[ns][2], a_f[ns][3], bc[0], bc[1],
                                ic[ns][mp * 2][0], ic[ns][mp * 2][1], ic[ns][mp * 2][2], ic[ns][mp * 2][3]
                            );
                            mma_u8s8_m16n8k32(
                                ic[ns][mp * 2 + 1][0], ic[ns][mp * 2 + 1][1], ic[ns][mp * 2 + 1][2], ic[ns][mp * 2 + 1][3],
                                a_f[ns][0], a_f[ns][1], a_f[ns][2], a_f[ns][3], bc[2], bc[3],
                                ic[ns][mp * 2 + 1][0], ic[ns][mp * 2 + 1][1], ic[ns][mp * 2 + 1][2], ic[ns][mp * 2 + 1][3]
                            );
                        }
                    }
                }
                gguf_wait_x_u4(st, st_end);
            }
            __syncwarp();
#pragma unroll
            for (int ns = 0; ns < G::kNSub; ++ns) {
                const int nr0 = wn * G::kNPerW + ns * 16 + grp;
                const float s0 = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(s_w[w_cur][nr0]) + 108));
                const float s1 = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(s_w[w_cur][nr0 + 8]) + 108));
#pragma unroll
                for (int g = 0; g < G::kG; ++g) {
                    const int32_t b0 = 124 * s_xsum[w_cur][wid][g * 8 + tg * 2];
                    const int32_t b1 = 124 * s_xsum[w_cur][wid][g * 8 + tg * 2 + 1];
                    acc[ns][g][0] = fmaf(static_cast<float>(ic[ns][g][0] - b0), s0, acc[ns][g][0]);
                    acc[ns][g][1] = fmaf(static_cast<float>(ic[ns][g][1] - b1), s0, acc[ns][g][1]);
                    acc[ns][g][2] = fmaf(static_cast<float>(ic[ns][g][2] - b0), s1, acc[ns][g][2]);
                    acc[ns][g][3] = fmaf(static_cast<float>(ic[ns][g][3] - b1), s1, acc[ns][g][3]);
                }
            }
        }
    }
};
// @section:end gguf_imma_q3_k_core

// @section:begin gguf_imma_exec
template <typename Policy, typename Runner, typename EpiWriter, bool kSplitK = false>
__device__ __forceinline__ void gguf_imma_exec(
    const int8_t* __restrict__ x_i8,
    const uint8_t* __restrict__ w_blocks,
    const uint32_t* __restrict__ g_lut,
    const float* __restrict__ scale_a,
    const void* __restrict__ res_in,
    const uint16_t* __restrict__ res_scales,
    void* __restrict__ d_c,
    uint16_t* __restrict__ d_c_scales,
    float mix_scale,
    int m_dim,
    int n_dim,
    int k_dim,
    int n_splits,
    const int* __restrict__ d_m_ptr
) {
    // Shared direct-arg GGUF SwapAB driver (all dims/ptrs direct for CTA-uniform formal verification).
    using G = SwapAbTileGeom<Policy>;
    constexpr int kEpiFloats = EpiWriter::kSmemFloats;
    const int eff_m = d_m_ptr ? min(m_dim, *d_m_ptr) : m_dim;
    const int split_idx = kSplitK ? static_cast<int>(blockIdx.z) : 0;
    const int m_base = static_cast<int>(blockIdx.y) * G::kBm, n_base = static_cast<int>(blockIdx.x) * G::kBn;
    const uint64_t sb = gguf_split_bounds<Runner::kBlockElems>(k_dim, split_idx, n_splits, kSplitK);
    const int st_begin = static_cast<int>(sb >> 32u), st_end = static_cast<int>(sb & 0xFFFFFFFFu);
    if (st_begin >= st_end) {
        if constexpr (kSplitK) EpiWriter::template zero_empty_split<Policy>(d_c, d_c_scales, m_base, n_base, m_dim, n_dim, eff_m, split_idx);
        return;
    }

    __shared__ uint4 s_x[2][G::kBm * 4];
    // OZAKI_FP32_BOUNDARY(reason=ozaki_accum, proof=0-BC XOR-swizzled 16x128 FP32 epilogue tile for fused warp FWHT-128 / UE8M7 epilogue; 8192 B when active, 4 B unused)
    __shared__ float s_epi[kEpiFloats > 0 ? kEpiFloats : 1];

    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int wm = wid / Policy::kWarpsN, wn = wid % Policy::kWarpsN, grp = lane >> 2, tg = lane & 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_i8);

    float acc[G::kNSub][G::kG][4];
    zero_acc_3d(acc);
    if constexpr (Runner::kPreloadX) {
        gguf_stage_x_u4<Policy>(s_x[st_begin & 1], x_u4, m_base, st_begin * 64, eff_m, k_dim >> 4, tid);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();
    }
    Runner::template run<Policy, G::kBm, G::kNSub, G::kG>(acc, &s_x[0][0], x_u4, w_blocks, g_lut, m_base, n_base, wm, wn, wid, lane, grp, tg, tid, eff_m, n_dim, k_dim, st_begin, st_end);
    gguf_emit_epilogue<Policy, EpiWriter, kSplitK, G::kNSub, G::kG>(
        s_epi, acc, scale_a, res_in, res_scales, d_c, d_c_scales, mix_scale,
        m_base, n_base, wm, wn, wid, lane, grp, tg, eff_m, m_dim, n_dim, split_idx
    );
}
// @section:end gguf_imma_exec

}  // namespace gpu_triage_cg
