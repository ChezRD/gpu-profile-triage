#pragma once
// Canonical Policy parameterized Quantized GQA Decode Attention skeleton (M = 1, 0 FP16 KV).
// Supports the complete Pure-INT KV bit-width, lo-trim, packing, scale, exp, and I/O matrix:
//   - Codecs: q8_kv, k5v5_kv, k5v4_kv (drops v_lo1), k4v4_kv, k5v5_peel_hi4 (0-repack trim),
//             k4v3_kv, k4v2_kv, k3v3_kv, and bmma_1b_screen (1-bit BMMA.168256.XOR.POPC / SWAR __popc)
//   - Packing: planar | paged_4k (4 KiB-aligned single-DMA slot layout with static_assert alignment proof)
//   - Scales:  ue8m7 (0 FP16 6.1e-5 subnormal cliff) | f16 | e8m0
//   - Exp:     hw_ex2 (__expf) | cody_waite (0 MUFU.EX2 degree-5 Horner FFMA)
//   - I/O:     fp32 | i8_ue8m7 (direct char4 Q + Pure-INT int8x4+UE8M7 output; 0 float* global buffers!)

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin attn_kv_struct
struct AttnPlaneView {
    const uint32_t* p0;
    const uint32_t* p1;
    const void* scales;
    size_t scale_idx;
};

struct AttnDecodeKv {
    const int32_t* __restrict__ q_q;
    const void* __restrict__ q_scales;
    const void* __restrict__ k_data;
    const void* __restrict__ k_lo;
    const void* __restrict__ k_scales;
    const void* __restrict__ v_data;
    const void* __restrict__ v_lo;
    const void* __restrict__ v_scales;
    const int32_t* __restrict__ block_tables;
};

template <int kHeadDim, typename KBits, typename VBits>
struct AttnKvWidths {
    static constexpr int kWph = kHeadDim / 4;
    static constexpr int kK0W = kWph / KBits::kP0Div;
    static constexpr int kK1W = (KBits::kP1Div > 0) ? (kWph / KBits::kP1Div) : 0;
    static constexpr int kV0W = kWph / VBits::kP0Div;
    static constexpr int kV1W = (VBits::kP1Div > 0) ? (kWph / VBits::kP1Div) : 0;
};

template <int kPageTokens, int kK0W, int kK1W, int kV0W, int kV1W, int kScaleBytes>
struct KvPaged4kGeom {
    static constexpr int kScaleU32 = (kPageTokens * kScaleBytes + 3) / 4;
    static constexpr int kOffK0 = 0;
    static constexpr int kOffK1 = kOffK0 + kPageTokens * kK0W;
    static constexpr int kOffV0 = kOffK1 + kPageTokens * kK1W;
    static constexpr int kOffV1 = kOffV0 + kPageTokens * kV0W;
    static constexpr int kOffKs = kOffV1 + kPageTokens * kV1W;
    static constexpr int kOffVs = kOffKs + kScaleU32;
    static constexpr int kUsedBytes = (kOffVs + kScaleU32) * 4;
    static constexpr int kPageBytes = ((kUsedBytes + 4095) / 4096) * 4096;
    static constexpr int kPageU32 = kPageBytes / 4;
};
// @section:end attn_kv_struct

// @section:begin attn_kv_geom_helper
struct AttnKvHeadIdx {
    int bh;
    int kv_head;
    int bkv;
};

__device__ __forceinline__ AttnKvHeadIdx attn_kv_head_idx(int batch_idx, int q_head, int n_q_heads, int n_kv_heads) {
    const int gqa_group = (n_kv_heads > 0) ? (n_q_heads / n_kv_heads) : 1;
    const int kv_head = (gqa_group > 1) ? (q_head / gqa_group) : q_head;
    return AttnKvHeadIdx{batch_idx * n_q_heads + q_head, kv_head, batch_idx * n_kv_heads + kv_head};
}
// @section:end attn_kv_geom_helper

// @section:begin attn_v_decode_helper
template <int kBias = 0>
__device__ __forceinline__ void attn_v_decode_f32x4(float vf[4], int32_t vq) {
    // Bit-exact 0-I2F int8 -> float via IEEE-754 magic bias (shared once across all GQA Q-heads).
    const uint32_t vb = (kBias == 0) ? (static_cast<uint32_t>(vq) ^ 0x80808080u) : static_cast<uint32_t>(vq);
    constexpr float kMagic = (kBias == 0) ? 8388736.0f : (8388608.0f + static_cast<float>(kBias));
    vf[0] = __uint_as_float(0x4B000000u | (vb & 0xFFu)) - kMagic;
    vf[1] = __uint_as_float(0x4B000000u | ((vb >> 8u) & 0xFFu)) - kMagic;
    vf[2] = __uint_as_float(0x4B000000u | ((vb >> 16u) & 0xFFu)) - kMagic;
    vf[3] = __uint_as_float(0x4B000000u | (vb >> 24u)) - kMagic;
}
// @section:end attn_v_decode_helper

// @section:begin attn_v_accum_helper
template <int kBias = 0, bool kScaleAlpha = true>
__device__ __forceinline__ void attn_v_accum_s8x4(float o[4], int32_t vq, float pv, float alpha = 1.0f) {
    // Bit-exact 0-I2F int8 -> float via IEEE-754 magic bias (avoids 4x 8-cyc VQ_MUFU I2F collision with MUFU.EX2).
    // When kBias > 0, vq holds unsigned [0..60] bytes (no __vsub4 or XOR 0x80808080 needed).
    const uint32_t vb = (kBias == 0) ? (static_cast<uint32_t>(vq) ^ 0x80808080u) : static_cast<uint32_t>(vq);
    constexpr float kMagic = (kBias == 0) ? 8388736.0f : (8388608.0f + static_cast<float>(kBias));
    const float v0 = __uint_as_float(0x4B000000u | (vb & 0xFFu)) - kMagic;
    const float v1 = __uint_as_float(0x4B000000u | ((vb >> 8u) & 0xFFu)) - kMagic;
    const float v2 = __uint_as_float(0x4B000000u | ((vb >> 16u) & 0xFFu)) - kMagic;
    const float v3 = __uint_as_float(0x4B000000u | (vb >> 24u)) - kMagic;
    if constexpr (kScaleAlpha) {
        o[0] = fmaf(pv, v0, o[0] * alpha);
        o[1] = fmaf(pv, v1, o[1] * alpha);
        o[2] = fmaf(pv, v2, o[2] * alpha);
        o[3] = fmaf(pv, v3, o[3] * alpha);
    } else {
        (void)alpha;
        o[0] = fmaf(pv, v0, o[0]);
        o[1] = fmaf(pv, v1, o[1]);
        o[2] = fmaf(pv, v2, o[2]);
        o[3] = fmaf(pv, v3, o[3]);
    }
}

// @section:end attn_v_accum_helper

// @section:begin attn_scale_f16
struct AttnScaleF16 {
    static constexpr int kBytes = 2;
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    __device__ __forceinline__ static float decode_bits(uint32_t raw) {
        return f16_bits_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
    }
};
// @section:end attn_scale_f16

// @section:begin attn_scale_ue8m7
struct AttnScaleUe8m7 {
    static constexpr int kBytes = 2;
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return ue8m7_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    }
    __device__ __forceinline__ static float decode_bits(uint32_t raw) {
        return ue8m7_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
    }
};
// @section:end attn_scale_ue8m7

// @section:begin attn_scale_e8m0
struct AttnScaleE8m0 {
    static constexpr int kBytes = 1;
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return e8m0_to_f32(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    }
    __device__ __forceinline__ static float decode_bits(uint32_t raw) {
        return e8m0_to_f32(static_cast<uint8_t>(raw & 0xFFu));
    }
};
// @section:end attn_scale_e8m0

// @section:begin attn_scale_ue5m3
struct AttnScaleUe5m3 {
    static constexpr int kBytes = 1;
    __device__ __forceinline__ static float load(const void* ptr, size_t idx) {
        return ue5m3_to_f32(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    }
    __device__ __forceinline__ static float decode_bits(uint32_t raw) {
        return ue5m3_to_f32(static_cast<uint8_t>(raw & 0xFFu));
    }
};
// @section:end attn_scale_ue5m3

// @section:begin attn_exp_hw
struct AttnExpHwEx2 {
    __device__ __forceinline__ static float eval(float x) {
        return __expf(x);
    }
};
// @section:end attn_exp_hw

// @section:begin attn_exp_cody_waite
struct AttnExpCodyWaite {
    __device__ __forceinline__ static float eval(float x) {
        return fast_exp_cody_waite(x);
    }
};
// @section:end attn_exp_cody_waite

// @section:begin attn_bits_8
struct KvBits8 {
    static constexpr int kP0Div = 1; // words_per_head / 1 u32 per token
    static constexpr int kP1Div = 0; // no secondary bitplane
    static constexpr int kBias = 0;
    struct Raw { uint32_t w0; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) {
        return Raw{ldg_ef_u32(pv.p0 + word_idx)};
    }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int) {
        return static_cast<int32_t>(r.w0);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) {
        return static_cast<int32_t>(ldg_ef_u32(pv.p0 + word_idx));
    }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t*, int word_idx) {
        return static_cast<int32_t>(p0[word_idx]);
    }
    __device__ __forceinline__ static float scale_mul() { return 1.0f; }
};
// @section:end attn_bits_8

// @section:begin attn_bits_5
struct KvBits5 {
    static constexpr int kP0Div = 2; // hi4: 8 nibbles / u32 -> words_per_head / 2
    static constexpr int kP1Div = 8; // lo1: 32 bits / u32 -> words_per_head / 8
    static constexpr int kBias = 16;
    struct Raw { uint32_t w0; uint32_t w1; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) {
        return Raw{ldg_ef_u32(pv.p0 + (word_idx >> 1)), ldg_ef_u32(pv.p1 + (word_idx >> 3))};
    }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int word_idx) {
        const uint32_t hi_shifted = r.w0 >> (static_cast<uint32_t>(word_idx & 1) << 2u);
        uint32_t hi_masked;
        asm("lop3.b32 %0, %1, 0x0F0F0F0F, 0, 0xC0;" : "=r"(hi_masked) : "r"(hi_shifted));
        const uint32_t lo_nib = (r.w1 >> static_cast<uint32_t>((word_idx & 7) << 2)) & 0xFu;
        const uint32_t lo_bytes = (lo_nib * 0x00204081u) & 0x01010101u;
        return static_cast<int32_t>((hi_masked << 1u) | lo_bytes);
    }
    __device__ __forceinline__ static int32_t unpack(uint32_t hi4, uint32_t lo1_w, int word_idx) {
        return q5_hi4_lo1_to_s8x4(hi4, static_cast<uint32_t>(word_idx & 1) << 2u, (lo1_w >> static_cast<uint32_t>((word_idx & 7) << 2)) & 0xFu);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) { return unpack(ldg_ef_u32(pv.p0 + (word_idx >> 1)), ldg_ef_u32(pv.p1 + (word_idx >> 3)), word_idx); }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t* p1, int word_idx) { return unpack(p0[word_idx >> 1], p1[word_idx >> 3], word_idx); }
    __device__ __forceinline__ static float scale_mul() { return 1.0f; }
};
// @section:end attn_bits_5

// @section:begin attn_bits_4
struct KvBits4 {
    static constexpr int kP0Div = 2; // hi4: 8 nibbles / u32 -> words_per_head / 2
    static constexpr int kP1Div = 0;
    static constexpr int kBias = 8;
    struct Raw { uint32_t w0; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) { return Raw{ldg_ef_u32(pv.p0 + (word_idx >> 1))}; }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int word_idx) {
        return static_cast<int32_t>((r.w0 >> (static_cast<uint32_t>(word_idx & 1) << 2u)) & 0x0F0F0F0Fu);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) { return q4_nibbles_to_s8x4(ldg_ef_u32(pv.p0 + (word_idx >> 1)), static_cast<uint32_t>(word_idx & 1) << 2u); }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t*, int word_idx) { return q4_nibbles_to_s8x4(p0[word_idx >> 1], static_cast<uint32_t>(word_idx & 1) << 2u); }
    __device__ __forceinline__ static float scale_mul() { return 1.0f; }
};
// @section:end attn_bits_4

// @section:begin attn_bits_4_peel
struct KvBits4Peel {
    // Zero-repack runtime peel-hi4 over k5v5 storage: skips lo1 DRAM reads and emits unbiased midpoint 0.5*(4*(hi4-8)+1).
    static constexpr int kP0Div = 2;
    static constexpr int kP1Div = 8; // layout keeps lo1 slot in paged_4k, never read at runtime
    static constexpr int kBias = 31;
    struct Raw { uint32_t w0; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) { return Raw{ldg_ef_u32(pv.p0 + (word_idx >> 1))}; }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int word_idx) {
        return static_cast<int32_t>(((r.w0 >> (static_cast<uint32_t>(word_idx & 1) << 2u)) & 0x0F0F0F0Fu) << 2u);
    }
    __device__ __forceinline__ static int32_t q4_peel_mid_to_s8x4(uint32_t packed_word, uint32_t shift_bits) {
        const uint32_t q4 = static_cast<uint32_t>(q4_nibbles_to_s8x4(packed_word, shift_bits));
        return static_cast<int32_t>(((q4 << 2u) & 0xFCFCFCFCu) | 0x01010101u);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) { return q4_peel_mid_to_s8x4(ldg_ef_u32(pv.p0 + (word_idx >> 1)), static_cast<uint32_t>(word_idx & 1) << 2u); }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t*, int word_idx) { return q4_peel_mid_to_s8x4(p0[word_idx >> 1], static_cast<uint32_t>(word_idx & 1) << 2u); }
    __device__ __forceinline__ static float scale_mul() { return 0.5f; }
};
// @section:end attn_bits_4_peel

// @section:begin attn_bits_3
struct KvBits3 {
    static constexpr int kP0Div = 4; // byte-striped lo2: 16 x 2b / u32 -> words_per_head / 4
    static constexpr int kP1Div = 8; // hi1: 32 bits / u32 -> words_per_head / 8
    static constexpr int kBias = 4;
    struct Raw { uint32_t w0; uint32_t w1; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) {
        return Raw{ldg_ef_u32(pv.p0 + (word_idx >> 2)), ldg_ef_u32(pv.p1 + (word_idx >> 3))};
    }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int word_idx) {
        const uint32_t lo_shifted = r.w0 >> (static_cast<uint32_t>(word_idx & 3) << 1u);
        uint32_t lo_masked;
        asm("lop3.b32 %0, %1, 0x03030303, 0, 0xC0;" : "=r"(lo_masked) : "r"(lo_shifted));
        const uint32_t hi_nib = (r.w1 >> static_cast<uint32_t>((word_idx & 7) << 2)) & 0xFu;
        const uint32_t hi_bytes = ((hi_nib * 0x00204081u) & 0x01010101u) << 2u;
        return static_cast<int32_t>(lo_masked | hi_bytes);
    }
    __device__ __forceinline__ static int32_t unpack(uint32_t lo2, uint32_t hi1_w, int word_idx) {
        return q3_lo2_hi1_to_s8x4(lo2, static_cast<uint32_t>(word_idx & 3) << 1u, (hi1_w >> static_cast<uint32_t>((word_idx & 7) << 2)) & 0xFu);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) { return unpack(ldg_ef_u32(pv.p0 + (word_idx >> 2)), ldg_ef_u32(pv.p1 + (word_idx >> 3)), word_idx); }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t* p1, int word_idx) { return unpack(p0[word_idx >> 2], p1[word_idx >> 3], word_idx); }
    __device__ __forceinline__ static float scale_mul() { return 1.0f; }
};
// @section:end attn_bits_3

// @section:begin attn_bits_2
struct KvBits2 {
    static constexpr int kP0Div = 4; // byte-striped lo2: 16 x 2b / u32 -> words_per_head / 4
    static constexpr int kP1Div = 0;
    static constexpr int kBias = 2;
    struct Raw { uint32_t w0; };
    __device__ __forceinline__ static Raw load_raw(const AttnPlaneView& pv, int word_idx) {
        return Raw{ldg_ef_u32(pv.p0 + (word_idx >> 2))};
    }
    __device__ __forceinline__ static int32_t unpack_u8(Raw r, int word_idx) {
        const uint32_t shifted = r.w0 >> (static_cast<uint32_t>(word_idx & 3) << 1u);
        uint32_t masked;
        asm("lop3.b32 %0, %1, 0x03030303, 0, 0xC0;" : "=r"(masked) : "r"(shifted));
        return static_cast<int32_t>(masked);
    }
    __device__ __forceinline__ static int32_t decode(const AttnPlaneView& pv, int word_idx) {
        const uint32_t lo2 = ldg_ef_u32(pv.p0 + (word_idx >> 2));
        return q2_packed_to_s8x4(lo2, static_cast<uint32_t>(word_idx & 3) << 1u);
    }
    __device__ __forceinline__ static int32_t decode_smem(const uint32_t* p0, const uint32_t*, int word_idx) {
        const uint32_t lo2 = p0[word_idx >> 2];
        return q2_packed_to_s8x4(lo2, static_cast<uint32_t>(word_idx & 3) << 1u);
    }
    __device__ __forceinline__ static float scale_mul() { return 1.0f; }
};
// @section:end attn_bits_2

// @section:begin attn_pack_planar
template <typename Policy, typename KBits, typename VBits, typename ScaleOp>
struct AttnPackPlanar {
    using W = AttnKvWidths<Policy::kHeadDim, KBits, VBits>;
    static constexpr bool kIsLinear = true;

    template <bool IsV>
    __device__ __forceinline__ static AttnPlaneView view(
        const void* k_data, const void* k_lo, const void* k_scales,
        const void* v_data, const void* v_lo, const void* v_scales,
        const int32_t* /*block_tables*/, int /*max_pages*/,
        int kv_head, int tok, int seq_len
    ) {
        constexpr int kW0 = IsV ? W::kV0W : W::kK0W;
        constexpr int kW1 = IsV ? W::kV1W : W::kK1W;
        const size_t row = static_cast<size_t>(kv_head) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok);
        const void* d0 = IsV ? v_data : k_data;
        const void* d1 = IsV ? v_lo : k_lo;
        const void* sc = IsV ? v_scales : k_scales;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(d0) + row * static_cast<size_t>(kW0);
        const uint32_t* p1 = (kW1 > 0 && d1) ? (reinterpret_cast<const uint32_t*>(d1) + row * static_cast<size_t>(kW1)) : nullptr;
        return AttnPlaneView{p0, p1, sc, row};
    }
};
// @section:end attn_pack_planar

// @section:begin attn_pack_paged_4k
template <typename Policy, typename KBits, typename VBits, typename ScaleOp>
struct AttnPackPaged4k {
    // Contiguous 4 KiB-aligned page-first slot layout (KB: 23.9x faster PCIe DMA vs 6 separate planes).
    static constexpr int kPageTokens = Policy::kPageTokens;
    static constexpr bool kIsLinear = false;
    using W = AttnKvWidths<Policy::kHeadDim, KBits, VBits>;
    using G = KvPaged4kGeom<kPageTokens, W::kK0W, W::kK1W, W::kV0W, W::kV1W, ScaleOp::kBytes>;
    static_assert((G::kPageBytes % 4096) == 0, "paged_4k page stride must be 4 KiB aligned");

    __device__ __forceinline__ static const uint32_t* page_ptr(
        const void* pages, const int32_t* block_tables, int kv_head, int tok, int seq_len, int max_pages
    ) {
        const int pages_per_head = (seq_len + kPageTokens - 1) / kPageTokens;
        const int lpid = tok / kPageTokens;
        const int ppid = (block_tables != nullptr && lpid < max_pages)
            ? block_tables[static_cast<size_t>(kv_head) * static_cast<size_t>(max_pages) + static_cast<size_t>(lpid)]
            : lpid;
        if (ppid < 0 || ppid >= pages_per_head) {
            return nullptr;
        }
        return reinterpret_cast<const uint32_t*>(pages)
             + (static_cast<size_t>(kv_head) * static_cast<size_t>(pages_per_head) + static_cast<size_t>(ppid))
             * static_cast<size_t>(G::kPageU32);
    }

    template <bool IsV>
    __device__ __forceinline__ static AttnPlaneView view(
        const void* kv_pages, const void* /*k_lo*/, const void* /*k_scales*/,
        const void* /*v_data*/, const void* /*v_lo*/, const void* /*v_scales*/,
        const int32_t* block_tables, int max_pages,
        int kv_head, int tok, int seq_len
    ) {
        const uint32_t* pg = page_ptr(kv_pages, block_tables, kv_head, tok, seq_len, max_pages);
        if (pg == nullptr) {
            return AttnPlaneView{nullptr, nullptr, nullptr, 0u};
        }
        const int slot = tok % kPageTokens;
        constexpr int kOff0 = IsV ? G::kOffV0 : G::kOffK0;
        constexpr int kW0 = IsV ? W::kV0W : W::kK0W;
        constexpr int kOff1 = IsV ? G::kOffV1 : G::kOffK1;
        constexpr int kW1 = IsV ? W::kV1W : W::kK1W;
        constexpr int kOffSc = IsV ? G::kOffVs : G::kOffKs;
        return AttnPlaneView{
            pg + kOff0 + slot * kW0,
            (kW1 > 0) ? (pg + kOff1 + slot * kW1) : nullptr,
            pg + kOffSc,
            static_cast<size_t>(slot),
        };
    }
};
// @section:end attn_pack_paged_4k

// @section:begin attn_io_fp32
struct AttnIoFp32 {
    __device__ __forceinline__ static float load_q_scale(const void* q_scales, int q_head) {
        return reinterpret_cast<const float*>(q_scales)[q_head];
    }

    template <int kWordsPerLane, int kWordsPerHead>
    __device__ __forceinline__ static void store_head(
        void* d_out, uint16_t* /*d_out_scales*/, const float merged[kWordsPerLane][4],
        int q_head, int lane, int head_dim
    ) {
        float* out_row = reinterpret_cast<float*>(d_out) + static_cast<size_t>(q_head) * static_cast<size_t>(head_dim);
#pragma unroll
        for (int wi = 0; wi < kWordsPerLane; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWordsPerHead) {
                reinterpret_cast<float4*>(out_row)[w_idx] = make_float4(
                    merged[wi][0], merged[wi][1], merged[wi][2], merged[wi][3]
                );
            }
        }
    }
};
// @section:end attn_io_fp32

// @section:begin attn_io_i8_ue8m7
struct AttnIoI8Ue8m7 {
    // Pure-INT I/O: UE8M7 Q scale input + packed int8x4 output + UE8M7 per-head scale (0 F2I, 0 float* buffers!).
    __device__ __forceinline__ static float load_q_scale(const void* q_scales, int q_head) {
        return ue8m7_to_f32(reinterpret_cast<const uint16_t*>(q_scales)[q_head]);
    }

    template <int kWordsPerLane, int kWordsPerHead>
    __device__ __forceinline__ static void store_head(
        void* d_out_q, uint16_t* d_out_scales, const float merged[kWordsPerLane][4],
        int q_head, int lane, int /*head_dim*/
    ) {
        uint32_t lmax_u = 0u;
#pragma unroll
        for (int wi = 0; wi < kWordsPerLane; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWordsPerHead) {
                lmax_u = absmax_bits_u32(lmax_u, merged[wi][0]);
                lmax_u = absmax_bits_u32(lmax_u, merged[wi][1]);
                lmax_u = absmax_bits_u32(lmax_u, merged[wi][2]);
                lmax_u = absmax_bits_u32(lmax_u, merged[wi][3]);
            }
        }
        const float hmax = __uint_as_float(warp_reduce_absmax_nan_u32(lmax_u));
        const uint16_t sc_u16 = f32_to_ue8m7(hmax * __fdividef(1.0f, 127.0f));
        const float inv_sc = (sc_u16 != 0u) ? __fdividef(1.0f, ue8m7_to_f32(sc_u16)) : 0.0f;
        uint32_t* out_row = reinterpret_cast<uint32_t*>(d_out_q) + static_cast<size_t>(q_head) * static_cast<size_t>(kWordsPerHead);
#pragma unroll
        for (int wi = 0; wi < kWordsPerLane; ++wi) {
            const int w_idx = wi * 32 + lane;
            if (w_idx < kWordsPerHead) {
                out_row[w_idx] = quant_f32x4_to_s8x4(
                    merged[wi][0], merged[wi][1], merged[wi][2], merged[wi][3], inv_sc
                );
            }
        }
        if (lane == 0 && d_out_scales) {
            d_out_scales[q_head] = sc_u16;
        }
    }
};
// @section:end attn_io_i8_ue8m7

// @section:begin attn_merge_warps
template <typename Policy, typename ExpOp, int kWordsPerLane>
__device__ __forceinline__ void attn_merge_warps_to_regs(
    const float o_reg[kWordsPerLane][4],
    float merged[kWordsPerLane][4],
    float m_i,
    float l_i,
    float& m_global_out,
    float& l_global_out,
    int warp_id,
    int lane
) {
    static_assert(Policy::kThreads <= 512, "attn_decode supports <=512 threads");
    constexpr int kWarps = Policy::kThreads / 32;
    // Cross-warp online softmax merge using strictly 1D 128-float (512 B < 256-float cap, 0 BC, Pure-INT legal).
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_o[128];

    if (lane == 0) {
        s_m[warp_id] = m_i;
        s_l[warp_id] = l_i;
    }
    __syncthreads();

    float m_global = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        m_global = fmaxf(m_global, s_m[w]);
    }

    float l_global = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const float sw = (s_l[w] > 0.0f) ? ExpOp::eval(s_m[w] - m_global) : 0.0f;
        w_scale[w] = sw;
        l_global = fmaf(s_l[w], sw, l_global);
    }
    const float inv_l = (l_global > 1e-30f) ? __fdividef(1.0f, l_global) : 0.0f;

#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float acc_c = 0.0f;
#pragma unroll
            for (int w0 = 0; w0 < kWarps; w0 += 4) {
                if (warp_id >= w0 && warp_id < w0 + 4) {
                    s_o[(warp_id - w0) * 32 + lane] = o_reg[wi][c];
                }
                __syncthreads();
                if (warp_id == 0) {
#pragma unroll
                    for (int dw = 0; dw < 4; ++dw) {
                        if (w0 + dw < kWarps) {
                            acc_c = fmaf(s_o[dw * 32 + lane], w_scale[w0 + dw], acc_c);
                        }
                    }
                }
                __syncthreads();
            }
            merged[wi][c] = acc_c * inv_l;
        }
    }
    m_global_out = m_global;
    l_global_out = l_global;
}
// @section:end attn_merge_warps

// @section:begin attn_store_split_row
template <int kWordsPerLane, int kWordsPerHead>
__device__ __forceinline__ void attn_store_split_row(
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float merged[kWordsPerLane][4],
    float m_global,
    float l_global,
    size_t ml_idx,
    int lane
) {
    float4* po = part_o + ml_idx * static_cast<size_t>(kWordsPerHead);
#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
        const int w_idx = wi * 32 + lane;
        if (w_idx < kWordsPerHead) {
            po[w_idx] = make_float4(merged[wi][0], merged[wi][1], merged[wi][2], merged[wi][3]);
        }
    }
    if (lane == 0) {
        part_m[ml_idx] = m_global;
        part_l[ml_idx] = l_global;
    }
}
// @section:end attn_store_split_row

// @section:begin attn_core
template <typename KBits, typename VBits, typename ScaleOp, int kWordsPerLane, int kWordsPerHead>
__device__ __forceinline__ void attn_fetch_kv_raw(
    const AttnPlaneView& kp,
    const AttnPlaneView& vp,
    typename KBits::Raw k_raw[kWordsPerLane],
    typename VBits::Raw v_raw[kWordsPerLane],
    float& ks,
    float& vs,
    int lane
) {
    // Pure LDG prefetch with ZERO dependent bit-unpack ALU so long_scoreboard overlaps with current token math.
    ks = ScaleOp::load(kp.scales, kp.scale_idx);
    vs = ScaleOp::load(vp.scales, vp.scale_idx);
#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
        const int w_idx = wi * 32 + lane;
        if (w_idx < kWordsPerHead) {
            k_raw[wi] = KBits::load_raw(kp, w_idx);
            v_raw[wi] = VBits::load_raw(vp, w_idx);
        }
    }
}

template <typename Policy, typename KBits, typename VBits, typename ScaleOp, typename PackOp, typename ExpOp, typename IoOp, bool kSplitStage1>
__device__ __forceinline__ void attn_decode_range_impl(
    const AttnDecodeKv& kv,
    void* __restrict__ d_out,
    uint16_t* __restrict__ d_out_scales,
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_head,
    int batch_idx,
    size_t ml_idx,
    int tok_start,
    int tok_end,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    int max_pages,
    float inv_sqrt_d
) {
    const int32_t* q_q = kv.q_q;
    const void* q_scales = kv.q_scales;
    const void* k_data = kv.k_data;
    const void* k_lo = kv.k_lo;
    const void* k_scales = kv.k_scales;
    const void* v_data = kv.v_data;
    const void* v_lo = kv.v_lo;
    const void* v_scales = kv.v_scales;
    const int32_t* block_tables = kv.block_tables;
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kWordsPerHead = kHeadDim / 4;
    constexpr int kWordsPerLane = (kWordsPerHead + 31) / 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    constexpr int kGqaTile = (kWordsPerLane == 1) ? 4 : 2;
    const bool is_1read_gqa = (static_cast<int>(gridDim.x) == n_kv_heads) && (n_kv_heads > 0)
        && (n_q_heads > n_kv_heads) && ((n_q_heads % n_kv_heads) == 0);
    const int gqa_total = is_1read_gqa ? (n_q_heads / n_kv_heads) : 1;
    const int q_head_0 = is_1read_gqa ? (q_head * gqa_total) : q_head;
    const int bkv = is_1read_gqa
        ? (batch_idx * n_kv_heads + q_head)
        : attn_kv_head_idx(batch_idx, q_head, n_q_heads, n_kv_heads).bkv;
    const int b_nq = static_cast<int>(gridDim.z) * n_q_heads;
    const size_t split_base = is_1read_gqa ? (ml_idx * static_cast<size_t>(b_nq)) : 0u;

    if (tok_start >= tok_end) {
        if constexpr (kSplitStage1) {
            if (tid == 0) {
                for (int g = 0; g < gqa_total; ++g) {
                    const size_t dst_ml = is_1read_gqa
                        ? (split_base + static_cast<size_t>(batch_idx * n_q_heads + q_head_0 + g))
                        : ml_idx;
                    part_m[dst_ml] = -1e30f;
                    part_l[dst_ml] = 0.0f;
                }
            }
        }
        return;
    }

    const int tok_iters = ((tok_end - tok_start) + kWarps - 1) / kWarps;
    using W = AttnKvWidths<kHeadDim, KBits, VBits>;
    const size_t lin_row0 = static_cast<size_t>(bkv) * static_cast<size_t>(seq_len) + static_cast<size_t>(tok_start + warp_id);
    const float v_scale_mul = VBits::scale_mul();
    const float k_scale_mul = inv_sqrt_d * KBits::scale_mul();

    for (int g_base = 0; g_base < gqa_total; g_base += kGqaTile) {
        const int g_cnt = min(kGqaTile, gqa_total - g_base);
        int32_t q_reg[kGqaTile][kWordsPerLane];
        float o_reg[kGqaTile][kWordsPerLane][4];
        float qs_scaled[kGqaTile];
        int32_t q_bias_sub[kGqaTile];
        float m_i[kGqaTile];
        float l_i[kGqaTile];
#pragma unroll
        for (int g = 0; g < kGqaTile; ++g) {
            const int qh = q_head_0 + g_base + ((g < g_cnt) ? g : 0);
            const int bh_g = batch_idx * n_q_heads + qh;
            qs_scaled[g] = IoOp::load_q_scale(q_scales, bh_g) * k_scale_mul;
            m_i[g] = -1e30f;
            l_i[g] = 0.0f;
            int32_t q_lane_sum = 0;
#pragma unroll
            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                const int w_idx = wi * 32 + lane;
                const int32_t qw = (g < g_cnt && w_idx < kWordsPerHead) ? q_q[static_cast<size_t>(bh_g) * kWordsPerHead + w_idx] : 0;
                q_reg[g][wi] = qw;
                if constexpr (KBits::kBias != 0) {
                    q_lane_sum = dp4a_s8(qw, 0x01010101, q_lane_sum);
                }
                o_reg[g][wi][0] = 0.0f;
                o_reg[g][wi][1] = 0.0f;
                o_reg[g][wi][2] = 0.0f;
                o_reg[g][wi][3] = 0.0f;
            }
            q_bias_sub[g] = (KBits::kBias != 0) ? (KBits::kBias * warp_sum_i32(q_lane_sum)) : 0;
        }

        const uint32_t* lin_kp0 = reinterpret_cast<const uint32_t*>(k_data) + lin_row0 * static_cast<size_t>(W::kK0W);
        const uint32_t* lin_kp1 = (W::kK1W > 0 && k_lo) ? (reinterpret_cast<const uint32_t*>(k_lo) + lin_row0 * static_cast<size_t>(W::kK1W)) : nullptr;
        const uint32_t* lin_vp0 = reinterpret_cast<const uint32_t*>(v_data) + lin_row0 * static_cast<size_t>(W::kV0W);
        const uint32_t* lin_vp1 = (W::kV1W > 0 && v_lo) ? (reinterpret_cast<const uint32_t*>(v_lo) + lin_row0 * static_cast<size_t>(W::kV1W)) : nullptr;
        size_t lin_sc_idx = lin_row0;

        typename KBits::Raw k_cur[kWordsPerLane];
        typename VBits::Raw v_cur[kWordsPerLane];
        float ks_cur = 0.0f;
        float vs_cur = 0.0f;
        bool cur_valid = false;
        {
            const int tok0 = tok_start + warp_id;
            if (tok0 < tok_end) {
                const AttnPlaneView kp = PackOp::kIsLinear
                    ? AttnPlaneView{lin_kp0, lin_kp1, k_scales, lin_sc_idx}
                    : PackOp::template view<false>(k_data, k_lo, k_scales, v_data, v_lo, v_scales, block_tables, max_pages, bkv, tok0, seq_len);
                const AttnPlaneView vp = PackOp::kIsLinear
                    ? AttnPlaneView{lin_vp0, lin_vp1, v_scales, lin_sc_idx}
                    : PackOp::template view<true>(k_data, k_lo, k_scales, v_data, v_lo, v_scales, block_tables, max_pages, bkv, tok0, seq_len);
                if (PackOp::kIsLinear || (kp.p0 != nullptr && vp.p0 != nullptr)) {
                    cur_valid = true;
                    attn_fetch_kv_raw<KBits, VBits, ScaleOp, kWordsPerLane, kWordsPerHead>(kp, vp, k_cur, v_cur, ks_cur, vs_cur, lane);
                }
            }
        }
        for (int it = 0; it < tok_iters; ++it) {
            typename KBits::Raw k_nxt[kWordsPerLane];
            typename VBits::Raw v_nxt[kWordsPerLane];
            float ks_nxt = 0.0f;
            float vs_nxt = 0.0f;
            bool nxt_valid = false;
            const int tok_n = tok_start + (it + 1) * kWarps + warp_id;
            if (it + 1 < tok_iters && tok_n < tok_end) {
                if constexpr (PackOp::kIsLinear) {
                    lin_kp0 += static_cast<size_t>(kWarps * W::kK0W);
                    if constexpr (W::kK1W > 0) lin_kp1 += static_cast<size_t>(kWarps * W::kK1W);
                    lin_vp0 += static_cast<size_t>(kWarps * W::kV0W);
                    if constexpr (W::kV1W > 0) lin_vp1 += static_cast<size_t>(kWarps * W::kV1W);
                    lin_sc_idx += static_cast<size_t>(kWarps);
                }
                const AttnPlaneView kp_n = PackOp::kIsLinear
                    ? AttnPlaneView{lin_kp0, lin_kp1, k_scales, lin_sc_idx}
                    : PackOp::template view<false>(k_data, k_lo, k_scales, v_data, v_lo, v_scales, block_tables, max_pages, bkv, tok_n, seq_len);
                const AttnPlaneView vp_n = PackOp::kIsLinear
                    ? AttnPlaneView{lin_vp0, lin_vp1, v_scales, lin_sc_idx}
                    : PackOp::template view<true>(k_data, k_lo, k_scales, v_data, v_lo, v_scales, block_tables, max_pages, bkv, tok_n, seq_len);
                if (PackOp::kIsLinear || (kp_n.p0 != nullptr && vp_n.p0 != nullptr)) {
                    nxt_valid = true;
                    attn_fetch_kv_raw<KBits, VBits, ScaleOp, kWordsPerLane, kWordsPerHead>(kp_n, vp_n, k_nxt, v_nxt, ks_nxt, vs_nxt, lane);
                }
            }
            int32_t k_u8[kWordsPerLane];
            if (cur_valid) {
#pragma unroll
                for (int wi = 0; wi < kWordsPerLane; ++wi) {
                    const int w_idx = wi * 32 + lane;
                    k_u8[wi] = (w_idx < kWordsPerHead) ? KBits::unpack_u8(k_cur[wi], w_idx) : 0;
                }
            }
            float score_g[kGqaTile];
            bool any_contrib = false;
#pragma unroll
            for (int g = 0; g < kGqaTile; ++g) {
                int32_t dot = 0;
                if (cur_valid && g < g_cnt) {
#pragma unroll
                    for (int wi = 0; wi < kWordsPerLane; ++wi) {
                        const int w_idx = wi * 32 + lane;
                        if (w_idx < kWordsPerHead) {
                            dot = dp4a_s8(q_reg[g][wi], k_u8[wi], dot);
                        }
                    }
                }
                const int32_t dot_sum = warp_sum_i32(dot) - q_bias_sub[g];
                const float sc = static_cast<float>(dot_sum) * (qs_scaled[g] * ks_cur);
                score_g[g] = sc;
                if (cur_valid && g < g_cnt && (sc - m_i[g]) > -18.0f) {
                    any_contrib = true;
                }
            }
            if (any_contrib) {
                float vf[kWordsPerLane][4];
#pragma unroll
                for (int wi = 0; wi < kWordsPerLane; ++wi) {
                    const int w_idx = wi * 32 + lane;
                    if (w_idx < kWordsPerHead) {
                        attn_v_decode_f32x4<VBits::kBias>(vf[wi], VBits::unpack_u8(v_cur[wi], w_idx));
                    }
                }
                const float v_sc = vs_cur * v_scale_mul;
#pragma unroll
                for (int g = 0; g < kGqaTile; ++g) {
                    if (g < g_cnt) {
                        const float sc = score_g[g];
                        if (sc > m_i[g]) {
                            const float alpha = ExpOp::eval(m_i[g] - sc);
                            l_i[g] = fmaf(l_i[g], alpha, 1.0f);
                            m_i[g] = sc;
#pragma unroll
                            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                                o_reg[g][wi][0] = fmaf(v_sc, vf[wi][0], o_reg[g][wi][0] * alpha);
                                o_reg[g][wi][1] = fmaf(v_sc, vf[wi][1], o_reg[g][wi][1] * alpha);
                                o_reg[g][wi][2] = fmaf(v_sc, vf[wi][2], o_reg[g][wi][2] * alpha);
                                o_reg[g][wi][3] = fmaf(v_sc, vf[wi][3], o_reg[g][wi][3] * alpha);
                            }
                        } else {
                            const float diff = sc - m_i[g];
                            if (diff > -18.0f) {
                                const float p = ExpOp::eval(diff);
                                l_i[g] += p;
                                const float pv = p * v_sc;
#pragma unroll
                                for (int wi = 0; wi < kWordsPerLane; ++wi) {
                                    o_reg[g][wi][0] = fmaf(pv, vf[wi][0], o_reg[g][wi][0]);
                                    o_reg[g][wi][1] = fmaf(pv, vf[wi][1], o_reg[g][wi][1]);
                                    o_reg[g][wi][2] = fmaf(pv, vf[wi][2], o_reg[g][wi][2]);
                                    o_reg[g][wi][3] = fmaf(pv, vf[wi][3], o_reg[g][wi][3]);
                                }
                            }
                        }
                    }
                }
            }
            cur_valid = nxt_valid;
            ks_cur = ks_nxt;
            vs_cur = vs_nxt;
#pragma unroll
            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                k_cur[wi] = k_nxt[wi];
                v_cur[wi] = v_nxt[wi];
            }
        }

        for (int g = 0; g < g_cnt; ++g) {
            float merged[kWordsPerLane][4];
            float m_global = -1e30f;
            float l_global = 0.0f;
            attn_merge_warps_to_regs<Policy, ExpOp, kWordsPerLane>(o_reg[g], merged, m_i[g], l_i[g], m_global, l_global, warp_id, lane);
            if (warp_id == 0) {
                const int bh_g = batch_idx * n_q_heads + (q_head_0 + g_base + g);
                if constexpr (kSplitStage1) {
                    const size_t dst_ml = is_1read_gqa ? (split_base + static_cast<size_t>(bh_g)) : ml_idx;
                    attn_store_split_row<kWordsPerLane, kWordsPerHead>(part_o, part_m, part_l, merged, m_global, l_global, dst_ml, lane);
                } else {
                    (void)part_o; (void)part_m; (void)part_l; (void)ml_idx;
                    IoOp::template store_head<kWordsPerLane, kWordsPerHead>(d_out, d_out_scales, merged, bh_g, lane, kHeadDim);
                }
            }
        }
    }
}
// @section:end attn_core

// @section:begin attn_splitkv_stage1
template <typename Policy, typename KBits, typename VBits, typename ScaleOp, typename PackOp, typename ExpOp, typename IoOp>
__device__ __forceinline__ void attn_splitkv_stage1_impl(
    const AttnDecodeKv& kv,
    float4* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_q_heads,
    int n_kv_heads,
    int seq_len,
    int max_pages,
    int n_splits,
    int split_size_tok,
    float inv_sqrt_d
) {
    // Deterministic 2-stage Split-KV Stage 1: supports both 1-Read GQA (grid.x == n_kv_heads) and 1-Q/CTA (grid.x == n_q_heads).
    const int head_idx = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const bool is_1read_gqa = (static_cast<int>(gridDim.x) == n_kv_heads) && (n_kv_heads > 0)
        && (n_q_heads > n_kv_heads) && ((n_q_heads % n_kv_heads) == 0);
    if (head_idx >= (is_1read_gqa ? n_kv_heads : n_q_heads) || split_idx >= n_splits) {
        return;
    }
    const int b_nq = static_cast<int>(gridDim.z) * n_q_heads;
    const size_t ml_arg = is_1read_gqa
        ? static_cast<size_t>(split_idx)
        : (static_cast<size_t>(split_idx) * static_cast<size_t>(b_nq) + static_cast<size_t>(batch_idx * n_q_heads + head_idx));
    const int tok_per_split = (split_size_tok > 0) ? split_size_tok : ((seq_len + n_splits - 1) / n_splits);
    const int tok_start = split_idx * tok_per_split;
    const int tok_end = min(seq_len, tok_start + tok_per_split);

    attn_decode_range_impl<Policy, KBits, VBits, ScaleOp, PackOp, ExpOp, IoOp, true>(
        kv, nullptr, nullptr, part_o, part_m, part_l,
        head_idx, batch_idx, ml_arg, tok_start, tok_end, n_q_heads, n_kv_heads, seq_len, max_pages, inv_sqrt_d
    );
}
// @section:end attn_splitkv_stage1

// @section:begin attn_splitkv_reduce
template <typename Policy, typename ExpOp, typename IoOp>
__device__ __forceinline__ void attn_splitkv_reduce_impl(
    const float4* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    void* __restrict__ d_out,
    uint16_t* __restrict__ d_out_scales,
    int n_q_heads,
    int n_splits
) {
    // Warp-parallel Split-KV Stage-2 merge: fixed split stride order, coalesced float4 loads, 0 ATOM/RED.
    constexpr int kWarps = Policy::kThreads / 32;
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kWordsPerHead = kHeadDim / 4;
    constexpr int kWordsPerLane = (kWordsPerHead + 31) / 32;
    const int q_head = static_cast<int>(blockIdx.x);
    const int batch_idx = static_cast<int>(blockIdx.y);
    if (q_head >= n_q_heads) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int b_nq = static_cast<int>(gridDim.y) * n_q_heads;
    const int bh = batch_idx * n_q_heads + q_head;

    if (d_out_scales == nullptr && n_splits <= 64 && Policy::kThreads >= kWordsPerHead) {
        __shared__ float s_l[64];
        __shared__ float s_m[64];
        __shared__ float s_w[64];
        for (int s = warp_id; s < n_splits; s += kWarps) {
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(b_nq) + static_cast<size_t>(bh);
            const float ls = part_l[idx];
            const float ms = (ls > 0.0f) ? part_m[idx] : -1e30f;
            if (lane == 0) {
                s_l[s] = ls;
                s_m[s] = ms;
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            const int s0 = lane;
            const int s1 = lane + 32;
            const float l0 = (s0 < n_splits) ? s_l[s0] : 0.0f;
            const float l1 = (s1 < n_splits) ? s_l[s1] : 0.0f;
            const float m0 = (s0 < n_splits) ? s_m[s0] : -1e30f;
            const float m1 = (s1 < n_splits) ? s_m[s1] : -1e30f;
            float mg = fmaxf(m0, m1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mg = fmaxf(mg, __shfl_xor_sync(0xFFFFFFFFu, mg, off));
            }
            const float w0 = (l0 > 0.0f) ? (l0 * ExpOp::eval(m0 - mg)) : 0.0f;
            const float w1 = (l1 > 0.0f) ? (l1 * ExpOp::eval(m1 - mg)) : 0.0f;
            float lg = w0 + w1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lg += __shfl_xor_sync(0xFFFFFFFFu, lg, off);
            }
            const float inv_l = (lg > 1e-30f) ? __fdividef(1.0f, lg) : 0.0f;
            if (s0 < n_splits) s_w[s0] = w0 * inv_l;
            if (s1 < n_splits) s_w[s1] = w1 * inv_l;
        }
        __syncthreads();
        if (tid < kWordsPerHead) {
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            const size_t step = static_cast<size_t>(b_nq) * static_cast<size_t>(kWordsPerHead);
            size_t base_s = static_cast<size_t>(bh) * static_cast<size_t>(kWordsPerHead) + static_cast<size_t>(tid);
            int s = 0;
            for (; s + 3 < n_splits; s += 4, base_s += step * 4u) {
                const float w0 = s_w[s], w1 = s_w[s + 1], w2 = s_w[s + 2], w3 = s_w[s + 3];
                const float4 p0 = (w0 != 0.0f) ? part_o[base_s] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 p1 = (w1 != 0.0f) ? part_o[base_s + step] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 p2 = (w2 != 0.0f) ? part_o[base_s + step * 2u] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 p3 = (w3 != 0.0f) ? part_o[base_s + step * 3u] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                ax = fmaf(p0.x, w0, fmaf(p1.x, w1, fmaf(p2.x, w2, fmaf(p3.x, w3, ax))));
                ay = fmaf(p0.y, w0, fmaf(p1.y, w1, fmaf(p2.y, w2, fmaf(p3.y, w3, ay))));
                az = fmaf(p0.z, w0, fmaf(p1.z, w1, fmaf(p2.z, w2, fmaf(p3.z, w3, az))));
                aw = fmaf(p0.w, w0, fmaf(p1.w, w1, fmaf(p2.w, w2, fmaf(p3.w, w3, aw))));
            }
            for (; s < n_splits; ++s, base_s += step) {
                const float ws = s_w[s];
                if (ws != 0.0f) {
                    const float4 pv = part_o[base_s];
                    ax = fmaf(pv.x, ws, ax);
                    ay = fmaf(pv.y, ws, ay);
                    az = fmaf(pv.z, ws, az);
                    aw = fmaf(pv.w, ws, aw);
                }
            }
            reinterpret_cast<float4*>(d_out)[static_cast<size_t>(bh) * static_cast<size_t>(kWordsPerHead) + static_cast<size_t>(tid)] = make_float4(ax, ay, az, aw);
        }
        return;
    }

    float o_w[kWordsPerLane][4];
#pragma unroll
    for (int wi = 0; wi < kWordsPerLane; ++wi) {
        o_w[wi][0] = 0.0f;
        o_w[wi][1] = 0.0f;
        o_w[wi][2] = 0.0f;
        o_w[wi][3] = 0.0f;
    }
    float m_w = -1e30f;
    float l_w = 0.0f;
    for (int s = warp_id; s < n_splits; s += kWarps) {
        const size_t ml_idx = static_cast<size_t>(s) * static_cast<size_t>(b_nq) + static_cast<size_t>(bh);
        const float ls = part_l[ml_idx];
        if (ls > 0.0f) {
            const float ms = part_m[ml_idx];
            const float m_new = fmaxf(m_w, ms);
            const float alpha = (l_w > 0.0f) ? ExpOp::eval(m_w - m_new) : 0.0f;
            const float beta = ls * ExpOp::eval(ms - m_new);
            l_w = fmaf(l_w, alpha, beta);
            m_w = m_new;
            const float4* po = part_o + ml_idx * static_cast<size_t>(kWordsPerHead);
#pragma unroll
            for (int wi = 0; wi < kWordsPerLane; ++wi) {
                const int w_idx = wi * 32 + lane;
                if (w_idx < kWordsPerHead) {
                    const float4 pv = po[w_idx];
                    o_w[wi][0] = fmaf(pv.x, beta, o_w[wi][0] * alpha);
                    o_w[wi][1] = fmaf(pv.y, beta, o_w[wi][1] * alpha);
                    o_w[wi][2] = fmaf(pv.z, beta, o_w[wi][2] * alpha);
                    o_w[wi][3] = fmaf(pv.w, beta, o_w[wi][3] * alpha);
                }
            }
        }
    }

    float merged[kWordsPerLane][4];
    float m_global = -1e30f;
    float l_global = 0.0f;
    attn_merge_warps_to_regs<Policy, ExpOp, kWordsPerLane>(o_w, merged, m_w, l_w, m_global, l_global, warp_id, lane);
    if (warp_id == 0) {
        IoOp::template store_head<kWordsPerLane, kWordsPerHead>(d_out, d_out_scales, merged, bh, lane, kHeadDim);
    }
}
// @section:end attn_splitkv_reduce

// @section:begin attn_bmma_1b_sm80
template <typename Policy>
__device__ __forceinline__ void attn_bmma_1b_screen_sm80_impl(
    const uint32_t* __restrict__ q_b1,
    const uint32_t* __restrict__ k_b1_tiled,
    int32_t* __restrict__ out_scores,
    int n_q_heads,
    int n_kv_heads,
    int seq_len
) {
    // Native 1-bit coarse KV pre-filter via BMMA.168256.XOR.POPC (p*q=1 < 8, 0 FP, 0 SMEM, 0 BAR.SYNC; D=256 or D=512 via kSlices).
    // Supports optional Split-KV across gridDim.y (disjoint tiles, 0 Stage-2 merge!) & batch across gridDim.z.
    // Layout: k_b1_tiled[b, kv_head, tile16, slice(0..kSlices-1), half_k(0..1), tok_in_tile(0..15), word(0..3)] -> exact 1.0x coalesced LDG.E.EF!
    // Output: out_scores[b, kv_head, tok, q_in_group(0..7)] = D - 2 * popc(q ^ k) (exact 1.0x coalesced STG!).
    static_assert(Policy::kHeadDim == 256 || Policy::kHeadDim == 512, "BMMA 1-bit screen supports D=256 or D=512");
    constexpr int kSlices = Policy::kHeadDim / 256;
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int kv_head = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int n_splits = static_cast<int>(gridDim.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (kv_head >= n_kv_heads || split_idx >= n_splits) {
        return;
    }

    const int real_group = (n_kv_heads > 0) ? max(1, n_q_heads / n_kv_heads) : 1;
    const int out_g = ((real_group + 7) >> 3) << 3;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int bkv = batch_idx * n_kv_heads + kv_head;
    const int n_tiles = (seq_len + 15) >> 4;
    const int tiles_per_split = (n_tiles + n_splits - 1) / n_splits;
    const int t_start = split_idx * tiles_per_split;
    const int t_end = min(n_tiles, t_start + tiles_per_split);
    if (t_start >= t_end) {
        return;
    }
    const int tile_iters = ((t_end - t_start) + kWarps - 1) / kWarps;
    const uint32_t* k_head = k_b1_tiled + static_cast<size_t>(bkv) * static_cast<size_t>(n_tiles) * static_cast<size_t>(128 * kSlices);
    int32_t* out_head = out_scores + static_cast<size_t>(bkv) * static_cast<size_t>(seq_len) * static_cast<size_t>(out_g);

    for (int g_off = 0; g_off < real_group; g_off += 8) {
        const int rem_g = min(8, real_group - g_off);
        const int q_h = batch_idx * n_q_heads + kv_head * real_group + g_off + ((grp < rem_g) ? grp : 0);
        uint32_t b0[kSlices], b1[kSlices];
#pragma unroll
        for (int sl = 0; sl < kSlices; ++sl) {
            b0[sl] = q_b1[static_cast<size_t>(q_h) * static_cast<size_t>(8 * kSlices) + static_cast<size_t>(sl * 8 + tg)];
            b1[sl] = q_b1[static_cast<size_t>(q_h) * static_cast<size_t>(8 * kSlices) + static_cast<size_t>(sl * 8 + tg + 4)];
        }
        for (int it = 0; it < tile_iters; ++it) {
            const int tile = t_start + it * kWarps + warp_id;
            if (tile < t_end) {
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                for (int sl = 0; sl < kSlices; ++sl) {
                    const uint32_t* kt = k_head + (static_cast<size_t>(tile) * static_cast<size_t>(kSlices) + static_cast<size_t>(sl)) * 128u;
                    const uint32_t a0 = ldg_ef_u32(kt + grp * 4 + tg);
                    const uint32_t a1 = ldg_ef_u32(kt + (grp + 8) * 4 + tg);
                    const uint32_t a2 = ldg_ef_u32(kt + 64 + grp * 4 + tg);
                    const uint32_t a3 = ldg_ef_u32(kt + 64 + (grp + 8) * 4 + tg);
                    const BmmaD4 d = bmma_m16n8k256_xor_popc(a0, a1, a2, a3, b0[sl], b1[sl]);
                    s0 += d.d0; s1 += d.d1; s2 += d.d2; s3 += d.d3;
                }

                const int r0 = tile * 16 + grp;
                const int r1 = r0 + 8;
                const int q0 = g_off + tg * 2;
                if (r0 < seq_len) {
                    out_head[static_cast<size_t>(r0) * static_cast<size_t>(out_g) + q0] = Policy::kHeadDim - 2 * s0;
                    out_head[static_cast<size_t>(r0) * static_cast<size_t>(out_g) + q0 + 1] = Policy::kHeadDim - 2 * s1;
                }
                if (r1 < seq_len) {
                    out_head[static_cast<size_t>(r1) * static_cast<size_t>(out_g) + q0] = Policy::kHeadDim - 2 * s2;
                    out_head[static_cast<size_t>(r1) * static_cast<size_t>(out_g) + q0 + 1] = Policy::kHeadDim - 2 * s3;
                }
            }
        }
    }
}
// @section:end attn_bmma_1b_sm80

// @section:begin attn_bmma_1b_swar
template <typename Policy>
__device__ __forceinline__ void attn_bmma_1b_screen_swar_impl(
    const uint32_t* __restrict__ q_b1,
    const uint32_t* __restrict__ k_b1,
    int32_t* __restrict__ out_scores,
    int n_q_heads,
    int n_kv_heads,
    int seq_len
) {
    // Portable SWAR __popc(q ^ k) 1-bit KV coarse pre-filter (all SMs sm_61..sm_121a & head_dim in {64, 128, 256}).
    // Supports optional Split-KV across gridDim.y (disjoint tokens, 0 Stage-2 merge!) & batch across gridDim.z.
    constexpr int kHeadDim = Policy::kHeadDim;
    constexpr int kU32PerHead = kHeadDim / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int q_head = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int n_splits = static_cast<int>(gridDim.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (q_head >= n_q_heads || split_idx >= n_splits) {
        return;
    }

    const AttnKvHeadIdx hi = attn_kv_head_idx(batch_idx, q_head, n_q_heads, n_kv_heads);
    const int bh = hi.bh;
    const int bkv = hi.bkv;

    const int tok_per_split = (seq_len + n_splits - 1) / n_splits;
    const int tok_start = split_idx * tok_per_split;
    const int tok_end = min(seq_len, tok_start + tok_per_split);
    if (tok_start >= tok_end) {
        return;
    }

    uint32_t qb[kU32PerHead];
#pragma unroll
    for (int w = 0; w < kU32PerHead; ++w) {
        qb[w] = q_b1[static_cast<size_t>(bh) * kU32PerHead + w];
    }

    // Coalesced [b, kv_head, word, seq_len] bit-plane layout: adjacent threads read adjacent tokens (1.0x coalesced!).
    const uint32_t* k_head = k_b1 + static_cast<size_t>(bkv) * static_cast<size_t>(kU32PerHead) * static_cast<size_t>(seq_len);
    int32_t* out_row = out_scores + static_cast<size_t>(bh) * static_cast<size_t>(seq_len);
    const int iters = ((tok_end - tok_start) + Policy::kThreads - 1) / Policy::kThreads;

    for (int it = 0; it < iters; ++it) {
        const int tok = tok_start + it * Policy::kThreads + tid;
        if (tok < tok_end) {
            int32_t hamming = 0;
#pragma unroll
            for (int w = 0; w < kU32PerHead; ++w) {
                const uint32_t kw = ldg_ef_u32(k_head + static_cast<size_t>(w) * static_cast<size_t>(seq_len) + tok);
                hamming += __popc(qb[w] ^ kw);
            }
            out_row[tok] = kHeadDim - 2 * hamming;
        }
    }
}
// @section:end attn_bmma_1b_swar

}  // namespace gpu_triage_cg
