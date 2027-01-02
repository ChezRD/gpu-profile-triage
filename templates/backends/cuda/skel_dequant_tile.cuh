#pragma once
// Universal streaming slab dequantizer (--op dequant_tile) covering T0..T6 into coalesced float4 slabs.
// Reuses existing @section/@prim decoders (0 clones, 0 LDG.E.U8, 0 STG.E.U8, 0 SMEM, <= 64 REG, 0 B stack).

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin dequant_tile_core
template <typename Policy, typename RowDec>
__device__ __forceinline__ void dequant_tile_run(
    const uint8_t* __restrict__ w_raw,
    const void* __restrict__ w_scales,
    const void* __restrict__ w_aux,
    const uint32_t* __restrict__ g_lut,
    // FP32_BOUNDARY(reason=host_boundary, proof=Streaming slab dequant FP32 float4 output [slab_rows, k_cols]; 16*slab_rows*(k_cols/4) bytes)
    float4* __restrict__ dst_f4,
    int row_offset,
    int slab_rows,
    int k_cols
) {
    const int r_local = static_cast<int>(blockIdx.x);
    if (r_local >= slab_rows) {
        return;
    }
    const int row = row_offset + r_local;
    const int k_f4 = k_cols >> 2;
    float4* out_row = dst_f4 + static_cast<size_t>(r_local) * static_cast<size_t>(k_f4);
    for (int c4 = static_cast<int>(threadIdx.x); c4 < k_f4; c4 += Policy::kThreads) {
        out_row[c4] = RowDec::decode4(w_raw, w_scales, w_aux, g_lut, row, c4, k_cols);
    }
}

// @section:end dequant_tile_core

// @section:begin dequant_t1_fp8_helper
__device__ __forceinline__ float4 dequant_fp8x4_scaled(uint32_t w, float sc) {
    return make_float4(
        e4m3fn_byte_to_f32(w & 0xFFu) * sc,
        e4m3fn_byte_to_f32((w >> 8u) & 0xFFu) * sc,
        e4m3fn_byte_to_f32((w >> 16u) & 0xFFu) * sc,
        e4m3fn_byte_to_f32((w >> 24u) & 0xFFu) * sc
    );
}
// @section:end dequant_t1_fp8_helper

// @section:begin dequant_t0_fp16_bf16
template <bool kIsBf16>
struct DequantFp16Bf16 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const uint2 u = reinterpret_cast<const uint2*>(w_raw)[static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 2) + c4];
        const uint16_t h0 = static_cast<uint16_t>(u.x & 0xFFFFu);
        const uint16_t h1 = static_cast<uint16_t>(u.x >> 16u);
        const uint16_t h2 = static_cast<uint16_t>(u.y & 0xFFFFu);
        const uint16_t h3 = static_cast<uint16_t>(u.y >> 16u);
        if constexpr (kIsBf16) {
            return make_float4(bf16_bits_to_f32(h0), bf16_bits_to_f32(h1), bf16_bits_to_f32(h2), bf16_bits_to_f32(h3));
        } else {
            return make_float4(f16_bits_to_f32(h0), f16_bits_to_f32(h1), f16_bits_to_f32(h2), f16_bits_to_f32(h3));
        }
    }
};
// @section:end dequant_t0_fp16_bf16

// @section:begin dequant_t1_fp8_b128
struct DequantFp8E4m3B128 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const uint32_t w = reinterpret_cast<const uint32_t*>(w_raw)[static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 2) + c4];
        const float sc = Fp8ScB128F32::load_gemv(w_scales, static_cast<size_t>(row), k_cols, c4);
        return dequant_fp8x4_scaled(w, sc);
    }
};
// @section:end dequant_t1_fp8_b128

// @section:begin dequant_t1_mxfp8
struct DequantMxfp8 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const uint32_t w = reinterpret_cast<const uint32_t*>(w_raw)[static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 2) + c4];
        const float sc = Fp8ScB32E8m0::load_gemv(w_scales, static_cast<size_t>(row), k_cols, c4);
        return dequant_fp8x4_scaled(w, sc);
    }
};
// @section:end dequant_t1_mxfp8

// @section:begin dequant_t1_int8_row
struct DequantInt8Row {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const uint32_t w = reinterpret_cast<const uint32_t*>(w_raw)[static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 2) + c4];
        const float sc = reinterpret_cast<const float*>(w_scales)[row];
        return dequant_i8x4_to_f32x4(w, sc);
    }
};
// @section:end dequant_t1_int8_row

// @section:begin dequant_stream_blk
template <int kBlkBytes, bool kIsQ80>
struct DequantStreamBlk {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const int n_blk = k_cols >> 5;
        const int blk = c4 >> 3;
        const int sub = c4 & 7;
        const size_t blk_off = (static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(blk)) * static_cast<size_t>(kBlkBytes);
        if constexpr (kIsQ80) {
            const uint8_t* bp = w_raw + blk_off;
            return dequant_i8x4_to_f32x4(load_u32_2b(bp + 2 + sub * 4), f16_bits_to_f32(load_u16_2b(bp)));
        } else {
            const uint32_t eb_w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_raw + (blk_off & ~size_t(3))));
            const float d = e8m0_to_f32(static_cast<uint8_t>((eb_w >> (static_cast<uint32_t>(blk_off & 3u) << 3u)) & 0xFFu)) * 0.125f;
            const size_t q_off = blk_off + 1u + static_cast<size_t>(sub) * 3u;
            const size_t q_al = q_off & ~size_t(3);
            const uint32_t q_rem = static_cast<uint32_t>(q_off & 3u);
            const uint32_t q_w0 = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_raw + q_al));
            const uint32_t q_w1 = (q_rem >= 2u) ? ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_raw + q_al + 4u)) : 0u;
            const uint32_t b24 = ((q_rem == 0u) ? q_w0 : __funnelshift_r(q_w0, q_w1, q_rem << 3u)) & 0xFFFFFFu;
            return dequant_i8x4_to_f32x4(pack_e2m3x4_s8_swar(b24), d);
        }
    }
};
// @section:end dequant_stream_blk

// @section:begin dequant_t3_nvfp4
struct DequantNvfp4 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void* w_aux, const uint32_t*, int row, int c4, int k_cols
    ) {
        // block_nvfp4: 64 elems = 36 B (d[4] UE4M3 per-16 + qs[32] where qs[8*s+j] holds 16*s+j lo, 16*s+j+8 hi).
        const int n_blk = k_cols >> 6;
        const int blk = c4 >> 4;
        const int s = (c4 >> 2) & 3;
        const int sub = c4 & 3;
        const uint8_t* bp = w_raw + (static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(blk)) * 36u;
        const uint32_t d_word = load_u32_pad4_stream(bp, 0u);
        const float t_sc = (w_aux != nullptr) ? (*reinterpret_cast<const float*>(w_aux)) : 1.0f;
        const float ds = ue4m3_byte_to_f32((d_word >> (s * 8)) & 0xFFu) * t_sc;
        const uint32_t q_raw = load_u32_pad4_stream(bp, static_cast<size_t>(4 + s * 8 + (sub & 1) * 4));
        const uint32_t q = (sub >= 2) ? (q_raw >> 4u) : q_raw;
        return make_float4(
            e2m1_nib_to_f32(q & 0xFu) * ds,
            e2m1_nib_to_f32((q >> 8u) & 0xFu) * ds,
            e2m1_nib_to_f32((q >> 16u) & 0xFu) * ds,
            e2m1_nib_to_f32((q >> 24u) & 0xFu) * ds
        );
    }
};
// @section:end dequant_t3_nvfp4

// @section:begin dequant_k32_4b
template <int kMode>
struct DequantK32FourBit {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void* w_aux, const uint32_t*, int row, int c4, int k_cols
    ) {
        const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 5) + static_cast<size_t>(c4 >> 3);
        const int sub = c4 & 7;
        if constexpr (kMode == 0) {
            const uint32_t qw = reinterpret_cast<const uint32_t*>(w_raw)[blk_idx * 4u + static_cast<size_t>(sub >> 1)];
            const uint32_t sc_word = reinterpret_cast<const uint32_t*>(w_scales)[blk_idx >> 2];
            const float ds = e8m0_to_f32(static_cast<uint8_t>((sc_word >> ((blk_idx & 3u) * 8u)) & 0xFFu)) * 0.5f;
            return dequant_i8x4_to_f32x4(static_cast<uint32_t>(mxfp4_raw4_s8((qw >> ((sub & 1) * 16)) & 0xFFFFu)), ds);
        } else {
            const uint32_t qw = reinterpret_cast<const uint32_t*>(w_raw)[blk_idx * 4u + static_cast<size_t>(sub & 3)];
            const uint32_t sh = (sub >= 4) ? 4u : 0u;
            const float gs = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_scales)[
                (kMode == 1) ? (static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 7) + (c4 >> 5)) : blk_idx
            ]);
            const float rs = (kMode == 1 && w_aux != nullptr) ? f16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_aux)[row]) : 1.0f;
            return dequant_i8x4_to_f32x4(static_cast<uint32_t>(q4_nibbles_to_s8x4(qw, sh)), gs * rs);
        }
    }
};
// @section:end dequant_k32_4b

// @section:begin dequant_gguf_elem
template <typename Codec>
struct DequantGgufElem {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void*, const uint32_t* g_lut, int row, int c4, int k_cols
    ) {
        const int e0 = c4 << 2;
        const int blk = e0 / Codec::kBlockElems;
        const int elem = e0 - blk * Codec::kBlockElems;
        const int n_blk = k_cols / Codec::kBlockElems;
        const uint8_t* bp = w_raw + (static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(blk)) * static_cast<size_t>(Codec::kBlockBytes);
        return make_float4(
            Codec::load_elem(bp, elem, g_lut),
            Codec::load_elem(bp, elem + 1, g_lut),
            Codec::load_elem(bp, elem + 2, g_lut),
            Codec::load_elem(bp, elem + 3, g_lut)
        );
    }
};
// @section:end dequant_gguf_elem

// @section:begin dequant_gguf_u32_q6k
struct DequantQ6KU32 {
    __device__ __forceinline__ static uint32_t rd_byte_u32(const uint8_t* base, size_t off) {
        return (load_u32_pad4_stream(base, off & ~3u) >> static_cast<uint32_t>((off & 3u) * 8u)) & 0xFFu;
    }
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const int e0 = c4 << 2;
        const int blk = e0 >> 8;
        const int r0 = e0 & 255;
        const size_t blk_off = (static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 8) + static_cast<size_t>(blk)) * 210u;
        const float d = f16_bits_to_f32(load_u16_2b(w_raw + blk_off + 208u));
        const int n = r0 >> 7;
        const int rr = r0 & 127;
        const int qg = rr >> 5;
        const int l = rr & 31;
        const float ds = d * static_cast<float>(static_cast<int8_t>(rd_byte_u32(w_raw, blk_off + 192u + static_cast<size_t>((l >> 4) + qg * 2 + n * 8))));
        const uint32_t ql_w = load_u32_pad4_stream(w_raw, blk_off + static_cast<size_t>(n * 64 + (qg & 1) * 32 + l));
        const uint32_t qh_w = load_u32_pad4_stream(w_raw, blk_off + static_cast<size_t>(128 + n * 32 + l));
        const uint32_t lo_sh = (qg >= 2) ? 4u : 0u;
        const uint32_t hi_sh = static_cast<uint32_t>(qg * 2);
        return make_float4(
            ds * static_cast<float>(static_cast<int>(((ql_w >> lo_sh) & 0xFu) | (((qh_w >> hi_sh) & 3u) << 4u)) - 32),
            ds * static_cast<float>(static_cast<int>(((ql_w >> (8u + lo_sh)) & 0xFu) | (((qh_w >> (8u + hi_sh)) & 3u) << 4u)) - 32),
            ds * static_cast<float>(static_cast<int>(((ql_w >> (16u + lo_sh)) & 0xFu) | (((qh_w >> (16u + hi_sh)) & 3u) << 4u)) - 32),
            ds * static_cast<float>(static_cast<int>(((ql_w >> (24u + lo_sh)) & 0xFu) | (((qh_w >> (24u + hi_sh)) & 3u) << 4u)) - 32)
        );
    }
};
// @section:end dequant_gguf_u32_q6k

// @section:begin dequant_gguf_u32_tq10
struct DequantTq10U32 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void*, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const int e0 = c4 << 2;
        const int blk = e0 >> 8;
        const int r0 = e0 & 255;
        const size_t blk_off = (static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 8) + static_cast<size_t>(blk)) * 54u;
        const float d = f16_bits_to_f32(load_u16_2b(w_raw + blk_off + 52u));
        int n_step = 0;
        size_t q_off = 0u;
        if (r0 < 160) {
            n_step = r0 >> 5;
            q_off = static_cast<size_t>(r0 & 31);
        } else if (r0 < 240) {
            const int rem = r0 - 160;
            n_step = rem >> 4;
            q_off = 32u + static_cast<size_t>(rem & 15);
        } else {
            const int rem = r0 - 240;
            n_step = rem >> 2;
            q_off = 48u + static_cast<size_t>(rem & 3);
        }
        const uint32_t qw = load_u32_pad4_stream(w_raw, blk_off + q_off);
        return make_float4(
            gguf_trit_step_dequant(qw & 0xFFu, n_step, d),
            gguf_trit_step_dequant((qw >> 8u) & 0xFFu, n_step, d),
            gguf_trit_step_dequant((qw >> 16u) & 0xFFu, n_step, d),
            gguf_trit_step_dequant((qw >> 24u) & 0xFFu, n_step, d)
        );
    }
};
// @section:end dequant_gguf_u32_tq10

// @section:begin dequant_t4_t6_fitq2
template <typename Fam, int kVec, int kBitsL, int kShiftK, int kWordsCoarse, int kWordsFine, int kFineBits, int kFineScale, int kFineDelta, int kCenter256, uint32_t kUnitHex>
struct DequantFitq2 {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        constexpr int kTileWords = kWordsCoarse + kWordsFine;
        const int n_tk = k_cols >> 4;
        const int tn = row >> 4;
        const int r_in = row & 15;
        const int tk = c4 >> 2;
        const int tg = c4 & 3;
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(w_raw) + (static_cast<size_t>(tn) * static_cast<size_t>(n_tk) + static_cast<size_t>(tk)) * static_cast<size_t>(kTileWords);
        const uint32_t p = fitq2_tile_u8x4<Fam, kVec, kBitsL, kShiftK, kWordsCoarse, kFineBits, kFineScale, kFineDelta, true>(tile, r_in, tg);
        const float unit = __uint_as_float(kUnitHex) * reinterpret_cast<const float*>(w_scales)[row];
        const float c_bias = static_cast<float>(kCenter256) * (1.0f / 256.0f);
        return make_float4(
            (static_cast<float>(p & 0xFFu) - c_bias) * unit,
            (static_cast<float>((p >> 8u) & 0xFFu) - c_bias) * unit,
            (static_cast<float>((p >> 16u) & 0xFFu) - c_bias) * unit,
            (static_cast<float>((p >> 24u) & 0xFFu) - c_bias) * unit
        );
    }
};
// @section:end dequant_t4_t6_fitq2

// @section:begin dequant_t4_t5_exl3_bytesum
template <int kBits>
struct DequantExl3Bytesum {
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t*, int row, int c4, int k_cols
    ) {
        const int n_chunks = k_cols >> 5;
        const int ch = c4 >> 3;
        const int e_base = (c4 & 7) << 2;
        const uint32_t* cw_ptr = reinterpret_cast<const uint32_t*>(w_raw) + (static_cast<size_t>(row) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch)) * static_cast<size_t>(kBits);
        uint32_t cw[kBits];
#pragma unroll
        for (int b = 0; b < kBits; ++b) {
            cw[b] = cw_ptr[b];
        }
        constexpr float kInv = 1.0f / 147.7f;
        constexpr float kBias = -10.39f;
        constexpr float kConst = 1024.0f * kInv + kBias;
        constexpr uint32_t kMask = (1u << kBits) - 1u;
        uint32_t st = static_cast<uint32_t>((ch * 0x9E37u + 0x1357u) & 0xFFFFu);
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int limit = e_base + 4;
        for (int i = 0; i < limit; ++i) {
            const int bit_pos = i * kBits;
            const int w_idx = bit_pos >> 5;
            const uint32_t bo = static_cast<uint32_t>(bit_pos & 31);
            uint32_t lo_w = cw[0];
            uint32_t hi_src = cw[0];
#pragma unroll
            for (int j = 1; j < kBits; ++j) {
                if (w_idx == j) lo_w = cw[j];
                if (w_idx + 1 == j) hi_src = cw[j];
            }
            const uint32_t hi_w = (bo + static_cast<uint32_t>(kBits) > 32u) ? (hi_src << (32u - bo)) : 0u;
            st = ((st << kBits) | (((lo_w >> bo) | hi_w) & kMask)) & 0xFFFFu;
            const uint32_t p = exl3_hash_u32(st);
            if (i >= e_base) {
                const uint32_t q8 = (byte_sum_u8x4(p) + 2u) >> 2u;
                const float v = fmaf(4.0f * kInv, static_cast<float>(q8), kConst);
                const int j = i - e_base;
                if (j == 0) out[0] = v;
                else if (j == 1) out[1] = v;
                else if (j == 2) out[2] = v;
                else out[3] = v;
            }
        }
        const float rs = reinterpret_cast<const float*>(w_scales)[row];
        return make_float4(out[0] * rs, out[1] * rs, out[2] * rs, out[3] * rs);
    }
};
// @section:end dequant_t4_t5_exl3_bytesum

// @section:begin dequant_t4_vdict_sym64
struct DequantVdictSym6412b {
    struct LdPlain {
        __device__ __forceinline__ static uint32_t ld(const uint32_t* p) { return *p; }
    };
    __device__ __forceinline__ static float4 decode4(
        const uint8_t* w_raw, const void* w_scales, const void*, const uint32_t* g_lut, int row, int c4, int k_cols
    ) {
        const int g_idx = c4 >> 3;
        const int tg = (c4 >> 1) & 3;
        const bool lo_half = (c4 & 1) == 0;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_raw) + static_cast<size_t>(row) * static_cast<size_t>(k_cols >> 5) * 3u;
        uint32_t s8_lo = 0u, s8_hi = 0u;
        (void)VDictDict4dSym6412b::load_k32_s8<LdPlain>(w32, g_lut, nullptr, row, k_cols, g_idx, tg, s8_lo, s8_hi);
        const float rs = (w_scales != nullptr) ? reinterpret_cast<const float*>(w_scales)[row] : 1.0f;
        return dequant_i8x4_to_f32x4(lo_half ? s8_lo : s8_hi, rs);
    }
};
// @section:end dequant_t4_vdict_sym64

}  // namespace gpu_triage_cg
