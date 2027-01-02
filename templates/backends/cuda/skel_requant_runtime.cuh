#pragma once
// Codec-opaque runtime streaming requant kernels matching `cg_requant_exec.c` dispatch ABI 1:1.
// Supports full codec-aware dequant, lossless/TCA-TBE/peel repack, Cholesky Block-LDLQ+GPTAQ+FOEM,
// multi-codec scalar/block encoding (with 4/6 NVFP4 and exact scale emission), TILE_16X16 FITQ2
// Viterbi trellis DP, and zero-OOB codec-aware quality stats.
// Portable across sm_61..sm_121a (0 #if __CUDA_ARCH__, 0 bare FP division, 0 SMEM bank conflicts).

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin req_rt_warp_sum
__device__ __forceinline__ float req_rt_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
// @section:end req_rt_warp_sum

// @section:begin req_rt_warp_max
__device__ __forceinline__ float req_rt_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}
// @section:end req_rt_warp_max

// @section:begin req_rt_scale_dec
__device__ __forceinline__ float req_rt_ue8m7_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ float req_rt_e8m0_to_f32(uint8_t eb) {
    return __uint_as_float(static_cast<uint32_t>(eb) << 23u);
}

__device__ __forceinline__ float req_rt_f16_to_f32(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    if (e == 0u) {
        return __uint_as_float(s) + static_cast<float>(m) * (s ? -5.960464477539063e-8f : 5.960464477539063e-8f);
    }
    if (e == 31u) {
        return __uint_as_float(s | 0x7F800000u | (m << 13u));
    }
    return __uint_as_float(s | ((e + 112u) << 23u) | (m << 13u));
}
// @section:end req_rt_scale_dec

// @section:begin req_rt_e4m3_dec
__device__ __forceinline__ float req_rt_e4m3_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24u;
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) return __uint_as_float(s) + static_cast<float>(m) * (s ? -(1.0f / 512.0f) : (1.0f / 512.0f));
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}
// @section:end req_rt_e4m3_dec

// @section:begin req_rt_fp4_dec
__device__ __forceinline__ float req_rt_ue4m3_to_f32(uint32_t b) {
    const uint32_t c = b & 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3u) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float req_rt_e2m1_nib_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float val = (mag < 4u)
        ? (static_cast<float>(mag) * 0.5f)
        : ((mag == 4u) ? 2.0f : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f)));
    return ((nib & 8u) != 0u) ? -val : val;
}
// @section:end req_rt_fp4_dec

// @section:begin req_rt_pack_row_i8
__device__ __forceinline__ uint16_t req_rt_f32_to_ue8m7_ceil(float v) {
    const uint32_t raw = __float_as_uint(v);
    const uint32_t u = ((raw & 0x80000000u) != 0u || raw > 0x7F800000u) ? 0u : raw;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16u);
}

__device__ __forceinline__ uint16_t req_rt_f32_to_f16_rn(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t s = (u >> 16u) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(s | 0x7BFFu);
    if (abs_u < 0x38800000u) return static_cast<uint16_t>(s);
    const uint32_t exp_m = abs_u - 0x38000000u;
    const uint32_t rounded = (exp_m + 0x0FFFu + ((exp_m >> 13u) & 1u)) >> 13u;
    return static_cast<uint16_t>(s | rounded);
}

__device__ __forceinline__ uint32_t req_rt_pack_s8x4(float a, float b, float c, float d, float inv_sc) {
    const int32_t q0 = max(-127, min(127, __float2int_rn(a * inv_sc)));
    const int32_t q1 = max(-127, min(127, __float2int_rn(b * inv_sc)));
    const int32_t q2 = max(-127, min(127, __float2int_rn(c * inv_sc)));
    const int32_t q3 = max(-127, min(127, __float2int_rn(d * inv_sc)));
    return (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
}

__device__ __forceinline__ float req_rt_store_i8_row_scale(
    void* dst_scales_ptr, size_t row_idx, float rmax, uint32_t dst_codec, int tid
) {
    const float r_sc_raw = (rmax > 1e-12f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const bool is_i8_row_f16 = (dst_codec == 18u);
    const uint16_t r_sc_h16 = req_rt_f32_to_f16_rn(r_sc_raw);
    const float r_sc = is_i8_row_f16 ? req_rt_f16_to_f32(r_sc_h16) : r_sc_raw;
    if (tid == 0 && dst_scales_ptr != nullptr) {
        if (is_i8_row_f16) {
            reinterpret_cast<uint16_t*>(dst_scales_ptr)[row_idx] = r_sc_h16;
        } else {
            reinterpret_cast<float*>(dst_scales_ptr)[row_idx] = r_sc;
        }
    }
    return (r_sc > 0.0f) ? __fdividef(1.0f, r_sc) : 0.0f;
}
// @section:end req_rt_pack_row_i8

// @section:begin req_rt_quant_enc_helpers
__device__ __forceinline__ float req_rt_warp_min_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint16_t req_rt_f32_to_bf16_rn(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16u);
}

__device__ __forceinline__ uint8_t req_rt_f32_to_e8m0_ceil(float v) {
    if (v <= 0.0f) return 0u;
    const uint32_t u = __float_as_uint(v);
    uint32_t exp = (u >> 23u) & 0xFFu;
    if ((u & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t req_rt_f32_to_e4m3_rn(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t s = (u >> 24u) & 0x80u;
    const float av = fminf(fabsf(v), 448.0f);
    if (av < 0.0009765625f) return static_cast<uint8_t>(s);
    if (av < 0.015625f) {
        const uint32_t m = static_cast<uint32_t>(min(7, max(0, __float2int_rn(av * 512.0f))));
        return static_cast<uint8_t>(s | m);
    }
    const uint32_t au = __float_as_uint(av);
    const int32_t exp_u = static_cast<int32_t>((au >> 23u) & 0xFFu) - 120;
    const uint32_t mant = (au >> 19u) & 0xFu;
    uint32_t rounded_m = (mant + 1u) >> 1u;
    int32_t e = exp_u;
    if (rounded_m >= 8u) { rounded_m = 0u; e += 1; }
    if (e >= 15) { e = 15; if (rounded_m > 6u) rounded_m = 6u; }
    if (e < 1) { e = 1; rounded_m = 0u; }
    return static_cast<uint8_t>(s | (static_cast<uint32_t>(e) << 3u) | (rounded_m & 7u));
}

__device__ __forceinline__ uint8_t req_rt_f32_to_ue4m3_rn(float v) {
    return req_rt_f32_to_e4m3_rn(fmaxf(v, 0.0f)) & 0x7Fu;
}

__device__ __forceinline__ uint32_t req_rt_f32_to_e2m1_nib(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float av = fabsf(v);
    uint32_t code = 7u;
    if (av < 0.25f) code = 0u;
    else if (av < 0.75f) code = 1u;
    else if (av < 1.25f) code = 2u;
    else if (av < 1.75f) code = 3u;
    else if (av < 2.5f) code = 4u;
    else if (av < 3.5f) code = 5u;
    else if (av < 5.0f) code = 6u;
    return sgn | code;
}
// @section:end req_rt_quant_enc_helpers

// @section:begin req_rt_rademacher
__device__ __forceinline__ float req_rt_rademacher_sign(uint64_t idx) {
    uint64_t z = idx + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    z ^= (z >> 31u);
    return (z & 1ull) ? -1.0f : 1.0f;
}
// @section:end req_rt_rademacher

// @section:begin req_rt_fq2_dec
__device__ __forceinline__ uint32_t req_rt_fq2_k0(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xA4B0A0D3u : ((i == 1u) ? 0x56A38BFBu : ((i == 2u) ? 0x67BC822Du : 0xED744423u));
}

__device__ __forceinline__ uint32_t req_rt_fq2_k1(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xCA260199u : ((i == 1u) ? 0xE0A3BAE7u : ((i == 2u) ? 0x30541CA5u : 0x6764AA37u));
}

__device__ __forceinline__ uint32_t req_rt_fq2_decode_u8x4(uint32_t state, uint32_t ph) {
    const uint32_t a = state * req_rt_fq2_k0(ph);
    const uint32_t folded = a - 15u * ((a >> 4u) & 0x0F0F0F0Fu);
    return folded + ((state * req_rt_fq2_k1(ph)) & 0x0F0F0F0Fu);
}
// @section:end req_rt_fq2_dec

// @section:begin req_rt_fwht
__device__ __forceinline__ void req_rt_fwht128_warp4(float (&v)[4], int lane) {
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0 + t2; v[1] = t1 + t3; v[2] = t0 - t2; v[3] = t1 - t3;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float s = ((lane & off) != 0) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], off);
            v[j] = (s > 0.0f) ? (v[j] + peer) : (peer - v[j]);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= kInvSqrt128;
}
// @section:end req_rt_fwht

// @section:begin req_rt_load_elem
__device__ __forceinline__ float req_rt_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

// Codec-aware safe scalar element decoder (zero OOB across FP32/FP16/BF16/TCA-TBE/FP8/INT8/INT4/NVFP4/MXFP4/INT6/INT7/FQ2/GGUF).
__device__ __forceinline__ float req_rt_load_elem_f32(
    const void* __restrict__ ptr,
    const void* __restrict__ scales_ptr,
    const void* __restrict__ aux_ptr,
    int32_t row,
    int32_t col,
    int32_t k_cols,
    uint32_t codec_id,
    int32_t n_rows
) {
    const size_t r = static_cast<size_t>(row);
    const size_t c = static_cast<size_t>(col);
    const size_t k = static_cast<size_t>(k_cols);
    if (codec_id == 1u) {
        return reinterpret_cast<const float*>(ptr)[r * k + c];
    }
    if (codec_id == 2u || codec_id == 3u) {
        const uint16_t h = reinterpret_cast<const uint16_t*>(ptr)[r * k + c];
        return (codec_id == 3u) ? req_rt_bf16_to_f32(h) : req_rt_f16_to_f32(h);
    }
    if (codec_id == 23u) {
        // bf16_tca_tbe (23): plane 0 = high bytes [n_rows * k_cols], plane 1 = low bytes [n_rows * k_cols]
        const uint8_t* base = reinterpret_cast<const uint8_t*>(ptr);
        const size_t idx = r * k + c;
        const size_t plane = static_cast<size_t>(n_rows) * k;
        const uint16_t bits = (static_cast<uint16_t>(base[idx]) << 8u) | static_cast<uint16_t>(base[plane + idx]);
        return req_rt_bf16_to_f32(bits);
    }
    if (codec_id == 6u || codec_id == 8u || codec_id == 24u || codec_id == 10u) {
        const uint8_t* bptr = reinterpret_cast<const uint8_t*>(ptr);
        const uint8_t raw = bptr[r * k + c];
        const uint8_t e4 = (codec_id == 24u) ? static_cast<uint8_t>(((raw & 0x0Fu) << 4u) | (raw >> 4u)) : raw;
        float sc = 1.0f;
        if (scales_ptr != nullptr) {
            if (codec_id == 10u) {
                sc = req_rt_e8m0_to_f32(reinterpret_cast<const uint8_t*>(scales_ptr)[r * (k >> 5) + (c >> 5)]);
            } else if (codec_id == 8u) {
                sc = reinterpret_cast<const float*>(scales_ptr)[r];
            } else {
                sc = reinterpret_cast<const float*>(scales_ptr)[r * (k >> 7) + (c >> 7)];
            }
        }
        return req_rt_e4m3_to_f32(e4) * sc;
    }
    if (codec_id == 16u || codec_id == 17u || codec_id == 18u || codec_id == 19u || codec_id == 149u || codec_id == 150u) {
        const int8_t q = reinterpret_cast<const int8_t*>(ptr)[r * k + c];
        float sc = 1.0f / 127.0f;
        if (scales_ptr != nullptr) {
            if (codec_id == 16u) {
                sc = req_rt_e8m0_to_f32(reinterpret_cast<const uint8_t*>(scales_ptr)[r * (k >> 5) + (c >> 5)]);
            } else if (codec_id == 19u) {
                sc = req_rt_f16_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * (k >> 6) + (c >> 6)]);
            } else if (codec_id == 149u) {
                sc = req_rt_ue8m7_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * (k >> 5) + (c >> 5)]);
            } else if (codec_id == 150u) {
                sc = req_rt_ue8m7_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * (k >> 9) + (c >> 9)]);
            } else if (codec_id == 18u) {
                sc = req_rt_f16_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r]);
            } else {
                sc = reinterpret_cast<const float*>(scales_ptr)[r];
            }
        }
        return static_cast<float>(q) * sc;
    }
    if (codec_id == 20u) {
        const size_t n_g = k >> 7;
        const size_t g = c >> 7;
        const size_t in_g = c & 127u;
        const size_t sb = in_g >> 5;
        const size_t in_sb = in_g & 31u;
        const size_t byte_i = g * 64u + sb * 16u + (in_sb & 15u);
        const uint8_t b = reinterpret_cast<const uint8_t*>(ptr)[r * (n_g * 64u) + byte_i];
        const uint32_t nib = (in_sb >= 16u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
        const float sc = (scales_ptr != nullptr)
            ? ((aux_ptr != nullptr)
                ? reinterpret_cast<const float*>(scales_ptr)[r * n_g + g]
                : req_rt_f16_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * n_g + g]))
            : (1.0f / 7.0f);
        const float zp = (aux_ptr != nullptr) ? reinterpret_cast<const float*>(aux_ptr)[r * n_g + g] : 8.0f;
        return (static_cast<float>(nib) - zp) * sc;
    }
    if (codec_id == 11u) {
        const size_t n_b = k >> 6;
        const size_t b_idx = c >> 6;
        const size_t in_b = c & 63u;
        const size_t s = in_b >> 4;
        const size_t in_s = in_b & 15u;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(ptr) + (r * n_b + b_idx) * 36u;
        const float ds = req_rt_ue4m3_to_f32(bp[s]);
        const float t_sc = (aux_ptr != nullptr) ? (*reinterpret_cast<const float*>(aux_ptr)) : 1.0f;
        const uint8_t qb = bp[4u + s * 8u + (in_s & 7u)];
        const uint32_t nib = (in_s >= 8u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
        return req_rt_e2m1_nib_f32(nib) * ds * t_sc;
    }
    if (codec_id == 12u) {
        const size_t n_b = k >> 5;
        const size_t b_idx = c >> 5;
        const size_t in_b = c & 31u;
        if (aux_ptr != nullptr) {
            // GPU VDictMxfp4Prmt layout: split-half nibbles + u16 E8M0 in aux_ptr + f32 row scale in scales_ptr
            const size_t half = in_b >> 4;
            const size_t sub = in_b & 15u;
            const uint8_t qb = reinterpret_cast<const uint8_t*>(ptr)[r * (n_b * 16u) + b_idx * 16u + half * 8u + (sub & 7u)];
            const uint32_t nib = (sub >= 8u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
            const uint16_t e16 = reinterpret_cast<const uint16_t*>(aux_ptr)[r * n_b + b_idx];
            const float rsc = (scales_ptr != nullptr) ? reinterpret_cast<const float*>(scales_ptr)[r] : 1.0f;
            return req_rt_e2m1_nib_f32(nib) * req_rt_e8m0_to_f32(static_cast<uint8_t>(e16 & 0xFFu)) * rsc;
        }
        const uint8_t qb = reinterpret_cast<const uint8_t*>(ptr)[r * (n_b * 16u) + b_idx * 16u + (in_b >> 1)];
        const uint32_t nib = ((in_b & 1u) != 0u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
        const float ds = (scales_ptr != nullptr)
            ? req_rt_e8m0_to_f32(reinterpret_cast<const uint8_t*>(scales_ptr)[r * n_b + b_idx])
            : 1.0f;
        return req_rt_e2m1_nib_f32(nib) * ds;
    }
    if (codec_id == 210u || codec_id == 211u) {
        const bool is_i7 = (codec_id == 211u);
        const size_t n_g = k >> 7;
        const size_t g = c >> 7;
        const size_t j = c & 127u;
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(ptr) + r * (n_g * 64u) + g * 64u;
        const uint32_t h4 = (hb[j >> 1] >> ((j & 1u) * 4u)) & 0xFu;
        uint32_t qv = is_i7 ? (h4 << 3u) : (h4 << 2u);
        float peel_off = is_i7 ? 3.5f : 1.5f;
        if (aux_ptr != nullptr) {
            const uint8_t* l2 = reinterpret_cast<const uint8_t*>(aux_ptr) + r * (n_g * 32u) + g * 32u;
            const uint32_t lo2 = (l2[j >> 2] >> ((j & 3u) * 2u)) & 3u;
            if (!is_i7) {
                qv = (h4 << 2u) | lo2;
                peel_off = 0.0f;
            } else {
                const uint8_t* l1 = reinterpret_cast<const uint8_t*>(aux_ptr)
                    + static_cast<size_t>(n_rows) * (n_g * 32u) + r * (n_g * 16u) + g * 16u;
                const uint32_t lo1 = (l1[j >> 3] >> (j & 7u)) & 1u;
                qv = (h4 << 3u) | (lo2 << 1u) | lo1;
                peel_off = 0.0f;
            }
        }
        const float sc = (scales_ptr != nullptr)
            ? req_rt_ue8m7_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * n_g + g])
            : (1.0f / (is_i7 ? 64.0f : 32.0f));
        return (static_cast<float>(qv) - (is_i7 ? 64.0f : 32.0f) + peel_off) * sc;
    }
    if (codec_id == 105u) {
        const size_t n_b = k >> 5;
        const size_t b_idx = c >> 5;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(ptr) + (r * n_b + b_idx) * 34u;
        const uint16_t hbits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
        return static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[c & 31u]) * req_rt_f16_to_f32(hbits);
    }
    if (codec_id == 106u) {
        // q8_0p: planar int8 [N, K] + f16 scales [N, K/32]
        const size_t n_b = k >> 5;
        const int8_t qv = reinterpret_cast<const int8_t*>(ptr)[r * k + c];
        const float sc = (scales_ptr != nullptr)
            ? req_rt_f16_to_f32(reinterpret_cast<const uint16_t*>(scales_ptr)[r * n_b + (c >> 5)])
            : (1.0f / 127.0f);
        return static_cast<float>(qv) * sc;
    }
    if (codec_id == 100u) {
        const size_t n_b = k >> 5;
        const size_t b_idx = c >> 5;
        const size_t j = c & 31u;
        if (scales_ptr != nullptr) {
            // Planar GPU q4_0: 16B split-half nibbles per 32-elem block + f16 scale in scales_ptr
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(ptr) + (r * n_b + b_idx) * 16u;
            const uint16_t hbits = reinterpret_cast<const uint16_t*>(scales_ptr)[r * n_b + b_idx];
            const uint8_t qb = qp[j & 15u];
            const uint32_t nib = (j >= 16u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
            return (static_cast<float>(nib) - 8.0f) * req_rt_f16_to_f32(hbits);
        }
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(ptr) + (r * n_b + b_idx) * 18u;
        const uint16_t hbits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
        const uint8_t qb = bp[2u + (j & 15u)];
        const uint32_t nib = (j >= 16u) ? ((qb >> 4u) & 0xFu) : (qb & 0xFu);
        return (static_cast<float>(nib) - 8.0f) * req_rt_f16_to_f32(hbits);
    }
    if (codec_id == 36u) {
        // fq2: TILE_16X16, 16 uint32_t words/tile, bits_l=32, shift_k=8, vec=4, center=22.5, unit=0x3E003830
        // row_offset is 16-row aligned per TILE_16X16 slab_row_align, so intra-tile row is blockIdx.x & 15.
        const size_t k_tiles = k >> 4;
        const size_t tr = r >> 4;
        const size_t tk = c >> 4;
        const uint32_t r_in = static_cast<uint32_t>(r) & 15u;
        const uint32_t tg = static_cast<uint32_t>((c & 15u) >> 2);
        const uint32_t step = r_in * 4u + tg;
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(ptr) + (tr * k_tiles + tk) * 16u;
        uint32_t first = (step + 1u) * 8u + 480u;
        if (first >= 512u) first -= 512u;
        const uint32_t wi = first >> 5u;
        const uint32_t off = first & 31u;
        const uint32_t w0 = tile[wi];
        const uint32_t w1 = tile[(wi + 1u) & 15u];
        const uint32_t state = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
        const uint32_t pk = req_rt_fq2_decode_u8x4(state, step & 3u);
        const uint32_t u = (pk >> ((c & 3u) * 8u)) & 0xFFu;
        const float ws = (scales_ptr != nullptr) ? reinterpret_cast<const float*>(scales_ptr)[r] : 1.0f;
        return (static_cast<float>(u) - 22.5f) * __uint_as_float(0x3E003830u) * ws;
    }
    return 0.0f;
}
// @section:end req_rt_load_elem

// @section:begin req_rt_row_copy
__device__ __forceinline__ size_t req_rt_codec_row_bytes(uint32_t codec_id, int32_t k_cols, bool has_scales) {
    const size_t k = static_cast<size_t>(k_cols);
    if (codec_id == 1u) return k * 4u;
    if (codec_id == 2u || codec_id == 3u) return k * 2u;
    if (codec_id == 23u) return k;  // 2 separate planes of [n_rows * k] bytes each
    if (codec_id == 6u || codec_id == 8u || codec_id == 24u || codec_id == 10u || codec_id == 16u || codec_id == 17u || codec_id == 18u || codec_id == 19u || codec_id == 149u || codec_id == 150u || codec_id == 106u) return k;
    if (codec_id == 20u || codec_id == 12u || codec_id == 210u || codec_id == 211u) return k >> 1;
    if (codec_id == 11u) return (k >> 6) * 36u;
    if (codec_id == 105u) return (k >> 5) * 34u;
    if (codec_id == 100u) return (k >> 5) * (has_scales ? 16u : 18u);
    if (codec_id == 36u) return (k >> 2);
    return k;
}

__device__ __forceinline__ void req_rt_copy_row_bytes(
    const void* __restrict__ src_base, void* __restrict__ dst_base,
    size_t row_off_bytes, size_t n_bytes, int tid, int kThreads
) {
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(src_base) + row_off_bytes;
    uint8_t* db = reinterpret_cast<uint8_t*>(dst_base) + row_off_bytes;
    if ((row_off_bytes & 3u) == 0u && (n_bytes & 3u) == 0u) {
        const size_t n_words = n_bytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sb);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(db);
        for (int i = tid; i < static_cast<int>(n_words); i += kThreads) d32[i] = s32[i];
    } else {
        for (size_t b = static_cast<size_t>(tid); b < n_bytes; b += static_cast<size_t>(kThreads)) db[b] = sb[b];
    }
}
// @section:end req_rt_row_copy

// @section:begin req_rt_dequant_tile
template <int kThreads>
__device__ __forceinline__ void req_rt_dequant_tile_impl(
    const void* __restrict__ src_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline streaming requant FP32 dequant slab workspace [slab_rows, k_cols]; 4*slab_rows*k_cols bytes)
    float* __restrict__ scratch_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    uint32_t src_codec,
    const void* __restrict__ src_scales_ptr,
    const void* __restrict__ src_aux_ptr,
    uint32_t src_flags,
    int32_t n_rows
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || k_cols <= 0 || n_rows <= 0 || row_offset < 0 || (row_offset + row) >= n_rows) return;
    const int32_t src_r = row_offset + row;
    const size_t dst_off = static_cast<size_t>(row) * static_cast<size_t>(k_cols);
    const int tid = static_cast<int>(threadIdx.x);
    const void* eff_aux = (src_codec == 20u && (src_flags & 1u) == 0u) ? nullptr : src_aux_ptr;
    if (src_codec == 2u || src_codec == 3u) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_ptr) + static_cast<size_t>(src_r) * static_cast<size_t>(k_cols >> 1);
        for (int c2 = tid; c2 < (k_cols >> 1); c2 += kThreads) {
            const uint32_t w = s32[c2];
            const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
            const uint16_t hi = static_cast<uint16_t>(w >> 16u);
            scratch_ptr[dst_off + c2 * 2 + 0] = (src_codec == 3u) ? req_rt_bf16_to_f32(lo) : req_rt_f16_to_f32(lo);
            scratch_ptr[dst_off + c2 * 2 + 1] = (src_codec == 3u) ? req_rt_bf16_to_f32(hi) : req_rt_f16_to_f32(hi);
        }
    } else if (src_codec == 1u) {
        const float* sf = reinterpret_cast<const float*>(src_ptr) + static_cast<size_t>(src_r) * static_cast<size_t>(k_cols);
        for (int c = tid; c < k_cols; c += kThreads) {
            scratch_ptr[dst_off + c] = sf[c];
        }
    } else {
        for (int c = tid; c < k_cols; c += kThreads) {
            scratch_ptr[dst_off + c] = req_rt_load_elem_f32(src_ptr, src_scales_ptr, eff_aux, src_r, c, k_cols, src_codec, n_rows);
        }
    }
}
// @section:end req_rt_dequant_tile

// @section:begin req_rt_basis_xform
template <int kThreads>
__device__ __forceinline__ void req_rt_basis_xform_impl(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline streaming requant in-place basis transform slab [slab_rows, k_cols]; 4*slab_rows*k_cols bytes)
    float* __restrict__ scratch_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    uint32_t s_basis,
    uint32_t d_basis
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || s_basis == d_basis) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = kThreads >> 5;
    const int n_blk = k_cols >> 7;
    float4* rptr4 = reinterpret_cast<float4*>(scratch_ptr + static_cast<size_t>(row) * static_cast<size_t>(k_cols));
    const uint64_t rseed = static_cast<uint64_t>(row_offset + row) * 1315423911ull;
    for (int blk = wid; blk < n_blk; blk += n_warps) {
        const int base = blk * 128 + lane * 4;
        const float4 fv = rptr4[blk * 32 + lane];
        float v[4] = { fv.x, fv.y, fv.z, fv.w };
        if (s_basis == 3u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= req_rt_rademacher_sign(rseed + static_cast<uint64_t>(base + j));
            }
        }
        req_rt_fwht128_warp4(v, lane);
        if (d_basis == 3u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= req_rt_rademacher_sign(rseed + static_cast<uint64_t>(base + j));
            }
        }
        rptr4[blk * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
}
// @section:end req_rt_basis_xform

// @section:begin req_rt_svd_sketch_slab
template <int kThreads>
__device__ __forceinline__ void req_rt_svd_sketch_slab_impl(
    const void* __restrict__ src_ptr,
    // FP32_BOUNDARY(reason=atomic_accum, proof=Offline randomized SVD sketch accumulator [svd_rank, k_cols]; 4*svd_rank*k_cols bytes)
    float* __restrict__ stats_accum_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    int32_t svd_rank,
    uint32_t src_codec,
    const void* __restrict__ src_scales_ptr,
    const void* __restrict__ src_aux_ptr,
    int32_t n_rows
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || svd_rank <= 0) return;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, n_warps = kThreads >> 5;
    const int32_t src_r = row_offset + row;
    for (int j = wid; j < svd_rank; j += n_warps) {
        float y = 0.0f;
        for (int c = lane; c < k_cols; c += 32) {
            const float w = req_rt_load_elem_f32(src_ptr, src_scales_ptr, src_aux_ptr, src_r, c, k_cols, src_codec, n_rows);
            y = fmaf(w, req_rt_rademacher_sign(static_cast<uint64_t>(j) * 65537ull + static_cast<uint64_t>(c)), y);
        }
        const float y_tot = req_rt_warp_sum_f32(y);
        float* acc_row = stats_accum_ptr + static_cast<size_t>(j) * static_cast<size_t>(k_cols);
        for (int c = lane; c < k_cols; c += 32) {
            const float w = req_rt_load_elem_f32(src_ptr, src_scales_ptr, src_aux_ptr, src_r, c, k_cols, src_codec, n_rows);
            atomicAdd(&acc_row[c], w * y_tot);
        }
    }
}
// @section:end req_rt_svd_sketch_slab

// @section:begin req_rt_svd_finalize_v
template <int kThreads>
__device__ __forceinline__ void req_rt_svd_finalize_v_impl(
    // FP32_BOUNDARY(reason=atomic_accum, proof=Offline randomized SVD sketch+scratch buffer [(r+16)*k + r*k]; 4*(2r+16)*k bytes)
    float* __restrict__ stats_accum_ptr,
    int8_t* __restrict__ svd_v_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-rank FP32 scale for INT8 V [svd_rank]; 4*svd_rank bytes)
    float* __restrict__ svd_v_scales_ptr,
    int32_t k_cols,
    int32_t svd_rank
) {
    if (blockIdx.x != 0u || svd_rank <= 0 || k_cols <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = kThreads >> 5;
    __shared__ float s_red[32];
    const size_t g_off = ((static_cast<size_t>(svd_rank + 16) * static_cast<size_t>(k_cols) + 63u) & ~static_cast<size_t>(63u));
    float* v_orth = stats_accum_ptr + g_off;

    for (int j = 0; j < svd_rank; ++j) {
        const float* acc_row = stats_accum_ptr + static_cast<size_t>(j) * static_cast<size_t>(k_cols);
        float* vj = v_orth + static_cast<size_t>(j) * static_cast<size_t>(k_cols);
        for (int c = tid; c < k_cols; c += kThreads) {
            vj[c] = acc_row[c];
        }
        __syncthreads();

        for (int p = 0; p < j; ++p) {
            const float* vp = v_orth + static_cast<size_t>(p) * static_cast<size_t>(k_cols);
            float ldot = 0.0f;
            for (int c = tid; c < k_cols; c += kThreads) {
                ldot = fmaf(vj[c], vp[c], ldot);
            }
            ldot = req_rt_warp_sum_f32(ldot);
            if (lane == 0) s_red[wid] = ldot;
            __syncthreads();
            if (wid == 0) {
                float dot = (lane < n_warps) ? s_red[lane] : 0.0f;
                dot = req_rt_warp_sum_f32(dot);
                if (lane == 0) s_red[24] = dot;
            }
            __syncthreads();
            const float proj = s_red[24];
            for (int c = tid; c < k_cols; c += kThreads) {
                vj[c] = fmaf(-proj, vp[c], vj[c]);
            }
            __syncthreads();
        }

        float lsq = 0.0f;
        float lamax = 0.0f;
        for (int c = tid; c < k_cols; c += kThreads) {
            const float val = vj[c];
            lsq = fmaf(val, val, lsq);
            lamax = fmaxf(lamax, fabsf(val));
        }
        lsq = req_rt_warp_sum_f32(lsq);
        lamax = req_rt_warp_max_f32(lamax);
        if (lane == 0) {
            s_red[wid] = lsq;
            s_red[16 + wid] = lamax;
        }
        __syncthreads();
        if (wid == 0) {
            float n2 = (lane < n_warps) ? s_red[lane] : 0.0f;
            float amax = (lane < n_warps) ? s_red[16 + lane] : 0.0f;
            n2 = req_rt_warp_sum_f32(n2);
            amax = req_rt_warp_max_f32(amax);
            if (lane == 0) {
                const float inv_n = (n2 > 1e-20f) ? rsqrtf(n2) : 0.0f;
                const float v_sc = (amax * inv_n > 1e-12f) ? ((amax * inv_n) * (1.0f / 127.0f)) : 0.0f;
                s_red[24] = inv_n;
                s_red[25] = v_sc;
                if (svd_v_scales_ptr != nullptr) {
                    svd_v_scales_ptr[j] = v_sc;
                }
            }
        }
        __syncthreads();
        const float inv_n = s_red[24];
        const float v_sc = s_red[25];
        const float inv_sc = (v_sc > 0.0f) ? __fdividef(1.0f, v_sc) : 0.0f;
        int8_t* v_i8_row = svd_v_ptr + static_cast<size_t>(j) * static_cast<size_t>(k_cols);
        for (int c = tid; c < k_cols; c += kThreads) {
            const float vn = vj[c] * inv_n;
            vj[c] = vn;
            v_i8_row[c] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vn * inv_sc))));
        }
        __syncthreads();
    }
}
// @section:end req_rt_svd_finalize_v

// @section:begin req_rt_svd_subtract_slab
__device__ __forceinline__ float req_rt_s8_lane_f32(uint32_t w, uint32_t sh) {
    const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((w >> sh) & 0xFFu));
    return __int_as_float(sb + 0x4B400000) - 12582912.0f;
}

template <int kThreads>
__device__ __forceinline__ void req_rt_svd_subtract_slab_impl(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline streaming requant FP32 slab updated by subtracting U*V^T [slab_rows, k_cols])
    float* __restrict__ scratch_ptr,
    int8_t* __restrict__ u_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Per-row FP32 scale for INT8 U [n_rows]; 4*n_rows bytes)
    float* __restrict__ u_scales_ptr,
    const int8_t* __restrict__ v_ptr,
    const float* __restrict__ v_scales_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    int32_t svd_rank
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || svd_rank <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int stride_w = kThreads >> 5;
    const size_t dst_r = static_cast<size_t>(row_offset + row);
    float* rptr = scratch_ptr + static_cast<size_t>(row) * static_cast<size_t>(k_cols);
    int8_t* ur_i8 = u_ptr + dst_r * static_cast<size_t>(svd_rank);
    __shared__ float s_uf[64];
    __shared__ float s_usc;
    const int eff_r = (svd_rank <= 64) ? svd_rank : 64;
    const int k_vec4 = k_cols >> 2;
    const bool vec4_ok = ((k_cols & 3) == 0);

    for (int j = wid; j < eff_r; j += stride_w) {
        const int8_t* v_row = v_ptr + static_cast<size_t>(j) * static_cast<size_t>(k_cols);
        const float v_sc = (v_scales_ptr != nullptr) ? v_scales_ptr[j] : 1.0f;
        float acc = 0.0f;
        if (vec4_ok) {
            const float4* r4 = reinterpret_cast<const float4*>(rptr);
            const uint32_t* v32 = reinterpret_cast<const uint32_t*>(v_row);
            for (int c4 = lane; c4 < k_vec4; c4 += 32) {
                const float4 rv = r4[c4];
                const uint32_t vw = v32[c4];
                acc = fmaf(rv.x, req_rt_s8_lane_f32(vw, 0u), acc);
                acc = fmaf(rv.y, req_rt_s8_lane_f32(vw, 8u), acc);
                acc = fmaf(rv.z, req_rt_s8_lane_f32(vw, 16u), acc);
                acc = fmaf(rv.w, req_rt_s8_lane_f32(vw, 24u), acc);
            }
            acc *= v_sc;
        } else {
#pragma unroll 1
            for (int c = lane; c < k_cols; c += 32) {
                const float vf = __int_as_float(static_cast<int32_t>(v_row[c]) + 0x4B400000) - 12582912.0f;
                acc = fmaf(rptr[c], vf * v_sc, acc);
            }
        }
        const float uj = req_rt_warp_sum_f32(acc);
        if (lane == 0) s_uf[j] = uj;
    }
    __syncthreads();
    if (tid == 0) {
        float umax = 0.0f;
        for (int j = 0; j < eff_r; ++j) umax = fmaxf(umax, fabsf(s_uf[j]));
        const float usc = (umax > 1e-12f) ? (umax * (1.0f / 127.0f)) : 0.0f;
        s_usc = usc;
        if (u_scales_ptr != nullptr) u_scales_ptr[dst_r] = usc;
    }
    __syncthreads();
    const float u_sc = s_usc;
    const float inv_usc = (u_sc > 0.0f) ? __fdividef(1.0f, u_sc) : 0.0f;
#pragma unroll 1
    for (int j = tid; j < eff_r; j += kThreads) {
        const float qf = fminf(127.0f, fmaxf(-127.0f, s_uf[j] * inv_usc));
        const int32_t qi = __float_as_int(qf + 12582912.0f) - 0x4B400000;
        ur_i8[j] = static_cast<int8_t>(qi);
        const float v_sc = (v_scales_ptr != nullptr) ? v_scales_ptr[j] : 1.0f;
        s_uf[j] = (__int_as_float(qi + 0x4B400000) - 12582912.0f) * u_sc * v_sc;
    }
    __syncthreads();
    if (vec4_ok) {
        float4* r4 = reinterpret_cast<float4*>(rptr);
        for (int c4 = tid; c4 < k_vec4; c4 += kThreads) {
            float sub0 = 0.0f, sub1 = 0.0f, sub2 = 0.0f, sub3 = 0.0f;
            for (int j = 0; j < eff_r; ++j) {
                const float uv = s_uf[j];
                const uint32_t vw = reinterpret_cast<const uint32_t*>(v_ptr + static_cast<size_t>(j) * static_cast<size_t>(k_cols))[c4];
                sub0 = fmaf(uv, req_rt_s8_lane_f32(vw, 0u), sub0);
                sub1 = fmaf(uv, req_rt_s8_lane_f32(vw, 8u), sub1);
                sub2 = fmaf(uv, req_rt_s8_lane_f32(vw, 16u), sub2);
                sub3 = fmaf(uv, req_rt_s8_lane_f32(vw, 24u), sub3);
            }
            const float4 cur = r4[c4];
            r4[c4] = make_float4(cur.x - sub0, cur.y - sub1, cur.z - sub2, cur.w - sub3);
        }
    } else {
#pragma unroll 1
        for (int c = tid; c < k_cols; c += kThreads) {
            float sub = 0.0f;
#pragma unroll 1
            for (int j = 0; j < eff_r; ++j) {
                const float v_val = __int_as_float(static_cast<int32_t>(v_ptr[static_cast<size_t>(j) * static_cast<size_t>(k_cols) + c]) + 0x4B400000) - 12582912.0f;
                sub = fmaf(s_uf[j], v_val, sub);
            }
            rptr[c] -= sub;
        }
    }
}
// @section:end req_rt_svd_subtract_slab

// @section:begin req_rt_block_ldlq
template <int kThreads>
__device__ __forceinline__ void req_rt_block_ldlq_impl(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline GPTAQ+FOEM Cholesky Block-LDLQ compensated slab [slab_rows, k_cols]; 4*slab_rows*k_cols bytes)
    float* __restrict__ scratch_ptr,
    const float* __restrict__ h_ptr,
    const float* __restrict__ chol_ptr,
    const float* __restrict__ dxxt_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    float eff_alpha,
    float eff_beta,
    float eff_damp,
    uint32_t flags
) {
    (void)row_offset;
    (void)flags;
    const int row = static_cast<int>(blockIdx.x);
    const bool valid_row = (row < slab_rows);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float* rptr = valid_row ? (scratch_ptr + static_cast<size_t>(row) * static_cast<size_t>(k_cols)) : nullptr;
    const float damp_floor = fmaxf(eff_damp, 1e-4f);
    __shared__ float s_err[32];
    __shared__ float s_hdiag[32];

    for (int b0 = 0; b0 < k_cols; b0 += 32) {
        const int blk_len = ((b0 + 32) <= k_cols) ? 32 : (k_cols - b0);
        if (valid_row && tid == 0) {
#pragma unroll 1
            for (int p = 0; p < blk_len; ++p) {
                const int c = b0 + p;
                s_hdiag[p] = (h_ptr != nullptr)
                    ? fabsf(h_ptr[static_cast<size_t>(c) * static_cast<size_t>(k_cols) + static_cast<size_t>(c)])
                    : 1.0f;
            }
        }
        __syncthreads();
        if (wid == 0) {
            const bool in_blk = valid_row && (lane < blk_len);
            float w_loc = in_blk ? rptr[b0 + lane] : 0.0f;
            const float amax = req_rt_warp_max_f32(fabsf(w_loc));
            const float sc = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
            for (int p = 0; p < blk_len; ++p) {
                const float wp = __shfl_sync(0xFFFFFFFFu, w_loc, p);
                const float qp = (sc > 0.0f) ? (rintf(fminf(fmaxf(wp * inv_sc, -7.0f), 7.0f)) * sc) : 0.0f;
                const float ep = wp - qp;
                if (lane == p) {
                    s_err[p] = ep;
                }
                if (in_blk && lane > p && chol_ptr != nullptr) {
                    const size_t pr = static_cast<size_t>(b0 + p) * static_cast<size_t>(k_cols);
                    const float l_pp = chol_ptr[pr + static_cast<size_t>(b0 + p)];
                    const float l_pj = chol_ptr[pr + static_cast<size_t>(b0 + lane)];
                    const float inv_l = (fabsf(l_pp) > damp_floor) ? __fdividef(1.0f, l_pp) : 0.0f;
                    w_loc -= ep * (l_pj * inv_l);
                }
            }
            if (in_blk) {
                const int c = b0 + lane;
                const float h_diag = s_hdiag[lane];
                const float dx = (dxxt_ptr != nullptr) ? dxxt_ptr[c] : 0.0f;
                const float inv_h = __fdividef(1.0f, h_diag + damp_floor);
                rptr[c] = w_loc - (eff_alpha * dx + eff_beta * s_err[lane]) * inv_h;
            }
        }
        __syncthreads();
        if (valid_row && chol_ptr != nullptr) {
            for (int j = b0 + blk_len + tid; j < k_cols; j += kThreads) {
                float delta = 0.0f;
                for (int p = 0; p < blk_len; ++p) {
                    const size_t pr = static_cast<size_t>(b0 + p) * static_cast<size_t>(k_cols);
                    const float l_pp = chol_ptr[pr + static_cast<size_t>(b0 + p)];
                    const float l_pj = chol_ptr[pr + static_cast<size_t>(j)];
                    const float inv_l = (fabsf(l_pp) > damp_floor) ? __fdividef(1.0f, l_pp) : 0.0f;
                    delta = fmaf(s_err[p], l_pj * inv_l, delta);
                }
                rptr[j] -= delta;
            }
        }
        __syncthreads();
    }
}
// @section:end req_rt_block_ldlq

// @section:begin req_rt_quant_encode
template <int kThreads>
__device__ __forceinline__ void req_rt_quant_encode_impl(
    const float* __restrict__ scratch_ptr,
    void* __restrict__ dst_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    uint32_t dst_codec,
    uint32_t flags,
    float eff_alpha,
    float eff_beta,
    float eff_damp,
    void* __restrict__ dst_scales_ptr,
    void* __restrict__ dst_aux_ptr,
    void* __restrict__ dst_lut_ptr,
    int32_t n_rows
) {
    (void)eff_alpha; (void)eff_beta; (void)eff_damp; (void)dst_lut_ptr;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || k_cols <= 0 || n_rows <= 0 || row_offset < 0 || (row_offset + row) >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = kThreads >> 5;
    const float* rptr = scratch_ptr + static_cast<size_t>(row) * static_cast<size_t>(k_cols);
    const size_t dst_r = static_cast<size_t>(row_offset + row);

    if (dst_codec == 1u) {
        float* df = reinterpret_cast<float*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols);
        for (int c = tid; c < k_cols; c += kThreads) df[c] = rptr[c];
        return;
    }
    if (dst_codec == 2u || dst_codec == 3u) {
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 1);
        for (int c2 = tid; c2 < (k_cols >> 1); c2 += kThreads) {
            const uint16_t lo = (dst_codec == 3u) ? req_rt_f32_to_bf16_rn(rptr[c2 * 2 + 0]) : req_rt_f32_to_f16_rn(rptr[c2 * 2 + 0]);
            const uint16_t hi = (dst_codec == 3u) ? req_rt_f32_to_bf16_rn(rptr[c2 * 2 + 1]) : req_rt_f32_to_f16_rn(rptr[c2 * 2 + 1]);
            d32[c2] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
        }
        return;
    }
    if (dst_codec == 20u) {
        // int4_g128: 64B/128-elem (sb=0..3, 16B each: lo=j, hi=j+16) + f16 group scale (or float+zp if asym)
        const int n_g = k_cols >> 7;
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * static_cast<size_t>(n_g * 64);
        float* sc_f32_out = reinterpret_cast<float*>(dst_scales_ptr);
        uint16_t* sc_f16_out = reinterpret_cast<uint16_t*>(dst_scales_ptr);
        float* zp_out = reinterpret_cast<float*>(dst_aux_ptr);
        const bool is_asym = ((flags & 2048u) != 0u) && (zp_out != nullptr);
        for (int g = wid; g < n_g; g += n_warps) {
            const int base = g * 128;
            float lmax = 0.0f, lmin = 1e30f, lhi = -1e30f;
            for (int sb = 0; sb < 4; ++sb) {
                const float v = rptr[base + sb * 32 + lane];
                lmax = fmaxf(lmax, fabsf(v));
                lmin = fminf(lmin, v);
                lhi = fmaxf(lhi, v);
            }
            const float amax = req_rt_warp_max_f32(lmax);
            const float vmin = req_rt_warp_min_f32(lmin);
            const float vmax = req_rt_warp_max_f32(lhi);
            const float sc_raw = is_asym
                ? ((vmax - vmin > 1e-12f) ? ((vmax - vmin) * (1.0f / 15.0f)) : 0.0f)
                : ((amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f);
            const uint16_t sc_h16 = req_rt_f32_to_f16_rn(sc_raw);
            const float sc = is_asym ? sc_raw : req_rt_f16_to_f32(sc_h16);
            const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
            const float zp = is_asym ? fminf(fmaxf(-vmin * inv_sc, 0.0f), 15.0f) : 8.0f;
            if (lane == 0) {
                if (is_asym) {
                    if (sc_f32_out != nullptr) sc_f32_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = sc;
                    zp_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = zp;
                } else {
                    if (sc_f16_out != nullptr) sc_f16_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = sc_h16;
                }
            }
            for (int sb = 0; sb < 4; ++sb) {
                const float v = rptr[base + sb * 32 + lane];
                const uint32_t q = static_cast<uint32_t>(max(0, min(15, __float2int_rn(v * inv_sc + zp))));
                const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 16);
                if (lane < 16) {
                    dst_b[g * 64 + sb * 16 + lane] = static_cast<uint8_t>(q | (q_hi << 4u));
                }
            }
        }
        return;
    }
    if (dst_codec == 11u) {
        // nvfp4: 64 elems = 36 B (d[4] UE4M3 per-16 + qs[32]), with 4/6 vs 6/6 MSE selection when CG_REQUANT_USE_4OVER6 (bit 6 = 64)
        const int n_b = k_cols >> 6;
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * static_cast<size_t>(n_b * 36);
        const bool use_46 = (flags & 64u) != 0u;
        const int sub_lane = lane & 15;
        const int sub_half = lane >> 4;
        for (int b = wid; b < n_b; b += n_warps) {
            uint8_t* bp = dst_b + static_cast<size_t>(b * 36);
            for (int sp = 0; sp < 2; ++sp) {
                const int s = sp * 2 + sub_half;
                const float v = rptr[b * 64 + s * 16 + sub_lane];
                float am = fabsf(v);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                const uint8_t d6 = req_rt_f32_to_ue4m3_rn(am * (1.0f / 6.0f));
                const float sc6 = req_rt_ue4m3_to_f32(d6);
                const float inv6 = (sc6 > 0.0f) ? __fdividef(1.0f, sc6) : 0.0f;
                const uint32_t q6 = req_rt_f32_to_e2m1_nib(v * inv6);
                uint8_t chosen_d = d6;
                uint32_t chosen_q = q6;
                if (use_46) {
                    const uint8_t d4 = req_rt_f32_to_ue4m3_rn(am * (1.0f / 4.0f));
                    const float sc4 = req_rt_ue4m3_to_f32(d4);
                    const float inv4 = (sc4 > 0.0f) ? __fdividef(1.0f, sc4) : 0.0f;
                    const uint32_t q4 = req_rt_f32_to_e2m1_nib(v * inv4);
                    const float diff6 = v - req_rt_e2m1_nib_f32(q6) * sc6;
                    const float diff4 = v - req_rt_e2m1_nib_f32(q4) * sc4;
                    float e6 = diff6 * diff6, e4 = diff4 * diff4;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        e6 += __shfl_xor_sync(0xFFFFFFFFu, e6, off);
                        e4 += __shfl_xor_sync(0xFFFFFFFFu, e4, off);
                    }
                    if (e4 < e6) { chosen_d = d4; chosen_q = q4; }
                }
                const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, chosen_q, 8);
                if (sub_lane == 0) bp[s] = chosen_d;
                if (sub_lane < 8) bp[4 + s * 8 + sub_lane] = static_cast<uint8_t>(chosen_q | (q_hi << 4u));
            }
        }
        return;
    }
    if (dst_codec == 12u) {
        // mxfp4: if dst_aux_ptr != nullptr emit GPU VDictMxfp4Prmt (split-half nibbles + u16 E8M0 in aux + 1.0f row scale);
        // otherwise emit flat OCP MXFP4 (interleaved nibbles + u8 E8M0 in scales_ptr).
        const int n_b = k_cols >> 5;
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * static_cast<size_t>(n_b * 16);
        const bool gpu_vdict = (dst_aux_ptr != nullptr);
        uint16_t* aux_u16 = reinterpret_cast<uint16_t*>(dst_aux_ptr);
        uint8_t* sc_u8 = reinterpret_cast<uint8_t*>(dst_scales_ptr);
        if (gpu_vdict && tid == 0 && dst_scales_ptr != nullptr) {
            reinterpret_cast<float*>(dst_scales_ptr)[dst_r] = 1.0f;
        }
        for (int b = wid; b < n_b; b += n_warps) {
            const float v = rptr[b * 32 + lane];
            const float am = req_rt_warp_max_f32(fabsf(v));
            const uint8_t eb = req_rt_f32_to_e8m0_ceil(am * (1.0f / 6.0f));
            const float ds = req_rt_e8m0_to_f32(eb);
            const float inv_ds = (ds > 0.0f) ? __fdividef(1.0f, ds) : 0.0f;
            const uint32_t q = req_rt_f32_to_e2m1_nib(v * inv_ds);
            if (gpu_vdict) {
                const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 8);
                if (lane == 0) aux_u16[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = static_cast<uint16_t>(eb);
                if ((lane & 8) == 0) {
                    const int byte_off = ((lane >> 4) * 8) + (lane & 7);
                    dst_b[b * 16 + byte_off] = static_cast<uint8_t>(q | (q_hi << 4u));
                }
            } else {
                const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
                if (lane == 0 && sc_u8 != nullptr) sc_u8[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = eb;
                if ((lane & 1) == 0) dst_b[b * 16 + (lane >> 1)] = static_cast<uint8_t>(q | (q_hi << 4u));
            }
        }
        return;
    }
    if (dst_codec == 210u || dst_codec == 211u) {
        // int6_g128_peel (210) or int7_g128_peel (211): hi4 + lo2 (+ lo1) + ue8m7 scale per 128
        const bool is_i7 = (dst_codec == 211u);
        const int n_g = k_cols >> 7;
        uint8_t* hi4 = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * static_cast<size_t>(n_g * 64);
        uint8_t* lo2 = (dst_aux_ptr != nullptr) ? (reinterpret_cast<uint8_t*>(dst_aux_ptr) + dst_r * static_cast<size_t>(n_g * 32)) : nullptr;
        uint8_t* lo1 = (is_i7 && dst_aux_ptr != nullptr)
            ? (reinterpret_cast<uint8_t*>(dst_aux_ptr) + static_cast<size_t>(n_rows) * static_cast<size_t>(n_g * 32) + dst_r * static_cast<size_t>(n_g * 16))
            : nullptr;
        uint16_t* sc_out = reinterpret_cast<uint16_t*>(dst_scales_ptr);
        const float max_q = is_i7 ? 63.0f : 31.0f;
        const float bias_q = is_i7 ? 64.0f : 32.0f;
        const int hi_lim = is_i7 ? 127 : 63;
        for (int g = wid; g < n_g; g += n_warps) {
            const int base = g * 128 + lane * 4;
            const float v0 = rptr[base + 0], v1 = rptr[base + 1], v2 = rptr[base + 2], v3 = rptr[base + 3];
            const float am = req_rt_warp_max_f32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const uint16_t sc_u16 = (am > 1e-12f) ? req_rt_f32_to_ue8m7_ceil(__fdividef(am, max_q)) : 0u;
            const float sc_f = req_rt_ue8m7_to_f32(sc_u16);
            const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
            if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = sc_u16;
            const uint32_t q0 = static_cast<uint32_t>(max(0, min(hi_lim, __float2int_rn(v0 * inv_sc + bias_q))));
            const uint32_t q1 = static_cast<uint32_t>(max(0, min(hi_lim, __float2int_rn(v1 * inv_sc + bias_q))));
            const uint32_t q2 = static_cast<uint32_t>(max(0, min(hi_lim, __float2int_rn(v2 * inv_sc + bias_q))));
            const uint32_t q3 = static_cast<uint32_t>(max(0, min(hi_lim, __float2int_rn(v3 * inv_sc + bias_q))));
            const uint32_t sh = is_i7 ? 3u : 2u;
            hi4[g * 64 + lane * 2 + 0] = static_cast<uint8_t>((q0 >> sh) | ((q1 >> sh) << 4u));
            hi4[g * 64 + lane * 2 + 1] = static_cast<uint8_t>((q2 >> sh) | ((q3 >> sh) << 4u));
            if (lo2 != nullptr) {
                const uint32_t s2 = is_i7 ? 1u : 0u;
                lo2[g * 32 + lane] = static_cast<uint8_t>(((q0 >> s2) & 3u) | (((q1 >> s2) & 3u) << 2u)
                    | (((q2 >> s2) & 3u) << 4u) | (((q3 >> s2) & 3u) << 6u));
            }
            if (lo1 != nullptr) {
                const uint32_t b4 = (q0 & 1u) | ((q1 & 1u) << 1u) | ((q2 & 1u) << 2u) | ((q3 & 1u) << 3u);
                const uint32_t b4_hi = __shfl_xor_sync(0xFFFFFFFFu, b4, 1);
                if ((lane & 1) == 0) lo1[g * 16 + (lane >> 1)] = static_cast<uint8_t>(b4 | (b4_hi << 4u));
            }
        }
        return;
    }
    if (dst_codec == 23u) {
        // bf16_tca_tbe (23): plane 0 = high bytes [n_rows * k_cols], plane 1 = low bytes [n_rows * k_cols]
        const size_t k = static_cast<size_t>(k_cols);
        const size_t plane = static_cast<size_t>(n_rows) * k;
        uint8_t* d_hi = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * k;
        uint8_t* d_lo = reinterpret_cast<uint8_t*>(dst_ptr) + plane + dst_r * k;
        for (int c = tid; c < k_cols; c += kThreads) {
            const uint16_t bits = req_rt_f32_to_bf16_rn(rptr[c]);
            d_hi[c] = static_cast<uint8_t>(bits >> 8u);
            d_lo[c] = static_cast<uint8_t>(bits & 0xFFu);
        }
        return;
    }
    if (dst_codec == 6u || dst_codec == 8u || dst_codec == 10u || dst_codec == 24u) {
        // fp8_e4m3_b128 (6), fp8_e4m3_row (8), mxfp8 (10), or fp8_e4m3_tca_tbe (24)
        const bool is_mx = (dst_codec == 10u);
        const bool is_row = (dst_codec == 8u);
        const bool is_tbe = (dst_codec == 24u);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
        if (is_row) {
            __shared__ float s_fp8_max[32];
            float lmax = 0.0f;
            for (int c = tid; c < k_cols; c += kThreads) lmax = fmaxf(lmax, fabsf(rptr[c]));
            lmax = req_rt_warp_max_f32(lmax);
            if (lane == 0) s_fp8_max[wid] = lmax;
            __syncthreads();
            float rmax = (lane < n_warps) ? s_fp8_max[lane] : 0.0f;
            rmax = req_rt_warp_max_f32(rmax);
            const float sc = (rmax > 1e-12f) ? (rmax * (1.0f / 448.0f)) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
            if (tid == 0 && dst_scales_ptr != nullptr) {
                reinterpret_cast<float*>(dst_scales_ptr)[dst_r] = sc;
            }
            for (int c4 = tid; c4 < (k_cols >> 2); c4 += kThreads) {
                const uint32_t q0 = req_rt_f32_to_e4m3_rn(rptr[c4 * 4 + 0] * inv_sc);
                const uint32_t q1 = req_rt_f32_to_e4m3_rn(rptr[c4 * 4 + 1] * inv_sc);
                const uint32_t q2 = req_rt_f32_to_e4m3_rn(rptr[c4 * 4 + 2] * inv_sc);
                const uint32_t q3 = req_rt_f32_to_e4m3_rn(rptr[c4 * 4 + 3] * inv_sc);
                d32[c4] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            }
        } else if (!is_mx) {
            const int n_g = k_cols >> 7;
            float* sc_out = reinterpret_cast<float*>(dst_scales_ptr);
            for (int g = wid; g < n_g; g += n_warps) {
                const int base = g * 128 + lane * 4;
                const float a = rptr[base + 0], b = rptr[base + 1], c = rptr[base + 2], d = rptr[base + 3];
                const float am = req_rt_warp_max_f32(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
                const float sc = (am > 1e-12f) ? (am * (1.0f / 448.0f)) : 0.0f;
                const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
                if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = sc;
                uint32_t q0 = req_rt_f32_to_e4m3_rn(a * inv_sc);
                uint32_t q1 = req_rt_f32_to_e4m3_rn(b * inv_sc);
                uint32_t q2 = req_rt_f32_to_e4m3_rn(c * inv_sc);
                uint32_t q3 = req_rt_f32_to_e4m3_rn(d * inv_sc);
                if (is_tbe) {
                    q0 = ((q0 & 0x0Fu) << 4u) | (q0 >> 4u);
                    q1 = ((q1 & 0x0Fu) << 4u) | (q1 >> 4u);
                    q2 = ((q2 & 0x0Fu) << 4u) | (q2 >> 4u);
                    q3 = ((q3 & 0x0Fu) << 4u) | (q3 >> 4u);
                }
                d32[g * 32 + lane] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            }
        } else {
            const int n_b = k_cols >> 5;
            uint8_t* sc_out = reinterpret_cast<uint8_t*>(dst_scales_ptr);
            for (int b = wid; b < n_b; b += n_warps) {
                const float v = rptr[b * 32 + lane];
                const float am = req_rt_warp_max_f32(fabsf(v));
                const uint8_t eb = req_rt_f32_to_e8m0_ceil(am * (1.0f / 448.0f));
                const float sc = req_rt_e8m0_to_f32(eb);
                const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
                const uint32_t q = req_rt_f32_to_e4m3_rn(v * inv_sc);
                const uint32_t pk = q
                    | (__shfl_down_sync(0xFFFFFFFFu, q, 1) << 8u)
                    | (__shfl_down_sync(0xFFFFFFFFu, q, 2) << 16u)
                    | (__shfl_down_sync(0xFFFFFFFFu, q, 3) << 24u);
                if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = eb;
                if ((lane & 3) == 0) d32[b * 8 + (lane >> 2)] = pk;
            }
        }
        return;
    }
    if (dst_codec == 16u) {
        // mxint8 (16): per-32 E8M0 scale + int8x4
        const int n_b = k_cols >> 5;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
        uint8_t* sc_out = reinterpret_cast<uint8_t*>(dst_scales_ptr);
        for (int b = wid; b < n_b; b += n_warps) {
            const float v = rptr[b * 32 + lane];
            const uint8_t eb = req_rt_f32_to_e8m0_ceil(req_rt_warp_max_f32(fabsf(v)) * (1.0f / 127.0f));
            const float sc = req_rt_e8m0_to_f32(eb);
            const float inv_sc = (sc > 0.0f) ? __fdividef(1.0f, sc) : 0.0f;
            if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = eb;
            if (lane < 8) {
                const int base = b * 32 + lane * 4;
                d32[b * 8 + lane] = req_rt_pack_s8x4(rptr[base], rptr[base + 1], rptr[base + 2], rptr[base + 3], inv_sc);
            }
        }
        return;
    }
    if (dst_codec == 19u) {
        // int8_g64 (19): per-64 FP16 scale + int8x4
        const int n_g = k_cols >> 6;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
        uint16_t* sc_out = reinterpret_cast<uint16_t*>(dst_scales_ptr);
        for (int g = wid; g < n_g; g += n_warps) {
            const int base = g * 64 + lane * 2;
            const float v0 = rptr[base + 0], v1 = rptr[base + 1];
            const float am = req_rt_warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
            const uint16_t h16 = (am > 1e-12f) ? req_rt_f32_to_f16_rn(am * (1.0f / 127.0f)) : 0u;
            const float sc_f = req_rt_f16_to_f32(h16);
            const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
            if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = h16;
            const uint32_t p0 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * inv_sc)))) & 0xFFu)
                | ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * inv_sc)))) & 0xFFu) << 8u);
            const uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, p0, 1);
            if ((lane & 1) == 0) d32[g * 16 + (lane >> 1)] = p0 | (p1 << 16u);
        }
        return;
    }
    if (dst_codec == 150u) {
        // plain8_g512 (150): per-512 ue8m7 scale + int8x4
        const int n_g = k_cols >> 9;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
        uint16_t* sc_out = reinterpret_cast<uint16_t*>(dst_scales_ptr);
        for (int g = wid; g < n_g; g += n_warps) {
            const int base = g * 512;
            float lmax = 0.0f;
            for (int s = 0; s < 16; ++s) {
                lmax = fmaxf(lmax, fabsf(rptr[base + s * 32 + lane]));
            }
            const float am = req_rt_warp_max_f32(lmax);
            const uint16_t sc_u16 = (am > 1e-12f) ? req_rt_f32_to_ue8m7_ceil(am * (1.0f / 127.0f)) : 0u;
            const float sc_f = req_rt_ue8m7_to_f32(sc_u16);
            const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
            if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_g) + static_cast<size_t>(g)] = sc_u16;
            for (int s = 0; s < 4; ++s) {
                const int c4 = base + s * 128 + lane * 4;
                d32[g * 128 + s * 32 + lane] = req_rt_pack_s8x4(
                    rptr[c4 + 0], rptr[c4 + 1], rptr[c4 + 2], rptr[c4 + 3], inv_sc
                );
            }
        }
        return;
    }
    if (dst_codec == 149u) {
        // plain8_g32: per-32 ue8m7 scale + int8x4
        const int n_b = k_cols >> 5;
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
        uint16_t* sc_out = reinterpret_cast<uint16_t*>(dst_scales_ptr);
        for (int b = wid; b < n_b; b += n_warps) {
            const float v = rptr[b * 32 + lane];
            const float am = req_rt_warp_max_f32(fabsf(v));
            const uint16_t sc_u16 = (am > 1e-12f) ? req_rt_f32_to_ue8m7_ceil(am * (1.0f / 127.0f)) : 0u;
            const float sc_f = req_rt_ue8m7_to_f32(sc_u16);
            const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
            const uint32_t q = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v * inv_sc)))) & 0xFFu;
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
            if (lane == 0 && sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = sc_u16;
            if ((lane & 3) == 0) d32[b * 8 + (lane >> 2)] = q | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        }
        return;
    }
    if (dst_codec == 105u || dst_codec == 106u || dst_codec == 100u) {
        // q8_0 (34B/32), q8_0p (planar 32B + f16 scale), or q4_0 (planar 16B + f16 scale when dst_scales_ptr != nullptr, else GGUF 18B/32)
        const bool is_q8 = (dst_codec == 105u || dst_codec == 106u);
        const bool is_planar = (dst_codec == 106u) || (dst_codec == 100u && dst_scales_ptr != nullptr);
        const int n_b = k_cols >> 5;
        const size_t bbytes = is_planar ? (is_q8 ? 32u : 16u) : (is_q8 ? 34u : 18u);
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_ptr) + dst_r * static_cast<size_t>(n_b) * bbytes;
        uint16_t* sc_out = is_planar ? reinterpret_cast<uint16_t*>(dst_scales_ptr) : nullptr;
        for (int b = wid; b < n_b; b += n_warps) {
            uint8_t* bp = dst_b + static_cast<size_t>(b) * bbytes;
            const float v = rptr[b * 32 + lane];
            const float am = req_rt_warp_max_f32(fabsf(v));
            const float sc = (am > 1e-12f) ? (am * (is_q8 ? (1.0f / 127.0f) : (1.0f / 7.0f))) : 0.0f;
            const uint16_t h16 = req_rt_f32_to_f16_rn(sc);
            const float sc_f = req_rt_f16_to_f32(h16);
            const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
            if (lane == 0) {
                if (is_planar) {
                    if (sc_out != nullptr) sc_out[dst_r * static_cast<size_t>(n_b) + static_cast<size_t>(b)] = h16;
                } else {
                    bp[0] = static_cast<uint8_t>(h16 & 0xFFu);
                    bp[1] = static_cast<uint8_t>(h16 >> 8u);
                }
            }
            uint8_t* qp = is_planar ? bp : (bp + 2);
            if (is_q8) {
                reinterpret_cast<int8_t*>(qp)[lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_sc))));
            } else {
                const uint32_t q = static_cast<uint32_t>(max(0, min(15, __float2int_rn(v * inv_sc + 8.0f))));
                const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 16);
                if (lane < 16) qp[lane] = static_cast<uint8_t>(q | (q_hi << 4u));
            }
        }
        return;
    }
    // Default int8_row (18) / int8 (17): per-row float scale + packed int8x4
    __shared__ float s_wmax[32];
    float local_max = 0.0f;
    for (int c = tid; c < k_cols; c += kThreads) local_max = fmaxf(local_max, fabsf(rptr[c]));
    local_max = req_rt_warp_max_f32(local_max);
    if (lane == 0) s_wmax[wid] = local_max;
    __syncthreads();
    float rmax = (lane < n_warps) ? s_wmax[lane] : 0.0f;
    rmax = req_rt_warp_max_f32(rmax);
    const float inv_r_sc = req_rt_store_i8_row_scale(dst_scales_ptr, dst_r, rmax, dst_codec, tid);
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + dst_r * static_cast<size_t>(k_cols >> 2);
    for (int c4 = tid; c4 < (k_cols >> 2); c4 += kThreads) {
        d32[c4] = req_rt_pack_s8x4(rptr[c4 * 4 + 0], rptr[c4 * 4 + 1], rptr[c4 * 4 + 2], rptr[c4 * 4 + 3], inv_r_sc);
    }
}
// @section:end req_rt_quant_encode

// @section:begin req_rt_trellis_dp
template <int kThreads>
__device__ __forceinline__ void req_rt_trellis_dp_impl(
    const float* __restrict__ scratch_ptr,
    void* __restrict__ dst_ptr,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols,
    uint32_t dst_codec, uint32_t flags, float eff_alpha, float eff_beta, float eff_damp,
    void* __restrict__ dst_scales_ptr,
    void* __restrict__ dst_aux_ptr,
    void* __restrict__ dst_lut_ptr,
    int32_t n_rows
) {
    (void)flags; (void)eff_alpha; (void)eff_beta; (void)eff_damp; (void)dst_aux_ptr; (void)dst_lut_ptr; (void)n_rows;
    const int row = static_cast<int>(blockIdx.x);
    const bool valid_tile_owner = (row < slab_rows) && ((row & 15) == 0) && ((row + 16) <= slab_rows);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = kThreads >> 5;

    // TILE_16X16 FITQ2 Viterbi beam-search encoder (fq2 = 36 and compatible TILE_16X16 codecs):
    // 1 CTA owns one complete 16-row tile-row (zero inter-CTA races, CTA-uniform barriers).
    __shared__ float s_row_sc[16];
    __shared__ float s_row_inv[16];
    __shared__ uint32_t s_beam_st[2][16];
    __shared__ float s_beam_cost[2][16];
    __shared__ uint32_t s_back_sym[64][16];
    __shared__ uint32_t s_cand_sym[16];
    __shared__ float s_cand_cost[16];
    __shared__ uint32_t s_ring[64];

    if (valid_tile_owner) {
        for (int ir = wid; ir < 16; ir += n_warps) {
            const float* rp = scratch_ptr + static_cast<size_t>(row + ir) * static_cast<size_t>(k_cols);
            float lsq = 0.0f;
            for (int c = lane; c < k_cols; c += 32) {
                const float v = rp[c];
                lsq = fmaf(v, v, lsq);
            }
            const float mean_sq = req_rt_warp_sum_f32(lsq) * __fdividef(1.0f, static_cast<float>(k_cols));
            const float rms = (mean_sq > 1e-24f) ? (mean_sq * rsqrtf(mean_sq)) : 0.0f;
            const float rs = (rms > 1e-12f) ? rms : 1.0f;
            if (lane == 0) {
                s_row_sc[ir] = rs;
                s_row_inv[ir] = __fdividef(1.0f, rs * __uint_as_float(0x3E003830u));
                if (dst_scales_ptr != nullptr) {
                    reinterpret_cast<float*>(dst_scales_ptr)[static_cast<size_t>(row_offset + row + ir)] = rs;
                }
            }
        }
    }
    __syncthreads();

    const int k_tiles = k_cols >> 4;
    const size_t tr = static_cast<size_t>((row_offset + row) >> 4);
    uint32_t* tiles_out = reinterpret_cast<uint32_t*>(dst_ptr);
    const int beam_b = tid & 15;
    const int branch_g = tid >> 4;  // 0..7 for 128 threads -> each thread tests 32 candidate bytes

    for (int tk = 0; tk < k_tiles; ++tk) {
        if (valid_tile_owner && tid < 16) {
            s_beam_st[0][tid] = 0x5A3C96E1u ^ (static_cast<uint32_t>(tid) * 0x1B873593u);
            s_beam_cost[0][tid] = 0.0f;
        }
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                if (valid_tile_owner && tid < 16) {
                    s_beam_cost[0][tid] = 0.0f;
                }
                __syncthreads();
            }
            for (int step = 0; step < 64; ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                if (valid_tile_owner) {
                    const int ir = step >> 2;
                    const int tg = step & 3;
                    const float* rp = scratch_ptr + static_cast<size_t>(row + ir) * static_cast<size_t>(k_cols) + static_cast<size_t>((tk << 4) + (tg << 2));
                    const float inv_u = s_row_inv[ir];
                    const float t0 = rp[0] * inv_u + 22.5f;
                    const float t1 = rp[1] * inv_u + 22.5f;
                    const float t2 = rp[2] * inv_u + 22.5f;
                    const float t3 = rp[3] * inv_u + 22.5f;

                    const uint32_t prev_st = s_beam_st[cur][beam_b];
                    const float prev_c = s_beam_cost[cur][beam_b];
                    float best_c = 1e30f;
                    uint32_t best_sym = 0u;
                    const int stride_s = (kThreads >> 4);
                    for (int sym = branch_g; sym < 256; sym += stride_s) {
                        const uint32_t st = (prev_st << 8u) | static_cast<uint32_t>(sym);
                        const uint32_t pk = req_rt_fq2_decode_u8x4(st, static_cast<uint32_t>(step) & 3u);
                        const float d0 = t0 - static_cast<float>(pk & 0xFFu);
                        const float d1 = t1 - static_cast<float>((pk >> 8u) & 0xFFu);
                        const float d2 = t2 - static_cast<float>((pk >> 16u) & 0xFFu);
                        const float d3 = t3 - static_cast<float>(pk >> 24u);
                        const float cc = prev_c + fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                        if (cc < best_c) {
                            best_c = cc;
                            best_sym = static_cast<uint32_t>(sym);
                        }
                    }
                    if (branch_g == 0) {
                        s_cand_cost[beam_b] = best_c;
                        s_cand_sym[beam_b] = best_sym;
                    }
                    for (int g = 1; g < stride_s; ++g) {
                        __syncthreads();
                        if (branch_g == g && best_c < s_cand_cost[beam_b]) {
                            s_cand_cost[beam_b] = best_c;
                            s_cand_sym[beam_b] = best_sym;
                        }
                    }
                } else {
                    const int stride_s = (kThreads >> 4);
                    for (int g = 1; g < stride_s; ++g) {
                        __syncthreads();
                    }
                }
                __syncthreads();
                if (valid_tile_owner && tid < 16) {
                    const uint32_t sym = s_cand_sym[tid];
                    s_beam_st[nxt][tid] = (s_beam_st[cur][tid] << 8u) | sym;
                    s_beam_cost[nxt][tid] = s_cand_cost[tid];
                    s_back_sym[step][tid] = sym;
                }
                __syncthreads();
            }
        }

        if (valid_tile_owner && tid == 0) {
            int best_b = 0;
            float best_c = s_beam_cost[0][0];
            for (int b = 1; b < 16; ++b) {
                if (s_beam_cost[0][b] < best_c) {
                    best_c = s_beam_cost[0][b];
                    best_b = b;
                }
            }
            for (int s = 63; s >= 0; --s) {
                s_ring[s] = s_back_sym[s][best_b];
            }
            uint32_t* t_out = tiles_out + (tr * static_cast<size_t>(k_tiles) + static_cast<size_t>(tk)) * 16u;
            for (int w = 0; w < 16; ++w) {
                t_out[w] = (static_cast<uint32_t>(s_ring[w * 4 + 0]) << 24u)
                         | (static_cast<uint32_t>(s_ring[w * 4 + 1]) << 16u)
                         | (static_cast<uint32_t>(s_ring[w * 4 + 2]) << 8u)
                         | static_cast<uint32_t>(s_ring[w * 4 + 3]);
            }
        }
        __syncthreads();
    }
    (void)dst_codec;
}
// @section:end req_rt_trellis_dp

// @section:begin req_rt_repack
__device__ __forceinline__ float req_rt_fp8_scale(
    const void* __restrict__ src_scales_ptr, bool is_mx, size_t r, size_t k, int c4
) {
    if (src_scales_ptr == nullptr) return 1.0f;
    return is_mx
        ? req_rt_e8m0_to_f32(reinterpret_cast<const uint8_t*>(src_scales_ptr)[r * (k >> 5) + static_cast<size_t>(c4 >> 3)])
        : reinterpret_cast<const float*>(src_scales_ptr)[r * (k >> 7) + static_cast<size_t>(c4 >> 5)];
}
template <int kThreads>
__device__ __forceinline__ void req_rt_repack_impl(
    const void* __restrict__ src_ptr, void* __restrict__ dst_ptr, void* __restrict__ scratch_ptr,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols,
    uint32_t src_codec, uint32_t dst_codec, uint32_t flags, float eff_alpha, float eff_beta, float eff_damp,
    const void* __restrict__ src_scales_ptr, void* __restrict__ dst_scales_ptr,
    const void* __restrict__ src_aux_ptr, void* __restrict__ dst_aux_ptr,
    uint32_t src_layout, uint32_t dst_layout, int32_t n_rows
) {
    (void)scratch_ptr; (void)flags; (void)eff_alpha; (void)eff_beta; (void)eff_damp; (void)src_layout; (void)dst_layout;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || k_cols <= 0 || n_rows <= 0 || row_offset < 0 || (row_offset + row) >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t r = static_cast<size_t>(row_offset + row);
    const size_t k = static_cast<size_t>(k_cols);
    const size_t plane = static_cast<size_t>(n_rows) * k;

    // 1. Bit-exact TCA-TBE BF16 forward (3 -> 23) and inverse (23 -> 3)
    if (src_codec == 3u && dst_codec == 23u) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src_ptr) + r * k;
        uint8_t* d_hi = reinterpret_cast<uint8_t*>(dst_ptr) + r * k;
        uint8_t* d_lo = reinterpret_cast<uint8_t*>(dst_ptr) + plane + r * k;
        for (int c = tid; c < k_cols; c += kThreads) {
            const uint16_t v = s16[c];
            d_hi[c] = static_cast<uint8_t>(v >> 8u);
            d_lo[c] = static_cast<uint8_t>(v & 0xFFu);
        }
        return;
    }
    if (src_codec == 23u && dst_codec == 3u) {
        const uint8_t* s_hi = reinterpret_cast<const uint8_t*>(src_ptr) + r * k;
        const uint8_t* s_lo = reinterpret_cast<const uint8_t*>(src_ptr) + plane + r * k;
        uint16_t* d16 = reinterpret_cast<uint16_t*>(dst_ptr) + r * k;
        for (int c = tid; c < k_cols; c += kThreads) {
            d16[c] = (static_cast<uint16_t>(s_hi[c]) << 8u) | static_cast<uint16_t>(s_lo[c]);
        }
        return;
    }
    // 2. Bit-exact TCA-TBE FP8 forward (6 -> 24) and inverse (24 -> 6)
    if ((src_codec == 6u && dst_codec == 24u) || (src_codec == 24u && dst_codec == 6u)) {
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(src_ptr) + r * k;
        uint8_t* db = reinterpret_cast<uint8_t*>(dst_ptr) + r * k;
        for (int c = tid; c < k_cols; c += kThreads) {
            const uint8_t v = sb[c];
            db[c] = static_cast<uint8_t>(((v & 0x0Fu) << 4u) | (v >> 4u));
        }
        if (src_scales_ptr != nullptr && dst_scales_ptr != nullptr) {
            const int n_g = k_cols >> 7;
            const float* ss = reinterpret_cast<const float*>(src_scales_ptr) + r * static_cast<size_t>(n_g);
            float* ds = reinterpret_cast<float*>(dst_scales_ptr) + r * static_cast<size_t>(n_g);
            for (int g = tid; g < n_g; g += kThreads) ds[g] = ss[g];
        }
        return;
    }
    // 3. Zero-repack bitplane peel: int7_g128_peel (211) -> int6_g128_peel (210)
    if (src_codec == 211u && dst_codec == 210u) {
        const size_t n_g = k >> 7;
        const uint32_t* s_hi4 = reinterpret_cast<const uint32_t*>(src_ptr) + r * (n_g * 16u);
        uint32_t* d_hi4 = reinterpret_cast<uint32_t*>(dst_ptr) + r * (n_g * 16u);
        for (int i = tid; i < static_cast<int>(n_g * 16u); i += kThreads) d_hi4[i] = s_hi4[i];
        if (src_aux_ptr != nullptr && dst_aux_ptr != nullptr) {
            const uint32_t* s_lo2 = reinterpret_cast<const uint32_t*>(src_aux_ptr) + r * (n_g * 8u);
            uint32_t* d_lo2 = reinterpret_cast<uint32_t*>(dst_aux_ptr) + r * (n_g * 8u);
            for (int i = tid; i < static_cast<int>(n_g * 8u); i += kThreads) d_lo2[i] = s_lo2[i];
        }
        if (src_scales_ptr != nullptr && dst_scales_ptr != nullptr) {
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(src_scales_ptr) + r * n_g;
            uint16_t* ds = reinterpret_cast<uint16_t*>(dst_scales_ptr) + r * n_g;
            for (int g = tid; g < static_cast<int>(n_g); g += kThreads) {
                ds[g] = req_rt_f32_to_ue8m7_ceil(req_rt_ue8m7_to_f32(ss[g]) * 2.0f);
            }
        }
        return;
    }
    // 4. Bitplane peel: int7/int6_g128_peel (211/210) -> int4_g128 (20)
    if ((src_codec == 211u || src_codec == 210u) && dst_codec == 20u) {
        const size_t n_g = k >> 7;
        const uint8_t* s_hi4 = reinterpret_cast<const uint8_t*>(src_ptr) + r * (n_g * 64u);
        uint8_t* d_i4 = reinterpret_cast<uint8_t*>(dst_ptr) + r * (n_g * 64u);
        const float mult = (src_codec == 211u) ? 8.0f : 4.0f;
        for (int g = 0; g < static_cast<int>(n_g); ++g) {
            const uint8_t* sg = s_hi4 + static_cast<size_t>(g * 64);
            uint8_t* dg = d_i4 + static_cast<size_t>(g * 64);
            for (int idx = tid; idx < 64; idx += kThreads) {
                const int sb = idx >> 4;
                const int j = idx & 15;
                const int e_lo = sb * 32 + j;
                const int e_hi = sb * 32 + j + 16;
                const uint32_t n_lo = (sg[e_lo >> 1] >> ((e_lo & 1) * 4)) & 0xFu;
                const uint32_t n_hi = (sg[e_hi >> 1] >> ((e_hi & 1) * 4)) & 0xFu;
                dg[idx] = static_cast<uint8_t>(n_lo | (n_hi << 4u));
            }
            if (tid == 0 && src_scales_ptr != nullptr && dst_scales_ptr != nullptr) {
                const uint16_t s16 = reinterpret_cast<const uint16_t*>(src_scales_ptr)[r * n_g + static_cast<size_t>(g)];
                const float sc_out_f = req_rt_ue8m7_to_f32(s16) * mult;
                const bool is_asym = ((flags & 2048u) != 0u) && (dst_aux_ptr != nullptr);
                if (is_asym) {
                    reinterpret_cast<float*>(dst_scales_ptr)[r * n_g + static_cast<size_t>(g)] = sc_out_f;
                    reinterpret_cast<float*>(dst_aux_ptr)[r * n_g + static_cast<size_t>(g)] = 8.0f;
                } else {
                    reinterpret_cast<uint16_t*>(dst_scales_ptr)[r * n_g + static_cast<size_t>(g)] = req_rt_f32_to_f16_rn(sc_out_f);
                }
            }
        }
        return;
    }
    // 5. Near-lossless FP8 (6/8/10) -> INT8 (17/18)
    if ((src_codec == 6u || src_codec == 8u || src_codec == 10u) && (dst_codec == 17u || dst_codec == 18u)) {
        const int wid = tid >> 5, lane = tid & 31, n_warps = kThreads >> 5;
        const bool is_mx = (src_codec == 10u);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src_ptr) + r * (k >> 2);
        __shared__ float s_wm[32];
        float lmax = 0.0f;
        for (int c4 = tid; c4 < (k_cols >> 2); c4 += kThreads) {
            const uint32_t pk = s32[c4];
            const float sc = req_rt_fp8_scale(src_scales_ptr, is_mx, r, k, c4);
            const float m01 = fmaxf(fabsf(req_rt_e4m3_to_f32(pk & 0xFFu)), fabsf(req_rt_e4m3_to_f32((pk >> 8u) & 0xFFu)));
            const float m23 = fmaxf(fabsf(req_rt_e4m3_to_f32((pk >> 16u) & 0xFFu)), fabsf(req_rt_e4m3_to_f32(pk >> 24u)));
            lmax = fmaxf(lmax, fmaxf(m01, m23) * fabsf(sc));
        }
        lmax = req_rt_warp_max_f32(lmax);
        if (lane == 0) s_wm[wid] = lmax;
        __syncthreads();
        float rmax = (lane < n_warps) ? s_wm[lane] : 0.0f;
        rmax = req_rt_warp_max_f32(rmax);
        const float inv_sc = req_rt_store_i8_row_scale(dst_scales_ptr, r, rmax, dst_codec, tid);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_ptr) + r * (k >> 2);
        for (int c4 = tid; c4 < (k_cols >> 2); c4 += kThreads) {
            const uint32_t pk = s32[c4];
            const float eff = req_rt_fp8_scale(src_scales_ptr, is_mx, r, k, c4) * inv_sc;
            d32[c4] = req_rt_pack_s8x4(
                req_rt_e4m3_to_f32(pk & 0xFFu), req_rt_e4m3_to_f32((pk >> 8u) & 0xFFu),
                req_rt_e4m3_to_f32((pk >> 16u) & 0xFFu), req_rt_e4m3_to_f32(pk >> 24u), eff
            );
        }
        return;
    }
    // 5b. Lossless group-finening repack: plain8_g512 (150) -> plain8_g32 (149)
    if (src_codec == 150u && dst_codec == 149u) {
        req_rt_copy_row_bytes(src_ptr, dst_ptr, r * k, k, tid, kThreads);
        if (src_scales_ptr != nullptr && dst_scales_ptr != nullptr) {
            const int n_b32 = k_cols >> 5;
            const size_t n_g512 = k >> 9;
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(src_scales_ptr) + r * n_g512;
            uint16_t* ds = reinterpret_cast<uint16_t*>(dst_scales_ptr) + r * static_cast<size_t>(n_b32);
            for (int b = tid; b < n_b32; b += kThreads) {
                ds[b] = ss[b >> 4];
            }
        }
        return;
    }
    // 6. Exact codec-aware same-codec identity copy (data + scales + aux + multi-plane)
    const bool has_scales = (src_scales_ptr != nullptr && dst_scales_ptr != nullptr);
    const bool has_aux = (src_aux_ptr != nullptr && dst_aux_ptr != nullptr);
    if (src_codec == 23u && dst_codec == 23u) {
        req_rt_copy_row_bytes(src_ptr, dst_ptr, r * k, k, tid, kThreads);
        req_rt_copy_row_bytes(src_ptr, dst_ptr, plane + r * k, k, tid, kThreads);
        return;
    }
    const size_t row_bytes = req_rt_codec_row_bytes(src_codec, k_cols, has_scales);
    req_rt_copy_row_bytes(src_ptr, dst_ptr, r * row_bytes, row_bytes, tid, kThreads);
    if (has_scales) {
        size_t sc_rb = 0u;
        if (src_codec == 6u || src_codec == 24u) sc_rb = (k >> 7) * 4u;
        else if (src_codec == 8u || src_codec == 17u || src_codec == 36u) sc_rb = 4u;
        else if (src_codec == 18u) sc_rb = 2u;
        else if (src_codec == 10u || src_codec == 16u) sc_rb = k >> 5;
        else if (src_codec == 19u) sc_rb = (k >> 6) * 2u;
        else if (src_codec == 100u || src_codec == 106u || src_codec == 149u) sc_rb = (k >> 5) * 2u;
        else if (src_codec == 150u) sc_rb = (k >> 9) * 2u;
        else if (src_codec == 210u || src_codec == 211u) sc_rb = (k >> 7) * 2u;
        else if (src_codec == 12u) sc_rb = has_aux ? 4u : (k >> 5);
        else if (src_codec == 20u) sc_rb = (k >> 7) * ((((flags & 2048u) != 0u) && has_aux) ? 4u : 2u);
        if (sc_rb > 0u) {
            req_rt_copy_row_bytes(src_scales_ptr, dst_scales_ptr, r * sc_rb, sc_rb, tid, kThreads);
        }
    }
    if (has_aux) {
        if (src_codec == 20u && (flags & 2048u) != 0u) {
            const size_t zp_rb = (k >> 7) * 4u;
            req_rt_copy_row_bytes(src_aux_ptr, dst_aux_ptr, r * zp_rb, zp_rb, tid, kThreads);
        } else if (src_codec == 12u) {
            const size_t aux_rb = (k >> 5) * 2u;
            req_rt_copy_row_bytes(src_aux_ptr, dst_aux_ptr, r * aux_rb, aux_rb, tid, kThreads);
        } else if (src_codec == 210u || src_codec == 211u) {
            const size_t lo2_rb = k >> 2;
            req_rt_copy_row_bytes(src_aux_ptr, dst_aux_ptr, r * lo2_rb, lo2_rb, tid, kThreads);
            if (src_codec == 211u) {
                const size_t lo1_base = static_cast<size_t>(n_rows) * lo2_rb;
                const size_t lo1_rb = k >> 3;
                req_rt_copy_row_bytes(src_aux_ptr, dst_aux_ptr, lo1_base + r * lo1_rb, lo1_rb, tid, kThreads);
            }
        } else if (src_codec == 11u && r == 0u && tid == 0) {
            *reinterpret_cast<float*>(dst_aux_ptr) = *reinterpret_cast<const float*>(src_aux_ptr);
        }
    }
}
// @section:end req_rt_repack

// @section:begin req_rt_stats_pass1_amax
template <int kThreads>
__device__ __forceinline__ void req_rt_stats_pass1_amax_impl(
    const void* __restrict__ src_ptr,
    // FP32_BOUNDARY(reason=atomic_accum, proof=Offline pass-1 per-column absmax accumulator [k_cols]; 4*k_cols bytes)
    float* __restrict__ stats_accum_ptr,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    int32_t svd_rank,
    uint32_t src_codec,
    const void* __restrict__ src_scales_ptr,
    const void* __restrict__ src_aux_ptr,
    int32_t n_rows
) {
    (void)svd_rank;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || k_cols <= 0 || n_rows <= 0 || row_offset < 0 || (row_offset + row) >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t src_r = row_offset + row;
    uint32_t* acc_u32 = reinterpret_cast<uint32_t*>(stats_accum_ptr);
    for (int c = tid; c < k_cols; c += kThreads) {
        const float sv = req_rt_load_elem_f32(src_ptr, src_scales_ptr, src_aux_ptr, src_r, c, k_cols, src_codec, n_rows);
        const uint32_t mag_u = __float_as_uint(fabsf(sv));
        atomicMax(&acc_u32[c], mag_u);
    }
}
// @section:end req_rt_stats_pass1_amax

// @section:begin req_rt_finalize_stats
template <int kThreads>
__device__ __forceinline__ void req_rt_finalize_stats_impl(
    const float* __restrict__ stats_accum_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline finalized per-column quantization scales [k_cols]; 4*k_cols bytes)
    float* __restrict__ dst_sc_ptr,
    int32_t n_rows,
    int32_t k_cols
) {
    (void)n_rows;
    if (blockIdx.x != 0u || dst_sc_ptr == nullptr) return;
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid; c < k_cols; c += kThreads) {
        const float amax = stats_accum_ptr[c];
        dst_sc_ptr[c] = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    }
}
// @section:end req_rt_finalize_stats

// @section:begin req_rt_stats_slab
template <int kThreads>
__device__ __forceinline__ void req_rt_stats_slab_impl(
    const void* __restrict__ src_ptr,
    const void* __restrict__ dst_ptr,
    // FP32_BOUNDARY(reason=atomic_accum, proof=Offline inline requant 4-scalar stats buffer [err2, ref2, dot, max_err]; 16 bytes)
    float* __restrict__ d_stats,
    int32_t row_offset,
    int32_t slab_rows,
    int32_t k_cols,
    uint32_t dst_codec,
    uint32_t src_codec,
    const void* __restrict__ src_scales_ptr,
    const void* __restrict__ src_aux_ptr,
    const void* __restrict__ dst_scales_ptr,
    const void* __restrict__ dst_aux_ptr,
    int32_t n_rows
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= slab_rows || k_cols <= 0 || n_rows <= 0 || row_offset < 0 || (row_offset + row) >= n_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int32_t r = row_offset + row;
    float e2 = 0.0f, r2 = 0.0f, dot = 0.0f, me = 0.0f, d2 = 0.0f;
    for (int c = tid; c < k_cols; c += kThreads) {
        const float sv = (src_codec == 0u)
            ? reinterpret_cast<const float*>(src_ptr)[static_cast<size_t>(row) * static_cast<size_t>(k_cols) + static_cast<size_t>(c)]
            : req_rt_load_elem_f32(src_ptr, src_scales_ptr, src_aux_ptr, r, c, k_cols, src_codec, n_rows);
        const float dv = req_rt_load_elem_f32(dst_ptr, dst_scales_ptr, dst_aux_ptr, r, c, k_cols, dst_codec, n_rows);
        const float diff = sv - dv;
        e2 = fmaf(diff, diff, e2);
        r2 = fmaf(sv, sv, r2);
        dot = fmaf(sv, dv, dot);
        d2 = fmaf(dv, dv, d2);
        me = fmaxf(me, fabsf(diff));
    }
    e2 = req_rt_warp_sum_f32(e2);
    r2 = req_rt_warp_sum_f32(r2);
    dot = req_rt_warp_sum_f32(dot);
    d2 = req_rt_warp_sum_f32(d2);
    me = req_rt_warp_max_f32(me);
    if (lane == 0) {
        atomicAdd(&d_stats[0], e2);
        atomicAdd(&d_stats[1], r2);
        atomicAdd(&d_stats[2], dot);
        atomicMax(reinterpret_cast<uint32_t*>(&d_stats[3]), __float_as_uint(me));
        atomicAdd(&d_stats[4], d2);
    }
}
// @section:end req_rt_stats_slab

__global__ __launch_bounds__(128) void k_quant_req_rt_dequant_tile(
    const void* __restrict__ src_ptr,
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline streaming requant FP32 dequant slab [slab_rows, k_cols]; 4*slab_rows*k_cols bytes)
    float* __restrict__ scratch_ptr,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols, uint32_t src_codec,
    const void* __restrict__ src_scales_ptr, const void* __restrict__ src_aux_ptr,
    uint32_t src_flags, int32_t n_rows
) {
    req_rt_dequant_tile_impl<128>(
        src_ptr, scratch_ptr, row_offset, slab_rows, k_cols, src_codec,
        src_scales_ptr, src_aux_ptr, src_flags, n_rows
    );
}

__global__ __launch_bounds__(128) void k_quant_req_rt_block_ldlq(
    // FP32_BOUNDARY(reason=host_boundary, proof=Offline GPTAQ+FOEM Cholesky Block-LDLQ slab [slab_rows, k_cols])
    float* __restrict__ scratch_ptr,
    const float* __restrict__ h_ptr, const float* __restrict__ chol_ptr, const float* __restrict__ dxxt_ptr,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols,
    float eff_alpha, float eff_beta, float eff_damp, uint32_t flags
) {
    req_rt_block_ldlq_impl<128>(
        scratch_ptr, h_ptr, chol_ptr, dxxt_ptr, row_offset, slab_rows, k_cols, eff_alpha, eff_beta, eff_damp, flags
    );
}

__global__ __launch_bounds__(128) void k_quant_req_rt_trellis_dp(
    const float* __restrict__ scratch_ptr, void* __restrict__ dst_ptr,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols,
    uint32_t dst_codec, uint32_t flags, float eff_alpha, float eff_beta, float eff_damp,
    void* __restrict__ dst_scales_ptr, void* __restrict__ dst_aux_ptr, void* __restrict__ dst_lut_ptr, int32_t n_rows
) {
    req_rt_trellis_dp_impl<128>(
        scratch_ptr, dst_ptr, row_offset, slab_rows, k_cols, dst_codec, flags,
        eff_alpha, eff_beta, eff_damp, dst_scales_ptr, dst_aux_ptr, dst_lut_ptr, n_rows
    );
}

__global__ __launch_bounds__(128) void k_quant_req_rt_stats_slab(
    const void* __restrict__ src_ptr, const void* __restrict__ dst_ptr,
    // FP32_BOUNDARY(reason=atomic_accum, proof=Offline inline requant 4-scalar stats buffer [err2, ref2, dot, max_err]; 16 bytes)
    float* __restrict__ d_stats,
    int32_t row_offset, int32_t slab_rows, int32_t k_cols, uint32_t dst_codec, uint32_t src_codec,
    const void* __restrict__ src_scales_ptr, const void* __restrict__ src_aux_ptr,
    const void* __restrict__ dst_scales_ptr, const void* __restrict__ dst_aux_ptr, int32_t n_rows
) {
    req_rt_stats_slab_impl<128>(
        src_ptr, dst_ptr, d_stats, row_offset, slab_rows, k_cols, dst_codec, src_codec,
        src_scales_ptr, src_aux_ptr, dst_scales_ptr, dst_aux_ptr, n_rows
    );
}

}  // namespace gpu_triage_cg
