#pragma once
// Canonical target-rung CUDA inline-PTX and SWAR primitives for `gpu_diag.py codegen`.
// Each `@prim:begin <tag>` .. `@prim:end <tag>` block is self-contained and ASCII-clean.
// Standalone codegen extracts ONLY the primitives required by the chosen (op, quant, sm),
// guaranteeing zero unused `__device__` helpers and zero `#if __CUDA_ARCH__` guards.

#include <cstdint>

namespace gpu_triage_cg {

// @prim:begin dp4a_s8
__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
    return __dp4a(a, b, c);
}
// @prim:end dp4a_s8

// @prim:begin ldg_ef_u32_sm80
__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* ptr) {
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}
// @prim:end ldg_ef_u32_sm80

// @prim:begin ldg_ef_u32_legacy
__device__ __forceinline__ uint32_t ldg_ef_u32(const uint32_t* ptr) {
    return __ldcs(ptr);
}
// @prim:end ldg_ef_u32_legacy

// @prim:begin ldg_ef_u4_sm80
__device__ __forceinline__ uint4 ldg_ef_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}
// @prim:end ldg_ef_u4_sm80

// @prim:begin ldg_ef_u4_legacy
__device__ __forceinline__ uint4 ldg_ef_u4(const uint4* ptr) {
    return __ldcs(ptr);
}
// @prim:end ldg_ef_u4_legacy

// @prim:begin ldg_ef_u2_sm80
__device__ __forceinline__ uint2 ldg_ef_u2(const uint2* ptr) {
    uint2 v;
    asm("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}
// @prim:end ldg_ef_u2_sm80

// @prim:begin ldg_ef_u2_legacy
__device__ __forceinline__ uint2 ldg_ef_u2(const uint2* ptr) {
    return __ldcs(ptr);
}
// @prim:end ldg_ef_u2_legacy

// @prim:begin i2f_magic
// Exact signed int32 -> float without I2F for |x| < 2^22 (max 32-elem int8*int8 sum is 516,128).
__device__ __forceinline__ float i2f_magic(int32_t x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}
// @prim:end i2f_magic

// @prim:begin f16_bits_to_f32
__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
// @prim:end f16_bits_to_f32

// @prim:begin e8m0_to_f32
__device__ __forceinline__ float e8m0_to_f32(uint8_t exp_bits) {
    return __uint_as_float(static_cast<uint32_t>(exp_bits) << 23u);
}
// @prim:end e8m0_to_f32

// @prim:begin q4_swar_s8
// Unpack 4 unsigned 4-bit nibbles (either low or high nibble per byte) to signed int8x4 (q - 8).
__device__ __forceinline__ int32_t q4_nibbles_to_s8x4(uint32_t packed_word, uint32_t shift_bits) {
    uint32_t shifted = packed_word >> shift_bits;
    uint32_t masked;
    asm("lop3.b32 %0, %1, 0x0F0F0F0F, 0, 0xC0;" : "=r"(masked) : "r"(shifted));
    return static_cast<int32_t>(__vsub4(masked, 0x08080808u));
}
// @prim:end q4_swar_s8

// @prim:begin mxfp4_raw4_s8
// Silicon-proven 4-op inline-PTX E2M1 -> int8x4 (exact 2x scale; fold 0.5f into block scale).
// Handles negative zero (0b1000 -> 0) automatically via per-byte __vsub4(pos, neg).
// MUST use inline PTX `prmt.b32` (never CUDA C++ `__byte_perm`, which strips bit 3).
__device__ __forceinline__ int32_t mxfp4_raw4_s8(uint32_t nib4) {
    uint32_t pos, neg;
    asm("prmt.b32 %0, 0x03020100, 0x0c080604, %1;" : "=r"(pos) : "r"(nib4));
    asm("prmt.b32 %0, 0x03020100, 0x0c080604, %1;" : "=r"(neg) : "r"(nib4 ^ 0x8888u));
    return static_cast<int32_t>(((pos | 0x80808080u) - neg) ^ 0x80808080u);
}
// @prim:end mxfp4_raw4_s8

// @prim:begin mxfp4_s3_s8
// Load-gated MXFP4 (exp_off in 0..3 -> max 12<<3 = 96 <= 127) -> exact int8x4 in 4 ops (kScaleK=0).
// Auto-sanitizes -0 (0b1000 -> 0); caller folds 0.5f * 2^(e_min - 127) into row epilogue scale.
__device__ __forceinline__ uint32_t mxfp4_s3_4(uint32_t nib4, uint32_t exp_off) {
    const uint32_t p_lo = 0x03020100u << exp_off;
    const uint32_t p_hi = 0x0C080604u << exp_off;
    uint32_t pos, neg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(p_lo), "r"(p_hi), "r"(nib4));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(p_lo), "r"(p_hi), "r"(nib4 ^ 0x8888u));
    return __vsub4(pos, neg);
}
// @prim:end mxfp4_s3_s8

// @prim:begin dp4a_u8s8
__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}
// @prim:end dp4a_u8s8

// @prim:begin prmt_lo16
__device__ __forceinline__ uint32_t prmt_lo16(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// @prim:end prmt_lo16

// @prim:begin table16_dec8
// Branchless 0-SMEM 16-entry nonlinear int8 codebook decode (4 register words -> 8 signed int8 weights).
// Uses __byte_perm (intentional bit-3 masking inside low/high halves + bit-3 selector mux).
// Returns compact 2-word struct by value (KB: eliminates out-param STL/LDL local spills).
struct U32Pair {
    uint32_t lo;
    uint32_t hi;
};

__device__ __forceinline__ U32Pair table16_decode8(
    uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3
) {
    const uint32_t sel0 = 0x3210u | ((q4 & 0x8888u) >> 1u);
    const uint32_t lo4 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel0);
    const uint32_t qhi = q4 >> 16u;
    const uint32_t sel1 = 0x3210u | ((qhi & 0x8888u) >> 1u);
    const uint32_t hi4 = __byte_perm(__byte_perm(t0, t1, qhi), __byte_perm(t2, t3, qhi), sel1);
    return U32Pair{lo4, hi4};
}
// @prim:end table16_dec8

// @prim:begin sym64_swar_neg
// 64x symmetry-factored 4D int8x4 codebook decode: 1x shf.r.wrap.b32 + carryless SWAR negate (0 PRMT).
// Base table entries MUST stay in symmetric [-127, +127] to avoid -128 two's-complement wrap.
__device__ __forceinline__ uint32_t sym64_swar_neg(uint32_t val, uint32_t rot_bits, uint32_t sb) {
    uint32_t rv;
    asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(rv) : "r"(val), "r"(rot_bits));
    const uint32_t m1 = (sb * 0x00204081u) & 0x01010101u;
    const uint32_t x = (m1 * 0xFFu) ^ rv;
    return ((x & 0x7F7F7F7Fu) + m1) ^ (x & 0x80808080u);
}
// @prim:end sym64_swar_neg

// @prim:begin trellis_k0
// Procedural bit-ring trellis hash constants (0-LUT SWAR).
__device__ __forceinline__ uint32_t trellis_k0(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xA4B0A0D3u : ((i == 1u) ? 0x56A38BFBu : ((i == 2u) ? 0x67BC822Du : 0xED744423u));
}
// @prim:end trellis_k0

// @prim:begin trellis_k1
__device__ __forceinline__ uint32_t trellis_k1(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xCA260199u : ((i == 1u) ? 0xE0A3BAE7u : ((i == 2u) ? 0x30541CA5u : 0x6764AA37u));
}
// @prim:end trellis_k1

// @prim:begin trellis_ring_state
__device__ __forceinline__ uint32_t trellis_ring_state(uint32_t c_lo, uint32_t c_hi, uint32_t tg) {
    return (tg == 3u) ? c_lo : __funnelshift_l(c_lo, c_hi, (tg + 1u) << 3u);
}
// @prim:end trellis_ring_state

// @prim:begin trellis_q3_op
__device__ __forceinline__ uint32_t trellis_q3_u8x4(uint32_t st, uint32_t k0, uint32_t k1) {
    const uint32_t a = st * k0;
    const uint32_t b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
}
// @prim:end trellis_q3_op

// @prim:begin trellis_q4_op
__device__ __forceinline__ uint32_t trellis_q4_u8x4(uint32_t st, uint32_t k0, uint32_t k1) {
    const uint32_t a = st * k0;
    const uint32_t b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4u) & 0x0F0F0F0Fu));
}
// @prim:end trellis_q4_op

// @prim:begin warp_sum_f32
__device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}
// @prim:end warp_sum_f32

// @prim:begin warp_sum_i32
__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
// @prim:end warp_sum_i32

// @prim:begin warp_sum_i32_sm80
__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    int32_t res;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(v));
    return res;
}
// @prim:end warp_sum_i32_sm80

// @prim:begin warp_max_f32
// Signed warp max for arbitrary finite floats (handles negative logits cleanly).
__device__ __forceinline__ float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}
// @prim:end warp_max_f32

// @prim:begin fast_sigmoid_sm75
// Single-MUFU sigmoid: 0.5 + 0.5 * tanh.approx.f32(0.5 * x) on sm_75+.
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}
// @prim:end fast_sigmoid_sm75

// @prim:begin fast_sigmoid_legacy
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}
// @prim:end fast_sigmoid_legacy

// @prim:begin fast_tanh_sm75
// Single-MUFU tanh.approx.f32 for Gemma-style logit softcapping on sm_75+.
__device__ __forceinline__ float fast_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}
// @prim:end fast_tanh_sm75

// @prim:begin fast_tanh_legacy
__device__ __forceinline__ float fast_tanh_f32(float x) {
    return tanhf(x);
}
// @prim:end fast_tanh_legacy

// @prim:begin extract_s8_i2f
// Extract signed int8 byte `idx` (0..3) from packed int32 and convert to float via zero-I2F 0x4B400000.
__device__ __forceinline__ float extract_s8_f32(int32_t word, int byte_idx) {
    int32_t s = (word << (24 - (byte_idx << 3))) >> 24;
    return __int_as_float(s + 0x4B400000) - 12582912.0f;
}
// @prim:end extract_s8_i2f

// @prim:begin warp_max_nonneg_sm80
// Fast warp max for non-negative finite floats (v >= 0.0f) via sm_80+ REDUX.MAX.U32.
__device__ __forceinline__ float warp_max_nonneg_f32(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t res;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(bits));
    return __uint_as_float(res);
}
// @prim:end warp_max_nonneg_sm80

// @prim:begin warp_max_nonneg_legacy
__device__ __forceinline__ float warp_max_nonneg_f32(float v) {
    uint32_t bits = __float_as_uint(v);
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 16));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 8));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 4));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 2));
    bits = max(bits, __shfl_xor_sync(0xFFFFFFFFu, bits, 1));
    return __uint_as_float(bits);
}
// @prim:end warp_max_nonneg_legacy

// @prim:begin warp_reduce_absmax_nan_u32_sm80
// NaN-propagating warp absmax via uint32 bit-max + sm_80+ REDUX.MAX.U32 (unlike fmaxf which swallows NaN).
__device__ __forceinline__ uint32_t absmax_bits_u32(uint32_t acc, float v) {
    const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
    return (ab > acc) ? ab : acc;
}

__device__ __forceinline__ uint32_t warp_reduce_absmax_nan_u32(uint32_t um) {
    uint32_t res;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(um));
    return res;
}
// @prim:end warp_reduce_absmax_nan_u32_sm80

// @prim:begin warp_reduce_absmax_nan_u32_legacy
// NaN-propagating warp absmax via uint32 bit-max + XOR butterfly (unlike fmaxf which swallows NaN).
__device__ __forceinline__ uint32_t absmax_bits_u32(uint32_t acc, float v) {
    const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
    return (ab > acc) ? ab : acc;
}

__device__ __forceinline__ uint32_t warp_reduce_absmax_nan_u32(uint32_t um) {
    um = max(um, __shfl_xor_sync(0xFFFFFFFFu, um, 16));
    um = max(um, __shfl_xor_sync(0xFFFFFFFFu, um, 8));
    um = max(um, __shfl_xor_sync(0xFFFFFFFFu, um, 4));
    um = max(um, __shfl_xor_sync(0xFFFFFFFFu, um, 2));
    um = max(um, __shfl_xor_sync(0xFFFFFFFFu, um, 1));
    return um;
}
// @prim:end warp_reduce_absmax_nan_u32_legacy

// @prim:begin quant_s8_cvt_helper
__device__ __forceinline__ int32_t quant_s8_one(float v, float inv_scale) {
    return __float_as_int(fminf(fmaxf(v * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
}
// @prim:end quant_s8_cvt_helper

// @prim:begin quant_s8_sum_cvt_helper
struct QuantS8x4Sum {
    int32_t q0, q1, q2, q3;
};

__device__ __forceinline__ QuantS8x4Sum quant_s8_cvt4_sum(
    float v0, float v1, float v2, float v3, float inv_scale, int32_t& qsum
) {
    const int32_t q0 = quant_s8_one(v0, inv_scale), q1 = quant_s8_one(v1, inv_scale);
    const int32_t q2 = quant_s8_one(v2, inv_scale), q3 = quant_s8_one(v3, inv_scale);
    qsum += (q0 + q1) + (q2 + q3);
    return QuantS8x4Sum{q0, q1, q2, q3};
}
// @prim:end quant_s8_sum_cvt_helper

// @prim:begin pack_s8x4_sm80_helper
__device__ __forceinline__ uint32_t pack_s8x4_sm80(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    uint32_t hi16, packed;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(hi16) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(q1), "r"(q0), "r"(hi16));
    return packed;
}
// @prim:end pack_s8x4_sm80_helper

// @prim:begin pack_s8x4_legacy_helper
__device__ __forceinline__ uint32_t pack_s8x4_legacy(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
}
// @prim:end pack_s8x4_legacy_helper

// @prim:begin quant_pack_sm80
// Zero-F2I symmetric INT8 quantization + pack (4 floats -> uint32_t int8x4) on sm_80+.
// Uses +12582912.0f magic bias (exact RNE for |v| <= 127) and reversed-order cvt.pack.sat.s8.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    return pack_s8x4_sm80(quant_s8_one(v0, inv_scale), quant_s8_one(v1, inv_scale), quant_s8_one(v2, inv_scale), quant_s8_one(v3, inv_scale));
}
// @prim:end quant_pack_sm80

// @prim:begin quant_pack_legacy
// Zero-F2I symmetric INT8 quantization + pack (4 floats -> uint32_t int8x4) for sm_61..sm_75.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    return pack_s8x4_legacy(quant_s8_one(v0, inv_scale), quant_s8_one(v1, inv_scale), quant_s8_one(v2, inv_scale), quant_s8_one(v3, inv_scale));
}
// @prim:end quant_pack_legacy

// @prim:begin fast_silu_sm75
// Single-MUFU SiLU: 0.5 * x * (1 + tanh.approx.f32(0.5 * x)) (+86.8% over EX2+RCP on sm_89).
__device__ __forceinline__ float fast_silu_f32(float x) {
    float half_x = 0.5f * x;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(half_x));
    return half_x * (1.0f + t);
}
// @prim:end fast_silu_sm75

// @prim:begin fast_silu_legacy
__device__ __forceinline__ float fast_silu_f32(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}
// @prim:end fast_silu_legacy

// @prim:begin cp_async_base_sm80
__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kWaitGroups>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(kWaitGroups) : "memory");
}
// @prim:end cp_async_base_sm80

// @prim:begin cp_async_cg16_sm80
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
// @prim:end cp_async_cg16_sm80

// @prim:begin ldmatrix_x4_sm75
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory"
    );
}
// @prim:end ldmatrix_x4_sm75

// @prim:begin ldmatrix_x4_trans_sm75
__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory"
    );
}
// @prim:end ldmatrix_x4_trans_sm75

// @prim:begin ldmatrix_x2_sm75
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
        : "memory"
    );
}
// @prim:end ldmatrix_x2_sm75

// @prim:begin ldmatrix_x1_sm75
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
        : "=r"(r0)
        : "r"(smem_addr)
        : "memory"
    );
}
// @prim:end ldmatrix_x1_sm75

// @prim:begin smem_addr_only
__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
// @prim:end smem_addr_only

// @prim:begin mma_imma_sm80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_sm80

// @prim:begin mma_imma_sm75
__device__ __forceinline__ void mma_s8_m8n8k16(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0,
    int32_t c0, int32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1)
    );
}
// @prim:end mma_imma_sm75

// @prim:begin swizzle_xor
// Closed-form 0-BC XOR swizzle on 16B (uint4) columns:
//   32B/row -> shift=2, mask=1; 64B/row -> shift=1, mask=3; 128B/row -> shift=0, mask=7.
__device__ __forceinline__ int swizzle_col_u4(int row, int col_u4, int shift, int mask) {
    return col_u4 ^ ((row >> shift) & mask);
}
// @prim:end swizzle_xor

// @prim:begin cp_async_l2_sm80
__device__ __forceinline__ void cp_async_cg_l2_16(uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}
// @prim:end cp_async_l2_sm80

// @prim:begin cta_swizzle
// L2-bounded GROUP_M CTA swizzle: walks GROUP_M-tall M-strips before advancing N to keep A in L2.
__device__ __forceinline__ uint64_t cta_swizzle_group_m(
    int grid_m, int grid_n, int group_m
) {
    if (group_m <= 1) {
        return (static_cast<uint64_t>(blockIdx.y) << 32u) | static_cast<uint64_t>(blockIdx.x);
    }
    const int linear = static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
    const int group_size = group_m * grid_n;
    const int grp = linear / group_size;
    const int rem = linear - grp * group_size;
    const int first_m = grp * group_m;
    const int cur_gm = min(group_m, grid_m - first_m);
    const uint64_t bm_idx = static_cast<uint64_t>(first_m + (rem % cur_gm));
    const uint64_t bn_idx = static_cast<uint64_t>(rem / cur_gm);
    return (bm_idx << 32u) | bn_idx;
}
// @prim:end cta_swizzle

// @prim:begin mma_imma_u8s8_sm80
__device__ __forceinline__ void mma_u8s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_u8s8_sm80

// @prim:begin mma_imma_s8u8_sm80
__device__ __forceinline__ void mma_s8u8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_s8u8_sm80

// @prim:begin mma_imma_u8u8_sm80
__device__ __forceinline__ void mma_u8u8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_u8u8_sm80

// @prim:begin quant_pack_sum_sm80
// Zero-F2I symmetric INT8 quant + pack + int32 row sum (needed for unsigned trellis centering) on sm_80+.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4_sum(
    float v0, float v1, float v2, float v3, float inv_scale, int32_t& qsum
) {
    const QuantS8x4Sum q = quant_s8_cvt4_sum(v0, v1, v2, v3, inv_scale, qsum);
    return pack_s8x4_sm80(q.q0, q.q1, q.q2, q.q3);
}
// @prim:end quant_pack_sum_sm80

// @prim:begin quant_pack_sum_legacy
// Zero-F2I symmetric INT8 quant + pack + int32 row sum for sm_61..sm_75.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4_sum(
    float v0, float v1, float v2, float v3, float inv_scale, int32_t& qsum
) {
    const QuantS8x4Sum q = quant_s8_cvt4_sum(v0, v1, v2, v3, inv_scale, qsum);
    return pack_s8x4_legacy(q.q0, q.q1, q.q2, q.q3);
}
// @prim:end quant_pack_sum_legacy

// @prim:begin vabsdiff4_sq_u8
// Pure-INT squared L2 distance across 4 packed uint8 elements via __vabsdiffu4 + dp4a.u32.u32 (0 I2F).
// Note: on sm_120a (nvcc 13.5), __vabsdiffu4 lowers to 2x VIMNMX.U8x4 + VIADD.U8x4 (4 insts with dp4a);
// for b == 0 byte sums NEVER call vabsdiff4 (5 insts) - use byte_sum_u8x4 (1x IDP.4A.U8.U8) instead.
__device__ __forceinline__ uint32_t vabsdiff4_sq_u8(uint32_t a, uint32_t b) {
    const uint32_t diff = __vabsdiffu4(a, b);
    uint32_t sq;
    asm("dp4a.u32.u32 %0, %1, %1, 0;" : "=r"(sq) : "r"(diff));
    return sq;
}
// @prim:end vabsdiff4_sq_u8

// @prim:begin byte_sum_u8x4
// Native 1-instruction unsigned byte sum (IDP.4A.U8.U8); replaces 5-inst sm_120a vabsdiff4(a, 0, 0).
__device__ __forceinline__ uint32_t byte_sum_u8x4(uint32_t a) {
    uint32_t s;
    asm("dp4a.u32.u32 %0, %1, %2, 0;" : "=r"(s) : "r"(a), "r"(0x01010101u));
    return s;
}
// @prim:end byte_sum_u8x4

// @prim:begin fwht128_warp
// Exact 128-point orthonormal Walsh-Hadamard transform across 32 lanes x 4 floats (0 SMEM, 0 BAR.SYNC).
__device__ __forceinline__ void fwht128_warp_inplace(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, step);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, step);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, step);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, step);
        float sgn = (lane & step) ? -1.0f : 1.0f;
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}
// @prim:end fwht128_warp

// @prim:begin ue8m7_to_f32
// Unsigned BF16 (UE8M7) block scale decode: 8-bit FP32 exponent (0 FP16 6.1e-5 subnormal cliff), 1 shift op.
__device__ __forceinline__ float ue8m7_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}
// @prim:end ue8m7_to_f32

// @prim:begin f32_to_ue8m7
// Unsigned BF16 (UE8M7) block scale encode with exact CEIL rounding for non-negative finite floats.
// Guarantees ue8m7_to_f32(f32_to_ue8m7(s)) >= s so peak elements NEVER clip (65x better i16_ue8m7 accuracy vs RNE!).
__device__ __forceinline__ uint16_t f32_to_ue8m7(float v) {
    // Pure-integer clamp preserves FP32 subnormals (1e-40..1.17e-38) even under --use_fast_math (-ftz=true).
    const uint32_t raw = __float_as_uint(v);
    const uint32_t u = ((raw & 0x80000000u) != 0u || raw > 0x7F800000u) ? 0u : raw;
    return static_cast<uint16_t>((u + 0xFFFFu) >> 16u);
}
// @prim:end f32_to_ue8m7

// @prim:begin i16_pack_zero_f2i
// Zero-F2I symmetric INT16x4 pack (4 floats -> uint2 of packed int16x2, 15-bit mantissa) via +12582912.0f + prmt.b32.
__device__ __forceinline__ uint2 quant_f32x4_to_i16x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    const int32_t q0 = __float_as_int(fminf(fmaxf(v0 * inv_scale, -32767.0f), 32767.0f) + 12582912.0f) - 0x4B400000;
    const int32_t q1 = __float_as_int(fminf(fmaxf(v1 * inv_scale, -32767.0f), 32767.0f) + 12582912.0f) - 0x4B400000;
    const int32_t q2 = __float_as_int(fminf(fmaxf(v2 * inv_scale, -32767.0f), 32767.0f) + 12582912.0f) - 0x4B400000;
    const int32_t q3 = __float_as_int(fminf(fmaxf(v3 * inv_scale, -32767.0f), 32767.0f) + 12582912.0f) - 0x4B400000;
    uint32_t p0, p1;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p0) : "r"(q0), "r"(q1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p1) : "r"(q2), "r"(q3));
    return make_uint2(p0, p1);
}
// @prim:end i16_pack_zero_f2i

// @prim:begin i2f_magic4_helper
__device__ __forceinline__ float4 i2f_magic_scale4(int32_t s0, int32_t s1, int32_t s2, int32_t s3, float scale) {
    return make_float4(
        (__int_as_float(s0 + 0x4B400000) - 12582912.0f) * scale,
        (__int_as_float(s1 + 0x4B400000) - 12582912.0f) * scale,
        (__int_as_float(s2 + 0x4B400000) - 12582912.0f) * scale,
        (__int_as_float(s3 + 0x4B400000) - 12582912.0f) * scale
    );
}
// @prim:end i2f_magic4_helper

// @prim:begin i16_unpack_zero_i2f
// Zero-I2F signed int16x4 unpack (uint2 -> float4 scaled by UE8M7 group scale) via arithmetic shift + 0x4B400000.
__device__ __forceinline__ float4 dequant_i16x4_to_f32x4(uint2 packed, float scale) {
    return i2f_magic_scale4(
        static_cast<int32_t>(packed.x << 16u) >> 16, static_cast<int32_t>(packed.x) >> 16,
        static_cast<int32_t>(packed.y << 16u) >> 16, static_cast<int32_t>(packed.y) >> 16, scale);
}
// @prim:end i16_unpack_zero_i2f

// @prim:begin i8_unpack_zero_i2f
// Zero-I2F signed int8x4 unpack (uint32_t -> float4 scaled by UE8M7 group scale) via 0x4B400000.
__device__ __forceinline__ float4 dequant_i8x4_to_f32x4(uint32_t packed, float scale) {
    const int32_t w = static_cast<int32_t>(packed);
    return i2f_magic_scale4((w << 24) >> 24, (w << 16) >> 24, (w << 8) >> 24, w >> 24, scale);
}
// @prim:end i8_unpack_zero_i2f

// @prim:begin cody_waite_exp2
// Zero-MUFU.EX2 base-2 exp2(y) via Cody-Waite 0x4B400000 + degree-5 Horner FFMA (eliminates XU_PIPE stall in softmax).
__device__ __forceinline__ float fast_exp2_cody_waite(float y) {
    const float yc = fminf(fmaxf(y, -125.5f), 127.0f);
    const float n_bias = yc + 12582912.0f;
    const int32_t n = __float_as_int(n_bias) - 0x4B400000;
    const float f = yc - (n_bias - 12582912.0f);
    float p = fmaf(0.0013333558f, f, 0.0096181291f);
    p = fmaf(p, f, 0.0555041087f);
    p = fmaf(p, f, 0.2402265070f);
    p = fmaf(p, f, 0.6931471806f);
    p = fmaf(p, f, 1.0f);
    const uint32_t scale_bits = static_cast<uint32_t>(n + 127) << 23u;
    return p * __uint_as_float(scale_bits);
}
// @prim:end cody_waite_exp2

// @prim:begin cody_waite_exp
// Zero-MUFU.EX2 fast exp(x) delegating to `fast_exp2_cody_waite` (eliminates XU_PIPE stall in softmax).
__device__ __forceinline__ float fast_exp_cody_waite(float x) {
    const float xc = fminf(fmaxf(x, -87.0f), 88.0f);
    return fast_exp2_cody_waite(xc * 1.4426950408889634f);
}
// @prim:end cody_waite_exp

// @prim:begin div_pos_i32
// Fast positive integer division avoiding slowpath /32-bit div (pow2 shift or rcp + 1-step correction).
__device__ __forceinline__ int div_pos_i32(int num, int den) {
    if (den <= 1) return num;
    if ((den & (den - 1)) == 0) return num >> (__ffs(den) - 1);
    const uint32_t un = static_cast<uint32_t>(num);
    const uint32_t ud = static_cast<uint32_t>(den);
    // Exact zero-F2I/I2F/MUFU division for 0 <= num, den < 2^23 (8M tokens) via 2^23 magic bias.
    const float fn = __int_as_float(static_cast<int>(0x4B000000u + un)) - 8388608.0f;
    const float fd = __int_as_float(static_cast<int>(0x4B000000u + ud)) - 8388608.0f;
    const uint32_t q0 = static_cast<uint32_t>(__float_as_int(fmaf(fn, fast_rcp_f32(fd), 8388608.0f)) - 0x4B000000);
    return static_cast<int>(((q0 + 1u) * ud <= un) ? (q0 + 1u) : ((q0 > 0u && q0 * ud > un) ? (q0 - 1u) : q0));
}
// @prim:end div_pos_i32

// @prim:begin q5_hi4_lo1_s8
// Unpack 4 x 5-bit values from split hi4 (4-bit nibble plane) + lo1 (1-bit residual plane) -> signed int8x4 [-16, +15].
// Uses SWAR 0x00204081 bit-spread + lop3.b32 + __vsub4; hi4 plane is bit-identical to k4v4 for zero-repack peel-hi4!
__device__ __forceinline__ int32_t q5_hi4_lo1_to_s8x4(uint32_t hi4_word, uint32_t hi_shift, uint32_t lo1_nib4) {
    const uint32_t hi_shifted = hi4_word >> hi_shift;
    uint32_t hi_masked;
    asm("lop3.b32 %0, %1, 0x0F0F0F0F, 0, 0xC0;" : "=r"(hi_masked) : "r"(hi_shifted));
    const uint32_t lo_bytes = (lo1_nib4 * 0x00204081u) & 0x01010101u;
    const uint32_t q5_u8 = (hi_masked << 1u) | lo_bytes;
    return static_cast<int32_t>(__vsub4(q5_u8, 0x10101010u));
}
// @prim:end q5_hi4_lo1_s8

// @prim:begin q3_lo2_hi1_s8
// Unpack 4 x 3-bit values from byte-striped lo2 (2-bit plane) + hi1 (1-bit plane) -> signed int8x4 [-4, +3].
__device__ __forceinline__ int32_t q3_lo2_hi1_to_s8x4(uint32_t lo2_word, uint32_t lo_shift, uint32_t hi1_nib4) {
    const uint32_t lo_shifted = lo2_word >> lo_shift;
    uint32_t lo_masked;
    asm("lop3.b32 %0, %1, 0x03030303, 0, 0xC0;" : "=r"(lo_masked) : "r"(lo_shifted));
    const uint32_t hi_bytes = ((hi1_nib4 * 0x00204081u) & 0x01010101u) << 2u;
    return static_cast<int32_t>(__vsub4(lo_masked | hi_bytes, 0x04040404u));
}
// @prim:end q3_lo2_hi1_s8

// @prim:begin q2_swar_s8
// Unpack 4 x 2-bit values from byte-striped lo2 plane -> signed int8x4 [-2, +1] in 2 ops (lop3 + __vsub4).
__device__ __forceinline__ int32_t q2_packed_to_s8x4(uint32_t lo2_word, uint32_t lo_shift) {
    const uint32_t lo_shifted = lo2_word >> lo_shift;
    uint32_t lo_masked;
    asm("lop3.b32 %0, %1, 0x03030303, 0, 0xC0;" : "=r"(lo_masked) : "r"(lo_shifted));
    return static_cast<int32_t>(__vsub4(lo_masked, 0x02020202u));
}
// @prim:end q2_swar_s8

// @prim:begin bmma_xor_popc_sm80
// Native 1-bit BMMA.168256.XOR.POPC (sm_80..sm_89 only, strictly p*q < 8 such as 1-bit KV coarse screening).
struct BmmaD4 {
    int32_t d0, d1, d2, d3;
};

__device__ __forceinline__ BmmaD4 bmma_m16n8k256_xor_popc(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    BmmaD4 d;
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                 : "=r"(d.d0), "=r"(d.d1), "=r"(d.d2), "=r"(d.d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    return d;
}
// @prim:end bmma_xor_popc_sm80

// @prim:begin bmma_and_popc_sm90
// Native 1-bit BMMA.168256.AND.POPC (sm_80..sm_90a, required on sm_90a where BMMA.XOR is absent).
struct BmmaAndD4 {
    int32_t d0, d1, d2, d3;
};

__device__ __forceinline__ BmmaAndD4 bmma_m16n8k256_and_popc(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    BmmaAndD4 d;
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                 : "=r"(d.d0), "=r"(d.d1), "=r"(d.d2), "=r"(d.d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    return d;
}
// @prim:end bmma_and_popc_sm90

// @prim:begin anti_licm_pin_u32
// Anti-LICM register pin barrier (KB: prevents ptxas from hoisting loads across phases into local stack spills).
__device__ __forceinline__ uint32_t pin_reg_anti_hoist(uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}
// @prim:end anti_licm_pin_u32

// @prim:begin fast_rcp_zero_mufu
// Zero-MUFU positive FP32 reciprocal via 0x7EF311C2u magic seed + 3 Newton-Raphson FFMA steps (0 MUFU.RCP, full FP32 precision).
__device__ __forceinline__ float fast_rcp_f32(float x) {
    const float y0 = __int_as_float(0x7EF311C2 - __float_as_int(x));
    const float y1 = y0 * fmaf(-x, y0, 2.0f);
    const float y2 = y1 * fmaf(-x, y1, 2.0f);
    return y2 * fmaf(-x, y2, 2.0f);
}
// @prim:end fast_rcp_zero_mufu

// @prim:begin mma_imma_s4_sm80
// Native INT4xINT4 Tensor Core MMA (sm_80..sm_89 ONLY; removed on sm_90a+ where ptxas emits CALL emulation).
__device__ __forceinline__ void mma_s4_m16n8k64(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_s4_sm80

// @prim:begin s4_w158_unpack
// 1-IMAD zero-borrow unpack of 8 ternary weights {00=0, 01=+1, 10=-1} into signed s4x8 {0x0, 0x1, 0xF}.
__device__ __forceinline__ uint32_t unpack_w158_s4x8_lo(uint32_t w) {
    return (w & 0x11111111u) + ((w >> 1u) & 0x11111111u) * 15u;
}
__device__ __forceinline__ uint32_t unpack_w158_s4x8_hi(uint32_t w) {
    return ((w >> 2u) & 0x11111111u) + ((w >> 3u) & 0x11111111u) * 15u;
}
// @prim:end s4_w158_unpack

// @prim:begin s4_w2_unpack
// 1-IMAD zero-borrow sign-extension of 8 two's-complement s2 weights {00=0, 01=+1, 10=-2, 11=-1} -> signed s4x8.
__device__ __forceinline__ uint32_t unpack_s2_s4x8_lo(uint32_t w) {
    return (w & 0x11111111u) + ((w >> 1u) & 0x11111111u) * 14u;
}
__device__ __forceinline__ uint32_t unpack_s2_s4x8_hi(uint32_t w) {
    return ((w >> 2u) & 0x11111111u) + ((w >> 3u) & 0x11111111u) * 14u;
}
// @prim:end s4_w2_unpack

// @prim:begin s4_split_s8x8
// Exact 2-nibble decomposition of 8 signed int8 activations (x in [-128, +119]) into signed s4x8 hi/lo pairs:
//   x == 16 * hi4 + lo4 identically (0 rounding loss, return-by-value struct, 0 out-param stack spills).
struct S4DualPair {
    uint32_t hi;
    uint32_t lo;
};

__device__ __forceinline__ S4DualPair split_s8x8_to_s4x8_pair(uint32_t w0, uint32_t w1) {
    const uint32_t h0 = (__vadd4(w0, 0x08080808u) >> 4u) & 0x0F0F0F0Fu;
    const uint32_t h1 = (__vadd4(w1, 0x08080808u) >> 4u) & 0x0F0F0F0Fu;
    const uint32_t l0 = w0 & 0x0F0F0F0Fu;
    const uint32_t l1 = w1 & 0x0F0F0F0Fu;
    return S4DualPair{
        __byte_perm(h0 | (h0 >> 4u), h1 | (h1 >> 4u), 0x6420u),
        __byte_perm(l0 | (l0 >> 4u), l1 | (l1 >> 4u), 0x6420u)
    };
}
// @prim:end s4_split_s8x8

// @prim:begin quant_pack_s4
// Zero-F2I symmetric INT4 quantization of 4 floats into 16 packed low bits (4 signed nibbles in [-7, +7]).
__device__ __forceinline__ uint32_t quant_f32x4_to_s4x4_lo16(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    const uint32_t q0 = static_cast<uint32_t>(__float_as_int(fminf(fmaxf(v0 * inv_scale, -7.0f), 7.0f) + 12582912.0f) - 0x4B400000) & 0xFu;
    const uint32_t q1 = static_cast<uint32_t>(__float_as_int(fminf(fmaxf(v1 * inv_scale, -7.0f), 7.0f) + 12582912.0f) - 0x4B400000) & 0xFu;
    const uint32_t q2 = static_cast<uint32_t>(__float_as_int(fminf(fmaxf(v2 * inv_scale, -7.0f), 7.0f) + 12582912.0f) - 0x4B400000) & 0xFu;
    const uint32_t q3 = static_cast<uint32_t>(__float_as_int(fminf(fmaxf(v3 * inv_scale, -7.0f), 7.0f) + 12582912.0f) - 0x4B400000) & 0xFu;
    return q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u);
}
// @prim:end quant_pack_s4

// @prim:begin e4m3fn_decode
// Exact software E4M3FN (bias 7, 0x7F/0xFF=NaN) -> FP32 (0 negative/NaN/FTZ corruption).
__device__ __forceinline__ float e4m3fn_byte_to_f32(uint32_t b) {
    const uint32_t sgn = (b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return sgn ? -mag : mag;
    }
    if (exp == 15u && man == 7u) {
        return __uint_as_float(0x7FC00000u);
    }
    return __uint_as_float(sgn | ((exp + 120u) << 23u) | (man << 20u));
}
// @prim:end e4m3fn_decode

// @prim:begin e5m2_decode
// Exact software E5M2 (bias 15) -> FP32 (0 negative/Inf/NaN/FTZ corruption).
__device__ __forceinline__ float e5m2_byte_to_f32(uint32_t b) {
    const uint32_t sgn = (b & 0x80u) << 24u;
    const uint32_t exp = (b >> 2u) & 0x1Fu;
    const uint32_t man = b & 0x3u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 16384.0f);
        return sgn ? -mag : mag;
    }
    if (exp == 31u) {
        return __uint_as_float(man ? 0x7FC00000u : (sgn | 0x7F800000u));
    }
    return __uint_as_float(sgn | ((exp + 112u) << 23u) | (man << 21u));
}
// @prim:end e5m2_decode

// @prim:begin e2m1_ue4m3_imad_sm89
// Convert 2 floats to packed E4M3FNx2 via PTX (sm_89+ native F2FP.F8).
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2_sm89(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return static_cast<uint32_t>(out);
}
// 2-IMAD synthesis of E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} x UE4M3 scale / 256 as E4M3 bytes.
__device__ __forceinline__ void e2m1_ue4m3_table_sm89(uint32_t code, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = code & 127u;
    if (c < 80u || c == 127u) {
        const float v = (c < 8u) ? (static_cast<float>(c) * (1.0f / 512.0f))
                                 : __uint_as_float((((c >> 3u) + 120u) << 23u) | ((c & 7u) << 20u));
        const float s = (c == 127u) ? 0.0f : (v * (1.0f / 256.0f));
        lo = f32x2_to_e4m3x2_sm89(0.0f, 0.5f * s) | (f32x2_to_e4m3x2_sm89(s, 1.5f * s) << 16u);
        hi = f32x2_to_e4m3x2_sm89(2.0f * s, 3.0f * s) | (f32x2_to_e4m3x2_sm89(4.0f * s, 6.0f * s) << 16u);
        return;
    }
    const uint32_t d = 4u + ((0x3Eu >> (c & 7u)) & 1u);
    lo = c * 0x01010100u + (d << 24u) - 0x40404800u;
    hi = c * 0x01010101u + d * 0x01000100u - 0x30303838u;
}
// Branchless 2-PRMT decode of 4 low E2M1 nibbles through an E4M3 magnitude table.
__device__ __forceinline__ uint32_t e2m1_ue4m3_lookup4(uint32_t n, uint32_t lo, uint32_t hi) {
    uint32_t mag, neg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(lo), "r"(hi), "r"(n & 0x7777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0x80808080u), "r"(0x80808080u), "r"(n));
    return mag | ((neg << 1u) & 0x80808080u);
}
// @prim:end e2m1_ue4m3_imad_sm89

// @prim:begin mma_qmma_e4m3_f32_sm89
__device__ __forceinline__ void mma_e4m3_f32_m16n8k32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
// @prim:end mma_qmma_e4m3_f32_sm89

// @prim:begin mma_qmma_e5m2_e4m3_f32_sm89
__device__ __forceinline__ void mma_e5m2_e4m3_f32_m16n8k32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
// @prim:end mma_qmma_e5m2_e4m3_f32_sm89

// @prim:begin mma_imma_k16_sm80
__device__ __forceinline__ void mma_s8_m16n8k16(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_k16_sm80

// @prim:begin load_u16_2b
__device__ __forceinline__ uint16_t load_u16_2b(const uint8_t* ptr) {
    return *reinterpret_cast<const uint16_t*>(ptr);
}
// @prim:end load_u16_2b

// @prim:begin load_u32_2b
// Aligned 2B->4B gather (0 LDG.E.U8) for even-byte-stride quantized blocks.
__device__ __forceinline__ uint32_t load_u32_2b(const uint8_t* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16u);
}
// @prim:end load_u32_2b

// @prim:begin spread1_pm1
// 3-op carry-free SWAR expander: 4 bits -> int8x4 {1->+1 (0x01), 0->-1 (0xFF)}.
__device__ __forceinline__ uint32_t spread1_pm1_s8x4(uint32_t v) {
    const uint32_t s = ((~v & 15u) * 0x00204081u) & 0x01010101u;
    return (s * 0xFEu) | 0x01010101u;
}
// @prim:end spread1_pm1

// @prim:begin trit5_base3_step
// Extract next 4 unsigned {0,1,2} trits in parallel from two 16-bit-lane state words (0 div, 0 SMEM).
__device__ __forceinline__ uint32_t trit5_step4(uint32_t& lo_v, uint32_t& hi_v) {
    const uint32_t wl = lo_v * 3u;
    const uint32_t wh = hi_v * 3u;
    lo_v = wl & 0x00FF00FFu;
    hi_v = wh & 0x00FF00FFu;
    return __byte_perm(wl, wh, 0x7531u);
}
// @prim:end trit5_base3_step

// @prim:begin iq4_nl_lut16
// Branchless 8-nibble PRMT decoder for 16-entry signed nonlinear INT4 table (0 SMEM, 0 LDC).
__device__ __forceinline__ void decode_iq4_nl_8(uint32_t q4, uint32_t& even4, uint32_t& odd4) {
    const uint32_t t0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    const uint32_t t1 = 0xF6EADDCFu;  // {-49, -35, -22, -10}
    const uint32_t t2 = 0x26190D01u;  // {1, 13, 25, 38}
    const uint32_t t3 = 0x71594535u;  // {53, 69, 89, 113}
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1u);
    const uint32_t l0 = __byte_perm(t0, t1, q4);
    const uint32_t h0 = __byte_perm(t2, t3, q4);
    const uint32_t tmp0 = __byte_perm(l0, h0, sel);
    const uint32_t qhi = q4 >> 16u;
    const uint32_t l1 = __byte_perm(t0, t1, qhi);
    const uint32_t h1 = __byte_perm(t2, t3, qhi);
    const uint32_t tmp1 = __byte_perm(l1, h1, sel >> 16u);
    even4 = __byte_perm(tmp0, tmp1, 0x6420u);
    odd4 = __byte_perm(tmp0, tmp1, 0x7531u);
}
// @prim:end iq4_nl_lut16

// @prim:begin exl3_hash
// Procedural algebraic byte-sum codebook hash (0 LUT, 0 SMEM, 0 I2F): p = x * 0x83DCD12D.
__device__ __forceinline__ uint32_t exl3_hash_u32(uint32_t x) {
    return x * 0x83DCD12Du;
}
// @prim:end exl3_hash

// @prim:begin dp4a_u32s32
__device__ __forceinline__ int32_t dp4a_u32_s32(uint32_t a, uint32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// @prim:end dp4a_u32s32

// @prim:begin exl3_bytesum_sum
__device__ __forceinline__ uint32_t dp4a_u32_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Unsigned byte sum S(p) in [0, 1020] (NEVER signed __dp4a!).
__device__ __forceinline__ uint32_t exl3_bytesum_sum(uint32_t p) {
    return dp4a_u32_u32(p, 0x01010101u, 0u);
}
// @prim:end exl3_bytesum_sum

// @prim:begin rope_fp64_horner
// Zero-FP64, zero-spill double-float (Df32) Horner exp2(x) + 2-word Cody-Waite 2*pi reduction -> __sincosf.
// Holds ~3.8e-7 max abs err at pos=131,072 and ~4.5e-7 at pos=262,144 with 0 FP64/DFMA ops and 0 B stack.
struct RopeDf32 {
    float hi;
    float lo;
};

__device__ __forceinline__ RopeDf32 rope_df_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    const float v = __fsub_rn(s, a);
    const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return RopeDf32{s, e};
}

__device__ __forceinline__ RopeDf32 rope_df_two_prod(float a, float b) {
    const float p = __fmul_rn(a, b);
    const float e = __fmaf_rn(a, b, -p);
    return RopeDf32{p, e};
}

__device__ __forceinline__ RopeDf32 rope_df_add(RopeDf32 a, RopeDf32 b) {
    RopeDf32 s = rope_df_two_sum(a.hi, b.hi);
    const RopeDf32 t = rope_df_two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    RopeDf32 u = rope_df_two_sum(s.hi, s.lo);
    u.lo = __fadd_rn(u.lo, t.lo);
    return rope_df_two_sum(u.hi, u.lo);
}

__device__ __forceinline__ RopeDf32 rope_df_mul(RopeDf32 a, RopeDf32 b) {
    RopeDf32 p = rope_df_two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return rope_df_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ RopeDf32 rope_df_from_i32(int32_t x) {
    const float hi = __int2float_rn(x);
    const float lo = __int2float_rn(x - __float2int_rn(hi));
    return RopeDf32{hi, lo};
}

// Bit-exact IEEE-754 double -> RopeDf32 using pure integer + FP32 ops (0 FP64/F2F.F64 SASS instructions).
__device__ __forceinline__ RopeDf32 rope_df_from_f64(double d) {
    const uint64_t u = static_cast<uint64_t>(__double_as_longlong(d));
    const uint32_t sgn = static_cast<uint32_t>((u >> 32u) & 0x80000000u);
    const int32_t exp = static_cast<int32_t>((u >> 52u) & 0x7FFu);
    const uint64_t frac = u & 0x000FFFFFFFFFFFFFULL;
    if (exp == 0) return RopeDf32{0.0f, 0.0f};
    const int32_t e = exp - 1023;
    if (e < -100) return RopeDf32{0.0f, 0.0f};
    if (e > 120) return RopeDf32{__uint_as_float(sgn | 0x7F7FFFFFu), 0.0f};
    const uint32_t m_hi = static_cast<uint32_t>(frac >> 29u);
    const uint32_t m_lo = static_cast<uint32_t>(frac & 0x1FFFFFFFu);
    const float hi = __uint_as_float(sgn | (static_cast<uint32_t>(e + 127) << 23u) | m_hi);
    float lo = 0.0f;
    if (m_lo != 0u) {
        const float lo_mag = __uint2float_rn(m_lo);
        const int32_t e_lo = e - 52;
        if (e_lo >= -126) {
            lo = __fmul_rn(lo_mag, __int_as_float((e_lo + 127) << 23));
        } else if (e_lo >= -150) {
            const float sc1 = __int_as_float((e_lo + 32 + 127) << 23);
            lo = __fmul_rn(__fmul_rn(lo_mag, sc1), __int_as_float((127 - 32) << 23));
        }
        if (sgn != 0u) lo = -lo;
    }
    return RopeDf32{hi, lo};
}

__device__ __forceinline__ RopeDf32 rope_exp2_df32(RopeDf32 x) {
    const float kf = rintf(fminf(fmaxf(x.hi, -120.0f), 120.0f));
    const RopeDf32 f = rope_df_add(x, RopeDf32{-kf, 0.0f});
    constexpr RopeDf32 kLn2{0.693147182464599609375f, -1.904654299957768e-09f};
    const RopeDf32 u = rope_df_mul(f, kLn2);
    float p = 1.0f / 362880.0f;
    p = fmaf(p, u.hi, 1.0f / 40320.0f);
    p = fmaf(p, u.hi, 1.0f / 5040.0f);
    p = fmaf(p, u.hi, 1.0f / 720.0f);
    RopeDf32 q{p, 0.0f};
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{0.008333333767950535f, -4.3461719937e-10f});
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{0.0416666679084301f, -1.2417634332e-09f});
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{0.1666666716337204f, -4.9670537329e-09f});
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{0.5f, 0.0f});
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{1.0f, 0.0f});
    q = rope_df_add(rope_df_mul(q, u), RopeDf32{1.0f, 0.0f});
    const float scale = __int_as_float((static_cast<int32_t>(kf) + 127) << 23);
    return RopeDf32{__fmul_rn(q.hi, scale), __fmul_rn(q.lo, scale)};
}

__device__ __forceinline__ void rope_sincos_cw_df32(RopeDf32 angle, float& out_s, float& out_c) {
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr RopeDf32 kTwoPi{6.283185482025146484375f, -1.7484555314695172e-07f};
    const float turns = rintf(angle.hi * kInvTwoPi);
    const RopeDf32 prod = rope_df_mul(RopeDf32{-turns, 0.0f}, kTwoPi);
    const RopeDf32 rem = rope_df_add(angle, prod);
    __sincosf(__fadd_rn(rem.hi, rem.lo), &out_s, &out_c);
}
// @prim:end rope_fp64_horner

// @prim:begin rope_rot_cw_helper
__device__ __forceinline__ void rope_rot_cw_pair_df32(
    RopeDf32 p_df, RopeDf32 inv_f, float a0, float a1, float& r0, float& r1
) {
    float sv = 0.0f, cv = 0.0f;
    rope_sincos_cw_df32(rope_df_mul(p_df, inv_f), sv, cv);
    r0 = fmaf(cv, a0, -sv * a1);
    r1 = fmaf(sv, a0, cv * a1);
}

__device__ __forceinline__ void rope_store_rot4(float4& c0, float4& c1, const float r0[4], const float r1[4]) {
    c0 = make_float4(r0[0], r0[1], r0[2], r0[3]);
    c1 = make_float4(r1[0], r1[1], r1[2], r1[3]);
}
// @prim:end rope_rot_cw_helper

// @prim:begin fast_gelu_sm75
// Single-MUFU tanh-approx GELU on sm_75+: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
__device__ __forceinline__ float fast_gelu_f32(float x) {
    const float inner = 0.7978845608f * fmaf(0.044715f * x * x, x, x);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
    return 0.5f * x * (1.0f + t);
}
// @prim:end fast_gelu_sm75

// @prim:begin fast_gelu_legacy
__device__ __forceinline__ float fast_gelu_f32(float x) {
    const float inner = 0.7978845608f * fmaf(0.044715f * x * x, x, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}
// @prim:end fast_gelu_legacy

// @prim:begin fast_sqrelu
__device__ __forceinline__ float fast_sqrelu_f32(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}
// @prim:end fast_sqrelu

// @prim:begin fast_sqrt_f32
// Single MUFU.SQRT without `.ftz`: preserves subnormals, 0, +Inf, and NaN with 0 outlined slowpaths.
__device__ __forceinline__ float fast_sqrt_f32(float x) {
    float r;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// @prim:end fast_sqrt_f32

// @prim:begin load_u32_pad4_stream
// Aligned 4B streaming uint32 load with optional byte offset via __funnelshift_r (0 LDG.U8/U16).
__device__ __forceinline__ uint32_t load_u32_pad4_stream(const uint8_t* base, size_t off) {
    const size_t aligned = off & ~size_t(3);
    const uint32_t sh = static_cast<uint32_t>(off & 3u) << 3u;
    const uint32_t w0 = ldg_ef_u32(reinterpret_cast<const uint32_t*>(base + aligned));
    const uint32_t w1 = (sh == 0u) ? 0u : ldg_ef_u32(reinterpret_cast<const uint32_t*>(base + aligned + 4u));
    return (sh == 0u) ? w0 : __funnelshift_r(w0, w1, sh);
}
// @prim:end load_u32_pad4_stream

// @prim:begin load_u16_pad4_stream
__device__ __forceinline__ uint16_t load_u16_pad4_stream(const uint8_t* base, size_t off) {
    return static_cast<uint16_t>(load_u32_pad4_stream(base, off) & 0xFFFFu);
}
// @prim:end load_u16_pad4_stream

// @prim:begin q5_pack_u8x4
__device__ __forceinline__ uint32_t q5_pack_u8x4(uint32_t nib4_word, uint32_t hi4_bits) {
    const uint32_t spread = ((hi4_bits & 0xFu) * 0x00204081u) & 0x01010101u;
    return (nib4_word & 0x0F0F0F0Fu) | (spread << 4u);
}
// @prim:end q5_pack_u8x4

// @prim:begin q6_pack_u8x4
__device__ __forceinline__ uint32_t q6_pack_u8x4(uint32_t nib4_word, uint32_t hi4_pairs) {
    const uint32_t b0 = (hi4_pairs & 0x03u);
    const uint32_t b1 = (hi4_pairs & 0x0Cu) << 6u;
    const uint32_t b2 = (hi4_pairs & 0x30u) << 12u;
    const uint32_t b3 = (hi4_pairs & 0xC0u) << 18u;
    return (nib4_word & 0x0F0F0F0Fu) | ((b0 | b1 | b2 | b3) << 4u);
}
// @prim:end q6_pack_u8x4

// @prim:begin unpack_u2x4
__device__ __forceinline__ uint32_t unpack_u2x4(uint32_t byte_val) {
    return (byte_val & 0x03u)
         | (((byte_val >> 2u) & 0x03u) << 8u)
         | (((byte_val >> 4u) & 0x03u) << 16u)
         | (((byte_val >> 6u) & 0x03u) << 24u);
}
// @prim:end unpack_u2x4

// @prim:begin bf16_bits_to_f32
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}
// @prim:end bf16_bits_to_f32

// @prim:begin e2m3_scalar_s8
// Exact OCP MXFP6 E2M3 * 8 -> signed int8 in [-60, +60].
__device__ __forceinline__ int32_t fp6_e2m3_x8_scalar(uint32_t c) {
    const uint32_t e = (c >> 3u) & 3u;
    const int32_t m = static_cast<int32_t>(c & 7u);
    const int32_t mag = (e == 0u) ? m : ((8 + m) << (e - 1u));
    return (c & 0x20u) ? -mag : mag;
}
// @prim:end e2m3_scalar_s8

// @prim:begin e2m3_swar_s8
// Branchless SWAR OCP MXFP6 E2M3 * 8 -> signed int8x4 in [-60, +60] (lop3 0xCA + add-shift, 0 SMEM/BC).
__device__ __forceinline__ uint32_t pack_e2m3x4_s8_swar(uint32_t b24) {
    const uint32_t c4 = (b24 & 0x3Fu)
        | (((b24 >> 6u) & 0x3Fu) << 8u)
        | (((b24 >> 12u) & 0x3Fu) << 16u)
        | (((b24 >> 18u) & 0x3Fu) << 24u);
    const uint32_t m8 = (c4 & 0x07070707u) | 0x08080808u;
    const uint32_t m_ge2 = ((c4 >> 4u) & 0x01010101u) * 0xFFu;
    const uint32_t m_e3 = ((c4 >> 3u) & 0x01010101u) * 0xFFu;
    const uint32_t m2 = m8 << 1u;
    const uint32_t mag_hi = m2 + (m2 & m_e3);
    uint32_t mag;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(mag) : "r"(m_ge2), "r"(mag_hi), "r"(c4 & 0x0F0F0F0Fu));
    const uint32_t sgn_mask = ((c4 >> 5u) & 0x01010101u) * 0xFFu;
    return __vsub4(mag ^ sgn_mask, sgn_mask);
}
// @prim:end e2m3_swar_s8

// @prim:begin e4m3fnuz_decode
// Exact FP8 E4M3FNUZ (bias 8, 0x80=NaN, 0x00=0) -> FP32.
__device__ __forceinline__ float e4m3fnuz_byte_to_f32(uint32_t b) {
    if (b == 0x80u) {
        return __uint_as_float(0x7FC00000u);
    }
    if (b == 0u) {
        return 0.0f;
    }
    const uint32_t sgn = (b & 0x80u) << 24u;
    const uint32_t exp = (b >> 3u) & 0xFu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 1024.0f);
        return sgn ? -mag : mag;
    }
    return __uint_as_float(sgn | ((exp + 119u) << 23u) | (man << 20u));
}
// @prim:end e4m3fnuz_decode

// @prim:begin cta_swizzle_pow2
// Division-free power-of-2 L2-bounded GROUP_M CTA swizzle via scalar out-params (0 MUFU, clean CTA-uniform IR).
template <int kGroupM>
__device__ __forceinline__ void cta_swizzle_2d_pow2(int grid_m, int grid_n, int& tm, int& tn) {
    if constexpr (kGroupM <= 1) {
        tm = static_cast<int>(blockIdx.y);
        tn = static_cast<int>(blockIdx.x);
    } else {
        static_assert((kGroupM & (kGroupM - 1)) == 0, "kGroupM must be power of two");
        const int bx = static_cast<int>(blockIdx.x);
        const int by = static_cast<int>(blockIdx.y);
        const int first_m = by & ~(kGroupM - 1);
        if (first_m + kGroupM > grid_m) {
            tm = by;
            tn = bx;
            return;
        }
        const int in_grp = bx + (by - first_m) * grid_n;
        tm = first_m + (in_grp & (kGroupM - 1));
        tn = in_grp / kGroupM;
    }
}
// @prim:end cta_swizzle_pow2

// @prim:begin balanced_split_range
// Balanced Split-K range via scalar out-params (never ceil-split + early return; keeps faial CTA-uniform IR).
__device__ __forceinline__ void balanced_split_range(int total_steps, int n_splits, int split_idx, int& out_start, int& out_end) {
    const int base = total_steps / n_splits;
    const int rem = total_steps - base * n_splits;
    const int start = split_idx * base + min(split_idx, rem);
    const int cnt = base + ((split_idx < rem) ? 1 : 0);
    out_start = start;
    out_end = start + cnt;
}
// @prim:end balanced_split_range

// @prim:begin mma_imma_sp_s8_sm80
// Hardware 2:4 sparse INT8 Tensor Core MMA (sm_80+, .sp::ordered_metadata, psel=0x0).
__device__ __forceinline__ void mma_sp_s8_m16n8k64(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3,
    uint32_t meta_e
) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0x0;"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3),
          "r"(meta_e)
    );
}
// @prim:end mma_imma_sp_s8_sm80

// @prim:begin ue5m3_to_f32
// 1-byte unsigned FP8-like block scale UE5M3 ([6.1035e-5 .. 122880.0], exp bias 15) decode.
__device__ __forceinline__ float ue5m3_to_f32(uint8_t s) {
    if (s == 0u) return 0.0f;
    const uint32_t e = static_cast<uint32_t>(s >> 3u) & 31u;
    const uint32_t m = static_cast<uint32_t>(s) & 7u;
    return __uint_as_float(((e + 112u) << 23u) | (m << 20u));
}
// @prim:end ue5m3_to_f32

// @prim:begin f32_to_ue5m3_ceil
// Pure-integer UE5M3 encode with exact CEIL rounding (preserves subnormals under --use_fast_math).
__device__ __forceinline__ uint8_t f32_to_ue5m3_ceil(float v) {
    const uint32_t raw = __float_as_uint(v);
    if ((raw & 0x80000000u) != 0u || raw >= 0x7F800000u || raw == 0u) return 0u;
    const uint32_t u_ceil = raw + 0xFFFFFu;
    const int32_t e = static_cast<int32_t>((u_ceil >> 23u) & 0xFFu) - 112;
    if (e < 1) return 0x08u;
    if (e > 31) return 0xFFu;
    return static_cast<uint8_t>((static_cast<uint32_t>(e) << 3u) | ((u_ceil >> 20u) & 7u));
}
// @prim:end f32_to_ue5m3_ceil

// @prim:begin f32_to_f16_bits
// Pure-integer IEEE-754 FP32 -> FP16 uint16_t bits (round-to-nearest-even, finite clamp at 65504.0f, 0 <cuda_fp16.h>).
__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    const uint32_t x = __float_as_uint(v);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t mag = x & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
    if (mag >= 0x477FE000u) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (mag < 0x38800000u) {
        const uint32_t e = (mag >> 23u) & 0xFFu;
        if (e < 102u) return static_cast<uint16_t>(sign);
        const uint32_t mant = (mag & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - e;
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t sub = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t h = mag - 0x38000000u;
    const uint32_t round_bias = 0x00000FFFu + ((h >> 13u) & 1u);
    return static_cast<uint16_t>(sign | ((h + round_bias) >> 13u));
}
// @prim:end f32_to_f16_bits

// @prim:begin f32_to_e8m0_ceil
// 1-byte E8M0 power-of-2 block scale encode with exact CEIL rounding (0..254).
__device__ __forceinline__ uint8_t f32_to_e8m0_ceil(float v) {
    const uint32_t raw = __float_as_uint(v);
    if ((raw & 0x80000000u) != 0u || raw >= 0x7F800000u || raw == 0u) return 0u;
    const uint32_t exp_u = (raw + 0x007FFFFFu) >> 23u;
    return static_cast<uint8_t>(exp_u > 254u ? 254u : exp_u);
}
// @prim:end f32_to_e8m0_ceil

// @prim:begin mix32_rademacher
// Deterministic bijective mix32 Rademacher sign field (+1.0f / -1.0f) for sealed rotated KV (0 LUT, 0 SMEM).
__device__ __forceinline__ float mix32_f32_sign(uint32_t seed, uint32_t idx) {
    uint32_t h = seed ^ (idx * 0x9E3779B9u);
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return __uint_as_float(0x3F800000u | (h & 0x80000000u));
}
// @prim:end mix32_rademacher

// @prim:begin fwht32_warp
// Exact 32-point contiguous orthonormal Walsh-Hadamard transform over 8-lane groups (4 elems/lane, 0 SMEM, 0 BAR.SYNC).
__device__ __forceinline__ void fwht32_group8_inplace(float4& v, int lane) {
    (void)lane;
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
#pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, b0, step);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, b1, step);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, b2, step);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, b3, step);
        const bool hi = (lane & step) != 0;
        b0 = hi ? (o0 - b0) : (b0 + o0);
        b1 = hi ? (o1 - b1) : (b1 + o1);
        b2 = hi ? (o2 - b2) : (b2 + o2);
        b3 = hi ? (o3 - b3) : (b3 + o3);
    }
    constexpr float kInvSqrt32 = 0.1767766953f;
    v = make_float4(b0 * kInvSqrt32, b1 * kInvSqrt32, b2 * kInvSqrt32, b3 * kInvSqrt32);
}
// @prim:end fwht32_warp

// @prim:begin kv_lloyd_max_warp
// Warp-register symmetric Gaussian Lloyd-Max optimal step (alpha = max_opt_step * q_max) & index lookup (__shfl_sync, 0 LDC/BC).
// Note: uniform optimal step stays 100% bit-compatible with KvBits_{2,3,4,5} affine reconstruction (`q * sc`).
__device__ __forceinline__ float kv_lloyd_max_clip_sigma(int bits) {
    float val = 0.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) val = 0.0f;
    if (lane == 1) val = 0.0f;
    if (lane == 2) val = 1.49355f;  // 2-bit Gaussian optimal uniform: step=0.9957, [-2..1] => clip~1.5*step
    if (lane == 3) val = 2.05100f;  // 3-bit Gaussian optimal uniform: step=0.5860, [-4..3] => 3.5*step=2.051
    if (lane == 4) val = 2.51400f;  // 4-bit Gaussian optimal uniform: step=0.3352, [-8..7] => 7.5*step=2.514
    if (lane == 5) val = 2.91555f;  // 5-bit Gaussian optimal uniform: step=0.1881, [-16..15] => 15.5*step=2.916
    const int idx = (bits >= 2 && bits <= 5) ? bits : 0;
    return __shfl_sync(0xFFFFFFFFu, val, idx);
}
// @prim:end kv_lloyd_max_warp

// @prim:begin kv_q_u8
// Exact warp-cooperative bit-plane encoders matching KvBits_{5,4,3,2} decoders bit-for-bit (0 SMEM, 0 BAR.SYNC).
__device__ __forceinline__ uint32_t kv_q4_i32_to_u8(float v, float inv_sc, int qmin, int qmax) {
    const float qf = fminf(fmaxf(v * inv_sc, static_cast<float>(qmin)), static_cast<float>(qmax));
    const int32_t qi = __float_as_int(qf + 12582912.0f) - 0x4B400000;
    return static_cast<uint32_t>(qi - qmin);
}

__device__ __forceinline__ uint4 kvp_quant_u8x4(float4 fv, float inv_sc, bool valid, int qmin, int qmax) {
    if (!valid) return make_uint4(0u, 0u, 0u, 0u);
    return make_uint4(
        kv_q4_i32_to_u8(fv.x, inv_sc, qmin, qmax), kv_q4_i32_to_u8(fv.y, inv_sc, qmin, qmax),
        kv_q4_i32_to_u8(fv.z, inv_sc, qmin, qmax), kv_q4_i32_to_u8(fv.w, inv_sc, qmin, qmax)
    );
}
// @prim:end kv_q_u8

// @prim:begin kv_pack_q5_p0
__device__ __forceinline__ uint32_t kv_pack_q5_p0_warp(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, int lane) {
    const uint32_t hi4_b = ((u0 >> 1u) & 0xFu) | (((u1 >> 1u) & 0xFu) << 8u)
                         | (((u2 >> 1u) & 0xFu) << 16u) | (((u3 >> 1u) & 0xFu) << 24u);
    const uint32_t shifted = hi4_b << static_cast<uint32_t>((lane & 1) << 2u);
    return shifted | __shfl_xor_sync(0xFFFFFFFFu, shifted, 1);
}
// @prim:end kv_pack_q5_p0

// @prim:begin kv_pack_q4_p0
__device__ __forceinline__ uint32_t kv_pack_q4_p0_warp(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, int lane) {
    const uint32_t hi4_b = (u0 & 0xFu) | ((u1 & 0xFu) << 8u) | ((u2 & 0xFu) << 16u) | ((u3 & 0xFu) << 24u);
    const uint32_t shifted = hi4_b << static_cast<uint32_t>((lane & 1) << 2u);
    return shifted | __shfl_xor_sync(0xFFFFFFFFu, shifted, 1);
}
// @prim:end kv_pack_q4_p0

// @prim:begin kv_pack_lo2_p0
__device__ __forceinline__ uint32_t kv_pack_lo2_p0_warp(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, int lane) {
    const uint32_t lo2_b = (u0 & 3u) | ((u1 & 3u) << 8u) | ((u2 & 3u) << 16u) | ((u3 & 3u) << 24u);
    uint32_t w = lo2_b << static_cast<uint32_t>((lane & 3) << 1u);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    return w;
}
// @prim:end kv_pack_lo2_p0

// @prim:begin kv_pack_1b_p1
__device__ __forceinline__ uint32_t kv_pack_1b_p1_warp(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, int lane) {
    const uint32_t nib = (b0 & 1u) | ((b1 & 1u) << 1u) | ((b2 & 1u) << 2u) | ((b3 & 1u) << 3u);
    uint32_t w = nib << static_cast<uint32_t>((lane & 7) << 2u);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
    return w;
}
// @prim:end kv_pack_1b_p1

// @prim:begin ring_sys_u64_sm70
// System-scope 64-bit acquire-release primitives for sm_70+ rings and collectives.
__device__ __forceinline__ uint64_t ring_ld_acq_sys_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void ring_st_rel_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(val) : "memory");
}
// @prim:end ring_sys_u64_sm70

// @prim:begin ring_fault_i32_sm70
// System-scope 32-bit release store for race-free idempotent fault signaling on sm_70+ (0 ATOM/RED).
__device__ __forceinline__ void ring_st_rel_sys_i32(int32_t* ptr, int32_t val) {
    asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}
// @prim:end ring_fault_i32_sm70

// @prim:begin ring_sys_ext_sm70
// Auxiliary system/GPU-scope loads and globaltimer for sm_70+ autonomous rings.
__device__ __forceinline__ uint32_t ring_ld_acq_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t ring_ld_acq_gpu_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t ring_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
    return t;
}
// @prim:end ring_sys_ext_sm70

// @prim:begin ring_sys_u64_legacy
// Volatile + threadfence_system 64-bit fallback for sm_61 (pre-Volta PTX memory model).
__device__ __forceinline__ uint64_t ring_ld_acq_sys_u64(const uint64_t* ptr) {
    const uint64_t v = *reinterpret_cast<const volatile uint64_t*>(ptr);
    __threadfence_system();
    return v;
}
__device__ __forceinline__ void ring_st_rel_sys_u64(uint64_t* ptr, uint64_t val) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
}
// @prim:end ring_sys_u64_legacy

// @prim:begin ring_fault_i32_legacy
// Volatile + threadfence_system 32-bit fallback for sm_61 idempotent fault signaling.
__device__ __forceinline__ void ring_st_rel_sys_i32(int32_t* ptr, int32_t val) {
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(ptr) = val;
}
// @prim:end ring_fault_i32_legacy

// @prim:begin ring_sys_ext_legacy
// Auxiliary volatile + fence fallback and native globaltimer for sm_61 autonomous rings.
__device__ __forceinline__ uint32_t ring_ld_acq_sys_u32(const uint32_t* ptr) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(ptr);
    __threadfence_system();
    return v;
}
__device__ __forceinline__ uint64_t ring_ld_acq_gpu_u64(const uint64_t* ptr) {
    const uint64_t v = *reinterpret_cast<const volatile uint64_t*>(ptr);
    __threadfence();
    return v;
}
__device__ __forceinline__ uint64_t ring_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
    return t;
}
// @prim:end ring_sys_ext_legacy

// @prim:begin moe_magic_div
// Branch-compact exact unsigned division (shift fast-path for pow2; zero cmem[2] LDC table, zero MUFU.RCP).
__device__ __forceinline__ uint32_t moe_div_magic_u32(uint32_t u, uint32_t den) {
    if (den <= 1u) return u;
    if ((den & (den - 1u)) == 0u) {
        return u >> static_cast<uint32_t>(__ffs(static_cast<int>(den)) - 1);
    }
    if (u < den) return 0u;
    uint32_t q = 0u;
    uint32_t r = 0u;
    const int msb = 31 - __clz(u);
#pragma unroll 1
    for (int bit = msb; bit >= 0; --bit) {
        r = (r << 1u) | ((u >> static_cast<uint32_t>(bit)) & 1u);
        if (r >= den) {
            r -= den;
            q |= (1u << static_cast<uint32_t>(bit));
        }
    }
    return q;
}
// @prim:end moe_magic_div

// @prim:begin ozaki2_magic_split
// Zero-F2I 0x4B408080 Ozaki-2 float->(hi_s8, lo_s8) split (256*hi + lo == round(v_scaled) for |v_scaled|<=32639).
__device__ __forceinline__ void ozaki2_magic_split_f32(float v_scaled, int8_t& out_hi, int8_t& out_lo) {
    const float clamped = fminf(fmaxf(v_scaled, -32639.0f), 32639.0f);
    const uint32_t u = static_cast<uint32_t>(__float_as_int(clamped + __int_as_float(0x4B408080)));
    out_lo = static_cast<int8_t>((u & 0xFFu) ^ 0x80u);
    out_hi = static_cast<int8_t>(((u >> 8u) & 0xFFu) ^ 0x80u);
}
// @prim:end ozaki2_magic_split

// @prim:begin split_s16x4_s8x4
// 4-instruction SWAR split of four signed int16 (s01, s23, clamped to [-32768, 32639]) into packed s8x4 (hi, lo).
__device__ __forceinline__ void split_s16x4_to_s8x4(uint32_t s01, uint32_t s23, uint32_t& out_hi, uint32_t& out_lo) {
    const uint32_t u01 = (s01 ^ 0x80008000u) + 0x00800080u;
    const uint32_t u23 = (s23 ^ 0x80008000u) + 0x00800080u;
    out_hi = __byte_perm(u01, u23, 0x7531u) ^ 0x80808080u;
    out_lo = __byte_perm(u01, u23, 0x6420u) ^ 0x80808080u;
}
// @prim:end split_s16x4_s8x4

// @prim:begin zero_acc_3d
template <typename ElemType, int kDim0, int kDim1, int kDim2>
__device__ __forceinline__ void zero_acc_3d(ElemType (&acc)[kDim0][kDim1][kDim2]) {
#pragma unroll
    for (int i0 = 0; i0 < kDim0; ++i0) {
#pragma unroll
        for (int i1 = 0; i1 < kDim1; ++i1) {
#pragma unroll
            for (int i2 = 0; i2 < kDim2; ++i2) {
                acc[i0][i1][i2] = static_cast<ElemType>(0);
            }
        }
    }
}
// @prim:end zero_acc_3d

// @prim:begin zero_acc_2d
template <typename ElemType, int kDim0, int kDim1>
__device__ __forceinline__ void zero_acc_2d(ElemType (&acc)[kDim0][kDim1]) {
#pragma unroll
    for (int i0 = 0; i0 < kDim0; ++i0) {
#pragma unroll
        for (int i1 = 0; i1 < kDim1; ++i1) {
            acc[i0][i1] = static_cast<ElemType>(0);
        }
    }
}
// @prim:end zero_acc_2d

// @prim:begin quant_pack_e4m3_sm89
// Native Ada/Hopper+ FP32x4 -> packed E4M3FNx4 (uint32_t) via cvt.rn.satfinite.e4m3x2.f32.
__device__ __forceinline__ uint32_t quant_f32x4_to_e4m3x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo16) : "f"(v0 * inv_scale), "f"(v1 * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi16) : "f"(v2 * inv_scale), "f"(v3 * inv_scale));
    return static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16u);
}
// @prim:end quant_pack_e4m3_sm89

// @prim:begin quant_pack_e4m3_legacy
// Exact pure-integer FP32 -> E4M3FN byte encoder for sm_61..sm_86 (clamps [-448, 448], never emits 0x7F/0xFF).
__device__ __forceinline__ uint32_t f32_to_e4m3_byte_legacy(float v) {
    const uint32_t x = __float_as_uint(v);
    const uint32_t sign = (x >> 24u) & 0x80u;
    const uint32_t mag = x & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return sign;
    if (mag >= 0x43E00000u) return sign | 0x7Eu;
    if (mag < 0x3C800000u) {
        const uint32_t sub = static_cast<uint32_t>(__float_as_int(__uint_as_float(mag) * 512.0f + 12582912.0f) - 0x4B400000);
        return sign | ((sub > 0x7Eu) ? 0x7Eu : sub);
    }
    const uint32_t bits = mag - 0x3C000000u;
    const uint32_t r_bias = 0x0007FFFFu + ((bits >> 20u) & 1u);
    const uint32_t code = (bits + r_bias) >> 20u;
    return sign | ((code > 0x7Eu) ? 0x7Eu : code);
}

__device__ __forceinline__ uint32_t quant_f32x4_to_e4m3x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    return f32_to_e4m3_byte_legacy(v0 * inv_scale)
         | (f32_to_e4m3_byte_legacy(v1 * inv_scale) << 8u)
         | (f32_to_e4m3_byte_legacy(v2 * inv_scale) << 16u)
         | (f32_to_e4m3_byte_legacy(v3 * inv_scale) << 24u);
}
// @prim:end quant_pack_e4m3_legacy

// @prim:begin quant_pack_e2m1_sm100
// Native Blackwell sm_100a+/sm_120a+ FP32x4 -> packed E2M1x4 (low 16 bits) via cvt.rn.satfinite.e2m1x2.f32.
__device__ __forceinline__ uint32_t quant_f32x4_to_e2m1x4_lo16(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    uint32_t lo8 = 0u, hi8 = 0u;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(lo8) : "f"(v0 * inv_scale), "f"(v1 * inv_scale));
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; cvt.u32.u8 %0, p; }"
        : "=r"(hi8) : "f"(v2 * inv_scale), "f"(v3 * inv_scale));
    return (lo8 & 0xFFu) | ((hi8 & 0xFFu) << 8u);
}
// @prim:end quant_pack_e2m1_sm100

// @prim:begin quant_pack_e2m1_legacy
// Exact branchless nearest-level E2M1 encoder {0,0.5,1,1.5,2,3,4,6} (RNE ties-to-even) for sm_61..sm_90a.
__device__ __forceinline__ uint32_t f32_to_e2m1_nib_legacy(float x) {
    const uint32_t s = (__float_as_uint(x) >> 28u) & 0x8u;
    const float a = fabsf(x);
    uint32_t c = (a > 0.25f) ? 1u : 0u;
    c += (a >= 0.75f) ? 1u : 0u;
    c += (a > 1.25f) ? 1u : 0u;
    c += (a >= 1.75f) ? 1u : 0u;
    c += (a > 2.5f) ? 1u : 0u;
    c += (a >= 3.5f) ? 1u : 0u;
    c += (a > 5.0f) ? 1u : 0u;
    return (c == 0u) ? 0u : (s | c);
}

__device__ __forceinline__ uint32_t quant_f32x4_to_e2m1x4_lo16(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    return f32_to_e2m1_nib_legacy(v0 * inv_scale)
         | (f32_to_e2m1_nib_legacy(v1 * inv_scale) << 4u)
         | (f32_to_e2m1_nib_legacy(v2 * inv_scale) << 8u)
         | (f32_to_e2m1_nib_legacy(v3 * inv_scale) << 12u);
}
// @prim:end quant_pack_e2m1_legacy

// @prim:begin f32_to_ue4m3_ceil
// Pure-integer unsigned E4M3FN ceiling block-scale encoder returning uint8_t in 0x00..0x7E (never 0x7F NaN).
__device__ __forceinline__ uint8_t f32_to_ue4m3_ceil(float v) {
    const uint32_t raw = __float_as_uint(v);
    if (raw == 0u || (raw & 0x80000000u) != 0u || raw > 0x7F800000u) return 0u;
    if (raw >= 0x43E00000u) return 0x7Eu;
    if (raw < 0x3C800000u) {
        const uint32_t exp = (raw >> 23u) & 0xFFu;
        if (exp < 118u) return 0x01u;
        const uint32_t mant = (raw & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 141u - exp;
        const uint32_t c = (mant + ((1u << shift) - 1u)) >> shift;
        return static_cast<uint8_t>((c > 0x7Eu) ? 0x7Eu : c);
    }
    const uint32_t bits = raw - 0x3C000000u;
    const uint32_t c = (bits + 0x000FFFFFu) >> 20u;
    return static_cast<uint8_t>((c > 0x7Eu) ? 0x7Eu : c);
}
// @prim:end f32_to_ue4m3_ceil

// @prim:begin ldmatrix_x4_pp
__device__ __forceinline__ void ldmatrix_x4_next(
    uint32_t* b0, uint32_t* b1, int mp, int k_mp, uint32_t base_addr, uint32_t step_bytes, uint32_t flip
) {
    if (mp + 1 < k_mp) {
        uint32_t* bnxt = (mp & 1) ? b0 : b1;
        ldmatrix_x4(bnxt[0], bnxt[1], bnxt[2], bnxt[3], (base_addr + static_cast<uint32_t>((mp + 1) * step_bytes)) ^ flip);
    }
}
// @prim:end ldmatrix_x4_pp

// @prim:begin transpose_4x4_u8
// Warp-uniform 4x4 byte-matrix transpose via 4 full-warp shuffles + 8 PRMT (avoids WARPSYNC trampolines).
__device__ __forceinline__ uint4 transpose_4x4_u8_warp(uint32_t v_val, int sub_d) {
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, v_val, sub_d);
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, v_val, 8 + sub_d);
    const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, v_val, 16 + sub_d);
    const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, v_val, 24 + sub_d);
    const uint32_t t0 = __byte_perm(v0, v1, 0x5140u);
    const uint32_t t1 = __byte_perm(v2, v3, 0x5140u);
    const uint32_t t2 = __byte_perm(v0, v1, 0x7362u);
    const uint32_t t3 = __byte_perm(v2, v3, 0x7362u);
    return make_uint4(
        __byte_perm(t0, t1, 0x5410u), __byte_perm(t0, t1, 0x7632u),
        __byte_perm(t2, t3, 0x5410u), __byte_perm(t2, t3, 0x7632u));
}
// @prim:end transpose_4x4_u8

// @prim:begin swapab_tile_geom
template <typename Policy>
struct SwapAbTileGeom {
    static constexpr int kBm = Policy::kBm;
    static constexpr int kBn = Policy::kBn;
    static constexpr int kMPerW = kBm / Policy::kWarpsM;
    static constexpr int kNPerW = kBn / Policy::kWarpsN;
    static constexpr int kNSub = kNPerW / 16;
    static constexpr int kMp = kMPerW / 16;
    static constexpr int kG = kMPerW / 8;
};
// @prim:end swapab_tile_geom

// @prim:begin imma_r9_stage_x_k64
template <int kBm, int kLoadRows, int kThreads>
__device__ __forceinline__ void r9_stage_x_k64_cpasync(
    uint4* s_x_dst, const uint4* __restrict__ x_u4, int m_base, int m_dim, int k_u4_off, int k_u4, int tid
) {
#pragma unroll
    for (int idx = tid; idx < kLoadRows * 4; idx += kThreads) {
        const int r = idx >> 2, c = idx & 3;
        const int gm = m_base + r;
        const bool in_m = (r < kBm) && (gm < m_dim);
        const bool in_k = (k_u4_off + c) < k_u4;
        cp_async_cg_l2_16(
            smem_u32_addr(s_x_dst + r * 4 + swizzle_col_u4(r, c, 1, 3)),
            x_u4 + static_cast<size_t>(in_m ? gm : (m_dim - 1)) * static_cast<size_t>(k_u4) + static_cast<size_t>(in_k ? (k_u4_off + c) : 0),
            (in_m && in_k) ? 16 : 0);
    }
}

__device__ __forceinline__ uint32_t r9_x_ldsm_base(const uint4* s_x0, int lane) {
    const int mat = lane >> 3, lr = lane & 7;
    const int xr0 = ((mat >> 1) << 3) + lr;
    return smem_u32_addr(s_x0 + xr0 * 4 + swizzle_col_u4(xr0, mat & 1, 1, 3));
}

template <int kMTiles>
struct R9TileGeom {
    static constexpr int kBm = kMTiles * 8;
    static constexpr int kLoadRows = (kBm < 16) ? 16 : kBm;
    static constexpr int kSmemRows = (kBm < 32) ? 32 : kBm;
    static constexpr int kXStageU4 = kSmemRows * 4;
};

template <int kMTiles>
__device__ __forceinline__ void r9_zero_acc(int32_t acc[kMTiles][4]) {
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0;
}

template <int kMTiles, bool kScaled = false>
__device__ __forceinline__ void r9_mma_k32_ldsm_x4(
    int32_t acc[kMTiles][4], uint32_t fa0, uint32_t fa1, uint32_t fa2, uint32_t fa3,
    uint32_t sx_cur, uint32_t flip, int32_t sc_lo = 1, int32_t sc_hi = 1
) {
    constexpr int kMp = (kMTiles + 1) >> 1;
#pragma unroll
    for (int mp = 0; mp < kMp; ++mp) {
        uint32_t b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, (sx_cur + static_cast<uint32_t>(mp * 1024)) ^ flip);
        const int m0 = mp * 2;
        if constexpr (kScaled) {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_s8_m16n8k32(s0, s1, s2, s3, fa0, fa1, fa2, fa3, b0, b1, 0, 0, 0, 0);
            acc[m0][0] += s0 * sc_lo; acc[m0][1] += s1 * sc_lo; acc[m0][2] += s2 * sc_hi; acc[m0][3] += s3 * sc_hi;
            if constexpr (kMTiles > 1) {
                const int m1 = m0 + 1;
                mma_s8_m16n8k32(s0, s1, s2, s3, fa0, fa1, fa2, fa3, b2, b3, 0, 0, 0, 0);
                acc[m1][0] += s0 * sc_lo; acc[m1][1] += s1 * sc_lo; acc[m1][2] += s2 * sc_hi; acc[m1][3] += s3 * sc_hi;
            }
        } else {
            mma_s8_m16n8k32(acc[m0][0], acc[m0][1], acc[m0][2], acc[m0][3], fa0, fa1, fa2, fa3, b0, b1, acc[m0][0], acc[m0][1], acc[m0][2], acc[m0][3]);
            if constexpr (kMTiles > 1) {
                const int m1 = m0 + 1;
                mma_s8_m16n8k32(acc[m1][0], acc[m1][1], acc[m1][2], acc[m1][3], fa0, fa1, fa2, fa3, b2, b3, acc[m1][0], acc[m1][1], acc[m1][2], acc[m1][3]);
            }
        }
    }
}
// @prim:end imma_r9_stage_x_k64

// @prim:begin imma_r9_epilogue_ue8m7
__device__ __forceinline__ int8_t r9_round_clamp_i8(float v) {
    const float cl = fminf(fmaxf(v, -127.0f), 127.0f);
    return static_cast<int8_t>(__float_as_int(cl + 12582912.0f) - 0x4B400000);
}

__device__ __forceinline__ void r9_warp_emit_row128_ue8m7(
    const float* s_row,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    int m_idx,
    int grp_idx,
    int m_dim,
    int n_dim,
    int n_groups,
    int tok_slot,
    int lane
) {
    const int sw = (tok_slot & 6) << 2;
    const int c4 = lane << 2;
    const float4 fv = *reinterpret_cast<const float4*>(s_row + (c4 ^ sw));
    float mx = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    const uint16_t sc_bits = (mx > 0.0f) ? f32_to_ue8m7(mx * (1.0f / 127.0f)) : 0u;
    const float sc_val = ue8m7_to_f32(sc_bits);
    const float inv_sc = (sc_val > 0.0f) ? __fdividef(1.0f, sc_val) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(r9_round_clamp_i8(fv.x * inv_sc)));
    const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(r9_round_clamp_i8(fv.y * inv_sc)));
    const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(r9_round_clamp_i8(fv.z * inv_sc)));
    const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(r9_round_clamp_i8(fv.w * inv_sc)));
    const uint32_t pk = __byte_perm(__byte_perm(q0, q1, 0x0040u), __byte_perm(q2, q3, 0x0040u), 0x5410u);
    const int col_base = grp_idx << 7;
    if (m_idx < m_dim) {
        int8_t* out_q_row = d_out_q + static_cast<size_t>(m_idx) * static_cast<size_t>(n_dim);
        if ((n_dim & 3) == 0) {
            const int col0 = col_base + c4;
            if (col0 + 3 < n_dim) {
                reinterpret_cast<uint32_t*>(out_q_row)[col0 >> 2] = pk;
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int lc = (p << 5) + lane;
                if (col_base + lc < n_dim) {
                    out_q_row[col_base + lc] = r9_round_clamp_i8(s_row[lc ^ sw] * inv_sc);
                }
            }
        }
        if (lane == 0) {
            d_out_scales[static_cast<size_t>(m_idx) * static_cast<size_t>(n_groups) + static_cast<size_t>(grp_idx)] = sc_bits;
        }
    }
}

template <int kMTiles, int kThreads>
__device__ __forceinline__ void r9_imma_epilogue_8w_ue8m7(
    const int32_t d_a[kMTiles][4],
    const int32_t d_b[kMTiles][4],
    float* s_epi,
    const float* __restrict__ row_scales,
    const float* __restrict__ x_scales,
    int8_t* __restrict__ d_out_q,
    uint16_t* __restrict__ d_out_scales,
    float sc_mult,
    int m_dim,
    int n_dim
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int grp_idx = static_cast<int>(blockIdx.x), m_base = static_cast<int>(blockIdx.y) * (kMTiles << 3);
    const int n_groups = (n_dim + 127) >> 7, n_gb = grp_idx << 7;
    const int r0a = (wid << 4) + gid;
    const int r1a = r0a + 8;
    const float rs0a = (n_gb + r0a < n_dim) ? (row_scales[n_gb + r0a] * sc_mult) : 0.0f;
    const float rs1a = (n_gb + r1a < n_dim) ? (row_scales[n_gb + r1a] * sc_mult) : 0.0f;
    const int r0b = ((wid + 4) << 4) + gid;
    const int r1b = r0b + 8;
    const float rs0b = (kThreads == 128 && n_gb + r0b < n_dim) ? (row_scales[n_gb + r0b] * sc_mult) : 0.0f;
    const float rs1b = (kThreads == 128 && n_gb + r1b < n_dim) ? (row_scales[n_gb + r1b] * sc_mult) : 0.0f;
    const int tok0 = tid4 * 2;
    const int tok1 = tok0 + 1;
    const int sw0 = (tok0 & 6) << 2;
    const int sw1 = (tok1 & 6) << 2;

#pragma unroll
    for (int mt_blk = 0; mt_blk < kMTiles; ++mt_blk) {
        const int m0_g = m_base + (mt_blk << 3) + tok0;
        const int m1_g = m0_g + 1;
        const float xs0 = (m0_g < m_dim) ? x_scales[m0_g] : 0.0f;
        const float xs1 = (m1_g < m_dim) ? x_scales[m1_g] : 0.0f;
        s_epi[tok0 * 128 + (r0a ^ sw0)] = static_cast<float>(d_a[mt_blk][0]) * (rs0a * xs0);
        s_epi[tok0 * 128 + (r1a ^ sw0)] = static_cast<float>(d_a[mt_blk][2]) * (rs1a * xs0);
        s_epi[tok1 * 128 + (r0a ^ sw1)] = static_cast<float>(d_a[mt_blk][1]) * (rs0a * xs1);
        s_epi[tok1 * 128 + (r1a ^ sw1)] = static_cast<float>(d_a[mt_blk][3]) * (rs1a * xs1);
        if constexpr (kThreads == 128) {
            s_epi[tok0 * 128 + (r0b ^ sw0)] = static_cast<float>(d_b[mt_blk][0]) * (rs0b * xs0);
            s_epi[tok0 * 128 + (r1b ^ sw0)] = static_cast<float>(d_b[mt_blk][2]) * (rs1b * xs0);
            s_epi[tok1 * 128 + (r0b ^ sw1)] = static_cast<float>(d_b[mt_blk][1]) * (rs0b * xs1);
            s_epi[tok1 * 128 + (r1b ^ sw1)] = static_cast<float>(d_b[mt_blk][3]) * (rs1b * xs1);
        }
        __syncthreads();
#pragma unroll
        for (int sw_base = 0; sw_base < 8; sw_base += kWarps) {
            const int tok_slot = sw_base + wid;
            r9_warp_emit_row128_ue8m7(
                s_epi + tok_slot * 128,
                d_out_q, d_out_scales,
                m_base + (mt_blk << 3) + tok_slot, grp_idx,
                m_dim, n_dim, n_groups, tok_slot, lane
            );
        }
        if (mt_blk + 1 < kMTiles) {
            __syncthreads();
        }
    }
}
// @prim:end imma_r9_epilogue_ue8m7

// @prim:begin imma_r9_256_helpers
template <int kMTiles, int kThreads>
__device__ __forceinline__ uint32_t r9_begin_k64_step(
    uint4 s_x[2][R9TileGeom<kMTiles>::kXStageU4],
    const uint4* __restrict__ x_u4,
    uint32_t s_x_ld0, int m_base, int m_dim, int k64, int n_k64, int k_u4, int tid
) {
    using G = R9TileGeom<kMTiles>;
    const int cur_x = k64 & 1;
    if ((k64 + 1) < n_k64) {
        r9_stage_x_k64_cpasync<G::kBm, G::kLoadRows, kThreads>(s_x[cur_x ^ 1], x_u4, m_base, m_dim, (k64 + 1) << 2, k_u4, tid);
        cp_async_commit();
    }
    return s_x_ld0 + static_cast<uint32_t>(cur_x * G::kXStageU4 * 16);
}

template <int kMTiles>
__device__ __forceinline__ void r9_imma_epilogue_256_ue8m7(
    const int32_t acc[kMTiles][4], void* s_epi, const float* __restrict__ row_scales,
    const float* __restrict__ x_scales, int8_t* __restrict__ d_out_q, uint16_t* __restrict__ d_out_scales,
    int m_dim, int n_dim, float sc_mult = 1.0f
) {
    r9_imma_epilogue_8w_ue8m7<kMTiles, 256>(
        acc, acc, reinterpret_cast<float*>(s_epi), row_scales, x_scales, d_out_q, d_out_scales, sc_mult, m_dim, n_dim);
}
// @prim:end imma_r9_256_helpers

}  // namespace gpu_triage_cg
