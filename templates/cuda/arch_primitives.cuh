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
    return static_cast<int32_t>(__vsub4(pos, neg));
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
__device__ __forceinline__ void table16_decode8(
    uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t& lo4, uint32_t& hi4
) {
    const uint32_t sel0 = 0x3210u | ((q4 & 0x8888u) >> 1u);
    lo4 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel0);
    const uint32_t qhi = q4 >> 16u;
    const uint32_t sel1 = 0x3210u | ((qhi & 0x8888u) >> 1u);
    hi4 = __byte_perm(__byte_perm(t0, t1, qhi), __byte_perm(t2, t3, qhi), sel1);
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

// @prim:begin trellis_ring_base
// Procedural bit-ring trellis hash constants and 0-LUT SWAR state assembly.
__device__ __forceinline__ uint32_t trellis_k0(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xA4B0A0D3u : ((i == 1u) ? 0x56A38BFBu : ((i == 2u) ? 0x67BC822Du : 0xED744423u));
}

__device__ __forceinline__ uint32_t trellis_k1(uint32_t ph) {
    const uint32_t i = ph & 3u;
    return (i == 0u) ? 0xCA260199u : ((i == 1u) ? 0xE0A3BAE7u : ((i == 2u) ? 0x30541CA5u : 0x6764AA37u));
}

__device__ __forceinline__ uint32_t trellis_ring_state(uint32_t c_lo, uint32_t c_hi, uint32_t tg) {
    return (tg == 3u) ? c_lo : __funnelshift_l(c_lo, c_hi, (tg + 1u) << 3u);
}
// @prim:end trellis_ring_base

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
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}
// @prim:end warp_sum_i32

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
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}
// @prim:end warp_max_nonneg_legacy

// @prim:begin quant_pack_sm80
// Zero-F2I symmetric INT8 quantization + pack (4 floats -> uint32_t int8x4) on sm_80+.
// Uses +12582912.0f magic bias (exact RNE for |v| <= 127) and reversed-order cvt.pack.sat.s8.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    int32_t q0 = __float_as_int(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q1 = __float_as_int(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q2 = __float_as_int(fminf(fmaxf(v2 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q3 = __float_as_int(fminf(fmaxf(v3 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    uint32_t hi16, packed;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(hi16) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(q1), "r"(q0), "r"(hi16));
    return packed;
}
// @prim:end quant_pack_sm80

// @prim:begin quant_pack_legacy
// Zero-F2I symmetric INT8 quantization + pack (4 floats -> uint32_t int8x4) for sm_61..sm_75.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    int32_t q0 = __float_as_int(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q1 = __float_as_int(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q2 = __float_as_int(fminf(fmaxf(v2 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q3 = __float_as_int(fminf(fmaxf(v3 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    return (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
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

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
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
    );
}
// @prim:end ldmatrix_x4_sm75

// @prim:begin ldmatrix_x2_sm75
__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}
// @prim:end ldmatrix_x2_sm75

// @prim:begin ldmatrix_x1_sm75
__device__ __forceinline__ void ldmatrix_x1(uint32_t& r0, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
        : "=r"(r0)
        : "r"(smem_addr)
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
__device__ __forceinline__ void cta_swizzle_group_m(
    int grid_m, int grid_n, int group_m, int& bm_idx, int& bn_idx
) {
    if (group_m <= 1) {
        bm_idx = static_cast<int>(blockIdx.y);
        bn_idx = static_cast<int>(blockIdx.x);
        return;
    }
    const int linear = static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x);
    const int group_size = group_m * grid_n;
    const int grp = linear / group_size;
    const int rem = linear - grp * group_size;
    const int first_m = grp * group_m;
    const int cur_gm = min(group_m, grid_m - first_m);
    bm_idx = first_m + (rem % cur_gm);
    bn_idx = rem / cur_gm;
}
// @prim:end cta_swizzle

// @prim:begin mma_imma_u8s8_sm80
__device__ __forceinline__ void mma_u8s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
// @prim:end mma_imma_u8s8_sm80

// @prim:begin quant_pack_sum_sm80
// Zero-F2I symmetric INT8 quant + pack + int32 row sum (needed for unsigned trellis centering) on sm_80+.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4_sum(
    float v0, float v1, float v2, float v3, float inv_scale, int32_t& qsum
) {
    int32_t q0 = __float_as_int(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q1 = __float_as_int(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q2 = __float_as_int(fminf(fmaxf(v2 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q3 = __float_as_int(fminf(fmaxf(v3 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    qsum += (q0 + q1) + (q2 + q3);
    uint32_t hi16, packed;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(hi16) : "r"(q3), "r"(q2));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(q1), "r"(q0), "r"(hi16));
    return packed;
}
// @prim:end quant_pack_sum_sm80

// @prim:begin quant_pack_sum_legacy
// Zero-F2I symmetric INT8 quant + pack + int32 row sum for sm_61..sm_75.
__device__ __forceinline__ uint32_t quant_f32x4_to_s8x4_sum(
    float v0, float v1, float v2, float v3, float inv_scale, int32_t& qsum
) {
    int32_t q0 = __float_as_int(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q1 = __float_as_int(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q2 = __float_as_int(fminf(fmaxf(v2 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    int32_t q3 = __float_as_int(fminf(fmaxf(v3 * inv_scale, -127.0f), 127.0f) + 12582912.0f) - 0x4B400000;
    qsum += (q0 + q1) + (q2 + q3);
    return (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16u)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
}
// @prim:end quant_pack_sum_legacy

// @prim:begin vabsdiff4_sq_u8
// Pure-INT squared L2 distance across 4 packed uint8 elements via __vabsdiffu4 + dp4a.u32.u32 (0 I2F).
__device__ __forceinline__ uint32_t vabsdiff4_sq_u8(uint32_t a, uint32_t b) {
    const uint32_t diff = __vabsdiffu4(a, b);
    uint32_t sq;
    asm("dp4a.u32.u32 %0, %1, %1, 0;" : "=r"(sq) : "r"(diff));
    return sq;
}
// @prim:end vabsdiff4_sq_u8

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

}  // namespace gpu_triage_cg
