#pragma once
// Policy-parameterized warp-cooperative streaming M=1 dp4a GEMV skeleton (26 extended formats).
// Guarantees: 0 BAR.SYNC, 0 lambdas (faial-clean), 0 #if __CUDA_ARCH__, 0 LDG.U8/U16,
// 1.0x coalesced x_i8 + w_row, 0xFFFFFFFF uniform __shfl_sync header broadcast, 0 B stack/spills.
#include <cstdint>

namespace gpu_triage_cg {

// @section:begin gemv_ext_shfl_u32
__device__ __forceinline__ uint32_t gemv_ext_shfl_u32(uint32_t v, int lead) {
    return __shfl_sync(0xFFFFFFFFu, v, lead);
}
// @section:end gemv_ext_shfl_u32

// @section:begin gemv_ext_shfl_u16
__device__ __forceinline__ uint16_t gemv_ext_shfl_u16(uint16_t v, int lead) {
    return static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), lead));
}
// @section:end gemv_ext_shfl_u16

// @section:begin gemv_ext_shfl_u2
__device__ __forceinline__ uint2 gemv_ext_shfl_u2(uint2 v, int lead) {
    return make_uint2(__shfl_sync(0xFFFFFFFFu, v.x, lead), __shfl_sync(0xFFFFFFFFu, v.y, lead));
}
// @section:end gemv_ext_shfl_u2

// @section:begin gemv_ext_hdr_u32
struct GemvExtHdrU32 {
    using Hdr = uint32_t;
    __device__ __forceinline__ static Hdr zero_hdr() { return 0u; }
    __device__ __forceinline__ static Hdr bcast_hdr(Hdr h, int lead) { return gemv_ext_shfl_u32(h, lead); }
};
// @section:end gemv_ext_hdr_u32

// @section:begin gemv_ext_hdr_u32_ef
struct GemvExtHdrU32Ef : GemvExtHdrU32 {
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return ldg_ef_u32(reinterpret_cast<const uint32_t*>(w + off)); }
};
// @section:end gemv_ext_hdr_u32_ef

// @section:begin gemv_ext_hdr_u8_pad4
struct GemvExtHdrU8Pad4 : GemvExtHdrU32 {
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return load_u32_pad4_stream(w, off) & 0xFFu; }
};
// @section:end gemv_ext_hdr_u8_pad4

// @section:begin gemv_ext_hdr_u16
struct GemvExtHdrU16 {
    using Hdr = uint16_t;
    __device__ __forceinline__ static Hdr zero_hdr() { return 0u; }
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return load_u16_pad4_stream(w, off); }
    __device__ __forceinline__ static Hdr bcast_hdr(Hdr h, int lead) { return gemv_ext_shfl_u16(h, lead); }
};
// @section:end gemv_ext_hdr_u16

// @section:begin gemv_ext_dm_dot
__device__ __forceinline__ float gemv_ext_dm_dot(uint32_t dm, int32_t s_qx, int32_t s_x) {
    return fmaf(f16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu)), static_cast<float>(s_qx),
                f16_bits_to_f32(static_cast<uint16_t>(dm >> 16u)) * static_cast<float>(s_x));
}
// @section:end gemv_ext_dm_dot

// @section:begin gemv_ext_u2_dot
__device__ __forceinline__ float gemv_ext_u2_dot(const uint8_t* w_row, size_t off, uint16_t db, int32_t xv, int32_t s_x, int e) {
    const uint32_t w = load_u32_pad4_stream(w_row, off + 2u + static_cast<size_t>(e >> 2) * 4u);
    return f16_bits_to_f32(db) * static_cast<float>(dp4a_u8s8(unpack_u2x4(w >> ((e & 3) * 8)), static_cast<uint32_t>(xv), 0) - s_x);
}
// @section:end gemv_ext_u2_dot

// @section:begin gemv_ext_emit_out
template <typename Policy>
__device__ __forceinline__ void gemv_ext_emit_out(
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_y, float (&acc)[Policy::kRowsPerWarp], float scale, int row0, int lane, int n_dim
) {
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
        const float sum = warp_sum_f32(acc[r]) * scale;
        if (lane == 0 && row0 + r < n_dim) d_y[row0 + r] = sum;
    }
}
// @section:end gemv_ext_emit_out

// @section:begin gemv_ext_emit_scaled
template <typename Policy, typename AccT>
__device__ __forceinline__ void gemv_ext_emit_scaled(
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host/logits; 4*N bytes)
    float* __restrict__ d_y, AccT (&acc)[Policy::kRowsPerWarp], const float* __restrict__ row_scales,
    float x_sc, int row0, int lane, int n_dim
) {
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
        const float rs = (row0 + r < n_dim && row_scales != nullptr) ? row_scales[row0 + r] : 1.0f;
        const float sum = warp_sum_f32(static_cast<float>(acc[r])) * (rs * x_sc);
        if (lane == 0 && row0 + r < n_dim) d_y[row0 + r] = sum;
    }
}
// @section:end gemv_ext_emit_scaled

// @section:begin gemv_ext_run
template <int kShift, int kLanes, size_t kBytes, bool kXSum, bool kDblX = false>
struct GemvExtSpec {
    static constexpr int kBlockShift = kShift, kLanesPerBlk = kLanes;
    static constexpr size_t kBlockBytes = kBytes;
    static constexpr bool kNeedsXSum = kXSum, kDoubleX = kDblX;
};

template <typename Policy, typename FormatOp>
__device__ __forceinline__ void gemv_ext_run(
    const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
    float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes
) {
    constexpr int kLanes = FormatOp::kLanesPerBlk;
    constexpr int kBpi = 32 / kLanes;
    constexpr int kXShift = FormatOp::kBlockShift - 2;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid) * Policy::kRowsPerWarp;
    if (row0 >= n_dim) return;
    const int nb = k_dim >> FormatOp::kBlockShift;
    const int sub_b = (kBpi > 1) ? (lane / kLanes) : 0;
    const int e = (kBpi > 1) ? (lane & (kLanes - 1)) : lane;
    const int lead = (kBpi > 1) ? (lane & ~(kLanes - 1)) : 0;
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    float acc[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) acc[r] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += kBpi) {
        const int b = (kBpi > 1) ? (b0 + sub_b) : b0;
        const bool ok = (kBpi > 1) ? (b < nb) : true;
        const int32_t xv = ok ? x32[(b << kXShift) + e] : 0;
        const int32_t xv1 = (FormatOp::kDoubleX && ok) ? x32[(b << kXShift) + 32 + e] : 0;
        const int32_t s_x = FormatOp::kNeedsXSum ? dp4a_s8(0x01010101, xv, 0) : 0;
#pragma unroll
        for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
            const bool rok = ok && (row0 + r < n_dim);
            const uint8_t* w_row = w_base + static_cast<size_t>(rok ? (row0 + r) : 0) * static_cast<size_t>(row_bytes);
            const size_t off = static_cast<size_t>(rok ? b : 0) * FormatOp::kBlockBytes;
            typename FormatOp::Hdr hdr = FormatOp::zero_hdr();
            if (rok && (!Policy::kBroadcastHdr || lane == lead)) hdr = FormatOp::load_hdr(w_row, off);
            if constexpr (Policy::kBroadcastHdr) hdr = FormatOp::bcast_hdr(hdr, lead);
            if (rok) acc[r] += FormatOp::dot(w_row, off, hdr, xv, xv1, s_x, e);
        }
    }
    gemv_ext_emit_out<Policy>(d_y, acc, x_sc, row0, lane, n_dim);
}
// @section:end gemv_ext_run

// @section:begin gemv_ext_q4_1
// Q4_1: block=32, 20B={half d, half m, u8 qs[16]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtQ41 : GemvExtSpec<5, 8, 20u, true>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr dm, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 4 + (e & 3) * 4));
        return gemv_ext_dm_dot(dm, dp4a_u8s8(((e < 4) ? w : (w >> 4u)) & 0x0F0F0F0Fu, static_cast<uint32_t>(xv), 0), s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q4_1_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ41>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q4_1

// @section:begin gemv_ext_q5_0
// Q5_0: block=32, 22B={half d, u8 qh[4], u8 qs[16]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtQ50 : GemvExtSpec<5, 8, 22u, true> {
    struct Hdr { uint16_t db; uint32_t qh; };
    __device__ __forceinline__ static Hdr zero_hdr() { return Hdr{0u, 0u}; }
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return Hdr{load_u16_pad4_stream(w, off), load_u32_pad4_stream(w, off + 2u)}; }
    __device__ __forceinline__ static Hdr bcast_hdr(Hdr h, int lead) { return Hdr{gemv_ext_shfl_u16(h.db, lead), gemv_ext_shfl_u32(h.qh, lead)}; }
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr h, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t w = load_u32_pad4_stream(w_row, off + 6u + static_cast<size_t>(e & 3) * 4u);
        return f16_bits_to_f32(h.db) * static_cast<float>(dp4a_u8s8(q5_pack_u8x4((e < 4) ? w : (w >> 4u), h.qh >> (e * 4)), static_cast<uint32_t>(xv), 0) - 16 * s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q5_0_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ50>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q5_0

// @section:begin gemv_ext_q5_1
// Q5_1: block=32, 24B={half d, half m, u8 qh[4], u8 qs[16]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtQ51 : GemvExtSpec<5, 8, 24u, true> {
    using Hdr = uint2;
    __device__ __forceinline__ static Hdr zero_hdr() { return make_uint2(0u, 0u); }
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return ldg_ef_u2(reinterpret_cast<const uint2*>(w + off)); }
    __device__ __forceinline__ static Hdr bcast_hdr(Hdr h, int lead) { return gemv_ext_shfl_u2(h, lead); }
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr dmqh, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 8 + (e & 3) * 4));
        const int32_t s_qx = dp4a_u8s8(q5_pack_u8x4((e < 4) ? w : (w >> 4u), dmqh.y >> (e * 4)), static_cast<uint32_t>(xv), 0);
        return fmaf(f16_bits_to_f32(static_cast<uint16_t>(dmqh.x & 0xFFFFu)), static_cast<float>(s_qx),
                    f16_bits_to_f32(static_cast<uint16_t>(dmqh.x >> 16u)) * static_cast<float>(s_x));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q5_1_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ51>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q5_1

// @section:begin gemv_ext_q6_0
// Q6_0: block=32, 26B={half d, u8 qh[8], u8 qs[16]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtQ60 : GemvExtSpec<5, 8, 26u, true> {
    struct Hdr { uint16_t db; uint32_t qh0, qh1; };
    __device__ __forceinline__ static Hdr zero_hdr() { return Hdr{0u, 0u, 0u}; }
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return Hdr{load_u16_pad4_stream(w, off), load_u32_pad4_stream(w, off + 2u), load_u32_pad4_stream(w, off + 6u)}; }
    __device__ __forceinline__ static Hdr bcast_hdr(Hdr h, int lead) { return Hdr{gemv_ext_shfl_u16(h.db, lead), gemv_ext_shfl_u32(h.qh0, lead), gemv_ext_shfl_u32(h.qh1, lead)}; }
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr h, int32_t xv, int32_t, int32_t s_x, int e) {
        const int i = e & 3;
        const uint32_t h4 = ((i & 1) ? h.qh1 : h.qh0) >> ((i < 2) ? 0u : 4u);
        const uint32_t w = load_u32_pad4_stream(w_row, off + 10u + static_cast<size_t>(i) * 4u);
        const uint32_t q = (e < 4) ? ((w & 0x0F0F0F0Fu) | ((h4 & 0x03030303u) << 4u)) : (((w >> 4u) & 0x0F0F0F0Fu) | ((h4 & 0x0C0C0C0Cu) << 2u));
        return f16_bits_to_f32(h.db) * static_cast<float>(dp4a_u8s8(q, static_cast<uint32_t>(xv), 0) - 32 * s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q6_0_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ60>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q6_0

// @section:begin gemv_ext_q8_1
// Q8_1: block=32, 36B={half d, half s, i8 qs[32]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtQ81 : GemvExtSpec<5, 8, 36u, false>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr ds, int32_t xv, int32_t, int32_t, int e) {
        return f16_bits_to_f32(static_cast<uint16_t>(ds & 0xFFFFu)) * static_cast<float>(dp4a_s8(static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 4 + e * 4))), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q8_1_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ81>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q8_1

// @section:begin gemv_ext_q8_k
// Q8_K: block=256, 292B={float d, float sum, i8 qs[256], i16 bsums[16]}, 32 lanes/blk.
struct GemvExtQ8k : GemvExtSpec<8, 32, 292u, false, true>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv0, int32_t xv1, int32_t, int e) {
        const int32_t w0 = static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 8 + e * 4)));
        const int32_t w1 = static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 136 + e * 4)));
        return __uint_as_float(db) * static_cast<float>(dp4a_s8(w1, xv1, dp4a_s8(w0, xv0, 0)));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q8_k_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ8k>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q8_k

// @section:begin gemv_ext_q8_k64
// Q8_K64: block=64, 68B={float d, i8 qs[64]}, 16 lanes/blk, 2 blk/iter.
struct GemvExtQ8k64 : GemvExtSpec<6, 16, 68u, false>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t, int e) {
        return __uint_as_float(db) * static_cast<float>(dp4a_s8(static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 4 + e * 4))), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q8_k64_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ8k64>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q8_k64

// @section:begin gemv_ext_q8_k128
// Q8_K128: block=128, 144B={float d, i32 s, i16 bsums[4], i8 qs[128]}, 32 lanes/blk.
struct GemvExtQ8k128 : GemvExtSpec<7, 32, 144u, false>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t, int e) {
        return __uint_as_float(db) * static_cast<float>(dp4a_s8(static_cast<int32_t>(ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 16 + e * 4))), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q8_k128_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ8k128>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q8_k128

// @section:begin gemv_ext_q2_0
// Q2_0: block=64, 18B={half d, u8 qs[16]}, 16 lanes/blk, 2 blk/iter.
struct GemvExtQ20 : GemvExtSpec<6, 16, 18u, true>, GemvExtHdrU16 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t s_x, int e) { return gemv_ext_u2_dot(w_row, off, db, xv, s_x, e); }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_q2_0_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtQ20>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_q2_0

// @section:begin gemv_ext_pq1_0
// PQ1_0: block=64, 10B={half d, u8 qs[8]}, 16 lanes/blk, 2 blk/iter.
struct GemvExtPq10 : GemvExtSpec<6, 16, 10u, true>, GemvExtHdrU16 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t qw = load_u32_pad4_stream(w_row, off + 2u + static_cast<size_t>(e >> 3) * 4u);
        return f16_bits_to_f32(db) * static_cast<float>(2 * dp4a_u8s8((((qw >> ((e & 7) * 4)) & 0x0Fu) * 0x00204081u) & 0x01010101u, static_cast<uint32_t>(xv), 0) - s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_pq1_0_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtPq10>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_pq1_0

// @section:begin gemv_ext_pq2_0
// PQ2_0: block=128, 34B={half d, u8 qs[32]}, 32 lanes/blk.
struct GemvExtPq20 : GemvExtSpec<7, 32, 34u, true>, GemvExtHdrU16 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t s_x, int e) { return gemv_ext_u2_dot(w_row, off, db, xv, s_x, e); }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_pq2_0_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtPq20>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_pq2_0

// @section:begin gemv_ext_pq2_0m
// PQ2_0M: block=128, 36B={half d, half m, u8 qs[32]}, 32 lanes/blk.
struct GemvExtPq20m : GemvExtSpec<7, 32, 36u, true>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr dm, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 4 + (e >> 2) * 4));
        return gemv_ext_dm_dot(dm, dp4a_u8s8(unpack_u2x4(w >> ((e & 3) * 8)), static_cast<uint32_t>(xv), 0), s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_pq2_0m_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtPq20m>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_pq2_0m

// @section:begin gemv_ext_mxfp6_e2m3
// OCP MXFP6 E2M3: block=32, 25B={u8 e8m0, u8 qs[24]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtMxfp6E2m3 : GemvExtSpec<5, 8, 25u, false>, GemvExtHdrU8Pad4 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr eb, int32_t xv, int32_t, int32_t, int e) {
        const uint32_t b24 = load_u32_pad4_stream(w_row, off + 1u + static_cast<size_t>(e) * 3u) & 0xFFFFFFu;
        return (e8m0_to_f32(static_cast<uint8_t>(eb)) * 0.125f) * static_cast<float>(dp4a_s8(static_cast<int32_t>(pack_e2m3x4_s8_swar(b24)), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_mxfp6_e2m3_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtMxfp6E2m3>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_mxfp6_e2m3

// @section:begin gemv_ext_mxfp6_e3m2
// OCP MXFP6 E3M2 (2-limb lossless Pure-INT): block=32, 25B={u8 e8m0, u8 qs[24]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtMxfp6E3m2 : GemvExtSpec<5, 8, 25u, false>, GemvExtHdrU8Pad4 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr eb, int32_t xv, int32_t, int32_t, int e) {
        const uint32_t b24 = load_u32_pad4_stream(w_row, off + 1u + static_cast<size_t>(e) * 3u) & 0xFFFFFFu;
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = (b24 >> (i * 6)) & 0x3Fu;
            const int32_t ex = static_cast<int32_t>((c >> 2u) & 7u), m = static_cast<int32_t>(c & 3u);
            const int32_t mag = (ex == 0) ? m : ((4 + m) << (ex - 1));
            const int32_t s_lo = (ex < 6) ? ((c & 0x20u) ? -mag : mag) : 0;
            const int32_t s_hi = (ex >= 6) ? ((c & 0x20u) ? -(mag >> 2) : (mag >> 2)) : 0;
            lo |= (static_cast<uint32_t>(s_lo) & 0xFFu) << (i * 8);
            hi |= (static_cast<uint32_t>(s_hi) & 0xFFu) << (i * 8);
        }
        return (e8m0_to_f32(static_cast<uint8_t>(eb)) * 0.0625f) * static_cast<float>(dp4a_s8(static_cast<int32_t>(lo), xv, 0) + (dp4a_s8(static_cast<int32_t>(hi), xv, 0) << 2));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_mxfp6_e3m2_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtMxfp6E3m2>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_mxfp6_e3m2

// @section:begin gemv_ext_mxint8
// OCP MXINT8: block=32, 33B={u8 e8m0, i8 qs[32]}, 8 lanes/blk, 4 blk/iter.
struct GemvExtMxint8 : GemvExtSpec<5, 8, 33u, false>, GemvExtHdrU8Pad4 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr eb, int32_t xv, int32_t, int32_t, int e) {
        return e8m0_to_f32(static_cast<uint8_t>(eb)) * static_cast<float>(dp4a_s8(static_cast<int32_t>(load_u32_pad4_stream(w_row, off + 1u + static_cast<size_t>(e) * 4u)), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_mxint8_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtMxint8>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_mxint8

// @section:begin gemv_ext_fp8_row
// FP8 E4M3FN / E4M3FNUZ per-row (1 B/w + f32 row scale, uint4 coalesced loads).
template <typename Policy, bool kFnuz>
__device__ __forceinline__ void gemv_ext_fp8_row_impl(
    const uint8_t* __restrict__ w_base, const float* __restrict__ row_scales, const int8_t* __restrict__ x_i8,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
    float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid) * Policy::kRowsPerWarp;
    if (row0 >= n_dim) return;
    const int k_u4 = k_dim >> 4;
    const uint4* x16 = reinterpret_cast<const uint4*>(x_i8);
    float acc[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) acc[r] = 0.0f;
    for (int i = lane; i < k_u4; i += 32) {
        const uint4 xv = x16[i];
        const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
            if (row0 + r < n_dim) {
                const uint4 wv = ldg_ef_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row0 + r) * static_cast<size_t>(row_bytes)) + i);
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t b = (ww[j] >> (c * 8)) & 0xFFu;
                        const float wf = kFnuz ? e4m3fnuz_byte_to_f32(b) : e4m3fn_byte_to_f32(b);
                        acc[r] = fmaf(wf, static_cast<float>(static_cast<int8_t>((xx[j] >> (c * 8)) & 0xFFu)), acc[r]);
                    }
                }
            }
        }
    }
    gemv_ext_emit_scaled<Policy>(d_y, acc, row_scales, x_sc, row0, lane, n_dim);
}
// @section:end gemv_ext_fp8_row

// @section:begin gemv_ext_nf4
// NF4 (0-SMEM 4-word register LUT, exact round(create_normal_map(4)*127)):
// block=64, 34B={half d, u8 qs[32]}, 16 lanes/blk, 2 blk/iter.
struct GemvExtNf4 : GemvExtSpec<6, 16, 34u, false>, GemvExtHdrU16 {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr db, int32_t xv, int32_t, int32_t, int e) {
        constexpr uint32_t T0 = 0xCEBDA881u, T1 = 0x00F4E9DCu, T2 = 0x2B1F140Au, T3 = 0x7F5C4738u;
        const uint32_t w = load_u32_pad4_stream(w_row, off + 2u + static_cast<size_t>(e >> 1) * 4u);
        const uint32_t q4 = (e & 1) ? ((w >> 4u) & 0x0F0F0F0Fu) : (w & 0x0F0F0F0Fu);
        const uint32_t sel = (q4 & 0xFu) | (((q4 >> 8u) & 0xFu) << 4u) | (((q4 >> 16u) & 0xFu) << 8u) | (((q4 >> 24u) & 0xFu) << 12u);
        const uint32_t dec = __byte_perm(__byte_perm(T0, T1, sel), __byte_perm(T2, T3, sel), 0x3210u | ((sel & 0x8888u) >> 1u));
        return (f16_bits_to_f32(db) * (1.0f / 127.0f)) * static_cast<float>(dp4a_s8(static_cast<int32_t>(dec), xv, 0));
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_nf4_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtNf4>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_nf4

// @section:begin gemv_ext_awq_u4_zp_g128
// AWQ/GPTQ asymmetric u4+zp g128: block=128, 68B={half d, u8 zp, u8 pad, u8 qs[64]}, 32 lanes/blk.
struct GemvExtAwqU4 : GemvExtSpec<7, 32, 68u, true>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr hdr, int32_t xv, int32_t, int32_t s_x, int e) {
        const uint32_t w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(w_row + off + 4 + (e & 15) * 4));
        const uint32_t q = ((e < 16) ? w : (w >> 4u)) & 0x0F0F0F0Fu;
        return f16_bits_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * static_cast<float>(dp4a_u8s8(q, static_cast<uint32_t>(xv), 0) - static_cast<int32_t>((hdr >> 16u) & 0xFu) * s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_awq_u4_zp_g128_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtAwqU4>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_awq_u4_zp_g128

// @section:begin gemv_ext_int3_g128
// INT3/UINT3 asymmetric g128: block=128, 52B={half d, u8 zp, u8 pad, u8 qs[48]}, 32 lanes/blk.
struct GemvExtInt3 : GemvExtSpec<7, 32, 52u, true>, GemvExtHdrU32Ef {
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr hdr, int32_t xv, int32_t, int32_t s_x, int e) {
        const int bit_off = e * 12;
        const uint32_t w = load_u32_pad4_stream(w_row, off + 4u + static_cast<size_t>(bit_off >> 3)) >> (bit_off & 7);
        const uint32_t q4 = (w & 7u) | (((w >> 3u) & 7u) << 8u) | (((w >> 6u) & 7u) << 16u) | (((w >> 9u) & 7u) << 24u);
        return f16_bits_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu)) * static_cast<float>(dp4a_u8s8(q4, static_cast<uint32_t>(xv), 0) - static_cast<int32_t>((hdr >> 16u) & 7u) * s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_int3_g128_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtInt3>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_int3_g128

// @section:begin gemv_ext_bf16_pass
// BF16 passthrough: uint4 loads (8 BF16s/load), 0 LDG.U16.
template <typename Policy>
__device__ __forceinline__ void gemv_ext_bf16_pass_impl(
    const uint8_t* __restrict__ w_base, const float* __restrict__ x_f32,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
    float* __restrict__ d_y, int n_dim, int k_dim, int row_bytes
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid) * Policy::kRowsPerWarp;
    if (row0 >= n_dim) return;
    const int k_u4 = k_dim >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    float acc[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) acc[r] = 0.0f;
    for (int i = lane; i < k_u4; i += 32) {
        const float4 xa = x4[i * 2], xb = x4[i * 2 + 1];
#pragma unroll
        for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
            if (row0 + r < n_dim) {
                const uint4 wv = ldg_ef_u4(reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row0 + r) * static_cast<size_t>(row_bytes)) + i);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), xa.x, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16u)), xa.y, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), xa.z, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16u)), xa.w, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), xb.x, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16u)), xb.y, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), xb.z, acc[r]);
                acc[r] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16u)), xb.w, acc[r]);
            }
        }
    }
    gemv_ext_emit_out<Policy>(d_y, acc, 1.0f, row0, lane, n_dim);
}
// @section:end gemv_ext_bf16_pass

// @section:begin gemv_ext_exl3_half
// EXL3 procedural cb=1 (MCG) / cb=2 (MUL1) + half-integer K+0.5 bit-rate, 4 lanes/tile.
template <typename Policy, int kCb>
__device__ __forceinline__ void gemv_ext_exl3_half_impl(
    const uint8_t* __restrict__ w_base, const float* __restrict__ row_scales, const int8_t* __restrict__ x_i8,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
    float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes, int two_k
) {
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid) * Policy::kRowsPerWarp;
    if (row0 >= n_dim) return;
    const int n_tiles = k_dim >> 4, sub_t = lane >> 2, g = lane & 3;
    const size_t tile_bytes = static_cast<size_t>(two_k);
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    float acc[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) acc[r] = 0.0f;
    for (int t0 = 0; t0 < n_tiles; t0 += 8) {
        const int t = t0 + sub_t;
        if (t < n_tiles) {
            const size_t base = static_cast<size_t>(t) * tile_bytes;
            const int32_t xv = x32[(t << 2) + g];
#pragma unroll
            for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
                if (row0 + r < n_dim) {
                    const uint8_t* w_row = w_base + static_cast<size_t>(row0 + r) * static_cast<size_t>(row_bytes);
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        const size_t bit_off = (static_cast<size_t>((g << 2) + j) * static_cast<size_t>(two_k)) >> 1u;
                        const size_t b_off = bit_off >> 3u;
                        const uint32_t sh = static_cast<uint32_t>(bit_off & 7u);
                        uint32_t w;
                        if (b_off + 3u < tile_bytes) {
                            w = load_u32_pad4_stream(w_row, base + b_off);
                        } else {
                            const uint32_t rem_bits = static_cast<uint32_t>((tile_bytes - b_off) * 8u);
                            w = (load_u32_pad4_stream(w_row, base + b_off) & ((1u << rem_bits) - 1u)) | (load_u32_pad4_stream(w_row, base) << rem_bits);
                        }
                        const uint32_t idx16 = (w >> sh) & 0xFFFFu;
                        float wf;
                        if constexpr (kCb == 1) {
                            uint32_t xh = idx16 * 0xCBAC1FEDu;
                            asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(xh));
                            wf = f16_bits_to_f32(static_cast<uint16_t>(xh & 0xFFFFu)) + f16_bits_to_f32(static_cast<uint16_t>(xh >> 16u));
                        } else {
                            wf = fmaf(static_cast<float>(byte_sum_u8x4(exl3_hash_u32(idx16))), 1.0f / 147.7f, -510.0f / 147.7f);
                        }
                        acc[r] = fmaf(wf, static_cast<float>(static_cast<int8_t>((xv >> (j * 8)) & 0xFFu)), acc[r]);
                    }
                }
            }
        }
    }
    gemv_ext_emit_scaled<Policy>(d_y, acc, row_scales, x_sc, row0, lane, n_dim);
}
// @section:end gemv_ext_exl3_half

// @section:begin gemv_ext_prog23
// Progressive 2+1b Lloyd-Max codebook (Q2=2b vs Q3=3b from one packed base+refine artifact), 4 lanes/group.
template <typename Policy, bool kUseQ3>
__device__ __forceinline__ void gemv_ext_prog23_impl(
    const uint8_t* __restrict__ b2_base, const uint8_t* __restrict__ l1_base, const float* __restrict__ row_scales,
    const int8_t* __restrict__ x_i8,
    // FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
    float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int b2_row_bytes, int l1_row_bytes
) {
    constexpr uint32_t B2_T = 0x0D04FCF3u, Q3_LO = 0xFEFAF5EEu, Q3_HI = 0x120B0602u;
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid) * Policy::kRowsPerWarp;
    if (row0 >= n_dim) return;
    const int k_u4 = k_dim >> 4, sub_i = lane >> 2, u = lane & 3;
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_i8);
    int32_t s_qx[Policy::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Policy::kRowsPerWarp; ++r) s_qx[r] = 0;
    for (int i0 = 0; i0 < k_u4; i0 += 8) {
        const int i = i0 + sub_i;
        if (i < k_u4) {
            const int32_t xv = x32[(i << 2) + u];
#pragma unroll
            for (int r = 0; r < Policy::kRowsPerWarp; ++r) {
                if (row0 + r < n_dim) {
                    const uint32_t w = ldg_ef_u32(reinterpret_cast<const uint32_t*>(b2_base + static_cast<size_t>(row0 + r) * static_cast<size_t>(b2_row_bytes)) + i);
                    const uint32_t b2 = (w >> (u * 8)) & 0xFFu;
                    const uint32_t sel2 = (b2 & 3u) | (((b2 >> 2u) & 3u) << 4u) | (((b2 >> 4u) & 3u) << 8u) | (((b2 >> 6u) & 3u) << 12u);
                    uint32_t dec;
                    if constexpr (kUseQ3) {
                        const uint32_t rv = load_u16_pad4_stream(l1_base + static_cast<size_t>(row0 + r) * static_cast<size_t>(l1_row_bytes), static_cast<size_t>(i) * 2u);
                        const uint32_t l4 = (rv >> (u * 4)) & 0xFu;
                        dec = __byte_perm(Q3_LO, Q3_HI, ((sel2 << 1u) & 0x6666u) | (l4 & 1u) | ((l4 & 2u) << 3u) | ((l4 & 4u) << 6u) | ((l4 & 8u) << 9u));
                    } else {
                        dec = __byte_perm(B2_T, 0u, sel2);
                    }
                    s_qx[r] = dp4a_s8(static_cast<int32_t>(dec), xv, s_qx[r]);
                }
            }
        }
    }
    gemv_ext_emit_scaled<Policy>(d_y, s_qx, row_scales, x_sc, row0, lane, n_dim);
}
// @section:end gemv_ext_prog23

// @section:begin gemv_ext_sushi_e2m2
// 6-bit packed low4+hi2 with u16 E2M2 scale + invert bit 11 (block=128, 100B, 32 lanes/blk).
struct GemvExtSushiE2m2 : GemvExtSpec<7, 32, 100u, true>, GemvExtHdrU32 {
    __device__ __forceinline__ static Hdr load_hdr(const uint8_t* w, size_t off) { return ldg_ef_u32(reinterpret_cast<const uint32_t*>(w + off + 96u)); }
    __device__ __forceinline__ static float dot(const uint8_t* w_row, size_t off, Hdr meta, int32_t xv, int32_t, int32_t s_x, int e) {
        constexpr uint32_t E2M2_LO = 0x03020100u, E2M2_HI = 0x0C080604u;
        const int i = e & 15;
        const uint32_t e2m2 = meta & 0xFu;
        uint32_t sc_b;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sc_b) : "r"(E2M2_LO), "r"(E2M2_HI), "r"(e2m2 & 7u));
        const float mag_sc = static_cast<float>(sc_b & 0xFFu) * ((e2m2 & 8u) ? -0.5f : 0.5f);
        const float sc = (meta & (1u << 11u)) ? -mag_sc : mag_sc;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row + off);
        const uint32_t lw = ldg_ef_u32(w32 + i), hw = ldg_ef_u32(w32 + 16 + (i >> 1));
        const uint32_t h_pair = hw >> ((i & 1) ? 16u : 0u);
        const uint32_t q = (e < 16) ? q6_pack_u8x4(lw, h_pair & 0xFFu) : q6_pack_u8x4(lw >> 4u, (h_pair >> 8u) & 0xFFu);
        return sc * static_cast<float>(dp4a_u8s8(q, static_cast<uint32_t>(xv), 0) - 32 * s_x);
    }
};
// FP32_BOUNDARY(reason=host_boundary, proof=1D GEMV FP32 output vector [N] consumed by host; 4*N bytes)
template <typename Policy> __device__ __forceinline__ void gemv_ext_sushi_e2m2_impl(const uint8_t* __restrict__ w_base, const int8_t* __restrict__ x_i8, float* __restrict__ d_y, float x_sc, int n_dim, int k_dim, int row_bytes) { gemv_ext_run<Policy, GemvExtSushiE2m2>(w_base, x_i8, d_y, x_sc, n_dim, k_dim, row_bytes); }
// @section:end gemv_ext_sushi_e2m2

}  // namespace gpu_triage_cg
