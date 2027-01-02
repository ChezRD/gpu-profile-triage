#pragma once
// Fused optimizer kernels (zero #if __CUDA_ARCH__, zero ATOM/RED, vectorized float4 fast paths):
//   - adamw_fused: decoupled weight decay + bias-corrected AdamW + deterministic clip_scale.
//   - lion_fused: sign-momentum Lion optimizer with decoupled weight decay.
//   - adamw_8bit_ue8m7: block-32 Pure-INT 8-bit AdamW state (4x less VRAM) + optional stochastic rounding.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin train_opt_vec4_helper
template <typename Policy, typename StepOp, bool kHasV>
__device__ __forceinline__ void opt_fused_vec4_impl(
    float* __restrict__ w,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ g,
    int n_elems,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float clip_scale
) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    if (tid < n4) {
        float4* w4 = reinterpret_cast<float4*>(w);
        float4* m4 = reinterpret_cast<float4*>(m);
        const float4 gv = reinterpret_cast<const float4*>(g)[tid];
        float4 wv = w4[tid], mv = m4[tid];
        float dummy = 0.0f;
        if constexpr (kHasV) {
            float4* v4 = reinterpret_cast<float4*>(v);
            float4 vv = v4[tid];
            StepOp::step(wv.x, mv.x, vv.x, gv.x * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.y, mv.y, vv.y, gv.y * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.z, mv.z, vv.z, gv.z * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.w, mv.w, vv.w, gv.w * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            v4[tid] = vv;
        } else {
            StepOp::step(wv.x, mv.x, dummy, gv.x * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.y, mv.y, dummy, gv.y * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.z, mv.z, dummy, gv.z * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
            StepOp::step(wv.w, mv.w, dummy, gv.w * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
        }
        w4[tid] = wv;
        m4[tid] = mv;
    }
    const int i = (n4 << 2) + tid;
    if (i < n_elems) {
        float dummy = 0.0f;
        float& vi = kHasV ? v[i] : dummy;
        StepOp::step(w[i], m[i], vi, g[i] * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
    }
}
// @section:end train_opt_vec4_helper

// @section:begin train_opt_adamw
__device__ __forceinline__ float opt_adamw_step(
    float& w, float& m, float& v, float g,
    float lr, float wd, float b1, float b2, float inv_bc1, float inv_bc2, float eps
) {
    m = fmaf(b1, m, (1.0f - b1) * g);
    v = fmaf(b2, v, (1.0f - b2) * g * g);
    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    w = w * fmaf(-lr, wd, 1.0f) - lr * __fdividef(m_hat, fast_sqrt_f32(fmaxf(v_hat, 0.0f)) + eps);
    return w;
}

struct OptAdamwStepOp {
    __device__ __forceinline__ static void step(
        float& w, float& m, float& v, float g,
        float lr, float wd, float b1, float b2, float inv_bc1, float inv_bc2, float eps
    ) {
        opt_adamw_step(w, m, v, g, lr, wd, b1, b2, inv_bc1, inv_bc2, eps);
    }
};

template <typename Policy>
__device__ __forceinline__ void train_adamw_fused_impl(
    // FP32_BOUNDARY(reason=training_state, proof=AdamW master weight buffer [N] in FP32; 4*N bytes)
    float* __restrict__ w,
    // FP32_BOUNDARY(reason=training_state, proof=AdamW 1st moment buffer [N] in FP32; 4*N bytes)
    float* __restrict__ m,
    // FP32_BOUNDARY(reason=training_state, proof=AdamW 2nd moment buffer [N] in FP32; 4*N bytes)
    float* __restrict__ v,
    const float* __restrict__ g,
    int n_elems,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float clip_scale
) {
    opt_fused_vec4_impl<Policy, OptAdamwStepOp, true>(w, m, v, g, n_elems, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, clip_scale);
}
// @section:end train_opt_adamw

// @section:begin train_opt_lion
struct OptLionStepOp {
    __device__ __forceinline__ static void step(
        float& w, float& m, float& /*v*/, float g,
        float lr, float wd, float b1, float b2, float /*inv_bc1*/, float /*inv_bc2*/, float /*eps*/
    ) {
        const float c = fmaf(b1, m, (1.0f - b1) * g);
        const float sgn = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
        w = fmaf(-lr, sgn, w * fmaf(-lr, wd, 1.0f));
        m = fmaf(b2, m, (1.0f - b2) * g);
    }
};

template <typename Policy>
__device__ __forceinline__ void train_lion_fused_impl(
    // FP32_BOUNDARY(reason=training_state, proof=Lion master weight buffer [N] in FP32; 4*N bytes)
    float* __restrict__ w,
    // FP32_BOUNDARY(reason=training_state, proof=Lion momentum buffer [N] in FP32; 4*N bytes)
    float* __restrict__ m,
    const float* __restrict__ g,
    int n_elems,
    float lr,
    float wd,
    float b1,
    float b2,
    float clip_scale
) {
    opt_fused_vec4_impl<Policy, OptLionStepOp, false>(w, m, nullptr, g, n_elems, lr, wd, b1, b2, 0.0f, 0.0f, 0.0f, clip_scale);
}
// @section:end train_opt_lion

// @section:begin train_opt_sr
// Deterministic SplitMix32 hash -> uniform [0, 1) float for optional stochastic rounding.
__device__ __forceinline__ float opt_sr_unit(uint32_t seed, uint32_t idx) {
    uint32_t x = seed ^ (idx * 0x9E3779B9u);
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return static_cast<float>(x >> 8u) * (1.0f / 16777216.0f);
}
// @section:end train_opt_sr

// @section:begin train_opt_adamw_8bit
// Block-32 Pure-INT 8-bit AdamW state (m_q signed int8 + UE8M7 scale, v_q unsigned uint8 + UE8M7 scale).
template <typename Policy>
__device__ __forceinline__ void train_adamw_8bit_ue8m7_impl(
    // FP32_BOUNDARY(reason=training_state, proof=AdamW-8bit master weight buffer [N] in FP32; 4*N bytes)
    float* __restrict__ w,
    int8_t* __restrict__ m_q,
    uint16_t* __restrict__ m_sc,
    uint8_t* __restrict__ v_q,
    uint16_t* __restrict__ v_sc,
    const float* __restrict__ g,
    int n_elems,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float clip_scale,
    uint32_t sr_seed
) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int blk = static_cast<int>(blockIdx.x) * (Policy::kThreads >> 5) + wid;
    const int idx = blk * 32 + lane;
    const bool valid = (idx < n_elems);
    const int n_blks = (n_elems + 31) >> 5;
    if (blk >= n_blks) {
        return;
    }

    const float ms_l0 = (lane == 0) ? ue8m7_to_f32(m_sc[blk]) : 0.0f;
    const float vs_l0 = (lane == 0) ? ue8m7_to_f32(v_sc[blk]) : 0.0f;
    const float ms_old = __shfl_sync(0xFFFFFFFFu, ms_l0, 0);
    const float vs_old = __shfl_sync(0xFFFFFFFFu, vs_l0, 0);
    float m_new = 0.0f;
    float v_new = 0.0f;
    if (valid) {
        const float gv = g[idx] * clip_scale;
        const float mo = static_cast<float>(m_q[idx]) * ms_old;
        const float vo = static_cast<float>(v_q[idx]) * vs_old;
        m_new = fmaf(b1, mo, (1.0f - b1) * gv);
        v_new = fmaxf(0.0f, fmaf(b2, vo, (1.0f - b2) * gv * gv));
        const float upd = lr * __fdividef(m_new * inv_bc1, fast_sqrt_f32(v_new * inv_bc2) + eps);
        w[idx] = w[idx] * fmaf(-lr, wd, 1.0f) - upd;
    }

    const float m_abs = warp_max_nonneg_f32(fabsf(m_new));
    const float v_max = warp_max_nonneg_f32(v_new);
    const uint16_t ms_bits = (m_abs > 0.0f) ? f32_to_ue8m7(__fdividef(m_abs, 127.0f)) : 0u;
    const uint16_t vs_bits = (v_max > 0.0f) ? f32_to_ue8m7(__fdividef(v_max, 255.0f)) : 0u;
    __syncwarp();
    if (lane == 0) {
        m_sc[blk] = ms_bits;
        v_sc[blk] = vs_bits;
    }
    if (valid) {
        const float ms = ue8m7_to_f32(ms_bits);
        const float vs = ue8m7_to_f32(vs_bits);
        const float mf = (ms > 0.0f) ? __fdividef(m_new, ms) : 0.0f;
        const float vf = (vs > 0.0f) ? __fdividef(v_new, vs) : 0.0f;
        const float u = (sr_seed != 0u) ? (opt_sr_unit(sr_seed, static_cast<uint32_t>(idx)) - 0.5f) : 0.0f;
        const float m_cl = fminf(fmaxf(mf + u, -127.0f), 127.0f);
        const float v_cl = fminf(fmaxf(vf + u, 0.0f), 255.0f);
        const int mq_i = __float_as_int(m_cl + 12582912.0f) - 0x4B400000;
        const int vq_i = __float_as_int(v_cl + 12582912.0f) - 0x4B400000;
        m_q[idx] = static_cast<int8_t>(min(127, max(-127, mq_i)));
        v_q[idx] = static_cast<uint8_t>(min(255, max(0, vq_i)));
    }
}
// @section:end train_opt_adamw_8bit

// @section:begin train_opt_grad_norm_clip
// Deterministic 2-step L2 grad-norm clipping (float4 coalesced, redux.sync max-abs check on sm_80+, 0 ATOM/RED).
struct GncPair {
    float sq;
    uint32_t mx_u;
};

template <int kWarps>
__device__ __forceinline__ GncPair gnc_cta_reduce_pair(float lsq, uint32_t lmx_u, int wid, int lane) {
    static_assert(kWarps <= 32, "gnc_cta_reduce_pair requires kWarps <= 32");
    __shared__ float s_sq[32];
    __shared__ float s_mx[32];
    const float wsq = warp_sum_f32(lsq);
    const float wmx = warp_max_nonneg_f32(__uint_as_float(lmx_u));
    if (lane == 0) {
        s_sq[wid] = wsq;
        s_mx[wid] = wmx;
    }
    __syncthreads();
    float csq = 0.0f;
    uint32_t cmx_u = 0u;
    if (wid == 0 && lane == 0) {
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            csq += s_sq[w];
            cmx_u = max(cmx_u, __float_as_uint(s_mx[w]) & 0x7FFFFFFFu);
        }
    }
    return GncPair{csq, cmx_u};
}

template <typename Policy>
__device__ __forceinline__ void train_grad_norm_clip_part_impl(
    const float* __restrict__ g,
    // FP32_BOUNDARY(reason=split_partial, proof=Deterministic Stage-1 per-CTA L2 squared-norm partial [n_parts]; 4*P bytes)
    float* __restrict__ part_sq,
    // FP32_BOUNDARY(reason=split_partial, proof=Deterministic Stage-1 per-CTA max-abs partial [n_parts] for Inf/NaN guard; 4*P bytes)
    float* __restrict__ part_max,
    int n_elems,
    int n_parts
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int part = static_cast<int>(blockIdx.x);
    if (part >= n_parts) {
        return;
    }
    const int n4 = n_elems >> 2;
    const int stride4 = n_parts * Policy::kThreads;
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float lsq = 0.0f;
    uint32_t lmx_u = 0u;
    for (int i = part * Policy::kThreads + tid; i < n4; i += stride4) {
        const float4 v = g4[i];
        lsq = fmaf(v.x, v.x, lsq);
        lsq = fmaf(v.y, v.y, lsq);
        lsq = fmaf(v.z, v.z, lsq);
        lsq = fmaf(v.w, v.w, lsq);
        lmx_u = max(lmx_u, __float_as_uint(v.x) & 0x7FFFFFFFu);
        lmx_u = max(lmx_u, __float_as_uint(v.y) & 0x7FFFFFFFu);
        lmx_u = max(lmx_u, __float_as_uint(v.z) & 0x7FFFFFFFu);
        lmx_u = max(lmx_u, __float_as_uint(v.w) & 0x7FFFFFFFu);
    }
    const int tail_idx = (n4 << 2) + part * Policy::kThreads + tid;
    if (tail_idx < n_elems) {
        const float tv = g[tail_idx];
        lsq = fmaf(tv, tv, lsq);
        lmx_u = max(lmx_u, __float_as_uint(tv) & 0x7FFFFFFFu);
    }
    const GncPair res = gnc_cta_reduce_pair<kWarps>(lsq, lmx_u, wid, lane);
    if (tid == 0) {
        part_sq[part] = res.sq;
        part_max[part] = __uint_as_float(res.mx_u);
    }
}

template <typename Policy>
__device__ __forceinline__ void train_grad_norm_clip_reduce_impl(
    const float* __restrict__ part_sq,
    const float* __restrict__ part_max,
    // FP32_BOUNDARY(reason=host_boundary, proof=Scalar final L2 gradient norm [1] consumed by optimizer/logger; 4 B)
    float* __restrict__ out_norm,
    // FP32_BOUNDARY(reason=host_boundary, proof=Scalar final clip scale [1] (0 on non-finite) consumed by optimizer; 4 B)
    float* __restrict__ out_clip_scale,
    int n_parts,
    float max_norm,
    float eps
) {
    constexpr int kWarps = Policy::kThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float lsq = 0.0f;
    uint32_t lmx_u = 0u;
    for (int p = tid; p < n_parts; p += Policy::kThreads) {
        lsq += part_sq[p];
        lmx_u = max(lmx_u, __float_as_uint(part_max[p]) & 0x7FFFFFFFu);
    }
    const GncPair res = gnc_cta_reduce_pair<kWarps>(lsq, lmx_u, wid, lane);
    if (tid == 0) {
        const float norm = fast_sqrt_f32(fmaxf(res.sq, 0.0f));
        const bool bad = (res.mx_u >= 0x7F800000u) || !(res.sq == res.sq) || (__float_as_uint(res.sq) >= 0x7F800000u) || !(norm == norm);
        out_norm[0] = bad ? __uint_as_float(0x7FC00000u) : norm;
        out_clip_scale[0] = bad ? 0.0f : ((max_norm > 0.0f && norm > max_norm) ? __fdividef(max_norm, norm + eps) : 1.0f);
    }
}
// @section:end train_opt_grad_norm_clip

// @section:begin train_opt_adamw_q7_24
// Pure-INT Q7.24 fixed-point AdamW (1 unit = 2^-24, range [-128, 127.9999999]) + alignas(64) TrainBatchCtl PCG batch-prep.
struct alignas(64) TrainBatchCtl {
    uint64_t rng_state;
    uint64_t rng_inc;
    uint32_t step_id;
    uint32_t n_samples;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t batch_offset;
    uint32_t flags;
    uint32_t reserved[6];
};
static_assert(sizeof(TrainBatchCtl) == 64u && alignof(TrainBatchCtl) == 64u, "TrainBatchCtl must be 64 B aligned");

__device__ __forceinline__ uint32_t opt_pcg32_next(uint64_t& state, uint64_t inc) {
    const uint64_t old = state;
    state = old * 6364136223846793005ULL + (inc | 1ULL);
    const uint32_t xsh = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
    const uint32_t rot = static_cast<uint32_t>(old >> 59u);
    return (xsh >> rot) | (xsh << ((0u - rot) & 31u));
}

__device__ __forceinline__ void opt_adamw_q7_24_elem(
    int32_t& w_q24, int32_t& m_q24, int32_t& v_q24, float g,
    float lr, float wd, float b1, float b2, float inv_bc1, float inv_bc2, float eps, uint32_t sr_seed, uint32_t idx
) {
    constexpr float kQ24Scale = 16777216.0f;
    constexpr float kQ24Inv = 5.9604644775390625e-8f;
    constexpr float kQ24Max = 2147483520.0f;
    float w = static_cast<float>(w_q24) * kQ24Inv;
    float m = static_cast<float>(m_q24) * kQ24Inv;
    float v = fmaxf(0.0f, static_cast<float>(v_q24) * kQ24Inv);
    m = fmaf(b1, m, (1.0f - b1) * g);
    v = fmaxf(0.0f, fmaf(b2, v, (1.0f - b2) * g * g));
    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    w = w * fmaf(-lr, wd, 1.0f) - lr * __fdividef(m_hat, fast_sqrt_f32(fmaxf(v_hat, 0.0f)) + eps);
    const float u = (sr_seed != 0u) ? (opt_sr_unit(sr_seed, idx) - 0.5f) : 0.0f;
    w_q24 = __float2int_rn(fminf(fmaxf(fmaf(w, kQ24Scale, u), -kQ24Max), kQ24Max));
    m_q24 = __float2int_rn(fminf(fmaxf(fmaf(m, kQ24Scale, u), -kQ24Max), kQ24Max));
    v_q24 = __float2int_rn(fminf(fmaxf(fmaf(v, kQ24Scale, 0.0f), 0.0f), kQ24Max));
}

template <typename Policy>
__device__ __forceinline__ void train_adamw_q7_24_impl(
    int32_t* __restrict__ w_q24,
    int32_t* __restrict__ m_q24,
    int32_t* __restrict__ v_q24,
    const float* __restrict__ g,
    int n_elems,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float eps,
    float clip_scale,
    uint32_t sr_seed
) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x) * Policy::kThreads + static_cast<int>(threadIdx.x);
    const bool aligned16 = ((((reinterpret_cast<uintptr_t>(w_q24) | reinterpret_cast<uintptr_t>(m_q24) |
        reinterpret_cast<uintptr_t>(v_q24) | reinterpret_cast<uintptr_t>(g)) & 15u) == 0u));
    if (aligned16) {
        if (tid < n4) {
            const int base = tid << 2;
            int4 wv = reinterpret_cast<const int4*>(w_q24)[tid];
            int4 mv = reinterpret_cast<const int4*>(m_q24)[tid];
            int4 vv = reinterpret_cast<const int4*>(v_q24)[tid];
            const float4 gv = reinterpret_cast<const float4*>(g)[tid];
            opt_adamw_q7_24_elem(wv.x, mv.x, vv.x, gv.x * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(base));
            opt_adamw_q7_24_elem(wv.y, mv.y, vv.y, gv.y * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(base + 1));
            opt_adamw_q7_24_elem(wv.z, mv.z, vv.z, gv.z * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(base + 2));
            opt_adamw_q7_24_elem(wv.w, mv.w, vv.w, gv.w * clip_scale, lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(base + 3));
            reinterpret_cast<int4*>(w_q24)[tid] = wv;
            reinterpret_cast<int4*>(m_q24)[tid] = mv;
            reinterpret_cast<int4*>(v_q24)[tid] = vv;
        }
        const int tail_idx = (n4 << 2) + tid;
        if (tail_idx < n_elems) {
            opt_adamw_q7_24_elem(
                w_q24[tail_idx], m_q24[tail_idx], v_q24[tail_idx], g[tail_idx] * clip_scale,
                lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(tail_idx)
            );
        }
        return;
    }
    const int stride = static_cast<int>(gridDim.x) * Policy::kThreads;
    for (int i = tid; i < n_elems; i += stride) {
        opt_adamw_q7_24_elem(
            w_q24[i], m_q24[i], v_q24[i], g[i] * clip_scale,
            lr, wd, b1, b2, inv_bc1, inv_bc2, eps, sr_seed, static_cast<uint32_t>(i)
        );
    }
}

// GPU-side batch preparation driven by `alignas(64) TrainBatchCtl` with PCG-32 RNG (0 host sync, 0 atomics).
template <typename Policy>
__device__ __forceinline__ void train_batch_prep_pcg_impl(
    TrainBatchCtl* __restrict__ ctl,
    const int32_t* __restrict__ corpus_tokens,
    int32_t* __restrict__ out_input_ids,
    int32_t* __restrict__ out_targets,
    uint32_t* __restrict__ out_sample_ids
) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b_sz = ctl->batch_size;
    const uint32_t s_len = ctl->seq_len;
    const uint32_t n_samp = ctl->n_samples;
    // Single-CTA execution avoids inter-block RAW/WAR races while advancing `ctl` in-place (0 atomics, 0 host sync).
    if (blockIdx.x != 0u || n_samp == 0u || s_len == 0u) {
        return;
    }
    const uint64_t base_state = ctl->rng_state;
    const uint64_t base_inc = ctl->rng_inc;
    const uint32_t step_id = ctl->step_id;
    for (uint32_t b_idx = 0u; b_idx < b_sz; ++b_idx) {
        uint64_t st = base_state ^ (static_cast<uint64_t>(b_idx + 1u) * 0x9E3779B97F4A7C15ULL);
        const uint64_t inc = base_inc ^ (static_cast<uint64_t>(step_id) << 1u);
        const uint32_t r0 = opt_pcg32_next(st, inc);
        const uint32_t sample_id = static_cast<uint32_t>((static_cast<uint64_t>(r0) * static_cast<uint64_t>(n_samp)) >> 32u);
        if (tid == 0u && out_sample_ids != nullptr) {
            out_sample_ids[b_idx] = sample_id;
        }
        const size_t src_base = static_cast<size_t>(sample_id) * static_cast<size_t>(s_len + 1u);
        const size_t dst_base = static_cast<size_t>(b_idx) * static_cast<size_t>(s_len);
        for (uint32_t t = tid; t < s_len; t += static_cast<uint32_t>(Policy::kThreads)) {
            out_input_ids[dst_base + t] = corpus_tokens[src_base + t];
            out_targets[dst_base + t] = corpus_tokens[src_base + t + 1u];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint64_t nxt = base_state;
        (void)opt_pcg32_next(nxt, base_inc);
        ctl->rng_state = nxt;
        ctl->step_id = step_id + 1u;
        ctl->batch_offset = (ctl->batch_offset + b_sz) % n_samp;
    }
}
// @section:end train_opt_adamw_q7_24

}  // namespace gpu_triage_cg
