#pragma once
// Algebraic lattice and binary matrix factorization GPU encoders:
//   1) E8 Conway-Sloane Voronoi NestQuant (q=4 2b / q=8 3b, 0 SMEM LUT)
//   2) Leech Lambda_24 via extended Golay code G24 = [I12 | P12] (q=4 2.0 bpw, 0 SMEM LUT)
//   3) ADMM-BMF alternating binary matrix factorization (uint32_t bitplanes)
//
// Guarantees:
//   - 0 SMEM LUT for E8 and Leech24, 0 B stack, <= 64 REG, 0 spills
//   - Zero __restrict__ on __shared__ parameters, zero early break/return before __syncthreads()
//   - Exact round-trip pack/unpack indices and lattice membership invariants

#include <cstdint>
#include <math.h>

namespace gpu_triage_cg {

// @section:begin lattice_e8_conway_sloane
__device__ __forceinline__ float e8_warp_sum8(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int e8_warp_sum8_i(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Compute nearest D8 point for an 8-lane sub-warp (lane8 = threadIdx.x & 7).
__device__ __forceinline__ float d8_nearest_subwarp(float x, int lane8) {
    const float r = rintf(x);
    const int s = e8_warp_sum8_i(static_cast<int>(r));
    const float diff = fabsf(x - r);
    // Find sub-warp lane with maximum |x - r| (deterministic tie-break: smallest lane8).
    float best_d = diff;
    int best_i = lane8;
    #pragma unroll
    for (int step = 4; step >= 1; step >>= 1) {
        const float pd = __shfl_xor_sync(0xFFFFFFFFu, best_d, step);
        const int pi = __shfl_xor_sync(0xFFFFFFFFu, best_i, step);
        const bool take = (pd > best_d) || (pd == best_d && pi < best_i);
        best_d = take ? pd : best_d;
        best_i = take ? pi : best_i;
    }
    const bool flip = ((s & 1) != 0) && (lane8 == best_i);
    const float step_sgn = (x >= r) ? 1.0f : -1.0f;
    return flip ? (r + step_sgn) : r;
}

// Conway-Sloane E8 = D8 union (D8 + 1/2) nearest lattice point on an 8-lane sub-warp.
__device__ __forceinline__ float e8_nearest_subwarp(float x, int lane8) {
    const float g0 = d8_nearest_subwarp(x, lane8);
    const float g1 = d8_nearest_subwarp(x - 0.5f, lane8) + 0.5f;
    const float e0 = x - g0;
    const float e1 = x - g1;
    const float d0 = e8_warp_sum8(e0 * e0);
    const float d1 = e8_warp_sum8(e1 * e1);
    return (d1 < d0) ? g1 : g0;
}

// Exact integer forward map u = 2*z -> k = (u * B_E8^-1) mod q (q in {4, 8}), 0 SMEM / 0 stack.
__device__ __forceinline__ int e8_subwarp_fwd_k(float z, int lane8, int q) {
    const int my_u = __float2int_rn(2.0f * z);
    // Exact inverse formula from kE8Bi2:
    //   2*c[0] = sum_{j=0..6} z[j] - 7*z[7]
    //   2*c[m] = 2*sum_{j=m..6} z[j] - 2*(7-m)*z[7]  (1 <= m <= 6)
    //   2*c[7] = 4*z[7]
    // In doubled integers u = 2*z: 4*c[m] = dot(u, col_m).
    const int u7 = __shfl_sync(0xFFFFFFFFu, my_u, (threadIdx.x & 24) | 7);
    int suf = 0;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int uj = __shfl_sync(0xFFFFFFFFu, my_u, (threadIdx.x & 24) | j);
        if (j >= lane8) suf += uj;
    }
    int dot4 = 0;
    if (lane8 == 0) {
        dot4 = suf - 7 * u7;
    } else if (lane8 < 7) {
        dot4 = 2 * suf - 2 * (7 - lane8) * u7;
    } else {
        dot4 = 4 * u7;
    }
    const int c = dot4 >> 2;
    return c & (q - 1);
}

// Exact integer inverse map k -> bk = k * B_E8, then Voronoi reduce bk - q * e8_nearest(bk / q).
__device__ __forceinline__ float e8_subwarp_decode_k(int my_k, int lane8, int q, float inv_q) {
    const int base = threadIdx.x & 24;
    const int k0 = __shfl_sync(0xFFFFFFFFu, my_k, base + 0);
    const int k7 = __shfl_sync(0xFFFFFFFFu, my_k, base + 7);
    const int km = my_k;
    const int kp = __shfl_sync(0xFFFFFFFFu, my_k, base + ((lane8 + 1) & 7));
    float bk = 0.5f * static_cast<float>(k7);
    if (lane8 == 0) {
        bk += static_cast<float>(2 * k0 - kp);
    } else if (lane8 < 6) {
        bk += static_cast<float>(km - kp);
    } else if (lane8 == 6) {
        bk += static_cast<float>(km);
    }
    const float g = e8_nearest_subwarp(bk * inv_q, lane8);
    return bk - static_cast<float>(q) * g;
}

__device__ __forceinline__ bool e8_subwarp_roundtrip_ok(float z, int lane8, int q, float inv_q) {
    const int k = e8_subwarp_fwd_k(z, lane8, q);
    const float zr = e8_subwarp_decode_k(k, lane8, q, inv_q);
    // Restrict check strictly to our 8-lane sub-warp via ballot mask.
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, fabsf(zr - z) > 1e-4f);
    const uint32_t sub = (mask >> (threadIdx.x & 24)) & 0xFFu;
    return sub == 0u;
}

// Find lane8 with extremum of val (take_max=true -> argmax, false -> argmin), smallest lane8 ties.
__device__ __forceinline__ int e8_subwarp_argext(float val, int lane8, bool take_max) {
    float best_v = val;
    int best_i = lane8;
    #pragma unroll
    for (int step = 4; step >= 1; step >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, step);
        const int pi = __shfl_xor_sync(0xFFFFFFFFu, best_i, step);
        const bool better = take_max ? (pv > best_v) : (pv < best_v);
        const bool take = better || (pv == best_v && pi < best_i);
        best_v = take ? pv : best_v;
        best_i = take ? pi : best_i;
    }
    return best_i;
}

__device__ __forceinline__ void e8_eval_candidate_if_valid(
    float y,
    float cand,
    int lane8,
    int q,
    float inv_q,
    float& best_d,
    float& best_z
) {
    // Keep all 32 lanes executing warp shuffles unconditionally (avoid ITS deadlock).
    const bool ok = e8_subwarp_roundtrip_ok(cand, lane8, q, inv_q);
    const float dc = y - cand;
    const float dist = e8_warp_sum8(dc * dc);
    if (ok && dist < best_d) {
        best_d = dist;
        best_z = cand;
    }
}

// 1-step D8/spinor pull-in helper when radial bisect leaves small residual at q=4.
__device__ __forceinline__ float e8_try_pullin_2b(
    float y,
    float z_raw,
    float z_bis,
    int lane8,
    int q,
    float inv_q
) {
    float best_z = z_bis;
    const float db = y - z_bis;
    float best_d = e8_warp_sum8(db * db);
    const int base = threadIdx.x & 24;

    // Candidate 0: subtract a parity-valid half-integer spinor (+/-0.5)^8 aligned with z_raw.
    float sp = (z_raw >= 0.0f) ? 0.5f : -0.5f;
    const int neg_cnt = e8_warp_sum8_i((sp < 0.0f) ? 1 : 0);
    const int min_i = e8_subwarp_argext(fabsf(z_raw), lane8, false);
    if ((neg_cnt & 1) != 0 && lane8 == min_i) sp = -sp;
    e8_eval_candidate_if_valid(y, z_raw - sp, lane8, q, inv_q, best_d, best_z);

    // Find top-3 lanes by |z_raw| for D8 minimal-root pull-ins (e_a + e_b).
    int top_idx[3] = {0, 1, 2};
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const bool used = ((t > 0) && (lane8 == top_idx[0])) || ((t > 1) && (lane8 == top_idx[1]));
        const float va = used ? -1.0f : fabsf(z_raw);
        top_idx[t] = e8_subwarp_argext(va, lane8, true);
    }
    const int i0 = __shfl_sync(0xFFFFFFFFu, top_idx[0], base);
    const int i1 = __shfl_sync(0xFFFFFFFFu, top_idx[1], base);
    const int i2 = __shfl_sync(0xFFFFFFFFu, top_idx[2], base);
    const int pairs[3][2] = {{i0, i1}, {i0, i2}, {i1, i2}};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int a = pairs[p][0];
        const int b = pairs[p][1];
        const float step_v = (lane8 == a || lane8 == b) ? ((z_raw >= 0.0f) ? 1.0f : -1.0f) : 0.0f;
        e8_eval_candidate_if_valid(y, z_raw - step_v, lane8, q, inv_q, best_d, best_z);
    }
    return best_z;
}

template <int kThreads>
__device__ __forceinline__ void encode_e8_conway_sloane_impl(
    const float* __restrict__ w_in,
    uint32_t* __restrict__ packed_out,
    float* __restrict__ decoded_out,
    int num_blocks,
    int bits,
    float scale,
    float inv_scale
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = static_cast<int>(blockIdx.x) * (kThreads >> 3) + (tid >> 3);
    const int lane8 = tid & 7;
    const int q = (bits == 3) ? 8 : 4;
    const float inv_q = (bits == 3) ? 0.125f : 0.25f;
    // Uniform warp guard: keep all active lanes running shuffle ops safely.
    const int warp_base_sub = (static_cast<int>(blockIdx.x) * kThreads + (tid & ~31)) >> 3;
    if (warp_base_sub >= num_blocks) return;

    const bool valid = (sub_id < num_blocks);
    const float x = valid ? w_in[static_cast<size_t>(sub_id) * 8u + static_cast<size_t>(lane8)] : 0.0f;
    const float y = x * inv_scale;
    const float z_raw = e8_nearest_subwarp(y, lane8);
    const bool my_bad = !e8_subwarp_roundtrip_ok(z_raw, lane8, q, inv_q);
    float z = z_raw;

    // Warp-uniform guard: all 32 lanes must enter bisect/pull-in together for 0xFFFFFFFFu shuffles.
    if (__any_sync(0xFFFFFFFFu, my_bad)) {
        float lo = 0.05f;
        float hi = 1.0f;
        float bz = 0.0f;
        #pragma unroll 1
        for (int it = 0; it < 10; ++it) {
            const float mid = 0.5f * (lo + hi);
            const float zm = e8_nearest_subwarp(y * mid, lane8);
            const bool ok = e8_subwarp_roundtrip_ok(zm, lane8, q, inv_q);
            lo = ok ? mid : lo;
            hi = ok ? hi : mid;
            bz = ok ? zm : bz;
        }
        const float z_pulled = (bits == 2) ? e8_try_pullin_2b(y, z_raw, bz, lane8, q, inv_q) : bz;
        z = my_bad ? z_pulled : z_raw;
    }

    const int my_k = e8_subwarp_fwd_k(z, lane8, q);
    const int shifted = my_k << (lane8 * bits);
    const int packed_sub = e8_warp_sum8_i(shifted);
    if (valid && lane8 == 0) {
        packed_out[sub_id] = static_cast<uint32_t>(packed_sub);
    }
    if (decoded_out != nullptr) {
        const float z_dec = e8_subwarp_decode_k(my_k, lane8, q, inv_q);
        if (valid) {
            decoded_out[static_cast<size_t>(sub_id) * 8u + static_cast<size_t>(lane8)] = z_dec * scale;
        }
    }
}

template <int kThreads>
__global__ void k_quant_encode_e8(
    const float* __restrict__ w_in,
    uint32_t* __restrict__ packed_out,
    float* __restrict__ decoded_out,
    int num_blocks,
    int bits,
    float scale,
    float inv_scale
) {
    encode_e8_conway_sloane_impl<kThreads>(w_in, packed_out, decoded_out, num_blocks, bits, scale, inv_scale);
}
// @section:end lattice_e8_conway_sloane

// @section:begin lattice_leech24_g24
__device__ __forceinline__ uint32_t leech24_p12_row(int i) {
    switch (i) {
        case 0: return 0x7FFu;
        case 1: return 0xEE2u;
        case 2: return 0xDC5u;
        case 3: return 0xB8Bu;
        case 4: return 0xF16u;
        case 5: return 0xE2Du;
        case 6: return 0xC5Bu;
        case 7: return 0x8B7u;
        case 8: return 0x96Eu;
        case 9: return 0xADCu;
        case 10: return 0xDB8u;
        default: return 0xB71u;
    }
}

__device__ __forceinline__ uint32_t leech24_g24_row(int i) {
    return (1u << (23 - i)) | leech24_p12_row(i);
}

__device__ __forceinline__ uint32_t leech24_golay_encode(int msg12) {
    uint32_t c = 0u;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        if ((msg12 >> (11 - i)) & 1) {
            c ^= leech24_g24_row(i);
        }
    }
    return c;
}

__device__ __forceinline__ int leech24_warp_sum_i(int v) {
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, step);
    }
    return v;
}

// Warp-cooperative exact Conway-Sloane nearest point in Lambda_24 (0 SMEM LUT, 0 B stack).
// Active lanes 0..23 hold coordinates 0..23 of y on entry and return integer u_i on exit.
__device__ __forceinline__ int leech24_nearest_warp(float my_y, int lane) {
    const bool act = (lane < 24);
    float best_d = 1e30f;
    int best_u = 0;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float pf = static_cast<float>(p);
        const float v0 = rintf((my_y - pf) * 0.25f) * 4.0f + pf;
        const float v1 = rintf((my_y - pf - 2.0f) * 0.25f) * 4.0f + pf + 2.0f;
        const float e0 = my_y - v0;
        const float e1 = my_y - v1;
        const float d0 = act ? (e0 * e0) : 0.0f;
        const float d1 = act ? (e1 * e1) : 0.0f;
        const float my_delta = act ? (d1 - d0) : 0.0f;
        const int my_u0 = act ? __float2int_rn(v0) : 0;
        const int my_u1 = act ? __float2int_rn(v1) : 0;
        const int my_du = act ? (my_u1 - my_u0) : 0;
        const int my_s0 = (my_y >= v0) ? 4 : -4;
        const int my_s1 = (my_y >= v1) ? 4 : -4;
        const float e0s = my_y - (v0 + static_cast<float>(my_s0));
        const float e1s = my_y - (v1 + static_cast<float>(my_s1));
        const float my_fc0 = act ? (e0s * e0s - d0) : 1e30f;
        const float my_fc1 = act ? (e1s * e1s - d1) : 1e30f;

        float base_d = d0;
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            base_d += __shfl_xor_sync(0xFFFFFFFFu, base_d, step);
        }
        const int base_s = leech24_warp_sum_i(my_u0);

        float my_best_d = 1e30f;
        int my_best_c = 0;

        for (int m_base = 0; m_base < 4096; m_base += 32) {
            const uint32_t c = leech24_golay_encode(m_base + lane);
            float tot_d = base_d;
            int tot_s = base_s;
            float min_fc = 1e30f;
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                const float dj = __shfl_sync(0xFFFFFFFFu, my_delta, j);
                const int uj = __shfl_sync(0xFFFFFFFFu, my_du, j);
                const float f0j = __shfl_sync(0xFFFFFFFFu, my_fc0, j);
                const float f1j = __shfl_sync(0xFFFFFFFFu, my_fc1, j);
                const bool bit = ((c >> (23 - j)) & 1u) != 0u;
                tot_d += bit ? dj : 0.0f;
                tot_s += bit ? uj : 0;
                const float fcj = bit ? f1j : f0j;
                min_fc = (fcj < min_fc) ? fcj : min_fc;
            }
            if ((tot_s & 7) != (p << 2)) {
                tot_d += min_fc;
            }
            if (tot_d < my_best_d) {
                my_best_d = tot_d;
                my_best_c = static_cast<int>(c);
            }
        }

        // Reduce best (dist, codeword) across the 32 lanes of the warp.
        float wd = my_best_d;
        int wc = my_best_c;
        #pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            const float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, step);
            const int pc = __shfl_xor_sync(0xFFFFFFFFu, wc, step);
            const bool take = (pd < wd) || (pd == wd && static_cast<uint32_t>(pc) < static_cast<uint32_t>(wc));
            wd = take ? pd : wd;
            wc = take ? pc : wc;
        }
        if (wd < best_d) {
            best_d = wd;
            const bool bit = act && (((static_cast<uint32_t>(wc) >> (23 - lane)) & 1u) != 0u);
            int u = act ? (bit ? my_u1 : my_u0) : 0;
            const int su = leech24_warp_sum_i(u);
            if ((su & 7) != (p << 2)) {
                float mf = act ? (bit ? my_fc1 : my_fc0) : 1e30f;
                int mi = lane;
                #pragma unroll
                for (int step = 16; step >= 1; step >>= 1) {
                    const float pf_v = __shfl_xor_sync(0xFFFFFFFFu, mf, step);
                    const int pi_v = __shfl_xor_sync(0xFFFFFFFFu, mi, step);
                    const bool take = (pf_v < mf) || (pf_v == mf && pi_v < mi);
                    mf = take ? pf_v : mf;
                    mi = take ? pi_v : mi;
                }
                if (act && lane == mi) {
                    u += bit ? my_s1 : my_s0;
                }
            }
            best_u = u;
        }
    }
    return best_u;
}

// Warp-register exact forward map u -> 48-bit index (upper-triangular HNF basis H, 0 B stack).
__device__ __forceinline__ uint64_t leech24_fwd_pack48_warp(int my_u, int lane) {
    int my_w = my_u;
    const int k0 = __shfl_sync(0xFFFFFFFFu, my_w, 0);
    int my_k = (lane == 0) ? k0 : 0;
    my_w -= (lane == 23) ? (5 * k0) : k0;
    #pragma unroll
    for (int i = 1; i < 12; ++i) {
        const int wi = __shfl_sync(0xFFFFFFFFu, my_w, i);
        const int ki = wi >> 1;
        if (lane == i) {
            my_k = ki;
            my_w -= 2 * ki;
        }
        if (lane >= 12 && lane < 24 && (((leech24_p12_row(i) >> (23 - lane)) & 1u) != 0u)) {
            my_w -= 2 * ki;
        }
    }
    int w23_sub = 0;
    #pragma unroll
    for (int i = 12; i < 23; ++i) {
        const int wi = __shfl_sync(0xFFFFFFFFu, my_w, i);
        const int ki = wi >> 2;
        if (lane == i) {
            my_k = ki;
            my_w -= 4 * ki;
        }
        w23_sub += 4 * ki;
    }
    if (lane == 23) {
        my_k = (my_w - w23_sub) >> 3;
    }
    const int k2 = my_k & 3;
    const uint64_t my_bits = (lane < 24) ? (static_cast<uint64_t>(k2) << (2 * lane)) : 0ull;
    uint32_t lo = static_cast<uint32_t>(my_bits & 0xFFFFFFFFull);
    uint32_t hi = static_cast<uint32_t>(my_bits >> 32);
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        lo |= __shfl_xor_sync(0xFFFFFFFFu, lo, step);
        hi |= __shfl_xor_sync(0xFFFFFFFFu, hi, step);
    }
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// Warp-register exact inverse map 48-bit index -> decoded u_hat in Lambda_24.
__device__ __forceinline__ int leech24_decode_warp(uint64_t code, int lane) {
    const int my_k = (lane < 24) ? static_cast<int>((code >> (2 * lane)) & 3ull) : 0;
    const int k0 = __shfl_sync(0xFFFFFFFFu, my_k, 0);
    int my_bk = (lane == 23) ? (5 * k0) : ((lane < 23) ? k0 : 0);
    #pragma unroll
    for (int i = 1; i < 12; ++i) {
        const int ki = __shfl_sync(0xFFFFFFFFu, my_k, i);
        if (lane == i) {
            my_bk += 2 * ki;
        }
        if (lane >= 12 && lane < 24 && (((leech24_p12_row(i) >> (23 - lane)) & 1u) != 0u)) {
            my_bk += 2 * ki;
        }
    }
    int w23_add = 0;
    #pragma unroll
    for (int i = 12; i < 23; ++i) {
        const int ki = __shfl_sync(0xFFFFFFFFu, my_k, i);
        if (lane == i) {
            my_bk += 4 * ki;
        }
        w23_add += 4 * ki;
    }
    if (lane == 23) {
        my_bk += w23_add + 8 * my_k;
    }
    const int g = leech24_nearest_warp(static_cast<float>(my_bk) * 0.25f, lane);
    return my_bk - 4 * g;
}

__device__ __forceinline__ bool leech24_roundtrip_ok(int my_u, int lane) {
    const int q = leech24_nearest_warp(static_cast<float>(my_u) * 0.25f, lane);
    if (__any_sync(0xFFFFFFFFu, (lane < 24) && (q != 0))) {
        return false;
    }
    const uint64_t code = leech24_fwd_pack48_warp(my_u, lane);
    const int u_rec = leech24_decode_warp(code, lane);
    return __all_sync(0xFFFFFFFFu, (lane >= 24) || (u_rec == my_u));
}

template <int kThreads>
__device__ __forceinline__ void encode_leech24_g24_impl(
    const float* __restrict__ w_in,
    uint64_t* __restrict__ packed48_out,
    float* __restrict__ decoded_out,
    int num_blocks,
    float scale,
    float inv_scale
) {
    constexpr int kWarps = kThreads >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = static_cast<int>(blockIdx.x) * kWarps + (tid >> 5);
    if (warp_id >= num_blocks) return;

    const float x = (lane < 24) ? w_in[static_cast<size_t>(warp_id) * 24u + static_cast<size_t>(lane)] : 0.0f;
    const float y = x * inv_scale;
    int u = leech24_nearest_warp(y, lane);

    if (!leech24_roundtrip_ok(u, lane)) {
        float lo = 0.05f;
        float hi = 1.0f;
        int bu = 0;
        for (int it = 0; it < 8; ++it) {
            const float mid = 0.5f * (lo + hi);
            const int um = leech24_nearest_warp(y * mid, lane);
            const bool ok = leech24_roundtrip_ok(um, lane);
            lo = ok ? mid : lo;
            hi = ok ? hi : mid;
            bu = ok ? um : bu;
        }
        u = bu;
    }

    const uint64_t code = leech24_fwd_pack48_warp(u, lane);
    if (lane == 0) {
        packed48_out[warp_id] = code;
    }
    if (decoded_out != nullptr && lane < 24) {
        decoded_out[static_cast<size_t>(warp_id) * 24u + static_cast<size_t>(lane)] =
            static_cast<float>(u) * scale;
    }
}

template <int kThreads>
__global__ void k_quant_encode_leech24(
    const float* __restrict__ w_in,
    uint64_t* __restrict__ packed48_out,
    float* __restrict__ decoded_out,
    int num_blocks,
    float scale,
    float inv_scale
) {
    encode_leech24_g24_impl<kThreads>(w_in, packed48_out, decoded_out, num_blocks, scale, inv_scale);
}
// @section:end lattice_leech24_g24

// @section:begin admm_bmf
__device__ __forceinline__ float bmf_block_sum(float v, float* s_red, int tid, int kThreads) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, step);
    }
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    const int n_warps = kThreads >> 5;
    float out = (tid < n_warps) ? s_red[tid] : 0.0f;
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        out += __shfl_xor_sync(0xFFFFFFFFu, out, step);
    }
    if (tid == 0) s_red[0] = out;
    __syncthreads();
    const float total = s_red[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float bmf_sqrt_approx(float x) {
    if (x <= 0.0f) return 0.0f;
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float bmf_rcp_nr(float x) {
    if (fabsf(x) <= 1e-12f) return 1.0f;
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
}

// Single-thread Gauss-Jordan solve for r x r symmetric positive-definite system in SMEM.
__device__ __forceinline__ void bmf_invert_small_sym(float* s_a, float* s_inv, int r) {
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            s_inv[i * r + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int p = 0; p < r; ++p) {
        const float inv_d = bmf_rcp_nr(s_a[p * r + p]);
        for (int j = 0; j < r; ++j) {
            s_a[p * r + j] *= inv_d;
            s_inv[p * r + j] *= inv_d;
        }
        for (int i = 0; i < r; ++i) {
            if (i == p) continue;
            const float f = s_a[i * r + p];
            for (int j = 0; j < r; ++j) {
                s_a[i * r + j] -= f * s_a[p * r + j];
                s_inv[i * r + j] -= f * s_inv[p * r + j];
            }
        }
    }
}

template <int kThreads>
__device__ __forceinline__ float bmf_eval_uv(
    const float* __restrict__ w_tile,
    const float* __restrict__ u_tile,
    const float* __restrict__ v_tile,
    float* s_red,
    float* s_alpha,
    int rows,
    int k_cols,
    int rank,
    int tid,
    bool compute_alpha,
    float alpha_in
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int n = 0; n < rows; ++n) {
        const float* w_row = w_tile + static_cast<size_t>(n) * static_cast<size_t>(k_cols);
        for (int k = tid; k < k_cols; k += kThreads) {
            float uv = 0.0f;
            for (int t = 0; t < rank; ++t) {
                uv += u_tile[n * rank + t] * v_tile[t * k_cols + k];
            }
            if (compute_alpha) {
                acc0 += w_row[k] * uv;
                acc1 += uv * uv;
            } else {
                const float diff = w_row[k] - alpha_in * uv;
                acc0 += diff * diff;
            }
        }
    }
    const float r0 = bmf_block_sum(acc0, s_red, tid, kThreads);
    if (!compute_alpha) return r0;
    const float r1 = bmf_block_sum(acc1, s_red, tid, kThreads);
    if (tid == 0) {
        *s_alpha = (r1 > 1e-12f) ? __fdividef(r0, r1) : 1.0f;
    }
    __syncthreads();
    return *s_alpha;
}

__device__ __forceinline__ uint32_t bmf_pack_u32_warp(const float* __restrict__ src, int base_i, int total, int lane) {
    const int i = base_i + lane;
    const bool pos = (i < total) && (src[i] >= 0.0f);
    return __ballot_sync(0xFFFFFFFFu, pos);
}

template <int kThreads>
__device__ __forceinline__ void bmf_fill_gram(
    const float* __restrict__ mat,
    float* s_a,
    float* s_inv,
    int outer_dim,
    int inner_dim,
    int rank,
    bool row_major,
    float alpha2,
    float rho,
    float* s_red,
    int tid
) {
    for (int i = 0; i < rank; ++i) {
        for (int j = 0; j < rank; ++j) {
            float g_acc = 0.0f;
            if (row_major) {
                for (int k = tid; k < inner_dim; k += kThreads) {
                    g_acc += mat[i * inner_dim + k] * mat[j * inner_dim + k];
                }
            } else {
                if (tid == 0) {
                    for (int n = 0; n < outer_dim; ++n) {
                        g_acc += mat[n * rank + i] * mat[n * rank + j];
                    }
                }
            }
            const float g = row_major ? bmf_block_sum(g_acc, s_red, tid, kThreads) : g_acc;
            if (tid == 0) {
                s_a[i * rank + j] = alpha2 * g + ((i == j) ? rho : 0.0f);
            }
        }
    }
    __syncthreads();
    if (tid == 0) bmf_invert_small_sym(s_a, s_inv, rank);
    __syncthreads();
}

// ADMM alternating binary matrix factorization per tile [tile_rows, k_cols]:
//   W ~= alpha * (U_r @ V_r), U_r in {-1,+1}^{N x r}, V_r in {-1,+1}^{r x K}.
// Binary signs are initialized by caller in u_init/v_init (float +/-1) and written packed into
// uint32_t bitplanes (bit=1 -> +1, bit=0 -> -1). One CTA solves one tile; 1-slab == multi-slab.
template <int kThreads>
__device__ __forceinline__ void encode_admm_bmf_impl(
    const float* __restrict__ w_slab,
    float* __restrict__ u_work,
    float* __restrict__ v_work,
    float* __restrict__ lu_work,
    float* __restrict__ lv_work,
    uint32_t* __restrict__ u_bits_out,
    uint32_t* __restrict__ v_bits_out,
    float* __restrict__ alpha_out,
    float* __restrict__ res_hist_out,
    int row_offset,
    int slab_rows,
    int tile_rows,
    int k_cols,
    int rank,
    int n_iters,
    float rho
) {
    constexpr int kMaxR = 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int local_tile = static_cast<int>(blockIdx.x);
    const int n_tiles_slab = (slab_rows + tile_rows - 1) / tile_rows;
    if (local_tile >= n_tiles_slab || rank <= 0 || rank > kMaxR) return;

    const int r0 = local_tile * tile_rows;
    const int rows = ((r0 + tile_rows) <= slab_rows) ? tile_rows : (slab_rows - r0);
    const size_t w_base = static_cast<size_t>(r0) * static_cast<size_t>(k_cols);
    const int k_words = (k_cols + 31) >> 5;
    const int u_words_per_tile = (tile_rows * rank + 31) >> 5;

    __shared__ float s_red[32];
    __shared__ float s_a[kMaxR * kMaxR];
    __shared__ float s_inv[kMaxR * kMaxR];
    __shared__ float s_rhs[kMaxR];
    __shared__ float s_alpha;

    if (tid < 32) s_red[tid] = 0.0f;
    if (tid < kMaxR * kMaxR) {
        s_a[tid] = 0.0f;
        s_inv[tid] = 0.0f;
    }
    if (tid < kMaxR) s_rhs[tid] = 0.0f;
    if (tid == 0) s_alpha = 0.0f;
    __syncthreads();

    const float* w_tile = w_slab + w_base;
    float* u_tile = u_work + static_cast<size_t>(r0) * static_cast<size_t>(rank);
    float* lu_tile = lu_work + static_cast<size_t>(r0) * static_cast<size_t>(rank);
    float* v_tile = v_work + static_cast<size_t>(local_tile) * static_cast<size_t>(rank) * static_cast<size_t>(k_cols);
    float* lv_tile = lv_work + static_cast<size_t>(local_tile) * static_cast<size_t>(rank) * static_cast<size_t>(k_cols);

    // Precompute ||W||_F for relative residual reporting (coalesced outer n, inner k).
    float w_norm2_acc = 0.0f;
    for (int n = 0; n < rows; ++n) {
        const float* w_row = w_tile + static_cast<size_t>(n) * static_cast<size_t>(k_cols);
        for (int k = tid; k < k_cols; k += kThreads) {
            const float wv = w_row[k];
            w_norm2_acc += wv * wv;
        }
    }
    const float w_norm2 = bmf_block_sum(w_norm2_acc, s_red, tid, kThreads);
    const float inv_w_norm = (w_norm2 > 1e-18f) ? rsqrtf(w_norm2) : 0.0f;

    float best_res = 1e30f;
    float best_alpha = 1.0f;

    for (int it = 0; it < n_iters; ++it) {
        // 1) Closed-form optimal alpha = <W, UV> / ||UV||_F^2.
        const float alpha =
            bmf_eval_uv<kThreads>(w_tile, u_tile, v_tile, s_red, &s_alpha, rows, k_cols, rank, tid, true, 1.0f);

        // 2) Update U: A_v = alpha^2 * (V V^T) + rho * I, U_c = (alpha * W V^T + rho*(U - Lu)) * A_v^-1.
        bmf_fill_gram<kThreads>(v_tile, s_a, s_inv, rows, k_cols, rank, true, alpha * alpha, rho, s_red, tid);
        for (int n = 0; n < rows; ++n) {
            const float* w_row = w_tile + static_cast<size_t>(n) * static_cast<size_t>(k_cols);
            for (int t = 0; t < rank; ++t) {
                float dot_acc = 0.0f;
                for (int k = tid; k < k_cols; k += kThreads) {
                    dot_acc += w_row[k] * v_tile[t * k_cols + k];
                }
                const float dot = bmf_block_sum(dot_acc, s_red, tid, kThreads);
                if (tid == 0) {
                    const int uidx = n * rank + t;
                    s_rhs[t] = alpha * dot + rho * (u_tile[uidx] - lu_tile[uidx]);
                }
            }
            __syncthreads();
            if (tid == 0) {
                for (int t = 0; t < rank; ++t) {
                    float uc = 0.0f;
                    for (int s = 0; s < rank; ++s) {
                        uc += s_rhs[s] * s_inv[s * rank + t];
                    }
                    const int uidx = n * rank + t;
                    const float lu_new = lu_tile[uidx];
                    const float z_new = (uc + lu_new >= 0.0f) ? 1.0f : -1.0f;
                    u_tile[uidx] = z_new;
                    lu_tile[uidx] = lu_new + (uc - z_new);
                }
            }
            __syncthreads();
        }

        // 3) Update V: A_u = alpha^2 * (U^T U) + rho * I, V_c = A_u^-1 * (alpha * U^T W + rho*(V - Lv)).
        // Compute in two passes without runtime-indexed local arrays (0 B stack).
        bmf_fill_gram<kThreads>(u_tile, s_a, s_inv, rows, k_cols, rank, false, alpha * alpha, rho, s_red, tid);
        for (int k = tid; k < k_cols; k += kThreads) {
            float vc0 = 0.0f, vc1 = 0.0f, vc2 = 0.0f, vc3 = 0.0f;
            float vc4 = 0.0f, vc5 = 0.0f, vc6 = 0.0f, vc7 = 0.0f;
            for (int s = 0; s < rank; ++s) {
                float dot = 0.0f;
                for (int n = 0; n < rows; ++n) {
                    dot += u_tile[n * rank + s] * w_tile[n * k_cols + k];
                }
                const int vidx = s * k_cols + k;
                const float rs = alpha * dot + rho * (v_tile[vidx] - lv_tile[vidx]);
                vc0 += s_inv[0 * rank + s] * rs;
                if (rank > 1) vc1 += s_inv[1 * rank + s] * rs;
                if (rank > 2) vc2 += s_inv[2 * rank + s] * rs;
                if (rank > 3) vc3 += s_inv[3 * rank + s] * rs;
                if (rank > 4) vc4 += s_inv[4 * rank + s] * rs;
                if (rank > 5) vc5 += s_inv[5 * rank + s] * rs;
                if (rank > 6) vc6 += s_inv[6 * rank + s] * rs;
                if (rank > 7) vc7 += s_inv[7 * rank + s] * rs;
            }
            #pragma unroll
            for (int t = 0; t < kMaxR; ++t) {
                if (t < rank) {
                    const float vc =
                        (t == 0) ? vc0 : (t == 1) ? vc1 : (t == 2) ? vc2 : (t == 3) ? vc3 :
                        (t == 4) ? vc4 : (t == 5) ? vc5 : (t == 6) ? vc6 : vc7;
                    const int vidx = t * k_cols + k;
                    const float lv_new = lv_tile[vidx];
                    const float z_new = (vc + lv_new >= 0.0f) ? 1.0f : -1.0f;
                    v_tile[vidx] = z_new;
                    lv_tile[vidx] = lv_new + (vc - z_new);
                }
            }
        }
        __syncthreads();

        // 4) Recompute optimal alpha and relative residual for this iteration.
        const float alpha_cur =
            bmf_eval_uv<kThreads>(w_tile, u_tile, v_tile, s_red, &s_alpha, rows, k_cols, rank, tid, true, 1.0f);
        const float err2 =
            bmf_eval_uv<kThreads>(w_tile, u_tile, v_tile, s_red, &s_alpha, rows, k_cols, rank, tid, false, alpha_cur);
        const float rel_err = bmf_sqrt_approx(err2) * inv_w_norm;
        if (rel_err < best_res) {
            best_res = rel_err;
            best_alpha = alpha_cur;
        }
        if (tid == 0 && res_hist_out != nullptr) {
            res_hist_out[static_cast<size_t>(local_tile) * static_cast<size_t>(n_iters) + static_cast<size_t>(it)] =
                best_res;
        }
    }

    if (tid == 0 && alpha_out != nullptr) {
        alpha_out[local_tile] = best_alpha;
    }

    // Coalesced warp-ballot packing into uint32_t bitplanes (bit=1 -> +1, bit=0 -> -1).
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int kWarps = kThreads >> 5;
    const int u_total = rows * rank;
    uint32_t* u_bits_tile = u_bits_out + static_cast<size_t>(local_tile) * static_cast<size_t>(u_words_per_tile);
    for (int w = wid; w < u_words_per_tile; w += kWarps) {
        const uint32_t word = bmf_pack_u32_warp(u_tile, w << 5, u_total, lane);
        if (lane == 0) u_bits_tile[w] = word;
    }
    uint32_t* v_bits_tile =
        v_bits_out + static_cast<size_t>(local_tile) * static_cast<size_t>(rank) * static_cast<size_t>(k_words);
    for (int t = 0; t < rank; ++t) {
        const float* v_row = v_tile + static_cast<size_t>(t) * static_cast<size_t>(k_cols);
        uint32_t* vb_row = v_bits_tile + static_cast<size_t>(t) * static_cast<size_t>(k_words);
        for (int kw = wid; kw < k_words; kw += kWarps) {
            const uint32_t word = bmf_pack_u32_warp(v_row, kw << 5, k_cols, lane);
            if (lane == 0) vb_row[kw] = word;
        }
    }
    (void)row_offset;
}

template <int kThreads>
__global__ void k_quant_encode_admm_bmf(
    const float* __restrict__ w_slab,
    float* __restrict__ u_work,
    float* __restrict__ v_work,
    float* __restrict__ lu_work,
    float* __restrict__ lv_work,
    uint32_t* __restrict__ u_bits_out,
    uint32_t* __restrict__ v_bits_out,
    float* __restrict__ alpha_out,
    float* __restrict__ res_hist_out,
    int row_offset,
    int slab_rows,
    int tile_rows,
    int k_cols,
    int rank,
    int n_iters,
    float rho
) {
    encode_admm_bmf_impl<kThreads>(
        w_slab,
        u_work,
        v_work,
        lu_work,
        lv_work,
        u_bits_out,
        v_bits_out,
        alpha_out,
        res_hist_out,
        row_offset,
        slab_rows,
        tile_rows,
        k_cols,
        rank,
        n_iters,
        rho
    );
}
// @section:end admm_bmf

} // namespace gpu_triage_cg
