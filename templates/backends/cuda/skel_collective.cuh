#pragma once
// Multi-GPU collective kernels (zero arch-conditional guards, zero FP16/BF16 intermediates, zero ATOM/RED):
//   - collective_allreduce_1shot_2shot_impl: deterministic 1-shot all-reduce and 2-shot reduce-scatter + posted-write all-gather.
//   - collective_moe_alltoall_impl: deterministic pull-gather MoE all-to-all across peer_ptrs with zero indirect writes.
// Uses ring_st_rel_sys_u64 / ring_ld_acq_sys_u64 primitives for NVLink/PCIe system-scope epoch ordering.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin collective_allreduce
// Deterministic 1-shot (mode=0) or 2-shot (mode=1 reduce-scatter, mode=2 all-gather) All-Reduce across peer_ptrs.
// Uses aligned float4 vector loops (with in-bounds dual-LDG.128 shift on misaligned peers), scalar tails, and release fault store (0 ATOM/RED).
__device__ __forceinline__ float4 coll_load_f4_safe(const float* __restrict__ pr, int vi, int n_vec) {
    const int mis = static_cast<int>((reinterpret_cast<uintptr_t>(pr) >> 2) & 3u);
    if (mis == 0) {
        return *reinterpret_cast<const float4*>(pr + vi * 4);
    }
    if (vi == 0) {
        return make_float4(pr[0], pr[1], pr[2], pr[3]);
    }
    if (vi + 1 >= n_vec) {
        const int last = (n_vec - 1) * 4;
        return make_float4(pr[last + 0], pr[last + 1], pr[last + 2], pr[last + 3]);
    }
    const float* p_al = pr - mis;
    const float4 lo = *reinterpret_cast<const float4*>(p_al + vi * 4);
    const float4 hi = *reinterpret_cast<const float4*>(p_al + (vi + 1) * 4);
    if (mis == 1) {
        return make_float4(lo.y, lo.z, lo.w, hi.x);
    }
    if (mis == 2) {
        return make_float4(lo.z, lo.w, hi.x, hi.y);
    }
    return make_float4(lo.w, hi.x, hi.y, hi.z);
}

__device__ __forceinline__ void coll_reduce_peers_scalar(
    const float* __restrict__ const* __restrict__ peer_ptrs,
    float* __restrict__ out_ptr,
    int src_off,
    int start_off,
    int len,
    int world_size,
    int gtid,
    int stride
) {
    for (int off = start_off + gtid; off < len; off += stride) {
        float acc = 0.0f;
        for (int r = 0; r < world_size; ++r) {
            acc += peer_ptrs[r][src_off + off];
        }
        out_ptr[off] = acc;
    }
}

__device__ __forceinline__ void coll_reduce_peers_range(
    const float* __restrict__ const* __restrict__ peer_ptrs,
    float* __restrict__ out_ptr,
    int src_off,
    int len,
    int world_size,
    int gtid,
    int stride
) {
    const bool out_ok = ((src_off & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    if (out_ok) {
        const int n_vec = len / 4;
        for (int vi = gtid; vi < n_vec; vi += stride) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int r = 0; r < world_size; ++r) {
                const float4 pv = coll_load_f4_safe(peer_ptrs[r] + src_off, vi, n_vec);
                acc.x += pv.x;
                acc.y += pv.y;
                acc.z += pv.z;
                acc.w += pv.w;
            }
            *reinterpret_cast<float4*>(out_ptr + vi * 4) = acc;
        }
        coll_reduce_peers_scalar(peer_ptrs, out_ptr, src_off, n_vec * 4, len, world_size, gtid, stride);
    } else {
        coll_reduce_peers_scalar(peer_ptrs, out_ptr, src_off, 0, len, world_size, gtid, stride);
    }
}

template <typename Policy>
__device__ __forceinline__ void collective_allreduce_1shot_2shot_impl(
    const float* __restrict__ const* __restrict__ peer_ptrs,
    // FP32_BOUNDARY(reason=host_boundary, proof=All-Reduce output shard/buffer [n_elems] in FP32; 0 ATOM/RED)
    float* __restrict__ out_ptr,
    uint64_t* __restrict__ peer_flags,
    int32_t* __restrict__ d_fault_code,
    int rank,
    int world_size,
    int n_elems,
    int mode,
    uint64_t epoch,
    int max_spins
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int cta = static_cast<int>(blockIdx.x);
    const int n_ctas = static_cast<int>(gridDim.x);
    if (world_size <= 0 || world_size > 8 || rank < 0 || rank >= world_size || n_elems <= 0) {
        return;
    }
    const int stride = n_ctas * static_cast<int>(Policy::kThreads);
    const int gtid = cta * static_cast<int>(Policy::kThreads) + tid;

    if (mode == 0) {
        // 1-shot: sum every peer's element in canonical rank order (0..world_size-1).
        coll_reduce_peers_range(peer_ptrs, out_ptr, 0, n_elems, world_size, gtid, stride);
        return;
    }

    const int shard = (n_elems + world_size - 1) / world_size;
    if (mode == 1) {
        // 2-shot Stage-1 (reduce-scatter): rank owns [rank * shard, min(n_elems, (rank + 1) * shard)).
        const int s0 = rank * shard;
        const int s1 = min(n_elems, s0 + shard);
        coll_reduce_peers_range(peer_ptrs, out_ptr, s0, max(0, s1 - s0), world_size, gtid, stride);
        __syncthreads();
        if (tid == 0 && peer_flags != nullptr) {
            ring_st_rel_sys_u64(&peer_flags[static_cast<size_t>(rank) * static_cast<size_t>(n_ctas) + static_cast<size_t>(cta)], epoch);
        }
        return;
    }

    if (mode == 2) {
        __shared__ int s_peer_ok;
        // 2-shot Stage-2 (all-gather): wait for each peer's posted-write epoch flag, then gather shards.
        if (peer_flags != nullptr && epoch > 0ULL && max_spins > 0) {
            for (int r = 0; r < world_size; ++r) {
                if (tid == 0) {
                    int ok = 0;
                    for (int sp = 0; sp < max_spins; ++sp) {
                        uint64_t ready = 1u;
                        for (int c = 0; c < n_ctas; ++c) {
                            const uint64_t v = ring_ld_acq_sys_u64(&peer_flags[static_cast<size_t>(r) * static_cast<size_t>(n_ctas) + static_cast<size_t>(c)]);
                            if (v < epoch) {
                                ready = 0u;
                            }
                        }
                        if (ready != 0u) {
                            ok = 1;
                            break;
                        }
                    }
                    if (ok == 0 && d_fault_code != nullptr) {
                        ring_st_rel_sys_i32(d_fault_code, 1);
                    }
                    s_peer_ok = ok;
                }
                __syncthreads();
                if (s_peer_ok == 0) {
                    return;
                }
                __syncthreads();
            }
        }
        const bool out_base_ok = ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
        for (int r = 0; r < world_size; ++r) {
            const int s0 = r * shard;
            const int s1 = min(n_elems, s0 + shard);
            const int len = max(0, s1 - s0);
            if (out_base_ok && ((s0 & 3) == 0)) {
                const int n_vec = len / 4;
                const float* pr = peer_ptrs[r];
                for (int vi = gtid; vi < n_vec; vi += stride) {
                    *reinterpret_cast<float4*>(out_ptr + s0 + vi * 4) = coll_load_f4_safe(pr, vi, n_vec);
                }
                for (int off = n_vec * 4 + gtid; off < len; off += stride) {
                    out_ptr[s0 + off] = pr[off];
                }
            } else {
                for (int off = gtid; off < len; off += stride) {
                    out_ptr[s0 + off] = peer_ptrs[r][off];
                }
            }
        }
    }
}
// @section:end collective_allreduce

// @section:begin collective_moe_alltoall
// Deterministic pull-gather MoE All-to-All: rank pulls routed tokens from read-only peer_ptrs into local recv buffer.
// Uses aligned float4 copies with scalar tail and zero indirect writes (pair with posted-write epoch fences across ranks).
template <typename Policy>
__device__ __forceinline__ void collective_moe_alltoall_impl(
    const float* __restrict__ const* __restrict__ peer_ptrs,
    const int32_t* __restrict__ peer_src_rows,
    const int32_t* __restrict__ peer_src_ranks,
    // FP32_BOUNDARY(reason=host_boundary, proof=Local MoE All-to-All received tokens [n_recv_tokens, token_dim] in FP32; 0 ATOM/RED)
    float* __restrict__ recv_out,
    int rank,
    int world_size,
    int n_recv_tokens,
    int token_dim
) {
    (void)rank;
    const int dst_tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (dst_tok >= n_recv_tokens || world_size <= 0 || world_size > 8 || token_dim <= 0) {
        return;
    }
    const int src_rank = peer_src_ranks[dst_tok];
    const int src_row = peer_src_rows[dst_tok];
    if (src_rank < 0 || src_rank >= world_size || src_row < 0) {
        return;
    }
    const float* src_peer = peer_ptrs[src_rank];
    const float* src_base = src_peer + static_cast<size_t>(src_row) * static_cast<size_t>(token_dim);
    float* dst_base = recv_out + static_cast<size_t>(dst_tok) * static_cast<size_t>(token_dim);
    const bool dst_vec_ok = ((token_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(recv_out) & 15u) == 0u);
    if (dst_vec_ok) {
        const bool src_vec_ok = ((reinterpret_cast<uintptr_t>(src_peer) & 15u) == 0u);
        const int d_vec = token_dim / 4;
        for (int d = tid; d < d_vec; d += Policy::kThreads) {
            float4 v;
            if (src_vec_ok) {
                v = *reinterpret_cast<const float4*>(src_base + d * 4);
            } else {
                v = make_float4(src_base[d * 4 + 0], src_base[d * 4 + 1], src_base[d * 4 + 2], src_base[d * 4 + 3]);
            }
            *reinterpret_cast<float4*>(dst_base + d * 4) = v;
        }
    } else {
        for (int d = tid; d < token_dim; d += Policy::kThreads) {
            dst_base[d] = src_base[d];
        }
    }
}
// @section:end collective_moe_alltoall

}  // namespace gpu_triage_cg
