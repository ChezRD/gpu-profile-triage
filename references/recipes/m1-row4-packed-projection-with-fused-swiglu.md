---
id: m1-row4-packed-projection-with-fused-swiglu
op: gemm.projection
technique: row4-packed-gemv-with-fused-swiglu
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M4)
regime: single-token autoregressive decode, B=1, M=1 GEMV (hidden=1024, intermediate=3072)
verdict: CONDITIONAL
effect: Packing 4 contiguous output rows per K-chunk with interleaved gate|up weights, assigning one SIMD-group per 4 rows with explicit lane reduction, and fusing the SwiGLU epilogue into the M=1 GEMV achieved +11.8% operator speedup and +1.66% byte-exact end-to-end suite gain (p=0.013 across 12 paired blocks).
model-scope: small-to-medium dense transformer MLPs (SwiGLU gate/up projections) in M=1 decode
preconditions: strictly M=1 memory-bandwidth-bound decode GEMV; gate and up projection weights can be offline-repacked into 4-row-per-K-chunk interleaved layout; SwiGLU activation (`silu(gate) * up`) is fused directly into the GEMV epilogue; packed execution is invoked through a compiled graph path
failure-modes: applying wider row packing (row8) or M=2 batch packing (hurts occupancy/register pressure at M=1); replacing explicit lane reductions with generic `simd_sum` or aggressive K-unrolls (empirically slower on this regime); deploying without full end-to-end domain quality validation
---

## Hardware & Mathematical Mechanism

At $M = 1$ decode, `gate_proj` and `up_proj` ($[1, K] \times [K, N]$ with $K = 1024, N = 3072$) are strictly memory-bandwidth-bound GEMVs, and launching separate `gate`, `up`, and `SwiGLU` kernels incurs both redundant activation reads, intermediate DRAM round-trips of $2N$ elements, and inter-kernel dispatch boundaries.

Packing weights offline into a **4-row-per-$K$-chunk interleaved layout** (`reshape` output dim by 4, transpose so 4 output rows are contiguous within each $K$ chunk, and concatenate `gate|up` pairs) aligns memory transactions directly with SIMD-group execution:
- **Coalesced streaming:** Each SIMD-group computes 4 output rows simultaneously from contiguous weight chunks, maximizing unified-memory cache-line utilization while reading the shared input vector $x \in \mathbb{R}^K$ once for both `gate` and `up`.
- **Zero intermediate traffic:** Once each SIMD-group completes its explicit lane-level $K$-reduction for the 4 paired `(gate, up)` accumulators in registers, it evaluates $\text{SiLU}(g_i) \cdot u_i$ immediately in registers and stores only the $N$ post-activation outputs—cutting intermediate global writes and reads to zero.
- **Empirical microarchitecture optimum:** On M4 at $K=1024, N=3072$, 4 rows/SIMD-group with explicit lane reduction hit the register-vs-occupancy sweet spot (`+11.8%` per-frame operator gain, `+1.66%` byte-exact end-to-end gain across 12 swap-clean A/T/B blocks, one-sided $p = 0.013$). Wider `row8` packing, `M=2` packing, manual K-unrolls, and generic `simd_sum` reductions all regressed relative to this frontier.

## Actionable Rule

1. Offline-repack `gate` and `up` weights at model load time so every $K$-chunk stores 4 contiguous output rows interleaved as `gate|up`.
2. Map one SIMD-group to 4 output rows, perform explicit warp/SIMD lane reductions in FP32 registers, and fuse `silu(gate) * up` directly before the single output store.
3. Wrap the prepared packed-projection call inside the compiled graph execution boundary to amortize dispatch overhead across all MLP layers.
4. Keep `M > 1` (prefill / batched decode) on standard tiled GEMM paths; dispatch the row-4 packed kernel strictly for `M == 1`.

## Verification & Falsifier

- Verify byte-exact (or FP64-bounded) parity of the fused `gate/up + SwiGLU` output against the unfused reference across real decode activations.
- Benchmark paired alternating A/T/B blocks end-to-end and verify operator-level speedup matches effective bandwidth reduction (eliminated `gate`/`up` intermediate store+load plus single $x$ load).
- Falsifier: if $N$ is too small to fill all GPU cores with `N / 4` SIMD-groups, or if `row4` causes register spilling on a different GPU generation, sweep row-pack width $\{2, 4\}$ and verify achieved bandwidth via hardware counters.

## Pitfalls

- Re-trying `row8` packing, heavy K-unrolling, or `simd_sum` on M4 without hardware counter evidence; these variants increase register pressure or reduction latency at $M=1$.
- Failing to account for offline repacking memory or load-time cost if original unfused weights are retained for `M > 1` prefill (requiring either dual residency or on-the-fly fallback).
- Promoting an operator microbenchmark win (`+11.8%`) without measuring end-to-end suite impact (`+1.66%`) and verifying domain-level output quality.
