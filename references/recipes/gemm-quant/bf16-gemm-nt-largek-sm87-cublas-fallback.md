---
id: bf16-gemm-nt-largek-sm87-cublas-fallback
op: gemm.projection
technique: direct-nt-bf16-tiled-gemm
bottleneck: kernel-selection
hardware: NVIDIA sm_87 (Ampere)
regime: large-M prefill (M~968), large contraction K (K=16384, N=2048), BF16 transposed-weight (NT) GEMM
verdict: WIN
effect: Replacing a slow, lossy vendor-library NT BF16 fallback on large-K down-projection (968x16384x2048) with a direct contiguous-K FP32-accumulate tiled kernel speeds up the op 2.49-2.75x (6.44 -> 2.59 ms) and end-to-end inference by +11.3% (383.9 -> 340.9 ms)
model-scope: any BF16 transformer MLP down-projection with large contraction K stored as (N_out, K_in)
preconditions: per-shape achieved TFLOP/s profiling proves vendor GEMM sits far below sm_87 BF16 peak (e.g. ~35% vs ~95% on small-K siblings); tolerance budget accounts for difference against a lossy baseline
failure-modes: swapping shapes already near hardware peak (small-K or M<=64 regresses); ignoring stacked numerical drift when comparing a faithful FP32-accumulate kernel against a lossy vendor-library baseline; exceeding sm_87 shared memory limits with oversized tiles (BM=128, BN=256, BK=128 OOMs)
---

## Hardware & Mathematical Mechanism

Linear layers storing weights in `(N_out, K_in)` compute `Y = X @ W^T`, an **NT** GEMM where both `X` and `W` are contiguous along the contraction dimension `K`. On `sm_87` (Ampere embedded), vendor GEMM heuristics can lack a tuned BF16 kernel for very large `K` in NT layout:

- For `(M=968, K=16384, N=2048)`, vendor GEMM drops to `6.44 ms` (`~10 TFLOP/s`, only `~35%` of `sm_87` BF16 Tensor Core peak) and uses a lossy accumulation schedule with `~9.5e-3` relative L2 error against FP32.
- Sibling projections with smaller `K` (`K=2048` gate/up projections) reach `~95%` of peak under the same library, isolating the defect strictly to `(NT layout, large K)` kernel selection rather than a hardware ceiling.
- A direct-layout tiled kernel loading contiguous `K`-slices from both `X` and `W` into Tensor Core MMA tiles with faithful FP32 accumulation eliminates the heuristic miss, cutting latency from `6.44 ms` to `2.59 ms` (`2.49-2.75x`).

**Precision-budget interaction:** Faithful FP32-accumulated BF16 has only `~2.5e-3` relative error vs FP32, so its isolated difference against the lossy `~9.5e-3` baseline is `~9.8e-3`. When composed with other approximate fusions, error against a vendor-library reference stacks (e.g. pushing end-to-end `relerr` to `1.17e-2 > 8e-3`); removing a competing lower-value fusion restores budget (`5.86e-3 <= 8e-3`) while preserving the larger GEMM win.

## Actionable Rule

1. Measure achieved TFLOP/s per GEMM shape against the hardware BF16 Tensor Core ceiling before writing a custom kernel.
2. Replace **only** the offending `(large-K, large-M, NT)` shapes; route small-`K` and small-`M` (`M <= 64`) shapes to the vendor GEMM library.
3. Size tiles within `sm_87` SMEM capacity (avoid `BM=128, BN=256, BK=128` which overflows SMEM) and bind a fixed launch configuration so the op composes cleanly inside compiled/captured execution graphs without runtime autotuning overhead.
4. Keep an automatic fallback to the vendor GEMM library for out-of-tile shapes.

## Verification & Falsifier

- Microbenchmark warm median latency (25+ iterations) and achieved TFLOP/s per `(M, N, K)` shape; verify `ncu` Tensor Core pipe utilization rises from ~35% toward peak with zero local-memory spills.
- Check both FP32-ground-truth accuracy (`rel-L2`) and end-to-end reference parity; falsify if `rel-L2` against FP32 worsens or if small-`M`/small-`K` shapes regress.

## Pitfalls

- Do not assume a custom GEMM that wins at `K=16384` wins globally — near-peak `K=2048` projections and `M <= 64` decode shapes typically lose to vendor heuristics.
- Comparing a *more accurate* kernel against a *lossy* reference produces a large apparent delta (`~9.8e-3`); always measure both against FP32/FP64 ground truth to distinguish real bugs from baseline lossiness.
- Never raise an accuracy tolerance to hide stacked fusion drift; drop a competing lower-impact approximation instead.
