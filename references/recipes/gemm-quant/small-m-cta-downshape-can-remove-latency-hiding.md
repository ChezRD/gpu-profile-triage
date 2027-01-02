---
id: small-m-cta-downshape-can-remove-latency-hiding
op: gemm.projection
technique: cta-m-tile-downshaping
bottleneck: occupancy
hardware: NVIDIA sm_89 (Ada)
regime: M=64 prefill W4A16 (BF16/G32) projection with N=64/K=32 MMA pipeline and direct original-layout W4 dequantization
verdict: ANTI
effect: Downshaping an M=128 4-warp CTA (with rows 64..127 predicated off) to a shape-exact M=64 2-warp CTA regressed complete MLP latency by +15.62% (1038.70 -> 1200.99 us, 0/9 paired wins, 0.494% CV) because halving active warps stripped memory/dequant/MMA latency-hiding overlap more than predicated rows cost.
model-scope: weight-only quantized (W4A16) transformer projections at small-to-medium M
preconditions: Actual batch/token dimension M is half the parent CTA's M tile (e.g., M=64 inside CTA_M=128); shrinking CTA_M cuts warps per CTA in half while keeping K/N tile dimensions and W4 dequantization pipelines unchanged.
failure-modes: Assuming predicated/inactive row warps are the dominant bottleneck without measuring warp stall distributions; reducing warps per CTA below the minimum needed to hide global-memory loads, W4 bit-unpacking/dequantization, and MMA pipeline latencies.
---

## Hardware & Mathematical Mechanism

When a quantized GEMM tile has `CTA_M = 128` (4 warps) and executes on `M = 64` active rows, rows `64..127` are predicated/guarded off. Intuitively, shrinking to a shape-exact `CTA_M = 64` (2 warps) while keeping the `N=64, K=32` MMA loop and direct W4 dequantization unchanged appears to eliminate 50% wasted warp work.

In hardware execution on `sm_89`, however, active warps per CTA provide **latency hiding** across three high-latency stages: global-memory weight loads (`LDG`/`cp.async`), integer-to-BF16 W4 unpacking/dequantization instructions, and Tensor Core MMA pipelines. Cutting from 4 warps to 2 warps per CTA halves the pool of ready warps available to hide stalls on every K-iteration while leaving weight-loading and dequantization work unchanged:

| CTA Schedule (`M=64`, `N=64/K=32`, W4A16 `G32`) | Complete MLP Latency | Paired Delta | Outcome |
| --- | ---: | ---: | --- |
| Parent `CTA_M = 128`, 4 warps (rows `64..127` guarded) | `1,038.70 us` | Baseline | Faster |
| Shape-exact `CTA_M = 64`, 2 warps | `1,200.99 us` | **`+15.62%`** (`0/9` wins, `0.494%` CV) | Regression |

Because the shape-exact 2-warp CTA lost consistently across all 9 alternating AB/BA pairs with identical numerical output, row underfill was **not** the active limiter—insufficient warp-level overlap was.

## Actionable Rule

1. Do **not** blindly downshape `CTA_M` to match a small runtime `M` if doing so halves warps per CTA while keeping the same K/N staging and dequantization pipeline.
2. When downshaping `CTA_M` for small `M`, preserve warp count per CTA (e.g., reassign warps along `N` or `split-K` inside the CTA) so latency-hiding occupancy stays intact.
3. Isolate CTA-shape changes from packing/pipeline changes and judge strictly on paired AB/BA latency of the complete projection chain, not on theoretical active-thread utilization.

## Verification & Falsifier

- Profile both the `4-warp` parent and `2-warp` candidate in `ncu` comparing `smsp__warps_eligible.avg.per_cycle_active`, `long_scoreboard` stalls, `math_pipe_throttle`, and active warps/SM.
- Run alternating AB/BA paired timings ($\ge 9$ pairs after warmup) over the full MLP chain (`gate`, `up`, `down`) at the exact target $M$; reject any tile shrink that increases wall time even if active-row efficiency increases.

## Pitfalls

- Optimizing theoretical FLOP utilization (`active_M / CTA_M`) without checking eligible warps per scheduler cycle frequently degrades real silicon latency on W4A16 dequant-heavy kernels.
- Concluding that `CTA_M = 64` is universally bad—the failure is specifically **halving warp count** without redistributing warps to `N` or `K` to maintain latency hiding.
