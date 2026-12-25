---
id: ceiling-estimates-expire-when-the-tip-moves
op: profiling.methodology
technique: dynamic-roofline-reattribution
bottleneck: measurement
hardware: GPU (architecture-agnostic; observed on NVIDIA sm_100, sm_89, and Apple Silicon M4)
regime: multi-stage optimization sequences where large latency reductions reshape downstream kernel dimensions and relative budgets
verdict: ANTI
effect: Stale ceiling estimates and unverified kernel-to-site guesses misclassify major bottlenecks; after a 7.3x latency drop (214.49 -> 29.53 ms/frame), a previously dismissed GEMM family shifted to degenerate small-M tiles consuming 8.20 ms/frame (27.9% of budget, 5.3x off roofline), and an unmapped sm_80 attention kernel proved 1.95x slower than its sm_100 sibling.
model-scope: any multi-stage GPU inference workload (diffusion transformers, dense/hybrid LLM prefill and decode)
preconditions: Earlier optimizations significantly reduce total latency or alter tensor shapes (e.g., caching shrinks M from 4608 to 144, or graph capture removes launch gaps).
failure-modes: Comparing fixed-millisecond old ceilings against a shrinking percentage target; assuming a kernel symbol maps to a specific model op without trace-to-source correlation; inheriting closed bottleneck labels across distinct runtime profiles.
---

## Hardware & Mathematical Mechanism

An optimization's headroom ceiling $H_k$ is only valid for the exact baseline latency $T_0$ and tensor shapes at which it was measured. Two physical effects invalidate prior ceilings whenever a major win lands:

1. **Shrinking relative threshold:** If the acceptance threshold is a fraction $\alpha$ of current runtime (e.g., $\alpha = 5\%$), the absolute threshold $\Delta T_{\min} = \alpha T$ scales down with $T$. A `2.4 ms` kernel saving is `1.1%` at `214.5 ms` (below bar) but `8.2%` at `29.5 ms` (well above bar).
2. **Shape-driven kernel regime shift:** Upstream algorithmic wins change tensor dimensions and dispatch paths. On `sm_100`, context caching shrank denoiser GEMMs from $M=4608$ (optimal `128x256` 2-CTA tiles, `41.33 ms/frame` across `198` launches) to $M=144$ on 9 of 10 steps, causing the vendor GEMM library to dispatch degenerate narrow tiles:

| Dispatched Small-M Tile Class | Time (ms/frame) | Launches/fwd | Roofline Gap |
| --- | ---: | ---: | --- |
| `24x64`, `K=64x16` (`4x1`) | `2.404` | `32` | `5.3x` off HBM weight-read floor (`12.58 MB / 8 TB/s = 1.57 us` vs `8.3 us` measured) |
| `64x80`, `K=64x16` (`2x2` 2-CTA) | `1.526` | `32` | Underfilled M/N tiles |
| `64x8`, `K=64x16` (`4x1`) | `1.446` | `32` | Severe N under-utilization |
| `64x48`, `K=64x16` (`2x1` 2-CTA) | `1.420` | `32` | Underfilled N tile |
| `64x16`, `K=64x16` (`2x1` 2-CTA) | `1.252` | `32` | Severe N under-utilization |
| **Total degenerate small-M GEMMs** | **`8.20`** | **`160`** | **`27.9%` of `29.53 ms` total budget** |

Similarly, on `sm_89` prefill, reducing TTFT across stages (`4.90 -> 4.23 -> 2.32 -> 2.00 -> 1.85 -> 1.59 s`) collapsed host launch gaps (`0.184 -> 0.030 s`) and serial recurrence kernels (`0.164 -> 0.027 s`), immediately shifting the dominant GPU budgets to fused residual-RMSNorm (`0.161 s` over `16,376` calls) and attention (`0.223 s`).

Unverified kernel-to-op attribution fails even before the baseline moves: assuming an `sm_80` fallback attention kernel served the larger spatial attention site hid the fact that it actually served the smaller temporal attention site at `208.2 us/fwd` versus `106.6 us/fwd` for the `sm_100` kernel on spatial attention (`1.95x` worse cost for less work).

## Actionable Rule

1. Treat every roofline ceiling and "below-bar" exclusion as valid **only** for the current baseline latency and runtime execution mode; expire and recompute all headroom floors after every material win.
2. Translate the current percentage improvement bar into an explicit per-op microsecond floor using a fresh trace of the production execution mode (e.g., captured graph, not eager).
3. Never dismiss a kernel family without proving exact kernel-to-source-site mapping via NVTX/profiler call-stack correlation and actual tensor shapes.

## Verification & Falsifier

- Re-capture `nsys` + `ncu` traces on the new baseline under production execution mode (graphs ON, caching ON) and verify 100% of GPU busy time is mapped to concrete source sites and shapes.
- Recompute each operator family's theoretical bandwidth/compute roofline (`bytes / peak_BW`, `FLOPs / peak_TC`) at the **new** tensor shapes (`M, N, K`), and verify whether `measured_time - roofline_time` exceeds the updated $\alpha T$ threshold.

## Pitfalls

- Carrying over eager-mode kernel rankings after graph capture or algorithmic caching hides newly exposed degenerate tile dispatches.
- Treating a high-level profiler category label as measured closure without physical DRAM/cache traffic counters and barrier accounting leads to false "memory-bound optimal" conclusions.
- Guessing which attention or GEMM call site invokes a legacy kernel symbol can invert optimization priority by $2\times$ or more.
