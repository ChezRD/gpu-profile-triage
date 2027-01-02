---
id: autoregressive-rollout-compounds-fusion-drift
op: e2e.pipeline
technique: compiler-op-fusion-vs-bit-identical-graph-replay
bottleneck: accuracy-parity
hardware: NVIDIA sm_100 (Blackwell)
regime: closed-loop autoregressive diffusion rollout (200 frames x 10 DDIM steps, B=1, ~1,690+ feedback forwards)
verdict: ANTI
effect: Compiler kernel fusion under graph replay exceeded the 8.000e-03 trajectory rel-L2 bar (8.573e-03 overall, 4.215e-02 worst single frame at the final step, 1.11% decoded uint8 divergence), whereas bit-identical captured-graph replay achieved 0.000e+00 rel-L2.
model-scope: closed-loop autoregressive world models and iterative feedback diffusion transformers
preconditions: Model outputs feed back as subsequent initial conditions across many steps, and the optimization alters per-op rounding (e.g., retaining FP32 intermediates in fused registers instead of rounding at op boundaries, or reassociating reductions).
failure-modes: Evaluating only whole-trajectory rel-L2 averages away late-step blowup (~5x understatement on a 36-frame horizon); validating on a short horizon misses exponential/secular divergence that appears at full rollout length; loosening accuracy thresholds turns numerical gates into rubber stamps.
---

## Hardware & Mathematical Mechanism

Under standard graph capture, GPU utilization can already sit near saturation (e.g., 99.4% busy: `222.15 ms` GPU busy in `223.47 ms/frame` wall time, with `81%` of device time in ~2,200 tiny elementwise/copy kernels). In **single-shot** workloads whose outputs are not fed back, compiler op-fusion complements graph replay cleanly: graph replay removes host launch latency while fusion removes global-memory round-trips and kernel count.

In a **closed-loop autoregressive rollout**, however, frame $i$'s output latent $x_i$ becomes the initial condition for frame $i+1$ across $S$ iterative denoising steps. A fused kernel keeps intermediate values in FP32 registers where the unfused baseline rounds to BF16/FP16 at every op boundary, or reorders reduction trees. That small per-op perturbation $\delta_t$ enters a nonlinear dynamical map $x_{t+1} = F(x_t) + \delta_t$ and compounds across $T \times S$ steps:

| Metric (36-frame gate) | Compiler-Fused Candidate | Bit-Identical Graph Replay |
| --- | --- | --- |
| Whole-trajectory rel-L2 | `8.573e-03` (fails `8.000e-03` bar) | `0.000e+00` |
| Worst single-frame rel-L2 | `4.215e-02` (at final frame) | `0.000e+00` |
| Decoded `uint8` byte mismatch | `1.11%` | `0.00%` |

Because the whole-trajectory norm averages early near-zero frames with late diverged frames, it understates worst-frame error by ~5x at 36 frames and far more at 200 frames.

## Actionable Rule

1. On closed-loop autoregressive rollouts, exhaust **bit-identical** optimizations first (captured graph replay of identical kernels in identical order, constant hoisting, static buffer reuse) before spending numerical error budget on precision-altering fusion.
2. Always gate closed-loop optimizations on **both** whole-trajectory rel-L2 and **worst single-step (final-frame) rel-L2**, measured at a rollout length matching production.
3. Admit compiler fusion under feedback only if per-frame error remains bounded/flat with frame index rather than growing monotonically toward the terminal frame.

## Verification & Falsifier

- Run bit-exact differential comparison against the unfused reference across the full rollout horizon, plotting per-frame rel-L2 vs frame index $t$.
- Reject any optimization whose per-frame error slope is positive and exceeds the single-frame tolerance, regardless of microbenchmark speedup.
- Measure timing only via same-process round-blocked A/B after passing numerical gates; cross-process runs can exhibit ~20% wall-time drift.

## Pitfalls

- Transferring fusion wins directly from single-shot models to closed-loop feedback models without full-horizon per-frame error tracking hides compounding drift.
- Checking only mean or whole-trajectory rel-L2 masks severe late-frame visual or state corruption.
- Benchmarking a numerically rejected candidate wastes profiling effort; correctness gating precedes timing A/B.
