---
id: mlx-compiled-decode-exact-primitive-cuts
op: e2e.pipeline
technique: host-encode-primitive-elimination
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: single-token decode (B=1) under lazy-graph compiled per-layer envelopes (48 layer visits/step) where host command encoding dominates (86.5% of step time)
verdict: WIN
effect: Eliminating 1,099 non-math kernel-launching primitives via 4 bit-exact graph cuts (4,296 -> 3,197, -25.6%) cut host encode latency from 16.25 to 15.01 ms (~1.13 us/primitive), improved paired TPOT by +7.37% (1K) / +4.65% (100K), and cut full runtime by -5.60% (636.95 -> 601.31 s) at 100% bit-exact logits; a residual 280-primitive round stalled (-0.06%) as graph-build overhead offset encode savings.
model-scope: hybrid MoE / causal-conv decoders executing compiled per-layer subgraphs on lazy-graph runtimes
preconditions: Decode step is strictly host-encode-bound (verified by separating graph build, command encode, and GPU wait); every cut preserves exact floating-point arithmetic and reduction order; cut targets are verified directly from a compiled-graph primitive census of a warm decode step.
failure-modes: Forecasting speedup from average step time per primitive (3.8 us) instead of marginal encode cost (~1.1 us); re-expressions that inject view/slice primitives shift latency from command encode into graph build (+0.20 to +0.27 ms); compiler CSE folding recompute tricks back and adding casts; returning in-place updated KV buffers from compiled subgraphs risks output-buffer donation aliasing; step-scoped memos that leak across steps; applying cuts after the workload has shifted to GPU-bound.
---

## Hardware & Mathematical Mechanism

On lazy-graph unified-memory runtimes, a decode step decomposes into three host/device phases:

$$T_{\text{step}} = t_{\text{build}} + t_{\text{encode}} + t_{\text{wait}}$$

When host command encoding dominates (`t_encode = 16.25 ms = 86.5%` of an `18.78 ms` step, `t_build = 2.49 ms`), every kernel-launching primitive—even trivial casts, concatenations, copies, and index-range generators—imposes a marginal host encoding tax of `~1.0–1.13 us`.

Four value-preserving transformations removed `1,099` non-math primitives (`4,296 -> 3,197`, `-25.6%`) while leaving all `617` math primitives bit-identical (`AsType 956->501`, `Concat 292->80`, `Arange 104->1`, `RMSNorm 397->309`):

| Bit-Exact Primitive Cut | Mechanism | Primitives Cut |
| --- | --- | ---: |
| Causal conv state as row tuple | Keep $K$-tap conv state as a tuple of $K-1$ `[B,1,C]` rows (`(*state[1:], xf)`) instead of `concat + slice copy`; convert only at prefill/verify boundary | `-560` |
| Pre-promoted FP32 weight copies | Pre-cast BF16 weights consumed against FP32 activations once at init, removing per-step `AsType` replay | `-232` |
| Hoisted leaf index constants | Supply invariant `arange` indices as pre-built leaf constants and memoize per-step position tensors (cleared each step) | `-159` |
| Stacked row-wise `RMSNorm` | Apply one `rms_norm(stack(rows))` instead of `stack(rms_norm(r))` when rows are already stacked | `-148` |

### Diminishing-Returns Boundary (Encode vs Build Tradeoff)

A follow-up round removing `280` more primitives (`3,197 -> 2,917`: cached FP32 norm weights, view replacements, unrolled small top-$k$ sums) reduced `t_encode` by `0.28 ms` (`~1.0 us/primitive`), but increased `t_build` by `+0.20 ms` (per-index slicing initially added `1,188` view ops and `+0.27 ms` build; replacing slices with a single split cut views to `132` yet build still rose), netting `-0.06%` end-to-end (inside `1%` noise).

## Actionable Rule

1. Decompose step latency into `t_build`, `t_encode`, and `t_wait` first; pursue primitive cuts **only** while `t_encode` sits on the critical path.
2. Dump a compiled-graph primitive census of a warm decode step and rank non-math kernel-launching ops (`AsType`, `Concatenate`, `Arange`, redundant `RMSNorm`, copies) by call site.
3. Replace state-shifting concats with fixed-length row tuples, hoist invariant index leaves, pre-cast static BF16 weights paired with FP32 activations, and batch independent row-wise norms.
4. Measure **both** `t_build + t_encode` after every cut; reject any cut whose added view/graph-construction overhead eats its encode saving.

## Verification & Falsifier

- Assert 100% bit-exact full-vocabulary logit equality across multi-step decode (e.g., 24 steps) and identical greedy token streams against baseline.
- Verify the marginal encode slope (`delta_encode / delta_primitives ~ 1.0–1.15 us`) and confirm net `t_build + t_encode` drops via same-process paired AB/BA runs.

## Pitfalls

- Estimating savings using total `T_step / N_primitives` (`3.8 us`) instead of marginal non-math `t_encode` (`~1.1 us`) over-predicts gains by `>3x`.
- Returning mutated KV-cache buffers from a compiled subgraph can trigger buffer-donation aliasing bugs; keep KV-cache publication eager outside compiled envelopes.
- Leaving constants constructed inside traced subgraphs causes them to re-materialize and re-encode on every step instead of acting as static graph leaves.
