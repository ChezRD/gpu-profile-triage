---
id: captured-body-hoist-armed-slot-value-keyed
op: e2e.pipeline
technique: precompute-hoist-into-captured-graph
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell) (generalizes to any CUDA-graph-capable GPU)
regime: iterative denoise or decode where an inner body is captured once as a CUDA graph and replayed N times per outer step at B=1
verdict: WIN
effect: Hoisting per-iteration conditioning projections out of a captured graph via a pre-allocated fixed-address slot and value-keyed host table cut in-graph runtime 2.057 -> 1.965 ms/run (533 -> 522 launches, -0.830 ms/step) and end-to-end latency 28.63 -> 28.09 ms (+1.87%), after subtracting ~22 exposed eager host launches (~8.6 us each).
model-scope: iterative denoisers / decoders with fixed-shape captured inner loops and schedule-driven conditioning (e.g., AdaLN / timestep embeddings)
preconditions: inner body is captured once with frozen buffer addresses; hoisted conditioning is determined by an observed scalar/index already available to the body; a single existing D2H sync can carry the lookup key
failure-modes: allocating the slot lazily inside graph capture (binds to private graph memory pool); running warmup/kernel-selection checks against a zeroed or uninitialized slot (corrupts numerical parity checks); keying lookup on a step counter instead of an observed value (silent corruption on desync); ignoring exposed eager launch cost between sync and graph replay
---

## Hardware & Mathematical Mechanism

A captured GPU execution graph freezes two invariants at capture time: host control flow executes only once during capture, and every device pointer consumed by graph nodes is fixed for all subsequent replays. Hoisting a loop-variant conditioning vector $c(t)$ (such as AdaLN scale/shift/gate tables) out of the graph therefore requires decoupling *pointer stability* from *value updates* while accounting for exposed host launch tax:

$$\Delta t_{\text{net}} = \Delta t_{\text{in-graph}} - N_{\text{eager\_added}} \cdot t_{\text{launch\_exposed}}$$

Between a host-device synchronization point and the next `cudaGraphLaunch`, every eager kernel queued by the host adds serialized latency rather than overlapped GPU work. On `sm_100`, removing 11 in-graph launches per replay (cutting 0.830 ms/step across replays) while adding ~22 eager host launches/step at ~8.6 us each consumed 0.29 ms of the 0.83 ms in-graph gain, leaving 0.54 ms net (+1.87% end-to-end). Further memoizing the schedule-invariant component $e_{\text{time}}(t)$ across outer steps (leaving only `+ cond`, `silu`, and the projection GEMM as 3 eager launches instead of 12) recovered a third of the total delivered speedup (+1.59% $\to$ +1.87%).

Once all projection consumers read slices of the armed slot, upstream conditioning producers (`cos`/`sin`/embedding MLP) become structurally dead inside the captured graph and can be elided completely.

## Actionable Rule

1. **Allocate and populate a fixed-address slot before capture:** Unconditionally allocate a single-row device buffer outside graph capture (assert stream is not capturing so it is not placed in a private graph memory pool). Populate it with a realistic, finite conditioning row *before* capture warmups run, preventing degenerate zero-value or NaN inputs from skewing kernel-selection or bit-identity checks.
2. **Key lookup on an observed value with bit-identical fallback:** Index the precomputed table by an observed schedule value (e.g., timestep $t$) rather than a mutable step counter. On a cache miss, execute the exact original op sequence eagerly into the slot so a mis-learned or changing schedule degrades latency only and never alters output bits.
3. **Piggyback the selector on an existing D2H drain:** Fold the lookup key into an already-required device-to-host scalar transfer using an unreachable sentinel (e.g., return `t` when reuse holds and `-1` otherwise) so host sync count per step stays strictly unchanged.
4. **Hoist schedule-invariant terms across outer steps:** Precompute and cache purely schedule-dependent embeddings once across the entire run to minimize exposed eager launches between sync and replay.

## Verification & Falsifier

- Run bit-exact differential verification (`max |delta| == 0`, `rel-L2 == 0.0`) across full multi-step rollouts, plus a negative control that perturbs the slot to confirm the check detects errors.
- Falsifier (schedule-poisoning test): force every host table lookup to miss (`row_for -> -1`) across different step counts (e.g., $M=9$ and $M=5$) and verify the fallback path produces bit-identical output to baseline.
- Profile with `nsys`: verify host D2H sync count is unchanged, count added eager launches vs. deleted in-graph launches, and confirm $\Delta t_{\text{net}} > 0$ on median-of-5 round-blocked end-to-end timings.

## Pitfalls

- Allocating the destination slot inside capture traps it in the graph's private memory pool, making it unsafe for external streams or sibling graphs to update.
- Leaving the armed slot zeroed during warmup causes downstream fused kernels compared against reference paths to see trivial `scale = shift = 0` agreement, or NaNs that permanently demote fast paths.
- Eliding dead upstream conditioning ops without verifying structural deadness across all branches; any remaining read of an uninitialized placeholder buffer corrupts autoregressive rollouts immediately.
