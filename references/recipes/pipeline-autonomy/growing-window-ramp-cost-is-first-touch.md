---
id: growing-window-ramp-cost-is-first-touch
op: e2e.pipeline
technique: shape-ladder-warmup-isolation
bottleneck: measurement
hardware: NVIDIA sm_100 (Blackwell) (generalizes to any GPU with shape-dispatched kernel heuristics and caching allocators)
regime: sliding-window rollout whose active window grows linearly to a cap (T = 2..32) before entering steady state at B=1
verdict: CONDITIONAL
effect: On a cold process, growing-window ramp frames (T=2..31) measured 2.77x slower than saturated frames (2301.75 vs 832.08 ms/frame); after one untimed warmup pass over the same shape ladder, ramp and saturated latencies converged to 724.29 vs 727.44 ms/frame (ratio 1.00x), proving the entire slowdown was per-shape first-touch overhead rather than algorithmic cost.
model-scope: any streaming or sliding-window model walking a bounded ladder of distinct sequence shapes before reaching steady state
preconditions: ramp and steady-state steps execute the same operators over a bounded sequence of distinct shapes; runtime caches kernel plans, allocator slabs, and shape-dependent tables per distinct shape
failure-modes: attributing cold first-touch overhead to an algorithmic regression; averaging cold ramp frames into steady-state step latency; running paired A/B benchmarks without prewarming the full shape ladder on every arm (charges first-touch tax exclusively to the first arm); optimizing a ramp with padding or per-shape graph capture before testing warm latency
---

## Hardware & Mathematical Mechanism

A sliding-window rollout (`start = max(0, i + 1 - W_max)`) executes a distinct sequence length $T \in \{2, 3, \dots, W_{\max}\}$ on every ramp step before stabilizing at $T = W_{\max}$. Although smaller windows require strictly fewer FLOPs and bytes, a cold process pays a one-time per-shape initialization cost on every newly encountered $T$:

$$t_{\text{cold}}(T) = t_{\text{warm}}(T) + t_{\text{plan\_select}}(T) + t_{\text{alloc\_slab}}(T) + t_{\text{aux\_cache\_miss}}(T)$$

where $t_{\text{plan\_select}}$ is vendor GEMM/attention heuristic autotuning and plan caching, $t_{\text{alloc\_slab}}$ is host-side GPU caching-allocator block provisioning for the new tensor size, and $t_{\text{aux\_cache\_miss}}$ covers shape-keyed caches (such as rotary frequency tables).

Measured on `sm_100` (`warmup = 0`, 30 distinct ramp shapes $T = 2 \dots 31$):

| Pass | Ramp ($i < 31$) | Saturated ($i \ge 31$) | Ramp / Saturated |
|---|---:|---:|---:|
| Repeat 0 (cold process) | 2301.75 ms/frame | 832.08 ms/frame | **2.77x** |
| Repeat 1 (same process, warm) | 724.29 ms/frame | 727.44 ms/frame | **1.00x** |

Averaging a cold ramp into a short run (e.g., 39 frames charging 30 cold shapes) inflated an actual 59 ms warm step into a misleading 154 ms reported per-forward average.

## Actionable Rule

1. Always report ramp (`T < W_max`) and saturated (`T == W_max`) timings separately, explicitly tagging whether the shape ladder is cold or warm.
2. Before any paired A/B benchmark, execute at least one untimed warmup pass covering **every distinct shape** in the ladder for every arm so first-touch costs cannot bias whichever arm executes first.
3. Never build shape-bucketing, window-padding, or per-shape graph-capture workarounds for a slow ramp until confirming the slowdown survives a warm pass.
4. Match deployment mitigation to workload lifetime: long-running services amortize first-touch to zero (prewarm the shape ladder once at startup); short-lived cold-start batch jobs pay the cold cost directly and benefit from startup prewarming or fixed-shape padding to $W_{\max}$.

## Verification & Falsifier

- Run two back-to-back passes of the identical rollout in the same process (`repeat 0` vs `repeat 1` with zero code changes) and compare ramp vs. saturated latency ratios.
- Falsifier: if the ramp remains significantly slower than steady state on `repeat 1` (ratio $> 1.1\times$ after warming every shape), the cost is genuinely per-step (e.g., uncached recompilation, dynamic allocation thrashing, or kernel tile-quantization cliffs) rather than one-time first-touch.

## Pitfalls

- Warming only the saturated shape ($T = W_{\max}$) before benchmarking leaves all ramp shapes ($T = 2 \dots W_{\max}-1$) cold.
- Prewarming the ramp in benchmarks and then quoting warm ramp latency as expected user latency for an ephemeral single-run CLI workload that starts cold every invocation.
- Letting allocator cache eviction discard smaller-shape slabs during long steady-state runs, re-triggering slab allocation latency if a new request restarts the ramp.
