---
id: iterative-denoise-graph-replay
op: e2e.pipeline
technique: fixed-address-captured-graph-replay
bottleneck: launch-overhead
hardware: NVIDIA sm_87 (Ampere), NVIDIA sm_100 (Blackwell), and Apple Silicon unified-memory GPU (M4)
regime: fixed-shape iterative loops (B=1 flow-matching/diffusion denoise steps, singleton decode admission)
verdict: WIN
effect: Capturing a fixed-shape iterative step once and replaying it N times over persistent fixed-address buffers is 100% bit-identical (0.000e+00 rel-L2) and cuts 10-step sm_87 denoise from 726 to 145 ms (5.02x; e2e 884.4 -> 484.6 ms, -45.2%) and sm_100 B=1/T=64 admission wall from 37.555 to 3.430 ms (+51.20% pooled tok/s).
model-scope: iterative diffusion/flow-matching heads and static-shape autoregressive decode steps
preconditions: The loop repeatedly executes an identical fixed-shape op graph; per-step inputs reside in persistent fixed-address device buffers updated in place; no synchronous host readback occurs inside the captured region; capture warmup is excluded from steady-state timing.
failure-modes: Capturing multiple independent graphs in one process can alias pinned/pool memory buffers; changing persistent buffer addresses between calls reads stale data; any per-step device-to-host scalar sync breaks graph capture until eliminated; dynamic shapes require discrete capacity bucketing with eager fallback on misses.
---

## Hardware & Mathematical Mechanism

When a fixed-shape step executes $N$ times under eager host dispatch, host kernel-launch latency and inter-kernel scheduling bubbles compound $N$ times:

$$T_{\text{eager}} = N \cdot (t_{\text{GPU}} + t_{\text{launch}} + t_{\text{host\_gap}}), \qquad T_{\text{graph}} = N \cdot t_{\text{GPU}} + t_{\text{replay}}$$

Capturing the exact sequence of kernels into a single device command graph and replaying it $N$ times collapses $N \times K$ individual kernel launches into $N$ graph replays. Crucially, because replay submits the **exact same kernels in the exact same order** with identical floating-point reduction trees, the numerical output is **bit-identical** (`rel-L2 = 0.000e+00`) with zero fusion-drift risk.

### Cross-Hardware Transfer and Profiler-Free Discrimination

| Hardware & Workload | Baseline | Captured / Compiled Replay | Delta | Numerical Contract |
| --- | ---: | ---: | ---: | --- |
| `sm_87` 10-step flow denoise (isolated) | `726 ms` | `145 ms` | `5.02x` | `0.000e+00` rel-L2 (bit-exact) |
| `sm_87` full e2e pipeline | `884.4 ms` | `484.6 ms` | `1.83x` (`-45.2%`) | `0.000e+00` rel-L2 (bit-exact) |
| `sm_100` `B=1, T=64` singleton admission | `37.555 ms` / `3078.6 tok/s` | `3.430 ms` / `4654.8 tok/s` | `+51.20%` tok/s | Bit-exact on contract hits |
| Apple M4 lazy-graph step compilation (4 KV capacities) | `1589.3 ms` | `1556.5 ms` | `-2.06%` | Exact tokens (host sync still outside) |

When hardware kernel profilers (e.g., CUPTI) are unavailable due to privileges, capturing and A/B-timing graph replay acts as a **direct hardware discriminator**: a compute- or bandwidth-saturated step replays at `~1.0x`, whereas a large speedup (`2x–5x`) proves the loop was launch/host-idle bound.

On lazy-graph unified-memory GPUs without CUDA-style fixed-address device replay, compiling the full decode body across a small set of capacity specializations (e.g., 4 KV capacities serving `415/417` steps, with explicit array position inputs and eager fallback on growth) captures only host-graph-construction savings (`~2%`) while per-step host scalar synchronization remains outside the compiled region.

## Actionable Rule

1. Allocate all cross-step shared inputs (KV cache, masks, positions, RoPE tables, step state) as **persistent fixed-address device buffers** and update their contents via in-place device copies before each replay.
2. Capture **one** reusable graph per shape contract (falling back to eager on contract misses) rather than spawning multiple overlapping graphs that risk allocator pool aliasing.
3. Remove every per-step host scalar readback inside the loop before capture.
4. Keep an uncaptured reference execution path available so numerical regression tests and negative controls remain independently verifiable.

## Verification & Falsifier

- Assert `rel-L2 == 0.0` (exact bit equality) between eager loop execution and captured-graph replay on identical inputs.
- Verify via `nsys` that host launch gaps vanish and GPU stream utilization approaches `~99%`, or use the eager-vs-graph wall-time ratio directly when hardware counters are restricted.

## Pitfalls

- Updating a persistent input by reassigning a tensor pointer instead of copying into the captured buffer's fixed address silently replays stale data.
- Capturing too many distinct graphs in one process can exhaust graph-pool memory or alias temporary workspace pointers across captures.
- Expecting CUDA-level `5x` replay gains from lazy-graph compilation on unified-memory GPUs when per-step host synchronization (`argmax` readback) remains uncaptured.
