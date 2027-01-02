---
id: flux-vae-host-cudagraph-sm100
op: e2e.pipeline
technique: graph-capture
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell)
regime: fixed-shape BF16 convolutional decoder (B=1, 221 kernels, ~17 ms active GPU time) transitioning from direct launches to captured CUDA graph replay
verdict: CONDITIONAL
effect: Capturing all 221 kernels into a single CUDA graph collapsed inter-kernel launch gaps from 0.612-0.918 ms to 0.140-0.204 ms, but once fail-closed host contract checks and a mandatory 6 MiB D2D output clone were charged, net same-process savings were only 0.58-0.92 ms (3.02-4.67%), falling short of a 5% / 1 ms bar.
model-scope: fixed-shape convolutional or diffusion VAE decoder
preconditions: measured host-submission and inter-kernel launch gaps exceed target speedup bar AFTER deducting per-call fail-closed validation overhead and caller-safe output cloning; graph replay is confirmed in GPU timeline traces (not merely assumed from compiler mode)
failure-modes: process-separated benchmarks overstate graph savings vs order-balanced same-process pairs; returning static graph-owned output buffers causes silent aliasing/overwrite on the next replay; generic reflection over module attributes costs more host CPU time (~0.98 ms) than uncached validation (~0.64 ms); assuming compiler graph capture succeeded without verifying graph IDs in trace
---

## Hardware & Mathematical Mechanism
A compiled full-graph execution body does not automatically replay as a single GPU command graph—it may still issue $N$ individual kernel launches ($N=221$ here). Total step latency decomposes as:
$$t_{\text{wall}} = t_{\text{host\_check}} + t_{\text{active\_gpu}} + t_{\text{launch\_gaps}} + t_{\text{io\_copy}}$$
On a Blackwell `sm_100` convolutional decoder (`t_active_gpu = 17.04–17.14 ms`):
- Direct submission exhibited `1.307–1.577 ms` pre-launch host overhead and `0.612–0.918 ms` internal GPU gaps.
- Capturing all 221 kernels into one GPU graph (`graphId=5`) plus one input copy and one `6,291,456 B` (6 MiB) D2D output clone reduced internal gaps to `0.140–0.204 ms` with zero runtime allocations.

However, two mandatory safety costs eat directly into the launch-gap saving:
1. **Fail-closed contract validation ($t_{\text{host\_check}}$):** Every call must verify input shape/dtype/layout/device and tensor pointer/version identity before replaying a static-address graph. A naive dynamic attribute traversal cost `0.98 ms/call` (slower than the original `0.64 ms` validator); flattening prebound pointer/version tables cut validation cost, yielding only `0.28%` (`19.478 -> 19.424 ms`) without graph capture.
2. **Caller-owned output cloning ($t_{\text{io\_copy}}$):** Captured graphs write to static device addresses overwritten on the next replay. Cloning the 6 MiB output outside the graph protects caller lifetime but must be charged inside the timed window.

Order-balanced same-process pairs measured `-0.878 ms (-4.39%)`, `-0.920 ms (-4.67%)`, and `-0.581 ms (-3.02%)`—below both `5%` and `1 ms`, whereas an earlier process-separated run had falsely appeared to gain `-1.218 ms (-6.30%)`.

## Actionable Rule
1. Decompose pre-launch host time and inter-kernel GPU idle gaps in `nsys` before investing in graph capture; verify that `(recoverable gaps - fail-closed check cost - output clone cost)` clears the end-to-end target bar.
2. Flatten prebound tensor pointer/metadata/version checks into a tight contiguous guard so fail-closed invalidation never costs more than the original host dispatch path.
3. Always clone static graph outputs into caller-owned memory outside the captured graph (charging the D2D copy inside end-to-end timing) and verify non-aliasing across consecutive replays with distinct inputs.
4. Use a single graph capture mechanism—never stack a manual CUDA graph on top of an already-capturing compiler graph cache.

## Verification & Falsifier
- Inspect `nsys` traces to confirm a single `cudaGraphLaunch` executing all expected child kernels on the graph stream with zero runtime `cudaMalloc`/`cudaFree` calls.
- Run a two-input aliasing test: replay input $A \to Y_A$, then input $B \to Y_B$, and assert inputs are unmutated, `data_ptr(Y_A) != data_ptr(Y_B)`, and `Y_A` remains bitwise identical after $B$ executes.
- Measure net latency via order-balanced, same-process paired timing (not cross-process wall comparisons).

## Pitfalls
- Benchmarking graph replay in a separate process from baseline, allowing clock/cache state drift to inflate apparent gains past the threshold.
- Returning a direct view into the graph's static output buffer, silently corrupting prior outputs on subsequent calls.
- Omitting module/parameter version or pointer checks in a fast validation cache, creating stale-pointer replay bugs on weight updates.
