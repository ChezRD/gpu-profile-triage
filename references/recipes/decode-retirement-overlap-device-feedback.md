---
id: decode-retirement-overlap-device-feedback
op: e2e.pipeline
technique: on-device-token-feedback-with-one-step-deferred-retirement
bottleneck: host-sync
hardware: NVIDIA sm_100 (Blackwell)
regime: continuous-batch decode (B=16), CUDA-graph replay, short context, host-bound serving loop
verdict: WIN
effect: Collapses steady full-batch inter-graph GPU-idle gap from 3.726 ms/step to 0.306 ms/step (cadence 9.139 -> 5.721 ms/step), raising aggregate continuous-batch throughput by +42.8% (1578.3 -> 2253.6 tok/s) with byte-identical emitted tokens.
model-scope: dense GQA decoder and any autoregressive decoder with in-graph token selection
preconditions: CUDA-graph decode computes next-token argmax/sample on device inside the graph; live timeline trace shows >= 1 ms/step inter-graph GPU-idle gap caused by host serialization or host lock/thread contention
failure-modes: applying when decode is already GPU-bound (zero inter-graph idle gap yields no speedup); discarding speculative tokens by array slot index rather than unique slot identity causes silent missed retirements and out-of-bounds position growth; single-buffered async D2H overwrites step N-1 unread tokens with step N output
---

## Hardware & Mathematical Mechanism

In a synchronous continuous-batch CUDA-graph decode loop, every step $t$ executes sequentially:

$$t_{\text{step,sync}} = t_{\text{H2D}} + t_{\text{graph}} + t_{\text{D2H,sync}} + t_{\text{host,detok+retire}}$$

Because step $t+1$'s input token IDs depend on step $t$'s argmax output, forcing the host to synchronize (`D2H`), inspect tokens, detokenize/stream, retire finished requests, and upload (`H2D`) next tokens leaves the GPU completely idle for $t_{\text{host}}$. Even when intrinsic host tensor marshalling costs $< 0.1$ ms (measured: 0.046 ms host marshal + 0.017 ms D2H), CPU thread/lock contention with concurrent I/O streaming threads stretches the inter-graph GPU-idle gap to **3.726 ms/step** against a **5.4 ms** GPU graph.

Because the decode graph already produces `next_ids` **on device**, the dependency cycle can be closed without host intervention:

1. **On-device token feedback:** Enqueue an on-stream device-to-device copy `input_ids <- next_ids` and increment host-tracked position counters (`pos += 1`, which have no data dependency on token values), then immediately enqueue `graph.replay()` for step $t+1$.
2. **Double-buffered async D2H:** Copy step $t$'s `next_ids` asynchronously into pinned host buffer `buf[t % 2]` (recorded with a per-step CUDA event) while step $t+1$ executes on the GPU.
3. **One-step-behind retirement & slot-identity guard:** While step $t+1$ runs on the GPU, the host waits on step $t$'s event, detokenizes/streams step $t$, and retires completed requests. Each retiring slot computes exactly **one speculative token** on step $t+1$, which is discarded when its result arrives by matching against a unique monotonically assigned **slot identity** (so a retired and re-admitted slot never leaks or misattributes tokens).

Steady-state cadence then drops from $t_{\text{graph}} + t_{\text{host}}$ to $\max(t_{\text{graph}}, t_{\text{host}})$:

| Metric (steady $B=16$ decode) | Synchronous loop | Device-feedback overlap | Delta |
|---|---:|---:|---:|
| Inter-graph GPU-idle gap (p50) | 3.726 ms/step | 0.306 ms/step | -91.8% |
| Step cadence | 9.139 ms/step | 5.721 ms/step | -37.4% |
| Aggregate throughput | 1578.3 tok/s | 2253.6 tok/s | +42.8% |

## Actionable Rule

1. Capture token selection (`argmax` / sampling) inside the decode CUDA graph so `next_ids` lives in a fixed device buffer.
2. Feed `next_ids` into `input_ids` via an asynchronous stream-ordered device copy, launch step $t+1$ before synchronizing step $t$, and double-buffer pinned host D2H staging buffers by `step & 1`.
3. Retire and admit slots one step behind using a unique slot generation/object ID to discard the single speculative token computed for any retired slot.
4. Keep prefill admission as an explicit pipeline drain point (syncing only on admission transitions, which occur infrequently compared to decode steps).

## Verification & Falsifier

- Inspect an `nsys` timeline of steady full-batch decode: verify inter-graph GPU-idle gaps collapse toward launch overhead ($\sim 0.3$ ms) and host detok/stream work overlaps GPU graph execution.
- Verify byte-identical emitted token sequences and finish reasons across all concurrent requests between synchronous and overlapped execution.
- Falsifier: if baseline `nsys` shows GPU utilization $\ge 95\%$ with $< 0.2$ ms inter-graph gaps, decode is device-bound and host overlap will not yield throughput gains.

## Pitfalls

- Comparing raw slot index instead of unique slot identity when discarding the speculative token fails whenever a slot is retired and immediately re-admitted; comparing the wrong identity type silently drops valid tokens and prevents retirement until positions overflow.
- Single-buffered pinned host memory causes a race where step $t+1$'s async D2H overwrites step $t$'s tokens before the host reads them.
- Optimizing GPU kernels alone (e.g., saving 0.55 ms inside the graph) barely moves throughput (+0.8%) while a 3.7 ms host gap dominates the critical path; always remove the binding serial gap first.
