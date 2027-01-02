---
id: sse-delivery-async-native-gil-decontention
op: e2e.pipeline
technique: lock-free-event-loop-token-delivery-sink
bottleneck: host-sync
hardware: NVIDIA sm_100 (Blackwell)
regime: single-process GIL-bound continuous-batching (B=16) streaming HTTP/SSE decode, short context
verdict: WIN
effect: Replacing per-token run_in_executor thread-pool hops with call_soon_threadsafe + async queue cuts token delivery latency 19.5-22.7x (218.3->9.6 us/tok idle, 316.4->16.2 us/tok contended), lifting B=16 serving throughput +12.03% (2487.9->2787.4 tok/s) and cutting p50 TTFT 107->75 ms and p99 e2e 1178->1028 ms
model-scope: any continuous-batching single-process streaming decoder
preconditions: single-process runtime where GPU decode thread and async HTTP event loop share a global interpreter lock (GIL); GPU decode is already overlapped and host-bound; decode thread emits tokens through a uniform queue sink interface
failure-modes: using a stop-the-world GIL sampler (py-spy --gil) to size this bottleneck (reads ~0% GIL because the cost is cross-thread scheduling/future wakeups, not CPU spin); expecting gains in multi-process servers that already isolate decode from HTTP streaming; mutating an asyncio.Queue directly from the decode thread without call_soon_threadsafe
---

## Hardware & Mathematical Mechanism

In a single-process continuous-batching server, a background decode thread produces tokens for all active requests and pushes them to per-request streaming HTTP (SSE) coroutines. Bridging a synchronous `queue.Queue` to an async event loop via per-token `await loop.run_in_executor(None, sync_q.get)` imposes four host-side serializations **per token**:
1. Enqueue a work item onto the default `ThreadPoolExecutor`.
2. Block/wake a pool worker thread on `queue.Queue.get()`.
3. Resolve a `concurrent.futures.Future` (`set_result`), scheduling a callback back onto the event loop.
4. Re-acquire the shared process GIL across three contending threads (decode thread, pool thread, event-loop thread).

When GPU execution is already asynchronously overlapped (`B = 16` short-context continuous batching on `sm_100`), this `200-320 us/token` host scheduling tax directly stalls the decode thread and re-absorbs upstream GPU optimizations.

Swapping only the delivery sink to `loop.call_soon_threadsafe(async_q.put_nowait, item)` with native `await async_q.get()` eliminates both the thread-pool hop and per-token `Future` allocation while ensuring `async_q` is mutated exclusively on the event-loop thread in strict FIFO order:

| Metric | `run_in_executor` (Baseline) | `call_soon_threadsafe` + `async_q` | Improvement |
| --- | ---: | ---: | ---: |
| Delivery microbench (idle) | `218.3 us/tok` | `9.6 us/tok` | **`22.7x`** |
| Delivery microbench (GIL-contended) | `316.4 us/tok` | `16.2 us/tok` | **`19.5x`** |
| `B = 16` aggregate throughput | `2487.9 tok/s` | `2787.4 tok/s` | **`+12.03%`** (`+11.14% / +9.86%` AB/BA) |
| TTFT p50 / E2E p99 latency | `~107 ms` / `~1178 ms` | `~75 ms` / `~1028 ms` | `-30%` / `-12.7%` |

## Actionable Rule

- Never drain per-request streaming token queues via per-token `run_in_executor(..., sync_q.get)` in a GIL-bound single-process server.
- Bridge the decode thread to the async loop with `loop.call_soon_threadsafe(async_q.put_nowait, item)` and let SSE coroutines `await async_q.get()` directly (or isolate HTTP/SSE into a separate OS process).
- Size the delivery seam directly with a synthetic per-token producer-consumer microbenchmark under GIL contention before refactoring server code.

## Verification & Falsifier

- Verify `100%` byte-identical streaming output (`0` dropped, duplicated, or reordered chunks; identical EOS/max-token finish reasons) under serial `B = 1` concurrency (`45/45` requests, `2873` chunks).
- Under `B = 16` concurrency, compare baseline-vs-new divergence against baseline-vs-baseline slot-race divergence (e.g., `6/45` vs `5/45` near-tie greedy flips from dynamic batch-slot ordering) to confirm the transport adds zero numerical or semantic drift.
- Run paired opposite-order (`OFF->ON` and `ON->OFF`) load benchmarks; falsify if GPU decode is still compute/bandwidth-bound with excess host slack.

## Pitfalls

- **Profiler blind spot:** Stop-the-world GIL profilers (`py-spy --gil`) serialize threads during sampling and report `~0%` GIL time on the delivery frames in both arms because the true cost is cross-thread wakeup and scheduling latency rather than sustained CPU execution.
- Calling `async_q.put_nowait` directly from the decode thread without `call_soon_threadsafe` is not thread-safe and corrupts event-loop wakeups under load.
