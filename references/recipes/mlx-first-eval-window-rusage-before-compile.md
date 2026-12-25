---
id: mlx-first-eval-window-rusage-before-compile
op: e2e.pipeline
technique: rusage-first-eval-triage
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: one-shot cold-process first evaluation of a large lazy graph (e.g. 32-block text encoder, B=1, T~512)
verdict: ANTI
effect: Whole-graph compilation over a 32-block cold first-eval left window latency unchanged (6151.2->6152.7 ms, +0.02%) and fresh-process latency unchanged (199.57->200.19 s, +0.31%) because getrusage showed 0.055 s user time vs 2.215-2.743 s kernel time and ~386K minor page faults (~3.8-6 GB materialization)
model-scope: dense transformer / diffusion text encoder on lazy-graph unified-memory runtimes
preconditions: target latency window is the first full-graph evaluation of a fresh process; OS resource counters (ru_utime, ru_stime, ru_minflt, ru_nivcsw) are measurable around the evaluation call
failure-modes: assuming a multi-second first-eval window is CPU host-graph overhead without separating ru_utime from ru_stime; mistaking a fast lazy compiled-function return (4.02 ms) for actual execution cost; claiming a sub-window speedup that merely relocates page faults without reducing fresh-process end-to-end latency
---

## Hardware & Mathematical Mechanism

On lazy-graph unified-memory runtimes, tensor allocations and weight reads are deferred until the first explicit evaluation (`eval`/commit). In a fresh process, that first full-graph evaluation triggers massive OS virtual-memory work — minor page faults (`ru_minflt`), physical buffer commit, and unified-memory compressor activity — all billed to **kernel time (`ru_stime`)**, not user-space graph construction (`ru_utime`).

Graph compilation collapses only user-space dispatch (`ru_utime`) and cannot eliminate OS page materialization of gigabytes of weights and activations:

| Counter (32-block cold text-cache eval) | Uncompiled | Whole-Graph Compiled |
| --- | ---: | ---: |
| Evaluation window wall time | `6151.2 ms` | `6152.7 ms` (`+0.02%`) |
| `ru_utime` (user CPU) | `0.058 s` | `0.055 s` |
| `ru_stime` (kernel CPU) | `2.743 s` | `2.215 s` |
| `ru_minflt` (minor page faults) | `386,409` | `386,690` |
| `ru_nivcsw` (involuntary ctx switches) | `77,379` | `70,886` |
| Lazy compiled fn return time | — | `4.02 ms` (`487` faults) |
| Fresh-process end-to-end latency | `199.571 s` | `200.188 s` (`+0.31%`) |

Staged fault probing isolates the exact data source: model construction faulted `46,436` pages (`0.76 GB`), one block's QKV weights `1,729` pages, one block forward `10,456` pages, and the first full 32-block graph evaluation **`232,343` pages (`3.81 GB`)** in `0.561 s` of kernel time (`~6 GB` across the full run).

Three distinct first-touch mechanisms must not be conflated:
1. **Cold full-graph page materialization** (high `ru_stime` + `ru_minflt`, unaffected by compilation).
2. **Per-shape autotune/allocator ramp** (cured by one untimed warmup pass per distinct shape).
3. **OS memory compression of idle pages** across processes (invalidates cross-process warm-cache assumptions).

## Actionable Rule

Always bracket a suspect cold evaluation window with `getrusage` **before** attempting whole-graph compilation:
- **`ru_utime` in seconds, `ru_minflt` low:** true user-space dispatch/graph-build bottleneck -> graph compilation / fusion applies.
- **`ru_stime` in seconds + `10^5+` `ru_minflt`, `ru_utime` in tens of ms:** OS page materialization -> do **not** expect compilation to help; either overlap weight pre-touch asynchronously with earlier work (and verify fresh-process wall time drops) or amortize via warm-process reuse.
- **`ru_nivcsw` in tens of thousands:** host CPU preemption/contention -> isolate host load before tuning kernels.

## Verification & Falsifier

- Record `(wall, ru_utime, ru_stime, ru_minflt, ru_nivcsw)` around both the sub-window and full fresh-process execution.
- Falsify any "compile win" if `ru_stime` and `ru_minflt` remain unchanged or if fresh-process end-to-end latency does not decrease alongside the sub-window.

## Pitfalls

- Lazy graph compilation defers execution until the sync/eval point; a `4 ms` function-call return proves only that trace capture was deferred, not that kernel execution became cheap.
- Adding a background keep-warm/prefetch thread on unified-memory laptops can be defeated by OS memory compression on idle pages while consuming RAM and CPU headroom.
- Clearing per-module runtime state inside a context-manager `__exit__` can wipe execution counters before telemetry is read; keep durable profiling counters separate from active tensor state.
