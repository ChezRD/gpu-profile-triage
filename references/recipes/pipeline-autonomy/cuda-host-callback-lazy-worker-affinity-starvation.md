# `cuda-host-callback-lazy-worker-affinity-starvation`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `host-sync`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Pinning the host decode thread to one CPU (`sched_setaffinity`) *before* the first `cudaLaunchHostFunc` causes CUDA's lazy internal callback worker thread to inherit that single-CPU mask, causing `200–943 us` preemption spikes (`943.05 us` max on Linux `sm_89`); replacing `cudaLaunchHostFunc` signaling with a stream-ordered 4-byte pinned `cudaMemcpyAsync` D2H flag cuts median handshake latency `2.9–5.2×` (`16.63–30.05 us -> 5.76 us`) and max tail latency `21–84×` (`238.9–943.1 us -> 11.18 us`).

## Mechanism & Math
1. **Lazy worker thread affinity inheritance:** On Linux, the CUDA runtime spawns its internal host-callback worker thread lazily on the **first** `cudaLaunchHostFunc` / `cudaStreamAddCallback` call. Because `pthread_create` inherits the calling thread's `sched_setaffinity` mask, pinning the decode thread to a single logical CPU (e.g., CPU 0) before warming up host callbacks forces both the busy-spinning decode thread and CUDA's callback thread onto the **exact same core**. Whenever the decode thread spins waiting for the callback's atomic flag, the callback worker cannot execute until the Linux CFS scheduler tick preempts the spinner (~`0.5–1.0 ms`), stalling every subsequent stream operation behind the callback.
2. **Thread-pool wakeup tax even after warmup:** Even when the callback thread is spawned before pinning so it runs on a different core, `cudaLaunchHostFunc` still incurs driver interrupt + futex/thread-wakeup latency (`~16–30 us` median, `~240 us` p99 tail) compared to a stream-ordered 4-byte PCIe DMA write into host-pinned memory (`cudaMemcpyAsync(h_flag, d_flag, 4, D2H, stream)`), which writes directly over PCIe into coherent host RAM without waking any CUDA driver worker thread (`~5–7 us` end-to-end).

## Actionable Rule
1. **Prefer GPU Command-Processor Stream MemOps v2 or 4B pinned D2H over legacy `cudaLaunchHostFunc` on hot decode/verify paths:** For bidirectional GPU↔CPU mailboxes with `0` SM threads and CUDA-detached CPU workers, use Driver API `cuStreamWriteValue/WaitValue` (+ `BatchMemOpNode`) on mapped pinned RAM (see [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)); if Driver API MemOps are unavailable, write a monotonic sequence integer via a stream-ordered 4-byte `cudaMemcpyAsync(h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream)` and poll an atomic load on the host (`5.8 us` median, `11.2 us` max, zero callback thread involvement).
2. **If a CUDA host callback is required (e.g., `0%`-spin OS wake via `futex`/`eventfd`):** On CUDA 13.5+, upgrade from legacy `cudaLaunchHostFunc` to **`cuLaunchHostFunc_v2(..., CU_HOST_TASK_SPINWAIT)`** on a side notify stream (see canonical benchmarks in [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)), and **always execute one no-op warmup callback + `cudaStreamSynchronize` BEFORE calling `sched_setaffinity`** on the main decode thread so the lazily spawned callback thread never inherits a single-CPU mask; periodically sweep `/proc/self/task` to keep helper threads off pinned hot cores.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, CUDA 13.5, Linux, 3 separate processes, 200 handshakes each after 10 warmup):**
  - `(A) sched_setaffinity(CPU 0) -> cudaLaunchHostFunc + busy-spin`: `median = 16.63 us`, `p95 = 40.25 us`, **`max = 943.05 us`** (near-1 ms CFS preemption spike).
  - `(B) warmup cudaLaunchHostFunc + sync -> sched_setaffinity(CPU 0)`: `median = 30.05 us`, `p95 = 51.41 us`, `max = 238.91 us`.
  - `(C) sched_setaffinity(CPU 0) -> 4B pinned cudaMemcpyAsync D2H + busy-spin`: **`median = 5.76 us`**, **`p95 = 6.83 us`**, **`max = 11.18 us`** (**`2.9–5.2×` lower median, `21–84×` lower max tail**).
  - For CUDA 13.5 `cuLaunchHostFunc_v2(CU_HOST_TASK_SPINWAIT)` and Command-Processor `cuStreamWriteValue/WaitValue` numbers on `sm_89`, see [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md).
- **Falsifier:** On multi-core unpinned host threads with `cudaLaunchHostFunc` invoked only once per multi-millisecond batch (`>= 5 ms`), the `16–30 us` callback overhead is `< 0.6%` of step time and does not dominate wall clock.

## Pitfalls
- Calling `cudaLaunchHostFunc` inside a single-CPU cgroup (`taskset -c 0`) reproduces the `~1 ms` starvation even with pre-pinning warmup because no second CPU exists for the worker thread.
- Never busy-spin on a pinned flag without a bounded timeout or `pause` (`_mm_pause()` on x86) when sharing SMT siblings with CPU MoE worker threads.
