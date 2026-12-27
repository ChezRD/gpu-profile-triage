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
1. **Prefer stream-ordered pinned D2H flags over `cudaLaunchHostFunc` on hot decode/verify paths:** Write a monotonic sequence integer via a 4-byte `cudaMemcpyAsync(h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream)` (or GPU `st.release.sys` to mapped pinned memory) and poll `*(volatile int*)h_flag` / atomic load on the host. Zero driver callback thread involvement, lowest median (`5.8 us`) and tightest tail (`11.2 us`).
2. **If `cudaLaunchHostFunc` is unavoidable:** Always execute one no-op `cudaLaunchHostFunc` + `cudaStreamSynchronize` **before** calling `sched_setaffinity` on the main decode thread, and periodically sweep `/proc/self/task` to move non-worker helper/driver threads off pinned hot cores.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, CUDA 13.5, Linux, 3 separate processes, 200 handshakes each after 10 warmup):**
  - `(A) sched_setaffinity(CPU 0) -> cudaLaunchHostFunc + busy-spin`: `median = 16.63 us`, `p95 = 40.25 us`, **`max = 943.05 us`** (near-1 ms CFS preemption spike).
  - `(B) warmup cudaLaunchHostFunc + sync -> sched_setaffinity(CPU 0)`: `median = 30.05 us`, `p95 = 51.41 us`, `max = 238.91 us`.
  - `(C) sched_setaffinity(CPU 0) -> 4B pinned cudaMemcpyAsync D2H + busy-spin`: **`median = 5.76 us`**, **`p95 = 6.83 us`**, **`max = 11.18 us`** (**`2.9–5.2×` lower median, `21–84×` lower max tail**).
- **Falsifier:** On multi-core unpinned host threads with `cudaLaunchHostFunc` invoked only once per multi-millisecond batch (`>= 5 ms`), the `16–30 us` callback overhead is `< 0.6%` of step time and does not dominate wall clock.

## Pitfalls
- Calling `cudaLaunchHostFunc` inside a single-CPU cgroup (`taskset -c 0`) reproduces the `~1 ms` starvation even with pre-pinning warmup because no second CPU exists for the worker thread.
- Never busy-spin on a pinned flag without a bounded timeout or `pause` (`_mm_pause()` on x86) when sharing SMT siblings with CPU MoE worker threads.
