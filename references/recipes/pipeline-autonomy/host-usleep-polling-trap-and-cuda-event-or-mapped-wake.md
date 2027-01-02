# `host-usleep-polling-trap-and-cuda-event-or-mapped-wake`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `host-sync`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `core`
- **Hook:** Using `usleep(50)` / `std::this_thread::sleep_for(100us)` host polling loops on mapped memory or CUDA events can still pass `nsys` `0 H2D` / `<1%` GPU idle checks while injecting `50–15,600 us` wakeup jitter and masking `185–397 ms` P8 idle clock-ramp bubbles.

## Mechanism & Math
A timeline profiler (`nsys`) measuring GPU busy vs idle within active execution windows can report `0 H2D` copies and `~0.6%` intra-step GPU idle even when the host runtime still executes a CPU polling/sleep loop (`while (!*h_done) { usleep(50); }` or `cudaEventQuery` + `sleep_for(100 us)`). This pattern fails in two ways:
1. **OS timer-tick amplification & wakeup latency:** On Linux, `usleep(50)` adds `50–120 us` scheduling jitter per token/watchdog miss; on Windows without raised timer resolution, `sleep_for(100 us)` stalls until the next **15.6 ms** OS timer tick (`156x` larger than requested!).
2. **Hidden inter-turn idle & P8 clock-droop gap (`185–397 ms`):** Host polling/teardown between requests or before decode lets the GPU drop to `P8` idle clocks if clocks are not locked (`nvidia-smi -lgc`). Measured cold-idle vs warm-clock startup shows `~391–397 ms` first-token startup (slow ramping clocks for ~2s) vs `~65 ms` when clocks stay warm (`185–330 ms` GPU idle tax).

## Actionable Rule
1. Remove all `usleep`, `nanosleep`, `std::this_thread::sleep_for`, and `sched_yield` loops from CUDA host wait paths (`AUDIT_HOST_POLLING_LOOP`).
2. Replace host polling with **GPU-side autonomous loops** (CUDA Graph Conditional `WHILE`), **SM-free GPU Command-Processor doorbells** (`cuStreamWriteValue32/64` + `cuStreamWaitValue32/64` on `cudaHostAllocMapped` / `cuMemHostRegister`, `2.99–6.14 us/rt`, `0` SM threads, `0` CUDA calls on detached CPU workers), or **`0%`-spin `cuLaunchHostFunc_v2(..., CU_HOST_TASK_SPINWAIT)` + `futex_wake`** (`2.69 us/pair`, `18.64 us/rt` full mailbox, `0.3%` idle CPU — `11.4x` faster than legacy `cudaLaunchHostFunc` v1 `30.61 us`; see [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)). Use blocking `cudaEventSynchronize` (`cudaEventBlockingSync`) only for coarse async host retirement, never `usleep` loops.
3. Eliminate inter-phase idle gaps before decode by pinning clocks (`lgc`) during benchmarks and pre-staging/pre-warming decode graphs before reading final prefill tokens.

## Verification & Falsifier
- Source AST audit (`gpu_diag.py` `AUDIT_HOST_POLLING_LOOP`): zero matches for `\b(usleep|nanosleep|sleep_for|sched_yield|this_thread::yield)\s*\(` in CUDA host runtime files.
- `nsys` trace: verify `0` inter-round GPU idle gaps `> 1 ms` between prefill/draft/decode transitions and `0` host-spin poll intervals.
- **Falsifier:** A watchdog thread with a long `> 10 ms` spin-before-sleep deadline purely for deadlock recovery (`el > 60s`) must use blocking `cudaEventSynchronize` or a dedicated condition-variable/event timeout — never a `usleep(50)` hot-path completion loop.

## Pitfalls
- Passing `nsys` `0 H2D` + `< 1%` idle inside a single captured step does **not** certify true zero-CPU-polling autonomy; always pair `nsys` with source-level `AUDIT_HOST_POLLING_LOOP` and end-to-end inter-step `nsys` gap inspection.
- Launching a background GPU busy-wait "keep-warm" kernel (`kw_warm`) wastes `~165 W` idle power on desktop cards and delays cooperative megakernel launches if its mapped stop flag races; pin clocks explicitly during controlled benchmarks instead.
