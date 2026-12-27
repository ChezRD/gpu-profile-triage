# `cuda-graph-node-priority-and-busy-spin-utilization-illusion`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Instantiating multi-branch CUDA Graphs with `cudaGraphInstantiateFlagUseNodePriority` preserves stream priorities (`low=0, high=-5` on `sm_89`), cutting a latency-critical serial branch's completion time **`3.13×`** (`2.323 -> 0.743 ms`) while sharing the GPU with a wide low-priority bandwidth kernel (`-2.5%` graph makespan); conversely, a **single-CTA 0-FLOP spin-poll kernel reports `nvidia-smi utilization.gpu = 100%`**, making `nvidia-smi` utilization a dangerous false proxy when evaluating overlap or cross-stream polling!

## Mechanism & Math
1. **`WIN`: Preserving critical-path stream priorities inside CUDA Graphs:**
   - Query `cudaDeviceGetStreamPriorityRange(&low, &high)` (`low = 0, high = -5` on RTX 4060 Ti `sm_89`).
   - When a decode layer forks into a **wide background branch** (e.g., shared-expert GEMV saturating all 34 SMs) and a **latency-critical serial branch** (e.g., GDN gate projections or sparse-attention indexer feeding downstream routing), running both at equal priority forces the critical chain to queue behind the wide kernel (`2.323 ms` critical completion).
   - Capturing the critical branch on a `high`-priority stream (`-5`) and the background branch on a `low`-priority stream (`0`) — and instantiating with **`cudaGraphInstantiateFlagUseNodePriority`** (default `flags = 0` **silently discards** stream priorities!) — lets the hardware GigaThread scheduler preempt CTA issue in favor of the critical chain (**`0.743 ms` = `3.13×` earlier completion**!).
2. **`ANTI #1`: `nvidia-smi utilization.gpu = 100%` busy-spin illusion:**
   - `nvidia-smi --query-gpu=utilization.gpu` measures the fraction of time *at least one* SM has *any* active warp scheduled — NOT SM occupancy or FLOP throughput!
   - Launching a single 1-CTA (`32`-thread) kernel doing `while (!flag) __nanosleep(200);` (`0` FLOPs, `1/34` SMs) pegs **`nvidia-smi utilization.gpu = 100%`**. Naive pipeline batching or spin-wait overlap can raise reported GPU utilization from `50% -> 95%` while actually **regressing E2E throughput (`-15%`)** due to cache thrashing and scheduling contention.
3. **`ANTI #2`: Memory-ordering bugs in cross-stream sentinel polling (`st.release.gpu` + `ld.relaxed.gpu`):**
   - Pairing a producer's `st.release.gpu.global.v4.u32` (self-rearming `0xFFFFFFFF` sentinel) with a consumer's **`ld.relaxed.gpu.global.v4.u32`** (instead of **`ld.acquire.gpu.global.v4.u32`**) violates PTX release-acquire ordering! Worse, having only `tid == 0` poll a sentinel while other CTA threads read payload buffers after `__syncthreads()` without an acquire-scope fence exposes stale L1 data across CTAs.
   - Use `ld.acquire.gpu` (for GPU-GPU) or `ld.acquire.sys.global.u32` (for host-mapped doorbells) rather than `ld.relaxed` or redundant `__threadfence_system()` loops, and strictly cap consumer polling CTAs below `sm_count` so producer CTAs can always launch (preventing persistent CTA deadlock on `sm_89`).

## Actionable Rule
1. Whenever a CUDA Graph executes concurrent wide-background and narrow-critical branches, check `high < low` via `cudaDeviceGetStreamPriorityRange`, capture on priority-differentiated streams, and pass **`cudaGraphInstantiateFlagUseNodePriority`** to `cudaGraphInstantiateWithFlags`.
2. **Never** use `nvidia-smi utilization.gpu` to judge kernel overlap or pipeline speedup when any persistent/sentinel/doorbell polling kernel is active; measure wall-clock throughput (`tok/s`) and `nsys` / `ncu` active-compute time (`sm__throughput`).
3. Always pair `st.release.gpu` / `st.release.sys` with matching **`ld.acquire.gpu` / `ld.acquire.sys`** (never `ld.relaxed`), and cap concurrent polling grid sizes strictly below `sm_count`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, CUDA 13.5):**
  - `cudaDeviceGetStreamPriorityRange`: `low = 0, high = -5`.
  - Forked concurrent workload (`1,024`-CTA wide `256 MiB` BW kernel + `8`-kernel `34`-CTA critical chain):
    - Equal priority: critical chain = `2.323 ms`, total = `2.358 ms`.
    - `high (-5)` vs `low (0)`: critical chain = **`0.743 ms` (`3.13×` faster completion!)**, total = `2.392 ms`.
    - Captured CUDA Graph (`flags = 0` vs `cudaGraphInstantiateFlagUseNodePriority`): `2.498 -> 2.436 ms` (`-2.5%` makespan).
  - Busy-spin utilization test: `k_spin_ld_acq_sys<<<1, 32>>>` (`0` FLOPs, `1` warp on `1/34` SMs) -> **`nvidia-smi utilization.gpu = 100%`**.
  - Concurrent PCIe H2D DMA (`10 × 128 MiB`) alongside 1-CTA spin kernel (`__nanosleep(200)`): `clean = 13.27 GB/s`, `spin_threadfence_sys = 13.38 GB/s`, `spin_ld_acq_sys = 13.34 GB/s` (1-CTA `200 ns` spin does not degrade RTX 4060 Ti PCIe H2D BW, though `ld.acquire.sys` remains cleaner and avoids unnecessary full-L2 write-drain fences).
- **Falsifier:** If `cudaDeviceGetStreamPriorityRange` returns `low == high == 0` (some virtualized/older GPUs) or the graph has no concurrent branches, `cudaGraphInstantiateFlagUseNodePriority` is a clean no-op.

## Pitfalls
- Passing `cudaGraphInstantiate` (legacy API without `WithFlags`) silently drops node priorities even when captured on high-priority streams.
- **Ada (`sm_89`) bitwise repeatability trap:** With `cudaGraphInstantiateFlagUseNodePriority`, concurrent multi-stream graph branches can perturb cross-branch scheduling/accumulation order across repeated runs and emit **different greedy logits** on Ada (`sm_89`); re-instantiating the exact same graph with `flags = 0` restores `100%` bitwise repeatability. Keep `UseNodePriority` strictly off in deterministic/reproducible inference modes or whenever concurrent branches touch shared reduction/merge state!
- On `sm_89` (34 SMs), launching a `34`-CTA polling consumer on `stream_b` before its producer launches on `stream_a` permanently deadlocks the GPU; always cap polling grids at `<= sm_count - producer_min_ctas` or launch producer first!
