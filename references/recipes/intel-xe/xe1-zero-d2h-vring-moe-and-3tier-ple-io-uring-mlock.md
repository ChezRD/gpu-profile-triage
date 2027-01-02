---
id: xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock
op: e2e.pipeline
technique: zero-d2h-vram-staging-ring-3tier-mlock-io-uring-and-sync-free-wrappers
bottleneck: io-bandwidth
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 8 GiB VRAM, 15 GiB RAM, SATA SSD; generalizes to consumer VRAM-capped GPUs)
regime: out-of-core 35B+ sparse MoE prefill and speculative decode with multi-GB token-indexed embedding tables on VRAM/RAM-constrained consumer hosts
verdict: WIN
effect: Replacing D2H evictions with static VRAM + read-only RAM complement + 2-half `ev_free`-gated VRAM staging ring (hybrid `CPU 3T || fused_eu_h2d`), replacing `mmap` with 3-tier token lookup (`T0` GPU shadow + preloaded `mlock()` `T1` RAM slab + 4K-coalesced `io_uring O_DIRECT` `T2`, `3,045 -> 11 ms`, `277x`), and removing hot-path wrapper syncs/lazy JIT lifts ~2.4K prefill `265.9 -> 1,885.4 tok/s` (`7.09x`) and speculative decode `40.85 -> 96.56 tok/s` (`2.36x`, `96.0%` acceptance); forbid unordered command lists with drafters (`96% -> 1.5%`) and shared-pool no-demote (`+1.04-2.4 GB` SSD re-reads).
model-scope: any out-of-core sparse MoE or large-table embedding inference runtime on VRAM-constrained consumer GPUs
preconditions: model experts exceed VRAM (`8 GiB`) and/or multi-GB token-indexed embedding tables compete with RAM expert tiers under `15-32 GiB` host RAM
failure-modes: wasted `9.3 GB` D2H eviction traffic, `812-1,930 ms` OS swap spikes on unpinned `T1` RAM slabs, `+1.04-2.4 GB` SSD re-reads from shared-pool no-demote without a full RAM complement, `107+ ms` hidden wrapper syncs + `1,925 ms` cold JIT bubbles, and `96% -> 1.5%` or `48.1%` draft-acceptance collapse from unordered lists or in-flight residency-bit clears
---

## Hardware & Mathematical Mechanism

End-to-end verified on a 40-layer, 256-expert (`top-8`) sparse MoE model with an `11.5 GB` token-indexed embedding table running on `8 GiB` VRAM (Intel Arc A750), `15 GiB` host RAM, and SATA SSD (lifting ~2.4K-token prefill **`265.9 -> 1,721.6 tok/s` (`6.47x`)** with `CPU 3T` and **`1,885.4 tok/s` (`7.09x`)** with hybrid `CPU 3T || fused_eu_h2d`, plus speculative decode **`40.85 -> 96.56 tok/s` (`2.36x`, `100%` hit, `96.0%` draft acceptance, bit-exact)**):

| Subsystem / Failure Mode | Baseline / Broken Behavior | Verified Fix & Quantified Impact |
|---|---|---|
| Expert tiering (`VRAM` + `RAM`) | Dynamic VRAM<->RAM swaps incur `9.3 GB` D2H traffic; shared-pool no-demote adds `+1.04-2.4 GB` SSD re-reads (`2,674 -> 4,051 ms`) | Static VRAM (`1,950` hot experts, `~81%` token hit) + read-only pinned RAM complement (`8,290` experts = `Experts \ VRAM`) + 2-half `515 MiB` (`2 x 180`) staging ring with lookahead `h(l)->router(l+1)` (`81.3%` recall) -> **`0` D2H, `0` host-USM overflow, `0` SSD fallbacks** |
| Multi-GB token-indexed table (`11.5 GB`) | `mmap` thrashing (`3,045 ms`); lazy `T1` load (`491 ms` first-forward stall); unpinned `T1` swaps out (`0.7 -> 812-1,930 ms`); duplicate loader loads `3x` | **`T0`** GPU shadow (`<= 19 MiB`) + preloaded **`mlock()` `T1`** RAM slab (`81-128 MiB`, loaded `1x`) + `4 KiB`-coalesced **`io_uring O_DIRECT QD=64` `T2`** (`-39.9%` vs MT `pread`, `0` OS page-cache eviction; disable buffered `read_ahead`) -> **`3,045 -> 11 ms` (`277x`)** |
| Hidden OpenCL-over-L0 wrapper syncs & lazy JIT | `> 4 MiB` writes, `clEnqueueFillBuffer`, and `2`-slot `CL_MEM_COPY_HOST_PTR` bounce rings stall `107+ ms`; lazy L0 JIT adds `1,925 ms` | Replace fills with `zeCommandListAppendMemoryFill`, chunk async writes in `4 MiB` slices (`107.2 -> 8.2 ms` gap, `-27.2 ms` outside layer loop), hoist all JIT & self-tests into init |
| Unordered CL + speculative drafter (`ANTI`) | Breaks inter-kernel dependencies silently | Draft acceptance collapses **`96.0% -> 1.5%`** (`13.96 tok/s`); keep `in-order` lists when drafter is active |
| Async residency-bit clear during D2H (`ANTI`) | Victim cleared before D2H swap retires | Autonomous routing drops active experts (`96.0% -> 48.1%` acceptance); restrict async decode promotion to zero-D2H swaps |

1. **Zero-D2H Complement Invariant:** Eliminating D2H evictions is only lossless when host RAM holds the complete complement `Experts \ VRAM` read-only. Disabling demotion on a shared multi-layer VRAM pool without a complete RAM complement silently evicts unvisited layers' VRAM-only experts back to SSD.
2. **OS Page-Cache Isolation:** When pinned expert buffers consume `> 70%` of host RAM, unpinned hot RAM slabs (`T1`) are aggressively swapped out by the kernel, and buffered `read_ahead` on `T2` evicts warm pages. Pairing `mlock()` on `T1` with `O_DIRECT` + `read_ahead=0` on `T2` guarantees `< 1 ms` `T1` lookups with `0` major faults.

## Actionable Rule

1. Eliminate D2H evictions on VRAM-constrained MoE prefill using `static VRAM + read-only RAM complement + 2-half VRAM staging ring`. Prefer event-free GPU Command Streamer / Command Processor memory doorbells so CPU prefetchers stay decoupled from runtime events (`zexCommandListAppendWriteToMemory`/`WaitOnMemory` on Xe1 `L0 26.44+` with `ev_both` fallback; `cuStreamWriteValue`/`WaitValue` or `cuLaunchHostFunc_v2(SPINWAIT)` + `futex` on CUDA `sm_89` — see [xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy](xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy.md) and [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)).
2. Replace `mmap` on multi-GB token tables with `T0 GPU shadow + preloaded mlock() T1 RAM slab (loaded 1x) + 4K-coalesced io_uring O_DIRECT T2` with buffered `read_ahead` disabled.
3. Audit every hot-path runtime wrapper (`clEnqueueWriteBuffer`, `clEnqueueFillBuffer`, `clCreateBuffer(CL_MEM_COPY_HOST_PTR)`) for hidden host syncs and hoist all JIT compilation and self-tests into engine initialization.
4. Keep `in-order` command lists whenever a speculative drafter is active, and forbid clearing residency bits while a D2H copy is in flight.

## Verification & Falsifier

- Verify `0` SSD fallbacks, `0` host-USM overflows, `T1` lookup `< 1 ms` (`0` major page faults / swap-ins), `1x` `T1` load, and `0` host-blocking sync calls inside layer execution via lightweight `ze_event` per-kernel gap profiling.
- Verify bit-exact greedy parity (`KL = 0`, `argmax = 100%`) and speculative acceptance (`>= 95%`) after any command-list or promotion change.
- **Falsifier:** If host RAM is too small to hold `Experts \ VRAM` alongside `mlock()`ed `T1`, keep D2H demotion enabled (never enable shared-pool no-demote without a full RAM complement).

## Pitfalls

- Omitting `mlock()` on an `81-128 MiB` hot RAM slab causes silent `800-1,930 ms` OS swap spikes whenever pinned expert buffers approach `> 70%` of physical RAM.
- Enabling `O_DIRECT` on `T2` while leaving buffered `read_ahead` active re-pollutes the OS page cache and re-triggers RAM-tier eviction.
- Allowing unordered L0 command lists alongside a speculative drafter appears to run without errors while silently destroying acceptance rate (`96% -> 1.5%`).

## Related Recipes

- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology](xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology.md)
- [xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h](xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h.md)
- [xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes](xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes.md)
- [xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap](xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap.md)
- [copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover](../moe-distributed/copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover.md)
- [xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy](xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy.md)
- [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)
