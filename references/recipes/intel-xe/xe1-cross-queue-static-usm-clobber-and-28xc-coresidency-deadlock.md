---
id: xe1-cross-queue-static-usm-clobber-and-28xc-coresidency-deadlock
op: e2e.verification
technique: per-stream-owned-usm-isolation-and-dg2-coresidency-cap
bottleneck: coherence-and-sync
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, 7 slices x 4 DSS = 28 Xe-cores, xe KMD 7.0, Level Zero 26.44)
regime: multi-thread/multi-queue Level Zero runtimes sharing `static` `HOST_USM` flags, and persistent/cooperative kernels relying on cross-workgroup atomic barriers
verdict: ANTI
effect: Sharing a `static` `HOST_USM` flag behind a short enqueue mutex clobbers `99/100` (`99.0%`) concurrent checks while per-stream owned `HOST_USM` has `0/100` (`0.0%`); cross-WG barrier grids deadlock at `n_wgs = 225` (`212/225` passed, `398.67 ms`) for `0 B` SLM (`WGS=256`, cap `224 = 28 x 8`) and at `n_wgs = 33` (`32/33` passed, `254.38 ms`) for `64 KiB` SLM (`SIMD16`) due to uneven workgroup distribution on harvested 28-of-32-XC DG2 silicon.
model-scope: any multi-queue Level Zero / SYCL / OpenCL runtime or persistent-grid GPU kernel on Intel Arc DG2
preconditions: host runtime keeps mutable file/function-scope `static` `zeMemAllocHost`/`zeMemAllocDevice`/`cl_mem` handles shared across concurrent queues, or a GPU kernel spins on a cross-workgroup global counter without capping `n_wgs` to hardware co-residency
failure-modes: 99% silent flag/result clobbering invisible to Level Zero validation layers (`ZE_ENABLE_VALIDATION_LAYER=1`); silent GPU deadlock / hang (`xe` reset or timeout) when launching `> 224` WGs (`0 B` SLM) or `> 32` WGs (`64 KiB` SLM) with inter-WG barriers on Arc A750
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, `numSlices=7`, `numSubslicesPerSlice=4` -> `28` Xe-cores, `16` EUs/DSS, `8` threads/EU, `xe` KMD `7.0`, Level Zero `26.44`, `DMESG_DELTA=0` via bounded `max_spin`)**:

| Hazard Class | Configuration | Observed Live Silicon Failure | Safe Configuration Result |
|---|---|---|---|
| Short-lock shared `static` `HOST_USM` flag | 2 host threads, mutex around `*f=0; AppendLaunch`, sync+read outside lock | **`99/100` clobbers (`99.0%`)**, `0` L0 validation errors | Per-stream owned `HOST_USM`: **`0/100` (`0.0%`)** |
| Inter-WG barrier, `0 B` SLM, `WGS=256` | `barrier(CLK_LOCAL_MEM_FENCE)` holds all threads alive | `n_wgs=224`: `224/224` (`0.01 ms`); **`n_wgs=225`: `212/225` DEADLOCK (`398.67 ms`)**; `256`: `224/256` (`398.08 ms`) | Cap `n_wgs <= 224` (`28 x 8` WGs/XC) |
| Inter-WG barrier, `64 KiB` SLM, `WGS=256`, `SIMD16` | `slm[16384]` (`slm_size=65536`), all threads held alive | `n_wgs=32`: `32/32` (`0.01 ms`); **`n_wgs=33`: `32/33` DEADLOCK (`254.38 ms`)**; `48`: `44/48`; `56`: `48/56`; `57`: `49/57` | Cap `n_wgs <= 28` (`1` WG/XC conservative) or `<= 32` |

1. **Short-Lock Shared `static` `HOST_USM` Clobber (`99%` Silent Corruption):** Holding `std::mutex` only around `*flag = 0; zeEventHostReset; zeCommandListAppendLaunchKernel(...)` releases the lock before `zeEventHostSynchronize` and host readback. A concurrent thread using a second immediate command list overwrites `*flag` with `0` or its own completion payload before the first thread reads it. Neither `ZE_ENABLE_VALIDATION_LAYER=1` nor `ZE_ENABLE_PARAMETER_VALIDATION=1` detects cross-queue pointer aliasing.
2. **Co-Residency Cap on `0 B` SLM (`224 -> 225` Cliff):** With `WGS=256` and an active workgroup barrier preventing early subgroup retirement, each of the `28` Xe-cores hosts at most `8` resident workgroups (`28 x 8 = 224` WGs). Launching `225` WGs queues the 225th WG behind already-spinning WGs, creating an unbreakable inter-WG deadlock (caught safely here only because of `max_spin`). Note that if non-leader subgroups exit before the barrier, freed slots mask the bug in toy tests — real kernels with post-barrier work deadlock immediately.
3. **Harvested DG2-512 (`28` of `32` Xe-Cores) Uneven Dispatch at `64 KiB` SLM (`32 -> 33` Cliff):** Although each DG2 Xe-core has `128 KiB` combined L1/SLM (`2 x 64 KiB` theoretical = `56` WGs across `28` Xe-cores), live silicon shows `n_wgs = 32` passes (`32/32`, `0.01 ms`) while **`n_wgs = 33` deadlocks (`32/33`, `1` WG stuck)**, `48` leaves `4` stuck (`44/48`), and `56` leaves `8` stuck (`48/56`). Because Arc A750 is a harvested 7-of-8-slice DG2-512 part, hardware workgroup distribution places a 3rd `64 KiB` WG onto an overloaded DSS before all 28 DSSes reach 2 WGs. Never assume flat `28 x 2 = 56` co-residency at `64 KiB` SLM.

## Actionable Rule

1. Forbid mutable file-scope or function-local `static` `HOST_USM` / `DEVICE_USM` / `cl_mem` / `sycl::buffer` handles shared across concurrent queues or threads; allocate per-stream/per-context owned slots or RAII-leased ring entries whose lifetime strictly outlives `zeEventHostSynchronize`.
2. Never assume unbounded cross-WG forward progress on Xe1: cap any persistent/cooperative grid that performs inter-WG synchronization to `n_wgs <= num_xe_cores` (conservative `<= 28` for `64 KiB` SLM, `<= 224` for `0 B` SLM at `WGS=256` on A750), or replace inter-WG spins with two-pass deterministic split-K / L0 event barriers.
3. Audit host runtime sources with `gpu_diag.py xe-audit --src-dir <src>` (`AUDIT_XE_STATIC_SHARED_USM`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>`: `STATIC_SHARED_USM_HANDLE` (`AUDIT_XE_STATIC_SHARED_USM`) must report `0` mutable `static` USM/CL handle hits (while exempting `static const`, `static constexpr`, and `thread_local`).
- Run a two-thread concurrent immediate-command-list canary test checking `0/100` clobbers and `DMESG_DELTA=0`.
- For any persistent grid kernel, run a bounded `max_spin` co-residency canary with `barrier(CLK_LOCAL_MEM_FENCE)` after the spin confirming `passed == n_wgs` in `< 1 ms`.
- **Falsifier:** Immutable `static const` / `static constexpr` lookup tables, `thread_local` scratch handles, and read-only compiled `ze_module_handle_t` caches hold no shared mutable per-launch state and are exempt.

## Pitfalls

- Omitting `barrier(CLK_LOCAL_MEM_FENCE)` after `if (lid == 0)` in a co-residency probe allows non-leader subgroups to exit early and free thread slots, falsely passing `n_wgs = 256` when real kernels deadlock at `225`.
- Testing two concurrent threads with no post-event read window on the same serialized `CCS0` ordinal can hide a shared-`static` `HOST_USM` race in unit tests that fails `99%` of the time under real host scheduling jitter.

## Related Recipes

- [xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes](xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes.md)
- [xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap](xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap.md)
- [static-short-lock-mapped-flag-and-graph-lease-clobber](../pipeline-autonomy/static-short-lock-mapped-flag-and-graph-lease-clobber.md)
- [inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix](../cuda-microarch/inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix.md)
