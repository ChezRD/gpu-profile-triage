---
id: xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff
op: e2e.pipeline
technique: host-usm-bias-uncached-2u-ccs0-poison-and-ev-both-event-handoff
bottleneck: coherence-and-sync
hardware: Intel Arc / Xe1 (acm-g10 / DG2; Linux `xe` KMD 7.0 + Level Zero / IGC 26.44)
regime: GPU-to-CPU and CPU-to-GPU mailbox handoff over `zeMemAllocHost` USM under Linux `xe` KMD 7.0 + L0/IGC 26.44 with delayed host writes (`>= 35 ms`)
verdict: ANTI
effect: Touching `zeMemAllocHost` `flags=2u` (`BIAS_UNCACHED`, often mislabeled `WC` while `WC` is `4u`) even read-only stickily poisons `CCS0` 11-32x on atomics and 1.51-2.26x on GEMMs (`+475.1 ms` across 40L prefill), while `0u/1u/4u` serve stale GPU L3 on >=35 ms delayed CPU writes across all 6 CL1.2/2.0/3.0 scopes (even with A64 stateless `fence.ugm.invalidate.tile`); replacing GPU spin-polling with `ev_both` (`flags=0u` + `AppendBarrier(ev_post)` + `zeEventHostSignal(ev_ack)` + `AppendWaitOnEvents`) achieves `RATIO=0.89x` and recovers `-475.1 ms`.
model-scope: any GPU-autonomous, streaming-MoE, or host-mailbox compute runtime on Intel Xe with Linux `xe` KMD
preconditions: runtime allocates host USM with `zeMemAllocHost(..., flags=2u)` or runs GPU spin-wait loops over `0u/1u/4u` host USM for delayed CPU updates on Linux `xe` KMD 7.0 + L0 26.44
failure-modes: permanent process-lifetime 11-32x `CCS0` atomic and 2x GEMM slowdown at nominal `2000 MHz` with `throttle=0`, stale GPU L3 spin deadlocks tripping `xe` `Engine reset`, and `xe CAT error` when reusing in-flight events
---

## Hardware & Mathematical Mechanism

Isolated single-process microbenchmarks and `ocloc disasm` on Intel Arc A750 (`acm-g10` / DG2, Linux `7.0.0-56-generic` `xe` KMD, Level Zero / IGC `26.44.40734.11`, `DMESG_DELTA=0`):

| `zeMemAllocHost` Flag (`ze_api.h`) | Meaning on `xe` KMD 7.0 + 26.44 | EU Read / CPU `memcpy` | `>= 35 ms` Delayed CPU->GPU Spin | Process-Lifetime `CCS0` Poison (`POST/PRE`) |
|---|---|---|---|---|
| `0u` (default) | `BIAS_CACHED` | `11.15` / `9.04 GB/s` | FAIL (`ok=0`, stale GPU L3) | `0.89-1.00x` (clean) |
| `1u` | `BIAS_CACHED` | `11.24` / `9.06 GB/s` | FAIL (`ok=0`, stale GPU L3) | `0.95-1.00x` (clean) |
| `4u` | `BIAS_WRITE_COMBINED` (normalized to cached by `xe`) | `11.24` / `8.99 GB/s` | FAIL (`ok=0`, stale GPU L3) | `0.95-1.00x` (clean) |
| **`2u`** | **`BIAS_UNCACHED`** (often mislabeled `WC`!) | uncached | visible, but poisons `CCS0` | **`11.9-20.0x` microbench (`23.2-31.8x` MoE atomics, `1.51-2.26x` GEMMs)** |

1. **Sticky Process-Lifetime `CCS0` Poison From `flags=2u` (`BIAS_UNCACHED`):** Nine isolated process tests proved that GPU execution touching `2u` in ANY form — atomic (`15.65x`), non-atomic (`12.88x`), without fence (`14.09x`), without host polling (`15.77x`), in-order queue (`13.37x`), OpenCL 3.0 (`12.92x`), without barrier (`11.93x`), or even **read-only GPU spin** (`17.41x`) — permanently degrades `CCS0` atomic/L3 performance for the remainder of the process (`PRE=0.021-0.028 ms -> POST=0.42-0.50 ms`, `14.3-20.0x`), even at `act_freq = 2000 MHz` with `throttle = 0`. Across a 40-layer sparse MoE prefill, this poison slows VRAM routing/scatter atomics `23.2-31.8x` and unrelated dense GEMM / recurrent kernels `1.51-2.26x` (`+475.1 ms` total GPU time, `1.475x`).
2. **Stale GPU L3 on `0u / 1u / 4u` Under `>= 35 ms` Delayed CPU->GPU Writes:** Instantaneous ping-pong tests produce a false positive (`40/40 PASS`) because the CPU writes before the GPU spin pulls `0` into GPU L3. With a realistic `35 ms` CPU write delay on a clean cache line, every OpenCL 1.2/2.0/3.0 polling primitive fails (`ok=0`, `178-335 ns/spin`, `RATIO=0.70-1.00x`) on `0u`, `1u`, and `4u` — including `atomic_cmpxchg`, `atomic_load_explicit(all_svm_devices)`, `atomic_fetch_add_explicit(all_svm_devices)`, `atomic_compare_exchange_strong_explicit`, `memory_scope_all_devices`, `_mm_clflush`, `zeCommandListAppendMemoryRangesBarrier`, and `volatile` + `atomic_work_item_fence(acquire|acq_rel, all_svm_devices)` even with `-cl-intel-greater-than-4GB-buffer-required` where `ocloc disasm` confirms `fence.ugm.invalidate.tile` + `load.ugm.d32x1t.a64.ca.ca` is emitted. Unbounded GPU spinning on stale L3 (`25M-50M` iterations) trips the `xe` preemption watchdog (`Engine reset: engine_class=ccs`).
3. **Zero-Poison `ev_both` Level Zero Event Handoff (`WIN`):**
   - **GPU -> CPU:** kernel writes payload (e.g. `32 B` bitmask) to `flags=0u` host USM followed by `zeCommandListAppendBarrier(ccs, ev_post, 0, nullptr)`; host polls `zeEventHostSynchronize(ev_post, 0) == ZE_RESULT_SUCCESS`.
   - **CPU -> GPU:** host finishes transfer/descriptor update and signals `zeEventHostSignal(ev_ack)` (device-scope signal/wait `0x2u/0x2u`); `CCS0` blocks via `zeCommandListAppendWaitOnEvents(ccs, 1, &ev_ack)`.
   - Verified: `sr=0x0`, `bad=0`, `35 ms` delay + `0.05 ms/round`, **`RATIO=0.89x`** (zero `CCS0` poison), zero EU spin, zero reset risk; live 40-layer prefill dropped GPU time `1,475.2 -> 1,000.1 ms` (`-475.1 ms`).

## Actionable Rule

1. Forbid `ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED` (`2u`) on Linux `xe` KMD + L0 `26.44`; never pass raw numeric flag literals without verifying `ze_api.h` constants.
2. Replace all GPU spin-polling mailboxes on `xe` KMD with **`ev_both`** (`flags=0u` + `AppendBarrier(ev_post)` + `zeEventHostSignal(ev_ack)` + `AppendWaitOnEvents`), using per-slot event rings (`ev[16]`) to avoid resetting in-flight events.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` (flags `HOST_USM_2U_BIAS_UNCACHED` / `AUDIT_XE_HOST_USM_2U_POISON`).
- **Falsifier:** To verify whether a future `xe` KMD / L0 driver fixes `0u`/`4u` coherence or `2u` poison, run an isolated single-process probe checking BOTH (a) a `>= 35 ms` delayed CPU->GPU write after GPU spin start (`ok=1` required) and (b) `PRE` vs `POST` VRAM-atomic timing (`POST/PRE <= 1.05x`).

## Pitfalls

- Mislabelling `flags=2u` as `BIAS_WRITE_COMBINED` (which is `4u`) silently triggers the `11-32x` sticky `CCS0` poison while GPU clocks read a healthy `2000 MHz` with `throttle=0`.
- Validating host-USM coherence with zero-delay ping-pong microbenchmarks hides stale GPU L3 reads that immediately deadlock or time out under real `> 10 ms` host work.
- Reusing a single `ze_event_handle_t` via `zeEventHostReset` while still referenced in flight triggers `xe CAT error`.

## Related Recipes

- [xe1-resident-mailbox-volatile-fence-ccs0-bcs0-and-hangcheck](xe1-resident-mailbox-volatile-fence-ccs0-bcs0-and-hangcheck.md)
- [xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology](xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology.md)
- [xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock](xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock.md)
- [static-short-lock-mapped-flag-and-graph-lease-clobber](../pipeline-autonomy/static-short-lock-mapped-flag-and-graph-lease-clobber.md)
