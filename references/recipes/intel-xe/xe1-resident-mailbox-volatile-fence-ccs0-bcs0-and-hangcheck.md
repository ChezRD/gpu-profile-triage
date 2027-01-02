---
id: xe1-resident-mailbox-volatile-fence-ccs0-bcs0-and-hangcheck
op: e2e.pipeline
technique: volatile-a64-system-fence-mailbox-imm-cl-and-ccs0-hangcheck-bounds
bottleneck: host-sync
hardware: Intel Arc / Xe1 (acm-g10 / DG2; Linux `i915` vs `xe` KMD 7.0 + L0/IGC 26.44)
regime: SPSC GPU-CPU host-USM mailbox round-trips without PCIe AtomicOps, resident `CCS0` kernels, and Level Zero immediate command lists
verdict: CONDITIONAL
effect: Under Linux `i915` without PCIe AtomicOps, 64 B-padded `volatile` A64 host-USM loads/stores + `memory_scope_all_svm_devices` fences achieve `3.23-4.27 us` SPSC RTT (`200/200 PASS`) whereas `atomic_load(system)` lowers to `atomic_or.ugm` and deadlocks; avoiding CPU RMW on `BIAS_UNCACHED` avoids a `2.4x` host slowdown, keeping `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` eliminates `82K-94K` `EventReset` storms (`> 500 ms`), and chunking resident `CCS0` epochs `< 2-3 s` avoids `i915` hangcheck (on `xe` KMD 7.0, switch to `ev_both`).
model-scope: any persistent-kernel, decode-loop, or host-coordinated compute runtime on Intel Arc DG2 (OpenCL / SYCL / Level Zero)
preconditions: runtime coordinates CPU and GPU via host-USM mailbox or resident `CCS0` kernels on hosts lacking PCIe AtomicOps, or overrides Level Zero immediate command-list mode
failure-modes: GPU hang (`i915 GPU HANG` / `UR_RESULT_ERROR_DEVICE_LOST`) from `atomic_or.ugm.d32.a64` on host USM, `2.4x` CPU latency from `+=` RMW on `BIAS_UNCACHED`, `> 500 ms` `EventReset` storms with `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `CCS0` starvation of secondary queues, and `~10 s` `i915` hangcheck context resets
---

## Hardware & Mathematical Mechanism

Verified on live Intel Arc A750 (`acm-g10` / DG2, Linux `i915`, Level Zero / IGC `26.44`) via `ocloc disasm` and live round-trip benchmarks:

| Mechanism / Trap | Hardware / Driver Behavior | Verified Measurement |
|---|---|---|
| `atomic_ref::load(acquire, system)` / `atomic_load_explicit(all_svm_devices)` | IGC lowers to RMW **`atomic_or.ugm.d32.a64`** | Deadlocks (`i915 GPU HANG` / `DEVICE_LOST`) on hosts without PCIe AtomicOps |
| 64 B-padded `volatile` A64 + `atomic_work_item_fence(all_svm_devices)` (`i915`, `BIAS_CACHED`) | Emits `load/store.ugm.d32.a64` + `fence.ugm.{evict,invalidate}.tile` | **`200/200 PASS`**, `min=3.23 us`, **`p50=4.27 us`**, `p95=4.50 us`, launch-to-alive `121 us` |
| CPU `+=` RMW directly in `BIAS_UNCACHED` host USM | Uncached read-modify-write over DDR4 | **`2.4x`** host latency penalty vs cached accumulation + single `memcpy` |
| `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` (classic L0 CLs) | Emits `81,957-94,227` `zeCommandListAppendEventReset` ops | `76.7-89.0 ms` GPU + **`515-530 ms`** host `ExecuteCommandLists` overhead |
| Single `CCS0` (`ord=0`) monopolization + `i915` hangcheck | Even 1 resident 16-thread WG blocks a 2nd `CCS0` CL (`ZE_RESULT_NOT_READY`); `BCS0` (`ord=1`) runs in `0.04 ms` on `i915` | Default `heartbeat_interval_ms=2500`, `preempt_timeout_ms=7500` -> reset past `~10 s` |

1. **Barrier & Fence Ordering Invariant:** Compile with `-cl-intel-greater-than-4GB-buffer-required` (A64 stateless USM) and separate CPU-written (`cmd_seq`, `payload`) from GPU-written (`ack_seq`, `result`) fields by `64 B` cache lines. Issue `group_barrier` **BEFORE** the `release` system fence when publishing GPU results to host USM; issue the `acquire` system fence **BEFORE** `group_barrier` when broadcasting CPU-written fields to the work-group (on CPU: `_mm_sfence()` + `__atomic_store_n(..., __ATOMIC_RELEASE)`).
2. **Linux `xe` KMD `7.0` Boundary:** Do NOT use GPU spin-polling on Linux `xe` KMD `7.0` + `26.44` — `0u/1u/4u` serve stale GPU L3 under `>= 35 ms` delayed CPU writes while `2u` stickily poisons `CCS0`; switch to the zero-spin `ev_both` L0 event handoff ([xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)).
3. **Heterogeneous Pipeline Graphs:** When mixing `SIMD8` XMX and `SIMD16/32` XVE kernels, prefer `ZE_extension_record_replay_graph` / `ZE_experimental_mutable_command_list` + `zeCommandListAppendLaunchKernelIndirect` + `ZEX_counter_based_event` over monolithic resident mega-kernels.

## Actionable Rule

1. Never emit `sycl::atomic_ref::load(system)` or `atomic_load_explicit(..., memory_scope_all_svm_devices)` on host USM without verified PCIe AtomicOps; under `i915`, use `64 B`-padded `volatile` A64 loads/stores + `atomic_work_item_fence(..., memory_scope_all_svm_devices)` (`~4.3 us` RTT) and keep CPU writes out of `BIAS_UNCACHED` RMW loops.
2. Under Linux `xe` KMD `7.0` + `26.44`, replace GPU spin-polling with `ev_both` and avoid `BCS0 || CCS0` overlap.
3. Keep `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`, cap resident `CCS0` grids to `<=` physically resident WGs (`<= 28` on 28-XC DG2), and chunk epochs `< 2-3 s` (`~120 us` relaunch) unless `ccs0` hangcheck is explicitly disabled on a dedicated host.

## Verification & Falsifier

- Run `gpu_diag.py xe-isa-verify --expect no_system_atomic_or` and `gpu_diag.py xe-audit` (checks `HOST_SYSTEM_ATOMIC_RMW` and `UR_L0_IMM_CL_DISABLED`).
- **Falsifier:** Run `200/200` mailbox round-trips with a `>= 35 ms` delayed CPU write; if the GPU spin misses the delayed write, the kernel/driver stack has `xe` KMD stale-L3 behavior and must use `ev_both`.

## Pitfalls

- `zexCommandListAppendWaitOnMemory` / `zexCommandListAppendWriteToMemory` are omitted from system `level_zero/ze_api.h`, **but ARE resolvable at runtime** via `zeDriverGetExtensionFunctionAddress` on L0 `26.44+` (see [xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy](xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy.md)); fall back to `ev_both` + `ZEX_counter_based_event` only when the symbol is absent.
- Reversing `group_barrier` and `atomic_fence(acquire|release, system)` causes non-deterministic stale reads across subgroups.
- Leaving `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` in launch wrappers silently burns `> 500 ms` of host dispatch time on `EventReset` storms.

## Related Recipes

- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [static-short-lock-mapped-flag-and-graph-lease-clobber](../pipeline-autonomy/static-short-lock-mapped-flag-and-graph-lease-clobber.md)
- [xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy](xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy.md)
- [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)
