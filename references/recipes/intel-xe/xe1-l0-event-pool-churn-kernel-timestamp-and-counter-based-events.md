---
id: xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events
op: e2e.runtime
technique: l0-event-pool-churn-kernel-timestamp-tax-and-counter-based-event-reuse
bottleneck: launch-overhead
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, Level Zero NEO 26.44, xe KMD 7.0)
regime: high-frequency immediate command-list kernel dispatch loops using Level Zero events for synchronization or timing
verdict: ANTI
effect: Calling `zeEventPoolCreate`/`zeEventDestroy` per launch costs `228.10 us/launch` (`19.5x` slower than pooled sync, `31.6x` slower than counter-based sync, `110x` slower than sparse `nullptr`); leaving `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` on batched events adds `+45%` (`5.85` vs `4.03 us/launch`, `2.83x` vs `nullptr`); switching to `zeEventCounterBasedCreate` (`0` resets) cuts per-launch sync `11.72 -> 7.21 us/launch` (`1.63x`) and batched signaling `4.03 -> 2.12 us/launch` (`1.90x`, within `0.05 us` of `nullptr` `2.07 us/launch`).
model-scope: any Level Zero or OpenCL-over-L0 inference runtime, persistent command-list scheduler, or multi-layer dispatch loop on Intel Xe GPUs
preconditions: runtime submits hundreds or thousands of GPU kernels per request via immediate in-order command lists and attaches Level Zero events for completion or profiling
failure-modes: severe host-side submission stalls (`>200 us/launch`) from creating event pools in hot loops, `zeEventHostReset` overhead across large pools, and unnecessary `+45%` per-launch timestamp packet writes when `KERNEL_TIMESTAMP` pools are left enabled in production
---

## Hardware & Mathematical Mechanism

Direct silicon microbenchmark on `Intel Arc A750 (acm-g10, locked 2400 MHz, Level Zero NEO 26.44, xe KMD 7.0, immediate in-order CCS0 command list, 0 dmesg errors)` dispatching a tiny `k_e4_nop` kernel (`1` WG x `32` items):

| Event Lifecycle Mode (`acm-g10 @ 2400 MHz`, `N=200..1000` launches) | Resets / Batch | Measured Cost (`us/launch`) | Slowdown vs Sparse `nullptr` |
|---|---|---|---|
| **ANTI:** Per-launch `zeEventPoolCreate` + `zeEventCreate` + sync + destroy | `0` (alloc/free) | **`228.10 us/launch`** | **`110.2x`** |
| Pooled `HOST_VISIBLE` + per-launch `zeEventHostReset` + sync | `1` / launch | `11.72 us/launch` | `5.66x` |
| **WIN (sync):** `zeEventCounterBasedCreate` (`IMMEDIATE \| HOST_VISIBLE`) + sync | **`0`** | **`7.21 us/launch`** (`1.63x` vs pooled) | `3.48x` |
| **ANTI (prod):** Batched `1000x` pooled `HOST_VISIBLE \| KERNEL_TIMESTAMP` + query | `1` / launch | **`5.85 us/launch`** (`+45%` vs pooled) | **`2.83x`** |
| Batched `1000x` pooled `HOST_VISIBLE` + `1` sync at end | `1` / launch | `4.03 us/launch` | `1.95x` |
| **WIN (batch):** Single `zeEventCounterBasedCreate` reused across `1000` launches + `1` sync | **`0`** | **`2.12 us/launch`** (`1.90x` vs pooled) | **`1.02x`** |
| **WIN (floor):** Sparse in-order `nullptr` (`999x nullptr` + `1` end event) | `1` / batch | **`2.07 us/launch`** | `1.00x` |

1. **Event Pool Creation Hits KMD/Driver Allocation Locks (`228.10 us/launch`):** Each `zeEventPoolCreate` allocates and maps device/host backing memory for event packets through the `xe` KMD and NEO runtime. Executing it inside a per-layer or per-step loop turns `1,000` lightweight kernel launches into `228 ms` of pure host overhead (nearly `20x` slower than a pre-allocated pool even when synchronizing every launch).
2. **Production `KERNEL_TIMESTAMP` Packet Tax (`5.85` vs `4.03 us/launch`):** Enabling `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` forces the command streamer to emit `PIPE_CONTROL` / `MI_STORE_REGISTER_MEM` global+context timestamp snapshots around every kernel and requires host readback (`zeEventQueryKernelTimestamp`). Leaving timestamp pools on outside profiling mode adds `+1.82 us/launch` (`+45%`) over standard `HOST_VISIBLE` events and `2.83x` over sparse `nullptr`.
3. **Counter-Based Events (`zeEventCounterBasedCreate`) Eliminate `zeEventHostReset`:** Modern Level Zero (`libze_loader` + NEO `26.44`) supports `zeEventCounterBasedCreate` with `ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE | ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE`. Because completion is tracked by a monotonically advancing hardware counter rather than a resettable flag slot, a **single** counter-based event handle can be reused across `1,000` launches with **zero** `zeEventHostReset` calls — matching sparse `nullptr` within `0.05 us/launch` (`2.12` vs `2.07 us/launch`) while cutting per-launch sync latency from `11.72` to `7.21 us/launch` (`1.63x`).

## Actionable Rule

1. **Never Call `zeEventPoolCreate` Inside Hot Dispatch Loops:** Pre-allocate event pools once at engine/context initialization (`0` pool allocations during inference steps).
2. **Use Sparse `nullptr` Events on In-Order Immediate Command Lists:** For consecutive kernels on an in-order immediate command list (`ZE_COMMAND_QUEUE_FLAG_IN_ORDER`), pass `nullptr` for intermediate `hSignalEvent` arguments (`2.07 us/launch`) and attach an event only at true host/cross-queue synchronization points.
3. **Prefer `zeEventCounterBasedCreate` Over Resettable Pools Where Host Sync Is Needed:** When every handoff or boundary requires an event on an immediate command list, use `zeEventCounterBasedCreate` (`ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE | ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE`) to eliminate `zeEventHostReset` overhead (`7.21` vs `11.72 us` sync; `2.12` vs `4.03 us` batch).
4. **Gate `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` Strictly Behind Profiling Flags:** Never allocate production synchronization events with `KERNEL_TIMESTAMP` enabled (`+45%` per-launch tax).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` to detect `zeEventPoolCreate` inside `for`/`while` loops (`AUDIT_XE_EVENT_POOL_IN_LOOP`).
- Run `gpu_diag.py xe-trace --profiler unitrace` and verify `0` `XE_EVENT_POOL_CHURN` warnings (`zeEventPoolCreate` calls `< 10` in the hot window) and `0` `XE_EVENT_RESET_STORM` warnings.
- **Falsifier:** One-time `zeEventPoolCreate` calls in engine/session initialization (`init()`) outside hot dispatch loops incur zero per-launch tax and are not flagged.

## Pitfalls

- Keeping a profiling-only `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP` pool active in default inference runs and paying `2.83x` launch overhead across thousands of small kernels.
- Reusing a regular (non-counter-based) `ze_event_handle_t` without `zeEventHostReset` or allocating a fresh pool per call instead of switching to `zeEventCounterBasedCreate` or sparse `nullptr`.
- Assuming `zeEventCounterBasedCreate` requires `zeEventHostReset`: counter-based events auto-advance on each append and must NOT be reset via `zeEventHostReset`.

## Related Recipes

- [xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap](xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap.md)
- [xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab](xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab.md)
- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes](xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes.md)
