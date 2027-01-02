---
id: xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy
op: e2e.runtime
technique: l0-command-streamer-wait-on-memory-host-function-and-mutable-cl-replay
bottleneck: host-sync
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 4 compute slices, 28 Xe-cores, Level Zero NEO 26.44, xe KMD 7.0)
regime: GPU-CPU decoupled LLM mailboxes, low-latency multi-layer dispatch replay, and runtime feature verification on Intel Arc DG2
verdict: WIN
effect: Experimental Level Zero Command Streamer ops `zexCommandListAppendWriteToMemory` plus `zexCommandListAppendWaitOnMemory` (`GTE | HOST`) run a `256`-step GPU-CPU mailbox on `flags=0u` host USM at `7.36 us/roundtrip` with `0` L0 events, `256/256` fresh payloads (`0` stale L3), and `1.000x` XMX canary (`0` `CCS0` poison); `zeCommandListAppendHostFunction` hits `6.03 us/pair`; closed/mutable CL replay cuts launch tax `2.315 -> 1.130/1.445 us/launch` (`1.60-2.05x`), whereas `zeGraphCreateExt` fails (`0x78000004`) and `ZE_MEMORY_COMPRESSION_HINTS` (`0.996x`) plus `zeKernelSetCacheConfig` (`1.000x`) are silent no-ops on `xe` KMD 7.0.
model-scope: any decoupled GPU-CPU MoE/KV streaming runtime, persistent layer-loop scheduler, or low-latency decode engine on Intel Xe GPUs
preconditions: runtime uses Level Zero NEO `26.44+` on `xe` KMD `7.0+` and queries `ZE_intel_experimental_command_list_memory_sync` via `zeDriverGetExtensionFunctionAddress`
failure-modes: poisoning `CCS0` `11-32x` with `flags=2u` host USM or burning `200+` L0 events per pass when Command Streamer `zexCommandListAppendWaitOnMemory` handles `flags=0u` cleanly with `0` events and `0` stale L3; relying on `zeGraphCreateExt` (`0x78000004`), `ZE_MEMORY_COMPRESSION_HINTS` (`0.996x` no-op), or `zeKernelSetCacheConfig` (`1.000x` no-op) without silicon verification
---

## Hardware & Mathematical Mechanism

Direct silicon probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, Level Zero NEO 26.44, xe KMD 7.0, 0 dmesg errors)` uncover underdocumented GPU Command Streamer synchronization, in-stream host callbacks, and replay mechanisms — while falsifying three silent no-op / unsupported APIs:

| Mechanism / Extension (`acm-g10`, `xe` KMD 7.0, L0 `26.44`) | Availability | Measured Silicon Result | LLM Inference Use Case |
|---|---|---|---|
| **`zexCommandListAppendWriteToMemory` + `WaitOnMemory`** (`MI_STORE_DATA_IMM` + `MI_SEMAPHORE_WAIT`, `GTE \| HOST`) | `AVAILABLE` (`0x0`) | **`7.36 us/roundtrip`** (`N=256`, **`0` L0 events**), **`256/256` fresh (`0` stale L3!)**, XMX canary `1.110 -> 1.111 ms` (**`1.000x`, `0` poison**) | **Drop-in decoupled GPU-CPU mailbox on `flags=0u` host USM** (MoE routing, VRAM ring handoff, PLE miss wake) |
| **`zeCommandListAppendHostFunction`** | `AVAILABLE` (`0x0`) | **`6.03 us/pair`** (`100x k_nop + host_cb`, `100/100` callbacks) | Event-free, spin-free GPU-triggered CPU work inside an in-order CL |
| **Pre-recorded `CLOSED_REPLAY_CL`** (`zeCommandQueueExecuteCommandLists`) | Core L0 | **`1.130 us/launch`** (`N=500`, **`2.05x`** vs `IMMEDIATE_CL` `2.315 us`) | Static decode / fixed-shape layer-graph replay |
| **`ZE_experimental_mutable_command_list`** (`UpdateMutableCommandsExp`) | `AVAILABLE` (`0x0`) | **`1.445 us/launch`** (`1.60x` vs immediate), `update+close = 264.9 us` (`M=100`) | In-place pointer/arg updates across decode steps without rebuilding CL |
| `ZE_extension_record_replay_graph` (`zeGraphCreateExt`) | Advertised, fails | Returns `0x78000004` (`INVALID_ARGUMENT`/`UNSUPPORTED`) on `acm-g10` `26.44` | Do not rely on `zeGraphCreateExt`; use `CLOSED_REPLAY_CL` or `MUTABLE_CL` |
| `ZE_MEMORY_COMPRESSION_HINTS` (Flat CCS on `xe` KMD 7.0) | Returns `0x0` | `128 MiB` D2D: `uncomp_zero 429.1`, `comp_zero 427.3` (**`0.996x`**), `comp_rand 429.7 GB/s` | **Silent no-op** even on `xe` KMD 7.0 (note D2D ceiling is `429.7 GB/s` vs `206` on `i915`) |
| `zeKernelSetCacheConfig` (`DEFAULT` / `LARGE_DATA` / `LARGE_SLM`) | Returns `0x0` | `96 KiB/XC` L1-thrashing kernel (`0` SLM): **`1.444 / 1.444 / 1.443 ms` (`1.000x`)** | **Silent no-op** on DG2 (L1/SLM split is fixed from static `slm_size`) |
| `sysfs` `ccs_mode` (`num_cslices=4`, `engines/{ccs,rcs,bcs,vcs,vecs}`) | Present (`ccs_mode=1`) | Default `1` merges all 4 slices into `CCS0` (`ord=0, count=1`); `2`/`4` expose isolated slice queues | Hardware analog of CUDA Green Contexts when partitioning decode vs prefill |

1. **Why Command Streamer `zexWaitOnMemory` / `WriteToMemory` Solves Both DG2 Coherence Traps:** On `xe` KMD `7.0` + `26.44`, EU-side GPU polling on `flags=2u` (`BIAS_UNCACHED`) stickily poisons `CCS0` `11-32x`, while EU reads on `flags=0u` suffer stale GPU L3 after host writes. Issuing `zexCommandListAppendWriteToMemory` (`writeScope = ZEX_MEM_ACTION_SCOPE_FLAG_HOST = 1<<2`) and `zexCommandListAppendWaitOnMemory` (`actionFlag = ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL = 1<<3`, `waitScope = 1<<2`) executes directly in the **GPU Command Streamer** (`MI_STORE_DATA_IMM` / `MI_SEMAPHORE_WAIT`), consuming `0` EU threads, `0` L0 events, invalidating GPU L3 cleanly (`256/256` fresh reads on pre-warmed stale `0xDEAD` slots), and leaving `CCS0` XMX untouched (`1.000x`).
2. **Event-Free Callbacks & Mutable Replay:** `zeCommandListAppendHostFunction` lets the GPU trigger lightweight CPU logic directly in-order at `6.03 us/pair` without dedicating busy-spin CPU cores, while `CLOSED_REPLAY_CL` (`1.130 us/launch`) and `MUTABLE_CL` (`1.445 us/launch`) halve per-kernel host submission overhead vs `IMMEDIATE_CL` (`2.315 us/launch`).
3. **Silent No-Ops Confirmed on `xe` KMD `7.0`:** Both `ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED` (`0.996x` on all-zero buffers) and `zeKernelSetCacheConfig` (`1.000x` on a `96 KiB/XC` L1-bound kernel) return `ZE_RESULT_SUCCESS (0x0)` without altering hardware behavior on DG2.

## Actionable Rule

1. **Use `zexCommandListAppendWriteToMemory` + `zexCommandListAppendWaitOnMemory` for GPU-CPU Mailboxes on `flags=0u` Host USM:** Resolve both pointers via `zeDriverGetExtensionFunctionAddress`, pass `ZEX_MEM_ACTION_SCOPE_FLAG_HOST (1<<2)` and `ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL (1<<3)`, and replace multi-event `ev_both` handoffs or EU spin loops (verifying `0` stale L3 and `1.000x` XMX canary).
2. **Use `zeCommandListAppendHostFunction` for In-Stream CPU Hooks and `CLOSED_REPLAY_CL` / `MUTABLE_CL` for Hot Decode Loops:** Record repetitive decode layers into a reusable closed or mutable command list (`1.13-1.45 us/launch`) instead of re-appending hundreds of immediate launches (`2.32 us/launch`) or calling unsupported `zeGraphCreateExt`.
3. **Never Rely on `zeKernelSetCacheConfig` or `ZE_MEMORY_COMPRESSION_HINTS` on DG2:** Control DG2 L1/SLM partitioning via actual static `slm_size` (`0 B` maximizes L1 data capacity), and do not budget Flat CCS bandwidth gains without a live zero-vs-random D2D test (`ratio > 1.15x`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` to flag no-op `zeKernelSetCacheConfig` (`AUDIT_XE_CACHE_CONFIG_NOOP`) and `ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED` (`CCS_NOOP_I915`).
- Validate any `zexCommandListAppendWaitOnMemory` mailbox with a pre-warmed stale-L3 canary (`0xDEAD` pre-read -> host update `0xCAFE` -> CS wait -> GPU read asserts `100%` fresh) plus pre/post XMX canary (`ratio <= 1.02x`).
- **Falsifier:** Newer Xe2/Xe3 GPUs (`bmg-g21`/`g31`) or future `xe` KMD releases may activate Flat CCS compression (`zero/rand > 1.15x`), `zeGraphCreateExt`, or dynamic L1/SLM cache config; verify live before assuming no-op outside DG2.

## Pitfalls

- Passing `waitScope = 0` or `ZEX_MEM_ACTION_SCOPE_FLAG_DEVICE (1<<1)` instead of `ZEX_MEM_ACTION_SCOPE_FLAG_HOST (1<<2)` to `zexCommandListAppendWaitOnMemory` skips host-coherence invalidation and can expose stale GPU L3 data on `flags=0u` host USM.
- Assuming `ZE_experimental_mutable_command_list` pays off when mutating every command on every step: `update+close` costs `~265 us` per batch (`M=100`), so amortize mutations across multiple replays or mutate only the few dynamic arg slots (KV pos / token ID).
- Writing `ze_graph_handle_t` paths without fallback to `CLOSED_REPLAY_CL` / `MUTABLE_CL` fails with `0x78000004` on DG2 `26.44`.

## Related Recipes

- [xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events](xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events.md)
- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops](../pipeline-autonomy/fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops.md)
- [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)
