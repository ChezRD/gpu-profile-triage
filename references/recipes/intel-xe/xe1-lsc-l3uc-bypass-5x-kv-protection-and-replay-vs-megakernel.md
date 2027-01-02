---
id: xe1-lsc-l3uc-bypass-5x-kv-protection-and-replay-vs-megakernel
op: e2e.pipeline
technique: xe1-lsc-l3-uncached-bypass-kv-residency-and-closed-replay-over-megakernel
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 16 MiB L3, Level Zero NEO 26.44, xe KMD 7.0)
regime: streaming weight loads alongside L3-resident KV cache, multi-layer decode scheduling (`CLOSED_REPLAY_CL` vs persistent megakernel), and L0 compute queue topology on DG2
verdict: WIN
effect: ESIMD/LSC **`L1S_L3UC`** / **`L1UC_L3UC`** (`cache_hint::streaming/uncached`, L3-uncached) streams `48 MiB` weights at `0%` penalty (`0.174` vs `0.175 ms`) while protecting `8 MiB` hot KV inside DG2's `16 MiB` L3 at **`1,920-2,194 GB/s` (`0.004 ms`)** vs **`420 GB/s` (`0.019 ms`, `4.57-5.22x` WIN!)** under default `L1C_L3C`; conversely, persistent cross-WG megakernels lose **`1.07-3.18x`** to **`CLOSED_REPLAY_CL`** (`128` layers: `0.175 ms` / `1.37 us/layer` vs `0.187-0.556 ms`) due to per-layer `fence.ugm.evict.tile` L3 flushes AND risk `xe`/`i915` GPU hangcheck/TDR resets on co-residency overflow.
model-scope: any decode GEMV + L3-hot KV attention pipeline or multi-layer decode scheduler targeting Intel Arc DG2
preconditions: runtime streams large single-use weights (`> 16 MiB`) alongside hot L3 working sets (`<= 12 MiB` KV/activations), or chooses between persistent megakernels and `CLOSED_REPLAY_CL` for multi-layer decode
failure-modes: default `L1C_L3C` weight streaming evicts `8 MiB` hot KV from DG2's `16 MiB` L3 (`2,194 -> 420 GB/s`, `5.22x` loss); host `.wait()` / profiling events between launches flush L3 and hide L3 residency; persistent cross-WG megakernels flush L3 every layer via `acq_rel` device fences (`0.32-0.94x` slower than `CLOSED_REPLAY_CL`) and risk GPU hangs/driver TDR resets if co-resident WG count or spin duration exceeds hardware/KMD limits
---

## Hardware & Mathematical Mechanism

Direct GPU-timestamp silicon probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, 16 MiB L3, oneAPI ESIMD / Level Zero NEO 26.44, xe KMD 7.0, 0 dmesg errors)` establish three DG2 architecture laws:

### 1. LSC Load Cache Hints (`8 MiB` Hot KV + `48 MiB` Streaming Weights on `16 MiB` L3)

| ESIMD `lsc_block_load` Cache Hint (`L1`, `L3`) | Warm+Stream (`56 MiB`) | `8 MiB` KV Re-Read After Stream | Effective KV Re-Read BW | vs `L1C_L3C` |
|---|---:|---:|---:|---:|
| `L1C_L3C` (`cached`, `cached` — default) | `0.175 ms` | `0.019 ms` | `420 GB/s` (GDDR6!) | `1.00x` (KV evicted) |
| `L1UC_L3C` / `L1S_L3C` (`uncached/streaming`, `cached`) | `0.175-0.176 ms` | `0.015 ms` | `549 GB/s` (`+11.7%` solo stream) | `1.31x` |
| **`L1UC_L3UC` (`uncached`, `uncached`)** | **`0.174 ms`** (`0%` tax) | **`0.004 ms`** | **`1,920 GB/s` (L3 hit!)** | **`4.57x` WIN** |
| **`L1S_L3UC` (`streaming`, `uncached`)** | **`0.174 ms`** (`0%` tax) | **`0.004 ms`** | **`2,194 GB/s` (L3 hit!)** | **`5.22x` WIN** |
| `L1C_L3UC` (`cached`, `uncached`) | `0.174 ms` | `0.004 ms` | `1,786 GB/s` (L3 hit!) | `4.25x` WIN |

*(Caveat: across separate SYCL `q.wait()` + profiling-event launches, inter-launch L3 flushes equalize all 6 hints to `~190 GB/s`; L3 protection requires keeping the hot KV and streaming weights inside a fused kernel or an un-flushed in-order command list without host waits.)*

### 2. `CLOSED_REPLAY_CL` vs Persistent Cross-WG Megakernel (`128` Layers, `64 KiB` Hot State)

| Multi-Layer Decode Scheduler (`acm-g10 @ 2400 MHz`) | `128`-Layer Time | Per-Layer Latency | vs `CLOSED_REPLAY_CL` | Hang / TDR Risk |
|---|---:|---:|---:|---|
| **`CLOSED_REPLAY_CL` (`28 WGs x 256t`, `128` HW `PIPE_CONTROL`)** | **`0.175 ms`** | **`1.37 us/layer`** | **`1.00x` (FASTEST)** | **Zero** (KMD preemptible per kernel) |
| Persistent Megakernel (`128-GRF`, `28 WGs x 256t`) | `0.187 ms` | `1.46 us/layer` | `0.94x` (slower) | High (spin deadlock / TDR hangcheck) |
| Persistent Megakernel (`128-GRF`, `56 WGs x 256t`) | `0.259 ms` | `2.02 us/layer` | `0.68x` (slower) | High (atomic barrier contention) |
| Persistent Megakernel (`128-GRF`, `112 WGs x 128t`) | `0.490 ms` | `3.83 us/layer` | `0.36x` (slower) | Very high |
| Persistent Megakernel (`256-GRF`, `28 WGs x 256t`) | `0.556 ms` | `4.34 us/layer` | `0.32x` (slower) | Critical (`>28` WGs with SLM deadlocks!) |

### 3. Level Zero Compute Queue Topology on `xe` KMD `7.0` (`ccs_mode=1`)

- `zeDeviceGetCommandQueueGroupProperties` exposes strictly **2** groups (even with `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`): `ord=0` (`CCS0`, `numQueues=1`, `COMP=1 COPY=1`) and `ord=1` (`BCS0`, `numQueues=1`, `COMP=0 COPY=1`). `RCS0` is **not** exposed as a second concurrent compute queue on default `ccs_mode=1`.

1. **Why `L1S_L3UC` Works on DG2 Like CUDA `LDG.E.EF`:** Marking single-use streaming weight loads `L3UC` (`cache_hint::uncached` on L3) bypasses DG2's `16 MiB` L3 allocation entirely at `0%` streaming penalty (`0.174` vs `0.175 ms`), keeping `8 MiB` of hot KV/activations fully L3-resident (`1,920–2,194` vs `420 GB/s`, `4.57–5.22x`).
2. **Why `CLOSED_REPLAY_CL` Beats Persistent Megakernels on DG2:** Each cross-WG software barrier (`atomic_fetch_add(acq_rel, device)`) emits `fence.ugm.evict.tile` + `invalidate.tile` on every layer, evicting L3 and stalling `28–112` WGs on a single atomic counter (`1.46–4.34 us/layer`). In addition, live `xe` KMD `7.0` sysfs on `/sys/class/drm/card0/device/tile0/gt0/engines/ccs/*` enforces **`job_timeout_ms = 5000`** (`5 s` max single-job runtime), **`preempt_timeout_us = 640000`** (`640 ms` preemption watchdog), and **`timeslice_duration_us = 1000`** (`1 ms`): any long-running persistent kernel that spins across WGs without returning to the scheduler risks hitting the `640 ms` preempt watchdog or `5,000 ms` job reset (or deadlocking if `WGs` exceed `28 XC` residency). In contrast, `CLOSED_REPLAY_CL` (`1.37 us/layer`) uses hardware Command Streamer `PIPE_CONTROL` without L3 thrash or watchdog reset risk.

## Actionable Rule

1. **Use LSC `L1S_L3UC` or `L1UC_L3UC` (`cache_hint::streaming/uncached`, L3-uncached) for Single-Use Streaming Weight Loads (`> 16 MiB`):** Protects `<= 12 MiB` hot KV/activations inside DG2's `16 MiB` L3 (`4.57–5.22x` faster re-reads, `0%` streaming slowdown); forbid `L3UC` on reused GEMM tiles.
2. **Use `CLOSED_REPLAY_CL` / `MUTABLE_CL` Instead of Persistent Cross-WG Megakernels on DG2:** `CLOSED_REPLAY_CL` is `1.07–3.18x` faster per layer (`1.37 us/layer`), avoids per-layer `fence.ugm.evict.tile` L3 flushes, and eliminates co-residency deadlock and `xe`/`i915` TDR driver-reset hazards.
3. **Do Not Budget Concurrent `RCS0 || CCS0` Compute on Default `ccs_mode=1`:** Level Zero exposes only `1` compute queue (`CCS0`) and `1` copy queue (`BCS0`); achieve compute+copy overlap via intra-kernel `fused_eu_h2d` or `by_cpu<=48 KiB`.

## Verification & Falsifier

- Measure `kv8M` re-read inside the same kernel (or un-flushed in-order CL without host waits) before and after `48 MiB` weight streaming and verify `kv_bw > 1,500 GB/s` with `L1S_L3UC`.
- Run `gpu_diag.py xe-audit --dump-dir <disasm>` to flag per-layer `fence.ugm.evict.tile` (`AUDIT_XE_FENCE_UGM_EVICT`) inside persistent spin-barrier loops.
- **Falsifier:** On multi-slice `ccs_mode=2/4` configurations or future Xe2/Xe3 GPUs with hardware cross-WG grid sync (non-evicting L3 fences), re-measure `CLOSED_REPLAY_CL` vs persistent megakernels with strict co-residency caps and watchdog-safe step budgets.

## Pitfalls

- Benchmarking `L1S_L3UC` across separate host-synchronized `.wait()` launches with profiling events enabled: inter-launch L3 flushes erase the `5.22x` L3 residency benefit and make all hints look identical (`~190 GB/s`).
- Deploying CUDA-style persistent megakernels with `while (atomic_load(gen) < target)` on DG2: slower than `CLOSED_REPLAY_CL` AND prone to GPU hangs / `xe` driver resets during long-running execution without returning control / synchronizing state with the KMD scheduler (preempt/TDR hangcheck timeout), or if `WGs` exceed `28 XC` residency (especially in `256-GRF`).

## Related Recipes

- [xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy](xe1-hidden-cs-wait-on-memory-host-function-and-mutable-cl-autonomy.md)
- [xe1-l3-16mib-warm-queue-illusion-event-flush-and-fill-parity](xe1-l3-16mib-warm-queue-illusion-event-flush-and-fill-parity.md)
- [xe1-cross-queue-static-usm-clobber-and-28xc-coresidency-deadlock](xe1-cross-queue-static-usm-clobber-and-28xc-coresidency-deadlock.md)
- [ldg-ef-streaming-only-forbid-batched-imma](../gemm-quant/ldg-ef-streaming-only-forbid-batched-imma.md)
