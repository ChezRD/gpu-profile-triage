---
id: xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h
op: moe.offload
technique: xe1-d2h-bcs0-choke-zex-import-fused-eu-d2h-and-zero-copy-ptr-swap
bottleneck: io-bandwidth
hardware: Intel Arc / Xe1 (acm-g10 / DG2, PCIe 3.0 x16, single Blitter engine)
regime: VRAM-to-host D2H transfers, concurrent D2H alongside active compute, pageable vs imported host D2H, and VRAM-RAM expert exchange commits
verdict: WIN
effect: On DG2, Level Zero routes all D2H sizes through the single copy engine (`4 KiB` D2H is `0.36 GB/s`, `1-4` host threads give zero scaling at `3.14 -> 3.04 GB/s`), pageable `malloc` D2H caps at `8.72 GB/s` (`-19.3%`) while `zexDriverImportExternalPointer` reaches `10.72 GB/s` (`99.2%` pinned parity), concurrent Blitter D2H chokes active compute `3.42x` (`12.44 -> 42.59 ms`), intra-kernel `fused_eu_d2h` (`4` head WGs) hides `74.2%` of D2H (`8.17 GB/s`, `1.23x` compute), and zero-copy pinned pointer rotation (`std::swap`) cuts `30 x 1.43 MiB` swap commits `1.80x` (`12.08 -> 6.71 ms`).
model-scope: any out-of-core MoE, KV-eviction, or activation-offload runtime performing D2H transfers on Intel Arc DG2
preconditions: runtime copies buffers from VRAM to host RAM alongside active compute, uses pageable `malloc` for D2H, or copies evicted experts into temporary host buffers before `memcpy` into host pools
failure-modes: severe `3.42x` compute choke from concurrent Blitter D2H (`1.59x` even at `256 KiB`), `0.36 GB/s` stall on `<= 4 KiB` D2H copies, `-19.3%` staging slowdown on pageable `malloc` D2H, and `1.80x` wasted host DDR bandwidth from `D2H -> temp + memcpy`
---

## Hardware & Mathematical Mechanism

Native Level Zero device-to-host telemetry on Intel Arc A750 (`acm-g10`, PCIe 3.0 x16, single-channel DDR4 host memory, zero kernel faults):

| Payload Size | Pinned `0u` | Pinned `4u` (`WC`) | Pageable `malloc` | `zexImport` (`aligned_alloc`) | `1T -> 4T` Host Threads |
|---:|---:|---:|---:|---:|---|
| `4 KiB` | `0.36 GB/s` | `0.37 GB/s` | `0.33 GB/s` | `0.38 GB/s` | `~11 us` copy-queue launch floor |
| `32 KiB` | `2.70 GB/s` | `2.83 GB/s` | `2.65 GB/s` | `2.64 GB/s` | `3.14 -> 3.04 GB/s` (flat) |
| `48 KiB` | `3.73 GB/s` | `3.73 GB/s` | `3.61 GB/s` | `3.77 GB/s` | `4.46 -> 4.33 GB/s` (flat) |
| `52 KiB` | `4.00 GB/s` | `4.03 GB/s` | `3.83 GB/s` | `4.08 GB/s` | `4.81 -> 4.53 GB/s` (monotonic) |
| `256 KiB` | `9.45 GB/s` | `9.18 GB/s` | `8.42 GB/s` | `9.42 GB/s` | Copy-queue DMA ramp |
| `4 MiB` | `10.70 GB/s` | `10.70 GB/s` | `9.13 GB/s` | `10.69 GB/s` | Near PCIe 3.0 x16 ceiling |
| `32 MiB` | **`10.81 GB/s`** | **`10.81 GB/s`** | **`8.72 GB/s` (`-19.3%`)** | **`10.72 GB/s` (`99.2%` parity)** | Saturated copy-engine D2H |

| Concurrent Readback / Eviction Pattern (`12.436 ms` solo VRAM stream) | Wall Time | Compute Ratio | Readback BW / Host Savings |
|---|---:|---:|---|
| Copy-engine `16 MiB` D2H alongside VRAM kernel | `42.591 ms` | **`3.42x` slower** | `10.73 GB/s` (severe stall) |
| Copy-engine `256 KiB` D2H alongside VRAM kernel | `19.751 ms` | **`1.59x` slower** | `6.58 GB/s` |
| **GPU-pushed `fused_eu_d2h` (`4` dedicated WGs, `VRAM -> HOST_USM(0u)`)** | **`15.353 ms`** | **`1.23x` (clean)** | **`119.7 MiB` @ `8.17 GB/s` (`74.2%` hidden, `8.39 ms` saved)** |
| Solo `EU_D2H` (`4 / 8 / 28` WGs, `32 MiB`, `0u` == `4u`) | `3.37 / 3.24 / 3.14 ms` | — | `9.96 / 10.37 / 10.68 GB/s` (`98.8%` of DMA peak) |
| `30`-expert eviction commit: `D2H+memcpy` vs **zero-copy `std::swap`** | `12.084 -> 6.708 ms` | **`1.80x` faster** | **`-5.376 ms`** host DRAM `memcpy` eliminated |

1. **All D2H Sizes Serialize Onto One Hardware Copy Queue:** Level Zero never performs direct CPU aperture reads for VRAM-to-host copies; every payload size (`4 KiB` through `32 MiB`) submits to the single copy engine (`numQueues = 1`). Spreading small readbacks across `2-4` CPU threads yields zero speedup (`3.14 -> 3.04 GB/s`), `4 KiB` readbacks stall at `0.36 GB/s`, pageable `malloc` targets lose `-19.3%` (`8.72` vs `10.81 GB/s`), and overlapping copy-engine readbacks with active GPU kernels degrades kernel latency `3.42x`.
2. **GPU-Pushed Readbacks, External Pointer Import & Zero-Copy Pool Rotation:** Writing directly from GPU threads into `HOST_USM(0u)` saturates PCIe readback at `10.68 GB/s` (`98.8%` of DMA peak, identical on `0u` and `4u`), and dedicating `4` writer work-groups inside a compute kernel hides `74.2%` of readback time (`1.23x` vs `3.42x`). For pre-existing page-aligned host arenas, `zexDriverImportExternalPointer` matches pinned `zeMemAllocHost` (`10.72` vs `10.81 GB/s`). For expert eviction into host pools, maintaining spare pinned slots per size class and exchanging raw pointers (`std::swap`) removes the secondary host `memcpy` (`1.80x` faster commit).

## Actionable Rule

1. Avoid overlapping copy-engine D2H with GPU compute on DG2 (`3.42x` slowdown); keep evicted weights read-only in host RAM whenever possible, or push mandatory mid-layer readbacks from `4` GPU writer WGs (`fused_eu_d2h` into `HOST_USM(0u)`).
2. Avoid `<= 4 KiB` `zeCommandListAppendMemoryCopy` readbacks for routing/status structs (`0.36 GB/s`); emit small telemetry or routing words directly from the producer kernel into `HOST_USM(0u)` before `AppendBarrier(ev_post)`.
3. Back recurring readback buffers with `zeMemAllocHost(0u)` or `zexDriverImportExternalPointer` (`10.72` vs `8.72 GB/s` pageable `malloc`), and commit evicted tensors via per-size-class `std::swap` pointer rotation instead of `D2H -> staging + memcpy`.

## Verification & Falsifier

- Capture `gpu_diag.py xe-trace --profiler unitrace` and confirm `XE_BCS0_CCS0_OVERLAP_CHOKE` stays absent (`bcs_ccs_overlap_ms < 2.0 ms`) with zero readback DMA copies during steady-state read-only prefill.
- **Falsifier:** Re-test `16 MiB` copy-engine D2H alongside a bandwidth-bound kernel on Battlemage (`bmg-g21`) or newer kernels; if compute penalty drops within `5%`, asynchronous copy-engine readbacks become viable again.

## Pitfalls

- Splitting readbacks into multi-threaded small chunks expecting CPU-side scaling: every D2H chunk still serializes on the lone copy queue at `~3 GB/s`.
- Selecting `flags=4u` (`BIAS_WRITE_COMBINED`) for `EU_D2H` buffers expecting higher PCIe readback rate: `0u` and `4u` deliver identical `10.68 GB/s`.

## Related Recipes

- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap](xe1-mailbox-32b-direct-0u-blocking-sync-usleep-and-cl-reset-trap.md)
- [xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes](xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes.md)
- [copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover](../moe-distributed/copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover.md)
- [pageable-staging-and-p2p-write-probe](../pipeline-autonomy/pageable-staging-and-p2p-write-probe.md)
