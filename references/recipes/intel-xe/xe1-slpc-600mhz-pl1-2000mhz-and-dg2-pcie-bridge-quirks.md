---
id: xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks
op: e2e.pipeline
technique: slpc-eff-freq-unlock-pl1-roofline-dg2-pcie-bridge-and-zex-host-import
bottleneck: measurement
hardware: Intel Arc / Xe1 (acm-g10 / DG2; Linux `i915` and `xe` KMD + Level Zero 26.44)
regime: short-kernel clock locking (`< 10 ms`), sustained XMX PL1 roofline calibration, DG2 PCIe link inspection, and zero-copy `malloc`/`mmap` host DMA import
verdict: WIN
effect: Writing `slpc_ignore_eff_freq=1` unlocks `i915` short-burst compute from `600 -> 2350-2400 MHz` (`4x`), sustained XMX throttles to PL1 `2000 MHz` (`-16.7%` vs `2400 MHz` RP0), inspecting the DG2 `0x8086:0x4fa0` upstream bridge eliminates false `2.5 GT/s x1` endpoint alarms, and `zexDriverImportExternalPointer` accelerates plain `malloc`/`mmap` H2D from `8.68 -> 11.25 GB/s` (`100%` pinned `zeMemAllocHost` DMA parity with zero staging copy).
model-scope: any benchmarked, profiled, or streamed-weight GPU workload on discrete Intel Arc DG2
preconditions: profiling short compute bursts on `i915`, computing XMX roofline utilization, checking PCIe link width on DG2, or DMA-streaming weights from plain `malloc`/`mmap` host buffers
failure-modes: under-clocked `4x` microbenchmarks stuck at `600 MHz` RP1, `16.7%` overestimated XMX rooflines using static `RP0`, false `PCIe x1` link-width alerts from the DG2 endpoint, and page-fault or `8.68 GB/s` unpinned H2D stalls
---

## Hardware & Mathematical Mechanism

Verified live on discrete Intel Arc Alchemist (`acm-g10` / DG2, Linux `i915` and `xe` KMD, Level Zero `26.44`):

| Hardware / Driver Quirk | Naive Observation | Verified DG2 Behavior & Fix |
|---|---|---|
| `i915` GuC SLPC (`slpc_ignore_eff_freq=0`) | Sub-10 ms kernels stall at **`600 MHz` (`4x` slow)** even with `min == max == 2400` | Writing `1 > /sys/class/drm/card0/gt/gt0/slpc_ignore_eff_freq` unlocks `2350-2400 MHz` (restore to `0` on exit) |
| XMX PL1 thermal/power cap | Static `2400 MHz` RP0 overstates XMX roofline by `+20%` | Sustained all-XC `dpas` hits `throttle_reason_pl1` at **`2000 MHz` (`-16.7%`)**; XVE/GDDR6 hold `2350-2400 MHz` |
| On-card PCIe switch (`0x8086:0x4fa0`) | `/sys/class/drm/card0/device` reports fake **`2.5 GT/s x1`** | Real motherboard link (`8.0` or `16.0 GT/s x16`) lives on the `0x8086:0x4fa0` upstream bridge |
| `ZEX_driver_import_host_pointer` | Plain `aligned_alloc(4096, 128 MB)` H2D runs at `8.68 GB/s` (`15.46 ms`) | `zexDriverImportExternalPointer` lifts H2D to **`11.25 GB/s` (`11.93 ms`)** — matches `zeMemAllocHost` (`11.26 GB/s`, `11.92 ms`) with zero extra copy |

1. **Clock Locking & Active-Frequency Sampling:** On `i915`, GuC SLPC ignores `gt_min_freq_mhz == gt_max_freq_mhz` for short bursts unless `slpc_ignore_eff_freq=1` is set; on Linux `xe` KMD, frequency controls live under `device/tile0/gt0/freq0/{act,cur,min,max,rp0,rpe,rpn}_freq` and throttle flags under `device/tile0/gt0/freq0/throttle/reason_*`. Always compute XMX utilization against live `act_freq` (`~2000 MHz`), not static `RP0`.
2. **DG2 Switch Topology & Zero-Copy Host Pointer Import:** The DG2 endpoint sits behind an integrated PCIe switch (`0x8086:0x4fa0` upstream bridge -> downstream port -> GPU endpoint), so endpoint link-width sysfs values are meaningless. For streamed weight files, `zexDriverImportExternalPointer` + `zexDriverReleaseImportedPointer` pins page-aligned host buffers directly for full-rate DMA without `malloc_shared` page-fault migrations or staging copies.

## Actionable Rule

1. Toggle `slpc_ignore_eff_freq=1` inside clock-locked `i915` benchmark wrappers (restore to `0` in `finally`), and flag `XE_SLPC_600MHZ_STUCK` whenever active compute frequency stays `<= 650 MHz`.
2. Sample active frequency (`gt/gt0/rps_act_freq_mhz` on `i915` or `device/tile0/gt0/freq0/act_freq` on `xe` KMD) and `throttle_reason_*` during traces; scale XMX roofline ceilings by actual PL1 `act_freq`.
3. Walk PCIe ancestors to the `0x8086:0x4fa0` upstream bridge (or widest ancestor bridge) before raising PCIe link-width warnings on DG2.
4. Use `zexDriverImportExternalPointer` + `zexDriverReleaseImportedPointer` to DMA directly from page-aligned `malloc`/`mmap` weight buffers instead of `malloc_shared` or staging copies.

## Verification & Falsifier

- Run `gpu_diag.py xe-env-check` and confirm non-throttled clock paths, true upstream bridge link width (`x16`), and `ReBAR` (`BAR2 >= 8G`).
- Benchmark `128 MiB` H2D from `aligned_alloc(4096)` before and after `zexDriverImportExternalPointer` (`~8.7 -> ~11.25 GB/s` on PCIe 3.0 x16).
- **Falsifier:** If `slpc_ignore_eff_freq` is absent on Linux `xe` KMD, lock `min_freq`/`max_freq` via `device/tile0/gt0/freq0/*` instead.

## Pitfalls

- Reading `/sys/class/drm/card0/device/current_link_width` directly on DG2 causes false-positive `PCIe x1` alarms.
- Forgetting to restore `slpc_ignore_eff_freq=0` and default min/max frequencies leaves the GPU burning idle power after profiling.
- Using `malloc_shared` for streamed model weights instead of `zexDriverImportExternalPointer` triggers page-fault migration stalls.

## Related Recipes

- [xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology](xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [bimodal-process-latching-and-telemetry-aliasing](../pipeline-autonomy/bimodal-process-latching-and-telemetry-aliasing.md)
