---
id: xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology
op: e2e.pipeline
technique: dg2-power-reset-forensics-xe-kmd-dmesg-and-microbench-discipline
bottleneck: measurement
hardware: Intel Arc / Xe1 (acm-g10 / DG2; note Xe2 bmg-g21/g31 boundaries)
regime: discrete Arc DG2 profiling, uncapped XMX surge testing, Level Zero event reuse, and microbenchmark validation under Linux `xe` KMD 7.0 + L0/IGC 26.44
verdict: CONDITIONAL
effect: DG2 upstream bridge (`0x8086:0x4fa0`) `PCI_COMMAND=0000` with `UESta=0` identifies a physical 12V/VRM cold reset under uncapped XMX surges (eliminated 3/3 -> 0/100+ via `power2_max=105-115 W` / `max_freq=1800-2000 MHz`); Linux `xe` KMD `dmesg` checks must match `Engine reset|Timedout job|CAT error|devcoredump|wedged|Oops` (never reset in-flight `ze_event`); microbenchmarks require seeded PRNG inputs, interleaved `A/B/B/A`, `[start..end]` interval overlap checks, and lightweight `ze_event` GPU timestamps instead of `unitrace` on 32 KiB H2D (`11x` perturbation).
model-scope: any quantized, MoE, or compute runtime benchmarked or profiled on discrete Intel Arc / Xe GPUs
preconditions: discrete Arc DG2 card running heavy XMX bursts, reusing `ze_event_handle_t` handles, or benchmarking kernels/H2D transports on Linux `xe` KMD
failure-modes: misdiagnosing physical VRM cold resets as driver hangs, missing `xe` KMD resets with legacy `i915` grep patterns, `xe CAT error` from resetting in-flight events, constant-fill LUT-cache false winners, thermal-drift A/B inversions, and `11x` profiler perturbation from `unitrace` on fine-grained copies
---

## Hardware & Mathematical Mechanism

Forensic and measurement invariants verified across 100+ live Intel Arc A750 (`acm-g10` / DG2) silicon runs (`xe` KMD `7.0.0-56`, Level Zero / IGC `26.44`):

| Failure / Trap Class | Observable Signature | Verified Root Cause & Quantitative Impact |
|---|---|---|
| DG2 PCIe bridge cold reset (`0x8086:0x4fa0`) | `zeInit -> 0x78000001`; `PCI_COMMAND=0000`, `BAR0=0`, `IntLine=FF`, `UESta=0` | Physical 12V/VRM transient under uncapped XMX + `256-GRF` surges; `power2_max=105-115 W` / `max_freq=1800-2000 MHz` cut resets `3/3 -> 0/100+` |
| Legacy `i915` `dmesg` filter on `xe` KMD | Missed resets while workload corrupts or stalls | `xe` KMD logs `Engine reset`, `Timedout job`, `CAT error`, `devcoredump`, `wedged`, `Oops`, `xe_pt_walk_range` |
| In-flight `zeEventHostReset` | Intermittent `xe CAT error` + `12 ms` engine reset | Resetting a `ze_event_handle_t` still referenced by an unretired command list faults the command streamer |
| Constant-fill microbench input (`0x22`) | Fabricated `2x` winner (`lx=8`) that fails on real weights | 100% LUT-cache broadcast across work-items under constant byte fill |
| Sequential A-then-B timing | Fabricated `-8%..-16%` wins that flip to `+1.4%` regressions | Thermal/clock drift between back-to-back runs; eliminated by interleaved `A/B/B/A` |
| Duration-only overlap check | Claims overlap on unordered `CCS0` launches | `[kernelStart..kernelEnd]` interval check reveals `0%` true concurrency |
| `unitrace --device-timing` on `32 KiB` H2D | `1.15 s -> 12.6 s` (`11x` slowdown) across `274K` copies | Per-event profiler instrumentation overhead dominates small `by_cpu=1` transfers (`--metric-query` also returns `0x78000004` on `xe 7.0` + `26.44`) |

1. **DG2 On-Card PCIe Bridge Cold Power-On Reset (`0x8086:0x4fa0`):** When the GPU vanishes mid-XMX burst (`zeInit = 0x78000001`), inspect `lspci -x` on the DG2 upstream bridge (`0x8086:0x4fa0`). `PCI_COMMAND = 0x0000`, `BAR0 = 0`, `Primary/Secondary/Subordinate = 00/00/00`, `IntLine = FF` paired with zero AER errors (`UESta=0, CESta=0`) on the host root port proves a physical 12V/VRM/PSU transient reset — not a driver hang or `SIGTERM` timeout.
2. **`xe` KMD Watchdog, Event-Reset `CAT error`, & Host RAM Oops Signatures:** Always diff `sudo -n dmesg` before and after every run against `Engine reset|Timedout job|CAT error|devcoredump|wedged|Oops|xe_pt_walk_range`. Allocate per-slot event rings (`ev[16]`) rather than resetting an in-flight `ze_event`. Host RAM single-bit corruptions surface as kernel Oops (`__d_lookup_rcu` / `xe_pt_walk_range`) and can be triggered by GNU `ld.bfd` linking large GPU binaries (`LDFLAGS=-fuse-ld=gold` avoids the linker trigger while flagging host RAM for `memtest`).
3. **Lightweight Timestamping:** On high-frequency small H2D/kernel pipelines, use a zero-`clFinish` `ze_event` GPU timestamp pool (`global` + `context` + inter-kernel gap) read once at pass end instead of `unitrace --device-timing`.

## Actionable Rule

1. On any discrete Arc GPU disappearance, inspect `lspci -x` on upstream bridge `0x8086:0x4fa0`: if `PCI_COMMAND=0000` and `UESta=0`, cap `power2_max=105-115 W` and/or `max_freq=1800-2000 MHz` instead of debugging the driver.
2. Diff `dmesg` before/after every run with the full `xe` regex (`Engine reset|Timedout job|CAT error|devcoredump|wedged|Oops|xe_pt_walk_range`) and enforce `DMESG_DELTA=0`.
3. Never call `zeEventHostReset` on an in-flight `ze_event_handle_t`; allocate a per-slot event ring (`ev[16]`).
4. Gate every kernel and transport microbenchmark on: seeded PRNG inputs, bit-exact (`diff=0`) parity, `0 B` spill, interleaved `A/B/B/A`, `[start..end]` interval overlap checks, and lightweight `ze_event` timestamps.

## Verification & Falsifier

- Run `gpu_diag.py xe-sanitize` (automatically matches `Engine reset|Timedout job|CAT error|devcoredump|wedged|Oops` in `dmesg`) and `gpu_diag.py xe-env-check`.
- Confirm every microbenchmark reports `DMESG_DELTA=0`, `spill=0`, `diff=0`, and interleaved `A/B/B/A` medians before promoting any kernel or transport change.
- **Falsifier:** If `UESta != 0` on the host root port during a GPU drop, diagnose PCIe link signal integrity, riser, or BIOS Gen speed rather than PSU/VRM `power2_max`.

## Pitfalls

- Debugging a `PCI_COMMAND=0000` physical VRM cold reset as a driver bug wastes hours because `dmesg` shows zero driver hang prior to `-ENODEV` / `0x78000001`.
- Running `unitrace --device-timing` over hundreds of thousands of `32 KiB` `by_cpu=1` copies measures `unitrace` bookkeeping (`11x` slowdown) instead of real PCIe throughput.
- Resetting a shared `ze_event` before its referencing command list retires silently causes intermittent `xe CAT error` resets under load.

## Related Recipes

- [xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks](xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks.md)
- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [bimodal-process-latching-and-telemetry-aliasing](../pipeline-autonomy/bimodal-process-latching-and-telemetry-aliasing.md)
