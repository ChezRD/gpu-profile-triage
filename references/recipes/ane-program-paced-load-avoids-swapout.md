---
id: ane-program-paced-load-avoids-swapout
op: e2e.pipeline
technique: paced-program-load-and-residency-accounting
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory SoC (16 GiB) with NPU + GPU
regime: engine initialization and steady-state execution with multi-GiB compiled NPU programs co-resident with GPU weights
verdict: CONDITIONAL
effect: Pacing loads of 42 FP16 NPU programs (4.8 GiB, ~76 MB each) at ~0.2 s per program keeps OS swapouts at 0 (vs +252 pages by program 23 under tight-loop loading), isolating a one-time +0.75 s (+17.5k decompressed pages) first-touch cost from 0-swap steady-state execution.
model-scope: hybrid GPU + NPU (neural coprocessor) inference pipelines on constrained unified memory
preconditions: Unified-memory system operating near physical RAM capacity where NPU program binaries are compressible OS-managed pages co-resident with GPU model weights.
failure-modes: Tight-loop loading outpaces the OS memory compressor and forces disk swapouts; conflating one-time first-touch decompression with steady-state latency; co-locating multi-GiB transient prefill allocations alongside full resident NPU program sets.
---

## Hardware & Mathematical Mechanism

On unified-memory SoCs, CPU, GPU, and NPU (neural coprocessor) share a single physical RAM pool managed by an OS compressor and swap subsystem. Compiled NPU program binaries consist of compressible pages:

1. **Load-phase compressor rate limit:** Loading many compiled programs (`~76 MB` each, `4.8 GiB` total across 42 programs) in an unpaced tight loop allocates wired/anonymous pages faster than the OS compressor can compress inactive pages, triggering disk swapouts (`+252` swapped pages by program 23). Inserting a brief inter-load pause (`~0.2 s` per program) keeps allocation rate below compressor throughput so swapouts stay at `0`.
2. **First-touch decompression vs steady state:** After paced loading, inactive program pages sit compressed in RAM. The first active execution wave wires them back (`+4.3 GiB` wired, `+17.5k` page decompressions, `+0.75 s` one-time latency). Subsequent consecutive rounds operate fully resident with `0` page faults or swapouts—until an idle period allows the OS to re-compress the pages.
3. **Transient peak overshoot:** Physical headroom must satisfy `Mem_GPU_weights + Mem_NPU_wired + Mem_transient_peak < Mem_usable`. Adding a `2-3 GiB` transient full-prefill scratch buffer on top of `4.8 GiB` resident NPU programs exceeds physical RAM and forces `~3 GiB` of swapouts, invalidating latency measurements for both paths.

## Actionable Rule

1. Pace bulk NPU program loading (`~0.2 s` per `~75 MB` binary) when physical memory utilization approaches capacity, polling the OS VM swapout counter (`vm_stat`) after each load and aborting if swapouts increase.
2. Separate first-touch latency (after load or long idle) from steady-state latency in telemetry and benchmarks; never fold decompression latency into steady-state medians.
3. Measure competing execution paths that require large transient buffers (e.g. full-context prefill vs tiled/wavefront schedules) in isolated processes or memory phases so transient peaks do not force resident program eviction.

## Verification & Falsifier

- Sample OS VM counters (`vm_stat` swapouts, compressions, decompressions, wired pages) around every load step and every execution round.
- Confirm `delta(swapouts) == 0` throughout paced loading and all steady-state rounds, and verify decompression spikes occur exclusively on the first touch after load/idle.
- Falsifier: if swapouts remain nonzero even under paced loading with no transient buffers, the working set strictly exceeds physical RAM plus compressible headroom and requires reducing resident program count or weight precision.

## Pitfalls

- Any timing round whose VM swapout counter increments is corrupted by disk I/O and must be discarded.
- Idle periods between bursts allow the OS to re-compress resident NPU pages, causing the `+0.75 s` first-touch penalty to recur on the next cold burst.
- Checking memory fit during load alone is insufficient; transient activation/workspace peaks during inference determine true steady-state residency.
