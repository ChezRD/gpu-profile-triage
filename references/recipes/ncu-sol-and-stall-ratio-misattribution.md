# `ncu-sol-and-stall-ratio-misattribution`

- **Op:** `profiling.methodology`
- **Bottleneck:** `measurement`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Reading Nsight Compute `Memory Throughput (SOL%) > 80%` as DRAM-bandwidth-bound (when `L1TEX`/`SMEM` bank conflicts alone drive `Memory SOL% = 80.58%` at `2.07% DRAM`), or measuring L2-resident kernels under default `--cache-control all` (`50.0%` artificial L2 hit vs `99.83%` warm), misclassifies the bottleneck and sends optimization down the wrong axis.

## Mechanism & Math
1. **SOL% is a `max()` aggregator, not DRAM%:** `Memory Throughput` in `SpeedOfLight` equals $\max(\text{DRAM\%}, \text{L2\%}, \text{L1/TEX\%}, \text{SMEM\%})$. A kernel throttled by 32-way shared-memory bank conflicts or uncoalesced L1 sector replays saturates `L1TEX` (`>80%`), lighting up `Memory SOL% > 80%` even when off-chip `DRAM Throughput` is `<5%`. Similarly, `Compute SOL% < 40%` AND `Memory SOL% < 40%` with `Achieved Occupancy > 50%` is **Instruction/Issue/Latency-bound**, not occupancy-bound.
2. **Stall-reason separation:** `mio_throttle` measures LSU/shared-memory/MUFU queue backpressure (fixed by 128-bit vectorization, splitting `cp.async` bursts, `LDSM.x4`, or removing `__constant__` LUT divergence); `lg_throttle` measures local/global load-store scheduler throttling; `no_instruction` can stem from I-cache misses due to binary bloat or small-grid starvation — never blindly unroll loops on `no_instruction` alone.
3. **Replay cache-flush distortion:** `ncu` defaults to `--cache-control all`, flushing L1 and L2 between multi-pass replays. For L2-resident decode/state kernels (`working_set < L2_size`), this artificially halves L2 hit rate and inflates `dram__bytes` / `DRAM%` relative to steady-state execution.
4. **JIT/autotune launch pollution:** Profiling with `--launch-skip 5..10` on autotuned kernels can still capture an autotuning probe launch (which sweeps 20+ candidates) unless bracketed by `cudaProfilerStart()`/`cudaProfilerStop()` with `--profile-from-start off` after warmup.

## Actionable Rule
1. Never diagnose DRAM bandwidth saturation from `SpeedOfLight` `Memory Throughput %` alone; always inspect `dram__throughput`, `lts__throughput`, `l1tex__throughput`, and `l1tex__data_bank_conflicts_*` together.
2. For L2-resident workloads (`working_set <= 0.75 * L2_size`), compare `--cache-control all` (cold-cache bound) against `--cache-control none` (steady-state warm L2 behavior) with `--clock-control none` under externally locked SM clocks (`2535 MHz`).
3. When `Compute SOL% < 40%`, `Memory SOL% < 40%`, and `Achieved Occupancy > 50%`, inspect `InstructionStats` + `WarpStateStats` (`no_instruction`, `short_scoreboard`, `wait`, `barrier`) instead of chasing occupancy.
4. Isolate JIT/autotuned kernels via `cudaProfilerStart()`/`Stop()` + `--profile-from-start off` after >= 20 warmup runs, never guessing a small `--launch-skip`.

## Verification & Falsifier
- **Silicon probe (`ncu 2026.3.1.0` on RTX 4060 Ti `sm_89`):**
 - `smem_bc_kernel` (32-way SMEM bank conflict) measured `Memory Throughput (SOL%) = 80.58%` and `L1/TEX Cache Throughput = 83.05%`, while `DRAM Throughput = 2.07%` (`5.80 GB/s`) and `L2 = 0.35%`.
 - `l2_resident_kernel` (`4 MiB` << `32 MiB` L2) measured **`50.0%` L2 Hit Rate** (`49.58%..50.45%`) under default `--cache-control all`, vs **`98.56%..99.83%` L2 Hit Rate** on warm launches under `--cache-control none`.

## Pitfalls
- Reading `ncu --csv` `Metric Name == "Memory Throughput"` without filtering `Section Name`: it appears in `SpeedOfLight` as `%` and in `MemoryWorkloadAnalysis` as `byte/s`.
- Profiling Blackwell consumer GeForce (`sm_120`) with `sm_100` datacenter assumptions: `sm_120` lacks TMA/TMEM/`tcgen05` and has different pipe ratios; always verify `sm_arch` capabilities explicitly.
