---
id: quiet-box-and-nvtop-poller-trap
op: campaign.method
technique: quiet-host-clock-locking-and-paired-abab-benchmarking
bottleneck: measurement
hardware: NVIDIA GPU (all consumer and datacenter SMs)
regime: latency and throughput microbenchmarks and end-to-end decode evaluations
verdict: ANTI
effect: Eliminates catastrophic decode slowdowns (11-20 tok/s collapse from abandoned GPU pollers) and ~10% latency drift plus numerical KL variance caused by unlocked P-states and desktop GPU contention.
model-scope: any
preconditions: Any GPU performance comparison, default-tuning decision, or regression gate run on a workstation or shared host where telemetry pollers, display servers, or dynamic boost clocks may be active.
failure-modes: Leaving nvtop/gpustat/monitoring pollers running in background terminals; benchmarking with unlocked dynamic GPU clocks (thermal/P-state droop); comparing unpaired sequential runs across thermal drift instead of interleaved ABAB blocks.
---

## Hardware & Mathematical Mechanism
GPU kernel latency and memory throughput depend directly on SM clock frequency (`f_SM`), memory P-state (`P0` vs lower power states), and exclusive command-queue/L2 ownership:

1. **Telemetry poller interference:** Background NVML pollers (such as abandoned `nvtop` or `gpustat` sessions) repeatedly acquire driver management locks and trigger PCIe/PMU queries on a tight interval. On latency-sensitive decode loops with short kernels, these periodic driver stalls collapse end-to-end throughput down to `11–20 tok/s` and inject severe tail jitter.
2. **Unlocked boost & desktop contention:** Unpinned dynamic clocks drift `~10%` across thermal ramp-up and power throttling. Concurrent desktop compositor or browser GPU contexts preempt compute streams, flush L2 cache residency, and—when combined with non-deterministic scheduling or timing-dependent batching—can shift observed output distributions (KL drift) and invalidate small A/B deltas (`< 5%`).

Interleaved paired `ABAB` measurement under locked clocks cancels slow linear thermal/system drift: if drift is `d(t)`, comparing `(A1 + A2)/2` vs `(B1 + B2)/2` suppresses first-order monotonic bias while exposing any non-stationary run immediately.

## Actionable Rule
1. **Audit for a quiet box before every run:** Verify zero competing compute/graphics processes and zero background `nvtop`/`gpustat`/NVML pollers are attached to the target GPU (`nvidia-smi`, `pgrep`).
2. **Lock GPU clocks for the duration of the benchmark:** Pin graphics clocks to a sustainable fixed frequency (`nvidia-smi -lgc <MHz>,<MHz>`) and unconditionally reset on exit (`trap 'nvidia-smi -rgc' EXIT`).
3. **Compare strictly via interleaved paired `ABAB` runs:** Never compare a new run against a stale baseline from an earlier thermal state; reject any measurement where repeated `A` cells drift beyond noise tolerance.

## Verification & Falsifier
- **Pre-flight check:** Inspect `nvidia-smi --query-compute-apps=pid,process_name --format=csv` and `nvidia-smi --query-gpu=clocks.gr,clocks.mem,pstate,temperature.gpu --format=csv` before and after the benchmark to confirm fixed `clocks.gr`, `P0` state, and zero foreign GPU processes.
- **ABAB stability check:** Require `|A1 - A2| / mean(A)` and `|B1 - B2| / mean(B)` to be well below the claimed A-vs-B delta; if intra-variant spread approaches the inter-variant delta, discard the run as noisy.

## Pitfalls
- **Forgotten clock unlock:** Leaving `-lgc` active after a benchmark locks idle power high or caps later workloads; always wrap clock locking in a shell `EXIT` trap.
- **Frequency set above power limit:** Locking `-lgc` to peak boost frequency under a heavy compute workload still triggers hardware power-cap throttling (`clocks_throttle_reasons.sw_power_cap`); pin to a frequency the GPU sustains continuously without throttling.
- **Hidden display/browser VRAM tenants:** Even an idle browser tab with hardware acceleration holds GPU context state and periodically wakes the display/compositor queue.
