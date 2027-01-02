# `cpu-moe-offload-ccx-numa-thread-sweep-and-dimm-thermal-trap`

- **Op:** `moe.offload`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** On hybrid CPU/GPU MoE offload, setting `--threads` to all logical cores (`46+` across CCX/NUMA boundaries) saturates L3 coherency and barrier sync while collapsing decode throughput, and uncooled multi-channel DIMMs silently thermally throttle sustained MoE decode by `3.4×` (`22.7 -> 6.6 tok/s`) within minutes even while the GPU stays cold.

## Mechanism & Math
Under MoE offloading, end-to-end decode step latency follows the additive miss law:
$$T_{\text{decode}} = T_{\text{GPU,const}} + \mathbb{E}[\text{misses/tok}] \times T_{\text{miss}}$$
When cold decode experts live in host RAM, host memory bandwidth (e.g., `8`-channel DDR4 `~82 GB/s` or `8–12`-channel DDR5) is `3–6×` higher than consumer `PCIe 3.0 x16` (`~13 GB/s`) or `PCIe 4.0 x8`, so cold `B=1` decode misses execute faster on the CPU lane while large prefill batches (`N >= 2048..57.6K` tokens per weight load) amortize PCIe DMA into VRAM (see [moe-pcie-vs-cpu-reuse-threshold-and-kv-pin-clash.md](moe-pcie-vs-cpu-reuse-threshold-and-kv-pin-clash.md)).

Three host-side failure modes destroy CPU-lane MoE decode speed even when GPU kernels are optimal:
1. **CCX / CCD & NUMA Thread-Saturation Cliff (`--threads all-cores`):** CPU-offloaded MoE decode is strictly DRAM-bandwidth-bound. Memory channels saturate well below total core count (typically `8–24` physical cores on `8`-channel servers). Spawning `46+` threads across CCX/CCD and NUMA boundaries adds zero extra DRAM bandwidth while triggering cross-CCX L3 cache-coherency storms, spin-barrier contention (`MulMat` barriers), and cross-socket Infinity Fabric / UPI latency cliffs — collapsing decode throughput dramatically compared to tuned physical thread counts.
2. **Unbalanced RAM Channels & NUMA Placement:** Default OS first-touch allocation pins all offloaded expert tensors onto a single NUMA node or subset of channels. Populating and interleaving across all memory channels scales bandwidth linearly (`8`-channel vs `4`-channel DDR4 yields `~+20%` MoE decode throughput on identical GPUs).
3. **DIMM Thermal Throttling (Silent Sustained-BW Decay):** Unlike bursty desktop workloads, continuous MoE CPU-offload drives host DRAM channels at `100%` sustained read utilization. High-density DDR4/DDR5 DIMMs (especially DDR5 modules with on-board PMICs) without direct airflow cross thermal limits (`>85 °C`) within minutes; the memory controller silently injects wait states or drops DRAM clock ratios, dragging sustained decode from `22.7 -> 6.6 tok/s` (`-71%`) while GPU utilization, GPU temperature, and GPU clocks look completely normal.

## Actionable Rule
1. **Never pass `--threads all-cores` blindly for MoE decode:** Sweep physical thread counts (`8`, `16`, `24`, `32`) separately for decode (`--threads`) vs batched prefill (`--threads-batch`), stopping at the DRAM-bandwidth knee before cross-CCX barrier latency rises.
2. **Match NUMA topology to socket layout:**
   - Single-socket multi-channel (e.g., `NPS1` / `SNC=Disable`): interleave offloaded weights across all channels (`numactl --interleave=all`) so every memory controller contributes equally.
   - Dual-socket / `NPS4`: bind CPU workers and local weight shards to the NUMA node adjacent to the offloading GPU's PCIe root complex (or replicate hot shared tensors per node if RAM allows); never let threads on Node 0 pull cold experts across UPI/IF from Node 1.
3. **Separate cold decode vs prefill paths:** Keep always-active tensors (attention, shared experts, norms, router) and fit smaller MoEs (`<= 14 GB` non-uniform quants) `100%` in VRAM (`0` bus misses); on `100B–600B` MoEs, execute cold `B=1` decode misses on the tuned CPU lane and stream prefill weights via batched DMA (`1` expert load amortized over `2K–57K` tokens).
4. **Always run a 5–10 minute thermal soak with DIMM sensors:** Log per-minute `tok/s` alongside `lm-sensors` (`spd5118` / `jc42` DIMM temps) and `nvidia-smi` clocks; add direct airflow over RAM banks whenever sustained `tok/s` drifts downward at constant GPU clocks.

## Verification & Falsifier
- **Evidence (live 6C/12T host calibration + multi-GPU/CPU server MoE sweeps):**
  - **Live local 6C/12T host (`256 MiB` cold RAM streaming + `4 MiB` barrier-synchronized MoE expert chunks + `20,000` `pthread_barrier_wait`):**
    - `1 -> 4` physical threads scales cold RAM bandwidth linearly `13.24 -> 46.91 GB/s` (channels saturate by `4–6` physical cores).
    - Moving from `6` physical cores to `12` logical SMT threads triples barrier latency (`3.38 -> 10.64 us`, **`3.15×`**) and drops `4 MiB` barrier-synced expert throughput by **`-19.2%`** (`39.26 -> 31.74 GB/s`; at `24` oversubscribed threads, barrier jumps `6.5×` to `22.10 us` and `4 MiB` drops to `31.24 GB/s`).
  - **Server MoE offload sweeps (`148` runs, `PCIe 3.0` + `8`-channel DDR4):** `8`-channel vs `4`-channel DDR4 adds `+20%` MoE decode; `46` threads across CCX/NUMA collapses decode vs swept `8–24` physical threads; uncooled DIMMs throttle MoE decode `22.7 -> 6.6 tok/s` within minutes; CPU-lane cold decode beats PCIe `13 GB/s` copying by `+17%` while DMA-batched prefill (`1` load per `57.6K` tokens) jumps `420 -> 1,510 tok/s`.
- **Falsifier:** Measure `tok/s` at `t=0..10 min` across `threads ∈ {physical/2, physical, all-logical}` with `numactl --interleave=all` vs default policy and log DIMM temperatures. If physical cores beat `all-logical` SMT or `tok/s` drops `>10%` after 5 minutes at constant GPU clocks and context length, the bottleneck is host CCX/NUMA/SMT barrier contention or DIMM throttling — not GPU kernels.

## Pitfalls
- Tuning MoE offload flags on a 30-token cold microbenchmark misses both the 5-minute DIMM thermal cliff and multi-turn cache warm-up; always validate on a multi-turn sustained replay (see [two-turn-replay-parity-and-multi-context-gate.md](../pipeline-autonomy/two-turn-replay-parity-and-multi-context-gate.md) and [moe-speculative-expert-budgeting-cache-aware-pruning-and-skew-entropy.md](moe-speculative-expert-budgeting-cache-aware-pruning-and-skew-entropy.md)).
- Enabling SMT/hyperthreads on bandwidth-bound MoE decode rarely adds memory throughput and doubles barrier arrival latency.
