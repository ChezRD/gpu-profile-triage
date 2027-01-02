---
id: xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d
op: e2e.pipeline
technique: xe-kmd-bcs0-choke-bypass-by-cpu-48k-cliff-and-fused-eu-h2d-overlap
bottleneck: engine-contention
hardware: Intel Arc / Xe1 (acm-g10 / DG2; Linux `xe` KMD 7.0 + Level Zero / IGC 26.44)
regime: overlapping PCIe H2D weight streaming with active `CCS0` compute (MoE XMX, GDDR6 streaming, recurrent scan, dequant) on Linux `xe` KMD 7.0 + L0 26.44
verdict: WIN
effect: Concurrent `BCS0` H2D chokes active `CCS0` compute `2.05-7.03x` (`prio=LOW` ignored) and separate unordered `CCS0` launches serialize (`0%` overlap); host `by_cpu=1` direct BAR writes (`<= 48 KiB` cliff while `>= 52 KiB` silently falls back to `BCS0`) reach `7.86-7.93 GB/s` at `+0.9%` compute cost, while intra-kernel `fused_eu_h2d` (`4-8` head WGs `wg < n_cp` + adaptive `comp_done` early-exit) hits `10.8-11.3 GB/s` (`11.17 GB/s` hybrid with `CPU 3T x 32 KiB`) at `1.00x` compute time on recurrent kernels (`diff=0`).
model-scope: any weight-streamed MoE or out-of-core LLM/compute runtime overlapping H2D with `CCS0` kernels on Intel Arc DG2 (`xe` KMD)
preconditions: runtime overlaps H2D PCIe transfers with active `CCS0` compute on Linux `xe` KMD 7.0 + Level Zero 26.44
failure-modes: severe `2.05-7.03x` compute slowdown from concurrent `BCS0` H2D, silent `BCS0` fallback and half throughput when CPU copy slice size crosses `48 KiB -> 52-64 KiB`, `0%` overlap on separate unordered `CCS0` launches or tail-placed copy WGs, and IGC `26.44` miscompile if `fused_eu_h2d` is placed in a `split_work_group_barrier` kernel
---

## Hardware & Mathematical Mechanism

Silicon-verified across isolated microbenchmarks and live 40-layer sparse MoE prefill on Intel Arc A750 (`acm-g10` / DG2, PCIe 3.0 x16 `11.27 GB/s` H2D, 1-ch DDR4-3000 `16.57 GB/s` host, Linux `7.0` `xe` KMD, Level Zero / IGC `26.44`, `DMESG_DELTA=0`):

| H2D Transport Overlap Strategy | Concurrent H2D Throughput | Compute Impact (`CCS0`) | Key Mechanism / Cliff |
|---|---|---|---|
| Concurrent `BCS0` H2D (scattered `1.43 MiB` / contig `210 MiB`) | `9.7-11.2 GB/s` | **`5.56-7.03x` MoE**, `2.20-4.26x` `bw_stream`, `2.05x` `xmx_heavy` | `prio=LOW` ignored (`38.49 ms`); `256 KiB` chunks `3.61x @ 9.75 GB/s`, `64 KiB` `1.48x @ 5.11 GB/s` |
| Separate unordered `CCS0` compute + EU-copy launches | `11.27 GB/s` (serial) | **`0%` interval overlap** (`wk=[0..18.16]`, `eu=[18.16..36.76 ms]`) | Unordered `CCS0` command list serializes separate launches across `2/4/8/14` copy WGs |
| Host `by_cpu=1` BAR writes (`3-4T x 32 KiB`, `0u` host USM) | **`7.86-7.93 GB/s`** | **`+0.9%` MoE (`6.90 -> 6.96 ms/L`)**, `1.001x` `xmx_heavy` | Strictly `<= 48 KiB` (`32K/48K=1`, **`52K/64K=0` drops to `BCS0`**, `4.54-5.18 GB/s`, `9.33 ms/L`) |
| Intra-kernel `fused_eu_h2d` (`4-8` **head** WGs `wg < n_cp`) | **`9.93-10.91 GB/s`** (solo EU `11.27-11.30 GB/s` at `4-8` WGs) | **`1.00x` recurrent (`2.639 -> 2.647 ms`)**, `1.14x` GDDR6 (`86.9%` hidden), `50-52%` hidden on `xmx_heavy` | **Head (`wg < n_cp`)** saves `9.47 ms`, strided `9.34 ms`, **tail (`wg >= nwg - n_cp`) = `0%` (`-0.23 ms`)** |
| Hybrid `CPU 3T x 32 KiB \|\| fused_eu_h2d` (recurrent) | **`11.03-11.17 GB/s`** (`EU 5.37-5.83` + `CPU 5.34-5.66`) | **`1.000-1.006x`** (`2.628 -> 2.627-2.643 ms`) | Zero `BCS0`, zero `2u`, saturates PCIe 3.0 x16 |

1. **The `48 KiB -> 52 KiB` Level Zero `by_cpu=1` Cliff & `2-3T x 32-48 KiB` Scaling:** Level Zero `26.44` executes `zeCommandListAppendMemoryCopy` via CPU direct BAR writes (`by_cpu=1`, zero `BCS0`) strictly for H2D when `size <= 48 KiB` (`32/48 KiB = 1`, `52/64 KiB = 0`). Sweeping host worker threads on separate immediate command lists (`128 MiB` `0u` host USM): at `32 KiB`, `1T = 7.22 GB/s`, `2T = 7.81 GB/s`, **`3T = 7.87 GB/s` (peak, `+0.9%` compute cost, `0.01 ms` enqueue impact)**, `4T = 7.44 GB/s` (write-combining contention); at `48 KiB`, `1T = 7.46`, `2-3T = 7.87-7.88`, `4T = 7.48 GB/s`. Crossing to `52 KiB` (`+4 KiB`) silently falls back to single-queue `BCS0`, collapsing throughput across all `1-4T` to `4.46-4.81 GB/s` (`-40%`) and re-introducing `BCS0` compute choke (`6.97 -> 9.33 ms/L`). Core pinning, `64 KiB` L2-tile staging, and pageable `malloc` are equal or slower (`7.16-7.73 GB/s`).
2. **Adaptive Intra-Kernel `fused_eu_h2d`:** Dedicating `4-8` head work-groups (`wg < n_cp`) inside a standard `barrier()` compute kernel to pull `32 KiB` (`2048 x uint4`) `{src, dst}` chunks from a flat job cursor (`atomic_add(ctrl, 1)`), with an adaptive `comp_done` early-exit (`atomic_dec(ctrl + 1)` at compute-WG epilogue so copy WGs exit within `<= 32 KiB` / `3 us` once compute finishes), achieves true same-dispatch overlap (`diff=0`, `0 B` spill across 2-launch `209.9 MiB` cursor handoff, codebook dequant `9.93-10.81 GB/s`, fused norm+quant `7.62 GB/s`).

## Actionable Rule

1. Forbid concurrent `BCS0` H2D alongside active `CCS0` compute on Linux `xe` KMD `7.0` + `26.44`; use `CPU 3-4T x 32 KiB` (`by_cpu=1`, strictly `<= 48 KiB`) and/or intra-kernel **`fused_eu_h2d`** (`4-8` head WGs `wg < n_cp` + adaptive `comp_done` early-exit) to reach `10.8-11.3 GB/s`.
2. Inject `fused_eu_h2d` strictly into kernels using regular `barrier(CLK_LOCAL_MEM_FENCE)` — never into kernels using `cl_intel_split_work_group_barrier` on IGC `26.44`.

## Verification & Falsifier

- Probe the `by_cpu=1` cutoff on any new L0 release by sweeping copy sizes `32/48/52/64 KiB` alongside an active compute kernel and checking both `slowdown <= 1.02x` and `[start..end]` timestamp overlap.
- Verify `fused_eu_h2d` with a 2-launch cursor parity test (`diff=0` on both compute output and copied destination bytes, `0 B` spill, `DMESG_DELTA=0`).
- **Falsifier:** If a future `xe` KMD or Xe2 (`bmg-g21`) fixes `BCS0 || CCS0` contention (`slowdown <= 1.05x` on real MoE XMX + dequant), `BCS0` async H2D can be re-enabled directly.

## Pitfalls

- Setting CPU slice size to `64 KiB` instead of `<= 48 KiB` silently triggers the Level Zero `BCS0` fallback, cutting throughput nearly in half and re-introducing `BCS0` choke.
- Placing `fused_eu_h2d` copy work-groups at the tail (`wg >= nwg - n_cp`) instead of the head (`wg < n_cp`) destroys multi-wave overlap (`0%` hidden).
- Trusting `end - start` duration without checking `[kernelStart..kernelEnd]` interval overlap masks `0%` concurrency on separate unordered `CCS0` launches.

## Related Recipes

- [xe1-igc2644-split-work-group-barrier-early-return-miscompile](xe1-igc2644-split-work-group-barrier-early-return-miscompile.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock](xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock.md)
- [xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h](xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h.md)
- [xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes](xe1-vram-ring-ev-free-race-hybrid-eu-pct-and-qsa-drain-spikes.md)
- [copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover](../moe-distributed/copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover.md)
