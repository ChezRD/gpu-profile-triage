---
id: xe1-l3-16mib-warm-queue-illusion-event-flush-and-fill-parity
op: e2e.pipeline
technique: xe1-l3-16mib-cold-flush-queue-persistence-event-flush-and-warmup-floor
bottleneck: measurement
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 16 MiB unified L3, 424 GB/s GDDR6, xe KMD 7.0 + L0/OCL 26.44)
regime: cold-GDDR6 vs warm-L3 streaming bandwidth microbenchmarks, per-launch event syncs, and SLPC clock warmup on DG2
verdict: CONDITIONAL
effect: On DG2's `16 MiB` unified L3, queued back-to-back launches keep `4-16 MiB` buffers L3-resident (`649.5-1,006.7 GB/s`, `2.42-3.11x` warm-L3 inflation vs `268-348 GB/s` cold GDDR6), whereas per-launch `clWaitForEvents` implicitly flushes L3 (`649.5 -> 244.0 GB/s` at `4 MiB`); unlike CUDA's `-21..-23%` `cudaMemset` dirty-writeback penalty, queued `clEnqueueFillBuffer(64 MiB)` matches `read_flush(64 MiB)` (`0.987-1.011x`), and `xe` KMD's `600 -> 2000 MHz` ramp requires `>= 50-100 ms` warmup (short 8-iter warmups read `2.5x` slow).
model-scope: any streaming-bandwidth, decode-GEMV, or cache-residency microbenchmark on Intel Arc DG2
preconditions: benchmarking tensors `<= 16 MiB` (inside DG2 unified L3) or measuring short kernels on Linux `xe` KMD with dynamic `min_freq=600`
failure-modes: inflated `2.42-3.11x` bandwidth readings from back-to-back queued L3 hits on `<= 16 MiB` buffers, accidental L3 destruction (`-62%`) from calling `clWaitForEvents` between consecutive launches in an L3-reuse test, and `2.5x` cold-clock bias from `< 10 ms` warmups
---

## Hardware & Mathematical Mechanism

Measured live on Intel Arc A750 (`acm-g10` / DG2, `16 MiB` unified L3, `424 GB/s` GDDR6, `xe` KMD `7.0`, OpenCL/L0 `26.44`, `>= 100 ms` warmup, `DMESG_DELTA = 0`):

| Tensor Size | Intra-Kernel 8-Pass (L3) | Queued Back-to-Back (`warm_q`, no `clFinish`) | Per-Iter `clWaitForEvents` | Queued `read_flush(64M)` | Queued `fillBuffer(64M)` | `warm_q / rflush64` | `fill64 / rflush64` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4 MiB` | `843.3 GB/s` | **`649.5 GB/s`** | `244.0 GB/s` | `268.4 GB/s` | `264.9 GB/s` | **`2.42x`** | `0.987x` |
| `8 MiB` | `888.6 GB/s` | **`885.0 GB/s`** | `262.3 GB/s` | `305.0 GB/s` | `301.6 GB/s` | **`2.90x`** | `0.989x` |
| `12 MiB` | `904.8 GB/s` | **`966.4 GB/s`** | `278.3 GB/s` | `310.5 GB/s` | `312.1 GB/s` | **`3.11x`** | `1.005x` |
| `16 MiB` | `911.2 GB/s` | **`1,006.7 GB/s`** | — | `347.9 GB/s` | `350.1 GB/s` | **`2.89x`** | `1.007x` |
| `32 MiB` | `406.1 GB/s` | `358.3 GB/s` | `286.8 GB/s` | `352.8 GB/s` | `356.7 GB/s` | `1.02x` | `1.011x` |
| `64 MiB` | `378.6 GB/s` | `356.5 GB/s` | `307.7 GB/s` | `358.9 GB/s` | `356.9 GB/s` | `0.99x` | `0.994x` |

1. **Queued Warm-L3 Illusion (`2.42-3.11x`) vs Per-Launch `clWaitForEvents` Implicit Flush:** On an in-order OpenCL/L0 queue without host waits between dispatches, working sets `<= 16 MiB` remain resident in DG2's unified L3 across consecutive kernel launches (`649.5-1,006.7 GB/s`, matching intra-kernel 8-pass L3 reuse at `843-911 GB/s`). Inserting `clWaitForEvents` / `clFinish` between individual launches implicitly invalidates L3 between dispatches (`649.5 -> 244.0 GB/s` at `4 MiB`), masking cross-kernel L3 reuse when modeling chained transformer projections!
2. **Zero `clEnqueueFillBuffer` Dirty-Writeback Penalty on DG2:** Unlike NVIDIA Ada (`sm_89`), where `cudaMemset(64 MiB)` leaves dirty L2 lines that depress the next kernel's read bandwidth by `-21.3..-22.2%`, queued `clEnqueueFillBuffer(64 MiB)` on DG2 matches a read-only `64 MiB` scan (`fill64 / rflush64 = 0.987-1.011x`). Still, prefer a read-only `>= 2-4x L3` (`32-64 MiB`) flush kernel for cross-vendor portability and to avoid `clEnqueueFillBuffer` host-sync wrappers.
3. **`>= 50-100 ms` Clock Ramp Floor on `xe` KMD:** When `min_freq = 600 MHz` and `max_freq = 2000 MHz`, warming up with only `8` sub-millisecond launches (`~1 ms` total) leaves the first timed kernel stuck mid-ramp (`448.5` vs `1,116.5 Gops/s` = `2.49x` slow). Always warm up for `>= 50-100 ms` of cumulative GPU time (or lock `min_freq == max_freq`) before timing.

## Actionable Rule

1. For cold-GDDR6 streaming/decode microbenchmarks on DG2 (`16 MiB` L3), flush L3 between iterations with a read-only `>= 32-64 MiB` (`2-4x L3`) scan kernel — never benchmark `<= 16 MiB` tensors back-to-back on a single queue without flushing (`2.42-3.11x` false inflation).
2. When benchmarking **cross-kernel L3 reuse** (e.g., consecutive projections sharing `<= 16 MiB` activations), enqueue the batch without per-launch `clWaitForEvents`/`clFinish` and read profiling timestamps once at batch end.
3. Warm up the GPU for `>= 50-100 ms` cumulative execution time (or lock `min_freq == max_freq`) before recording any median, and interleave candidates `A/B/B/A`.

## Verification & Falsifier

- Compare `warm_q` vs `rflush64_q` on a `12 MiB` buffer (`~966` vs `~311 GB/s`, `~3.1x`) and verify `32-64 MiB` cold reads converge within `<= 2%` between `warm_q` and `rflush64_q`.
- **Falsifier:** On larger-L3 Xe2 (`bmg-g21`, `18 MiB` L2) or future GPUs, scale the read-only flush buffer to `>= 2-4x` device L3/L2 cache size (`ze_device_cache_properties_t.cacheSize`).

## Pitfalls

- Timing each kernel with `clEnqueueNDRangeKernel -> clWaitForEvents` in a loop accidentally flushes L3 on every step, under-measuring real queued cross-kernel L3 reuse by up to `3.1x`.
- Running 5-10 short warmup iterations (`< 5 ms` total) on `xe` KMD (`min_freq=600`) leaves the first benchmark variant `~2.5x` slower than the second variant.

## Related Recipes

- [xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology](xe1-dg2-power-reset-08-00-0-xe-dmesg-and-microbench-methodology.md)
- [xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks](xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks.md)
- [cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion](../pipeline-autonomy/cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion.md)
