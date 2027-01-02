# `cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `measurement`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Benchmarking sub-L2 kernels without a read-only `>= 2x L2` flush inflates measured bandwidth `5.3x-7.0x` on `32 MiB` L2 (`1,357` vs `249 GB/s`), while flushing via `cudaMemset` leaves dirty L2 writebacks that artificially slow the timed kernel by `-21% to -23%`.

## Mechanism & Math
1. **Warm-L2 illusion:** If a kernel's working set $W \le C_{\text{L2}}$ (`32 MiB` on `sm_89`), back-to-back iterations serve nearly 100% from L2 (`~1.2–1.35 TB/s` on `sm_89`) instead of DRAM (`~250–265 GB/s` attainable). Even an isolated `cudaEventRecord` loop with an under-sized flush $F < 2 C_{\text{L2}} - W$ fails to evict $W$ (`16 MiB + 16 MiB = 32 MiB -> 1,074 GB/s` L2 hit).
2. **`cudaMemset` dirty-writeback penalty:** Zeroing a `2 * C_L2` buffer via `cudaMemset` fills L2 lines with **dirty** zeroed sectors. When the immediately following timed kernel reads cold DRAM, L2 must evict and write back those dirty lines to DRAM concurrently with the kernel's reads, consuming DRAM write/turnaround bandwidth and depressing measured throughput by `21%–23%` even after `cudaDeviceSynchronize()`.

## Actionable Rule
- For decode/streaming microbenchmarks modeling cold-from-DRAM weights, flush L2 between **every** timed iteration using a **read-only kernel** scanning a scratch buffer of size $F \ge 2 \times \text{l2CacheSize}$ (e.g., `64 MiB` on `sm_89`), preceded by `>= 200` warmup iterations to stabilize SM clocks.
- Bracket each individual kernel invocation with isolated `cudaEventRecord` pairs (synchronizing once after the loop or per-iter outside the event pair) and report the **median**. Never use `cudaMemset` as the L2 cache-eviction primitive when measuring read-heavy DRAM ceilings.

## Verification & Falsifier
- **Probe 1/1b (`sm_89`, `2535 MHz`, `32 MiB` L2):**
 - `16 MiB` tensor: `warm_batch = 0.0136 ms (1229.6 GB/s)` vs `read_flush_64M = 0.0721 ms (232.8 GB/s)` (**5.30x** inflation) vs `memset_64M + sync = 0.0905 ms (185.5 GB/s)` (**-21.3%** dirty-writeback bias).
 - `64 MiB` tensor: `read_flush_64M = 0.2555 ms (262.7 GB/s)` vs `memset_64M + sync = 0.3292 ms (203.9 GB/s)` (**-22.2%** bias).
- **Falsifier:** If `working_set > 4 * l2CacheSize` and `read_flush` matches `warm_batch` within `3%`, L2 residency is already negligible; if `cudaMemset` matches `read_flush` within `2%` on a given architecture, writeback contention is not active.

## Pitfalls
- Do not skip warmup before the first timed event: cold P-state ramp (`P8 -> P0`) masks cache effects under `~50` warmups.
- Do not apply cold-L2 flushes when modeling **intra-layer L2 reuse** (e.g., batched prefill activations reused across adjacent projections); match the flush policy to the production cache regime.
