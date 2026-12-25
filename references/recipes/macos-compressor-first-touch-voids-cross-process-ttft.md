---
id: macos-compressor-first-touch-voids-cross-process-ttft
op: e2e.pipeline
technique: unified-memory-compressor-artifact-gating
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory SoC (M1 Pro, 16 GiB unified memory)
regime: multi-process interleaved benchmarks alternating long-context (16K) and short-context (1K) prefill near unified-memory capacity
verdict: CONDITIONAL
effect: Under unified-memory pressure, an OS memory compressor compresses an idle process's pages during a sibling's 16K visit; the next 1K TTFT pays +213.7 ms (487.65 -> 701.31 ms, 97.2% on chunk 1) decompressing 82,198 pages (1.29 GiB) with 0 major faults and 0 swap-ins, creating false regressions that hit faster candidates harder in ratio terms.
model-scope: any model benchmarked across multiple processes and context tiers on memory-constrained unified-memory hosts
preconditions: Baseline and candidate run in separate processes on a shared unified-memory host near RAM capacity; a long-context run in one process precedes a short-context timed visit in an idle sibling process.
failure-modes: Monitoring only disk swap-outs or thermal throttling misses in-RAM OS page compression completely; blaming a faster candidate whose smaller denominator makes the same +210 ms stall a larger relative regression; adding an engine background keep-warm thread (fails to prevent OS compression and wastes resources); retrying benchmarks until noisy guards pass.
---

## Hardware & Mathematical Mechanism

On unified-memory operating systems with an in-RAM page compressor, host DRAM is shared across CPU processes, OS file cache, and GPU allocations. When Process A runs a memory-heavy `16K`-context prefill while Process B sits idle, the OS kernel reclaims physical pages by compressing Process B's resident pages in RAM rather than swapping to disk.

When Process B wakes up for a short `1K` prefill, its first prefill chunk (`512` tokens) synchronously faults and decompresses those resident pages on the CPU before GPU work completes. Because pages stay in compressed RAM, hardware/OS telemetry reports **0 major page faults and 0 disk swap-ins**, making the stall invisible to standard swap monitors:

| Metric (`M1 Pro`, 16 GiB, unmodified baseline) | Slow Post-16K `1K` Visit | Fast `1K` Median |
| --- | ---: | ---: |
| Total `1K` TTFT | `701.31 ms` (`+213.7 ms`) | `487.65 ms` |
| Prefill Chunk 1 (`512` tokens) | `422.27 ms` (`+207.7 ms` = `97.2%` of stall) | `214.59 ms` |
| Pages decompressed during visit | `82,198` (`1.29 GiB`) | `226–504` |
| OS compressor occupancy (before $\rightarrow$ after) | `4,293.2 -> 3,121.8 MB` | `3,071.8 MB` |

A `1K`-only schedule recorded `0 / 17` slow visits, whereas a 3-tier interleaved schedule triggered the stall in `5–6 / 20` baseline visits and `3 / 20` identical A/A control visits. Crucially, the stall is **additive** ($\Delta t \approx +210\text{ ms}$): a genuinely faster candidate (`444–462 ms` fast TTFT vs `477–503 ms` baseline) suffers a **larger percentage ratio jump** (`+46%` vs `+43%`) and trips relative regression guards more frequently than the slower baseline.

## Actionable Rule

1. Capture per-visit virtual-memory statistics (`vm_stat`: page decompressions, pages stored in compressor, compressor occupancy) alongside every timed request on unified-memory hosts.
2. Void benchmark blocks **arm-blind** whenever per-visit page decompressions exceed `10x` the run median or pre-visit compressor occupancy exceeds a fixed host threshold.
3. Eliminate the trigger structurally by either (a) issuing one untimed warm-up pre-touch request immediately before each timed short-context visit, or (b) executing context tiers in descending memory order (`16K -> 4K -> 1K`) within each process.
4. Never deploy a background keep-warm thread inside the inference runtime—it cannot override OS memory-pressure compression and adds scheduling/power noise.

## Verification & Falsifier

- Run a `1K`-only control versus a cross-process `16K -> 1K` interleaved schedule while logging `vm_stat` deltas per visit; confirm chunk-1 latency spikes correlate 1:1 with `> 10,000` page decompressions and compressor occupancy drops while major faults remain `0`.
- Verify that an A/A identical-binary test exhibits `0` slow-mode guard failures once pre-touch warmup or compressor-based block voiding is applied.

## Pitfalls

- Relying solely on `swapins == 0` and nominal thermal state certifies corrupted TTFT measurements as "clean."
- Concluding a candidate regressed on `1K` TTFT without checking A/A twin and baseline slow-visit rates misattributes an OS memory-pressure artifact to kernel code.
