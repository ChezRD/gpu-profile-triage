# `warmup-bucket-holes-and-truncated-log-bias`

- **Op:** `campaign.method`
- **Bottleneck:** `measurement`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Warming up only coarse graph buckets (`32, 64, 128`) leaves intermediate aligned JIT buckets (`160, 224`) compiling mid-run (`2.31x` CV spikes), while suite-wide determinism flags (`ignore-eos`) or reader-side log-settle polling silently bias metrics without raising errors.

## Mechanism & Math
Three distinct measurement-methodology failures masquerade as kernel regressions or random noise:
1. **Warmup-bucket granularity mismatch:** Kernel JIT/autotune caches often key on a finer granularity (e.g., `ceil(B, 32)`) than CUDA Graph capture buckets (`{32, 64, 96, 128, 192, 256, ...}`). Uncovered intermediate buckets (`160, 224`) trigger `nvcc`/`ptxas` compilation (`~1–3 s` stalls) on whatever live iteration happens to hit that batch size, inflating run-to-run CV up to `~40%` (`2.31×` variance). Similarly, applying a global warmup cap (`max_warmup_tokens = 8192`) to protect one kernel leaves larger legal shapes unwarmed.
2. **Suite-wide determinism flag interference:** A harness flag added to stabilize one metric can randomize another — e.g., forcing generation past natural EOS stabilizes plain-decode token count, yet forces speculative drafters onto out-of-distribution post-EOS text where acceptance rate becomes arbitrary RNG noise.
3. **Reader-inferred completeness ("poll until file stops growing"):** Polling an output/trace file until line count stabilizes across two reads latches onto mid-flush pauses on buffered or multi-process aggregate file descriptors, silently averaging a *prefix* of iterations into a plausible-looking but biased mean.

## Actionable Rule
1. Enumerate the **exact** kernel/JIT specialization key (e.g., every 32-aligned batch bucket up to `max_batch`, every served branch/mode) in an explicit prewarm loop; never assume graph-capture buckets or `launch-skip 5..10` cover autotuned/JIT kernels (use `>= 20` warmups or `cudaProfilerStart/Stop`).
2. Record all harness determinism knobs in benchmark comparison keys, and never enable post-EOS continuation (`ignore-eos`) when measuring speculative acceptance rates.
3. Require a **writer-emitted completion signal** (reaped process exit + `.done` sentinel file or explicit row-count assertion `rows == expected_iters`) before parsing benchmark logs — never reader-side "size-unchanged" heuristics.

## Verification & Falsifier
- **Empirical stabilization evidence:**
 - Prewarming all 32-aligned buckets eliminated mid-run `3.1 s` JIT stalls in `_prepare_inputs` (iterations 140/144/149), collapsing rep-to-rep throughput spread from **`2.31×` (CV `~40%`)** down to **`0.99×` (CV `0.24%`)**.
 - Strict profiling stabilization requires `launch-skip >= 20` (or explicit `cudaProfilerStart/Stop`) for JIT/autotuned kernels and flags `> ±2%` inconsistent spread as unstable rather than attributing it to kernel math.
- **Falsifier:** Diff expected iteration count vs parsed iteration count in logs (`parsed_iters < expected_iters` proves truncated-log bias), and check `nsys` OS-runtime/CPU backtraces during spike iterations for `nvcc`/`ptxas`/`dlopen` frames.

## Pitfalls
- Fixing a high-CV benchmark by widening the tolerance (`±2% -> ±10%`) or inflating `run_count` to dilute a `3 s` JIT stall masks the underlying warmup hole instead of fixing it.
