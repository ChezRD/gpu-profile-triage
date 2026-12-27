---
id: tile-major-dispatch-dedups-repeated-expert-reads
op: moe.grouped-gemm
technique: tile-major-threadgroup-remapping-cache-dedup
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M5-class, 80-core dual-die, 96 GB)
regime: speculative multi-row verify (B=1, L=3 rows, top-8 of 128 routed experts, NVFP4/MXFP8 weights, H=2304, per-pair M=1 GEMV)
verdict: WIN
effect: Remapping threadgroup dispatch from pair-major to tile-major captures ~95% of the unique-pair cache floor (48 expert visits 6.37 -> 5.27 ms vs 5.20 ms floor, TPOT +4.29% at 1K, +2.78% at 100K, -2.90% e2e) with 100% bitwise equality, whereas merging rows into one CTA regressed 6.36 -> 9.21-12.0 ms.
model-scope: MoE (top-K routed experts under speculative multi-row verification or small-batch decode)
preconditions: Unsorted small-batch route runs one M=1 GEMV per (row, expert) pair in pair-major order; routing exhibits substantial expert overlap across rows (~30% repeat rate); weight tile fits in L2/SLC across the remapped threadgroup reuse window
failure-modes: Merging all rows sharing an expert into a single CTA cuts threadgroup count and increases per-thread state 2-3x, destroying memory-level parallelism and regressing latency by 45-89%; low routing overlap (L=1) or a reuse window exceeding cache capacity eliminates the gain
---

## Hardware & Mathematical Mechanism
During speculative multi-row verification ($L = 3$ tokens, top-$K = 8$ of `128` experts $\Rightarrow 24$ `(row, expert)` pairs per layer), routing overlap causes `30-32%` of pairs to reference an expert already selected by another row (unique-pair fraction `0.698` at `1K` context, `0.676` at `100K`).

Under naive **pair-major** dispatch of per-pair $M=1$ quantized GEMVs, two rows hitting the same expert execute roughly one full expert pass apart—long after L2/SLC eviction—so DRAM reads scale linearly with total pairs rather than unique experts (`3.46 ms` for `8` pairs, `5.20 ms` for `16.7` unique pairs, `6.37 ms` for `24` pairs across `48` expert visits).

**Co-locate via tile-major remapping, do not merge rows:**
- **Tile-major CTA remapping (WIN):** Keep the exact per-pair $M=1$ GEMV thread body and total grid dimensions unchanged, remapping only the threadgroup ID so all `(row, expert)` pairs targeting the same `8`-row output tile execute back-to-back within a `~24`-threadgroup cache reuse window. Repeated weight tiles hit warm L2/SLC, dropping 48-visit expert time from `6.37 -> 5.27 ms` (`~95%` of the `5.20 ms` unique-pair floor; final tuned kernel sits at `0.97-1.00x` of the `5.082 ms` parallelism-limited attainable bound). Because every `(row, expert)` output runs the identical arithmetic body on identical data, outputs are **bitwise identical by construction**.
- **Row-merging "owner" CTA (ANTI):** Having one CTA load each unique expert weight once and loop over all `2-3` rows selecting it regressed 48-visit time from `6.36 ms` to `9.21 ms` (dynamic loop) and `11.7-12.0 ms` (unrolled). Reducing CTA count while increasing per-thread accumulator state `2-3x` destroyed memory-level parallelism (MLP) far more than the `~30%` DRAM byte reduction saved.

End-to-end impact: paired TPOT improved `+4.29%` at `1K` (`14.35 -> 13.73 ms`) and `+2.78%` at `100K` (`18.50 -> 17.98 ms`), cutting full workload wall time `-2.90%` (`503.12 -> 488.55 s`) with zero token or acceptance-rate drift.

## Actionable Rule
1. Measure actual `(row, expert)` repeat fraction on real routed traffic and establish the unique-pair latency floor by replaying only unique pairs alongside full $L$-row pairs.
2. Preserve the per-pair $M=1$ GEMV inner loop and grid parallelism; remap only threadgroup scheduling order to **tile-major** so repeated expert tiles land adjacent in execution order within the cache reuse window.
3. Do not collapse multiple rows into a single "owner" CTA unless hardware counters explicitly prove excess occupancy and register headroom.

## Verification & Falsifier
- Assert bitwise equality (`array_equal`) per `(row, expert)` visit across all quantization formats (`NVFP4`, `MXFP8`, `w13`, `w2`) and verify multi-step verify logits/state match sequential `L=1` decode exactly.
- Confirm measured remapped expert time approaches the unique-pair replay floor (`5.27 ms` vs `5.20 ms`); if it stays near the naive `6.37 ms` time, the cache reuse window exceeds L2/SLC capacity.

## Pitfalls
- On multi-die unified GPUs, cross-die cache coherence and threadgroup placement affect reuse distance; re-measure the unique-pair floor on single-die or different cache-hierarchy parts.
- At long context (`100K`), KV-attention time grows as a fraction of step latency, attenuating MoE decode speedup (`-4.1%` at `1K` vs `-2.5%` at `100K`).
- Sorted prefill routes (`M >> 1` per expert) already batch rows per expert in a grouped GEMM; this technique applies specifically to unsorted small-batch/verify per-pair `M=1` GEMV paths.
