---
id: dispatch-removal-pays-only-on-the-critical-path
op: e2e.pipeline
technique: critical-path-dispatch-pricing
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (80-core) / concurrent-encoder GPUs
regime: B=1 decode and speculative verify (L=3 rows) with short kernels in dependent chains across host-bound vs GPU-bound regimes
verdict: CONDITIONAL
effect: Eliminating a kernel dispatch shortens step time only on the longest dependent chain: removing 192 off-critical-path copies saved 0.56 us each and regressed 100K TPOT by 0.83%, whereas removing 48 critical-path gate kernels saved 4.63 us each (0.222 ms/cycle) and folding SwiGLU into GPU-bound expert GEMV saved ~1.05 us each.
model-scope: any decoder executing chains of small GPU kernels under a concurrent command encoder
preconditions: Cycle execution regime (host-encode-bound vs GPU-dispatch-bound vs GPU-compute-bound) is measured in the current build; per-dispatch cost is priced by injecting dependent trivial kernels; dependency siblings feeding the same consumer are mapped.
failure-modes: Deleting copies that execute concurrently beside an unremoved sibling (saving zero critical-path time while introducing strided reads); reusing a host-bound dispatch price (2.5 us) after execution becomes GPU-bound (~1.05 us); testing sub-noise savings (<0.15% cycle time) in isolation.
---

## Hardware & Mathematical Mechanism

On GPUs with concurrent compute encoders that insert hardware barriers only at true data dependencies, removing a kernel launch shortens step latency **only** by the amount it removes from the critical (longest dependent) path:

```text
Delta_T_cycle = T_crit(DAG) - T_crit(DAG \ {removed_op})
```

Three physical factors control `Delta_T_cycle`:

1. **Execution regime shift:**
   - *Host-encode-bound:* Every encoded primitive costs `~1.13 us` of host CPU submission overhead, sibling or not.
   - *Dispatch-bound (multi-command-buffer):* Injected trivial dependent kernels add `2.41-2.56 us` each (`1.77 us` pure GPU boundary inside a single command buffer).
   - *GPU-bound (host hidden via split submission):* Removing a short kernel saves only its own execution + dependency barrier (`~1.05 us`). Folding a `SwiGLU` epilogue into an expert GEMV (`-48` launches) saved `0.046 ms/cycle` (`~1.0 us/launch`) vs `0.23 ms` over-predicted from the stale host-bound dispatch price.
2. **Concurrent siblings hide off-critical-path removals:** Three contiguous copy kernels running *concurrently* alongside two unremoved KV-publish scatter/update kernels before attention pass 1 did not lie on the critical path. Deleting all 3 copies (`-192` launches) left the KV updates on the critical path, saving only `0.56 us` per launch while replacing contiguous reads with strided reads that **slowed 100K-context TPOT by `0.83%`**. By contrast, folding a single critical-path gate kernel directly on the `attention -> o_proj` edge (`-48` launches) saved `4.63 us` each (`0.222 ms/cycle`).
3. **Barrier scaling & noise floor:** A dependency barrier after a wide-grid kernel costs more than one between tiny kernels. Conversely, real savings that fall below paired run noise (`-24` launches x `3.1 us = 0.074 ms` vs `~0.15%` variance) cannot pass standalone paired confirmation and must be bundled on the same critical edge.

## Actionable Rule

1. Classify the step first using single-command-buffer vs multi-command-buffer timing to separate host encoding from GPU execution.
2. Price per-dispatch cost *in situ* by injecting `N` trivial dependent kernels on the target critical chain—never extrapolate from isolated microbenchmarks (which over-price GPU time `3-9x` when host-paced) or from stale regimes.
3. Inspect the dependency DAG for concurrent sibling ops feeding the same consumer; reject copy-elision fusions that introduce strided memory accesses unless all sibling dependencies on that barrier are also removed.
4. Bundle small critical-path removals (`< 0.15%` cycle time) on the same dependency edge before measuring end-to-end impact, and re-price after any structural scheduling change.

## Verification & Falsifier

- Measure `delta_cycle / N` via paired injection of `N` no-op dependent kernels on the exact target edge.
- Verify in GPU timeline traces that the removed kernel has no concurrent unremoved sibling overlapping its wait barrier into the downstream consumer.
- Falsifier: if deleting `N` launches saves significantly less than `N * t_dispatch_priced` or degrades long-context throughput, the removed ops were shadowed by a sibling barrier or degraded memory coalescing.

## Pitfalls

- Pricing a producer-consumer fusion as `t_dispatch + t_isolated_kernel` double-counts overlap and over-predicts savings in GPU-bound pipelines.
- Copy elimination that forces strided loads inside a long-context attention kernel trades microseconds of dispatch savings for milliseconds of L1/DRAM bandwidth loss at `100K` context.
- Once host-submission splitting moves a pipeline from host-bound to GPU-bound, every prior dispatch-removal ROI estimate must be invalidated and re-measured.
