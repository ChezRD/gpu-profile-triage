---
id: mlx-shapeless-draft-geometry-partition
op: e2e.pipeline
technique: graph-capture
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (16 GiB)
regime: single-request BF16 speculative drafter (7-slot proposal chain, growing retained prefix, context rows 1..8) under lazy-graph compilation
verdict: CONDITIONAL
effect: Partitioning compiled draft graphs by (fresh vs retained prefix, context_row_count) with explicit KV inputs/outputs and Take instead of shapeless Slice achieves 100% proposal/KV exactness (102/102 full-draft and 624/624 stateless-FFN calls), yet yields no paired latency gain (full draft regressed 1.6-4.5%; stateless FFN ratio 0.9991 with 95% upper bound 1.0005).
model-scope: dense GQA speculative drafter
preconditions: immutable weights; explicit RoPE offset and valid-prefix KV arrays passed into pure compiled body; cache allocation, publication, readback, and trim kept outside compiled graph; graph cache key partitions fresh vs retained prefixes and fixed context row count
failure-modes: assuming a successfully traced callable preserves numerical fidelity (an unpartitioned callable spanning empty/nonempty prefixes drifted up to 19.0 in logits despite passing callability checks); relying on host trace/cache-hit counts as proxies for physical GPU kernel launches; assuming algebraic parity guarantees end-to-end latency reduction
---

## Hardware & Mathematical Mechanism
In lazy-graph compilers with shape-polymorphic ("shapeless") tracing, two failure modes decouple **callability** from **correctness** and **performance**:
1. **Dynamic shape/empty-prefix semantics:** Operations like dynamic `Slice` often fail static shape inference under shapeless tracing. Substituting `Take` makes the full proposal graph (context projection, embedding, 5 bidirectional GQA layers, 7 head rows, Markov chain) callable, yet sharing a single compiled graph across empty vs non-empty prefixes or varying context row counts silently corrupts logits and proposals (observed logit divergence up to `19.0` despite passing trace-callability checks).
2. **Geometry partitioning for exactness:** Keying the compiled graph cache on `(is_fresh_prefix, context_row_count)`—shape-specializing fresh graphs while letting retained graphs vary only the non-empty prefix length—and keeping cache publication, allocation/growth, evaluation readback, and `trim(7)` outside the pure functional body restores 100% exact parity (`102/102` sampled proposal calls, all 10 retained KV arrays identical across context lengths `1..8`, `23` traces / `79` reused calls).
3. **Host trace reuse != GPU speedup:** Despite reusing compiled graphs with zero retracing, complete end-to-end latency did not improve: full-draft paired deltas ranged from `-0.86%` to `-4.49%` (slower), and isolating 5 fixed-row stateless FFN closures (`624/624` exact proposals, `5` traces) yielded a 20-arm latency ratio of `0.99906` (`upper95 = 1.00046`, statistically indistinguishable from `1.0`).

## Actionable Rule
1. Partition compiled graph cache keys whenever control flow or tensor geometry changes between empty/fresh and non-empty/retained KV prefixes, or across discrete context row counts.
2. Keep mutable cache allocation, growth, publication, host readback, and rollback trimming outside the pure compiled graph; pass valid-prefix KV arrays and live `int32` RoPE offsets as explicit arguments.
3. Never treat successful compilation or trace-reuse counters as evidence of numerical fidelity or reduced physical GPU launches—validate actual returned logits, proposals, and retained KV tensors across real prefixes, then require statistically significant paired latency wins across all arms.

## Verification & Falsifier
- Sweep real prompts across both fresh prefixes and retained prefix lengths (`1..8`), growth/rollback boundaries, and EOS tails, comparing every output logit, proposal token, and retained KV array element-wise against eager execution.
- Verify physical GPU kernel execution count and paired wall-clock latency (computing 95% confidence bounds across order-balanced arms) before adopting any compiled draft graph.

## Pitfalls
- Treating a "trace succeeded / callable" diagnostic flag as proof that the compiled graph matches eager semantics across varying prefix states.
- Counting host-side compiled-function cache hits as a proxy for reduced GPU command-buffer or shader execution time.
- Measuring peak memory inside a dual-drafter diagnostic harness sharing weights and reporting it as whole-system memory footprint.
