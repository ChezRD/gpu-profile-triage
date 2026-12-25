---
id: exact-row-local-producer-consumer-fusion
op: elementwise.epilogue
technique: bitwise-exact-row-local-epilogue-fusion
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (80-core, 96 GB)
regime: single-batch (B=1) decode and exact multi-token verify (L = 1..3 rows); short causal convs, MoE epilogues, GEMV tails, attention output gates
verdict: WIN
effect: Fusing row-local consumers onto producer grids or paired simdgroups removes 48-320 dispatches/cycle at 1.05-4.63 us/dispatch with 100% bitwise equality, cutting total verify primitives from 2844 to 1691 and end-to-end runtime by ~11.6% (398.11 -> 351.90 s)
model-scope: any
preconditions: each fused output depends only on its own producer row or a fixed pair of producer columns; producer accumulation text is owned and reproducible; removed dispatches sit on the critical execution path
failure-modes: folding a wider elementwise producer into a narrower row-reducer grid (grid-shrinking prologue regressed -0.147% end-to-end); serializing two GEMV columns in one lane instead of pairing simdgroups; divergent early returns skipping a threadgroup barrier; leaving FP FMA contraction enabled in the epilogue or altering producer contraction mode
---

## Hardware & Mathematical Mechanism

At `B = 1` decode and small-`L` (`L = 1..3`) speculative verify, GPU execution is heavily launch-bound across hundreds of tiny elementwise, gating, and routing ops per layer. Many producer-consumer chains are **row-local** (each output element needs only its own row or a fixed pair of columns from the producer) and can be fused with **0-ULP bitwise equality** to the unfused sequence if four numerical invariants hold:

1. Execute the identical per-element FP32 op sequence and insert intermediate narrowing casts (`static_cast<T>`) at the exact original buffer boundaries.
2. Match transcendental approximations exactly (e.g., `precise::tanh` and reflected sigmoid `1 / (1 + precise::exp(|x|))`).
3. Scope `#pragma clang fp contract(off)` strictly to the epilogue block while preserving the producer body's original contraction mode.
4. Reuse the producer's inner reduction/accumulation loop text byte-for-byte so every column preserves identical floating-point rounding order.

Two grid-preserving fusion topologies succeed:
- **Epilogue on producer grid:** Run the consumer directly inside the producer threadgroup before storing to global memory (e.g. SwiGLU inside quantized `w13` GEMV; attention output gate inside attention pass-2; single-launch short causal conv updating window, output, residual, and next state while eliminating intermediate full-tensor passes).
- **Paired simdgroups for two-output epilogues:** When an epilogue combines two GEMV outputs (e.g. summing two halves or `tanh` of columns `j` and `H + j`), co-locate both producing simdgroups in one threadgroup. Each runs the unchanged GEMV reduction; half 1 exchanges its lane-0 scalar through shared/threadgroup memory across a single uniform barrier, and half 0 computes the epilogue. A two-term sum from `0` is order-free, and total simdgroup parallelism is preserved.

| Fused Row-Local Site | Dispatches Removed / Cycle | End-to-End TPOT Gain | Saving / Dispatch |
| --- | --- | --- | --- |
| Short causal conv + residual + state update | `-320` | `+6.24%` | `4.17 us` |
| MoE post-scale + SwiGLU & weighted top-k combine | `-316` | `+3.45%` | `2.42 us` |
| Paired-simdgroup two-output GEMV epilogue | `-144` | `+2.95%` | `4.03 us` |
| Attention output gate in pass-2 epilogue | `-48` | `+1.12%` | `4.63 us` |
| SwiGLU in quantized expert `w13` GEMV store | `-48` | `+0.29%` | `~1.05 us` |

## Actionable Rule

1. Census all per-cycle dispatches and isolate chains whose consumer depends only on a single producer row or fixed column pair (excluding cross-row reductions).
2. Always attach the fusion as an **epilogue on the higher-parallelism producer grid** (or pair two equal producer simdgroups via shared memory); never shrink a fine-grained producer onto a coarse reducer grid.
3. Verify bitwise equality per call before pricing end-to-end; require a positive paired-A/B latency saving per removed dispatch on the critical path.

## Verification & Falsifier

- Assert exact bitwise equality (`0` ULP difference) per fused kernel call on real activations, across multi-step decode/verify states, and across full-length output tokens.
- Track total dispatches per cycle and achieved `us / removed_dispatch` in paired AB/BA runs; falsify any fusion whose grid change reduces parallelism or whose removed dispatch was hidden behind another critical path.

## Pitfalls

- **Grid-shrinking prologue anti-pattern:** Folding a 1-thread-per-element short conv + residual into a 1-threadgroup-per-row RMSNorm was bitwise-exact and `~1.2 us` faster standalone (with coalesced shared-memory staging), yet regressed end-to-end (`-0.147%`) by throttling producer parallelism.
- **Threadgroup barrier divergence:** In paired-simdgroup epilogues, every thread in the threadgroup must reach the shared-memory exchange barrier — never early-return boundary lanes prior to the barrier.
- **FMA contraction leakage:** Turning off FP contraction globally across a producer whose baseline used contracted FMAs breaks bitwise parity; scope `fp contract(off)` strictly to the epilogue.
