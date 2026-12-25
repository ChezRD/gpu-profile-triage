---
id: flashinfer-lprefill-attn-sm87-graph-coverage-not-kernel
op: attention.prefill
technique: standalone-ragged-prefill-attention-vs-whole-prefix-fusion
bottleneck: memory-bandwidth
hardware: NVIDIA sm_87 (Ampere; 164 KiB SMEM/SM)
regime: prefill, B=1, M=968, GQA 8:1, head_dim=256, BF16, 18 layers with block-causal mask
verdict: CONDITIONAL
effect: A tuned ragged/paged FlashAttention-2-class kernel with plan-time mask packing runs 1.497x faster than memory-efficient SDPA on head_dim=256 (13.3 vs 20.0 ms across 18 layers), but inserting an opaque kernel that breaks whole-prefix compiler fusion regressed e2e latency from 365.2 to 421.9 ms (+56.7 ms / 0.866x); capturing a full-step graph over the whole prefix gained ~0 ms (360.5 ms).
model-scope: GQA transformers with head_dim=256 and block-causal prefill masks
preconditions: Standalone kernel is only net-positive if it integrates without breaking surrounding prefix fusion (norms, projections, epilogues) or if attention constitutes a large fraction of end-to-end runtime; block-causal masks must be packed once at plan time rather than per call.
failure-modes: Re-packing a dense custom mask per call regresses standalone attention to 0.347x; naive DSL FlashAttention kernels at head_dim=256 overflow sm_87's 164 KiB SMEM budget; dropping whole-prefix compiler fusion to invoke an opaque attention kernel trades a ~6.7 ms kernel win for a +56.7 ms end-to-end loss; attributing residual latency to graph coverage without measuring a captured full-step graph.
---

## Hardware & Mathematical Mechanism

At `head_dim = 256` in BF16 on `sm_87` (`164 KiB` shared memory per SM), naive tiled FlashAttention implementations easily exceed the SMEM budget, but a tuned FlashAttention-2-class ragged/paged kernel fits within `sm_87` SRAM and accelerates the 18-layer block-causal prefill attention ($B=1, M=968$, GQA `8:1`):

| Prefill Attention Path (18 layers, $M=968, d_h=256$) | Isolated Attn Time | e2e Step Time | Relative Outcome |
| --- | ---: | ---: | --- |
| Memory-efficient SDPA + whole-prefix compiler fusion | `20.0 ms` | `365.2 ms` | Baseline (`1.00x`) |
| Standalone ragged kernel with per-call dense mask packing | `57.6 ms` | — | `0.347x` (packing trap) |
| Standalone ragged kernel with plan-time mask packing (breaks prefix fusion) | `13.3 ms` | `421.9 ms` | `1.497x` kernel / **`0.866x` e2e (`+56.7 ms`)** |
| Full-step CUDA graph wrapping prefix + ragged attention + decode | `13.3 ms` | `360.5 ms` | `~0 ms` graph gain over per-step decode graph |

Two coupled architectural laws explain this outcome:
1. **Local kernel gain vs global fusion loss:** Saving `6.7 ms` inside attention (`20.0 -> 13.3 ms`) is overwhelmed by losing whole-prefix compiler fusion across surrounding GEMMs, RMSNorms, RoPE, and elementwise ops (`+63.4 ms` of extra global-memory traffic and kernel launch overhead, netting `+56.7 ms`).
2. **Falsified graph-coverage attribution:** When an unmeasured `+31.9 ms` gap against a `332.8 ms` reference was hypothesized to stem from missing full-step CUDA-graph capture, building the exact full-step graph (prefix + decode + ragged attention) yielded `360.5 ms`—proving the per-step decode graph already closed the launch gap and the remaining `~27 ms` gap came from lower-level GEMM/scheduler differences rather than attention or graph coverage.

## Actionable Rule

1. For `head_dim = 256` block-causal prefill on `sm_87`, always use a plan-once packed mask wrapper; never pass an unpacked dense mask per call.
2. Before swapping an attention kernel in a compiler-fused prefix, compute whether the isolated attention saving exceeds the measured cost of breaking fusion across adjacent ops; if the replacement kernel is opaque to the compiler, keep the fused path unless the entire prefix is lowered without graph breaks.
3. Never attribute an end-to-end residual gap to "graph coverage" or "attention backend" without directly capturing and timing the candidate mechanism end-to-end.

## Verification & Falsifier

- Benchmark both isolated attention (`18x` real shape, verifying `1.5x` speedup and `rel-L2 <= 3e-3`) **and** end-to-end wall/GPU time with profiler confirmation that the custom kernel actually fired `18x` without silent fallback.
- Use `nsys` to separate GPU busy time from host launch gaps before investing in larger graph-capture scopes; if host gaps are already near zero, whole-step graph capture has zero headroom.

## Pitfalls

- Celebrating a `1.5x` isolated microbenchmark win on an operator representing only `~5%` of total runtime (`20 / 365 ms`) when its integration breaks fusion on the remaining `95%`.
- Conflating a DSL-specific `164 KiB` SMEM overflow with a hardware impossibility on `sm_87`—tuned register/SMEM schedules support `head_dim = 256` cleanly.
- Treating a plausible architectural hypothesis (full-step graphing) as root cause before running a direct falsification experiment.
