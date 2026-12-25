---
id: tts-predictor-row4-packed-m1
op: gemm.projection
technique: row4-k-packed-simdgroup-gemv-with-swiglu-epilogue
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: single-batch (B=1, M=1) decode GEMV on small gated-MLP predictor (hidden=1024, intermediate=3072, 5 MLP sites)
verdict: CONDITIONAL
effect: Offline row-4 K-chunk weight packing (4 contiguous output rows per K chunk, concatenated gate|up) with one simdgroup per 4 rows, explicit lane reduction, and fused SwiGLU epilogue delivers +11.8% per-frame operator speedup and +1.66% bitwise-exact end-to-end suite gain (p=0.013, 12/12 swap-clean blocks)
model-scope: small gated-MLP autoregressive predictor / decoder (hidden ~1024, intermediate ~3072)
preconditions: M=1 memory-bandwidth-bound decode GEMV; offline weight repacking feasible (4 output rows contiguous per K chunk, gate|up concatenated); compiled graph dispatch over prepared packed buffers
failure-modes: using aggressive K-loop unrolls, 8-row packing (row8), M=2 packing, or generic simd_sum reductions (all empirically lost to row4 + explicit lane reduction on this regime); over-claiming whole-model speedup when predictor MLP is a small fraction of end-to-end pipeline wall time
---

## Hardware & Mathematical Mechanism

At `M = 1` decode, small MLP projections (`1024 -> 3072` gate/up and `3072 -> 1024` down) suffer from poor memory coalescing, low weight reuse across simdgroup lanes, and extra intermediate launch/write traffic between `gate`, `up`, and `SwiGLU`.

Packing weights offline into a **row-4 K-chunk layout** aligns memory transactions directly to unified-memory GPU simdgroup access patterns:
1. **Weight layout transform:** Reshape weight rows into groups of `4` (`[N/4, 4, K]`), transpose per K-chunk so `4` output rows lie contiguously per K-slice, and concatenate `gate | up` into a single packed weight tensor.
2. **Threadgroup mapping:** Assign **one simdgroup per 4 output rows**, allowing each lane to issue coalesced vector loads across K while keeping all 4 partial dot-product accumulators in registers.
3. **Explicit lane reduction + fused epilogue:** Reduce partial sums across simdgroup lanes using explicit shuffle/lane-reduction steps (avoiding slower generic `simd_sum` overhead), then evaluate `SwiGLU(gate, up)` directly in registers before writing only the `[1, intermediate]` result.

Measured impact on a 5-site gated-MLP predictor (`hidden = 1024, inter = 3072`):
- **Per-frame operator:** **`+11.8%`** cumulative speedup.
- **End-to-end multi-utterance suite:** **`+1.66%`** wall-time gain (`p = 0.013` one-sided across `12/12` swap-clean A/T/B blocks) with **100% bitwise-exact** outputs.

## Actionable Rule

- For `M = 1` small-MLP decode on Apple Silicon unified-memory GPUs, pack `gate | up` weights into 4-row contiguous K-chunks, map 1 simdgroup to 4 output rows with explicit lane reductions, fuse SwiGLU into the GEMV epilogue, and invoke the prepared packed kernel inside compiled/batched command buffers.
- Do **not** blindly switch to `row8` packing, `M = 2` packing, heavy K-unrolling, or generic `simd_sum` reductions — all four underperformed `row4` on this shape due to register pressure and reduction overhead.

## Verification & Falsifier

- Assert bitwise output equality (or tight FP32-reference ULP parity) on all 5 MLP sites and across multi-utterance end-to-end runs.
- Measure both isolated per-frame operator speedup and full end-to-end pipeline speedup across swap-clean randomized blocks (`p < 0.05`); verify zero memory-residency regression from packed buffers (release original unpacked weights after repacking).

## Pitfalls

- Because a small predictor MLP represents only a modest fraction of total multimodal/audio generation time, an `+11.8%` operator gain translates to `~1.7%` end-to-end — always check component share before spending extra iterations tuning micro-variants.
- Retaining unpacked source weights alongside packed `row4` copies wastes unified memory; drop the unpacked buffers once repacking completes.
