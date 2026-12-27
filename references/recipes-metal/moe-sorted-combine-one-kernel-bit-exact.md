---
id: moe-sorted-combine-one-kernel-bit-exact
op: moe.combine
technique: single-pass-unsort-weighted-combine-fusion
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M5-class, 80-core, 96 GB)
regime: prefill (B=1, 2048-token chunks, 128 experts, top-8 routing, H=2304, NVFP4/MXFP8 sorted grouped-GEMM route)
verdict: WIN
effect: Collapses 5 unfused combine kernels (~0.7 GB/visit, 63-69 ms/chunk) into one bit-exact kernel (4.4-5.1 ms/chunk), cutting expert-path time -21.7%/-22.5% and improving prefill TTFT +5.15% to +7.42% (+6.12% at 100K: 31.268 -> 29.357 s) with zero token drift.
model-scope: MoE (sorted token-expert gather/unsort top-K combine)
preconditions: Sorted MoE route active at prefill sizes (rows * K >= 64, rows > 16); grouped expert GEMMs already operate near dense compute roofline (~80%); reference top-K sum accumulates left-to-right from 0.0 in FP32
failure-modes: Allowing FMA contraction alters multiply+add rounding and breaks bitwise equality; tree or vectorized reductions over K break left-to-right accumulation order; attacking grouped GEMMs before memory-bound combine glue wastes effort when GEMMs already sit near peak
---

## Hardware & Mathematical Mechanism
In sorted MoE prefill, tokens are permuted by expert ID so grouped quantized GEMMs (`w13`, `w2`) execute contiguously. Before summing the $K$ expert outputs per token, an unfused combine runs five separate kernels: `unsort gather -> cast FP32 -> multiply routing weight -> sum over K -> cast BF16`. At $T = 2048$, $K = 8$, $H = 2304$, this chain streams `~0.7 GB` of intermediate memory traffic per layer visit (`20-27%` of total MoE chunk time):

| Stage (2048-token chunk, S ~ 98K) | Time / Chunk | Bottleneck Class |
|---|---:|---|
| Token sort | 8.5 ms | Memory |
| `w13` grouped GEMM | 93.7 ms | Compute (`88.8` vs `110.9 TFLOP/s` dense BF16 peak = `80%`) |
| Activation | 12.9 ms | Memory |
| `w2` grouped GEMM | 47.3 ms | Compute |
| Unfused combine (5 kernels) | 51.3 ms (42–69 ms across probes) | Pure memory bandwidth ($O(T \cdot K \cdot H)$) |
| Router | 3.1 ms | Launch / small-grid |

Because grouped GEMMs already hit `~80%` of measured dense BF16 peak (leaving at most `~28 ms` theoretical ceiling out of `141 ms`, while dequantizing to BF16 + dense gathered GEMM regressed `w13` `2x`: `4.3-4.8 ms` vs `2.1-2.4 ms`), eliminating intermediate combine DRAM traffic delivers a much larger, exact speedup.

A single fused kernel assigns each thread `1` token $t$ and `4` hidden elements, iterates strictly `k = 0..K-1`, loads row `inv[t * K + k]` directly from sorted expert outputs, computes:
```c
#pragma clang fp contract(off)
float prod = float(z) * (weight * post_scale);
acc = acc + prod;
```
and performs a single final cast to BF16. Disabling FP contraction and folding sequentially from `0.0` reproduces the unfused FP32 multiply-then-add rounding bit for bit while cutting combine time from `63-69 ms` to `4.4-5.1 ms` per chunk.

## Actionable Rule
1. Profile every MoE sub-stage (`sort`, `w13`, `act`, `w2`, `combine`, `router`) and compare grouped GEMM TFLOP/s against a measured dense BF16 ceiling at the same total $M$ before rewriting GEMM kernels.
2. When combine glue consumes `>= 15-20%` of the MoE path, fuse `unsort gather + FP32 cast + routing/scale multiply + top-K sum + output cast` into one pass reading sorted rows directly via inverse permutation indices.
3. Under bit-exact acceptance, enforce `#pragma clang fp contract(off)` and mirror the reference's exact `k = 0..K-1` left-to-right accumulation order.
4. Gate dispatch to the sorted prefill route; for unsorted decode/verify routes (`rows * K < 64`), reuse the same combine body without inverse indexing to remove launch overhead.

## Verification & Falsifier
- Assert bitwise equality (`array_equal`) per layer visit across all real routed prefill chunks (`96/96` visits), identical FP32 reference RMSE, and identical generated tokens across `1K`–`100K` contexts.
- Measure paired counterbalanced TTFT (`+6.12%` at `100K`, `+7.42%` at `10K`, `+5.15%` at `1K`) and verify zero decode TPOT regression.

## Pitfalls
- Omitting `#pragma clang fp contract(off)` lets the compiler emit FMA (`acc = fma(float(z), w*s2, acc)`), silently breaking bitwise parity against separate multiply and add kernels.
- Vectorizing or tree-reducing across the $K=8$ top-K dimension alters floating-point addition associativity and fails bit-exact checks.
- Unsorted decode/verify passes never execute the gather permutation; do not attribute prefill bandwidth savings to decode TPOT.
