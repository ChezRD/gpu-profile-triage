---
id: clef-steel-projection-split-and-width-two-mapping
op: gemm.projection
technique: role-scoped-width-two-projection-split-and-tape-ordering
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1 Pro / M4)
regime: decode and prefill, Q4-dequantized linear projections with BF16 outputs and 64-row tiled layout
verdict: CONDITIONAL
effect: Splits wide projections (q/o and recurrent gates) into two half-width GEMMs while keeping k/v full-width, using weight-first DAG operand ordering to serialize high-half Q4 decode after low-half GEMM without an explicit barrier.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: FP16 GEMM inputs and decoded Q4 weights, FP32 accumulators, BF16 projection outputs, aligned K/N dimensions, and 64-row padded tiles under a breadth-first lazy graph command tape.
failure-modes: Reordering the high-half kernel's operand dependency list breaks implicit barrier-free scheduling; altering accumulation precision, tail handling, or dropping the low-half column copy breaks numerical parity and layout invariants.
---

## Hardware & Mathematical Mechanism
On unified-memory GPUs executing Q4-dequantized projections inside a lazy DAG runtime, peak temporary scratch memory and dequantization-vs-GEMM overlap depend on projection width `N` and operand dispatch order:

1. **Role-scoped width mapping:** Narrow projections (`k`, `v`) execute as a single full-width Q4 weight decode followed by one full-width tiled GEMM. Wider projections (`q`, `o`, and gated linear-attention projections) split along output width `N = 2 * NW` into two half-width GEMMs:
   - The **low-half kernel** computes columns `[0, NW)` from weight slice `[0, NW)`.
   - The **high-half kernel** copies the low-half output directly into output columns `[0, NW)` and tiles weight columns `[NW, N)` with weight stride `NW` into columns `[NW, N)`, assembling the contiguous `[M, N]` BF16 output tensor without a separate concatenation kernel.
2. **Barrier-free scheduling via DAG operand order:** In a breadth-first lazy execution tape, ordering the high-half GEMM's input list **weight-first** ensures the scheduler dispatches the high-half Q4 weight decode strictly *after* the low-half GEMM completes, bounding peak dequantized FP16 weight footprint without inserting a heavyweight global pipeline barrier.
3. **Numerical & alignment contract:** Inputs and decoded Q4 weights are FP16, matrix-multiply accumulators are FP32, and stored projection outputs are BF16; tile grids assume `M` padded to multiples of 64 and aligned `K` and `N`.

## Actionable Rule
1. Partition projection roles by width and scratch budget: keep `k`/`v` full-width and apply width-two (`NW = N / 2`) split with fused low-half copy only on wide `q`/`o`/recurrent projections.
2. Preserve weight-first input ordering on the high-half GEMM node whenever relying on a breadth-first lazy DAG scheduler to bound dequantized scratch residency.
3. Keep the FP16-operand / FP32-accumulator / BF16-output contract, `NW` stride, and 64-row padding invariant across any architecture port; re-verify alignment and tail bounds for every new `(K, N)` shape.

## Verification & Falsifier
- **Output parity:** Compare split width-two outputs against the single full-width FP32-accumulated reference across full `[0, N)` columns (specifically checking the `[0, NW)` copy seam and `[NW, N)` boundary tiles).
- **Schedule & peak-memory trace:** Capture a GPU command-buffer timeline and peak scratch allocation report to verify the high-half Q4 decode executes after the low-half GEMM with halved peak FP16 weight scratch and zero extra sync barriers.

## Pitfalls
- **Incidental-looking argument order:** Refactoring the high-half kernel signature so the activation or low-half buffer precedes the weight tensor silently breaks BFS scheduling order and doubles peak dequantized weight memory.
- **Unaligned tails:** Applying the split to unpadded `M` (not a multiple of 64) or odd/unaligned `NW` causes out-of-bounds reads or corrupted `[0, NW)` copy regions.
- **Silent arithmetic reordering:** Changing accumulation order or dropping intermediate FP16 weight staging alters rounding relative to the full-width kernel.
