---
id: mma-fragment-writeback-mapping-is-a-port-contract
op: gemm.projection
technique: warp-mma-accumulator-fragment-layout-porting
bottleneck: accuracy-parity
hardware: NVIDIA sm_89 (Ada; applies to warp-level MMA ports generally)
regime: quantized W4A16 BF16/G32 prefill GEMM (M=64) with explicit warp-MMA register-to-output writeback
verdict: CONDITIONAL
effect: Restoring one omitted MMA lane-column offset `(lane % 4) * 2` during output writeback raised full-MLP cosine from 0.099311 to 0.99999984 and cut relative-L2 from 0.995669 to 0.00057589, while separating correctness repair from latency acceptance (1038.7 us remained uncompetitive).
model-scope: any tensor-core GEMM kernel with manual MMA accumulator fragment writeback
preconditions: porting or adapting a warp-level MMA kernel across dtype, packing layout, or CTA tile boundaries where multiple lanes write elements of a shared accumulator tile
failure-modes: copying SMEM staging, dequantization, and MMA instructions without the complete `(CTA, warp, lane, reg, vec) -> (row, col)` writeback formula aliases output columns across lanes while keeping memory addresses in-bounds and values finite; misdiagnosing writeback column aliasing as a weight-packing or zero-point dequantization bug
---

## Hardware & Mathematical Mechanism

Warp-level tensor-core MMA instructions (e.g., `mma.sync.aligned.m16n8k16` / `m16n8k32`) distribute accumulator matrix $C$ across the 32 lanes of a warp in a fixed hardware register layout. Within an $M \times N = 16 \times 8$ fragment tile, lane `lane_id` owns pairs of contiguous columns at:

$$\text{row}_0 = \lfloor \text{lane\_id} / 4 \rfloor, \qquad \text{row}_1 = \text{row}_0 + 8, \qquad \text{col} = (\text{lane\_id} \bmod 4) \times 2 + \{0, 1\}$$

This fragment-ownership mapping is an indivisible correctness contract. During a W4A16 BF16/G32 GEMM port on `sm_89`, SMEM staging, dequantization, and MMA execution were all valid, but the epilogue omitted the `(lane % 4) * 2` column term. As a result:
- Multiple lanes raced and overwrote the same two output columns, leaving other columns stale or aliased.
- Every address remained in-bounds and every number remained finite (zero sanitizer faults), yet full-MLP cosine collapsed to **0.099311** (rel-L2 **0.995669**).
- Restoring the exact lane-column term immediately restored cosine to **0.99999984** and rel-L2 to **0.00057589**.

Correctness repair and performance acceptance remain strictly independent gates: the repaired kernel passed numerical parity cleanly yet still ran at **1038.7 us** at $M=64$ and failed performance acceptance.

## Actionable Rule

1. Enumerate every coordinate term mapping `(CTA_m, CTA_n, warp_m, warp_n, lane_id, frag_reg, vec_elem) -> (row, col)` from the ISA MMA fragment specification and port the entire mapping as a single atomic unit.
2. Never infer output writeback indexing from shared-memory load ownership or CTA launch shape — input operand fragment maps ($A$, $B$) and accumulator maps ($C/D$) have distinct hardware layouts.
3. Before any performance tuning, validate every single output column against an FP64/FP32 oracle using non-uniform inputs (e.g., unique row/column signatures) so column aliasing is caught immediately.
4. Freeze the verified correctness baseline before tuning tile sizes, staging depth, or occupancy one dimension at a time.

## Verification & Falsifier

- Run an elementwise full-matrix oracle check (`max_abs`, `rel-L2`, `cosine`) covering all rows and columns of the output tile; test with an identity/impulse probe (unique values per input column/row) to expose lane-aliasing bugs directly.
- Run `compute-sanitizer --tool racecheck` / `memcheck` to detect intra-warp or inter-warp global/SMEM write collisions.
- Gate performance separately with pinned-clock `ncu`/`nsys` measurements only after numerical parity passes.

## Pitfalls

- Output lane aliasing produces finite, plausible-magnitude numbers that mimic wrong weight packing, swapped nibbles, or broken zero-point scales; verify writeback coordinates with a unit/identity GEMM test before debugging dequantization math.
- Checking only scalar summaries or the first few columns of an output tensor can miss overwritten trailing columns when `(lane % 4) * 2` is omitted.
