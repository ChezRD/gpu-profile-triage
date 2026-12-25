# `gqa-head-in-m-tile-and-tc-rowsum-prefill`

- **Op:** `attention.prefill`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Packing $G \in \{8, 16\}$ GQA query heads of one token into the $M=16$ dimension of `mma.m16n8` (`1 warp = 1 query token`) makes the causal mask uniform across all $M$ rows, eliminates `P` shared-memory staging by feeding `QK` accumulators directly into `PV` operand A, and computes softmax `row_sum` in 2 Tensor Core `HMMA` ops via `0x3c003c00` (`1.0`).

## Mechanism & Math
Standard FlashAttention assigns `M=16..64` query *tokens* of a single head to a warp/CTA. Under high GQA (`G = H_q / H_kv = 8..16`):
1. Assigning 1 warp to 1 query token with $M = 16$ GQA heads (`HQ <= 16`) and $N = 8..16$ KV tokens guarantees every row in the `M=16` tile has the **exact same causal visibility boundary** `vis = kvlen - qlen + tok_pos + 1` (zero per-row mask divergence or mixed masked/unmasked waste).
2. In `mma.sync.aligned.m16n8k16`, the `C` accumulator fragment layout `(row, col)` for `D0..D3` matches the `A` operand fragment layout `(row, k)` of the subsequent `P @ V` `m16n8k16` MMA! Packing `(p0, p1)` and `(p2, p3)` via `cvt.rn.f16x2.f32` feeds `PV` **directly from registers** with **0 B SMEM** for `P` and **0 `BAR.SYNC`** between `QK^T` and `PV`.
3. Passing `B = 0x3c003c00u` (`{1.0f16, 1.0f16}`) to `mma.m16n8k16` sums all 16 `FP16` probabilities per row across the warp in 2 `HMMA` instructions (`z[0], z[2]`), replacing multi-step `__shfl_xor_sync` sum trees.

## Actionable Rule
For GQA prefill / chunked-prefill / multi-token verify (`G >= 8`, `q_len` small-to-medium), map `(GQA heads -> M=16)` per warp rather than `(tokens -> M)`. Stage `K` and `V` once per KV head across warps, keep `P` 100% in registers, and zero-pad rows `g >= G` when `8 < G < 16` (or pack 2 tokens of `G=8` into `M=16` with per-half causal bounds).

## Verification & Falsifier
- Validated in register-direct GQA prefill kernels (`mma_f16_k16(z, pa0, ONE2, ONE2)` with `pa0/pa1` feeding `PV` directly from registers and zero `P` SMEM writes).
- Fragment equivalence between `m16n8k16` C-accumulator and A-operand is a documented PTX ISA invariant for `sm_80..sm_89`.

## Pitfalls
- If `G <= 4` and `q_len >= 64`, mapping only `G` heads into `M=16` wastes `75%` of Tensor Core rows; in that regime pack `16/G` query tokens per warp into `M=16` or use standard token-major tiling.
