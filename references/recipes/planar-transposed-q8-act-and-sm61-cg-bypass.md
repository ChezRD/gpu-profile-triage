# `planar-transposed-q8-act-and-sm61-cg-bypass`

- **Op:** `gemm.projection`
- **Bottleneck:** `memory-latency`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Planar-transposing Q8 activation vectors into 8 contiguous 16 B lanes + 1 `(scale, isum)` plane collapses 32 scattered 4 B loads per warp into 4 coalesced `LDG.128` cache lines (`2.2-3.3x` activation traffic reduction for `M=2..4`), while `ld.global.cg` + `__ldg` unlocks `+50-70%` `sm_61` Pascal `dp4a` speed.

## Mechanism & Math
Standard interleaved Q8 activation blocks (`36 B/32 elems`: 4 B scale+sum + 32 B quants) force each lane of a warp handling a 128-element K-block to issue scattered 4-byte loads across 32 cache lines, scaling activation traffic linearly (`2.2x` at `M=2`, `3.3x` at `M=3` speculative verify). Re-packing activations once into **Planar-Transposed (`PT`)** layout (8 contiguous planes of `16 B` `int8` chunks per 128-block + 1 plane of 4 `half2(d, isum)`, identical total stride `9/8 * padded_K` bytes) ensures adjacent lanes read adjacent `16 B` pieces (`4` cache lines per warp via `LDG.128`), reused across `2..4` output rows in registers.
On pre-Ampere rungs (`sm_61` Pascal, `sm_70` Volta, lacking `IMMA`, `LDSM`, and `cp.async`), pair `PT` activations with:
- Explicit L1-bypass `ld.global.cg.u32` on streaming weights + `__ldg` on reused activations (without global `-dlcm=cg`), plus 1-word software lookahead before `dp4a` chains.
- Capping `MMQ_DP4A_MAX_BATCH_SIZE <= 64` (`#if __CUDA_ARCH__ >= 800` for `IMMA`/`cp.async`, `>= 750` for `LDSM`, padded `+4 B` SMEM SIMT tile fallback on `sm_61`/`sm_70` to prevent `NO_DEVICE_CODE`).

## Actionable Rule
1. For `dp4a` GEMV (`M=1..8`), pack Q8 activations into 9 contiguous `16 B` planes (`8` quant planes + `1` `half2(d, isum)` plane) and share loaded `int4` vectors across `2..4` output rows per warp.
2. On `sm_61`/`sm_70`, stream weights with `ld.global.cg` (never pollute L1/texture cache), keep activations in `__ldg`, cap `dp4a` batch tile `X <= 64`, and never emit `IMMA`/`LDSM`/`cp.async` without `__CUDA_ARCH__` rung isolation.

## Verification & Falsifier
- **Empirical `sm_61` reference:** `PT` layout cuts warp activation fetches from 32 scattered cache lines to 4 coalesced lines; `ld.global.cg` + `PT` + software lookahead yields `+50-70%` ternary decode (`5.7 -> 8.7 tok/s` at 32K, `+49%` prefill) on `sm_61` with greedy-identical outputs.
- **Falsifier:** On `sm_80+` `M >= 16` GEMM, `IMMA.16832.S8` (`176.5 TOPS` on `sm_89`) beats `dp4a` (`16-32 TOPS`); scope `PT` + `dp4a` to `M=1..8` (or `sm_61`/`sm_70`).

## Pitfalls
- Changing the `M=2..4` speculative verify reduction order (`4-accumulator` vs `1-warp-reduce`) flips late near-ties; preserve single-column K-block fold order when `BATCH_INVARIANT` is required.
