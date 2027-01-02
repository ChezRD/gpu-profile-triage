# `swapab-small-m-tensor-core-mapping`

- **Op:** `gemm.projection`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Transposing small-batch projections (`M <= 16`) via `C^T[N, M] = W[N, K] @ A^T[K, M]` maps weights onto `MMA_M` (`16/64/128`) and tokens onto `MMA_N` (`8/16`), eliminating `50%-93.75%` idle MMA rows without shrinking grid parallelism.

## Mechanism & Math
Standard Tensor Core instructions (`HMMA.16816`, `IMMA.16832`, `WGMMA.64Nx16`, `tcgen05.128xN`) have rigid minimum `MMA_M` heights (`16`, `64`, or `128`), whereas `MMA_N` supports narrow widths (`8` or `16`). At small decode/verify batch sizes $M \in \{1..16\}$:
- Mapping $A[M, K]$ onto the MMA `M` axis wastes $1 - M / \text{MMA\_M}$ of every Tensor Core instruction (`50%` at $M=8$ on `m16n8`, `75%–87.5%` at $M=8..16$ on `m64`/`m128`) and collapses `grid_m = ceil(M / BM) = 1`.
- Using the transpose identity $C = A W^T \iff C^T[N, M] = W[N, K] A^T[K, M]$ (`swapAB`), weights $W[N, K]$ become the MMA `A` operand (`M_mma = N`, tiled at `BM = 64/128`) and activations $A[M, K]$ become the MMA `B` operand (`N_mma = M_padded`, e.g. `8` or `16`).
- Result fragments `C^T[N_tile, M_tile]` are written out transposed (via SMEM transpose or vectorized per-row epilogue stores into `C[M, N]`).

## Actionable Rule
- For batched decode / speculative verify projections with $2 \le M \le 16$ (or $M < \text{MMA\_M}$) where `N >= 128`, use `swapAB` (`W` as MMA-A, `A` as MMA-B) with `BLOCK_N_mma = 8` or `16`, and combine with `Split-K` only if `ceil(N / BM) < sm_count`.
- On `sm_89` (`IMMA.16832.S8`), pair `swapAB` (`N` on `16`-row `A`, `M` on `8`-col `B`) with `M_pad = 8` or `16` (`2`–`4x` higher TC efficiency than `M` on `16`-row `A` with padded rows).

## Verification & Falsifier
- **Architectural / source proof:** Empirical small-M decode GEMM benchmarks confirm `1.15x` speedup over non-swapped layouts (`BLOCK_M=128 (N_real), BLOCK_N=16 (M_real)`) and `1.44x` over vendor baselines, matching consumer `sm_120a` transposed-IMMA dispatch for `M <= 4`.
- **Falsifier:** At `M >= 64` (prefill), standard non-swapped `A @ W^T` fills `MMA_M` natively and avoids transposed epilogue store overhead.

## Pitfalls
- Forgetting to mask epilogue stores for `m < M_real` when `M_real` is not a multiple of `MMA_N` (`8`/`16`) overwrites adjacent batch memory; do not reduce all-rows `absmax` over padded rows `m >= M_real` during debugging.
