# `l2-bounded-raster-group-m-and-streamk-wave-merge-divisor`

- **Op:** `gemm.projection`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Bound GEMM `raster_group_m` analytically from L2 size (`return 1` whenever weights fit `<= 0.7 * L2`; otherwise clamp `ub = floor((1 - r) * L2 / (BM * K * bytes_a))` against `lb = ceil(SMs / N_blocks)`), merge `sm_89` Stream-K tails up to `50%` of a wave (`merge_divisor = 2` vs `10` on Ampere/Hopper), and resolve grouped MoE expert tiles in-kernel via 1-warp `__shfl_up_sync` + `__ballot_sync` + `__ffs` (or unrolled `O(log E)` binary search) with zero host prefix tables.

## Mechanism & Math
Arbitrary tile-swizzle constants (`GROUP_M = 8`) waste registers on small layers that already fit in L2 and thrash L2 on large MoE layers; likewise, fixed Stream-K tail heuristics leave large partial waves on Ada (`sm_89`):

1. **Closed-Form L2-Bounded `raster_group_m`:**
   - If `m_blocks <= 1`, `n_blocks <= 1`, or the weight matrix fits inside `0.7 * L2` (`N * K * bytes_b <= 0.7 * L2`), return **`group_m = 1`** (swizzling adds `IDIV`/modulo registers for zero L2 gain).
   - Otherwise reserve `r = min(0.5, 0.12 + 0.28 * bytes_b / bytes_a)` of L2 for weights, giving activation budget `act_budget = (1 - r) * L2`:
     $$\text{ub} = \left\lfloor \frac{\text{act\_budget}}{\text{BM} \cdot K \cdot \text{bytes}_a} \right\rfloor, \qquad \text{lb} = \left\lceil \frac{\text{SMs}}{N_{\text{blocks}}} \right\rceil, \qquad g = \max\!\left(1,\; \min(m_{\text{blocks}}, \text{ub})\right)$$
     *(Note: upstream `max(min(ub, m_blocks), lb)` when `ub >= lb` is algebraically identical to `min(ub, m_blocks)`; do not keep dead `lb` branches unless `lb` is used as a lower cap overriding `ub`.)*
   - **MoE L2 Working-Set Estimator:** Estimate concurrent active experts across resident CTAs as $E_{\text{conc}} = \min(E,\; 1 + \text{resident\_ctas} \cdot E / (m_{\text{tiles}} \cdot n_{\text{tiles}}))$, total concurrent bytes $= E_{\text{conc}} \cdot N \cdot K \cdot \text{bytes}_b$, and enable `raster_group_m > 1` only when `shape_m >= E * BM * min_m_tiles` and `weight_tile_bytes * SMs > L2`.

2. **Architecture-Specific Stream-K Wave-Merge (`SK-2w` vs `SK-1w`) & Scale Alignment:**
   - `merge_divisor` chooses between **2-wave Stream-K** (`rem = P + tail`, merging the tail with the previous full wave when `tail * divisor <= P`) and **1-wave Stream-K** (`rem = tail`, running all full waves as pure DP when `tail * divisor > P`) — it does **not** decide whether to enable Stream-K at all (which is governed by `eta_SM` in `wave-quantization-sm-quantum-lpt-and-hybrid-streamk`).
   - **In-kernel atomic Stream-K (no `d_part` Stage-2 buffer, `1 CTA/SM`):** `divisor = 2` on `sm_89` (no TMA-C), `1` on `sm_100` with TMA-C, and `10` (`10%`) on Ampere/Hopper.
   - **2-stage deterministic Stream-K (`0 ATOM/RED` + `d_part` + Stage-2 reduce, `C >= 2` `P = N_SM * C`):** live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `34 SMs`, `P = 68`, `SwapAB int8 128x128x64 s2`, `128 MiB` cold L2) proves **`divisor = 10`** (NOT `2`!): `SK-2w` dumps an extra `P = 68` tiles (`~8.9 MiB`) into `d_part`, so `SK-2w` only beats `SK-1w` for `tail_P <= P / 10` (`T=69`: `0.0976 vs 0.1465 ms`, `1.29x` vs DP; `T=72`: `0.1053 vs 0.1108 ms`), while `SK-1w` wins decisively above `10%` (`T=75`: `0.1100 vs 0.1132 ms`; `T=85 K=4K`: `0.1090 vs 0.1275 ms`, **`+17%`**; `T=85 K=8K`: `0.1904 vs 0.2264 ms`, **`+19%`**; `T=104 K=8K`: `0.2307 vs 0.2767 ms`, **`+20%`**; `T=96`: `SK-2w` regresses `-13%` vs DP `0.1250 vs 0.1443 ms`).
   - Cap splits at `kMaxSlices = 10` (`kMinSliceIters = max(min(K_blocks, 2), ceil((K_blocks - 1) / 9))`) and align Stream-K slices to `max(kMaxGroupSize / BK, kAsBlocksPerWord)` so every slice begins on a complete packed scale word.

3. **Prefix-Table-Free Grouped MoE Scheduling (0 Host Preprocessing):**
   - For `raster_group_m == 1`, scan 32 experts per iteration in 1 warp via `__shfl_up_sync` prefix sum of `ceil(tokens / BM)`, find the target expert via `__ffs(__ballot_sync(0xFFFFFFFFu, m_block_in_expert < prefix)) - 1`, and broadcast its token count/offset with `__shfl_sync`.
   - For `raster_group_m > 1`, build `smem.expert_m_block_offset[E+1]` once in 1 warp at kernel entry and resolve any swizzled `m_block_id` via a fully unrolled `ceil(log2(2E - 1))`-step binary search.

## Actionable Rule
1. Compute `raster_group_m` from actual device `L2` and `SM` counts using the closed-form formula above; force `group_m = 1` whenever `N * K * bytes_b <= 0.7 * L2`.
2. Gate Stream-K activation on `eta_SM` (`N_SM` quantum: keep pure DP when `T >= P` and `eta_SM >= 0.90`, including all `T = k * N_SM` like `102`/`170`). When Stream-K is active, use **`divisor = 10`** for 2-stage deterministic `d_part` Stream-K on `sm_89` (`SK-2w` for `tail_P <= P/10`, `SK-1w` `steady = T - tail_P` above `10%`), reserving `divisor = 2` strictly for zero-buffer in-kernel atomic Stream-K; always align K-slice boundaries to packed scale-word granularity.
3. For grouped MoE GEMMs, resolve `(expert_id, m_offset)` inside the kernel via 1-warp `__shfl_up_sync` + `__ballot_sync` + `__ffs` (or SMEM binary search under grouped raster) rather than launching separate host/GPU prefix-table kernels.

## Pitfalls & Falsifiers
- **Forgetting scale-word alignment in block-scaled MMA:** Splitting K across non-aligned boundaries splits packed 4-group scale words across two CTAs, corrupting `OMMA.SF`/`MXMMA` scale indexing. Always pad scheduling space to `kStreamKBlockAlignment`.
- **Porting `divisor = 2` blindly to 2-stage deterministic `d_part` Stream-K (or duplicating `steady = g0 - tail - P` in the `else` branch):** Regresses `sm_89` by `-13%..-19%` for `tail_P in (10%, 50%]` because `SK-2w` writes an extra full `P`-wave to `d_part`; always emit `SK-1w` (`steady = g0 - tail`) in the `else` branch and use `divisor = 10` for 2-stage `d_part` Stream-K.
