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
     $$\text{ub} = \left\lfloor \frac{\text{act\_budget}}{\text{BM} \cdot K \cdot \text{bytes}_a} \right\rfloor, \qquad \text{lb} = \left\lceil \frac{\text{SMs}}{N_{\text{blocks}}} \right\rceil, \qquad g = \max\!\left(1,\; \min(m_{\text{blocks}}, \text{ub} \ge \text{lb} \text{ ? } \max(\text{ub}, \text{lb}) \text{ : } \text{ub})\right)$$
   - **MoE L2 Working-Set Estimator:** Estimate concurrent active experts across resident CTAs as $E_{\text{conc}} = \min(E,\; 1 + \text{resident\_ctas} \cdot E / (m_{\text{tiles}} \cdot n_{\text{tiles}}))$, total concurrent bytes $= E_{\text{conc}} \cdot N \cdot K \cdot \text{bytes}_b$, and enable `raster_group_m > 1` only when `shape_m >= E * BM * min_m_tiles` and `weight_tile_bytes * SMs > L2`.

2. **Architecture-Specific Stream-K Wave-Merge & Scale Alignment:**
   - A Stream-K tail of `<= 1 / divisor` of a wave merges into the previous wave (`streamk_mn_blocks += num_cta_groups`): `divisor = 2` on `sm_89` (merge up to `50%` wave tail when not using TMA store), `1` on `sm_100` with TMA-C, and `10` (`10%`) on Ampere/Hopper.
   - Cap splits at `kMaxSlices = 10` (`kMinSliceIters = max(min(K_blocks, 2), ceil((K_blocks - 1) / 9))`) and align Stream-K slices to `max(kMaxGroupSize / BK, kAsBlocksPerWord)` so every slice begins on a complete packed scale word.

3. **Prefix-Table-Free Grouped MoE Scheduling (0 Host Preprocessing):**
   - For `raster_group_m == 1`, scan 32 experts per iteration in 1 warp via `__shfl_up_sync` prefix sum of `ceil(tokens / BM)`, find the target expert via `__ffs(__ballot_sync(0xFFFFFFFFu, m_block_in_expert < prefix)) - 1`, and broadcast its token count/offset with `__shfl_sync`.
   - For `raster_group_m > 1`, build `smem.expert_m_block_offset[E+1]` once in 1 warp at kernel entry and resolve any swizzled `m_block_id` via a fully unrolled `ceil(log2(2E - 1))`-step binary search.

## Actionable Rule
1. Compute `raster_group_m` from actual device `L2` and `SM` counts using the closed-form formula above; force `group_m = 1` whenever `N * K * bytes_b <= 0.7 * L2`.
2. When using deterministic Split-K or Stream-K on `sm_89`, merge tail waves up to `50%` (`divisor = 2`) and always align K-slice boundaries to packed scale-word granularity.
3. For grouped MoE GEMMs, resolve `(expert_id, m_offset)` inside the kernel via 1-warp `__shfl_up_sync` + `__ballot_sync` + `__ffs` (or SMEM binary search under grouped raster) rather than launching separate host/GPU prefix-table kernels.

## Pitfalls & Falsifiers
- **Forgetting scale-word alignment in block-scaled MMA:** Splitting K across non-aligned boundaries splits packed 4-group scale words across two CTAs, corrupting `OMMA.SF`/`MXMMA` scale indexing. Always pad scheduling space to `kStreamKBlockAlignment`.
