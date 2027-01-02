# `vhead-bitplane-cauchy-schwarz-seed-best-exact-argmax`

- **Op:** `gemm.projection`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Repacking quantized `lm_head` weights (`Q8_0`/`Q6_K`/`Q4_K`/`Q5_K`) into a 4-bit `hi4` nibble plane (`~0.5×` DRAM) with 8-group FP16 rounded-UP Cauchy-Schwarz residual norms plus a 1-warp Seed-Best exact pass cuts survivor tiles `100×` (`1.04%–1.45% -> 0.01%`) and speeds exact greedy argmax `1.76×–1.79×` on `sm_89` (`1.226 -> 0.696 ms` at `T=1`, `1.282 -> 0.718 ms` at `T=8`) with `0` false negatives and `0` candidate-list atomics.

## Mechanism & Math
Heuristic K-slice top-$R$ `lm_head` pruning can drop the true argmax when remaining $K$ dimensions carry opposing dot-product mass. An exact 4-bit bit-plane screen guarantees **zero false negatives** across all $V$ vocabulary rows while reading half the weight bytes:
1. **Load-time 4-bit decomposition:** Split each `Q8_0` row $w = 16 \cdot \text{hi}_4 + 8 + \text{lo}_c$ ($\text{hi}_4 = w \gg 4 \in [-8, 7]$, $\text{lo}_c = (w \mathbin{\&} 15) - 8 \in [-8, 7]$; or centered round-to-nearest $\text{hi}_4$ for `Q6_K`/`Q4_K`/`Q5_K`) into coalesced 4-bit `uint2` tiles (`hi_tiled`, `~0.5×` size) plus 8-group FP16 residual L2 norms rounded **strictly upward** (`f32_to_f16_round_up(sqrt(err_sq) * 1.005f)` -> `rho_sb[V][8]`, 1 coalesced `uint4` load/row).
2. **Stage 1 (`IMMA.16832.S8` + `0x4B400000`):** Stream only `hi_tiled` across `T = 1..16` tokens simultaneously, unpacking 4-bit nibbles via SWAR `v | ((v & 0x08080808u) * 0x1Eu)` into `int8x4`, computing per-row interval bounds `ap ± sum_g rho_sb[r][g] * ||x_t[g]||_2`, storing `tile_hi[t][tile]` in L2 (`~1 MB`), updating `d_max_lo[t]` via ordered-int32 `atomicMax`, and tracking the top-1 approximate row `d_seed_best[t]` via 64-bit packed `(ordered_u32(ap) << 32) | (~row)`.
3. **1-warp Seed-Best pass (`~1.5 us`):** Evaluate the **exact** dot product of `d_seed_best[t]` and raise `d_max_lo[t] = max(d_max_lo[t], exact(seed_row))`. Because the winner's lower bound no longer pays `-rad`, the effective pruning margin shrinks by `~2×`, collapsing survivor tiles by `~100×`.
4. **Stage 2 (zero candidate list):** Scan `tile_hi[t][tile] >= d_max_lo[t]` directly in L2 and evaluate exact full-precision dot products only on surviving 16-row tiles, reducing exact argmax with tie-breaking lowest-row 64-bit `atomicMax`.

## Actionable Rule
1. For exact greedy `lm_head` argmax on quantized vocabularies (`V >= 64K`), replace heuristic top-$R$ K-slice pruning with a 4-bit `hi4` `IMMA.16832.S8` screen + 8-group upward-rounded FP16 Cauchy-Schwarz `rho_sb` + 1-warp Seed-Best exact pass + zero-candidate-list L2 tile-bound scan.
2. Always include the 1-warp Seed-Best pass before Stage 2: skipping it leaves `~100×` more survivor tiles (`1.04%–1.45%` vs `0.01%`) and wastes `+15.6%` wall-time at `T = 8`.
3. Round every `rho_sb` norm strictly upward in FP16 (`++h` if `__half2float(h) < v`) and add a small FP32 accumulation guard (`1e-3f * |ap| + 1e-4f`) so mathematical soundness holds despite FMA reordering.

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`, `V = 151,936`, `K = 2048`, `Q8_0` `311 MB` raw -> `155 MB` `hi4` + `19.4 MB` scales + `2.4 MB` `rho_sb`):**
  - `T = 1`: full exact `1.226 ms` vs `hi4` without seed `0.694 ms` (`1.04%` survivors) vs `hi4` + Seed-Best **`0.696 ms`** (**`1.76×` speedup**, **`0.01%` survivors**, `1/1` exact).
  - `T = 8`: full exact `1.282 ms` vs `hi4` without seed `0.830 ms` (`1.45%` survivors) vs `hi4` + Seed-Best **`0.718 ms`** (**`1.79×` speedup**, **`0.01%` survivors**, `8/8` exact).
  - SASS resources: `k_stage1_hi4` `40–42` regs, `k_seed_best` `46` regs, `k_stage2_exact` `40` regs, **`0 B` stack** across all 3 kernels.
- **Falsifier:** On flat/near-uniform logit distributions (e.g., high-temperature sampling requiring full vocabulary probabilities, or adversarial inputs with zero top-1/top-2 gap), survivor fraction approaches `100%` and Stage 1 + Stage 2 reads `~1.5×` the raw weight matrix; use strictly for greedy argmax or tight top-$K$ screening with a guarded fallback.
- **Stochastic `top_p`-only certificate (`pruned_mass_ub`) & multi-slot `BLK_MAX` union (`sm_89 @ 2535 MHz`, `V = 151,936`):**
  - Accumulating `pruned_mass_ub = sum_{UB < tau} exp((UB - z_seed) / T)` and certifying `cand[cut] >= tau` AND `acc_at_cut0 >= top_p * (Z_surv + z_pruned_ub)` extends exact `0`-KL screening to `top_p` nucleus sampling: spiked distribution pruned **`99.99%`** (`16 / 151,936` survivors, `cert_fail = 0`); flat adversarial distribution kept **`151,936 / 151,936`** (`0%` pruned, `cert_fail = 0`).
  - For `M = 15` draft slots (`K = 2048`), a 1-bit `BLK_MAX` block-max screen + non-mutating bitmask union + persistent exact rescore over surviving 128-col blocks dropped `58.298 ms` full exact down to **`3.090 / 3.111 / 3.119 ms` (`18.86× / 18.74× / 18.69×`)** at `top_b = 16 / 24 / 32` *(caveat: synthetic `memset 0xAA` test produced identical scores across all 15 warps, keeping `union_blks = 16/24/32` of `1,187`; real speedup scales inversely with union width)*.

## Pitfalls
- Rounding `rho_sb` with round-to-nearest instead of round-up can under-estimate a row's true upper bound by `0.5` FP16 ULP and cause rare false-negative argmax misses.
- Keeping a fixed-size global candidate array with `atomicAdd` risks silent overflow on flat distributions; scanning `d_tile_hi[t][tile]` in L2 is overflow-free and CUDA Graph safe.
