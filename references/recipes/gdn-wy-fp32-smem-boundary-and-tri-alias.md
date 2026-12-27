# `gdn-wy-fp32-smem-boundary-and-tri-alias`

- **Op:** `gdn.prefill`
- **Bottleneck:** `smem-capacity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Retains FP32 SMEM for the GDN WY triangular solve `(I + L)^-1` when high-condition-number chunks break BF16/FP16 (`9.63e-3` rel-L2 at `cond=73.9` vs `2.64e-7` FP32), while aliasing `L` over `Qs` and staging only the `C*(C-1)/2` strictly lower triangle of `K K^T` to hold SMEM `<= 48 KB` (2 CTAs/SM, 0 B stack).

## Mechanism & Math
In chunked Gated DeltaNet (GDN) prefill over chunk size $C \in \{32, 64\}$, the extended WY factorization solves the lower unit-triangular system:
$$(I + L) [U \mid W] = [\text{diag}(\beta) V \mid \text{diag}(\beta e^G) K], \quad L_{ij} = \beta_i e^{G_i - G_j} (k_i \cdot k_j) \text{ for } i > j.$$
Because errors in forward substitution $x_i = \text{rhs}_i - \sum_{j<i} L_{ij} x_j$ amplify proportionally to $\kappa(I + L)$, low-precision SMEM storage of $L$ fails when keys are near-collinear and $\beta_i \to 1$. Empirical measurement shows at $C=64, \kappa(I+L)=73.9$, `BF16` SMEM `L` suffers `9.63e-3` rel-L2 (`7.08e-2` max-abs) and `FP16` suffers `1.06e-3`, whereas `FP32` maintains `2.64e-7` (`OZAKI_FP32_BOUNDARY`).

However, keeping separate FP32 SMEM arrays for `Ks`, `Qs`, `K K^T`, and `L` (`>= 56–64 KB`) halves occupancy to 1 CTA/SM on `sm_89` (`100 KB` SMEM). Two exact lifetime reductions cut `chunk_prepare` SMEM to `44,416 B` (`<= 48 KB`, keeping **2 CTAs/SM** and `0 B` stack):
1. **Alias `L` over `Qs`:** `Qs` (`64 x 136 x 2 B = 17,408 B`) is dead immediately after the `Q @ K^T` MMA barrier, freeing space for `L` (`64 x 64 x 4 B = 16,384 B`).
2. **Stage strictly lower triangle `KkLow` (`C*(C-1)/2` floats):** For $C=64$, storing only $2,016$ strictly lower elements (`8,064 B` vs `16,384 B`) lets the `kk[4][4]` and `qk[4][4]` MMA fragment registers die before the `float x[C-1]` forward-substitution register loop, preventing `128 B` local stack spills across shared GQA/GVA value heads (`gh >= 1`).

## Actionable Rule
1. Justify an FP32 SMEM `L` tile under `AUDIT_FP_MAT_SMEM_FLOAT_TILE` (`OZAKI_FP32_BOUNDARY`) strictly for the triangular solve `(I + L)^-1` (never for general `K`/`Q`/`V` staging, which stays `BF16`/`FP16` or block-exponent `int8`/`int16`).
2. Alias `float L[C][C]` in a SMEM union over the dead `Qs` operand tile after `Q @ K^T` completes, and store only the `C*(C-1)/2` strictly lower triangle of `K K^T` (`tri_idx(r, j) = (r*(r-1)>>1) + j`) so MMA accumulator registers expire before forward substitution (`0 B` stack).
3. Verify total SMEM per CTA `<= 48 KB` (`49,152 B` minus `+1,024 B` reserved SMEM per CTA on `sm_89+` when targeting `2 CTAs/SM`).

## Verification & Falsifier
- Empirical probe (WY triangular solve): `FP32` `(I+L)^-1` rel-L2 = `2.64e-7` vs `BF16` `9.63e-3` (`36,400x` tighter).
- **Independent `sm_89 @ 2535 MHz` recurrent-state silicon proof (1-copy Ozaki-2 2-limb `s_hi + s_lo` `int8` + per-32-row `float` scale = `2.125 B/el` vs `4.00 B/el` FP32, `M=16`, `128x128`, unit-norm keys `g=0.95, beta=0.1`, `0 B` stack, `faial DRF PASS`, `4/4 sanitize PASS`):**
  - Parity: **16-step `relL2 = 2.638e-05`**, **256-step (16-chunk) cumulative `relL2 = 3.225e-05`** (zero drift explosion vs single-limb INT8).
  - L2-warm single layer (`48` heads, `3.00` vs `1.59 MiB`): `FP32 = 20.40 us` vs `Ozaki-2 = 20.64 us` (`0.99x`, negligible overhead; NCU `regs=96`, `0 B` stack).
  - Cold DRAM (`768` heads = 16 layers, `48.0` vs `25.5 MiB` state R+W): **`FP32 = 532.64 us` vs `Ozaki-2 = 350.17 us` (`1.52x` real silicon speedup + `1.88x` smaller recurrent state)**.
- Inspect `nvcc -Xptxas=-v` / `cuobjdump`: assert `STACK == 0`, `SHARED <= 48,128 B` (leaving `>= 2 CTAs/SM` on `100 KB` `sm_89`).
- **Falsifier:** If algebraic gate factoring ($L' = \text{StrictLower}(\text{diag}(\beta) K K^T)$) plus bounded-$\beta$ layers keep $\kappa(I+L') \le 2$ across all real prompts and `INT16` passes end-to-end 2-turn FP64 parity (`<= 1e-5` rel-L2), downgrade `L` to per-row scaled `int16_t` (`2x` smaller SMEM).

## Pitfalls
- Leaving `kk[4][4]` / `qk[4][4]` register arrays live across the `float x[63]` forward-substitution loop triggers `128 B` local stack spills (`STL`/`LDL`).
- Omitting the `C*(C-1)/2` union reuse inflates SMEM past `50 KB` on `sm_89`, silently dropping occupancy from `2 CTAs/SM` to `1 CTA/SM`.
