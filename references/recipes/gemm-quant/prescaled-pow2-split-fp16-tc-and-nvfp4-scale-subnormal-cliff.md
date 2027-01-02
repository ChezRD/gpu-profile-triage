# `prescaled-pow2-split-fp16-tc-and-nvfp4-scale-subnormal-cliff`

- **Op:** `gemm.projection`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Algebraically folding an NVFP4 global down-projection scale ($s_{\text{down}} \approx 10^{-4}$) into SwiGLU's intermediate activation drives **`100%` (`20/20`) of `q8_1` FP16 block scales into FP16 subnormals** (`< 6.1e-5`); similarly, naive split-FP16 (`Q_hi + Q_lo`) loses `Q_lo` precision below `2^-14` (`1.71e-4` rel-L2 at `1e-4` scale), whereas exact power-of-2 prescaling ($2^{14 - q_e}$) cuts error **`2,068×`** (`8.27e-8`), and on heavy-tailed SwiGLU down projections `w4a4` suffers **`8.99×`** worse rel-L2 (`8.63%`) than `w4a8` (`0.96%`) while 2-limb `w4a4x2` achieves **`0.74%` (`1.29×` tighter than `w4a8`)**.

## Mechanism & Math
1. **NVFP4 global-scale fold -> FP16 subnormal cliff (`ANTI`):**
   - NVFP4 experts store per-projection FP32 global scales $s_{\text{gate}}, s_{\text{up}}, s_{\text{down}} \sim 10^{-4}$: $h = \text{SiLU}(s_{\text{gate}} Gx) \odot (s_{\text{up}} Ux), \; y = s_{\text{down}} (D h)$.
   - Algebraically folding $s_{\text{down}}$ into `up` before quantizing $h$ to `q8_1`/`Q8_0` pushes `amax(h) / 127` down to $\sim 10^{-7}$ — deep inside FP16's subnormal range (`< 2^-14 = 6.10e-5`, with minimum representable `5.96e-8` and only 0..9 mantissa bits!), inflating expert error from `~1%` to `2%–12%` (and flushing smaller blocks completely to zero!).
2. **Heavy-tailed SwiGLU `w4a4` vs `w4a8` vs `w4a4x2` cliff:**
   - SwiGLU outputs $h = \text{SiLU}(g) \odot u$ exhibit heavy kurtosis (`max|h|/rms = 4..9`). Quantizing $h$ to single-limb 4-bit `E2M1` (`w4a4`) suffers **`~8.6%`** relative L2 error vs **`0.96%`** for 8-bit `q8_1` (`w4a8`, **`8.99×` tighter**).
   - Splitting $h$ into a 2-limb `E2M1` residual pair (`w4a4x2`: `q1 = E2M1(h)`, `q2 = E2M1(h - q1)`) drops down-projection error to **`0.74%`** — beating `w4a8` in accuracy (`1.29×`) while staying native FP4 on Blackwell (`sm_120a`).
3. **Exact power-of-2 prescaling for split-FP16 (`Q_hi + Q_lo`) Tensor Core attention (`WIN`):**
   - When splitting FP32 `Q` into `Q_hi = fp16(Q)` and `Q_lo = fp16(Q - Q_hi)` for multi-pass FP16 TC dot products, `Q_lo` is `~2^-11` smaller than `Q_hi`. Whenever `|Q| <= 1e-2`, `|Q_lo|` falls below FP16's `2^-14` normal threshold and truncates/flushes!
   - Scaling `Q` by exact power-of-two `pscale = ldexpf(1.0f, 14 - qe)` (where `frexpf(qmax, &qe)`) shifts **zero mantissa bits** (`0` rounding error) and places `max|Q|` in `[2^13, 2^14)` so `Q_lo` sits around `~2^2..2^3` (100% normal!). Fold `ldexpf(1.0f, qe - 14)` back into the softmax scale at zero cost. Apply the exact same dynamic `16384 / vmax` scaling when folding `V`-scale into split-FP16 `P`, and guard `3×FP16` Ozaki against FP16 overflow (`|ha| <= 65504`).

## Actionable Rule
1. **Never** fold a downstream projection's tiny FP32 global scale ($s_{\text{down}} \sim 10^{-4}$) into an intermediate activation that will be quantized with an **FP16** block scale (`Q8_0`/`q8_1`). Always apply $s_{\text{down}}$ in FP32 *after* the down-projection dot product.
2. For heavy-tailed SwiGLU down projections on FP4 weights, **do not** use single-limb `w4a4`; use `w4a8` (`Q8_1` activations) on `sm_80..89` or 2-limb `w4a4x2` on native FP4 TC rungs (`sm_100a/120a`).
3. In any split-FP16 (`hi + lo`) Tensor Core attention or recurrence kernel, prescale inputs by exact power-of-two $2^{14 - q_e}$ (`frexpf`/`ldexpf` or exponent-field bit manipulation) so `lo` stays strictly above FP16's `2^-14` subnormal cliff.

## Verification & Falsifier
- **Silicon / IEEE-754 FP64-oracle verification (`sm_89`, SwiGLU `H=640, N=256`, `max|h|/rms ~ 6`, `s_down = 1e-4`):**
  - NVFP4 `s_down` fold into `q8_1`: unfused = `0.96%` rel-L2 (**`0/20` subnormal blocks**) vs folded `s_down` = **`20/20` (`100%`) subnormal blocks** (`1.17×` error at `s_down = 1e-4`, escalating to `2–12%` and complete zero-flush on low-variance channels or `s_down <= 5e-5`).
  - Heavy-tailed SwiGLU down-projection rel-L2: **`w4a4 = 8.63%`** vs **`w4a8 = 0.96%` (`8.99×` tighter)** vs **`w4a4x2 = 0.74%` (`1.29×` tighter than `w4a8`, `11.6×` tighter than `w4a4`)**.
  - Split-FP16 (`Q_hi + Q_lo`) dot product (`D=128`, `256` trials) naive vs exact $2^{14 - q_e}$ prescaling:
    - `mag = 1e-4`: `1.710e-4` -> **`8.266e-8` (`2,068.3×` tighter!)**.
    - `mag = 1e-3`: `1.653e-5` -> **`7.866e-8` (`210.2×` tighter!)**.
    - `mag = 1e-2`: `1.714e-6` -> **`7.756e-8` (`22.1×` tighter!)**.
    - `mag = 1.0`: `7.549e-8` -> `7.449e-8` (`1.0×`).
- **Falsifier:** If activation block scales are stored in FP32 (e.g., `Q8_0` with FP32 scale instead of FP16) or `E8M0` (exponent `[-127..+127]`), the `6.1e-5` FP16 subnormal cliff disappears; likewise, split-FP16 prescaling is unnecessary when inputs are strictly RMSNorm-normalized to $O(1)$ without tiny scalar multipliers.

## Pitfalls
- Clamp `14 - qe` when `qmax == 0.0f` (empty/masked rows) so `ldexpf` does not produce `Inf`/`NaN` (`0 * Inf = NaN`).
- When using `E2M1` 2-limb (`w4a4x2`), compute the second limb's scale from `amax(h - q1)` per 16-element block — reusing the first limb's scale wastes the entire dynamic range of limb 2.
