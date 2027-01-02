# `welford-vs-two-pass-centered-and-naive-variance-norm`

- **Op:** `rmsnorm`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Naive 1-pass `E[x^2] - E[x]^2` suffers `181%` catastrophic cancellation on shifted inputs (`N(1000, 0.01)`), while adaptive-block 2-pass centered `(x - mu)^2` beats 1-pass Welford by `14.3%` at `D=1024` (`2` vs `12` `MUFU.RCP` ops) when rows fit L1/L2.

## Mechanism & Math
1. **Numerical stability:** Computing variance as $\text{E}[x^2] - \text{E}[x]^2$ subtracts two nearly equal large floats when $\sigma \ll |\mu|$, losing all mantissa bits (`FP32` has 24 bits: at $\mu=1000, \sigma=0.01$, $\mu^2 = 10^6$ while $\sigma^2 = 10^{-4}$ — a $10^{10}$ ratio exceeding FP32's $1.6 \times 10^7$ precision!). Both **1-pass Welford** (with count-weighted parallel merge: $\delta = \mu_b - \mu_a$, $\mu = \mu_a + \delta \frac{n_b}{n}$, $M_2 = M_{2a} + M_{2b} + \delta^2 \frac{n_a n_b}{n}$) and **2-pass centered** $\frac{1}{D}\sum (x_i - \mu)^2$ avoid catastrophic cancellation.
2. **Epsilon placement:** `rsqrtf(var + eps)` bounds the radicand away from zero; `1.0f / (sqrtf(var) + eps)` alters the derivative and inflates error `18x–87x` when `var` is small.
3. **2-pass vs Welford speed crossover:** Welford's inner recurrence executes an integer-to-float count conversion + `__fdividef` (`MUFU.RCP`) per element plus `3x` shuffle exchanges per butterfly step (`12 MUFU.RCP`, `31 SHFL.BFLY`), whereas 2-pass centered uses plain `FADD` + `FFMA` (`2 MUFU.RCP`, `21 SHFL.BFLY`). As long as the row (`D * sizeof(T)`) remains L1/L2-resident between pass 1 and pass 2 (`D <= 4096` -> `<= 16 KiB/row` in `FP32`), 2-pass centered is faster; Welford wins only when `row_bytes` exceeds cache capacity or is already register-staged in one load pass.
4. **Adaptive CTA sizing + warp shuffle:** Replacing a fixed `256`-thread `__syncthreads()` tree with `blockDim.x = (D <= 32 ? 32 : D <= 128 ? 128 : 256)` + `__shfl_xor_sync` (`0` barriers for `D <= 32`, `2` barriers for `D > 32`) eliminates idle threads and tree-barrier stalls.

## Actionable Rule
- **Banned:** Never compute LayerNorm variance as `E[x^2] - E[x]^2`; never place `+ eps` outside `sqrtf`; never average Welford warp means without count weights (`n_a, n_b`).
- **Selection rule:** For `row_bytes <= L1_per_CTA` (`D <= 4096` FP32/FP16/BF16), prefer **2-pass centered** `(x - mu)^2` (or register-cached 1-pass if `D / blockDim.x` fits in registers) using FP32 accumulation, `rsqrtf(var + eps)`, adaptive `blockDim.x in {32, 128, 256}`, and warp-shuffle reduction. Use **1-pass Welford with parallel merge** when `row_bytes` exceeds L1/L2 and register staging overflows.
- For **RMSNorm** (no mean subtraction), 1-pass $\sum x_i^2$ has no cancellation risk — stage `x_i` in registers or use 2-pass only if `D` overflows register budget.

## Verification & Falsifier
- **Empirical probe:**
 - `N(1000, 0.01)`: `1pass E[x^2]-E[x]^2` -> `max_abs = 10.38, rel_L2 = 1.810`; `Welford` -> `7.261e-3, 2.573e-3`; `2pass centered` -> `7.958e-3, 2.613e-3`; `eps-outside` -> `0.2313, 4.786e-2`.
 - Latency (`N=4096`): `D=32` `46.11 -> 6.20 us (7.44x)` via adaptive shuffle; `D=1024` `2p_shfl = 47.45 us` vs `welford = 55.35 us` (**14.3% faster**); `D=4096` `2p_shfl = 573.41 us` vs `welford = 590.82 us` (**3.0% faster**).
- **Falsifier:** If `D` is huge (`>= 32768`, `>= 128 KiB/row` exceeding L1/L2 per CTA) and cannot fit in registers, 2-pass forces a second DRAM read and Welford wins.

## Pitfalls
- Testing LayerNorm only on zero-mean unit-variance `randn()` passes `E[x^2] - E[x]^2` at `5.8e-8` rel-L2 and hides the `181%` shifted-activation failure completely.
