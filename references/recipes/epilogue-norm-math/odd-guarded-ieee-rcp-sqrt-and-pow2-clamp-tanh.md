# `odd-guarded-ieee-rcp-sqrt-and-pow2-clamp-tanh`

- **Op:** `elementwise.pointwise`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Batching `odd`-guarded IEEE-exact `rcp_in_range` + `sqrt_in_range` (`ILP=4`, single basic block with rare slowpath) yields **`1.347×`** (**`0` errors / `1M`**) on `sm_89 @ 2535 MHz`, and power-of-2 factored `ClampP` `clamp_tanh` (`s = 4`) beats `libdevice tanhf` **`1.17×`** bit-identically (**`0` errors / `1M`**; `tanh.approx.f32` hits **`2.31×`** at `131 ULP`).

## Mechanism & Math
1. **`odd`-guarded single-basic-block IEEE-exact `rcp` / `sqrt` (`ILP=4`):**
   - Plain `__frcp_rn(y)` and `sqrtf(y)` inject slowpath branches per element, splitting basic blocks and serializing latency. For normals `y ∈ [2^-60, 2^100]`, `rcp.approx.ftz.f32` + 1 Newton-Raphson FMA step and `rsqrt.approx.ftz.f32` + 1 Karp/Markstein step match IEEE rounding:
     ```cpp
     float rcp_in_range(float y) {
       float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
       return __fmaf_rn(r, __fmaf_rn(-y, r, 1.0f), r);
     }
     float sqrt_in_range(float y) {
       float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
       float s = __fmul_rn(y, r);
       return __fmaf_rn(__fmaf_rn(-s, s, y), __fmul_rn(0.5f, r), s);
     }
     ```
   - Accumulate `odd |= !(v[k] >= 0x1p-60f && v[k] <= 0x1p100f)` (negated comparisons catch `NaN` and `Inf` too!) across 4 independent elements, issuing the IEEE fallback **once** only if `odd != 0`.
2. **Power-of-2 factored bit-exact `s * tanhf(max(x, 0) / s)` (`ClampP` / `clamp_tanh`):**
   - When cap `s` is a power of 2, scaling by `s` only shifts IEEE-754 exponents. Precomputing `i = 1/s, i2 = i*i, ex = 0x1.715476p+1f * i, two = -2.0f * s, from = 0x1.333334p-1f * s` and Horner coefficients `c0..c3` on the host removes the divide, rescale, and sign branch while matching `libdevice` bit-for-bit; if `131 ULP` error is tolerable, native `tanh.approx.f32` (`MUFU=1`) runs twice as fast.

## Actionable Rule
1. In FP32 normalization/activation loops that require strict **0-ULP IEEE exactness** without global `-ftz=true`, unroll groups of 4 with `odd |= !(in_range)` and inline `rcp_in_range` / `sqrt_in_range` + one cold fallback branch.
2. For power-of-2 clamped `tanh` activations (`s * tanhf(max(x, 0) / s)`), use `ClampP` `clamp_tanh` when bit-exact parity is required, or `s * tanh.approx.f32(max(x, 0) / s)` when `~131 ULP` approximation error is acceptable.

## Verification & Falsifier
- **Silicon + SASS (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - Exactness (`1M` randomized FP32 inputs across exponents `2^-59..2^99`): **`rcp_errs = 0`**, **`sqrt_errs = 0`**, **`clamp_tanh_errs = 0`** (`tanh.approx.f32` **`max_ulp = 131`**).
  - `rcp + sqrt` `ILP=4`: `ieee = 0.1708 ms (REG:20, 480 SASS insts, MUFU=13, CALL=8)` -> **`odd_guard = 0.1268 ms (1.347×, REG:27, 592 SASS insts, MUFU=20, CALL=9)`**.
  - `clamp_tanh` (`s = 4.0f`): `libdevice = 0.0993 ms (REG:14, 112 insts, MUFU=2)` -> **`clamp_tanh = 0.0850 ms (1.17×, REG:16, 112 insts, MUFU=2)`** -> **`mufu_tanh = 0.0430 ms (2.31×, REG:10, 80 insts, MUFU=1)`**.
- **Falsifier:** Outside `[2^-60, 2^100]` (subnormals, overflow, `0`, `Inf`, `NaN`), `rcp_in_range` / `sqrt_in_range` require the `odd` IEEE fallback; for non-power-of-2 `s`, `ClampP` loses exact exponent factoring.

## Pitfalls
- Writing `v < 0x1p-60f || v > 0x1p100f` silently **misses `NaN`** (IEEE comparisons with `NaN` return `false`); always negate the inside-range conjunction `!(v >= lo && v <= hi)`.
- Remember `odd`-guarded fast-paths add `+7` GPRs (`REG: 20 -> 27`) and keep one cold slowpath `CALL` for rare outliers.
