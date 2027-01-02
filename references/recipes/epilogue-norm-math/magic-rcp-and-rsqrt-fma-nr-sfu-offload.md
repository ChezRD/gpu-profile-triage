# Magic-Constant `RCP` (`0x7EF311C2`) & `RSQRT` (`0x5F375A86`) + `FFMA` Newton-Raphson SFU Offload

- **ID:** `magic-rcp-and-rsqrt-fma-nr-sfu-offload`
- **Verdict:** `WIN`
- **Backend:** `cuda`
- **Operator:** `sfu-math`
- **Bottleneck:** `epilogue-fusion`
- **Source:** `core`
## Summary
- **Hook:** `MUFU.RCP` and `MUFU.RSQ` execute on the 4-lane/SMSP `mio_pipe` (`$VQ_MUFU`, 8 cyc/warp), throttling softmax/RMSNorm/attention epilogues when `FFMA` (1 cyc/warp) is idle. Replacing or splitting `MUFU` with IEEE-754 magic-constant initial guesses (`0x7EF311C2u - bits` for `1/x`; `0x5F375A86u - (bits >> 1)` for `1/sqrt(x)`) plus residual-form `FFMA` Newton-Raphson delivers `+12.2%` (0-SFU) to `+46.7%` (50/50 split) on `1/x` and `+23.1%` (75/25 split, ILP>=4) on `1/sqrt(x)` on `sm_89`.
- **When to use:** Epilogues or normalization/softmax loops with `SFU_OR_EPILOGUE_BOUND` / `stall_mio_throttle` / high `xu_pipe` utilization and ILP >= 4 independent positive normal floats per thread.
- **When NOT to use:** Latency-bound single-chain scalar reductions (`ILP <= 2`, e.g., 1 `rsqrt` per RMSNorm row) where serial NR chain latency (~28 cyc) exceeds `MUFU.RSQ` (~18 cyc), or inputs that may be subnormal/zero/Inf/NaN without guard.

## Mechanism & Formula
For positive normal `float x > 0` (`u = __float_as_uint(x)`):
1. **Reciprocal (`1/x`) — `1 IADD3 + 2k FFMA`, `0 SFU`, `0 F2I`:**
   ```cpp
   float y = __uint_as_float(0x7EF311C2u - __float_as_uint(x));
   // Repeat k=2 times (~6.6e-6 rel err) or k=3 times (~6.0e-8, FP32 full precision):
   float e = __fmaf_rn(-x, y, 1.0f);
   y = __fmaf_rn(y, e, y);
   ```
   For signed `x`, strip sign with `fabsf(x)` (`FABS`) and re-apply sign via bitmask `LOP3` or `copysignf`.
2. **Reciprocal square root (`1/sqrt(x)`) — `1 SHF + 1 IADD3 + 3k FMUL/FFMA`, `0 SFU`, `0 F2I`:**
   ```cpp
   float y = __uint_as_float(0x5F375A86u - (__float_as_uint(x) >> 1));
   float xh = 0.5f * x;
   // Repeat k=2 times (~4.7e-6 rel err) or k=3 times (~8.8e-8):
   y = __fmaf_rn(y, __fmaf_rn(-xh, y * y, 0.5f), y);
   ```
3. **Dual-pipe split ratio (saturating `VQ_MUFU` + `FFMA` simultaneously):**
   - `1/x`: **50/50 split** (half lanes `rcp.approx.ftz.f32`, half `Magic-2NR/3NR`) balances 8-cyc `MUFU.RCP` against 5–7 cyc `IADD3 + 4..6 FFMA`.
   - `1/sqrt(x)`: **75/25 split** (3 `rsqrt.approx.ftz.f32` + 1 `Magic-2NR` at `ILP=4`) balances 8-cyc `MUFU.RSQ` against ~10-cyc `SHF + IADD3 + 6 FMUL/FFMA`.

## Silicon Verification (`sm_89`, RTX 4060 Ti @ 2535 MHz, `nvcc 13.4`)
- `1/x` (`ILP=4`, `cuobjdump`: `IADD3 R, -R.reuse, 0x7ef311c2, RZ` + `2k FFMA`):
  - `MUFU.RCP (100%)`: `1307.8 Grcp/s`, `max_rel_err = 9.70e-8`
  - `Magic-2NR (0 SFU)`: **`1467.8 Grcp/s` (`+12.2%`)**, `max_rel_err = 6.57e-6`
  - `50/50 MUFU + Magic-2NR`: **`1919.1 Grcp/s` (`+46.7%`)**, `max_rel_err = 6.57e-6`
  - `50/50 MUFU + Magic-3NR`: **`1603.8 Grcp/s` (`+22.6%`)**, `max_rel_err = 9.70e-8`
- `1/sqrt(x)` (`ILP=4`, `cuobjdump`: `SHF.R.U32.HI` + `IADD3 0x5f375a86` + `3k FMUL/FFMA`):
  - `MUFU.RSQ (100%)`: `1230.72 Grsq/s`, `max_rel_err = 1.25e-7`
  - `75/25 MUFU + Magic-2NR`: **`1515.28 Grsq/s` (`+23.1%`)**, `max_rel_err = 4.66e-6`
  - `Magic-2NR (100%, ILP=2 latency-bound)`: `490.91 Grsq/s` (`-58.1%` regression — proves ILP>=4 requirement).
- Verify emitted SASS with `gpu_diag.py sass-verify <bin> --expect magic_rcp_nr` or `magic_rsq_nr`.
