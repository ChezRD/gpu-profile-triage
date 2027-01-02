# `sm89-sfu-compile-fold-divergence-hfma2-round-to-odd-and-bf16-fp8-cvt`

- **Op:** `epilogue.elementwise`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On `sm_89` (`CUDA 13.5`), `ptxas` constant-folds compile-time `sin/cos.approx.ftz` literals with exact range reduction (`sin(1e6)=0xBEB33259`, `sin(1e9)=0x3F0BBC65`) while runtime execution emits `FMUL.RZ 0x3e22f983` + FTZ (`0xBEF15AE7`, `0x00000000`), `tanh.approx.f32` is non-FTZ (`<=118 ULP`), `hfma2`/`bf162_fma` round once without FP32 double-rounding, and `ptxas 13.5` rejects all four direct BF16-to/from-FP8 PTX conversions on `sm_89`.

## Mechanism & Silicon Evidence (`sm_89`, `CUDA 13.5`)
1. **`sin/cos.approx.ftz` Compile-Time vs. Runtime Range-Reduction Divergence:**
   - At runtime, `sin.approx.ftz.f32` / `cos.approx.ftz.f32` emit `FMUL.RZ R, x, 0x3e22f983` (`1/(2*pi)`) + FTZ before `MUFU.SIN`/`MUFU.COS` (preserving `-0` when `frac == 0` for negative inputs such as `-1e9` or `-FLT_MAX`).
   - When given a compile-time constant literal (`1e6`, `1e9`), `ptxas 13.5` constant-folds with exact range reduction, producing completely different bit patterns:
     - `sin(1e6)`: compile-time `0xBEB33259` vs runtime `0xBEF15AE7`.
     - `sin(1e9)`: compile-time `0x3F0BBC65` vs runtime `0x00000000`.
2. **Measured `sm_89` SFU (`MUFU`) Error & Subnormal Profile (`31` specials + `4,224` finite grid points):**

| Op | FTZ behavior | Max ULP vs `sm_89` | Max abs error | Special notes |
|---|---|---:|---:|---|
| `ex2.approx.ftz` | FTZ in/out | `2` | `1.19e-07` (`\|y\|<=1`) | Exact specials `0` diff |
| `lg2.approx.ftz` | FTZ in/out | `36` | `1.91e-06` | `lg2(FLT_MAX)=0x42FFFFFF` (`-1 ULP`) |
| `rcp.approx.ftz` | FTZ in/out | `1` | `3.91e-03` (large `\|y\|`) | `rcp(-0) = -Inf` |
| `rsqrt.approx.ftz` | FTZ in/out | `1` | `1.53e-05` (large `\|y\|`) | `rsqrt(-0) = -Inf`, `rsqrt(neg) = 0x7FFFFFFF` |
| `sin/cos.approx.ftz` | FTZ after `FMUL.RZ` | `215` (`cos`) | `3.28e-07` (`\|x\|<=1000`) | `cos(+-FLT_MAX) = 1.0` |
| **`tanh.approx.f32`** | **Non-FTZ** | `118` | `7.03e-06` | Subnormals pass through unchanged; `tanh(+-Inf)=+-1.0` |

3. **`hfma2` / `bf162_fma` Single-Rounding vs. FP32 Double-Rounding Trap:**
   - Hardware `HFMA2` / `HFMA2.BF16_V2` round once with no intermediate overflow (equivalent to FP32 round-to-odd before narrowing). Emulating or replacing them with FP32 `fmaf` followed by RNE narrowing introduces double-rounding errors:
     - `hfma2(0x2F10, 0x1C88, 0x3C00) = 0x3C01` (FP32 RN gives `0x3C00`).
     - `bf162_fma(0x3E14, 0x40E0, 0xAB80) = 0x3F81` (FP32 RN gives `0x3F82`).
   - `hmax`/`hmin`/`bf16_max`/`bf16_min` follow IEEE `maxNum`/`minNum` (`max(+0,-0)=+0`, `min(+0,-0)=-0`, both-NaN -> `0x7FFF`).
4. **BF16<->FP8 Conversion Gap & Saturation/NaN Rules on `sm_89`:**
   - `ptxas 13.5` on `sm_89` rejects all four direct BF16<->FP8 conversions (`cvt.rn.bf16x2.{e4m3x2,e5m2x2}`, `cvt.rn.satfinite.{e4m3x2,e5m2x2}.bf16x2`). Widen losslessly via `cvt.rn.f16x2.{e4m3x2,e5m2x2}` -> `f32` -> `bf16x2` (exact across all `256` byte codes).
   - `e4m3` saturates above `448` (`+-(464 + 1 ULP) -> 0xFE7E`, never NaN `0x7F`); `fadd_rd(+0, -0) = -0` (`0x80000000`).
   - `sm_89` FP64 RN NaN propagation: indeterminate ops (`0/0`, `Inf-Inf`) -> `0xFFF8000000000000`; operand `a` wins over `b`, `sNaN` is quieted with `| 0x0008000000000000`, and `dsub` checks NaN before negating `b` (preserving `b`'s sign bit).

## Actionable Rule
1. **Never pass large unreduced angles (`|x| >= 1e5`, e.g. raw RoPE positions * freq) into `sin/cos.approx.ftz` or test parity with compile-time literals:** perform FP64/Cody-Waite `2*pi` range reduction first so compile-time and runtime values agree.
2. **Use `tanh.approx.f32` knowing it is non-FTZ** (safe for tiny subnormal activations; `<=118 ULP` max error).
3. **In CPU reference oracles for `hfma2`/`bf162_fma`, use FP32 round-to-odd (not plain FP32 RNE)** before narrowing to FP16/BF16 to match hardware bit-for-bit.
4. **On `sm_89`, bridge FP8 -> BF16 via `f16x2 -> f32 -> bf16x2`** (and FP32 -> `e4m3x2`/`e5m2x2` via `cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32`) rather than emitting unsupported direct BF16<->FP8 PTX `cvt`.

## Verification & Falsifier
- Verify across `4,294,967,296` FP32 inputs for `e4m3`/`e5m2`/`f16`/`bf16` conversions and `4,224` SFU grid points + runtime (non-folded) large arguments (`1e6`, `1e9`).
- Falsifier: feeding runtime `1e6` vs compile-time `1e6` into `__sinf()` diverges at bit `0` (`0xBEF15AE7` vs `0xBEB33259`); emulating `hfma2` with plain `(half)fmaf(...)` fails on `(0x2F10, 0x1C88, 0x3C00)`.

## Related Recipes
- [fp64-horner-rope-and-cody-waite-2pi-zero-spill](fp64-horner-rope-and-cody-waite-2pi-zero-spill.md)
- [mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti](mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti.md)
- [q8-to-fp16x2-byte-perm-hsub2-vs-hfma2-precision-trap](q8-to-fp16x2-byte-perm-hsub2-vs-hfma2-precision-trap.md)
