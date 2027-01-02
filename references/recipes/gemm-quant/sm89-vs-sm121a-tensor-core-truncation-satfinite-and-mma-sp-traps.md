# `sm89-vs-sm121a-tensor-core-truncation-satfinite-and-mma-sp-traps`

- **Op:** `gemm.mma`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Ada (`sm_89`) and Blackwell (`sm_121a`) Tensor Cores use incompatible internal accumulator widths and K sub-pass schedules (`sm_89` splits `2x K/2` with `kFrac=24` for FP16/BF16/TF32 and `kFrac=13` 14-bit RTZ for FP8, whereas `sm_121a` runs single-pass `kFrac=25` 24-bit RTZ; `201,566/223,040` E4M3 words diverge vs RNE), `.satfinite` INT MMA clamps mid-K (`2x K/2`), `m8n8k4.{f16,bf16}` lowers to `FMUL`/`FFMA`, and `mma.sp m16n8k32.f32.f16` with `psel=2/3` compiles under `ptxas 13.5` yet traps `cudaErrorIllegalInstruction (715)` on `sm_89`.

## Mechanism & Silicon Parity Model (`sm_89` vs `sm_121a`)
PTX leaves internal `mma.sync` summation order, guard bits, and rounding architecture-defined. Direct bit-exact silicon captures (`sm_89` `CUDA 13.5` and `sm_121a` `nvcc 13.0.88`, verified against independent Shewchuk-exact FP64 reference oracles) establish exact architectural divergences:

| Arch / Instruction | Sub-passes | `kFrac` (cut below `top - kFrac`) | Output bits & rounding | Key difference / trap |
|---|---:|---:|---|---|
| **`sm_89` `m16n8k16.f32.{f16,bf16}`** | `2 x K=8` | `24` | `24`-bit RTZ | Unnormalized product exponent (`1.5*1.5 -> e=0`); zero products excluded from `top` |
| **`sm_89` `m16n8k8.f32.tf32`** | `2 x K=4` | `24` | `24`-bit RTZ | Low 13 input bits truncated before multiply |
| **`sm_89` `m16n8k32.f32.{e4m3,e5m2}`** | `2 x K=16` | **`13`** | **`14`-bit RTZ** | Coarse internal mantissa vs FP16/BF16 and vs `sm_121a` |
| **`sm_89` `m16n8k{16,32}.f16.{f16,fp8}`** | `2 x K/2` | `24` (`f16`) / `13` (`fp8`) | FP16 RNE per pass | No FP32 double rounding (`1 + 3*2^-11 - 2^-24 -> 0x3c01`); `Inf` persists |
| **`sm_121a` `m16n8k32.f32.e4m3` (block-scaled) & `m16n8k16.f32.f16`** | **`1 x K`** | **`25`** | **`24`-bit RTZ** | `0` diffs across `90,112` single E4M3, `223,040` chained E4M3 (`201,566` differ vs RNE), `104,448` FP16 words |
| **`sm_89` INT `.satfinite` (`m16n8k32` `s8`/`u8`, `m16n8k64` `s4`/`u4`, `sp_*`)** | **`2 x K/2`** | exact integer | Clamp `[INT32_MIN, INT32_MAX]` per pass | Clamping mid-`K` differs from clamping once after full `K` |

### Verified `sm_89` Special-Value, Overflow & `ptxas 13.5` Lowering Rules
- **Overflow asymmetry on `sm_89`:** `FLT_MAX + 65504^2` (FP16) saturates to **`0x7f7fffff`**, and `FLT_MAX + 448^2` (E4M3) / `FLT_MAX + 57344^2` (E5M2/mixed) truncates to **`0x7f7ffc00`**, whereas BF16 (`bmax*2 + bmax`) and TF32 overflow to **`+Inf` (`0x7f800000`)**.
- **Subnormals, zeros & NaNs (`sm_89`):** No FTZ on `C` or products (`BF16 2^-127 * 2^-1 -> 0x00200000`); subnormal factors keep `emin` in `top` (`FP16 2^-24 * 1 + 2^-40 -> 0x33800000`); `-0 + -0 -> +0`; `NaN`/`sNaN`/`0*Inf`/`Inf-Inf -> 0x7fffffff`.
- **Silent `ptxas 13.5` / `sm_89` traps:**
  - **Compiles cleanly, traps at runtime (`cudaErrorIllegalInstruction`, error `715`):** `mma.sp` and `mma.sp::ordered_metadata` `m16n8k32.f32.f16.f16.f32` with `psel = 0x2` or `0x3` (valid range on `sm_89` is `psel` in `0..1`).
  - **Software-lowered (NOT Tensor Core):** `m8n8k4.{f16_f32, f16_f16, bf16_f32}` emit `FMUL`/`FFMA` under `ptxas 13.5`; `m8n8k4.f64` lowers to exact FP64 `DMMA.884` (`2^-111` survives `1.0 - 1.0`).
  - **Rejected at compile time on `sm_89`:** `mma.sp m16n8k32.{e4m3,e5m2}` (`.f32`/`.f16`), `mma.sp m16n8k64.f16.e4m3.e4m3.f16`, `m16n8k8.f16.bf16.bf16.f16`, and `m16n8k16.f32.e4m3.e4m3.f32.satfinite`.
  - **Unchecked duplicate sparse metadata:** duplicate `{0,0}` 2:4 metadata runs silently on `sm_89` (`sp_f16_k32=30.0f`, `sp_e4m3_k64=15.0f`, `sp_s8_k64=30`, `sp_s4_k128=21`) instead of trapping; TF32 `mma.sp` is 1:2 sparse with canonical nibbles `0x4` / `0xE` only.

## Actionable Rule
1. **Never assert bit-exact cross-SM parity between `sm_89` and `sm_121a` (or against FP64 RNE) for chained FP8/FP16 MMA:** on `sm_89`, FP8 `QMMA` uses `14`-bit RTZ (`kFrac=13`) across `2x K=16` sub-passes, so long K-accumulations require periodic FP32 CUDA-core promotion (or per-SM bit-exact models).
2. **Account for mid-`K` saturation in `.satfinite` INT MMA:** when relying on `.satfinite` on `m16n8k32`/`m16n8k64`/`sp_*`, verify worst-case partial sums at `K/2` as well as full `K`.
3. **Fail-closed on `mma.sp` selectors, metadata, and `m8n8k4`:** restrict `psel` to `0..1` for `m16n8k32` `f16`/`bf16` and `m16n8k16` `tf32` (`psel == 0` for `k64` `s8`/`fp8` and `k128` `s4`), reject duplicate `i0 == i1` metadata before launch, and never use `m8n8k4.{f16,bf16}` expecting native `HMMA`.

## Verification & Falsifier
- Verify emitted instructions with `gpu_diag.py sass-verify --expect tensor_core` (catches `m8n8k4.{f16,bf16}` silently lowering to `FMUL`/`FFMA`) and `gpu_diag.py hygiene <src> --strict` (`MMA-01`, `MMA-02`).
- Falsifier: comparing `sm_89` chained E4M3 `QMMA` against an exact RNE oracle yields `>90%` differing FP32 words (`201,566 / 223,040` on `sm_121a`, even larger drift on `sm_89` `14`-bit RTZ); launching `mma.sp m16n8k32.f32.f16` with `psel=2` aborts on `sm_89` with `rc=715`.

## Related Recipes
- [sm89-qmma-f16-acc-2x-ceiling-and-fp32-promotion](sm89-qmma-f16-acc-2x-ceiling-and-fp32-promotion.md)
- [sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120](sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120.md)
- [sm89-sm90-sm100-sm120-cross-rung-execution-cliffs](sm89-sm90-sm100-sm120-cross-rung-execution-cliffs.md)
