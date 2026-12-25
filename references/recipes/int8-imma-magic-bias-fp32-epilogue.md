# `int8-imma-magic-bias-fp32-epilogue`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Seeding INT8 `IMMA` accumulators with `0x4B400000` (`1.5 * 2^23`) eliminates integer-to-float conversion instructions in the K-slice epilogue, converting INT32 sums directly into `float` via a single `FFMA` (`1.0 cyc/warp`) bit-identically for `dA > 0` and `/idot/ <= 2^22`.

## Mechanism & Math
For IEEE-754 binary32, `0x4B400000` represents $B = 1.5 \times 2^{23} = 12{,}582{,}912.0\text{f}$ (exponent $150$, implicit leading $1$, bit 22 set). Adding a signed `int32_t` dot product $d \in [-2^{22},\, 2^{22}-1]$ directly in integer arithmetic to `0x4B400000` produces the exact IEEE-754 bit pattern of $\text{float}(B + d)$ without carrying into the exponent field. Reinterpreting the accumulator register as `float D_f = __int_as_float(acc)` removes `I2F`/`I2FP` completely. Given a group scale $d_A$ (exact in $\le 11$ mantissa bits such as FP16, or any FP32 scale where $B \cdot d_A$ is precomputed as `ndA = -12582912.0f * dA`), computing `fmaf(D_f, dA, ndA)` evaluates $\text{RN}(d_A (B + d) - B d_A) = \text{RN}(d \cdot d_A)$ in one `FFMA` (`1.0 cyc/warp` on `fmalighter` with `.reuse` on `dA` and `ndA`), avoiding `I2FP` (`2.0 cyc` on `ALU-Heavy`) or scalar `I2F` (`8.0 cyc` on `VQ_MUFU`).

## Actionable Rule
1. In INT8 `IMMA.16832` K-block accumulation where each sub-block sum satisfies $|d| \le 2^{22}$ (`4,194,304`), pass `0x4B400000` as the initial `c` operands of the first `mma.sync` in the sub-block. Enforce the exact per-sign-mode sub-block ceiling:
   - `S8.S8` (`|w| <= 127, |a| <= 127`): **`K_sub <= 256`** (`256 * 16,129 = 4,129,024 < 2^22`).
   - `U8.S8` / `S8.U8` (`255 * 128 = 32,640`): **`K_sub <= 128`** (`128 * 32,640 = 4,177,920 < 2^22`; `K_sub = 256` hits `8.36M` and corrupts the FP32 exponent!).
   - `U8.U8` (`255 * 255 = 65,025`): **`K_sub <= 64`** (`64 * 65,025 = 4,161,600 < 2^22`; `K_sub = 128/256` corrupts the FP32 exponent!).
2. Precompute `float ndA = -12582912.0f * dA` once per K-block and fold the 4 accumulator registers with `sum[i] += fmaf(__int_as_float(acc[i]), dA, ndA)`.
3. Enforce $d_A \ge 0$ (sign belongs in the integer weights/activations or outer scale) if strict signed-zero bit-identity (`-0.0f`) is required.

## Verification & Falsifier
- **Empirical probe:** `kern_imma_magic` (`22` regs, `0 B` stack) emits `MOV R16, 0x4b400000`, `IMMA.16832.S8.S8`, `FMUL R11, R0, -12582912`, and `4x FFMA ... R0.reuse, R11.reuse` with **0 `I2F`/`I2FP` instructions**.
- **Python exactness check:** `1,245,776` `(idot, dA > 0)` pairs checked against `float(idot) * dA` with **0 ULP mismatches** (`256` diffs only at `idot=0, dA <= 0` due to `-0.0`).
- **Falsifier:** Any sub-block where $|d| > 2^{22}-1$ corrupts the IEEE-754 exponent bits (`D_f` becomes NaN/wrong power of 2).

## Pitfalls
- Never accumulate across multiple K-blocks exceeding $|d| \le 2^{22}$ before folding; fold per `32..256`-element sub-block (`<=128` for `U8.S8`/`S8.U8`, `<=64` for `U8.U8`) into FP32 `sum`.
- Never combine `0x4B400000` magic-bias seeding with `.satfinite` overflow clamping — the bit pattern sits in the FP32 mantissa (`1.26e7`), so any clamp at `INT32_MAX` breaks the exponent bijection instead of producing a valid saturated float.
- On `dA < 0` with `idot == 0`, `fmaf` returns `+0.0` instead of `-0.0`.
