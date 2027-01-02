# `int8-imma-magic-bias-fp32-epilogue`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Seeding INT8 `IMMA` accumulators with `0x4B400000` (`1.5 * 2^23`) eliminates integer-to-float conversion instructions in the K-slice epilogue; single-`FFMA` folding via `ndA = -12582912.0f * dA` is bit-exact strictly when `3 * m < 2^24` (guaranteed for `<= 22` significand bits: `FP16`/`UE8M7`/`E8M0`, NOT arbitrary 24-bit `float32`). For arbitrary `float32` scales, use `4B40_fadd` (`fmaf(D_f - 12582912.0f, dA, sum)`, `0.7455 ms` fastest accumulating on `sm_89`), `0x4B000000u` (`u >= 0`, `K_sub <= 128`, `0` errs), or `I2FP` (`static_cast<float>(d)`).

## Mechanism & Math
For IEEE-754 binary32, `0x4B400000` represents $B = 1.5 \times 2^{23} = 12{,}582{,}912.0\text{f} = 3 \times 2^{22}$ (exponent $150$, implicit leading $1$, bit 22 set). Adding a signed `int32_t` dot product $d \in [-2^{22},\, 2^{22}-1]$ directly in integer arithmetic to `0x4B400000` produces the exact IEEE-754 bit pattern of $\text{float}(B + d)$ without carrying into the exponent field. Reinterpreting the accumulator register as `float D_f = __int_as_float(acc)` removes `I2F`/`I2FP` completely. Given a group scale $d_A$ with significand $m$ satisfying $3 \cdot m < 2^{24}$ (guaranteed for all `<= 22`-bit significands including `FP16`/`UE8M7`/`E8M0` — NOT arbitrary 23-bit-high or 24-bit `float32`, because `rn(-B * dA)` truncates the bottom bits and adds up to `0.5 * |dA|` error on BOTH CPU `libm.fmaf` and all GPUs, unrelated to Ada's 13-bit FP8/BF16 Tensor Core accumulator!), computing `fmaf(D_f, dA, -12582912.0f * dA)` evaluates $\text{RN}(d_A (B + d) - B d_A) = \text{RN}(d \cdot d_A)$ in one `FFMA` (`1.0 cyc/warp` on `fmalighter` with `.reuse` on `dA` and `ndA`).

### Working Alternatives for Arbitrary 24-bit `float32` `dA` (Verified on `sm_89 @ 2535 MHz`)

| Variant | Formula | Signed / Range | `sm_89` Error (`fp32_24b`) | `sm_89` 4-acc Accum (`20` runs) | When to Use |
|---|---|---|---|---:|---|
| **`4B40_fadd`** | `fmaf(__int_as_float(0x4B400000 + d) - 12582912.0f, dA, sum)` | signed, `abs(d) <= 2^22` | **`0/66` (`0` abs)** | **`0.7455 ms`** (`best 0.7411`) | Default for accumulating K-group loops with arbitrary FP32 `dA` (`0 FMUL`, `0 I2FP`). |
| **`4B00_u_nda`** | `fmaf(__uint_as_float(0x4B000000u + u), dA, -8388608.0f * dA)` | unsigned `u in [0, 2^23-1]` | **`0/42` (`0` abs)** | `0.7700 ms` (`best 0.7660`) | Non-negative dots (`U8.U8` `K_sub <= 128`, `2x` wider than `0x4B400000`); `-2^23 * dA` is exact for ALL 24-bit FP32 `dA` (`1 FFMA`, `0 FADD` when non-accumulating). |
| **`i2fp`** | `fmaf(static_cast<float>(d), dA, sum)` | full `int32` | **`0/66` (`0` abs)** | `0.8049 ms` (`best 0.8008`) | Full range or FP32-pipe-saturated kernels (`1.3789` vs `1.3881 ms` inside full GEMM on `sm_89`, `0 B` spill). |
| **`4B40_nda`** | `sum += fmaf(__int_as_float(0x4B400000 + d), dA, -12582912.0f * dA)` | signed, `3*m < 2^24` only | **`55/66` FAIL** (`abs=1.0`, `rel=1e30`) | `0.7690 ms` | ONLY non-accumulating single-group `FP16`/`UE8M7`/`E8M0` scales. |
| **`4B40_nda_err`** | `s_err += fmaf(-B, dA, -ndA)` + `4B40_nda` | signed, `abs(d) <= 2^22` | `2/66` (`rel=7.6e-8`) | `0.8940 ms` (**`+19.9%`**) | Rejected: slower than `4B40_fadd` and `i2fp`. |

## Actionable Rule
1. In INT8 `IMMA.16832` K-block accumulation where each sub-block sum satisfies $|d| \le 2^{22}$ (`4,194,304`), pass `0x4B400000` as the initial `c` operands of the first `mma.sync` in the sub-block. Enforce the exact per-sign-mode sub-block ceiling:
   - `S8.S8` (`|w| <= 127, |a| <= 127`): **`K_sub <= 256`** (`256 * 16,129 = 4,129,024 < 2^22`).
   - `U8.S8` / `S8.U8` (`255 * 128 = 32,640`): **`K_sub <= 128`** (`128 * 32,640 = 4,177,920 < 2^22`; `K_sub = 256` hits `8.36M` and corrupts the FP32 exponent!).
   - `U8.U8` (`255 * 255 = 65,025`): **`K_sub <= 64`** (`64 * 65,025 = 4,161,600 < 2^22`; `K_sub = 128/256` corrupts the FP32 exponent!).
2. **Only when `dA` satisfies `3 * m < 2^24`** (always true for `<= 22`-bit significands such as `FP16`/`UE8M7`/`E8M0`, never arbitrary 23b-high/24b `float32`), precompute `float ndA = -12582912.0f * dA` once per K-block and fold non-accumulating outputs via `fmaf(__int_as_float(acc[i]), dA, ndA)`. For arbitrary `float32` scales, choose from the verified table above: `4B40_fadd` (`fmaf(D_f - 12582912.0f, dA, sum)`), `4B00_u_nda` (`0x4B000000u` + `-8388608.0f * dA` for non-negative `u in [0, 2^23-1]`, doubling `U8.U8` `K_sub` to `128`), or `static_cast<float>(acc[i])` (`I2FP`).
3. Enforce $d_A \ge 0$ (sign belongs in the integer weights/activations or outer scale) if strict signed-zero bit-identity (`-0.0f`) is required.

## Verification & Falsifier
- **Empirical probe:** `kern_imma_magic` (`22` regs, `0 B` stack) emits `MOV R16, 0x4b400000`, `IMMA.16832.S8.S8`, `FMUL R11, R0, -12582912`, and `4x FFMA ... R0.reuse, R11.reuse` with **0 `I2F`/`I2FP` instructions**.
- **Python exactness check:** `1,245,776` `(idot, dA > 0)` pairs checked against `float(idot) * dA` with **0 ULP mismatches** (`256` diffs only at `idot=0, dA <= 0` due to `-0.0`).
- **Falsifier:** Any sub-block where $|d| > 2^{22}-1$ corrupts the IEEE-754 exponent bits (`D_f` becomes NaN/wrong power of 2).

## Pitfalls
- Never accumulate across multiple K-blocks exceeding $|d| \le 2^{22}$ before folding; fold per `32..256`-element sub-block (`<=128` for `U8.S8`/`S8.U8`, `<=64` for `U8.U8`) into FP32 `sum`.
- **Never fold `ndA = -12582912.0f * dA` when `3 * m >= 2^24` (arbitrary 23b-high / 24b FP32 `dA`):** this is pure IEEE-754 binary32 rounding (NOT Ada's 13-bit FP8/BF16 Tensor Core accumulator), reproducing identically on x86-64 `libm.fmaf` (`da=0.123456702f -> 0.185956702f`, `rel=0.50625`) and `sm_89` silicon (`sig_23b_hi`: `22/22` fail `abs=0.03125`; `fp32_24b`: `55/66` fail `abs=1.0`, `rel=1e+30` at `d=0`; `sig_22b`: `0/33`, `sig_23b_lo`: `0/22`, `fp16_11b`: `0/33`). On `sm_89`, `4B40_fadd` (`0.7455 ms`), `4B00_u_nda` (`0.7700 ms`, `u >= 0`), and `i2fp` (`0.8049 ms` microbench / `1.3789 vs 1.3881 ms` in full GEMM) are all `0`-error; `4B40_nda_err` (`0.8940 ms`) is rejected as `+19.9%` slower.
- Never combine `0x4B400000` magic-bias seeding with `.satfinite` overflow clamping — the bit pattern sits in the FP32 mantissa (`1.26e7`), so any clamp at `INT32_MAX` breaks the exponent bijection instead of producing a valid saturated float.
- On `dA < 0` with `idot == 0`, `fmaf` returns `+0.0` instead of `-0.0`.
- **Prescaled `/1024` (`0x46400000u - 12288.0f`, `ULP = 2^-10`) & zero-XOR `prmt.b32 0x8880 + 0x4B400000u` (`sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `0x46400000u + (uint32_t)d - 12288.0f` eliminates `I2F` (`1 -> 0` in SASS) and matches `float(d) / 1024.0f` with **`0` errors across `8,388,608` `int32`s** (`0.3092` vs `0.3052 ms`, `0.987×` isolated parity — value is offloading `VQ_MUFU`/`I2FP` contention and pairing with `×16` `s4 -> s8` shifts).
  - Sign-replicated `prmt.b32 0x8880 + 0x1111*byte` added to `0x4B400000u` achieves `0` errors on FP16 scales (`<= 11` mantissa bits) **but fails `256 / 256` on arbitrary 24-bit FP32 scales** (rounding `-12582912.0f * d`), and loses in speed to `xor_4B00` on `sm_89` (`prmt_8880_4B40 = 0.3070 ms`, `1.328×` vs **`xor_4B00 = 0.2427 ms`, `1.679×`** vs `i2f = 0.4076 ms`).
