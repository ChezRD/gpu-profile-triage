# `q8-to-fp16x2-byte-perm-hsub2-vs-hfma2-precision-trap`

- **Op:** `elementwise.epilogue`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Unpacking signed `int8x2 -> fp16x2` via `__byte_perm(x ^ 0x80808080u, 0x64646464u, sel)` + `__hsub2(1152.0f)` + `__hmul2(scale)` eliminates all scalar `I2F` instructions (`0` vs `40` `I2F`), runs `1.96×` faster on `sm_89` (`2,582.7` vs `1,317.3 Gelems/s`, `32` vs `38` regs), and is `0`-ULP bit-exact across all `256` `int8` values and scales (`1e-5..100.0`) — whereas naively fusing into `HFMA2(bits, scale, -1152*scale)` gives `0%` speedup and corrupts `256/256` values via FP16 overflow/cancellation.

## Mechanism & Math
IEEE-754 binary16 (`fp16`) has `10` mantissa bits, so values in `[1024, 2048)` have exact unit spacing (`ULP = 1.0`) and exponent-bias high byte `0x64` (`0x6400 == 1024.0`). Flipping the sign bit of four packed signed bytes (`u = x ^ 0x80808080u`) maps `q in [-128, 127]` to unsigned `q + 128 in [0, 255]`. Interleaving `u` with `0x64646464u` via `__byte_perm`:
```cpp
uint32_t u = w ^ 0x80808080u;
uint32_t lo_bits = __byte_perm(u, 0x64646464u, 0x5140u); // fp16x2(1152 + q0, 1152 + q1)
uint32_t hi_bits = __byte_perm(u, 0x64646464u, 0x5342u); // fp16x2(1152 + q2, 1152 + q3)
half2 v0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo_bits), __float2half2_rn(1152.0f)), scale);
```
Because `1024 + (q + 128) = 1152 + q in [1024, 1279]`, subtracting exact `1152.0` (`0x64806480`) in `HADD2` recovers exact signed `fp16x2(q0, q1)` with **zero** `VQ_MUFU` `I2F` conversions, and `ptxas` naturally fuses the trailing `__hmul2(..., scale)` with a downstream `__hadd2` accumulator into `HFMA2`.

Conversely, algebraically rewriting `__hmul2(__hsub2(bits, 1152), scale)` as `__hfma2(bits, scale, -1152 * scale)` breaks IEEE FP16 arithmetic: `-1152 * scale` overflows FP16 (`> 65504 -> Inf`) whenever `scale >= 56.9`, and for normal small scales (`1e-2..6e-5`) pre-rounding `-1152 * scale` in 10-bit FP16 mantissa causes catastrophic cancellation against `bits * scale` on every small integer `q`.

## Actionable Rule
1. Whenever a kernel must dequantize packed `int8` blocks (e.g., `Q8_0` KV or planar weights) directly into `fp16x2` fragments for `HMMA`/FP16 math, use `__byte_perm(w ^ 0x80808080u, 0x64646464u, 0x5140u / 0x5342u)` followed by `__hsub2(..., 0x64806480u)` and then `__hmul2(..., scale)`.
2. **NEVER** fuse `HSUB2(bits, 1152)` + `HMUL2(scale)` into `HFMA2(bits, scale, -1152 * scale)` — keep `HSUB2` exact first and let `HMUL2` fuse downstream into accumulation instead.
3. Prefer pure-INT `IMMA.S8`/`dp4a` over FP16 dequant whenever the consumer supports integer accumulation; apply this trick strictly at true FP16 consumer boundaries (e.g. FP16-accumulate MLA/FlashAttention tiles).

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`, `16M` `int8` elements × `32` compute reps):**
  - `std_int2half`: `0.408 ms` (`1,317.3 Gelems/s`, `38` regs, `40 I2F, 50 PRMT, 31 SHF`).
  - `prmt_sub_mul`: **`0.208 ms`** (**`2,582.7 Gelems/s`, `1.96×` faster**, `32` regs, **`0 I2F`**, `20 PRMT, 20 HADD2, 20 HFMA2`).
  - `prmt_hfma2` (ANTI): `0.210 ms` (`2,557.5 Gelems/s`, `39` regs — **0% faster**, `+7` regs!).
- **Exhaustive `256`-value bit-exactness check across scales `{100, 1, 1e-2, 1e-3, 1e-4, 6e-5, 1e-5}`:**
  - `prmt_sub_mul`: **`0 / 256` diffs (`0.00e+00` max error) at every scale**.
  - `prmt_hfma2`: **`256 / 256` diffs** at `scale=100` (`Inf`), `scale=1e-2` (`max=9.77e-4`), `scale=1e-3` (`1.22e-4`), `scale=1e-4` (`1.91e-5`), `scale=6e-5` (`9.54e-6`).
- **Falsifier:** On pure `reps=1` cold-DRAM streaming (`0.212–0.213 ms` across all three), DRAM bandwidth hides the conversion cost; speedup materializes in compute/register-bound inner loops or when eliminating `VQ_MUFU` `I2F` contention.

## Pitfalls
- Using `0x5140u` vs `0x4140u`: `0x5140` selects high byte `5` (`0x64`) and `4` (`0x64`) from `0x64646464u` (identical to `0x4140`, both yield `0x64` in bytes 1 and 3); never pass an unmasked signed selector with bit 3 set into `__byte_perm`.
- Passing `uint16_t` `0x6480` without sign-bit XOR (`w ^ 0x80808080u`) treats negative `int8` bytes as `[128..255]` (`+256` wrap error).
