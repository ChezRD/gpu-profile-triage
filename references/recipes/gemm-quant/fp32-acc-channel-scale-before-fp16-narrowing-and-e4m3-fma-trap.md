# `fp32-acc-channel-scale-before-fp16-narrowing-and-e4m3-fma-trap`

- **Op:** `gemm.quant`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Three silent quantized-GEMM corruption traps verified on `sm_89`: (1) narrowing an unscaled FP32 accumulator to FP16 *before* multiplying per-channel weight scale turns valid outputs (`dot = 100,000, scale = 1e-3 -> 100.0`) into **`100% Inf`**; (2) rebiasing `E8M0 -> E5M0` via `(code - 112).clamp(0, 30)` silently flushes every block scale `< 2^-14` (`6 / 11` codes in `[2^-20, 2^-10]`) to **exact zero** unless an exponent shift is extracted; (3) offloading `E4M3 -> FP16x2` scale decode onto FMA via `mul.rn.f16x2(b * 0x00800080, 0x5C005C00)` **silently corrupts `127 / 128` negative E4M3 values + `1 / 2` NaNs**!

## Mechanism & Math
1. **Trap 1 — Post-narrowing channel scale overflow:**
   - Large-`K` quantized GEMMs (`K >= 4096`) accumulate unscaled integer/FP8 dot products in FP32 (`|acc| ~ 10^5 > 65,504`) while `acc * channel_scale` is `O(1..100)`.
   - Writing `__hmul(__float2half(acc), __float2half(scale))` overflows `__float2half(acc)` to `±Inf` *before* scaling (`Inf * 1e-3 = Inf`). Always apply `channel_scale * 2^kExpOffset` in FP32 **before** narrowing (`__float2half(acc * scale)`), eliminating `Inf` corruption and removing any redundant packed-FP16 exponent-rescaling pass.
2. **Trap 2 — `E8M0 -> E5M0` underflow zero-flush:**
   - Direct exponent rebias `(code - 112).clamp(0, 30) << 3` maps all `E8M0` codes `<= 112` (`scale <= 2^-15`) to `0`, silently zeroing entire weight/activation blocks!
   - Compute a per-tensor/row shift `shift = (max_exp > 15) ? (max_exp - 15) : min(max(min_exp + 14, max_exp - 15), 0)`, subtract `shift` from every `E8M0` code before rebiasing, and fold `2^shift` into the epilogue FP32 global scale (0-ULP exact recovery across `[2^-20, 2^-10]`).
3. **Trap 3 — FMA-pipe `E4M3 -> FP16x2` sign/NaN corruption vs non-FTZ software normal FP16:**
   - Multiplying byte `b` by `0x00800080u` shifts bit 7 (the E4M3 sign bit) into bit 14 of FP16 — **not bit 15** — and overflows the carry into the upper halfword! Consequently `mul.rn.f16x2(b * 0x00800080u, 0x5C005C00u)` corrupts **every nonzero negative E4M3 value (`127 / 128`)** and turns `0x7F`/`0xFF` NaNs into finite garbage (`1 / 2` corrupted).
   - Safe replacements:
     - When native FP8 hardware is present (`sm_89+`): use `cvt.rn.f16x2.e4m3x2` on `(b & 0xFF) * 0x101u`.
     - On `sm_80..86` (no native `F2FP.F8`) or when feeding `HMMA` without FP16 subnormal hazard (compiled **without** `-ftz=true`): place two E4M3 bytes at bits `[7:0]` and `[23:16]` of `a`, compute `raw = ((a << 7) & 0x3F803F80u) | ((a << 8) & 0x80008000u)` (`x * 2^-8`), multiply by `half2(16.0f, 16.0f)` -> **`x * 2^-4 ∈ [2^-13, 28.0]` (100% normal FP16, `0` subnormals)**, patch `(b & 0x7Fu) == 0x7Fu -> 0x7E00`, and fold `2^8` into the post-MMA FP32 weight!

## Actionable Rule
- Always multiply per-channel scales (and folded exponent offsets) in FP32 *prior* to `f32 -> f16` narrowing in GEMM epilogues.
- Always extract a dynamic exponent `shift` before packing `E8M0` scales into narrower `E5M0` FP16 exponent slots, folding `2^shift` into the epilogue scale.
- Never use `b * 0x00800080u * 0x5C005C00u` on signed E4M3 bytes or inputs that may contain NaNs; use native `cvt.rn.f16x2.e4m3x2` (`sm_89+`) or masked shift `((a << 7) & 0x3F803F80u) | ((a << 8) & 0x80008000u)` `* 16.0f` + NaN patch (`sm_80+`).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Pre- vs post-narrowing (`acc = 100,000.0f`, `scale = 1e-3f`): `float2half(acc) * half(scale)` -> **`Inf` (`1/1`)**; `float2half(acc * scale)` -> **`100.0f` (`0` Inf)**.
  - `E8M0 -> E5M0` sweep (`codes 107..117` = `[2^-20, 2^-10]`): naive clamp flushed **`6 / 11` codes to `0.0`**; `shift = -6` extraction produced **`0` ULP errors** across all 11 codes.
  - All `256` E4M3 bytes vs native `cvt.rn.f16x2.e4m3x2`: FMA trick corrupted **`127 / 128` negative bytes** and **`1 / 2` NaNs**; masked-shift `* 16.0f` + NaN patch produced **`0` errors and `0` FP16 subnormals** across all 256 bytes!
- **Falsifier:** On strictly non-negative, finite `UE4M3` (`b ∈ [0..126]`) scales with guaranteed zero NaN, `b * 0x00800080u * 0x5C005C00u` avoids bit-7 sign leak, but fails immediately on `b = 127` (`NaN`) or any negative byte (`b >= 128`).

## Pitfalls
- Compiling the software `E4M3 -> normal FP16 * 2^-4` path with `--use_fast_math` or `-ftz=true` flushes intermediate `raw = x * 2^-8` subnormals (`< 2^-14`) to zero before the `* 16.0f` multiply! Keep non-FTZ rounding (`use_fast_math = false`) on that conversion.
