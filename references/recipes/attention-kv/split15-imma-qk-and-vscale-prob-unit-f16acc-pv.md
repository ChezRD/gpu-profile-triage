# `split15-imma-qk-and-vscale-prob-unit-f16acc-pv`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** For INT8 KV flash-attention prefill on `sm_89`, pairing **15-bit split-`int8` `IMMA.16832.S8` QK** (`kTop = 16,256`, NaN-safe unsigned bit-max) with **dynamic stage-V-scale `prob_unit = 2^(e - 17)` full-rate `HMMA.F16`-acc PV** bounds worst-case 64-key sums to `65,024 < 65,504` (`0` Inf at `V_scale = 512.0`, `0` subnormal collapse at `V_scale = 1e-4`), while **subtract-before-scale `ex2((score - top) * scale)`** eliminates **`5,000 / 10,000` (`50%`) `prob > 1.0`** FP32 rounding spikes that overflow tight FP16 `P@V` accumulators!

## Mechanism & Math
1. **15-bit split-`int8` QK on full-rate `IMMA.16832.S8`:**
   - Quantize each query row under one per-row scale (`kTop = 127 * 128 = 16,256`, computing row amax via unsigned bit-max `__float_as_uint(v) & 0x7fffffffu` so `NaN` is never silently dropped by `fmaxf`).
   - Split into two signed `int8` halves `nh = (n + 64) >> 7`, `nl = n - (nh << 7)`, execute `2× IMMA.16832.S8` against INT8 KV codes, and fold `fmaf((float)(h * 128 + l), ks[g], score)`.
2. **Dynamic stage-V-scale `prob_unit = 2^(e - 17)` for full-rate `HMMA.F16`-acc PV:**
   - Naive `* 127` INT8 softmax underflows small weights while fixed FP16 `P@V` overflows when `V_scale` is large.
   - Over each 64-key stage, compute `e = max(2, max_finite_fp16_exp(v_scales))`, synthesize `unit = 2^(e - 17)` (`unit_bits = (e + 110) << 23`) and `per_unit = 1 / unit` in 1 integer sub (`0x7F000000u - unit_bits`).
   - Feeding `prob * per_unit` into full-rate `sm_89` `mma.m16n8k16.f16.f16.f16.f16` (`2×` `HMMA.F32` throughput) statically proves `max|stage_sum| <= 2^(e - 14) * 127 * 64 * 2^(17 - e) = 65,024 < 65,504` across **every** finite FP16 `V_scale` — zero overflow on huge scales, zero subnormal collapse on tiny scales — rescaling once per stage by `unit` into FP32 `acc`.
3. **Subtract-before-scale softmax guard (`ex2((score - top) * scale)`):**
   - Computing `ex2(fmaf(score, scale, -(top * scale)))` suffers FP32 rounding drift when `score == top` is large (`~1e5..1e6`), producing `diff > 0` (`prob > 1.0`) on **`50%` (`5,000 / 10,000`)** of equal-max scores and pushing `65,024 * prob` past `65,504` (`Inf`)!
   - Computing **`ex2((score - top) * scale)`** guarantees `score - top <= 0.0f` before scaling (`0 / 10,000` `prob > 1.0` spikes).
4. **Warp empty-stage skip for sparse/paged attention:** Chain union-block list -> page table -> pool rows -> K/V `cp.async`, skipping all QK/PV MMAs whenever `__any_sync(0xffffffffu, membership & (0x01010101u << warp)) == 0`.

## Actionable Rule
- On `sm_89` INT8 flash-attention prefill, use 15-bit split-`int8` `IMMA.16832.S8` for QK, dynamic `prob_unit = 2^(e - 17)` full-rate `HMMA.F16`-acc for 64-key PV stages, and **strictly `ex2((score - top) * scale)`** (never `score * scale - top * scale`).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Subtract-before-scale across `10,000` large equal scores (`~1e5`): `fmaf(s, scale, -(t * scale))` -> **`5,000 / 10,000` `exp2 > 1.0`**; `exp2f((s - t) * scale)` -> **`0 / 10,000`**.
  - Dynamic `prob_unit = 2^(e - 17)` worst-case 64-key stage: `V_scale = 512.0` -> **`4,161,536.0`** (exact ref `4,161,536`, `0` Inf); `V_scale = 1e-4` -> **`0.81299`** (ref `0.81280`, `0` subnormal collapse).
- **Falsifier:** On `sm_80`/`sm_90a` where `HMMA.F32` runs at `1×` (or `0.5×` with ample FP32 headroom), or on stage widths `> 64` keys (where `128 * 127 * 8 > 65,504`), adjust the exponent offset (`e - 18`) or keep `.f32` acc.

## Pitfalls
- Never allow `-fmad=true` reassociation to distribute `* scale` back over `(score - top)` — write explicit `__fmul_rn(score - top, scale)` if compiling with aggressive fast-math flags.
- Always clamp `e = max(2, max_finite_fp16_exp)` so zero/subnormal `V` blocks (`e == 0`) do not produce an infinite `per_unit`.
