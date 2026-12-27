# `onebit-sign-imma-swar-spread-and-q3-mul63-signext`

- **Op:** `gemm.lm_head`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Two carry-free SWAR integer expanders verified with **`0` bit errors** across all exhaustive input domains: (1) 3-op 1-bit -> `int8x4` `{+1, -1}` expander `s = ((~v & 15u) * 0x00204081u) & 0x01010101u; (s * 0xFEu) | 0x01010101u` enables full-precision `int8` activation `IMMA.16832.S8` coarse `lm_head` screening at **1-bit weight bandwidth** (`4×` smaller than Q4, `16×` smaller than FP16) paired with a 4096-bin parallel scan + in-place SMEM union exact Top-M; (2) 1-op `* 63u` SWAR 3-bit signed `int8x4` sign-extension `(l32 & 0x03030303u) | ((h32 & 0x04040404u) * 63u)` + negative-scale tail flip cuts skewed 3-bit MSE **`1.72×`** (`1.52e-2 -> 8.86e-3`) with **`0` zero-points and `0` `gsum` loads**!

## Mechanism & Math
1. **3-Op SWAR 1-bit -> `int8x4` `{+1, -1}` (`spread1_pm1`) for 1-bit weight × `int8` activation `IMMA.S8`:**
   - Rather than quantizing activations down to 1 bit (heavy recall loss) or paying 4-bit `lm_head` DRAM bandwidth, screen `150K–250K` vocabularies using 1-bit weight signs expanded directly into `IMMA.16832.S8` A-operand registers against full `int8` activations:
     ```cpp
     uint32_t s = ((~v & 15u) * 0x00204081u) & 0x01010101u;
     uint32_t a = (s * 0xFEu) | 0x01010101u; // bit=1 -> 0x01 (+1), bit=0 -> 0xFF (-1)
     ```
   - `0x00204081` scatters bits `0..3` into byte LSBs `0, 8, 16, 24` with zero cross-byte carries; `s * 0xFE | 0x01` turns `0 -> 0x01 (+1)` and `1 -> 0xFF (-1)` in 3 integer ops (`0` LUTs, `0` branches).
   - Pair with a **1-kernel exact 4096-bin + SMEM union Top-M**: Pass 1 builds a `4096`-bin (`(u16 ^ 0x8000) >> 4`, `16 KiB` SMEM — `4×` less atomic contention than 1024-bin) histogram + parallel warp-shuffle descending prefix scan to find threshold bin `tb`; Pass 2 emits all `b > tb` and **aliases the exact same `16 KiB` SMEM union** as `eq_pack[4096] = (tok_id << 4) | (u & 15)` + `sub_hist[16]` to resolve the boundary bin to 1-unit exactness with `0 B` global scratch.
2. **1-Op `* 63u` SWAR 3-bit signed `int8x4` sign-extension + negative-scale tail flip (`Q3_G64`):**
   - Two's-complement 3-bit codes `{-4, -3, -2, -1, 0, +1, +2, +3}` have an asymmetric extra magnitude at `-4`.
   - During offline quantization per 64-weight group, pick `sgn = (|wmax| > |wmin|) ? -1.0f : +1.0f`: a negative `fp16` scale maps the extra `-4` level onto the larger positive tail at **0 extra bits**, eliminating asymmetric zero-points and **all `gsum` activation-sum DRAM loads** in the GEMM K-loop!
   - Pack 2 low bits per byte into `l32` (`0x03030303u`) and bit 2 into `h32` (`0x04040404u`). Because `0x04 * 63 = 0xFC = 252 <= 255` has **zero cross-byte carry**, one unsigned multiply sign-extends all 4 lanes simultaneously into exact `int8x4 ∈ [-4, +3]`:
     ```cpp
     uint32_t av = (l32 & 0x03030303u) | ((h32 & 0x04040404u) * 63u); // 1 IMAD + 1 LOP3!
     ```

## Actionable Rule
- For coarse full-vocabulary `lm_head` screening (`V >= 100K`, `M = 1..64`), expand 1-bit weight signs via `spread1_pm1` into `IMMA.16832.S8` against `int8` activations + 4096-bin SMEM-union Top-M + high-precision refine on Top-512 candidates.
- For 3-bit symmetric/signed weights, replace unsigned `[0..7]` + `gsum` `-4*s` bias subtraction with two's-complement `[-4..+3]` + negative-scale tail flip + `(l32 & 0x03030303u) | ((h32 & 0x04040404u) * 63u)`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89`, `nvcc 13.5`):**
  - Exhaustive check of `spread1_pm1(v)` across all `16` 4-bit inputs: **`0` bit errors** (`1 -> +1`, `0 -> -1`).
  - Exhaustive check of `q3_signext_mul63(l32, h32)` across all `8^4 = 4,096` 4-weight combinations: **`0` bit errors** (`[-4..+3]`).
  - Skewed 64-weight group (`w ∈ [-1.0, +1.3]`, `wmax = 1.3 * |wmin|`): positive-scale `mse = 1.5189e-2` vs negative-scale tail flip `mse = 8.8550e-3` (**`1.72×` lower MSE**, `0` extra bits, `0` `gsum`).
- **Falsifier:** For strictly symmetric weights (`wmax == |wmin|`), negative-scale tail flip gives `1.0×` (equal) MSE, though `* 63u` still eliminates `gsum` loads and `-4 * s` epilogue subtraction; for `lm_head` coarse screening, 1-bit sign weights are approximate and MUST be followed by exact Top-M refine (`M >= 256..512`) on the real quantized weights.

## Pitfalls
- In `q3_signext_mul63`, ALWAYS mask `h32 & 0x04040404u` before multiplying by `63u` — any stray bit in positions `3..7` of a byte will multiply by `63` and overflow into the neighboring byte!
- In `spread1_pm1`, never omit `~v & 15u` before multiplying by `0x00204081u` if upper bits of `v` can be nonzero.
