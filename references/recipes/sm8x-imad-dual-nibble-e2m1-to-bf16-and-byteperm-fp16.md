# `sm8x-imad-dual-nibble-e2m1-to-bf16-and-byteperm-fp16`

- **Op:** `gemm.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** On `sm_80..sm_89`, unpacking dual `E2M1` nibbles directly into subnormal-scaled `bf16x2` (`e2m1 * 2^-126`) via single-`IMAD` `((w & SM) * k) & 0x81C081C0u` + wide `E8M0` `(q << 7) & 0x7F807F80u` + `fma.rn.bf16x2(..., 0x80008000u)` runs **`2.28×` faster** (`286.9` vs `654.7 us`, `18` vs `26` regs, `0` bit errors) than 2-stage `__byte_perm` FP16 decode; when targeting `FP16` Tensor Cores, zero-LUT 2-stage `__byte_perm` with halved-weight table (`0x3A383400u / 0x42403E3Cu`) caps 32-K inner products at `43,008 < 65,504` (`0` overflow) and unlocks full-rate `HMMA.F16`-acc (**`1.67×` faster** than `HMMA.F32`).

## Mechanism & Math
1. **Single-`IMAD` dual-nibble `E2M1 -> bf16x2` (`sm_80..sm_89`):**
   - For nibbles `(A, A+4)` in `uint32_t w` (`A ∈ {0, 1, 2, 3}`), set `SM = 0x000F000Fu << (4 * A)` and `k = 0x1040u >> (4 * A)` (`2^6 + 2^12` at `A = 0`).
   - `((w & SM) * k) & 0x81C081C0u` places the 3 magnitude bits into bits `[8:6]` and the sign bit into bit `15` of *both* BF16 halves in `1 AND + 1 IMAD + 1 AND`. Every code `0..7` maps **bit-exactly** to `e2m1 * 2^-126` (`m=1 -> 0x0040 = 0.5 * 2^-126`, `m=2 -> 0x0080 = 1.0 * 2^-126`, ..., `m=7 -> 0x01C0 = 6.0 * 2^-126`).
2. **Wide 254-binade `E8M0 -> bf16x2` + `sm_80..89` `bf16x2` multiply:**
   - Packed `E8M0` scale bytes convert to exact `bf16x2` powers of two (`2^(u - 127)`) across all 254 binades at **0 extra instructions** via `(q << 7) & 0x7F807F80u` (even bytes) and `(q >> 1) & 0x7F807F80u` (odd bytes).
   - Because `sm_80..89` lack native `mul.bf16x2`, emit `fma.rn.bf16x2 d, a, b, neg0` with register `neg0 = 0x80008000u` (`-0.0`, preserving IEEE signed-zero semantics; note PTX requires a register operand, not an immediate). Folding `+126` into the `E8M0` bias cancels `2^-126` at zero runtime cost.
3. **Zero-LUT 2-stage `__byte_perm` `E2M1 -> fp16x2` + halved-weight `HMMA.F16`-acc (`MXFP4`):**
   - All 8 non-negative E2M1 FP16 encodings (`0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600`) have a **zero low byte**. One `__byte_perm(0x3e3c3800u, 0x46444240u, w & 0x7777u)` extracts 4 high bytes in 1 `PRMT` (`0` SMEM, `0` `__constant__` `LDC`), followed by `0x1404u` / `0x3424u` zero-interleave and sign OR.
   - Shifting the table down 1 exponent (`0x3A383400u`, `0x42403E3Cu`, exact `w / 2`) bounds any 32-element `MXFP4 × E4M3` dot product to `32 * 448 * 3.0 = 43,008 < 65,504`, enabling full-rate `sm_89` `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (folding `2.0f` into the per-32 `UE8M0` scale before FP32 accumulation) plus whole-line `cp.async.cg.shared.global.L2::128B` hints.

## Actionable Rule
- For `BF16` MMA (`mma.m16n8k16.f32.bf16`) on `sm_80..89`, decode `E2M1` pairs with single-`IMAD` `((w & SM) * k) & 0x81C081C0u`, decode `E8M0` via `(q << 7) & 0x7F807F80u`, and scale via `fma.rn.bf16x2(..., 0x80008000u)`.
- For `FP16` MMA (`MXFP4 × E4M3` per-32-K), decode `E2M1` via zero-LUT 2-stage `__byte_perm` with halved constants (`0x3A383400u / 0x42403E3Cu`) into `HMMA.F16`-acc, resetting and folding `× 2.0` into FP32 every 32 K-elements.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Exhaustive accuracy: **`0`** bit errors across all `16 × 16 = 256` `(E2M1, E2M1)` `IMAD` BF16 pairs (scaled by `E8M0 = 253`) AND **`0`** bit errors across all `65,536` 4-nibble `__byte_perm` FP16 words.
  - Decode throughput (`8M × 16` iterations): `imad_bf16 = 286.9 us` (`18` regs) vs `byteperm_fp16 = 654.7 us` (`26` regs) -> **`2.28×` faster**.
  - Tensor Core loop (`512` MMA steps, per-32-K FP32 fold, `136 × 256` grid): `hmma_f32 = 54.3 us` vs `halved_hmma_f16 = 32.5 us` (**`1.67×` faster**), worst-case 32-K `(E2M1=6/2=3.0, act=448.0)` sum = **`43,008.0`** (`0` Inf).
- **Falsifier:** On `sm_100a`/`sm_120a`, hardware native `OMMA.SF` / `UTCOMMA` (`m16n8k64.e2m1.ue8m0`) eliminates software dequant entirely; on `HMMA.F16`-acc, never exceed `K = 32` before folding to FP32 or `|max| = 43,008 * 2 = 86,016 > 65,504` overflows to `Inf`.

## Pitfalls
- PTX `fma.rn.bf16x2` rejects raw hex immediates as the 3rd operand — pass `uint32_t neg0 = 0x80008000u` via `"r"(neg0)`.
- For `E8M0` bias folding (`+126`), handle extreme combined exponents `ea + eb + 126 > 254` via two-step clamping (`e1` exact + `e2` residual) so scales never wrap modulo 256.
