# `byte-perm-16entry-register-lut-and-packed-3bit-sign-fold`

- **Op:** `gemm.quant`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Decoding 8 packed 4-bit nonlinear codebook weights (`IQ4_NL`, `FP4`, custom 16-entry `int8` LUTs) via 8 branchless `__byte_perm` (`PRMT`) instructions over 4 register words (`table16`: `0` SMEM, `0` `LDC`) runs `1.29×` faster than branchy 4-nibble `PRMT`, `1.46×` faster than SMEM `int32_t[16]` LUTs, and **`11.0×` faster than `__constant__` LUTs** (`451.6` vs `40.9 GB/s` L2-warm on `sm_89`); for 3-bit `Q3_K` weights × 6-bit signed scales, `fold3_u32` packs `-s * q in [-128..124]` into signed `int8x4` with `0` overflow at `(-32, -4)` (`0/512` errors).

## Mechanism & Math
1. **Branchless 8-nibble 16-entry `PRMT` register LUT (`table16`):**
   - Store the 16 signed `int8` codebook entries in 4 uniform/GPR words `uint32_t t[4]`.
   - Given `uint32_t q4` containing 8 packed 4-bit indices:
     ```cpp
     const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
     uint32_t l0 = __byte_perm(t[0], t[1], q4);
     uint32_t h0 = __byte_perm(t[2], t[3], q4);
     uint32_t tmp0 = __byte_perm(l0, h0, sel);
     uint32_t qhi = q4 >> 16;
     uint32_t l1 = __byte_perm(t[0], t[1], qhi);
     uint32_t h1 = __byte_perm(t[2], t[3], qhi);
     uint32_t tmp1 = __byte_perm(l1, h1, sel >> 16);
     even4 = __byte_perm(tmp0, tmp1, 0x6420u);
     odd4  = __byte_perm(tmp0, tmp1, 0x7531u);
     ```
   - Bit 3 of each nibble (`(q4 & 0x88888888u) >> 1`) shifts into bit 2 of each selector nibble (`0x3210 | 0x4444`), picking bytes `4..7` (`h0`/`h1`) when `idx >= 8` and bytes `0..3` (`l0`/`l1`) when `idx < 8` — **zero branches, zero `SEL`, zero SMEM, zero `LDC`**. Notice `__byte_perm` ignores bit 3 of `q4` (`& 0x7777`), which here is *desired* because `l0` and `h0` each index `[0..7]`!
   - By contrast, indexing a `__constant__ int8_t c_lut[16]` emits divergent `LDC c[bank][R*]` which serializes across warp lanes (`11×` slower L2-warm, **`5.7×` slower even on cold DRAM**!).
2. **Overflow-free packed 3-bit weight × 6-bit signed scale fold (`fold3_u32`):**
   - For 3-bit weights `q = r4 - 4 in [-4..3]` (`r4 in [0..7]`) and 6-bit signed sub-block scale `s in [-32..31]`, directly forming `+s * q` overflows signed `int8` (`[-128..127]`) at the corner `(s = -32, q = -4) -> +128`.
   - Forming **`-s * q in [-128..124]`** never overflows `int8`:
     ```cpp
     uint32_t a = (uint32_t)(s < 0 ? -s : s);
     uint32_t flip = (s < 0) ? 0u : 0x07070707u;
     uint32_t bias = 0x01010101u * (128u - ((s < 0) ? 4u : 3u) * a);
     uint32_t neg_sq_s8x4 = (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
     ```
   - Accumulate `neg_sq_s8x4` directly in `IMMA.16832.S8` / `dp4a` and negate the `int32` accumulator once (`-acc`) in the epilogue, eliminating per-16-element FP32 rescaling inside the K-loop.

## Actionable Rule
1. For any `<= 16`-entry nonlinear `int8` codebook (`IQ4_NL`, `FP4` E2M1, Lloyd-Max 4-bit), use the branchless 8-nibble `table16` `PRMT` sequence over 4 register words — **never** `__constant__` arrays (even 16 bytes!), and avoid branchy per-nibble ternary selectors or SMEM LUTs.
2. When folding 6-bit signed scales `s in [-32..31]` into 3-bit `q in [-4..3]` for `int8` Tensor Core `IMMA.16832`, fold `-s * q` via `fold3_u32` and negate the `int32` accumulator once after the K-loop.
3. For plain 3-bit sign extension without scale folding, `lo | (neg * 252u)` and `__vsub4(lo, neg << 2)` have identical throughput on `sm_89` (`3.54 vs 3.57 us`) — prefer whichever emits fewer `IMAD`s on your target rung (`__vsub4` on `sm_61` where `IMAD` is emulated!).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `0` parity errors across all 4 modes):**
  - L2-warm (`2 MiB`, compute/LSU-bound):
    - `table16_8prmt` (`0 SEL, 0 LDC, 0 LDS`): **`4.64 us` (`451.6 GB/s`)**.
    - `branchy_prmt` (`18 SEL`): `5.97 us` (`351.3 GB/s`, `1.29×` slower).
    - `smem_lut` (`120 LDS` unrolled): `6.79 us` (`308.7 GB/s`, `1.46×` slower).
    - `const_lut_LDC` (`24 LDC`): **`51.22 us` (`40.9 GB/s`, `11.0×` slower!)**.
  - Cold DRAM (`64 MiB`): `table16` = **`261.72 us` (`256.4 GB/s`)** vs `smem_lut` `304.20 us` (`220.6 GB/s`) vs `branchy` `308.46 us` (`217.6 GB/s`) vs `const_lut_LDC` **`1,490.34 us` (`45.0 GB/s`, `5.70×` slower even on cold DRAM!)**.
  - `fold3_u32`: exhaustive GPU verification across all `64 × 8 = 512` `(s, q)` pairs including `(-32, -4) -> -128`: **`0 / 512` errors**.
  - `Q3` sign-extend (`2 MiB` L2-warm): `lo | (neg * 252u)` = `3.54 us` vs `__vsub4(lo, neg << 2)` = `3.57 us` (`0` diffs, parity on `sm_89`).
- **Falsifier:** For codebooks with `> 16` entries (`64..256` entries such as `IQ2_*`/`IQ3_*`/`TQ1_0`), 4-word `PRMT` cannot hold the table — use a preloaded `__shared__ int32_t lut[256]` (1 KB, `LDS.32`, 1 barrier before K-loop).

## Pitfalls
- Do NOT confuse `table16`'s intentional use of `__byte_perm` bit-3 masking (selecting from `[0..7]`) with MXFP4 sign-extension (`prmt.b32` bit-3 sign-fill), which requires inline PTX `asm("prmt.b32 ...")`.
- Verify `r4` bytes are strictly in `[0..7]` before calling `fold3_u32`; any dirty upper bits in `r4` corrupt neighboring bytes during `* a`.
