# `swar-s4x16-signmag4-and-txq-ih4-u8s8-unpack`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Three register-only sub-5-bit SWAR unpackers verified on `sm_89 @ 2535 MHz`: upper-nibble `s4 -> s8` exact `×16` shift-permute (`5 ops / 8w`, **`1.814×`**, `0` errs, `REG:12`), carry-free `g=16` sign-magnitude `uint8` group-scale absorption (`0` errs across `256 × 19 × 2` incl. `-0`), and `IMAD`-based Irwin-Hall-4 (`h - 15u * ((h >> 4) & 0x0F0F0F0Fu)`) routed to `u8.s8` (**`1.139×`**, `0 / 65,536` errs vs `0.984×` `s8.s8`).

## Mechanism & Math
1. **Upper-nibble `s4 -> s8` exact `×16` SWAR (`5` ops / `8` weights, `0` sign-extension):**
   - Shifting signed two's-complement `s4 ∈ [-8, +7]` directly into bits `[7:4]` of each `int8` byte produces exact `16 * w ∈ [-128, +112]` with zero overflow even at `-8 -> -128`:
     ```cpp
     uint32_t odd  = w & 0xF0F0F0F0u;
     uint32_t even = (w << 4) & 0xF0F0F0F0u;
     uint32_t lo   = __byte_perm(even, odd, 0x5140u);
     uint32_t hi   = __byte_perm(even, odd, 0x7362u);
     ```
   - Pair with epilogue power-of-2 prescaling (`16 / 1024 = 1/64`, e.g., magic bias `0x46400000u - 12288.0f` for `|d| <= 2^22`) to cancel the `×16` factor outside the K-loop.
2. **Branchless `g=16` 4-bit sign-magnitude × `uint8` scale absorption (`unpack_signmag_4`):**
   - Given 8 interleaved sign-magnitude nibbles (`b3` = sign, `b2:0` = mag `0..7`) and a `uint8` group scale `s ∈ [0, 18]` (`7 * 18 = 126 <= 127`), two 2-lane 16-bit multiplies scale 4 magnitudes simultaneously, and carry-free two's-complement negation traps bit-7 carries inside every byte lane:
     ```cpp
     uint32_t nib  = (upper ? (p >> 4) : p) & 0x0F0F0F0Fu;
     uint32_t lo   = ((nib & 0x00070007u) * s) & 0x00FF00FFu;
     uint32_t hi   = (((nib >> 8) & 0x00070007u) * s) & 0x00FF00FFu;
     uint32_t mag  = lo | (hi << 8);
     uint32_t sbit = (nib >> 3) & 0x01010101u;
     uint32_t inv  = mag ^ (sbit * 0xFFu);
     return ((inv & 0x7F7F7F7Fu) + sbit) ^ (inv & 0x80808080u);
     ```
   - Negative zero (`0x88`, `inv = 0xFF`) cleanly resolves to `(0x7F + 1) ^ 0x80 = 0x00`, keeping `IMMA.16832.S8` purely `int32` across the whole `K` dimension.
3. **`IMAD` nibble-sum Irwin-Hall-4 (`TXQ v1 IH4`) routed to `u8.s8`:**
   - Using the identity `16*hi + lo - 15*hi = lo + hi` computes per-byte nibble sums in `[0..30]` without cross-byte borrow (`15 * 15 = 225 <= 255`):
     ```cpp
     uint32_t a0 = h0 - 15u * ((h0 >> 4) & 0x0F0F0F0Fu);
     uint32_t a1 = h1 - 15u * ((h1 >> 4) & 0x0F0F0F0Fu);
     uint32_t u4 = __byte_perm(a0, a1, 0x5410u) + __byte_perm(a0, a1, 0x7632u); // [0..60]
     ```
   - Keeping `u4` unsigned for `dp4a.u32.s32` / `mma.u8.s8` and subtracting `30 * sum_a` once in the epilogue removes `+2` centering ops (`IADD3 + LOP3`) per word vs `(u4 + 0x62626262u) ^ 0x80808080u` for `s8.s8`.

## Actionable Rule
1. When feeding two's-complement `s4` weights into `IMMA.16832.S8` / `dp4a`, shift low nibbles up by 4 bits (`×16`) instead of sign-extending, and absorb `1/16` into the epilogue scale.
2. When a `W4A8` format uses `g=16` sign-magnitude codes with `s ∈ [0, 18]`, absorb `s` directly into `s8` registers so the K-loop stays integer-only.
3. Route zero-LUT nibble-sum codebooks (`[0..60]`) directly into `u8.s8` with deferred `-30 * sum_a` epilogue subtraction; avoid `(u4 + 0x62626262u) ^ 0x80808080u` centering for `s8.s8`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `s4 -> s8 ×16`: **`0` errors**, `std = 0.6963 ms` -> **`x16 = 0.3838 ms` (`1.814×`)**, both `REG:12 STACK:0`.
  - `unpack_signmag_4`: **`0` errors** over all `256 × 19 × 2` `(byte, scale ∈ [0..18], upper)` combinations including `-0` (`0x88`). *(Caveat: full `IMMA` K-loop throughput vs per-`g=16` FP32 fold was not isolated.)*
  - `TXQ IH4`: **`0 / 65,536` errors**; `add4 = 0.7218 ms`, `imad3_s8s8 = 0.7332 ms` (`0.984×`), **`imad3_u8s8 = 0.6339 ms` (`1.139×`)**.
- **Falsifier:** If `scale > 18`, `7 * scale` overflows signed `int8` (`> 127`); if `s4` uses offset-binary (`[0..15]`) instead of two's-complement, `×16` shift requires subtracting `8 * 16 * sum_a` in the epilogue.

## Pitfalls
- Applying `u4 - 30` per byte directly fails due to cross-lane borrows; keep the values unsigned in `u8.s8` or use `((u4 + 0x62626262u) ^ 0x80808080u)` only when `s8.s8` is strictly mandatory.
- For `unpack_signmag_4`, forgetting `& 0x7F7F7F7Fu` before `+ sbit` leaks carries into adjacent lanes on negative zero (`0xFF + 1 = 0x100`).
