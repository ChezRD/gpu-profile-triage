# `prmt-register-codebook-34bit-and-e2m1-to-imma`

- **Op:** `gemm.projection`
- **Bottleneck:** `mio-throttle`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Packing up to 16 arbitrary `int8` codebook levels into 4 immediate `uint32_t` registers decodes 4 weights simultaneously via `3 PRMT`s (`0` SMEM, `0` `__constant__` `LDC` stalls), and 2-`PRMT` sign-magnitude widening maps `E2M1` FP4 onto native `sm_89` `IMMA.16832.S8` with exact integer accumulation.

## Mechanism & Math
Instead of staging 16-entry non-uniform codebooks (Lloyd-Max Q4, Q3, Q2, E2M1) in `__constant__` (where divergent indices serialize `LDC` up to 32x) or SMEM (`LDS` bank conflicts + `mio_throttle`), `PRMT` (`__byte_perm(a, b, sel)`) indexes an 8-byte register pair across 4 output lanes in 1 instruction:
- **2-bit (4 levels) / 3-bit (8 levels):** `1` `PRMT` (`__byte_perm(CB0, CB1, sel)`).
- **4-bit (16 arbitrary `int8` levels in `Q0..Q3`):**
 ```cpp
 uint32_t s7 = sel & 0x7777u;
 int lo8 = __byte_perm(Q0, Q1, s7);
 int hi8 = __byte_perm(Q2, Q3, s7);
 int q4 = __byte_perm(lo8, hi8, 0x3210u | ((sel & 0x8888u) >> 1));
 ```
- **E2M1 FP4 -> `int8x4` ($\times 2$ exact) for `sm_89` `IMMA.16832.S8`:** `PRMT(0x03020100, 0x0C080604, codes & 0x7777)` yields exact magnitudes $\times 2 \in \{0,1,2,3,4,6,8,12\}$, a second `prmt.b32 rep, 0x80808080, codes` replicates bit-3 signs (`0xff` vs `0x80`), and `(0x80808080 - mag) ^ 0x80808080` negates signed lanes borrow-free. Multiplying the epilogue scale by $0.5$ undoes the $\times 2$ widening with zero inner-loop FP rounding.

## Actionable Rule
1. Use 1-`PRMT` (2/3-bit) or 3-`PRMT` (4-bit arbitrary `int8` 16-level) register decoding whenever codebook size $\le 16$ entries; reserve `int32_t` SMEM LUTs strictly for `64..256`-entry codebooks.
2. On `sm_80..sm_89` (no hardware FP4 TC), widen E2M1/E2M3 into `int8x4` for `IMMA.16832.S8` / `dp4a` and fold the power-of-two scale factor once in the epilogue.

## Verification & Falsifier
- **Empirical probe:** `kern_q4_3prmt_dp4a` compiles to `16` regs, `0 B` stack, `0 B` SMEM, **26 total SASS ops** for 8 weights (`3 PRMT` + `3 LOP3` + `2 SHF` per 8 weights); `kern_e2m1_to_i8_dp4a` compiles to `14` regs, `0 B` stack, `0 B` SMEM.
- **Empirical probe:** `65,536/65,536` 16-bit selectors verified bit-exact for both 16-level Lloyd-Max and E2M1->`int8x4`.
- **Falsifier:** Codebooks exceeding 16 entries (or non-integer output values without a shared group scale) do not fit in 4 `uint32_t` registers via 3 `PRMT`s.

## Pitfalls
- Applying `0x80808080 - mag` when `mag >= 128` borrows across bytes; magnitudes must stay in `[0, 127]`.
