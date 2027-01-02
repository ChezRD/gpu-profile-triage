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
- **E2M1 FP4 -> `int8x4` ($\times 2$ exact, 6 PTX ops — fastest `sm_89` form):** Because PTX `prmt.b32` bit-3 sign-extension returns `0x00` whenever every source byte is `< 128`, two `prmt.b32` instructions split positive and negative codes without masking or borrow-subtraction:
  ```cpp
  asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
      "prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
      "or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
      : "=r"(d) : "r"(x));
  ```
  Positive nibbles yield `{0,1,2,3,4,6,8,12}` in `p` (`0` in `n`), negative nibbles yield `{0,127,126,125,124,122,120,116}` in `n` (`0` in `p`), and `lop3 0xf8` propagates bit 6 into bit 7 for exact two's-complement `int8x4` (mapping `-0` cleanly to `0`). Multiplying the epilogue scale by $0.5$ undoes $\times 2$ with zero inner-loop FP rounding.

## Actionable Rule
1. Use 1-`PRMT` (2/3-bit) or 3-`PRMT` (4-bit arbitrary `int8` 16-level) register decoding whenever codebook size $\le 16$ entries; reserve `int32_t` SMEM LUTs strictly for `64..256`-entry codebooks.
2. On `sm_80..sm_89` (no hardware FP4 TC), widen E2M1 into `int8x4` via the 6-op `prmt.b32` bit-3 zero-suppression sequence above for `IMMA.16832.S8` / `dp4a` and fold `0.5` into the epilogue scale.
3. **Always** emit inline PTX `asm("prmt.b32 ...")` (never CUDA C++ `__byte_perm()`) whenever bit 3 of the selector is relied upon.

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`, `2.15B` MXFP4 weights, `0/65,536` errors):**
  - 6-op `raw4` (`prmt.b32` + `lop3 0xf8` + `dp4a`): **`0.672 ms` (`3,196.9 Gweights/s`, `36` regs, `0 B` stack)** — **`1.27×` faster** than 2-`prmt` borrow-free negate (`0.854 ms`, `2,514.6 Gw/s`), **`1.09×`** over biased `lut` (`0.734 ms`, `2,925.3 Gw/s`), **`1.88×`** over BF16 `prmt` + `fmaf` (`1.263 ms`, `1,700.9 Gw/s`), and **`2.35×`** over `__shared__ int8_t[16]` LUT (`1.579 ms`, `1,360.0 Gw/s`, which also spilled `STACK = 16 B`).
  - `kern_q4_3prmt_dp4a`: `16` regs, `0 B` stack, `0 B` SMEM, **26 total SASS ops** for 8 weights (`65,536/65,536` bit-exact).
- **Falsifier:** Codebooks exceeding 16 entries (or non-integer output values without a shared group scale) do not fit in 4 `uint32_t` registers via 3 `PRMT`s.

## Pitfalls
- **CUDA C++ `__byte_perm()` strips selector bit 3 (`& 0x7777`):** substituting `__byte_perm` for inline PTX `prmt.b32` in the 6-op `raw4` decoder silently corrupts **`64,240 / 65,536` (`98.0%`)** quads with zero compiler warnings.
- Applying `0x80808080 - mag` when `mag >= 128` borrows across bytes; magnitudes must stay in `[0, 127]`.
- **Branchless 2-bit FP32 Lloyd-Max bit-algebraic `ANTI` (`sm_89 @ 2535 MHz`, `CUDA 13.5`):** Replacing a 4-entry symmetric FP32 LUT (`{-1.5104176f, -0.45278004f, 0.45278004f, 1.5104176f}`) with `((q ^ (q >> 1)) & 1u) ? 0x3EE7D2C9u : 0x3FC1555Du` plus sign bit `(~q & 2u) << 30` runs **`2.03×` slower (`0.493×`)** on `sm_89`: `__constant__ = 1.5790 ms (208 insts, LDC=16, REG:27)`, `static constexpr = 1.5770 ms (256 insts, LDC=0, REG:32)` vs **`bit_alg = 3.2000 ms (384 insts, LDC=0, REG:21)`**. Keep 4-entry FP32 tables in `constexpr`/`__constant__` rather than hand-rolled bit algebra.
