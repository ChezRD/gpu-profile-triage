# `sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Alternative consumer-GPU instructions and storage tiers eliminate `I2F`/`SHFL`/`__constant__` walls across sub-5-bit unpack, trellis/VQ decoding, and KV-cache compression on `sm_89`: SWAR ALU+`dp4a` hits `7,771 Gw/s` (`3.34x` over SMEM `int32[256]` pair-LUT `2,329 Gw/s`, `6.76x` over `SHFL` `1,149 Gw/s`, `99.7x` over `__constant__` `78 Gw/s`), `VABSDIFF4 + IDP.4A` accelerates trellis candidate error `2.84x` (`PRMT 0x4B000000 + FFMA` `1.45x` exact FP32), and `REDUX.MAX + magic-bias + cvt.pack.sat.s8 + dp4a` accelerates KV/activation quantization `1.55x`.

## Mechanism & Math
Sub-5-bit weight dequantization (`1b..4b`, non-power-of-2 `2.5b/3b/3.5b`, trellis/VQ codebooks) and online KV-cache/activation compression routinely stall on three avoidable bottlenecks: scalar `I2F`/`F2I` (`8.0 cyc` on `VQ_MUFU`), `SHFL`/`__constant__` LUT serialization, and multi-op manual clamp/sum trees. Four portable, architecture-calibrated instruction substitutions resolve them:

1. **4-Tier Sub-5-Bit Codebook & Unpack Hierarchy (`sm_89` measured throughput, 8 weights/iter):**
   - **Tier 1 — Algebraic SWAR / Native Hardware `cvt` (`7,770.6 Gw/s`, `0` LSU/SMEM):**
     - *Pure-INT `IMMA`/`dp4a` target:* `lop3_and_or` + `__vsub4` / `SHF` / `PRMT` (`F4E`/`B4E` cross-word byte extract, `RC8` sign-extend), or hash-trellis `1MAD`/`3INST` (`(s * K)`) directly into `u8x4`/`s8x4`.
     - *FP16/BF16 `HMMA` target:* `LOP3(val, mask, 0x64006400)` + `HADD2(-zp_magic)` (`0x43004300` for BF16, `0` `I2F`!), or native hardware PTX converters: `cvt.rn.f16x2.{e4m3x2,e5m2x2}` (`sm_89+`, PTX 7.8+) and `cvt.rn.{f16x2,bf16x2}.{e2m1x2,e3m2x2,e2m3x2}` (`sm_100a`/`sm_120a`, PTX 8.6+/9.2+).
   - **Tier 2 — Pair-Packed `__shared__ int32_t[256]` LUT (`2,329.3 Gw/s`, `2.03x` faster than `SHFL`):** For arbitrary non-linear 4-bit/VQ codebooks (`16` entries -> `256` pairs), store 2 decoded weights per 32-bit `int32_t[256]` (`1 KB` SMEM, preloaded once before K-loop -> `4x LDS.32` unpacks 8 weights with `0` byte-wide `LDS.S8` overhead).
   - **Tier 3 — Warp-Register `__shfl_sync` (`1,149.2 Gw/s`, `0 B` SMEM):** Use for `<= 16`-entry non-linear codebooks ONLY when SMEM is at an occupancy cliff AND `(SHFL + LDSM) <= 2.0 / MMA`.
   - **Tier 4 — Divergent `__constant__[256]` (`78.0 Gw/s`, `ANTI`):** Constant cache broadcasts 1 address/cycle -> 32 divergent lanes serialize `~32x` (`99.7x` slower than SWAR!).

2. **Trellis / VQ Squared-Error Scoring (Zero-`I2F` FP32 & 2-Op Pure-INT SIMD):**
   - Naive candidate scoring `sum_v (x[v] - ((float)((r >> 8*v) & 255) - centre) * unit)^2` burns **4x scalar `I2F` (`32` cycles on `VQ_MUFU`)** per 4-element candidate.
   - **Exact FP32 replacement (`1.45x` faster, `0` `I2F`):** Pre-shift targets once per step `xt_v = x_v + (8388608.0f + centre) * unit`, inject IEEE-754 exponent `0x4B000000u` (`2^23`) via `PRMT`:
     ```cpp
     float fv = __uint_as_float(__byte_perm(r, 0x4B000000u, 0x7650u + v));
     float dv = fmaf(-unit, fv, xt_v);   // exact FP32 on 1.0-cyc FFMA pipe, 0 VQ_MUFU!
     ```
     *(Variant: placing the byte into bits `[15:8]` via `PRMT(r, 0x4B000000u, 0x7404u | (v << 4))` yields `2^23 + 256 * byte` directly — useful when the quantization grid already divides by `256` and eliminates a scale shift after `FADD - K256`.)*
   - **Pure-INT SIMD replacement (`2.84x` faster, 2 instructions vs 20!):** Quantize target 4-tuple once per step into `uint8x4` `xq` and compute exact integer squared distance via `VABSDIFF4` + `IDP.4A`:
     ```cpp
     uint32_t diff = __vabsdiffu4(r, xq_u8x4);           // 1x VABSDIFF4
     uint32_t err2 = 0u;
     asm("dp4a.u32.u32 %0, %1, %1, 0;" : "=r"(err2) : "r"(diff)); // 1x IDP.4A
     ```
     *Continuous-FP32 precision boundary:* When `x_v` or codebook centres are **non-integer continuous FP32**, direct `uint8` rounding alters tie-breaking and distortion; either keep exact FP32 `PRMT + FFMA` OR use `VABSDIFF4 + IDP.4A` strictly as a **lossless lower-bound pre-screen** (`lb = sum(max(0, |q(x_v) - c_v| - 1)^2)` -> reject only when `lb * unit^2 > best_exact_err` before evaluating exact FP32).

3. **Online Activation / KV-Cache Quantization + Reduction (`1.55x` faster, `0` `SHFL`):**
   - Replace 5-step `SHFL.BFLY + FMNMX` amax + `F2I` + manual clamp + `3x IADD3` byte-sum with:
     1. **1-op `REDUX.MAX` on non-negative FP32 bits (`sm_80..sm_120a`):** `__uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(amax)))` (`0` `SHFL`!).
     2. **Zero-`F2I` magic-bias + hardware saturate-pack:** `q_i = __float_as_int(fmaf(v_i, inv, 12582912.0f)) - 0x4B400000` -> `2x cvt.pack.sat.s8.s32.b32` (hardware clamp + pack, `0` `PRMT`!).
     3. **1-op `IDP.4A` horizontal byte sum:** `asm("dp4a.s32.s32 %0, %1, 0x01010101, %0;" : "+r"(w_sum) : "r"(packed_s8x4));` (replaces `3x IADD3`!).

4. **Alternative Register Files & Hardware Transposes for KV / Weight Repack:**
   - **Predicate Register File (`P0..P6` = `224` off-GPR bits/warp):** Use `PLOP3.LUT` + `R2P`/`P2R` for 1-bit sign masks, RHT/Hadamard sign flips (`__int_as_float(__float_as_int(v) ^ sign_bit)` -> 1 `LOP3`, `0` branches), and sub-byte zero-skip predicates without consuming GPRs.
   - **Hardware SMEM Transpose (`LDSM.16.MT88.4`):** Transposes `8x8` / `16x16` sub-tiles in hardware on load from SMEM into Tensor Core fragments (eliminates manual `SHFL`/scalar transposes when repacking KV-cache `V` or quantized weights).

## Actionable Rule
1. **Order sub-5-bit unpack strategies strictly:** `SWAR ALU / native cvt` -> `SMEM int32[256] pair-LUT` -> `warp-reg __shfl_sync` (only if `<= 2 LSU/MMA`) -> **NEVER** divergent `__constant__` LUTs.
2. **In trellis/VQ encoders and quantized distance kernels:** Eliminate every scalar `I2F` (`VQ_MUFU`) via `PRMT(..., 0x4B000000u)` + pre-shifted `FFMA` (exact FP32) or `__vabsdiffu4` + `dp4a.u32.u32` (2-op Pure-INT).
3. **In online activation/KV quantizers (`sm_80+`):** Combine `__reduce_max_sync` (`REDUX.MAX`), `+12582912.0f` magic-bias, `cvt.pack.sat.s8.s32.b32`, and `dp4a.s32.s32(pk, 0x01010101, sum)` for zero-`F2I`, zero-`SHFL` quantization.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `136 CTAs x 256t`, pinned clocks) silicon proofs:**
  - **4-bit codebook unpack (`8` weights/iter):** `__constant__[256]` `7.317 ms` (`78.0 Gw/s`) -> `__shfl_sync` `0.496 ms` (`1,149.2 Gw/s`, `14.7x`) -> `SMEM int32[256]` pair-LUT `0.245 ms` (`2,329.3 Gw/s`, `29.9x`) -> SWAR ALU+`dp4a` **`0.073 ms` (`7,770.6 Gw/s`, `99.7x`)**.
  - **Trellis squared-error (`2048` steps):** Baseline `4x(BFE+I2F+FFMA)` `0.2274 ms` -> `PRMT(0x4B000000)+FFMA` **`0.1572 ms` (`1.45x`, exact FP32, `0` `I2F`)** -> `VABSDIFF4 + IDP.4A` **`0.0800 ms` (`2.84x`)**.
  - **Activation / KV quant + sum (`1024` iters):** Baseline (`5x SHFL + F2I + clamp + 3x IADD3`) `0.2049 ms` -> `REDUX.MAX + magic-bias + cvt.pack.sat.s8 + dp4a` **`0.1322 ms` (`1.55x`)**.
- **Falsifier:** For symmetric `-127..+127` quantization, note `cvt.pack.sat.s8.s32.b32` clamps to `[-128, 127]` — clamp `max(q_i, -127)` before packing if `-128` must be excluded, and verify `0` `I2F`/`F2I`/`LDC c[bank][R*]` via `gpu_diag.py audit`.

## Pitfalls
- **Blackwell (`sm_120a`) `vabsdiff4` 5-instruction software emulation & CUDA 13.2+ `%laneid mad.lo.u32` regression (`nvcc 13.5 -arch=sm_120a` verified):** On `sm_120a`, `vabsdiff4.u32.u32.u32.add(x, 0, acc)` is **software-emulated into 5 SASS instructions** (`2× VIMNMX.U8x4 + VIADD.U8x4 + IDP.4A.U8.U8 + IADD`); for unsigned byte-sums (`b == 0`), always use native 1-instruction `dp4a.u32.u32(x, 0x01010101u, acc)` (`IDP.4A.U8.U8`, NOT signed `__dp4a`!). Likewise, delete legacy Ampere `%laneid`-zero `mad.lo.u32` inline-PTX multiply workarounds: on CUDA `13.2+`, plain `x * C` already compiles to 1 `IMAD`, while the legacy PTX emits extra `S2R SR_LANEID` + zero-sub overhead (`-4%` regression).
- Applying `PRMT(..., 0x4B000000u)` magic-bias to **signed** `int8` bytes without adding `+128` (XOR `0x80`) misinterprets negative two's-complement bytes as `128..255`; either store unsigned `u8` or XOR `0x80808080u` once before `PRMT` and fold `-128` into `bias_shift`.
- Using `__reduce_max_sync` directly on signed FP32 values that may be negative breaks ordering (IEEE-754 sign-magnitude reverses negative order); restrict bitcast `REDUX.MAX` strictly to non-negative values (`fabsf` / `amax >= 0.0f`).
