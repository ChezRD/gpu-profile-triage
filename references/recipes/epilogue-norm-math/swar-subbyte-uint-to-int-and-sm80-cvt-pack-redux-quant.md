# `swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant`

- **Op:** `elementwise.epilogue`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Three zero-branch integer unpacking & activation-quantization primitives: (1) 3-op borrow-free SWAR `uint->int` unpack for any `1..7` bits `(lop3_and_or(val, mask1, mask2) - zp) ^ mask2`; (2) `sm_80+` `cvt.pack.sat.s8.s32.b32` fusing 4× float->int8 clamp+pack into just `2× F2IP.S8.F32.NTZ` (`0 PRMT`); (3) `sm_80+` `__reduce_max_sync` emitting single-instruction `REDUX.MAX` on non-negative FP32 bits instead of 5× `__shfl_xor_sync`.

## Mechanism & Math
Dynamic activation quantization, sub-byte weight unpacking, and epilogue `int8` packing sit directly on the critical path of fused norm/Hadamard/GEMM kernels:

1. **Universal Borrow-Free SWAR Sub-Byte Unpack (`kBits ∈ 1..7 -> int8` or `1..3 -> int4`, symmetric or dynamic zero-point):**
   ```cpp
   constexpr uint32_t one   = is_i8 ? 0x01010101u : 0x11111111u;
   constexpr uint32_t mask1 = (one << kBits) - one;
   constexpr uint32_t mask2 = is_i8 ? 0x80808080u : 0x88888888u;
   constexpr uint32_t fixed_zp = one << (kBits - 1);
   uint32_t out = (lop3_and_or(val, mask1, mask2) - final_zp) ^ mask2;
   ```
   Setting each lane's MSB via `mask2` before subtracting `final_zp` guarantees `lane >= 128` (or `>= 8`), preventing inter-lane borrow across packed 4-byte / 8-nibble lanes; the final `^ mask2` converts the shifted difference straight into signed two's complement in **3 instructions** (`LOP3`, `IADD3`, `LOP3`). For non-power-of-two bitwidths (`3, 5, 6, 7` bits spanning 32-bit word boundaries), stitch cross-word fragments with a single `lop3_and_or` + shift.

2. **`sm_80+` Fused Float-to-INT8 Clamp+Pack (`cvt.pack.sat.s8.s32.b32` -> `2× F2IP.S8.F32.NTZ`):**
   ```cpp
   asm("{ .reg .s32 p0, p1, p2, p3; .reg .b32 q;"
       "cvt.rni.s32.f32 p0, %1; cvt.rni.s32.f32 p1, %2;"
       "cvt.rni.s32.f32 p2, %3; cvt.rni.s32.f32 p3, %4;"
       "cvt.pack.sat.s8.s32.b32 q, p3, p2, 0;"
       "cvt.pack.sat.s8.s32.b32 %0, p1, p0, q; }"
       : "=r"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
   ```
   Verified on `nvcc 13.4 -O3 -arch=sm_89` (`cuobjdump --dump-sass`): `ptxas` fuses all 6 PTX instructions into **2× `F2IP.S8.F32.NTZ`** (`0` `PRMT`, `0` separate `F2I`), versus 4× `cvt.rni.s8.f32` + 3× `PRMT` on `sm_75`.

3. **`sm_80+` Single-Instruction Warp Absmax (`REDUX.MAX`):**
   For non-negative finite IEEE-754 floats (`v = fabsf(x)`), unsigned integer bit order is strictly monotonic with float magnitude. On `sm_80+`, `__uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(v)))` compiles to **1× `REDUX.MAX UR, R`** (verified via `cuobjdump` on `sm_89`), replacing 5× `SHFL.BFLY` + 5× `FMNMX` and offloading the `0.5 inst/clk` LSU/SHFL pipe.

## Actionable Rule
1. Use the 3-op borrow-free SWAR formula for `1..7`-bit software unpacking (especially asymmetric zero-points or `3/5/6/7`-bit non-power-of-two packs where hardware `LDSM` does not apply).
2. Gate `cvt.pack.sat.s8.s32.b32` and `__reduce_max_sync` behind `#if __CUDA_ARCH__ >= 800` with `PRMT` / `__shfl_xor_sync` fallbacks for `sm_61..sm_75`, and verify with `gpu_diag.py sass-verify --expect redux_warp_max f2ip_pack_s8`.

## Pitfalls & Falsifiers
- **PTX `cvt.pack.sat.s8.s32.b32 d, a, b, c` operand order (`d = {c[15:0], clamp(a), clamp(b)}`):** Byte 0 comes from `b`, byte 1 from `a`, and bytes `[3:2]` from `c[15:0]`. Always pack high pair `(p3, p2, 0)` first, then low pair `(p1, p0, q)`—passing `(p0, p1)` / `(p2, p3)` silently scrambles byte lanes (verified `cos = -0.019` on live attention parity!).
- **Negative floats in `__reduce_max_sync`:** IEEE-754 negative numbers have sign bit `1` and reverse magnitude ordering as `uint32_t` — ALWAYS apply `fabsf(x)` (or sign-bit flip) before passing float bits to `__reduce_max_sync`!
- **`NaN` inputs:** `NaN` bit patterns (`0x7FC00000`) dominate unsigned `max`; sanitize non-finite inputs if the upstream activation can produce `NaN`.
