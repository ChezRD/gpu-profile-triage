# `procedural-bytesum-codebook-fused-dp4a-and-dual-limb-int8`

- **Op:** `gemv.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replacing LUT-based trellis/VQ codebook lookups with a procedural algebraic byte-sum codebook `p = x * 0x83DCD12Du` fused directly into unsigned×signed `dp4a.u32.s32(p, splat(v), acc)` eliminates LUT memory, SMEM, and `I2F` casts (`0` `I2F`), while a **dual-limb residual `int8`** activation split (`q2 = q / 254`) tightens heavy-tailed `rel-L2` by **`583.4×`** (`5.34e-3 -> 9.15e-6`), and `dp4a.u32.u32(p, 0x01010101u, 0x6400u)` adds `S(p) ∈ [0, 1020]` directly into the FP16 mantissa of `1024.0` with **`0 / 65,536` errors**!

## Mechanism & Math
1. **Algebraic byte-sum procedural codebook (`0` LUT, `0 B` SMEM):**
   - Map any 16-bit trellis state `x` via one 32-bit multiply $p = x \cdot \texttt{0x83DCD12D} \pmod{2^{32}}$ and its 4-byte unsigned sum $S(p) = \sum_{b=0}^{3} \text{byte}_b(p) \in [0, 1020]$:
     $$w(x) = k_{\text{inv}} \cdot (1024 + S(p)) + k_{\text{bias}}, \quad k_{\text{inv}} = \tfrac{1}{147.7},\; k_{\text{bias}} = -10.39.$$
2. **Fused `dp4a.u32.s32` GEMV + dual-limb residual `int8` (~15–16 bits effective precision):**
   - Quantize activation $a \approx q v_1 + q_2 v_2$ with $v_1 = \text{round}(a / q) \in [-127, 127]$, residual $r = a - q v_1 \in [-q/2, q/2]$, $q_2 = q / 254$, and $v_2 = \text{round}(r / q_2) \in [-127, 127]$.
   - Broadcast each signed byte `splat(v) = uint32_t(v & 0xFF) * 0x01010101u`. Then **`dp4a.u32.s32(p, splat(v_1), acc1)`** computes $S(p) \cdot v_1$ in **1 `IMAD` + 1 `IDP.4A.U8.S8`** (zero LUT, zero FP16 dequant, zero `I2F`), and a second `dp4a.u32.s32` reuses the exact same `p` for `acc2`!
   - Recover the exact linear output once per column in the epilogue:
     $$y_n = k_{\text{inv}}(q \cdot \text{acc}_1 + q_2 \cdot \text{acc}_2) + (1024 k_{\text{inv}} + k_{\text{bias}})(q \sum v_1 + q_2 \sum v_2).$$
3. **Epilogue-hoisted FP16 `HMMA` mode (`0x6400u` mantissa injection, `0` `I2F`):**
   - Because `0x6400` is IEEE-754 FP16 `1024.0` (ULP = `1.0` across `[1024, 2047]`), **`dp4a.u32.u32(p, 0x01010101u, 0x6400u)`** produces exact FP16 `1024.0 + S(p)` in 1 integer instruction (`0` `I2F`, `0` inner-loop `__hfma2`)!
   - Pack two states via `__byte_perm(sum0, sum1, 0x5410u)` directly into `HMMA` registers and hoist $k_{\text{inv}}$ and $k_{\text{bias}} \sum_k A_k$ once into the FP32 epilogue.

## Actionable Rule
- For procedural byte-sum codebooks in `M = 1` GEMV, fuse codebook decoding directly into `dp4a.u32.s32(p, splat(v), acc)` and use dual-limb residual `int8` (`q2 = q / 254`) whenever single-limb `int8` activation quantization loses accuracy on outlier-heavy activations.
- For `HMMA` prefill on byte-sum codebooks, emit `dp4a.u32.u32(p, 0x01010101u, 0x6400u)` (NOT signed `__dp4a`!) and fold affine `(k_inv, k_bias)` once in the FP32 epilogue.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Exhaustive check across all `65,536` 16-bit states `x` of `dp4a.u32.u32(p, 0x01010101u, 0x6400u)` == `__float2half(1024.0f + S(p))`: **`0 / 65,536` errors**.
  - Heavy-tailed dot product (`K = 4096`, `1/64` outlier channels at `12.0` vs `0.05` background) vs FP64 reference:
    - Single-limb `dp4a.u32.s32`: `rel-L2 = 5.339e-3`.
    - Dual-limb residual `int8` (`q2 = q / 254`): **`rel-L2 = 9.150e-6` (`583.4×` tighter!)**.
- **Falsifier:** Only applies to weights quantized with the algebraic byte-sum codebook family (`0x83DCD12D`); arbitrary non-algebraic VQ codebooks still require SMEM/register LUTs.

## Pitfalls
- **Critical signedness trap:** Using C++ `__dp4a((int)p, 0x01010101, 0x6400)` treats bytes of `p` as *signed* `int8` (`[-128, 127]`), corrupting every byte `>= 128`! You MUST emit unsigned **`dp4a.u32.u32`** for `0x6400u` FP16 synthesis and mixed **`dp4a.u32.s32`** for `p × splat(v)`.
- **Byte-1 `0x40404040u, 0x8100u` extract trap (`sm_89 @ 2535 MHz`):** `__dp4a(p, 0x40404040u, 0x8100u)` puts `((s + 4) >> 2) ^ 0x80` directly into byte 1 (selectable via `PRMT(0x0051)`), matching the signed byte-sum `CB8` variant with **`0 / 65,536` errors**, **but corrupts `57,349 / 65,536` states vs unsigned byte sums `[0, 1020]`** because signed `__dp4a` wraps bytes `>= 128`. Use `dp4a.u32.u32` unless signed-byte wrapping is explicitly intended by the format spec.
- Because `dp4a.u32.s32` accumulates `S(p) * v` (`max 1020 * 127 = 129,540` per step), `int32` holds up to `K = 16,579` worst-case steps before overflow; fold into `int64`/FP32 for `K > 16K`.
