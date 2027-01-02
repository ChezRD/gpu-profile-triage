---
id: bitexact-triton-needs-scalar-lowering-sm100
op: elementwise.pointwise
technique: scalar-lowering-and-expression-tree-fma-control
bottleneck: accuracy-parity
hardware: NVIDIA sm_100 (Blackwell)
regime: bit-exact pointwise fusion (RoPE, adaLN modulate, gated residual) under strict autoregressive or teacher-forced parity bars
verdict: WIN
effect: Delivers bit-identical (0.000e+00 rel-L2) fused rotary (83.4 -> 16.0 us) and adaLN-modulate (37.5 -> 13.7 us) on sm_100; restricting scalar lowering strictly to unrounded FP32 mul->add expression trees recovers an extra 2.194x on FP16-rounded residual kernels (+2.68% e2e).
model-scope: any
preconditions: Reference semantics compute a rounded FP32 product before addition; sm_100 compiler toolchain where bundled ptxas (e.g. 12.8) contracts packed .f32x2 mul+add pairs into FFMA despite --fmad=false.
failure-modes: Relying on compiler FP-fusion-disable flags alone (ptxas 12.8 still contracts mul.rn.f32x2 + add.rn.f32x2 into FFMA); applying 1-element-per-thread scalar lowering blindly to kernels whose expression tree has an intervening FP16 round; allowing a silent verification fallback to mask an inexact kernel as a timing null.
---

## Hardware & Mathematical Mechanism
Autoregressive rollouts amplify 1-ULP rounding differences across hundreds of feedback steps, disqualifying standard compiler fusion that contracts `a * b + c` into a single `FFMA` (one rounding instead of two). On reference expressions such as:
- `out = (t * cos) + (rotate_half(t) * sin)` (two rounded FP32 products)
- `out = x * (1 + scale) + shift` (one rounded FP32 product)

FMA contraction alters `563 / 4,718,592` (rotary) and `636 / 4,718,592` (modulate) elements—enough to compound into full rollout divergence.

On `sm_100` (Blackwell), disabling compiler FP fusion (`--fmad=false`) removes scalar `fma.rn.f32` from PTX, but when a thread processes `>= 2` contiguous FP32 elements the compiler emits Blackwell packed instructions (`mul.rn.f32x2`, `add.rn.f32x2`). Older `ptxas` versions (12.8) silently re-contract packed `mul.rn.f32x2` immediately followed by `add.rn.f32x2` into `FFMA` in SASS (whereas `ptxas` 13.2 preserves `FMUL` + `FADD`):

| Launch Config | Elements/Thread | Latency (us) | Bit-Exact | Packed `.f32x2` in PTX |
| --- | --- | --- | --- | --- |
| `BLK=1024, warps=4` | 8 | 13.98 | No | 8 |
| `BLK=256, warps=4` | 2 | 13.43 | No | 2 |
| `BLK=256, warps=8` | 1 | 13.68 | Yes | 0 |
| `BLK=512, warps=16` | 1 | 13.90 | Yes | 0 |
| `BLK=1024, warps=32` | 1 | 16.74 | Yes | 0 |

**Expression-tree precision boundary:** Contraction only occurs across an *unrounded* FP32 `mul -> add` pair.
- **Pair present:** `fp16(x * scale + shift)` has a bare FP32 `mul -> add`; widening to 4 elem/thread emits `.f32x2`, contracts to `FFMA`, and diverges on `666 / 4,718,592` elements. Forcing `BLK == 32 * num_warps` (1 elem/thread) eliminates `.f32x2` completely (`exact = True`, costing only `~0.25 us`).
- **Pair broken by intervening cast:** `gy = fp32(fp16(g * y)); out = fp16(x + gy)` inserts a mandatory FP16 round between multiply and add. No contractible pair exists, so widening to 4 elem/thread (`BLK=512, warps=4`) remains bit-exact with zero `FFMA` and runs `2.194x` faster at `T=32` (`1.088x` at `T=1`), recovering `0.753 ms/frame` (`2.68%` end-to-end) that a blanket 1-elem/thread rule wastes.

## Actionable Rule
1. Disable FP-fusion contraction (`--fmad=false` / no FMA) on any bit-exact fused pointwise kernel.
2. Inspect each kernel's arithmetic expression tree:
   - If an unrounded FP32 `mul -> add` pair exists, set `BLK == 32 * num_warps` (1 element/thread) to force scalar PTX/SASS lowering on `sm_100`.
   - If a narrowing round (e.g., FP16 cast) separates `mul` and `add`, widen elements/thread (e.g., 4 elem/thread, `BLK=512, warps=4`) to recover full memory bandwidth without losing bit-exactness.
3. Gate every fused kernel per shape with both a bit-exact output comparison against the unfused reference AND a structural PTX/SASS check rejecting `.f32x2` and `FFMA`.

## Verification & Falsifier
- **SASS/PTX inspection:** Run `cuobjdump -ptx` and `nvdisasm` on the compiled cubin; confirm `fma = 0`, `FFMA = 0`, and `.f32x2 = 0` wherever unrounded FP32 `mul -> add` pairs exist.
- **Bitwise value check:** Compare fused vs unfused outputs for exact bit equality (`0.000e+00` rel-L2, `0` differing elements) before entering GPU graph capture (value equality syncs the host).
- **Graph-replayed timing & active-path audit:** Benchmark launch-config sweeps under captured GPU graph replay (eager dispatch plus allocator overhead flattens a 32x tensor size gap to `~20 us`), and log/inspect active kernel dispatch to verify a silent fallback did not disable the fused kernel.

## Pitfalls
- **Silent fallback hides bugs as nulls:** If an auto-verifying wrapper silently reverts to the unfused path on mismatch, an inexact config looks like "no speedup" rather than an accuracy failure.
- **Fused library primitives (`addcmul`):** Standard multiply-add library calls contract to `FFMA` and break bit-exactness despite appearing faster (`12.7` vs `23.5 us` modulate; `71.2` vs `76.3 us` rotary).
- **Vector split/join rewrites:** Reformulating strided loads via vector split/join can change compiler lowering and silently drop rounded `mul.rn.f32` ops.
- **Downcast folding:** Folding an FP32->FP16 output store into the fused kernel is bit-exact only if every downstream consumer immediately casts to FP16 (`fp16 -> fp32 -> fp16` is lossless); generic dynamic-cast output-buffer stores can also be slower than a dedicated cast kernel (`81.3` vs `76.3 us`).
