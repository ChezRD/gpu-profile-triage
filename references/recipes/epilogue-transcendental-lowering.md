---
id: epilogue-transcendental-lowering
op: gemm.projection
technique: algebraic-transcendental-lowering-in-fused-gemm-epilogue
bottleneck: compute-bound
hardware: NVIDIA sm_100 (Blackwell)
regime: prefill, batched (B > 1), long-prompt GEMM with fused value-epilogue (M * N >= ~10M elements)
verdict: WIN
effect: Lowers fused gate_up->SwiGLU epilogue SASS from ~60 instructions (with 7 IEEE fixup branches) to 3 instructions (1 MUFU.TANH + 2 FMUL), flipping epilogue cost over identity store from +0.0089 ms/layer to -0.0008 ms/layer at M=8192 and cutting B=16x512 wall time from 50.89 to 50.27 ms.
model-scope: any
preconditions: Value-epilogue computing an activation with a transcendental or division directly from GEMM accumulators before TMA/global store, with high output element multiplicity (M * N >= ~10M) and output dtype (e.g., BF16) that absorbs ~2 FP32 ULP approximation error.
failure-modes: Assuming fused epilogues are automatically free because they halve output writes; leaving naive FP32 division in the epilogue (expands into ~60 SASS instructions and branches); using tanh.approx.f32 on FP32-output epilogues requiring bit-exact parity.
---

## Hardware & Mathematical Mechanism
In a standalone pointwise activation kernel, arithmetic is hidden behind HBM read/write bandwidth. Once fused into a GEMM epilogue, there is no HBM read latency left to hide: epilogue warps also issue TMA/global stores, so every instruction per output element executes directly on the GEMM's critical path.

At large prefill shapes (e.g., `M * I = 8192 * 9728 = 79.7M` elements/layer), instruction count and Special Function Unit (SFU / `MUFU`) throughput dominate epilogue latency. Using the algebraic identity:
`SiLU(g) = g * sigmoid(g) = g / (1 + exp(-g)) = 0.5 * g * (1 + tanh(0.5 * g))`
eliminates IEEE FP32 division entirely and maps Blackwell's hardware `tanh.approx.f32` instruction:

| Formulation | Emitted `sm_100a` SASS per Element | SFU Ops |
| --- | --- | --- |
| `g / (1 + __expf(-g))` | **~60 instrs**: `MUFU.EX2` + full IEEE FP32 divide (`17 LOP3 + 12 FFMA + 7 BRA` denormal/overflow fixups) | 1 |
| `__fdividef(g, 1 + __expf(-g))` | **4 instrs**: `MUFU.EX2` + `MUFU.RCP` + `2 FMUL` | 2 |
| `0.5f * g * (1.0f + tanh(0.5f * g))` | **3 instrs**: `MUFU.TANH` + `2 FMUL` | **1** |

Cutting ~57 instructions and halving SFU pressure triggers a qualitative phase change: against the kernel's own identity store, the fused SwiGLU epilogue drops from `+0.0089 ms/layer` (where `~35 us` of SFU+fixup instructions swamped the `~26 us` halved-store saving) to `-0.0008 ms/layer`, making the activation strictly free (fused vs two-kernel `1.181x -> 1.200x`; BF16 `B=16 x 512` end-to-end `50.89 -> 50.27 ms`).

## Actionable Rule
1. Inspect compiled SASS of any fused GEMM epilogue before tuning GEMM tiles; treat any `BRA` (branch) inside a pointwise epilogue as a defect indicating IEEE division/denormal fixup expansion.
2. Eliminate standard FP32 `/` (`x / y`) completely from fused epilogues; rewrite activations using algebraic identities targeting a single hardware `MUFU` op (`tanh`, `ex2`, `rcp`, `rsq`, `sin`, `cos`, `lg2`).
3. Keep the exact IEEE formulation behind a compile-time switch for strict FP32 bit-parity verification, and validate BF16/FP16 outputs against an FP64 oracle (here `tanh.approx.f32` ~2 FP32 ULP gives `99.96%` exact BF16 match, max abs `6.25e-2` = 1 BF16 ULP).

## Verification & Falsifier
- **SASS audit:** Compile the epilogue expression in isolation (`nvcc -arch=sm_100a -cubin -o k.cubin k.cu && cuobjdump -sass k.cubin`) and verify zero `BRA` instructions and minimal `MUFU` count per element.
- **Correct denominator benchmark:** Compare the fused-epilogue GEMM directly against the **same GEMM with an identity store** (isolates epilogue cost cleanly: `+0.0089 -> -0.0008 ms/layer`), rather than only against a two-kernel baseline (`1.181x -> 1.200x` can look like noise).
- **Numerical gate:** Check output max-ULP and end-to-end accuracy against the exact reference to verify that output-dtype rounding absorbs `~2` FP32 ULP approximation error.

## Pitfalls
- **Halved-write fallacy:** Halving output memory traffic (`2N -> N`) does not guarantee a fused GEMM beats an identity-store GEMM if naive transcendental lowering adds more SFU/fixup cycles than the saved store cycles.
- **Wrong culprit:** `__expf` already lowers cleanly (`1 FMUL + MUFU.EX2`); the IEEE FP32 division is the ~55-instruction trap.
- **FP32 strict parity:** `tanh.approx.f32` is FP32-only with `~2` ULP error and breaks bit-exact equality on FP32-output epilogues.
