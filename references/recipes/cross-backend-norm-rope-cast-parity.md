---
id: cross-backend-norm-rope-cast-parity
op: rmsnorm+rope
technique: fp32-bf16-cast-order-alignment
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5) / cross-architecture BF16 GPUs
regime: BF16 prefill and autoregressive decode (B=1 and B=4) under cross-backend numerical parity checks
verdict: WIN
effect: Aligning BF16 intermediate cast placement in RMSNorm and rotate-half RoPE fixes 254-255/1024 diverging norm outputs per layer and lifts B=4 token agreement from 62/64 to 63/64 while preserving held-out length slices.
model-scope: dense transformers with RMSNorm and NeoX-style rotate-half RoPE
preconditions: Cross-backend BF16 parity mismatch between mathematically equivalent fused kernels where first divergence occurs prior to attention/KV cache.
failure-modes: Fixing RMSNorm alone can flip a different razor-thin logit tie on held-out lengths; fixing RoPE alone may leave norm-induced flips unresolved; assuming cast-matched custom kernels yield latency wins without independent timing proof.
---

## Hardware & Mathematical Mechanism

Two GPU implementations of the exact same analytical `RMSNorm` or `RoPE` equation produce different `BF16` bit patterns whenever intermediate `FP32 -> BF16` rounding boundaries differ—even when `eps`, tensor shapes, position offsets, and masks are identical:

```text
Order A (cast before weight):   y = bf16(x_fp32 * rsqrt(var_fp32 + eps)) * w_bf16
Order B (multiply in FP32):     y = bf16((x_fp32 * rsqrt(var_fp32 + eps)) * w_fp32)
```

Because `BF16` has only 7 mantissa bits (`~0.78%` relative step), rounding before multiplying by `w` versus rounding once after multiplying in `FP32` altered `254-255` out of `1,024` normalized `BF16` elements at the very first diverging decode layer. Similarly, fused `RoPE` kernels that evaluate `cos/sin` and rotate-half in `FP32` differ by 1 ULP from explicit `BF16` rotate-half multiply-add sequences.

Across deep transformers, 1-ULP rounding differences propagate through `Q/K/V` projections and flip greedy top-1 selections on razor-thin logit margins. Crucially, the two fixes interact nonlinearly:
- Matching `RMSNorm` cast order alone lifted `B=4` parity (`62/64 -> 64/64`) but dropped a held-out `512x16` slice (`15/16 -> 14/16`).
- Matching `RoPE` order alone left `B=4` at `62/64`.
- Composing both fixes raised `B=4` to `63/64` (`>= 98%`) while holding every held-out prompt-length boundary intact.

This seam-by-seam discipline generalizes across models: in a separate 2B decoder where `RMSNorm` matched bit-for-bit across backends, identical-input seam probing isolated the true first divergence to `Q`-projection row-batching (`M`-dependent GEMM reduction order), where uniform `M=1` projections restored parity (`429/433 -> 430/433`).

## Actionable Rule

1. Replay the first diverging token step and feed **identical** `BF16` input tensors into each operator seam (`RMSNorm -> QKV GEMM -> RoPE -> KV write -> Attention`) to locate the exact first bit-level divergence before rewriting downstream kernels.
2. Explicitly match reduction dtype (`FP32`), weight-multiply dtype (`FP32` vs `BF16`), final rounding point, `RoPE` frequency construction, position offset, and rotate-half multiply/add order to the reference backend.
3. Apply the matched cast order uniformly across all layers, positions, and prompt lengths; never branch cast order on sequence length or batch size.
4. Evaluate `RMSNorm` and `RoPE` cast fixes as a joint composition across a held-out prompt-length matrix before promoting.

## Verification & Falsifier

- Compare per-seam intermediate tensors (`max_abs_diff`, `num_differing_bf16_elements`) given identical frozen inputs; confirm `0` differing elements on matched `RMSNorm` and `RoPE` seams.
- Run teacher-forced and autoregressive parity across short, medium, and long held-out contexts (`B=1` and `B=4`).
- Falsifier: if attention and KV cache already return bit-exact outputs on identical inputs, rewriting attention cannot fix upstream norm/RoPE cast drift; conversely, if a custom staged-cast kernel passes 100% parity but measures `~1.00x` wall-clock time (`ratio 0.998..1.002`), treat it strictly as a correctness substrate rather than a speedup.

## Pitfalls

- Different model families adopt different canonical norm cast boundaries (some cast before `BF16` weight multiply, others multiply in `FP32`); never copy one model's cast order blindly to another without probing the reference seam.
- Fused library kernels frequently optimize away intermediate `BF16` roundings by holding values in `FP32` registers; while mathematically higher precision, this breaks bit-level parity against a reference that rounds between ops.
