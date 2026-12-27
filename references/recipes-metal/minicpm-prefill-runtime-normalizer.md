---
id: minicpm-prefill-runtime-normalizer
op: rmsnorm
technique: runtime-buffer-inverse-count-normalizer
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M4)
regime: prefill, BF16 batch=1, deep dense transformer (42 blocks, width 2048, up to 4096 tokens)
verdict: CONDITIONAL
effect: Eliminates 2-ULP FP32 inverse-count constant truncation (0x3a000000 -> 0x39fffffe across 27/85 norms, 437 elements) by passing exact 1/D as a 4-byte runtime buffer argument, restoring full teacher-forced norm parity without delivering a statistically valid latency win (ratios 0.995-1.005, tail 1.033).
model-scope: dense GQA decoder
preconditions: Graph compiler lowers static mean reductions via decimal-printed scalar inverse constants with insufficient precision (e.g. 7 significant digits) and same-input diagnostics confirm static-vs-ordered norm divergence.
failure-modes: Passing a host float or compile-time captured constant reintroduces decimal-printed constant lowering; assuming compiler drift exists without probing the target compiler version; mistaking numerical parity restoration for shader identity or a latency improvement; leaking compiled closure/buffer references across session teardown.
---

## Hardware & Mathematical Mechanism
When a graph compiler fuses RMSNorm (`mean(x^2) = sum(x^2) * (1 / D)`) into generated GPU shader source, it may fold `1 / D` into a literal scalar constant formatted with limited decimal precision (e.g., 7 significant digits):
- For hidden width `D = 2048`, exact IEEE-754 FP32 `1 / 2048` is `0.00048828125` (`0x3a000000`).
- Printing only 7 significant digits truncates it to `0.0004882812` (`0x39fffffe`), a **2-ULP error** baked into every fused norm shader.

Across 85 input/post/final norms in a 42-layer BF16 prefill pass, this constant truncation caused `27` norms (`437` output elements) to diverge from the ordered FP32 reference, flipping end-to-end teacher-forced tokens. Replacing the static constant with a pre-allocated **4-byte FP32 runtime device buffer** holding exact `0x3a000000` passed as an explicit compiled-graph argument forces an exact binary load:
1. Compute `FP32` `sum(x^2) * runtime_factor`.
2. Compute `rsqrt(variance + eps)`.
3. Cast normalized activations to `BF16`, then multiply by `BF16` norm weights (preserving the reference cast order).

This reduces norm divergence to `0` elements across all 85 norms, 1,680 KV checks, and hidden taps. However, introducing an extra runtime buffer argument alters compiled graph fusion boundaries and does **not** guarantee a speedup: whole-prefill (`1532.6 -> 1540.1 ms`, ratio `1.0049`, upper 95% `1.0093`) and shared-block (`1585.9 -> 1577.4 ms`, ratio `0.9946`, upper 95% `1.0054`, tail `1.0328`) compositions failed strict latency admission.

## Actionable Rule
1. **Probe before patching:** On the exact target compiler version, compare fused/compiled RMSNorm output against an explicit ordered FP32 reference on identical real inputs. Apply a runtime normalizer buffer **only** if same-input divergence reproduces (`> 0` differing elements).
2. Pass exact `1 / D` as a 4-byte device buffer argument (never a host scalar literal or captured constant that the compiler can fold back into source text), and keep the exact `FP32 variance -> rsqrt -> BF16 cast -> BF16 weight multiply` order.
3. Verify the compiled graph genuinely consumes the runtime buffer via a **live-factor perturbation test** (changing the buffer value must alter downstream K cache and logits).
4. Ensure ordinary teardown releases both the 4-byte factor buffer and any compiled-graph closure references cleanly.

## Verification & Falsifier
- **Same-input compiler drift check:** Run identical real activations through (a) the compiled static mean, (b) the ordered reference, and (c) explicit calculation using the 7-digit truncated hex constant (`0x39fffffe`); matching (a) to (c) confirms decimal-serialization truncation.
- **Live-factor consumption challenge:** Perturb the 4-byte runtime factor buffer in the compiled graph and verify non-zero deltas in downstream K cache (`> 0` elements) and logits (proves the compiler did not constant-fold it away).
- **Paired latency & leak check:** Run full paired A/B latency suites (checking 95% CI upper bound `< 1.0`) and verify active/cached memory counts return to baseline after close.

## Pitfalls
- **Version-specific precondition:** Newer or fixed compiler builds serialize FP32 constants accurately (`0` same-input drift), making the runtime buffer workaround unnecessary overhead.
- **Diagnostic graph cuts perturb fusion:** Inserting debug taps or slicing a compiled graph to inspect intermediate norms can change the compiler's fusion boundaries and mask or fabricate the bug; always verify on the uncut graph too.
- **Parity != speedup:** Fixing constant truncation restores numerical correctness, not kernel speed; never infer a prefill latency gain from a quality fix.
