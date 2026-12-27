---
id: shape-scoped-fast-path-ships-stock-fallback
op: e2e.pipeline
technique: dispatch-predicate-set
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: specialized prefill and MoE fast-path kernels guarded by explicit runtime predicate sets with generic fallback
verdict: CONDITIONAL
effect: Enumerating every mathematical and hardware precondition as an explicit fail-closed dispatch predicate (routing all misses to the generic baseline kernel) preserves bit-exact correctness across decode/verify graphs while scoping specialized prefill attention, GDN, and MoE kernels safely per GPU architecture.
model-scope: hybrid linear-attention (GDN) + full-attention decoder, or MoE
preconditions: every correctness assumption of the specialized kernel (mask absence, cache state, dtype, batch size, sequence-length bounds, head dimension, padding policy, target GPU SKU, and weight/parameter buffer identity) is explicitly enumerated and checked at dispatch
failure-modes: matching only output tensor shapes to authorize a specialized kernel; omitting mask, left-padding, sliding-window, or cache-length predicates (causing silent numerical corruption on non-standard requests); shipping a specialized path without a verified generic fallback
---

## Hardware & Mathematical Mechanism
High-performance specialized GPU kernels achieve their speedup by eliminating dynamic branches, padding checks, arbitrary masking, and non-standard strides from inner loops. Every deleted check corresponds to an implicit mathematical invariant $P_1 \land P_2 \land \dots \land P_k$ required for soundness:
- **Specialized linear-attention prefill:** `no_mask && no_cache && eval_mode && B == 1 && dtype == BF16 && 2 <= L <= 4096 && default_gpu_device`.
- **Specialized full-attention prefill:** `window == 0 && dtype == BF16 && head_dim == 128 && no_left_padding && num_queries >= 32`.
- **Specialized MoE prefill combine/glue:** explicit shape, routing, and dtype predicates leaving decode/verify graphs byte-identical.

Treating the fallback predicate conjunction $\bigwedge_i P_i$ as the formal specification of kernel support—and selecting the installed kernel frontier per target GPU architecture while validating weight/parameter buffer identity—ensures that unsupported shapes, masks, or dynamic decode states fail closed to the generic kernel rather than silently computing wrong results.

## Actionable Rule
1. Ship the generic fallback path as a mandatory co-design with every shape-scoped fast kernel—never as an afterthought.
2. Enumerate every correctness assumption (masking, sliding window, cache state, left-padding, batch size, sequence bounds, head dimension, dtype, device/SKU) into a single explicit dispatch predicate evaluated before launch; route every miss to the generic baseline.
3. Never reuse a specialized kernel on a new model architecture solely because the final tensor shape matches.

## Verification & Falsifier
- Construct unit tests covering each individual predicate boundary (e.g., `L = 1`, `L = 4097`, non-empty cache, non-zero window, left padding, mask present) and assert that every boundary miss routes cleanly to the generic fallback with exact parity.
- Verify that decode/verify execution graphs remain byte-identical when a prefill-scoped fast path is enabled.

## Pitfalls
- Relying on implicit caller conventions ("prefill never has left padding") instead of asserting the predicate at the dispatch seam.
- Sharing chip-specific tile/register frontiers across GPU generations without SKU-gated dispatch selection.
