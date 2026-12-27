---
id: gdn-prefill-consumer-region-beyond-recurrence
op: linear_attention.prefill
technique: full-consumer-region-fusion-and-gate-contract
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5) / BF16 GPUs
regime: no-cache prefill of Gated DeltaNet (GDN) linear-attention layers
verdict: CONDITIONAL
effect: Fusing GDN prefill must encompass the full consumer region (causal depthwise conv, gate/beta derivation, recurrence with FP32 zero state, and gated normalization) while preserving exact gate-derivation arithmetic order to maintain numerical parity.
model-scope: hybrid linear-attention (Gated DeltaNet / GDN) + full-attention decoders
preconditions: Zero-initial-state (no-cache) prefill path; fixed channel geometry (e.g. 8192-channel causal conv indexing); reference FP32 zero state and gated-normalization contract verified.
failure-modes: Specializing only the recurrence kernel while leaving causal convolution and gated normalization split leaves memory-traffic fusion unrealized; substituting an algebraically equivalent gate/beta formula alters BF16/FP32 rounding and breaks downstream parity.
---

## Hardware & Mathematical Mechanism

A Gated DeltaNet (GDN) block's prefill datapath forms a single tightly coupled consumer chain:

```text
x -> causal_conv1d(zero_init) -> gate/beta derivation (g, beta) -> chunked recurrence (S_0 = 0 in FP32) -> gated_RMSNorm
```

Two coupled architectural constraints govern specialization:
1. **Whole-region fusion boundary:** Treating the recurrence in isolation forces intermediate materialization of the causal convolution outputs (e.g., `8192`-channel wide tensors on the no-cache prefill path) and the unnormalized recurrent outputs back to global memory. Fusing the causal convolution, recurrence, and gated normalization as a single consumer region keeps intermediates in on-chip registers/SMEM.
2. **Exact gate-derivation numerical contract:** The scalar/vector decay `g` and update rate `beta` enter the recurrent state transition multiplicatively across every token in the prompt (`S_t = exp(g_t) * S_{t-1} + ...`). Replacing the reference `(g, beta)` derivation with a mathematically equivalent but differently ordered floating-point expression (different cast boundary, `softplus` threshold, or log/exp ordering) introduces small per-step rounding errors that compound exponentially across sequence length.

## Actionable Rule

1. Scope GDN prefill fusion to the full consumer region: no-cache causal convolution (with explicit zero-padding and exact channel indexing), `(g, beta)` computation, `FP32` zero-initialized recurrence, and gated output normalization.
2. Preserve the exact operation and cast ordering of the reference `(g, beta)` derivation and gated normalization rather than substituting a generic formula with the same symbolic name.
3. Explicitly initialize the prefill recurrent state `S_0 = 0` in `FP32` to prevent low-precision accumulation drift across the initial chunk.

## Verification & Falsifier

- Verify bit-level or bounded-ULP parity of `(g, beta)`, final recurrent state `S_T`, and normalized output tensor against an unfused `FP32`/`FP64` reference across multi-chunk prompt lengths (`512`, `4K`, `16K`).
- Measure global memory read/write traffic reduction across the fused consumer region via hardware profiler counters.
- Falsifier: if final state `S_T` error grows monotonically with prompt length despite exact recurrence arithmetic, the `(g, beta)` cast/operation ordering or causal-conv padding diverges from the reference contract.

## Pitfalls

- No-cache prefill kernels with hardcoded zero-state assumptions and fixed channel strides (`8192`) must never be dispatched onto cached continuation prefills where `S_0 != 0` or prior convolution history exists.
- An algebraically identical `softplus`/`exp`/`sigmoid` rewrite in `BF16` is not numerically interchangeable inside a recurrent loop.
