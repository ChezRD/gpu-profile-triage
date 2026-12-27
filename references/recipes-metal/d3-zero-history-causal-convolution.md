---
id: d3-zero-history-causal-convolution
op: gdn.recurrent
technique: zero-history-prefill-causal-conv-fusion
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (BF16 compute / FP32 accumulation; generalizes to any GPU)
regime: causal depthwise 1D convolution (kernel width d=3..4) on fresh zero-history prompts vs stateful continuation/decode
verdict: CONDITIONAL
effect: Fusing a zero-history causal depthwise convolution eliminates state-buffer read/concat overhead on fresh prompt prefill, but cannot replace the stateful path whenever prior history rows exist (decode or chunked continuation).
model-scope: hybrid linear-attention (GDN / Mamba / SSM) + full-attention decoders
preconditions: prompt begins at position 0 with identically zero prior convolution state; filter taps are accumulated in exact reference order in FP32 before the final BF16 store
failure-modes: dispatching the zero-history kernel during stateful decode or multi-chunk prefill continuation (silently zeroes boundary taps); altering tap accumulation order or accumulating in BF16 (breaks numerical parity); failing boundary checks when sequence length L < filter width d
---

## Hardware & Mathematical Mechanism

A causal depthwise 1D convolution of kernel width $d$ over input sequence $x \in \mathbb{R}^{L \times C}$ with weights $w \in \mathbb{R}^{d \times C}$ computes:

$$y[t, c] = \sum_{k=0}^{d-1} w[k, c] \cdot \tilde{x}[t - (d - 1) + k, c]$$

where $\tilde{x}[\tau, c]$ equals the persisted rolling state $s[d - 1 + \tau, c]$ for $\tau < 0$ and $x[\tau, c]$ for $\tau \ge 0$.

- **Fresh prompt ($s \equiv 0$):** All negative-index terms vanish, removing the state concatenation tensor, extra memory copy, and boundary branch. A single fused kernel reads $x$ directly with implicit zero-padding for $t < d - 1$ and writes both $y$ and the tail state $s_{\text{next}} = x[L-(d-1):L]$.
- **Stateful decode or chunked prefill ($s \neq 0$):** The first $d - 1$ output rows require non-zero taps from $s$. Using a zero-history kernel corrupts positions $t \in [0, d-2]$ of every subsequent chunk or decode step.
- **Floating-point order sensitivity:** In BF16 (7 mantissa bits), accumulating the $d$ taps in BF16 or reversing tap summation order introduces rounding drift relative to the reference path. Accumulating all $d$ products in FP32 in the exact reference tap order (`k = 0 .. d-1`) and casting once to BF16 preserves parity.

## Actionable Rule

1. Dispatch the fused zero-history causal convolution strictly when `has_prior_state == false` (first chunk of a fresh prompt starting at offset 0).
2. Retain the stateful path (reading the saved $d-1$ history rows) for all autoregressive decode steps and all continuation chunks (`chunk_idx > 0`).
3. Accumulate filter taps in FP32 in the exact canonical tap order before performing a single BF16 store, and emit the updated trailing $d-1$ state rows (zero-padded on the left if $L < d-1$).

## Verification & Falsifier

- Differential parity test against an FP32/FP64 reference across:
  1. Short sequences with $L < d$ (e.g., $L = 1, 2$ for $d = 3, 4$) verifying both outputs and exported rolling state.
  2. Continuous prefill of length $L_1 + L_2$ vs. two-chunk prefill ($L_1$ zero-history followed by $L_2$ stateful), requiring exact bit-equality across the chunk boundary.
- Falsifier: if chunked execution differs from continuous execution at positions $L_1 \dots L_1 + d - 2$, either state export or stateful dispatch is broken.

## Pitfalls

- Forgetting to left-pad the exported rolling state with zeros when a fresh prompt has $L < d - 1$.
- Reversing the loop order over taps $k$ to simplify indexing, causing 1-ULP FP32-to-BF16 boundary flips on near-tie values.
- Routing prefix-cache hits (which carry non-zero cached convolution state) into the zero-history prefill fast path.
