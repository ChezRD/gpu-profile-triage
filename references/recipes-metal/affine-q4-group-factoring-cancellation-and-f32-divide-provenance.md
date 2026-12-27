# `affine-q4-group-factoring-cancellation-and-f32-divide-provenance`

- **Op:** `gemm.projection`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `metal`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Algebraic factoring of affine Q4 scale/bias (`s*sum(x*q) + b*sum(x)`) amplifies relative dot-product error by >285,000x under catastrophic cancellation (`s*q + b ~ 1.49e-7`), while inline `half->float` provenance shifts `precise::divide` rounding on 1,248/16,384 values and 8-lane GEMV reduction loses long-K (`K=65537`) cancellation terms.

## Mechanism & Math
Three floating-point non-associativity traps break parity even when every intermediate accumulator is FP32:
1. **Affine Scale/Bias Factoring Cancellation:** Over $\mathbb{R}$, $\sum_i x_i(s q_i + b) = s \sum_i x_i q_i + b \sum_i x_i$. In IEEE-754 `float32`, when $s q_i$ and $b$ have opposite signs and nearly cancel (e.g., $w_i = s q_i + b \approx 1.49 \times 10^{-7}$), per-element dequantization preserves 24 mantissa bits of the residual, whereas factoring computes two large sums ($\pm 10^3$) and subtracts them—destroying mantissa precision (`6/72` cancellation cases failed).
2. **Inline Half-Promotion Provenance in Division:** Passing `half`-origin values promoted inline into `precise 32-bit float divide(a, b)` produced `1,248/16,384` rounding differences from RNE/RTZ compared to identical bit values read from evaluated `float` buffers, and subsequent narrowing to `half` masked all `1,248` FP32 discrepancies.
3. **Lane Reduction Topology under Cancellation:** At `K=65537`, an 8-lane strided FP32 GEMV reduction failed precision gates where adjacent-K pairing passed (`108/108`), proving accumulator width alone cannot rescue strided cancellation.

## Actionable Rule
1. Treat group-factored affine Q4 dot products (`s * dot(x, q) + b * sum(x)`) as a distinct numerical candidate from per-element dequantization (`sum(x * (s*q + b))`); test explicitly against near-cancelling `(s, b)` adversarial inputs before adopting factoring.
2. Never validate FP32 arithmetic parity after narrowing outputs back to `half`/`bf16`; audit the full FP32 values and compare inline promotion vs evaluated FP32 buffers.
3. Include an adversarial cancellation stress test (`K = 65537` with large cancelling pairs) in GEMV numerical test suites.

## Verification & Falsifier
- **Empirical probe:** For `s = 0.03125`, `q = 8`, `b = -0.25 + 1.490116119e-7`, per-element dequant error vs FP64 was `7.492e-11` (`rel = 7.507e-8`) while factored error jumped to `2.141e-5` (`rel = 2.145e-2`, **285,700× worse**).
- **Falsifier:** Run the adversarial cancellation `(s, q, b)` test (`|s*q + b| < 1e-6 * |b|`) and `K=65537` alternating-sum test against FP64; reject if `rel_err > 1e-4`.

## Pitfalls
- Relying on algebraic identities in $\mathbb{R}$ (`factor(s, b)`) or half-casted output comparisons to certify FP32 kernel equivalence.
