# `reference-gated-numerics-and-cross-stage-noise-floor`

- **Op:** `e2e.verification`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `any`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Gating quantized or fused kernels against an independent CPU/FP64 reference via cosine + max-delta + bimodal switch exclusion, paired with bitwise `graph == eager` parity and closed-loop seed noise-floor bracketing, catches silent softmax/quantization drift before benchmarking.

## Mechanism & Math
Benchmarking an attention or quantization optimization before numerical verification wastes effort on broken shortcuts (e.g., fixed-scale INT8 softmax `round(p*127)` passing `N_CTX=32` while failing `4K+`, or rotated KV without K-mean removal passing random Gaussian tensors while collapsing on biased real checkpoints). Enforce a 4-tier numeric gate before timing:
1. **Independent Oracle Gate**: Compare kernel/model outputs on realistic multi-length inputs (`short + mid + long` + biased-channel inputs, never pure zero-mean unit-variance Gaussian alone!) against an independent CPU/FP64 reference (`cos >= 0.9999`, `max|delta| <= eps`, excluding bimodal discrete switches within `|v - center| < tau` and counting ambiguous samples `<= max_ambiguous`).
2. **Graph == Eager Bitwise Identity**: Require captured CUDA Graph execution and eager execution to produce `0` differing bits across all gate inputs (catches uninitialized scratch, stale stream views, and graph-baked stride assumptions).
3. **Bitwise Regression Pin**: Arithmetic-preserving refactors must match the prior release's gate tensors bit-for-bit (`0` diffs).
4. **Noise-Floor Bracket**: Any numeric-changing optimization (quantization, approximate `exp2`, tile reordering) must have divergence against the reference $\le$ the distance between two reference random seeds on the downstream task.

## Actionable Rule
Run the 4-tier gate (`CPU/FP64` realistic-distribution differential + `graph == eager` bitwise check + prior-build bitwise check + seed noise-floor check) as an automated pre-benchmark step; abort immediately on failure before running `nsys`/`ncu` sweeps.

## Verification & Falsifier
- Validated across 11 models and 228 bitwise-pinned outputs using CPU/FP64 differential + graph-vs-eager bitwise identity gates.
- **Probe 3A & 3B** demonstrated why unit-Gaussian short tests fail as falsifiers: `INT8 P` looks fine at `N=32` yet loses `100%` mass at `64K`, and Hadamard rotation looks fine on zero-mean `N(0,1)` K yet explodes `22.7×` KL on biased K.

## Pitfalls
- Comparing only mean cosine similarity masks single-channel outliers and discrete mode flips; always check `max|delta|` per dimension and test bimodal/discrete outputs separately.
