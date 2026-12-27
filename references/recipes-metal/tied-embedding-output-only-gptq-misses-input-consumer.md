---
id: tied-embedding-output-only-gptq-misses-input-consumer
op: embedding+gemm.projection
technique: weight-only-hessian-quantization
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1 Pro, 14-core; mathematical mechanism is hardware-agnostic)
regime: autoregressive decode (B=1) on transformers with weight-tied input embedding and output lm_head under affine W6/g64 GPTQ
verdict: ANTI
effect: Calibrating a tied token embedding table with output-only GPTQ (Hessian built solely from final hidden states) halved lm_head output MSE (4.77e-4 -> 2.39e-4) while inflating input embedding-gather MSE by +47.7% (4.45e-4 -> 6.58e-4), degrading end-to-end greedy agreement below uncalibrated plain W6 (122/128 -> 121/128; B=4 62/64 -> 61/64 vs 127/128 and 64/64 at W8).
model-scope: dense transformers with weight-tied input embedding and output projection (`lm_head`) tables
preconditions: a single quantized weight matrix serves both discrete input row gathers (`E[id]`) and dense output matmuls (`h @ E^T`); GPTQ error-compensation Hessian observes only output hidden-state activations
failure-modes: using lm_head output MSE as a proxy for end-to-end fidelity on tied embeddings; assuming W8 tied-table parity transfers to W6; calibrating a shared matrix for one consumer while silently degrading its second consumer
---

## Hardware & Mathematical Mechanism

A weight-tied vocabulary table $E \in \mathbb{R}^{V \times d}$ serves two mathematically distinct operators with incompatible error geometries:

1. **Discrete input gather:** $x_0 = E_{t,:}$ selects single rows indexed by token IDs, where every coordinate $j \in [0, d)$ directly perturbs the initial residual stream proportional to token frequency $p(t)$ (diagonal / isotropic sensitivity across rows weighted by $p(t)$).
2. **Dense output projection:** $z = h_{\text{final}} E^\top$ projects final-layer hidden states onto vocabulary logits, governed by the hidden-state covariance Hessian $H_{\text{out}} = \frac{1}{N} \sum_i h_i h_i^\top$.

Standard output-only GPTQ minimizes $\text{tr}((E - \hat{E}) H_{\text{out}} (E - \hat{E})^\top)$ by shifting quantization error out of high-variance principal directions of $H_{\text{out}}$ into low-variance directions. Because input-embedding consumers do **not** align with $H_{\text{out}}$'s nullspace, error compensation that lowers `lm_head` MSE actively **increases** discrete row-gather distortion.

Measured on a dense transformer at affine W6, group size 64 (128x512 calibration, 16x512 held-out):

| Diagnostic metric | Plain affine W6 | Output-only GPTQ W6 | Direction |
|---|---:|---:|---|
| Body aggregate normalized output MSE | `4.2128e-4` | `2.0562e-4` | Better (-51.2%) |
| Tied `lm_head` normalized output MSE | `4.7742e-4` | `2.3915e-4` | Better (-49.9%) |
| Tied input gather normalized MSE | `4.4536e-4` | **`6.5800e-4`** | **Worse (+47.7%)** |
| Teacher-forced greedy agreement (W8 = 127/128) | 122/128 | **121/128** | **Worse** |
| Sequential B=4 agreement (W8 = 64/64) | 62/64 | **61/64** | **Worse** |

Every output-MSE metric improved dramatically while whole-model fidelity regressed below uncalibrated plain W6.

## Actionable Rule

1. Before running Hessian/error-feedback weight quantization (GPTQ/AWQ) on any shared or tied weight table, enumerate **every** consumer of that matrix.
2. For weight-tied `embed_tokens` / `lm_head` tables, either:
   - Construct a joint dual-consumer objective weighting both input-gather distortion and output-projection MSE,
   - Untie the tables if memory budget allows (e.g., keep input embedding in W8/BF16 while quantizing `lm_head`), or
   - Exclude the tied table from output-only GPTQ and keep it at higher precision (e.g., W8) or plain round-to-nearest quantization.
3. Never treat `lm_head` output MSE as an acceptance proxy; gate strictly on composed end-to-end token agreement and perplexity.

## Verification & Falsifier

- Log both `lm_head` projection MSE and token-weighted input-gather MSE on held-out sequences alongside end-to-end teacher-forced and batched greedy token agreement (plus a negative-control perturbation that confirms the evaluation harness convicts degraded numerics).
- Falsifier: if input-gather MSE rises while output projection MSE falls, output-only Hessian compensation is trading input accuracy for output accuracy and must be rejected or reformulated with a joint objective.

## Pitfalls

- Extrapolating W8 tied-embedding calibration success (`127/128`, `64/64`) down to W6 or W4 without re-checking input-gather error.
- Running performance A/B benchmarks on calibrated codes that use the exact same kernel execution path as plain W6 after quality already failed—calibration changes only weights/accuracy, not kernel speed.
- Assuming an untied `lm_head` suffers the same failure; output-only GPTQ remains valid when the weight matrix has strictly one consumer.
