# `speculative-block-diffusion-kv-conditioning`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Generating an $M$-token draft block in one parallel bidirectional diffusion pass conditioned via target hidden-state K/V injection (and input-dependent gated path reduction on hyper-connection residuals, `65K` vs `67M` params) eliminates $M-1$ sequential draft launches and achieves `4.5–5.5×` greedy speedup.

## Mechanism & Math
Autoregressive drafters execute $K$ sequential small-batch (`M=1`) forward passes per round, remaining launch- and DRAM-weight-bandwidth-bound on modern GPUs (`2–2.5×` speedup ceiling). Parallel block-diffusion drafting maps `[anchor_token, MASK_1, ..., MASK_{B-1}]` in **one** shallow transformer forward (`5–8` layers) using bidirectional intra-block attention plus causal attention to target context features.

Key hardware & architectural levers:
1. **Persistent Target-Feature K/V Injection:** Concatenate hidden states from uniformly sampled target layers (`~5–9` layers), project once, and inject them directly into the K/V projections of every draft layer (`K = [F_ctx W_K^t; x_t W_K^d; X_mask W_K^d]`). Separating target-context projections ($W_{K,V}^t$) from draft-block projections ($W_{K,V}^d$) prevents representational bottlenecking while keeping draft K/V cached across steps.
2. **Gated Residual Collapse Alignment:** On multi-stream hyper-connection targets (`m` parallel residual paths), replacing a dense static linear reducer (`m*d -> d`, `~67M` params) with an input-dependent per-path sigmoid gate (`x_norm = RMSNorm(vec(H)); alpha = sigma(W_f x_norm + b); y = sum_j alpha_j H_j`, `~65K` params initialized from target collapse weights) aligns the draft conditioning subspace to the target LM head with `1000×` fewer reducer parameters.

## Actionable Rule
1. Prefer single-pass parallel block-diffusion drafting (`B=16` default block) over $K$-step autoregressive drafting on GPU-resident targets where `M=16` verification sits below the compute ridge.
2. Cache projected target hidden-state K/V features across rounds so each draft pass computes attention queries/keys/values only for the `B` block tokens.
3. On multi-path residual architectures, use input-dependent per-path sigmoid gating initialized from target head weights instead of a dense `m*d -> d` linear reducer.

## Verification & Falsifier
- **Evidence:** On 4B–30B-A3B dense and MoE targets, parallel block diffusion achieves `4.6–5.5×` greedy speedup (`6.5–8.0` $\tau$), outperforming sequential tree drafting (`~2.5×`) by `>2×`; heterogeneous layer-wise K/V injection adds `+14.7–15.5%` acceptance length and `+8.1–10.6%` wall-clock over shared static FC injection.
- **Falsifier:** If `M=16` parallel block drafting pushes target verification past an occupancy/MoE-union cliff or context exceeds draft training horizon without long-context adaptation, fall back to smaller `B` or hierarchical KV .

## Pitfalls
- Training block drafters on uniform block positions rather than randomly sampled clean anchor tokens mismatches inference (where position 0 is always a verified clean token).
- Deploying a short-context-trained (`4K`) block drafter at `16K–32K` without long-context fine-tuning degrades $\tau$ by `~35–50%` (`5.27 -> 2.09` at `32K`).
