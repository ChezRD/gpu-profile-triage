---
id: minicpm-prefill-last-position-head
op: gemm.projection
technique: last-token-lm-head-slicing
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (16 GiB unified memory)
regime: autoregressive prefill (T >> 1) when only the next-token logits at position T-1 are consumed
verdict: CONDITIONAL
effect: Slicing the final hidden state from [T, H] to [1, H] before the vocabulary LM head eliminates (T-1)/T of LM-head FLOPs and giant [T, V] logit buffer allocations/writes once all decoder layers and KV-cache updates complete
model-scope: any autoregressive decoder (dense or MoE)
preconditions: inference consumes only the last prompt position's logits (standard greedy/sampled generation); all decoder layers, final norm, and KV-cache writes finish before slicing
failure-modes: applying last-position slicing to workloads requiring multi-position logits (prompt perplexity/scoring, teacher forcing, multi-token speculative verification); assuming [1, H] @ W_lm^T is bitwise-identical to row T-1 of [T, H] @ W_lm^T despite the M=T -> M=1 GEMM tiling change
---

## Hardware & Mathematical Mechanism

For a prompt of length $T$, hidden size $H$, and vocabulary size $V$ (often `V = 64K..256K`), projecting every prefill hidden state through the LM head $Y = X W_{\text{lm}}^T$ performs $2 T H V$ FLOPs and writes a `[T, V]` logit tensor of $2 T V$ bytes in FP16/BF16 (e.g. `T = 2048, V = 150,000` allocates and writes `~614 MB` of logits, risking severe unified-memory pressure on 16 GiB devices).

In standard autoregressive generation, positions $0 \dots T-2$ are discarded immediately after prefill. Because the LM head is purely row-local (no cross-token interaction once the final transformer block and KV-cache updates have completed), slicing $X_{T-1:T} \in \mathbb{R}^{1 \times H}$ before the final normalization/projection cuts LM-head FLOPs by $T\times$ and reduces output memory from $2 T V$ bytes to $2 V$ bytes (sub-megabyte).

## Actionable Rule

- Complete every decoder layer and all KV-cache updates over all $T$ positions first.
- Slice only the last token row `h_last = h[:, -1:, :]` before applying the vocabulary projection `h_last @ W_lm^T` whenever downstream sampling consumes only the final logit row.
- Gate this path off automatically for prompt-logprob scoring, teacher forcing, loss computation, or multi-token speculative verification that reads multiple logit rows.

## Verification & Falsifier

- Compare the last-position logit vector (max-abs error, cosine similarity, top-1/top-k agreement) and first generated decode token between full-`[T, V]` projection and sliced-`[1, V]` projection on both short and long prompts.
- Measure TTFT and peak unified-memory allocation delta; confirm elimination of the `[T, V]` logit buffer.

## Pitfalls

- Shrinking LM-head `M` from `T` to `1` switches the GPU from a compute-tiled GEMM to a GEMV/split-K kernel, which can shift floating-point rounding by a few ULPs relative to row `T-1` of the full `[T, V]` projection — keep LM-head shape matched (`M = 1` on both arms) when running bit-exact trunk parity tests.
- Never slice before the final layer or KV-cache append; every transformer block must still populate K/V states for all `0..T-1` tokens.
