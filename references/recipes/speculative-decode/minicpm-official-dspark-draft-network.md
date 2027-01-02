---
id: minicpm-official-dspark-draft-network
op: speculative.draft
technique: hidden-state-conditioned-block-drafting
bottleneck: scheduling
hardware: GPU (architecture-agnostic)
regime: block speculative decoding using a lightweight hidden-state-conditioned draft network (MTP / EAGLE-class)
verdict: CONDITIONAL
effect: Matching the drafter's trained attention mask, tapped target hidden-state layers, shared embeddings/head, and proposal-slot layout is mandatory for high token acceptance and positive net speculative speedup.
model-scope: autoregressive decoders paired with hidden-state-conditioned block draft networks
preconditions: Draft weights are trained against specific target-model hidden-state tap indices, embedding/output-head sharing, and attention mask topology; target verify cost per additional token is low enough that `E[accepted] * T_step(1) > T_draft + T_verify(L)`.
failure-modes: Applying a standard causal attention mask to a draft block trained with a non-causal/block mask collapses acceptance rate; tapping wrong target layers or misaligning proposal slots degrades draft distribution and causes net slowdown.
---

## Hardware & Mathematical Mechanism

Hidden-state-conditioned block drafters propose `K` candidate tokens in parallel or shallow recurrence using features tapped from the target model's forward pass. Net decode speedup is governed by expected accepted tokens `E[tau]` and total cycle overhead:

```text
Speedup = (E[tau] * T_target(M=1)) / (T_draft(K) + T_target_verify(M=K+1))
```

Because `T_target_verify(M=K+1)` sits near `T_target(M=1)` in the memory-bandwidth-bound decode regime, end-to-end speedup is dominated by `E[tau]` (acceptance rate). Hidden-state-conditioned block drafters exhibit extreme sensitivity to structural contract fidelity:
- **Attention mask topology:** Parallel block drafters are frequently trained with bidirectional or custom block-diagonal masks across proposal slots rather than a strictly causal lower-triangular mask. Imposing a causal mask at inference time breaks the draft distribution and collapses `E[tau]`.
- **Feature tap & weight-sharing contract:** Exact target layer indices (pre-norm vs post-norm hidden states), token-embedding tying, `lm_head` weight sharing, and proposal-slot positional encodings directly determine logit alignment with the target verifier.

## Actionable Rule

1. Inspect the draft checkpoint architecture and training config before wiring inference kernels: verify exact tapped target layer indices, pre-/post-norm tap point, embedding/`lm_head` tying, proposal slot count, and attention mask pattern.
2. Never default to a causal attention mask on a block drafter trained without one.
3. Measure both mean accepted length `E[tau]` and full cycle time `T_draft + T_verify(K+1)` against unassisted `M=1` decode before enabling speculation.

## Verification & Falsifier

- Compare draft top-1/top-k agreement and mean accepted tokens per verify step (`E[tau]`) against the reference drafter implementation on identical prompts.
- Verify exact target-model output equivalence (greedy token identity or lossless rejection-sampling distribution parity).
- Falsifier: if `E[tau] * T_target(1) <= T_draft + T_target_verify(K+1)` (especially if `E[tau]` drops near `1.0` after a mask or tap-layer change), the drafter contract is misaligned or draft overhead exceeds the verification amortization budget.

## Pitfalls

- A drafter that passes unit shape checks with a wrong attention mask or off-by-one target layer tap still produces syntactically valid tokens under target verification (because rejection sampling preserves correctness), silently turning a speedup into a net latency regression.
- Always account for draft KV-cache maintenance and rejection-rollback overhead inside `T_draft`.
