# `prefill-kernel-parity-shifts-speculative-acceptance`

- **Op:** `e2e.verification`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Prefill kernels that pass `cosine = 1.000000000000` (`rel-L2 ~8e-8`) and 66/66 greedy token parity still measurably shift downstream speculative edit-decode throughput (`-4.4%`, `244/298 -> 242/302` drafts accepted) via continuous prompt-state LSBs; speculative verify must also pass SHA-256 `off == verify` logit equality.

## Mechanism & Math
Two subtle verification blind spots affect speculative decoding pipelines:
1. **Prefill-to-Draft Continuous LSB Coupling:** Hidden-state-conditioned or block-diffusion drafters read continuous prompt KV / hidden-state activations rather than discrete token IDs. A fused prefill kernel with `rel-L2 ~ 8e-8` (`cosine = 1.000000000000`) and `0` greedy token flips perturbs borderline token-probability margins (`22.3%` of vocab rows shift `> 1e-4` in continuous probability under `1e-4` logit noise in empirical verification), reproducibly shifting fixed-continuation speculative acceptance (`244/298 -> 242/302`, `-4.4%` edit decode `729 -> 698 tok/s`).
2. **Verify-Column Drift vs `T=1`:** Conversely, multi-token verify (`T=2..8`) can silently diverge from `T=1` decode (`tokens 28..152`) when batched verify kernels alter K-reduction order or skip rollback alignment. Enforcing identical per-column reduction order across `T=1..8` with paired-column weight sharing (so `T=2` reads one weight tile for two columns at `1.024–1.130×` of `T=1`) achieves bit-exact SHA-256 logit parity (`off == draft == full`) across all verify windows.

## Actionable Rule
1. Never gate prefill-kernel merges solely on operator cosine + greedy text match; include a **fixed-continuation speculative decode suite** (prose + code + edit workloads) measuring `(accepted/drafted, tok/s)` before shipping.
2. Require a **bit-exact SHA-256 full-vocab logit gate** comparing `verify(T=1..8)` against `decode(T=1)` across 40+ verify windows before enabling any speculative verify fast path.

## Verification & Falsifier
- **Empirical probe:** `1e-4` continuous logit perturbation yielded `mean_cos = 0.999999998754` and `0/300` greedy argmax flips yet shifted `67/300` (`22.3%`) top-1 continuous probabilities by `> 1e-4`.
- **Falsifier:** Run paired `off` vs `speculative` greedy generation on `T=24` and `T=2048` prompts (200+ tokens) and require `SHA256(logits_off) == SHA256(logits_spec)` at every accepted boundary.

## Pitfalls
- Reporting a `2×` prefill win from a new fused kernel without noticing a `-4%` regression on downstream speculative coding/edit workloads.
