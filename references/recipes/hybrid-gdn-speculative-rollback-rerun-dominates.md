---
id: hybrid-gdn-speculative-rollback-rerun-dominates
op: e2e.pipeline
technique: recurrent-state-checkpointing
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (16 GiB)
regime: greedy speculative decode (B=1, 7 proposals / 8-row verify, 2K-8K context) over a hybrid recurrent target (24 GDN + 8 full-attention layers)
verdict: CONDITIONAL
effect: Rollback consumes 38.3-38.5% of total decode round wall time (78.8-82.0 ms of 205.9-213.0 ms), of which 99.9% (77.8-81.5 ms) is re-executing kept rows to reconstruct discarded intermediate recurrent states on 85-95% of rounds; retaining per-row recurrent states (~50 MB for 8 rows) removes the dominant secondary cost (counterfactual -32.6% to -35.9% round time).
model-scope: speculative decoding over hybrid linear-attention (GDN/SSM/conv) + full-attention decoders
preconditions: partial draft acceptance is the common case (85-95% of rounds); default recurrent cache retains only the final step's state; unified/device memory has ~50 MB headroom to store intermediate per-row recurrent states during verification
failure-modes: treating synchronized section timings as admitted end-to-end savings without paired unsynchronized measurement; chasing KV-cache bandwidth at 2K-8K context where round wall grows only 3.5%; attributing all of 8-row verify latency solely to linear projections while ignoring recurrence and attention cost
---

## Hardware & Mathematical Mechanism
In standard Transformer KV caches, rolling back from $K+1$ verified tokens to $a < K+1$ accepted tokens is an $O(1)$ metadata pointer trim (`kv_len -= K + 1 - a`). In hybrid recurrent architectures (Gated DeltaNet, SSM, causal short-conv), the recurrent state $S_t$ is updated in-place across the $K+1$ verification tokens and only the final state $S_{t_0 + K + 1}$ is saved. When partial acceptance occurs ($a < K+1$), the runtime must restore the pre-verify snapshot $S_{t_0}$ and **re-run all $a$ kept rows through every layer** solely to rebuild $S_{t_0 + a}$—work the verification forward pass already computed and discarded.

Sectioned GPU timing on a 24-GDN + 8-attention 4B target (`7` proposals, `8`-row verify, mean acceptance `2.05` at 2K / `3.63` at 8K, partial-acceptance rollback firing on `95%` / `85%` of rounds):

| Decode Round Component | 2K Context | 8K Context |
|---|---:|---:|
| 8-row target verify (projections + GDN + attn) | 101.90 ms (49.50%) | 107.49 ms (50.45%) |
| Rollback total | 78.76 ms (38.26%) | 81.96 ms (38.47%) |
| — of which kept-rows recompute | 77.78 ms (98.8% of rollback) | 81.50 ms (99.4% of rollback) |
| — of which snapshot restore + KV trim | 0.072 ms | 0.090 ms |
| Sequential draft head (7 serial steps) | 12.25 ms (5.95%) | 12.37 ms (5.80%) |
| Draft backbone (5 layers) | 11.60 ms (5.63%) | 11.45 ms (5.37%) |
| Host synchronization / launch gaps | <= 0.65% | <= 0.65% |
| **Median round wall** | **205.86 ms** | **213.03 ms** |

Notice that context growth from `2K -> 8K` increased round latency by only `3.5%`, and host gaps were $\le 0.65\%$: the pipeline is solidly GPU-bound, dominated first by 8-row verify (`~50%`) and second by redundant rollback recomputation (`~38.4%`). Materializing per-row intermediate GDN/conv states during the verify pass (roughly `~50 MB` across 24 layers for 8 rows) converts rollback from an $O(a \cdot L)$ full recompute into an $O(1)$ slice copy, giving a counterfactual round reduction of `205.9 -> 132.0 ms (-35.9%)` at 2K and `213.0 -> 143.6 ms (-32.6%)` at 8K.

## Actionable Rule
1. Profile speculative decode on any hybrid recurrent target by explicitly separating rollback into `snapshot_restore + kv_trim` versus `kept_rows_recompute`, and record the partial-acceptance rollback frequency.
2. When recompute dominates rollback, modify the verification forward pass to emit and retain per-row intermediate recurrent/conv states for all $K+1$ verified positions, then index state slot `a - 1` on rollback instead of re-running accepted tokens.
3. Decompose the remaining 8-row verify latency into linear projections, GDN recurrence, and full attention before estimating projection-batching headroom.

## Verification & Falsifier
- Measure unsynchronized end-to-end paired TPOT (removing profiling sync boundaries used during sectioning) before claiming a realized speedup, because synchronization barriers perturb command-buffer overlap.
- Verify bit-exact equivalence between indexed per-row recurrent states and re-executed kept-row states across all partial-acceptance counts $a \in \{1, \dots, K\}$.

## Pitfalls
- Assuming speculative rollback is cheap (`< 0.1 ms`) by analogy with pure-attention KV-cache models.
- Optimizing draft-model layers (`~5.5%` share) or KV-cache reads (`+3.5%` from 2K to 8K) while ignoring a `38%` redundant recompute term.
