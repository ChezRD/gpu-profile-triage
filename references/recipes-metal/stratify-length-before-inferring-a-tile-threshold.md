---
id: stratify-length-before-inferring-a-tile-threshold
op: e2e.pipeline
technique: discrete-tile-stratified-benchmark-design
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M4-class); GPU (architecture-agnostic)
regime: batch-1 variable-length requests scheduled in discrete 128-token tiles across heterogeneous input domains
verdict: CONDITIONAL
effect: Stratifying by actual discrete tile count (7, 8, and 15 tiles) revealed a smooth 3.17% / 4.80% / 13.06% reduction, refuting a false step-jump artifact at 1,024 tokens caused by coarse band labels hiding length gaps (810-854 vs 1832-1878).
model-scope: any variable-length sequence model with discrete tile-based scheduling or prefill chunking
preconditions: Kernel or scheduler latency depends on a discrete tile count ceil(tokens / tile_width); evaluation cases span multiple input lengths and content domains
failure-modes: Grouping by coarse power-of-two labels (512-1023 vs 1024-2047) when actual samples cluster far from the boundary fabricates discontinuous threshold jumps; confounding input domain with prompt length attributes domain variance to sequence length; pooling incomplete experimental blocks biases trend estimates
---

## Hardware & Mathematical Mechanism
When a GPU runtime schedules prefill or attention in fixed token tiles of width $W$ (e.g., $W = 128$), execution cost is a step function of the discrete tile count:
$$N_{\text{tiles}} = \left\lceil \frac{L_{\text{formatted}}}{W} \right\rceil$$
Evaluating performance across coarse nominal length buckets (`512-1023` vs `1024-2047`) fails whenever the underlying sample lengths cluster away from the boundary—for example, actual formatted lengths of `810-854` tokens (`7` tiles) versus `1832-1878` tokens (`15` tiles), with all long samples drawn from a single domain. Comparing those two bands produces an apparent discontinuity at `1,024` tokens that is purely a sampling gap plus domain confound.

Re-sampling directly on the true scheduling variable $N_{\text{tiles}} = \lceil L / 128 \rceil$ with domain-matched prompts—including the boundary-adjacent `8`-tile band (`970-1018` tokens)—measured request-time reductions of `3.17%` (`7` tiles), `4.80%` (`8` tiles), and `13.06%` (`15` tiles), refuting any discontinuous jump at `1,024` tokens.

## Actionable Rule
1. Always log exact **post-formatting** token counts $L_{\text{formatted}}$ (including chat templates and special tokens) rather than raw input character or unformatted word counts.
2. Stratify measurements directly by the physical scheduling unit $N_{\text{tiles}} = \lceil L_{\text{formatted}} / W \rceil$, sampling tightly on **both sides** of any hypothesized tile or chunk threshold (`N` vs `N+1` tiles).
3. Cross-balance input domains within every length stratum so domain complexity never confounds sequence length, and calibrate the measurement noise floor separately per stratum.
4. Interleave baseline and candidate in counterbalanced `AB/BA` blocks, and report incomplete blocks (e.g., `3/5` completed blocks at `11` tiles) separately rather than merging them into full-block curves.

## Verification & Falsifier
- Plot achieved latency delta against exact $N_{\text{tiles}}$ with min/max token counts per bin printed explicitly.
- Falsifier: if a claimed discontinuity at threshold $T$ disappears once bins `[T - W + 1, T]` and `[T + 1, T + W]` are populated with domain-matched samples, the threshold claim was a binning artifact.

## Pitfalls
- Treating nominal bin labels (`512-1023`, `1024-2047`) as uniform length coverage hides massive interior gaps (`854` to `1832` tokens).
- Conflating a measured monotonic trend across tile counts with a specific hardware root cause without isolating component ceilings leads to misattributed optimizations.
- Tile width, memory pressure, and input length distributions shift across architectures; re-verify stratification boundaries on each new GPU target.
