# `gdn-algebraic-gate-factoring-and-decay-truncation`

- **Op:** `gdn.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Factoring cumulative decay gates out of the WY triangular inverse ($A = \Gamma A' \Gamma^{-1}$) plus additive FP32 transition accumulation and online head-wise decay truncation ($D_h < e^{-10}$) eliminates `>50%` of GDN context-parallel preprocessing overhead (`1.7x–3.1x` single-GPU, `4.8x` 8-GPU speedup).

## Mechanism & Math
In long-context chunked GDN (`16K–1M` tokens), splitting a sequence into $P$ partitions exposes sequence-level SM parallelism, but computing each partition's boundary summary $(\tilde{S}_{[l_i]}, M_{[l_i \leftarrow 1]})$ can consume `50.8%` of forward time. Three algebraic & algorithmic reductions eliminate that tax:
1. **Gate-factored WY inverse:** Writing $A_{[c]} = \Gamma_{[c]} A'_{[c]} \Gamma_{[c]}^{-1}$ where $A'_{[c]} = (I + \text{StrictLower}(B_{[c]} K_{[c]} K_{[c]}^T))^{-1}$ depends **only** on $(K, \beta)$, removing `exp(G_i - G_j)` from inside the triangular inversion and letting heads sharing $K$ reuse $K K^T$ cleanly.
2. **Additive FP32 transition update:** Instead of multiplying $M_{[j]} M_{[j-1 \leftarrow 1]}$ repeatedly in BF16 (which compounds rounding drift across long partitions), factor $M_{[c]} = \gamma_{[c],C} (I - K^T A' B K)$ and accumulate in FP32 accumulators via the additive update:
 $$M_{[j \leftarrow 1]} = M_{[j-1 \leftarrow 1]} - K_{[j]}^T A'_{[j]} B_{[j]} K_{[j]} M_{[j-1 \leftarrow 1]}.$$
3. **Decay-aware boundary truncation:** Compute per-head cumulative chunk decay $D_h(c-k+1, c) = \prod_{r=c-k+1}^c \gamma_{[r],C,h}$ online from log-decay sums and truncate zero-state boundary rollouts to the last $K_{c,h}$ chunks where $D_h < \text{TOL} = e^{-10}$ (observed `< 8K` tokens for `66.9%–80.7%` of GDN heads). Partition length $l_{\max}$ is selected at wave boundaries $l_{\max}^{(w)} \approx H \sum L_b / (w N_{\text{SM}})$ and enabled only when predicted partitioned latency beats unpartitioned execution.

## Actionable Rule
1. Factor $\Gamma_{[c]}$ outside the WY triangular solve ($A' = (I + \text{StrictLower}(B K K^T))^{-1}$) and accumulate partition transition matrices additively in FP32.
2. Compute per-head cumulative log-decay windows online before boundary-state preparation; for heads with $\sum \log \gamma < -10$ inside the preceding partition, truncate zero-state rollout to $K_{c,h}$ chunks rather than scanning the full partition.
3. Gate sequence-level partitioning on a wave-aligned latency model (`l_max` targeting integer multiples of `N_SM`) so extra summary prep never runs when batch $\times$ heads already saturate all SMs.

## Verification & Falsifier
- Empirical chunked-GDN benchmarks: `66.9%–80.7%` heads have `< 8K` decay window at `TOL=e^-10`; Dual/Auto-CP + algebraic factoring yields `1.7x–3.1x` single-GPU forward (`4.8x` 8-GPU) over baseline chunked GDN.
- Empirical measurement: Gate-factored `I + L'` maintains $\kappa = 1.63–2.05$ on standard chunks (`C=32/64`) vs `1.35–1.45` for `I + L`.
- **Falsifier:** If a synthetic or custom model has slow-decay heads ($\sum \log \gamma > -10$ across `> 50%` of heads) AND `batch * H >= 2 * N_SM`, disable sequence partitioning (`Auto-CP` selects $x_\emptyset$) and verify truncation error `< 1e-4` rel-L2 against un-truncated FP32 rollout.

## Pitfalls
- Hardcoding a static sequence-partition length hurts throughput when `batch * H` already fills GPU waves (unnecessary summary-prep overhead).
- Multiplying cumulative transition matrices `M` directly in BF16/FP16 instead of additive FP32 accumulation causes monotonic state error across deep partitions.
