---
id: spectree-cost-fit-and-draft-vocab-ceiling
op: decode.speculative-draft
technique: linear-round-cost-modeling-and-draft-vocab-uncapping
bottleneck: scheduling
hardware: GPU (architecture-agnostic)
regime: speculative tree decoding across varying draft tree sizes (nodes_per_round) and context lengths (4K, 16K, 64K)
verdict: WIN
effect: Fitting the linear round-time model t = a + b * nodes_per_rnd separates fixed dispatch/memory cost from per-node verification cost, and lifting an artificial 32K draft-vocabulary ceiling to full vocabulary improved decode throughput by +10.56% at 4K context.
model-scope: any autoregressive decoder using speculative draft trees or draft-model verification
preconditions: Speculative verification executes over a configurable tree node budget N_nodes and draft vocabulary subset size V_draft; round time and accepted token counts are measurable across context lengths.
failure-modes: Tuning tree width or depth heuristically without separating fixed vs marginal per-node cost; keeping an arbitrary draft vocabulary cap (e.g., 32,768 tokens) that truncates valid target tokens and depresses acceptance rate; validating defaults at a single short context length while regressing at 16K/64K.
---

## Hardware & Mathematical Mechanism

Speculative decoding throughput (tokens per second) is governed by the ratio of expected accepted tokens per round $\mathbb{E}[A(N_{\text{nodes}}, V_{\text{draft}})]$ to total round latency $t_{\text{round}}$:

$$\text{TPS} = \frac{\mathbb{E}[A(N_{\text{nodes}}, V_{\text{draft}})]}{t_{\text{round}}(N_{\text{nodes}})}, \qquad t_{\text{round}}(N_{\text{nodes}}) \approx a + b \cdot N_{\text{nodes}}$$

- **Fixed term $a$:** DRAM weight-streaming floor, graph/launch overhead, and fixed KV-cache scan cost independent of small tree widths (below the GPU compute ridge).
- **Slope $b$:** Marginal verification/draft cost per additional speculative tree node (attention score compute, activation traffic, and draft steps).

When $a$ dominates ($a \gg b \cdot N_{\text{nodes}}$), adding tree nodes is nearly free up to the compute-ridge knee, so optimization must target $a$ (weight quantization, KV bandwidth, graph autonomy) or widen the tree to raise $\mathbb{E}[A]$. When $b \cdot N_{\text{nodes}}$ dominates ($>20\%$ of $t_{\text{round}}$), tree pruning and marginal verify-kernel efficiency dominate.

Separately, truncating the draft vocabulary to a hardcoded subset (e.g., `32,768` out of `151,936+` tokens) clips probability mass on out-of-subset tokens, silently capping $\mathbb{E}[A]$ even when hardware can evaluate the full vocabulary head cheaply. Lifting a `32K` draft-vocabulary cap to full vocabulary yielded **`+10.56%`** throughput at `4K` context.

## Actionable Rule

1. Sweep `nodes_per_rnd` across the feasible range and fit $t_{\text{round}} = a + b \cdot N_{\text{nodes}}$ via least squares before tuning tree width/depth.
2. Focus kernel optimization on whichever term ($a$ or $b \cdot N_{\text{nodes}}$) contributes $>20\%$ of total round time.
3. Audit and remove hardcoded `draft_vocab` ceilings whenever the marginal LM-head projection cost is smaller than the acceptance-rate gain.
4. Gate any tree-shape or draft-vocabulary default across the full context-length matrix (`4K`, `16K`, `64K`), because KV-cache scan cost shifts $a$ and $b$ with sequence length.

## Verification & Falsifier

- Measure `t_round` and mean accepted tokens $\mathbb{E}[A]$ across at least 4 tree sizes to verify linear fit residual ($R^2$) and locate the compute-ridge knee where $b$ steepens.
- Run paired A/B comparisons across `4K`, `16K`, and `64K` context lengths and reject any configuration that improves `4K` while regressing `16K` or `64K`.

## Pitfalls

- Optimizing speculative tree topology at `4K` context can over-allocate tree nodes at `64K`, where KV-bandwidth and attention score compute steepen the slope $b$.
- Hardcoded vocabulary caps often survive model swaps quietly, wasting acceptance rate on code, multilingual, or long-tail tokens without throwing errors.
- Linear fits break at discrete GEMM tile or SMEM occupancy cliffs (e.g., `M=16 -> 24` jumping `+29%` round cost for `+14%` acceptance) and MoE active-expert union knees; pair with `speculative-tree-tile-cliff-and-marginal-survival-stop` and `moe-speculative-expert-budgeting-cache-aware-pruning-and-skew-entropy`.
