---
id: exact-page-mass-oracle-closes-q4-sparsity
op: attention.prefill
technique: sparse-page-selection
bottleneck: memory-bandwidth
hardware: NVIDIA sm_89 (Ada)
regime: single-sequence 32K causal prefill (B=1, M=8 tile, GQA 24:4, FP8 E4M3 attention), Q4-shared KV page consumer with page sizes 16/32/64/128
verdict: ANTI
effect: An exact zero-cost page-mass oracle yields 0/184 feasible points for page>=16 Q4-shared sparsity (tightest top-p99 shared list needs 67.42% density > 65% ceiling; best <=65% point hits 2.67% max rel-L2), and real uncorrected training-free selectors (page=32) hit the same mass-vs-cost wall (~88% Q4-union / 91.0% cost floor for 1.72% rel-L2 vs 70.6% floor at 7.44% rel-L2, 83.9% worst-row mass).
model-scope: dense-trained GQA decoder sharing one KV page list across a 4-query group
preconditions: physical KV page size >= 16 contiguous tokens; one selected page list shared across each 4-query group; fidelity target max rel-L2 <= 0.02 and min cosine >= 0.9998; payload density <= 0.65 required to leave headroom below the 0.7706 break-even ceiling
failure-modes: building approximate page selectors/indices before proving an exact-mass oracle clears the density-accuracy Pareto frontier; taking the union of per-query top-p page sets erases sparsity across Q4 groups; reporting mean retained mass hides worst-query error spikes
---

## Hardware & Mathematical Mechanism
Any sparse paged-attention scheme has total cost:
$$t_{\text{sparse}} = t_{\text{index}} + \rho \cdot t_{\text{payload}} + t_{\text{irregular}}$$
where $\rho \in (0, 1]$ is the fraction of KV pages actually read after sharing/unioning page lists across a query group (e.g., 4 queries sharing one KV head tile in GQA). An **exact page-mass oracle** knows the exact dense softmax probability mass $P_{q,j} = \sum_{t \in \text{page } j} \operatorname{softmax}(q k_t^\top / \sqrt{d})$ for every query $q$ and page $j$, and incurs $t_{\text{index}} = 0$. Therefore, its retained density $\rho_{\text{oracle}}(\varepsilon)$ at output error budget $\varepsilon$ is a strict mathematical lower bound for every implementable page selector (approximate metadata, max/min bounding boxes, learned gates, or compressed indices) under the same page size and sharing contract.

On a real 32K causal prefill tile (`M=8`, GQA `24:4`, FP8 E4M3, page sizes `16, 32, 64, 128`) evaluated across 184 oracle configurations:
- Break-even hard payload ceiling (before index/irregular control cost): $\rho_{\max} = 0.7706$; practical implementation headroom bar: $\rho \le 0.65$.
- Tightest faithful point (page 16, greedy shared-list top-$p = 0.99$): $\rho = 0.6742$ (**0/184** feasible points $\le 0.65$).
- Best point within $\rho \le 0.65$ (top-$p = 0.98$): max relative-$L_2 = 0.0267$, violating the $\le 0.02$ operator fidelity bound.

Sharing one page list across 4 causal queries forces a union over distinct attention patterns, inflating density $\rho$ until sparse execution cannot pay for its own index and irregular-gather overhead (whereas per-query sparse lists forfeit the baseline's `4×` shared-KV reuse). Real training-free selectors (`UNIQUE` mean+std / `Quest` min-max, `page=32`, `head_dim=256`, zero dropped-page surrogate) confirm the wall: achieving `1.72%` (`0.0172`) max rel-L2 requires `~88%` Q4-union density (`0.9102` payload+metadata floor before control cost > `0.77` break-even for `1.30×` speedup), while forcing the speed-feasible `0.7058` floor retains only `83.9%` worst-row mass and degrades to **`7.44%` (`0.0744`) max rel-L2**.

## Actionable Rule
1. Before designing any sparse-page index or CUDA kernel, capture a real dense attention tile and run a zero-cost **exact page-mass oracle** under the exact physical page size and query-group list-sharing contract of the target kernel.
2. Evaluate fixed-budget, per-query union, and greedy shared-list top-$p$ lower bounds; report **post-union density**, **worst-query retained mass**, and **max row relative-$L_2$** (never only mean mass or nominal per-query `k / N_pages`).
3. If the zero-cost oracle cannot simultaneously meet fidelity (`max rel-L2`, `min cosine`) and leave clear density headroom below the end-to-end break-even ceiling, terminate uncorrected direct page-dropping immediately and change the mathematical mechanism (e.g., **zero-order mean correction**: exact attention on selected pages plus one pooled K/V surrogate per dropped page merged into online softmax).

## Verification & Falsifier
- Reconstruct exact dense attention probabilities in FP32/FP64 on representative long-context tiles across layers and compute the exact oracle density-vs-error frontier.
- Reopen only if a different model exhibits substantially sharper attention concentration, or if the execution contract changes granularity (e.g., sub-16 page / token-level gather or per-query lists) with its own verified coalescing and bandwidth model.

## Pitfalls
- Evaluating sparsity per single query head when the GPU kernel forces a 4-query shared page list to preserve Tensor Core $M$-tile utilization.
- Judging selector viability by average retained softmax mass across rows while a single outlier query suffers $> 2.5\%$ relative-$L_2$ output error.
