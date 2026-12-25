---
id: uncorrected-page-selection-q4-mass-cost-conflict
op: attention.prefill
technique: training-free-uncorrected-sparse-kv-page-selection
bottleneck: memory-bandwidth
hardware: NVIDIA sm_89 (Ada, 24 GB)
regime: B=1, M=8 causal long-context prefill at 32K, GQA 24:4, head_dim=256, shared 4-query (Q4) E4M3 KV consumer
verdict: ANTI
effect: Under a 4-query shared-KV consumer, uncorrected training-free page selection (page=32) hits an algorithmic mass-vs-cost wall: reaching 0.0172 max rel-L2 requires ~88% Q4-union density (91.0% payload+metadata lower bound before control cost), while the speed-feasible 70.6% lower-bound point retains only 83.9% worst-row mass and degrades to 7.44% max rel-L2.
model-scope: dense GQA decoder
preconditions: Baseline attention kernel already shares one K/V read across 4 adjacent causal queries (Q4 reuse), pages are selected via training-free statistics (mean+std or min-max bounds) and consumed directly with zero surrogate for dropped pages, and end-to-end admission requires >= ~1.30x attention speedup.
failure-modes: Charging only nominal per-query top-k density while ignoring Q4-union inflation, selector metadata, and top-k/indexing overhead; using per-query sparse lists that silently forfeit the baseline's 4x shared-KV reuse; writing a sparse CUDA kernel before proving an algorithmic operating point beats both the cost ceiling and fidelity bar.
---

## Hardware & Mathematical Mechanism
When a dense causal attention baseline already amortizes each K/V read across a group of `4` adjacent queries (`Q4` query-group reuse), naive uncorrected sparse page selection faces a coupled **bandwidth-vs-density trap**:

1. **Per-query lists destroy `4x` K/V reuse:** Allowing each query row to select its own sparse page subset minimizes per-row density, but executing the 4 queries independently re-reads K/V up to `4x` from DRAM—wiping out the baseline's `4x` shared-KV reuse.
2. **Shared/union lists inflate density:** Preserving `Q4` K/V reuse requires executing the **union** of pages needed by all 4 queries in the group, driving actual executed density far above nominal per-query top-k density.

Evaluated on a real 32K-context layer snapshot (`GQA 24:4`, `head_dim = 256`, `page_size = 32`, `E4M3` KV) comparing training-free mean+std (`UNIQUE`) vs min-max (`Quest`) page scoring with zero dropped-page surrogate:

| Operating Point (Q4-Union `UNIQUE`, page=32) | Post-Union Density | Payload + Metadata Cost Floor | Worst-Row Mass Retained | Max Relative-L2 Error |
| --- | --- | --- | --- | --- |
| Low-error regime | `~88%` | **`0.9102`** (before top-k/control) | High | `0.0172` (`1.72%`) |
| Speed-feasible regime (`~1.30x` target) | Lower | **`0.7058`** | **`0.8389`** (`16.1%` dropped) | **`0.0744`** (`7.44%`) |

Because `0.9102` exceeds the `1 / 1.30 ~= 0.77` attention cost ceiling *even before* top-k sorting, page-list indexing, and kernel control overhead, no feasible operating point simultaneously satisfies both fidelity (`<= 2%` rel-L2) and speedup (`>= 1.30x`). Kernel tiling cannot overcome this algorithmic Pareto frontier.

## Actionable Rule
1. **Prove the algorithmic frontier before writing any sparse CUDA kernel:** Capture real long-context `(Q, K, V, output)` snapshots (never synthetic or zero-filled tensors) and reconstruct exact dense attention from the quantized KV representation first.
2. Derive the exact attention cost ceiling from end-to-end Amdahl accounting (`t_sparse / t_dense <= ceiling`), explicitly charging **selected K/V bytes + selector metadata + page-list construction + any loss of existing query-group reuse**.
3. Measure actual **post-union density**, worst-row retained dense softmax mass, and max output relative-L2 across shared, union, and per-query page lists.
4. When uncorrected direct sparsity hits a mass-cost conflict, change the **mathematical mechanism** rather than tuning tiles—e.g., **zero-order mean correction** (compute exact attention on selected pages plus one pooled K/V surrogate per dropped page merged into the same online softmax).

## Verification & Falsifier
- **Dense reconstruction prerequisite:** Confirm quantized KV decoding, scaling, causal masking, and softmax reproduce the baseline dense output bit-accurately before scoring sparse selectors.
- **Full-cost Pareto check:** Plot `(payload + metadata + index cost) / dense_cost` against worst-row `rel-L2` across budgets; require a point strictly below the Amdahl cost ceiling with implementation headroom AND acceptable fidelity before writing a GPU consumer.

## Pitfalls
- **Nominal top-k deception:** Reporting per-query `k / N_pages` hides `Q4` union expansion, page-summary metadata reads, and scatter/gather index traffic.
- **Single-tile optimism:** One layer/tile with concentrated attention does not guarantee uniform sparsity across all layers; test real multi-layer attention mass distributions before committing to direct sparsity.
