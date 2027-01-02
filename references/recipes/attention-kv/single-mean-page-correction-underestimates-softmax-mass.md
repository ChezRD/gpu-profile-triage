---
id: single-mean-page-correction-underestimates-softmax-mass
op: attention.prefill
technique: dropped-page-mean-centroid-surrogate
bottleneck: accuracy-parity
hardware: NVIDIA sm_89 (Ada, RTX 4090) (mathematical mechanism is hardware-agnostic)
regime: long-context causal prefill (32K context, B=1, GQA, page size 32/64/128) with exact selected pages and dropped pages approximated by 1 (or 2/4/8) K/V mean centroids
verdict: ANTI
effect: Representing dropped attention pages by a single `(mean(K), mean(V))` centroid underestimated mean dropped softmax probability mass by 4.49x (0.030429 true vs 0.006782 surrogate) via Jensen's inequality; 0/72 single-centroid configs (and 0/36 hierarchical 2/4/8-centroid configs) met both fidelity and the 0.7706 cost ceiling.
model-scope: dense-trained GQA decoders using training-free page-level sparse attention
preconditions: selected pages are computed exactly; each dropped page of size P contributes $P \cdot \exp(q \cdot \bar{k}) \cdot (\bar{v}, 1)$ using centroid means without within-page variance or logit-value covariance terms
failure-modes: geometric-mean key centroid severely underestimates arithmetic-mean exponential softmax mass when within-page logits vary; single value centroid drops first-order logit-value covariance; evaluating output cosine similarity alone masks severe worst-row probability mass loss; using higher-precision BF16 centroids does not fix an information-model error
---

## Hardware & Mathematical Mechanism

In training-free sparse page attention, approximating a dropped page of $P$ tokens $\{(k_j, v_j)\}_{j=1}^P$ by its key and value means $(\bar{k}, \bar{v})$ injects two fundamental mathematical biases:

1. **Denominator underestimation (Jensen's inequality):** Because $\exp(\cdot)$ is strictly convex, evaluating $\exp$ at the mean key computes the **geometric mean** of the token exponentials rather than their arithmetic mean:
   $$P \cdot \exp(q \cdot \bar{k}) = P \cdot \left(\prod_{j=1}^P \exp(q \cdot k_j)\right)^{1/P} \le \sum_{j=1}^P \exp(q \cdot k_j)$$
   When within-page logit variance $\sigma_z^2 = \text{Var}_j(q \cdot k_j)$ is non-trivial, the true exponential mass scales like $\exp(\mu_z + \tfrac{1}{2}\sigma_z^2)$, leaving the single-mean surrogate systematically too small.
2. **Numerator covariance loss:** Replacing $\sum_j \exp(q \cdot k_j) v_j$ with $P \cdot \exp(q \cdot \bar{k}) \bar{v}$ discards the first-order covariance $\sum_j (\exp(q \cdot k_j) - \overline{\exp}) (v_j - \bar{v})$.

Empirical screen on a real 32K E4M3/BF16 GQA attention tile (`hard cost ceiling = 0.7706` vs dense floor):
- **Single centroid (0/72 eligible):** At `page32 / Q4-union / 50%`, correction moved max relative-L2 only `0.074480 -> 0.060691` (cost `0.7062`) while underestimating mean dropped softmax mass by **4.49x** (`0.030429` true vs `0.006782` surrogate). Reaching best corrected error (`0.036655`) required cost `0.7971 > 0.7706`.
- **BF16 vs E4M3 centroids:** Both precisions produced nearly identical accuracy–cost frontiers, proving the defect is missing within-page variance/covariance structure rather than centroid quantization error.
- **Hierarchical 2/4/8 contiguous sub-centroids (0/36 eligible):** Splitting pages into 8 E4M3 sub-centroids reached `rel-L2 = 0.054837` only at cost `0.9284`—metadata storage and pseudo-token compute grow faster than fidelity recovers.

## Actionable Rule

1. Do not implement GPU kernels for single-mean or small-centroid dropped-page attention correction unless offline screening on real long-context tiles proves both probability-mass accuracy and strict cost-below-dense headroom.
2. Measure **exact vs. surrogate dropped probability mass per query row** alongside full causal numerator/denominator relative-L2 error; never judge sparse surrogates by output cosine similarity alone.
3. Charge every byte and FLOP of the surrogate honestly—`K` means, `V` means, scales, selector metadata, and one pseudo-token attention compute per dropped representative—comparing $\max(\text{memory\_bound}, \text{compute\_bound})$ against the dense attention floor.
4. Before building complex hierarchical indexers, compute the **exact page-mass oracle frontier** to verify whether page-level sparsity has any feasible fidelity-vs-cost operating point on the target model.

## Verification & Falsifier

- Reconstruct exact dense attention outputs and exact dropped-page softmax mass on a real 32K causal snapshot; verify surrogate dropped mass matches exact dropped mass per row (ratio near $1.0\times$, not $4.5\times$ low).
- Falsifier: if BF16 centroids fail to materially beat E4M3 centroids on the fidelity–cost curve, the bottleneck is within-page logit variance and key–value covariance, not numerical precision.

## Pitfalls

- Relying on paper-level average perplexity or output cosine similarity, which hide worst-row softmax denominator collapse on needle/long-range heads.
- Tuning only the top-K page selection budget while leaving a biased geometric-mean surrogate in place.
- Ignoring metadata read bandwidth and pseudo-token dot-product cost when stacking 4–8 sub-centroids per dropped page.
