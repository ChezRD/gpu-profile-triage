---
id: device-side-lm-head-k-sliced-and-suffix-cache
op: gemm.projection
technique: two-stage-pruning-and-device-sampling
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (CUDA)
regime: autoregressive decode (small M) with large vocabulary (e.g. V = 248K)
verdict: WIN
effect: Two-stage K-sliced lm_head argmax with 100% device-side sampling and GPU-resident suffix cache eliminates full-vocabulary DRAM streaming and D2H logit copies (~0.8 ms/token saved) while preserving 100% bit-exact top-1 token selection.
model-scope: dense GQA decoder or MoE with large vocabulary head
preconditions: greedy argmax or bounded top-k / confidence-cutoff sampling; vocabulary matrix stored in K-contiguous or K-sliced layout; suffix/token history fits in device memory
failure-modes: overly aggressive K-slice pruning drops true argmax when remaining K-dimensions carry large opposing dot-product mass; transferring full FP32/FP16 logit vectors D2H stalls GPU autonomy and breaks graph capture
---

## Hardware & Mathematical Mechanism
At decode batch size $M=1$ with vocabulary size $V = 248{,}000$ and hidden dimension $K$, the unembedding projection $z = W_{\text{vocab}} x$ reads $V \cdot K \cdot b_w$ bytes from DRAM and writes $V$ logits. Even in FP16/BF16, copying $[M, V]$ logits D2H adds PCIe latency ($\sim 0.8\text{ ms/tok}$) and forces a host synchronization barrier that stalls the GPU command stream.

For greedy argmax (or small top-$k$), most vocabulary rows have dot products far below the leader. Partitioning the inner dimension $K = K_1 + K_2$ (or coarse-to-fine K slices) lets Stage 1 evaluate partial scores $z^{(1)}_v = \langle w_{v, 1:K_1}, x_{1:K_1} \rangle$ across all $V$ rows, reading only a fraction $K_1 / K$ of the weight matrix, and retain a conservative candidate set $\mathcal{C}$ (top-$R$ survivors or rows within an upper bound of the Stage-1 max):
$$\max_{v \in [V]} \langle w_v, x \rangle = \max_{v \in \mathcal{C}} \left( z^{(1)}_v + \langle w_{v, K_1+1:K}, x_{K_1+1:K} \rangle \right)$$
Stage 2 reads the remaining $K_2$ slice only for $|\mathcal{C}| \ll V$ rows, reducing total DRAM traffic by $\approx (K_1/K) + (|\mathcal{C}|/V)(K_2/K)$. Keeping argmax, top-$k$, confidence cutoffs, and suffix-cache lookups entirely on device reduces D2H traffic from $4MV$ bytes to a single `int32_t` token ID ($4M$ bytes).

## Actionable Rule
1. Execute `lm_head` argmax, top-$k$, confidence cutoff, and suffix-cache updates entirely in device kernels; emit only the selected `int32_t token_id` (or keep it on-device for the next graph step).
2. Use a two-stage K-sliced `lm_head` kernel: Stage 1 computes a coarse K-slice screen across all $V$ rows; Stage 2 evaluates exact full-$K$ dot products on the top-$R$ survivors to select the final token.
3. Size $K_1$ and survivor count $R$ (or Cauchy-Schwarz residual norm bound $\|w_{v, K_1+1:K}\|_2 \|x_{K_1+1:K}\|_2$) so the true global argmax is never pruned.

## Verification & Falsifier
- Verify 100% bit-exact top-1 token agreement (e.g., 700/700 tokens) against a full-K exact `lm_head` reference over diverse prompts.
- Inspect an `nsys` timeline to confirm zero full-vocabulary logit D2H `cudaMemcpy` calls and zero host-sync bubbles between decode steps.

## Pitfalls
- Pruning purely by top-$R$ on an arbitrary K-slice without verifying survivor margin or pre-ordering/norm-bounding the slice can miss the true argmax on outlier hidden states.
- Copying even a small FP32 logits slice back to host inside a captured decode graph reintroduces PCIe round-trip latency and breaks asynchronous device-side stepping.
