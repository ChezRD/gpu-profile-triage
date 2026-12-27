---
id: error-ranked-neuron-split-across-ane-and-gpu
op: gemm.projection
technique: error-ranked-mixed-precision-neuron-partitioning
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, M1 Pro / M4)
regime: wide MLP intermediate dimension partitioned across NPU INT8, NPU FP16, and GPU BF16/FP16
verdict: CONDITIONAL
effect: Partitions wide MLP intermediate neurons by weight-norm-weighted expected INT8 error rather than positional index (e.g., 5632 lowest-error neurons on NPU per-channel INT8, next 1248 on NPU FP16, remaining 5408 outlier neurons on GPU), preserving accuracy while keeping one resident NPU program per layer.
model-scope: transformer models with wide gated/ungated MLPs on heterogeneous GPU + NPU hardware
preconditions: per-layer MLP intermediate width large enough to amortize heterogeneous split overhead; checkpoint weights available offline for per-neuron error ranking; resident NPU weight tiers fit comfortably within unified memory headroom; single NPU program per layer with fixed tile width (e.g., 128 tokens)
failure-modes: partitioning neurons by positional index instead of quantization error exposes outlier channels to INT8 clipping; reusing a neuron partition derived from one checkpoint on a different checkpoint degrades accuracy; exceeding unified memory headroom with resident NPU weights triggers paging thrash that outweighs compute offload
---

## Hardware & Mathematical Mechanism

In wide transformer MLPs ($W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{D_{\text{ff}} \times D}$, $W_{\text{down}} \in \mathbb{R}^{D \times D_{\text{ff}}}$), intermediate neuron $j \in \{0, \dots, D_{\text{ff}}-1\}$ contributes additively to the output:

$$y = \sum_{j=0}^{D_{\text{ff}}-1} w_{\text{down}, :, j} \cdot \phi\!\left(\langle w_{\text{up}, j, :}, x \rangle, \langle w_{\text{gate}, j, :}, x \rangle\right)$$

Because the summation is permutation-invariant across $j$, intermediate neurons can be reordered without changing the mathematical function and partitioned across precision tiers and execution units. Quantization error across neurons is heavy-tailed: a small subset of outlier channels dominates output error under per-channel INT8 quantization, while the majority incur negligible error.

Ranking each neuron $j$ by its weight-norm-weighted expected INT8 quantization error (computed per weight matrix via row/column statistics and stable sorting) partitions $D_{\text{ff}}$ (e.g., 12,288 neurons) into three accuracy-ordered tiers:

| Tier | Neuron subset (example $D_{\text{ff}} = 12288$) | Precision | Execution unit |
|---|---:|---|---|
| Low quantization sensitivity | 5,632 lowest-error neurons | Per-channel INT8 | NPU (bundled in 1 program/layer) |
| Moderate sensitivity | Next 1,248 neurons | FP16 | NPU (same 1 program/layer) |
| High-sensitivity / outlier tail | Remaining 5,408 neurons | Native BF16 / FP16 | GPU |

Combining both NPU tiers into a **single** NPU program per layer (tiled at fixed width, e.g., 128 tokens) avoids multi-program NPU contention while protecting the sensitive tail on the GPU and reducing NPU weight bandwidth via INT8 on the bulk of offloaded channels.

## Actionable Rule

1. Offline per checkpoint and per layer, compute each intermediate neuron's weight-norm-weighted expected INT8 quantization error from row/column weight statistics and apply a deterministic stable sort.
2. Permute the coupled columns/rows of $W_{\text{up}}$, $W_{\text{gate}}$, and $W_{\text{down}}$ identically so the mathematical output is unchanged.
3. Assign the lowest-error neurons to NPU per-channel INT8, the middle band to NPU FP16 inside the **same** single NPU program per layer, and the highest-error tail to the GPU.
4. Size the combined NPU resident tiers strictly within unified memory headroom so zero paging/swapouts occur, then re-verify end-to-end accuracy and throughput on target hardware.

## Verification & Falsifier

- Verify mathematical equivalence of the permuted FP32/BF16 MLP against the unpermuted baseline (bit-exact or machine-epsilon parity) before enabling INT8/FP16 quantization.
- Measure end-to-end perplexity / logit rel-L2 / trajectory PSNR comparing error-ranked splitting vs naive positional splitting at the same INT8/FP16/GPU neuron counts.
- Measure unified memory residency, OS swapouts, and paired step latency; reject if swapouts rise or if NPU dispatch exceeds concurrent GPU execution time.

## Pitfalls

- Neuron sensitivity rankings are strictly checkpoint-specific; never copy partition indices across different models or fine-tunes.
- Splitting the NPU INT8 and NPU FP16 tiers into two separate NPU programs per layer incurs severe NPU contention (~0.55x throughput penalty); keep them in one compiled program per layer.
- Forgetting to apply the identical permutation to $W_{\text{down}}$ columns and any layer-specific biases corrupts outputs completely.
