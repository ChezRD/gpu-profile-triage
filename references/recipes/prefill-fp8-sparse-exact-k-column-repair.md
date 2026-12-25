---
id: prefill-fp8-sparse-exact-k-column-repair
op: gemm.projection
technique: sparse-bf16-k-column-outlier-replacement
bottleneck: accuracy-parity
hardware: NVIDIA sm_120 (Blackwell Laptop)
regime: prefill, B=1, long prompt, rowwise FP8 MLP down-projection with K-dimension outliers
verdict: CONDITIONAL
effect: Zeroing 128 of 6144 (2.08%) high-error K-columns in the FP8 weight and adding their exact BF16 rank-128 slice cut MLP-down output MSE by 42.9% and restored teacher-forced parity to 252/256 (98.4%), but net end-to-end throughput gain under clean repeated pairing dropped to +1.24%/+3.75% after accounting for 2.25 ms correction overhead.
model-scope: dense or hybrid decoder with wide MLP intermediate dimension (K)
preconditions: FP8 projection offers gross wall-time headroom well above correction cost; quantization error concentrates heavily in a small, stable subset of input-feature K-columns across held-out calibration slices; repeated order-reversed pairings confirm net positive end-to-end speedup
failure-modes: diffuse error spectrum or low column overlap across held-out prompts causes overfitting; attempting weight-only row-scale calibration or output-row (N) replacement fails when activation quantization along K dominates error; gather + small-K BF16 GEMM + output-add overhead and run-to-run variance can erase net FP8 speedup
---

## Hardware & Mathematical Mechanism

When widening a rowwise-FP8 projection fails numerical parity, the error decomposes into output-row weight error ($N$-axis) vs coupled activation-and-weight outlier error along the reduction dimension ($K$-axis). For an input $X \in \mathbb{R}^{M \times K}$ and weight $W \in \mathbb{R}^{N \times K}$, each input feature column $j \in \{0, \dots, K-1\}$ contributes a rank-1 outer product $X_{:, j} W_{:, j}^T$.

Scoring every column $j$ on calibration activations by its exact-vs-dequantized Frobenius error:

$$e_j = \left\| X_{:, j} W_{:, j}^T - \hat{X}_{:, j} \hat{W}_{:, j}^T \right\|_F$$

identifies sparse $K$-outlier channels $S \subset \{0, \dots, K-1\}$ ($|S| \ll K$). Replacing those columns via exact decomposition:

$$Y = \hat{X} \hat{W}_{\setminus S}^T + X_{:, S} W_{:, S}^T$$

where columns $j \in S$ are **zeroed** in the persistent FP8 weight matrix $\hat{W}_{\setminus S}$ prior to quantization:
1. Prevents double-counting,
2. Eliminates **both** activation quantization error and weight quantization error on the outlier features $S$, and
3. Shrinks the remaining FP8 weight/activation dynamic range for the non-outlier bulk.

Measured diagnostic contrast on a wide MLP down-projection ($K = 6144, N = 2048$, 12 layers):
- **Weight-only remedies failed:** Per-row MSE scale calibration and exact replacement of 128/2048 output rows ($N$-axis) both stopped at 125/128 (97.7% FAIL), confirming activation quantization along $K$ was the decisive error source.
- **Sparse $K$-column replacement succeeded numerically:** Replacing just 128/6144 columns (**2.08%** density) cut output MSE by **42.9%** with **83%-95%** column stability across prompt halves, restoring teacher-forced top-1 parity to **252/256 (98.4%)**.
- **Latency trade-off:** The gather + small-$K$ BF16 GEMM + add correction cost **2.25 ms** across 12 layers against **21.18 ms** of gross profiled FP8 headroom, yet noisy initial paired runs (+9.64% / +6.93%) shrank to **+1.24% / +3.75%** on clean reversed-order verification.

## Actionable Rule

1. Before abandoning an FP8 projection that fails quality parity, compute per-$K$-column Frobenius contribution errors $e_j$ on held-out calibration activations and check both error concentration (MSE drop at $\le 2\text{--}5\%$ density) and cross-slice column stability ($\ge 80\%$ overlap).
2. Zero selected columns $S$ in the persistent FP8 weight before rowwise quantization, store compact BF16 slices $W_{:, S}$, and accumulate $X_{:, S} W_{:, S}^T$ onto the FP8 GEMM output.
3. Microbenchmark the **entire** correction path (activation gather + small-$K$ BF16 GEMM + residual add) and subtract it from profiled gross FP8 savings before integrating.
4. Validate accuracy on end-to-end teacher-forced parity (not calibration MSE alone) and validate latency with clean reversed-order (AB/BA) repeated pairings.

## Verification & Falsifier

- Measure top-$k$ column Jaccard/overlap stability across disjoint prompt splits; if overlap is low or MSE drop is flat, reject sparse $K$-repair immediately.
- Verify teacher-forced top-1 parity against FP16/BF16 baseline on unseen prompts.
- Profile gross FP8 GEMM savings vs total gather + small-$K$ GEMM + add time in `ncu`/`nsys`, then confirm net end-to-end throughput gain reproduces across both paired orderings.

## Pitfalls

- Selected $K$-column indices are model- and distribution-specific; moving to a different checkpoint or domain requires recalibration.
- Failing to zero columns $S$ in the FP8 matrix double-counts their quantized contribution and corrupts outputs.
- An isolated fast-looking A/B run on a laptop GPU (`sm_120`) can be masked by thermal/clock variance; pin clocks and verify reversed orderings before promoting.
