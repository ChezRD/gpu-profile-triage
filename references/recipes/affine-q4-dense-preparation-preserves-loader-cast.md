---
id: affine-q4-dense-preparation-preserves-loader-cast
op: gemm.projection
technique: precision-alignment
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (16 GiB)
regime: dense BF16 projection materialized offline/at-load from affine Q4 weights
verdict: CONDITIONAL
effect: Materializing dense BF16 weights from affine Q4 alters numerical parity unless the exact per-group dequantization and BF16 cast ordering of the reference loader is preserved, and adds a full resident BF16 weight footprint.
model-scope: quantized dense linear projection
preconditions: available unified memory accommodates the extra resident BF16 weight copy alongside activations and KV cache; preparation overhead is isolated from dispatch/kernel changes
failure-modes: changing cast order (e.g., FP32 dequantize-then-round vs fused FP16/BF16 affine multiply-add) shifts rounding errors and fails parity; bundling weight preparation with kernel dispatch changes confounds speedup attribution; duplicating weights in dense BF16 exhausts memory headroom
---

## Hardware & Mathematical Mechanism
Affine 4-bit group quantization stores weights as unsigned 4-bit integers $q \in \{0,\dots,15\}$ with per-group scale $s$ and bias/zero-point $b$. Dequantizing to dense BF16 computes:
$$w_{\mathrm{BF16}} = \operatorname{round}_{\mathrm{BF16}}\!\left(s \cdot q + b\right)$$
Because BF16 has only 7 explicit mantissa bits ($\epsilon_{\mathrm{BF16}} = 2^{-7} \approx 7.8 \times 10^{-3}$), changing the arithmetic order—such as casting $q, s, b$ to BF16 before multiply-add versus evaluating $s \cdot q + b$ in FP32/FP16 and rounding once—alters the least significant bit on boundary elements. Across a dot product of inner dimension $K$, systematic rounding bias shifts layer outputs.

In addition, materializing dense BF16 weights expands storage from $\approx 4.5\text{ bits/param}$ (packed Q4 + group metadata) to $16\text{ bits/param}$, a $\sim 3.5\times$ memory footprint increase. On unified-memory GPUs with tight capacity, this resident copy directly reduces available page-cache and KV headroom.

## Actionable Rule
1. Replicate the exact dequantization arithmetic and rounding/cast order of the reference quantized path when preparing dense BF16 weights.
2. Isolate weight preparation from GEMM kernel or schedule changes in A/B timing benchmarks so preparation gains are not confounded with dispatch changes.
3. Explicitly budget the extra $2\text{ B/param}$ resident dense footprint against total device memory before enabling persistent dense materialization.

## Verification & Falsifier
- Diff prepared dense weights element-wise against the reference dequantizer output (expect 0 ULP / bit-exact match) and verify live-input projection parity (`max |y - y_ref|`, `rel-L2`) against an FP64 reference.
- Measure steady-state resident memory footprint and isolate preparation latency vs GEMM execution latency independently.

## Pitfalls
- Attributing a speedup to dense weight preparation when the test simultaneously swapped the underlying GEMM kernel or batching schedule.
- Assuming FP16 and BF16 intermediate dequantization produce identical BF16 outputs after final cast.
