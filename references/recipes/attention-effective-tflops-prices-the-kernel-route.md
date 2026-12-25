---
id: attention-effective-tflops-prices-the-kernel-route
op: attention.prefill
technique: compute-roofline-ceiling-pricing
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (M4/M5)
regime: long-sequence prefill attention, batch 1, Tq 1024-2304, D=128, BF16
verdict: ANTI
effect: Stock attention achieves 3.144-3.248 effective TFLOP/s (87.1%-90.0% of the measured 3.609 TFLOP/s attainable BF16 GEMM peak), capping any same-math custom kernel at 10.0%-12.9% op speedup (0.47%-0.74% end-to-end), below measurement repeatability.
model-scope: dense transformer and diffusion transformer
preconditions: long-sequence BF16 attention dominated by QK^T and PV matmuls; stock kernel runs on its fast path without silent fallback; attainable GEMM peak measured at matched M on the same thermal/clock state
failure-modes: dividing by theoretical datasheet peak instead of measured attainable GEMM peak; forgetting that softmax overhead sits inside the remaining gap to GEMM peak; reporting op-level ceiling without multiplying by end-to-end wall share; assuming a higher-throughput tensor-unit peak applies under a bit-exact contract restricted to a narrower MMA instruction path
---

## Hardware & Mathematical Mechanism

In long-sequence prefill attention ($T_q, T_{kv} \ge 1024, D = 128$), arithmetic intensity is high and the binding roof is **compute throughput**, not memory bandwidth (the KV/Q byte floor can sit $>10\times$ below runtime while still being non-binding). Three measured quantities bound any same-math custom kernel before writing code:

1. **Effective matmul throughput:**
   $$R_{\text{eff}} = \frac{4 \cdot T_q \cdot T_{kv} \cdot D \cdot H}{t_{\text{stock}}}$$
   Counting only $QK^T$ and $PV$ FLOPs folds softmax (`exp`, reductions), tiling overhead, and memory stalls into the denominator.
2. **Measured attainable GEMM peak ($R_{\text{peak}}$):** Maximum measured BF16 `X @ W^T` throughput at $M$ matched to $T_q$ ($K = N = 4096$) on the exact same machine and clock state.
3. **End-to-end wall share ($s_{\text{attn}}$):** Total attention call time divided by end-to-end runtime.

Because no same-math kernel can execute matmuls faster than $R_{\text{peak}}$ or make softmax free, the absolute speedup ceiling is:

$$\Delta_{\text{op,max}} = 1 - \frac{R_{\text{eff}}}{R_{\text{peak}}}, \qquad \Delta_{\text{e2e,max}} = \Delta_{\text{op,max}} \cdot s_{\text{attn}}$$

| Shape ($D=128$, BF16) | Stock time | $R_{\text{eff}}$ | $R_{\text{peak}}$ | Utilization | Op ceiling | E2E ceiling |
|---|---:|---:|---:|---:|---:|---:|
| $T_q=1024$ (512x512) | 5.759 ms | 3.144 TFLOP/s | 3.609 TFLOP/s | 87.1% | 12.88% | 0.47% |
| $T_q=2304$ (1024x576) | 27.420 ms | 3.248 TFLOP/s | 3.609 TFLOP/s | 90.0% | 10.00% | 0.74% |

The same roofline check transfers directly to mask/bias and exact-instruction regimes:
- When a stock masked/biased attention path falls far below the unmasked tensor-unit floor (e.g., 138.3 ms stock vs 25.5 ms unmasked floor at 98k keys), fusing the bias in-kernel closes nearly the full gap (27.8 ms).
- Under a bit-exact contract that locks the kernel to a specific MMA instruction path (e.g., simdgroup-MMA at ~18.6 TFLOP/s), the true ceiling is that instruction path's peak rather than a separate matrix-accelerator peak; re-tiling alone caps out near ~1.07x.

## Actionable Rule

1. Verify the incumbent attention kernel executes on its intended fast path with expected strides and layout.
2. Measure $R_{\text{peak}}$ via a matched-$M$ BF16 GEMM sweep ($K=N=4096$) in the same session and thermal state; never use datasheet TFLOP/s or stale historical measurements.
3. Compute $\Delta_{\text{e2e,max}} = (1 - R_{\text{eff}} / R_{\text{peak}}) \cdot s_{\text{attn}}$ and compare it against demonstrated end-to-end measurement repeatability (pair-to-pair spread on identical binaries).
4. If $\Delta_{\text{e2e,max}}$ falls below measurement repeatability, abort custom-kernel engineering immediately. Only write a custom kernel when $R_{\text{eff}} \ll R_{\text{peak}}$ (e.g., mask fallback, non-fused bias, or wrong instruction tier).

## Verification & Falsifier

- Bracket candidate and baseline op timings (A/B/A) using the bracket drift as the op-level noise floor.
- Cross-check both roofs: compute the memory-byte floor and the matched-$M$ GEMM compute floor; identify which roof is binding before attributing slack.
- If evaluating padded/masked inputs to satisfy tile alignment, report both integrated time (padding inside the timed region) and kernel-only time (padding outside).

## Pitfalls

- $\Delta_{\text{op,max}}$ assumes zero-cost softmax; real achievable headroom from matmul optimization alone is $(1 - R_{\text{eff}}/R_{\text{peak}}) - f_{\text{softmax}}$.
- A large gap to the memory-byte floor (e.g., 10.7x) is diagnostic of compute-boundedness, not an actionable bandwidth opportunity.
- Do not run end-to-end benchmarks hoping to validate a sub-noise ceiling; an under-resolved protocol cannot confirm a null either.
