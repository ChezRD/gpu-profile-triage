---
id: geglu-frontend-fusion-sm87-compute-floor
op: gemm.projection
technique: gated-mlp-epilogue-fusion-ceiling
bottleneck: compute-bound
hardware: NVIDIA sm_87 (Ampere)
regime: large-M (M=968) BF16 prefill gated-MLP front-half (gate+up 968x2048x16384 + GeGLU/SwiGLU)
verdict: ANTI
effect: When gate/up GEMMs already saturate sm_87 BF16 compute (~95% peak, 4.70 ms) and pointwise GeGLU is only 11.6% (0.62 ms), the theoretical fusion ceiling is just 1.111x; real fused kernels top out at 1.018x (dual-accumulator regresses to 0.980x), inverting the ~1.20x SM100 win
model-scope: any gated-MLP (GeGLU/SwiGLU) transformer in compute-bound large-M prefill
preconditions: gate and up projections already run near hardware BF16 Tensor Core peak; standalone pointwise activation is already fused into a single elementwise pass
failure-modes: dual-accumulator fused gate+up doubling register pressure and dropping GEMM throughput below baseline (0.980x); interleaved single-accumulator losing its epilogue savings to strided split-stores (1.018x); trying to rescue a GEMM/store-bound kernel via cheaper transcendental approximations (tanh.approx); swapping a whole MLP module instead of a leaf op and inducing graph-break recompilation (0.264x end-to-end)
---

## Hardware & Mathematical Mechanism

Fusing a gated-MLP activation (`act(gate) * up`) into the front-half GEMM epilogue eliminates the standalone pointwise read-modify-write pass, storing only the `[M, I]` product instead of two `[M, I]` intermediates. The maximum possible speedup — assuming the fused epilogue adds **zero** overhead — is strictly bounded by Amdahl's ceiling:

$$S_{\max} = \frac{t_{\text{gemm}} + t_{\text{pointwise}}}{t_{\text{gemm}}}$$

Whether this fusion pays off is governed by the hardware's **compute-to-bandwidth ratio**, not the model architecture:

| Metric (`M=968, K=2048, I=16384`) | `sm_100` (Blackwell — WIN) | `sm_87` (Ampere — ANTI) |
| --- | --- | --- |
| Gate/up GEMM time & utilization | `~0.82 ms` (very high TFLOP/s) | `4.70 ms` (`27.8 / 27.3 TFLOP/s`, `~95%` peak) |
| Standalone fused pointwise `act(g)*u` | `~0.11 ms/layer` (`~12%`) | `0.62 ms/layer` (`11.6%` of `5.30 ms`) |
| Ideal zero-cost epilogue ceiling | `~1.20x` | **`1.111x`** |
| Measured fused kernel speedup | `1.20x` (net win) | `1.018x` (interleaved) / `0.980x` (2-accum) |

On `sm_87` (`~110 GB/s` effective bandwidth, `~28 TFLOP/s` BF16), the two projections already hit the BF16 compute floor. Any fused kernel attempting to compute both `gate` and `up` hits one of two microarchitectural walls:
1. **Dual-accumulator tile:** holding both gate and up accumulators in registers simultaneously doubles register pressure, reducing occupancy or spilling and dropping GEMM below baseline (`0.980x`).
2. **Interleaved single-accumulator tile:** preserves register pressure and matches baseline GEMM speed, but strided split-store memory patterns eat nearly the entire `0.62 ms` pointwise saving (`1.018x`).

## Actionable Rule

1. Always compute $S_{\max} = (t_{\text{gemm}} + t_{\text{pointwise}}) / t_{\text{gemm}}$ and verify achieved GEMM TFLOP/s against hardware peak **before** writing a fused gated-MLP epilogue kernel.
2. If gate/up GEMMs already sit at `>= 90%` Tensor Core peak and $S_{\max} < 1.15\times$, abandon BF16 epilogue fusion — the front-half is at the compute floor.
3. Only reopen gated-MLP front-half acceleration when moving to a higher-throughput compute tier (e.g. INT8/FP8 Tensor Cores) or when the baseline GEMM itself has a large TFLOP/s deficit.

## Verification & Falsifier

- Measure `t_gemm` (both gate and up), `t_pointwise` (already elementwise-fused), and achieved TFLOP/s via `ncu` at pinned clocks.
- Falsify epilogue fusion immediately if `(t_gemm + t_pointwise) / t_gemm` falls below the target speedup threshold or if `ncu` shows increased register spills / reduced store coalescing efficiency in the fused kernel.

## Pitfalls

- Lowering `tanh` via fast approximations (`tanh.approx`) inside the epilogue cannot fix a kernel limited by GEMM compute and strided global stores.
- Replacing an entire composite MLP block instead of a leaf op inside a compiler-captured execution graph can induce graph breaks and per-call recompilation (observed `342.7 -> 1300 ms`, `0.264x`).
