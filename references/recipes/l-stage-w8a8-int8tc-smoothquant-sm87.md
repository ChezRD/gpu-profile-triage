---
id: l-stage-w8a8-int8tc-smoothquant-sm87
op: gemm.projection
technique: w8a8-int8-tensorcore-smoothquant-role-masking
bottleneck: compute-bound
hardware: NVIDIA sm_87 (Ampere)
regime: compute-bound dense prefill (B=1, M=968, 18 layers, hidden=2048, inter=16384), MLP gate/up/down projections
verdict: CONDITIONAL
effect: Native INT8 Tensor Core W8A8 with SmoothQuant (alpha=0.5-0.6) cuts compute-bound prefill latency by -8.5% to -17.7% (-25.7 to -53.9 ms on ~303 ms baseline), but activation outliers and non-monotonic role error push down_proj to 2.54-3.71e-2 relerr; masking to gate+up (skip2, alpha=0.6) achieves 9.77e-3 relerr at -25.7 ms (-8.5%)
model-scope: dense transformer prefix (GeGLU MLP, hidden 2048, intermediate 16384)
preconditions: GEMMs are compute-bound at sm_87 BF16 peak (~24-27 TFLOP/s) where weight-only quantization cannot cut compute; native INT8 MMA (mma.m16n8k32.s8, INT32 accum) with fused epilogue dequantization and fused single-pass per-token activation quantization; SmoothQuant scales folded into preceding norm
failure-modes: naive per-token W8A8 without SmoothQuant collapsing on per-channel activation outliers (9.0-9.2e-2 relerr); multi-kernel dynamic activation quantization erasing the INT8 GEMM gain; quantizing down_proj (highest error, smallest speed share); assuming per-layer or per-role errors add monotonically; deploying when upstream quantization already leaves <0.2e-3 headroom below a strict 8e-3 tolerance
---

## Hardware & Mathematical Mechanism

On `sm_87` (Ampere embedded), there are no FP8 Tensor Cores, and BF16 Tensor Cores saturate around `~24-27 TFLOP/s` (`~40%` of theoretical peak). When large-`M` prefill GEMMs (`M = 968`) consume `~54%` of GPU-busy time at this BF16 compute ceiling, weight-only quantization saves zero compute — both operands must be INT8 (**W8A8**, `mma.m16n8k32.s8` with INT32 accumulation) with fused FP32 epilogue dequantization (`s_act[m] * s_w[n]`).

**Why naive W8A8 fails numerically:** Weight-only INT8 error is `< 1e-2`, yet naive per-token W8A8 produces `9.2e-2` (`gate`), `9.0e-2` (`up`), and `3.6e-2` (`down`) per-GEMM relative error despite `1.34x / 1.29x / 3.78x` GEMM speedups. The error originates entirely in large per-channel activation outliers that compress normal channels into a few INT8 levels.

**SmoothQuant recovery:** Migrating outliers via per-input-channel scales $s_j = \max(|X_{:,j}|)^\alpha / \max(|W_{:,j}|)^{1-\alpha}$ preserves the exact linear identity $(X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W^T) = X W^T$. Folding $s^{-1}$ into the preceding normalization weights lets `gate` and `up` share one scale vector and one **fused single-pass** per-token activation quantization kernel (multi-kernel quantization erases the GEMM speedup), dropping per-GEMM error to `<= 1.6e-2 / 1.5e-2 / 1.1e-2`.

**Non-monotonic role/layer sensitivity (end-to-end vs `~303 ms` baseline):**

| Quantized MLP Roles | Layer Mask | SmoothQuant $\alpha$ | E2E `relerr` | E2E $\Delta t$ |
| --- | --- | ---: | ---: | ---: |
| `down` only | `skip2` / `all` | `0.5` | `2.54e-2` / `3.71e-2` | `-8..-11 ms` |
| `gate, up` | `skip2` | `0.5` | `1.17e-2` | `-24..-26 ms` |
| `gate, up` | `all` | `0.5` | `1.56e-2` | `-35.8 ms` |
| **`gate, up`** | **`skip2`** | **`0.6`** | **`9.77e-3`** | **`-25.7 ms (-8.5%)`** |
| `up, down` | `skip2` | `0.5` | `3.32e-2` | `-27.4 ms` |
| `gate, down` | `skip2` | `0.5` | `1.76e-2` | `-28.4 ms` |
| `gate, up, down` | `skip2` / `all` | `0.5` | `1.37-2.54e-2` / `2.54-5.08e-2` | `-38..-53.9 ms` |

Notice that `down_proj` carries the worst error for the smallest latency win, error is non-additive (`gate,down < down < up,down`), and layer skipping is non-monotonic (`skip6` `1.17e-2` > `skip2` `9.77e-3`).

## Actionable Rule

1. Confirm compute-boundedness via `nsys`/`ncu` before using W8A8; use weight-only quantization only for bandwidth-bound stages.
2. Fuse both per-token activation quantization (input prologue) and `(s_act * s_w)` dequantization (GEMM epilogue); never materialize separate quantization/dequantization passes.
3. Apply SmoothQuant (`alpha = 0.5-0.6`) folded into the preceding norm, and mask W8A8 selectively to `gate, up` (skipping the most sensitive early/late layers) while keeping `down_proj` in BF16.
4. For sub-`1e-2` error budgets, add per-group (`g = 128`) weight scaling (`alpha = 0.7`, per-GEMM `<= 1.24e-2`) and budget against downstream stage error (e.g. if another stage already consumes `7.81e-3` of an `8e-3` cap, `< 0.19e-3` remains).

## Verification & Falsifier

- Measure both isolated per-GEMM `rel-L2` against BF16/FP32 and full composed end-to-end output `relerr` (especially when prefix hidden states feed multi-step downstream decoders).
- Verify native `IMMA.16832.S8` SASS emission and paired-A/B latency reduction; falsify any configuration whose error relies on accidental cancellation against a lossy baseline.

## Pitfalls

- Vendor library INT8 GEMM APIs on embedded `sm_87` may return unsupported-status errors for arbitrary shapes; a direct `mma.m16n8k32.s8` tiled kernel with fused epilogue avoids both API gaps and extra memory round-trips.
- Per-GEMM relative error does not predict composed end-to-end error linearly because quantization noise can either amplify or partially cancel across layers and downstream steps.
