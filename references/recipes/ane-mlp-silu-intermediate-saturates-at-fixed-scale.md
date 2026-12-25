---
id: ane-mlp-silu-intermediate-saturates-at-fixed-scale
op: gemm.projection
technique: per-layer-power-of-two-intermediate-scaling
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory NPU (M4)
regime: prefill, padded 1024-token tiles, dense transformer MLP (2048-6144-2048, SiLU)
verdict: WIN
effect: Reduces rel-RMSE vs FP64 oracle on saturated MLP layers from 0.073-0.936 to 0.0002-0.0005 (beating fixed-scale clean layers at ~0.0007) and restores teacher-forced and free-running output parity.
model-scope: dense GQA decoder
preconditions: Fused whole-MLP NPU FP16 program carrying the SiLU(g)*u intermediate at a fixed power-of-two scale across layers whose true activation maxima span orders of magnitude.
failure-modes: Fitting scales on synthetic inputs instead of captured production activations; hardcoding a fixed subset of layers instead of fitting every layer at compile time; assuming the IEEE FP16 max (65,504) is usable when the NPU effective saturation ceiling sits near 2^15.
---

## Hardware & Mathematical Mechanism
In a fused FP16 NPU MLP pipeline (gate/up 1x1 convolutions, `SiLU(x) = x / (1 + exp(-x))`, elementwise product `SiLU(g) * u`, down convolution), inputs are prescaled by `2^{s_in}` and the intermediate product is carried at `2^{s_down}` to preserve mantissa precision on small magnitudes.

When a single global exponent `s_down` (e.g. `s_down = 8`) is reused across all layers, layers with large outlier activations (typically initial attention-sink tokens) exceed the NPU hardware's effective FP16 ceiling. On M4 NPU FP16 pipelines, the saturation boundary lies between `16,945` (clean) and `34,431` (saturated) at `2^8` scale—roughly `2^15`, half the IEEE-754 FP16 maximum (`65,504`). Rather than producing `NaN`/`Inf`, the hardware clamps outputs to fixed ceilings, concentrating ~100% of squared error into the top ~1% outlier rows while leaving normal rows intact.

Choosing an exact per-layer power-of-two scale:
`s_down(l) = floor(log2(16384 / act_max(l)))`
keeps `act_max(l) * 2^{s_down(l)} <= 16384` (leaving headroom below `2^15`). Because scaling by `2^s` only shifts the FP16 exponent without touching mantissa bits, rescaling is exact and preserves the external I/O contract (input at `2^{s_in}`, output at true scale) and compiled program size.

## Actionable Rule
1. Capture real production/calibration MLP intermediate activations per layer (including sequence-start attention-sink tokens); never calibrate on Gaussian or uniform synthetic tensors.
2. For every layer `l`, compute `s_down(l)` as the largest integer `s` satisfying `act_max(l) * 2^s <= 16384` and fold `2^{s_down(l)}` / `2^{-s_down(l)}` into the fused graph around `SiLU(g) * u`.
3. Apply per-layer fitting uniformly across all layers at compile time rather than patching a static allowlist—even non-saturated layers improve mantissa utilization (e.g. `~7e-4` -> `~4e-4` rel-RMSE vs FP64).

## Verification & Falsifier
- **Offline predictor:** Flag any layer where `act_max(l) * 2^{s_down} > 16384` (danger zone above `~2^15`) before compiling.
- **Per-layer FP64 oracle audit:** Run captured real activations through each compiled NPU MLP layer and compute rel-RMSE against an FP64 reference. Saturation exhibits `rel-RMSE >> 1e-3`, zero `NaN`/`Inf`, and nearly all squared error localized in the worst `~1%` of token rows.
- **Success criterion:** Every layer achieves `rel-RMSE <= 1e-3` vs FP64 with no outlier-row clamping, and teacher-forced/free-running generation matches the reference GPU/FP64 path.

## Pitfalls
- **Workload-dependent saturation set:** Different prompt distributions shift which layers trigger outlier sink activations; a hardcoded layer subset breaks silently on new inputs.
- **FP16 vs INT8 failure modes:** The same fixed-scale design fails much more broadly on INT8-quantized NPU convolutions (affecting a majority of layers via tighter integer clipping); INT8 paths require separate per-layer range analysis.
- **Synthetic calibration blind spot:** Random normal inputs lack attention-sink spikes and hide `2^15` saturation completely until end-to-end inference degrades.
