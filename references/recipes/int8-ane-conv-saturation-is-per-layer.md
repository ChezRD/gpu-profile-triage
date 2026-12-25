---
id: int8-ane-conv-saturation-is-per-layer
op: gemm.projection
technique: per-layer-npu-int8-saturation-audit
bottleneck: accuracy-parity
hardware: Apple Silicon neural coprocessor (NPU/ANE, M4 16 GiB)
regime: prefill on padded 1024-token tiles across a 42-layer dense MLP offloaded to NPU per-channel symmetric INT8
verdict: ANTI
effect: Global per-channel symmetric INT8 weight quantization on fused NPU whole-MLP programs caused 27 of 42 layers to saturate at fixed hardware output ceilings (512.0 or 256.8-264.8) with rel-RMSE 23-577 vs FP64, collapsing end-to-end generation to 0/75 teacher-forced accuracy despite a single-layer probe reading only 1.73e-2 rel-RMSE.
model-scope: dense transformer MLPs compiled for fixed-point/INT8 neural coprocessor convolution pipelines
preconditions: per-channel symmetric INT8 weight quantization applied globally to fused gate/up/down MLP graphs on an NPU; quality estimated from a single sampled layer or GPU fake-quantize simulation
failure-modes: extrapolating one non-saturating layer's rel-RMSE (0.007-0.021) to all layers; trusting GPU quantize-dequantize (fake-quant) simulation to predict NPU internal fixed-point range behavior; assuming weight or activation maxima can predict which layers saturate
---

## Hardware & Mathematical Mechanism

When a fused SwiGLU MLP (`gate`, `up`, SiLU, elementwise product, `down`) is compiled with global per-channel symmetric INT8 weights onto an NPU convolution pipeline, numerical error does **not** degrade smoothly as quantization rounding noise. Instead, internal fixed-point intermediate scaling/accumulation overflows clip outputs hard at fixed architectural ceilings:

- **27 of 42 layers (saturated):** Outputs clamp at exact fixed ceilings (`512.0` or `256.8–264.8`), yielding `rel-RMSE = 23..577` against an FP64 reference. Feeding 27 clipped MLP layers end-to-end destroys token trajectories deterministically (`0/42` and `0/33` teacher-forced accuracy; non-language free-running output).
- **15 of 42 layers (non-saturating, indices `{0,2,3,4,5,12,15,17,18,19,20,21,23,24,25}`):** Measure `rel-RMSE = 0.007–0.021`. Sampling layer 20 alone reported `1.73e-2`, falsely suggesting a mild, recoverable quantization loss.
- **Non-separability by tensor statistics:** Neither weight maxima nor activation magnitudes separate broken layers from healthy ones—healthy layers reach weight maxima of `gate 1.195 / up 1.203 / down 1.461`, while saturated layers drop as low as `0.467 / 0.482 / 0.828`, and layers with the smallest activation spreads (e.g., layer 16) still saturate. The saturation trigger lies inside the NPU compiler's internal quantized conv scale/range selection, making software fake-quantization (quantize-dequantize on GPU) categorically invalid as a proxy.

## Actionable Rule

1. Never approve NPU INT8 weight quantization from a single-layer probe or a GPU fake-quantization simulation; evaluate **every single compiled NPU layer program** independently against an FP64 reference using real activations.
2. For fused MLP offload on this NPU architecture, default to the **FP16 path with per-layer intermediate scale fitting** rather than global INT8 quantization.
3. If memory residency strictly requires mixed INT8/FP16 across layers, restrict INT8 strictly to the empirically verified non-saturating layer subset and re-verify full end-to-end compounding error.

## Verification & Falsifier

- Run every compiled layer $l \in [0, L-1]$ on real prefill activations and assert both `rel-RMSE < threshold` and absence of hard output clipping (`max |y_l|` not pinned to power-of-two/fixed ceilings such as `256.x` or `512.0`).
- Falsifier: any single layer exhibiting `rel-RMSE > 1.0` or flat output clamping at a fixed ceiling immediately disqualifies uniform INT8 offload for the full model.

## Pitfalls

- Picking a middle layer (e.g., layer 20) as a "representative" proxy; 15/42 layers look completely benign in isolation while the majority saturate catastrophically.
- Assuming smaller weight norms or smaller input activation ranges guarantee immunity from NPU fixed-point intermediate saturation.
- Auditing only op-level cosine similarity without inspecting raw output maxima and teacher-forced end-to-end token accuracy.
