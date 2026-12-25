---
id: ane-program-can-execute-wrongly-under-identical-bytes
op: e2e.pipeline
technique: compiled-npu-numerical-parity-validation
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory SoC with neural coprocessor (M4 16 GiB NPU + CPU)
regime: cached or freshly compiled NPU graph artifacts executed across heterogeneous compute units
verdict: ANTI
effect: Identical compiled artifact byte counts do not guarantee numerical parity on NPU hardware; in observed validation, 23 of 42 compiled programs failed device numerical parity despite matching expected artifact byte sizes.
model-scope: any neural network offloaded to a fixed-function neural coprocessor (NPU)
preconditions: Compiled model programs are cached, reused, or rebuilt across CPU-only and CPU+NPU execution policies.
failure-modes: Relying on artifact byte-size or structural checksums allows silent FP16/fixed-point lowering regressions, rounding divergence, or miscompiled NPU subgraphs to pass into production.
---

## Hardware & Mathematical Mechanism

Fixed-function neural coprocessors (NPUs) compile high-level tensor graphs into hardware-specific microcode, tiled DMA schedules, and reduced-precision datapath ops (typically FP16/INT8 with hardware-specific accumulation order and clamping). Two compiled artifacts—or a single artifact dispatched under different compute-unit placement policies (CPU-only vs CPU+NPU)—can share identical on-disk byte counts while executing distinct lowered kernels, fused layout transforms, or quantized approximations.

Consequently, file-size checks and metadata hashes verify only storage integrity, not mathematical equivalence $f_{\text{NPU}}(x) \approx f_{\text{ref}}(x)$ over the actual activation distribution.

## Actionable Rule

1. Never use compiled artifact byte count or static cache presence as a proxy for numerical correctness on NPU targets.
2. Validate every compiled program on representative real-activation inputs (not synthetic zeros or unit-variance noise alone) by comparing layer-by-layer outputs against the FP32/reference implementation.
3. Run differential checks explicitly under both **CPU-only** and **CPU + NPU** dispatch policies to isolate NPU lowering bugs from graph-construction bugs.

## Verification & Falsifier

- Feed captured real-model activations into every compiled subgraph under (a) reference FP32/FP16 implementation, (b) CPU-only runtime execution, and (c) CPU+NPU runtime execution.
- Compute per-output max absolute error, rel-L2 error, and cosine similarity; reject any program exceeding the numerical tolerance even when artifact byte size and schema match identically.

## Pitfalls

- Zero-filled or small-magnitude synthetic test tensors often hide FP16 dynamic-range overflow (`> 65504`) and NPU-specific saturation bugs that appear immediately on real hidden states.
- A program passing under CPU-only execution can still silently diverge when partitioned onto the NPU if specific ops trigger different lowering passes or precision casts.
