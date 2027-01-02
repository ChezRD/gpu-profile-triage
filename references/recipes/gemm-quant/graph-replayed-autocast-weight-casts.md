---
id: graph-replayed-autocast-weight-casts
op: gemm.projection
technique: pre-cast-constant-weights-outside-graph
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: FP32 weight checkpoints executed under scoped mixed-precision autocast inside captured CUDA graphs
verdict: WIN
effect: Pre-casting constant FP32 projection/convolution weights once into persistent FP16/BF16 buffers deletes 300 of 432 cast kernels per forward (15.833 -> 4.967 ms/frame, saving ~10.5 ms/frame = 4.7% of a 222.38 ms captured region) with exact 0.000e+00 rel-L2 bit identity.
model-scope: diffusion transformer and any FP32 checkpoint running mixed-precision inference
preconditions: model weights are stored in FP32 while GEMM/Conv operators execute in FP16/BF16 under scoped mixed-precision casting; sufficient free VRAM exists to hold the persistent half-width weight copy; persistent cast buffers outlive any captured GPU graph referencing their device pointers
failure-modes: mutating canonical FP32 parameter storage in-place breaks parameter immutability checks or FP32-only operators; casting LayerNorm/RMSNorm affine weights that mixed precision keeps in FP32 alters numerics rather than hoisting an identical cast; freeing or reallocating pre-cast buffers invalidates device pointers baked into captured CUDA graphs
---

## Hardware & Mathematical Mechanism

Scoped automatic mixed precision casts FP32 weights to FP16/BF16 on entry to every linear/convolution operator and caches the cast only for the lifetime of the active precision scope. When an iterative rollout or denoising loop enters and exits the precision scope once per forward pass, the cache flushes every iteration and every weight tensor is re-cast from scratch.

**CUDA graph capture freezes this waste permanently:** capturing the forward pass records every FP32-to-FP16 cast kernel directly into the graph topology. During replay, host launch overhead looks low and GPU utilization looks high, masking the redundant memory traffic entirely inside the graph.

The exact DRAM traffic wasted per forward pass across $N_{\text{param}}$ FP32 weights/biases is:

$$\text{Bytes}_{\text{cast/fwd}} = 6 \cdot N_{\text{param}} \quad (\text{4 B FP32 read} + \text{2 B FP16/BF16 write})$$

For a 607.9M-parameter diffusion transformer, each forward pass moves **3.6 GB** (36 GB across 10 denoiser steps per frame) purely copying immutable constants — measured as **300 cast kernel launches** per forward costing **~10.5 ms/frame** (4.7% of a 222.38 ms captured region).

Hoisting the cast out of the forward pass into persistent FP16/BF16 weight shadows produces the **exact same bit pattern** (identical rounding mode) as runtime casting, yielding bit-exact outputs (`rel-L2 = 0.000e+00`, cosine `1.000000`, 0 differing bytes across 24.88M output bytes).

## Actionable Rule

1. Audit kernel profiles of captured mixed-precision graphs for FP32-to-FP16/BF16 copy/cast kernels whose per-forward launch count matches the exact count of linear/conv weight + bias tensors (e.g., $16 \text{ blocks} \times 18 + 12 = 300$).
2. Pre-cast constant FP32 weights and biases of GEMM/Conv operators once before graph capture into persistent FP16/BF16 device buffers, routing forward lookups to the pre-cast buffers without mutating canonical FP32 parameters if checkpoint immutability is required.
3. Leave normalization affine weights (LayerNorm/RMSNorm) and any operator executed in FP32 untouched so numerical semantics remain strictly identical.
4. Keep the pre-cast buffers alive for the full lifetime of every captured graph that references them.

## Verification & Falsifier

- Profile the captured forward region in `nsys`/`ncu` before and after hoisting: verify weight-cast kernel launches drop by the exact count of hoisted parameter tensors and kernel-group time falls proportionally to $6 \cdot N_{\text{param}} / \text{BW}_{\text{DRAM}}$.
- Verify bit-exact parity (`rel-L2 = 0.0`, 0 differing output bytes) across full multi-step rollouts; any non-zero error indicates an FP32-path parameter was erroneously cast.

## Pitfalls

- Holding both canonical FP32 weights and persistent FP16 shadows increases static weight VRAM by 50% (1.5x FP32 footprint); verify VRAM headroom before enabling.
- When maintaining multiple model arms/graphs concurrently (e.g., paired A/B benchmarking), ensure each graph binds its own valid persistent buffer lifetime.
- Modules that bypass standard attribute lookup to read raw parameter tables directly will silently miss shadow bindings and keep launching cast kernels.
