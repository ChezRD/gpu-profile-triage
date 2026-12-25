---
id: flux-vae-mid-attention-sm100
op: attention.prefill
technique: fused-spatial-attention-dispatch
bottleneck: dispatch-fallback
hardware: NVIDIA sm_100 (Blackwell)
regime: batch-1 diffusion VAE decode with spatial mid-block self-attention
verdict: WIN
effect: Ensuring VAE mid-block spatial attention dispatches to a hardware-fused Blackwell attention kernel instead of an unfused fallback cuts full VAE decode latency by 12.8% (20.97 -> 18.29 ms)
model-scope: diffusion transformer / latent VAE decoder
preconditions: spatial latent resolution produces head dimensions and sequence lengths supported by fused Blackwell attention kernels; inputs and precision (FP16/BF16) match hardware-accelerated attention paths
failure-modes: silent fallback to unfused O(S^2) attention when latent resolution, head dimension, or tensor contiguity fails backend preconditions; benchmarking mid-block attention in isolation without checking end-to-end VAE decode and image-level numerical fidelity
---

## Hardware & Mathematical Mechanism

In latent diffusion decoders (VAE), the mid-block applies full spatial self-attention over $S = H_{\text{lat}} \times W_{\text{lat}}$ latent tokens (`B = 1`). Unlike autoregressive KV decode, this attention is non-causal, symmetric ($Q, K, V \in \mathbb{R}^{B \times H \times S \times D}$), and executes once at the bottleneck spatial resolution.

If tensor layout (e.g. non-contiguous spatial transpose from NCHW to BHSD), head dimension, or precision causes the runtime to miss its fused FlashAttention/Blackwell attention kernel, it falls back to unfused $QK^T \to \text{softmax} \to PV$ materialization (`O(S^2)` global memory traffic and extra launches). Routing cleanly to a fused Blackwell kernel keeps the $S \times S$ attention matrix in SRAM/registers, cutting full VAE decode time on `sm_100` from `20.97 ms` to `18.29 ms` (`-2.68 ms`, `-12.8%`).

## Actionable Rule

- Enforce contiguous, properly aligned `(B, H, S, D)` inputs and FP16/BF16 precision into the VAE mid-block attention so hardware-fused Blackwell kernels are always selected.
- Audit the actual dispatched GPU kernel name on every target output resolution (`H_lat * W_lat` grows quadratically with image resolution and can cross heuristic thresholds).
- Measure full end-to-end VAE decode time with all convolution and normalization settings held constant.

## Verification & Falsifier

- Capture a GPU trace with `nsys` or `ncu` and confirm a single fused FlashAttention-class kernel executes for the VAE mid-block (zero materialized `S x S` softmax kernels).
- Verify matched-input, matched-precision end-to-end VAE decode latency reduction and check decoded image numerical parity (`PSNR` / `rel-L2` / max-abs error) against FP32 reference across every supported resolution.

## Pitfalls

- Resolution changes alter $S = (H/8)(W/8)$ quadratically; a dispatch path verified at `512x512` (`S = 4096`) can silently fall back or change tiling efficiency at `1024x1024` (`S = 16384`) or non-square aspect ratios.
- Measuring only the mid-attention op ignores layout-transpose overhead (`NCHW <-> BHSD`) required to satisfy fused-kernel stride constraints; always price the full VAE decoder.
