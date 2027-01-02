---
id: conv1d-silu-rope-kvstore-fused
op: gdn.recurrent
technique: single-kernel-pre-attention-chain-fusion
bottleneck: launch-overhead
hardware: NVIDIA GPU (CUDA sm_80-sm_120)
regime: single-token decode (M=1) on hybrid linear-attention (GDN/SSM) + full-attention decoders
verdict: WIN
effect: Eliminates tiny-grid kernel launch storms (<15 us/kernel) and redundant intermediate DRAM round-trips by fusing Conv1D, SiLU, L2-Norm, RoPE, and quantized KV storage into one register/SMEM-resident kernel.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: Pre-attention/pre-GDN stages operate elementwise or on narrow sliding windows per head/channel; intermediate tensors are not consumed outside the chain
failure-modes: Exceeding per-thread register budget causes local-memory spills; incorrect rotary/normalization ordering or quantized KV scaling breaks multi-turn state parity across recurrent snapshots
---

## Hardware & Mathematical Mechanism
During single-token decode ($M=1$), executing depthwise `Conv1D`, `SiLU`, `L2-Norm`, `RoPE`, and quantized KV-cache writeback as five separate kernels creates a sequence of tiny-grid launches (`avg < 15 us` each). Each unfused stage incurs both launch/barrier latency $t_{\text{fixed}}$ and a full DRAM write + read of intermediate activations:
$$t_{\text{unfused}} = \sum_{i=1}^{5} \left(t_{\text{fixed},i} + \frac{B_{\text{read},i} + B_{\text{write},i}}{\text{BW}_{\text{DRAM}}}\right)$$
Fusing the chain into a single CTA-per-head (or tile-per-channel-group) kernel keeps intermediate activations strictly in registers and SMEM, reducing DRAM traffic to a single read of inputs/conv-state and a single write of normalized/rotated outputs plus quantized KV blocks (`Q8_0` / 5-bit packed KV).

## Actionable Rule
1. Fuse `Conv1D -> SiLU -> L2-Norm -> RoPE -> quantized KV store` into one kernel operating on register/SMEM tiles.
2. Compute `SiLU(x) = x \cdot \sigma(x)` in fast FP32 via the 3-instruction `tanh.approx` identity:
   $$\sigma(x) = 0.5 + 0.5 \cdot \tanh(0.5x)$$
   while keeping L2-norm sum-of-squares accumulation in FP32 via warp shuffle reductions before normalizing and applying rotary pairs.
3. Quantize and pack K/V blocks directly from registers on epilogue writeback without materializing an FP16/BF16 staging buffer in global memory.

## Verification & Falsifier
- Inspect `nsys` kernel timeline to verify elimination of consecutive `< 15 us` glue launches and reduction in total decode launch count per layer.
- Check `cuobjdump`/`nvdisasm` and `ncu` for `0 B` local-memory spills and minimal DRAM sectors written.
- Validate numerical parity against an FP64 reference and confirm multi-turn replay determinism across recurrent state snapshots.

## Pitfalls
- Applying `tanh.approx` before L2-Norm requires verifying that approximation error (`~1-2 ULP`) stays within tolerance across extreme activation outliers.
- Fusing both K/V quantization and Conv1D state update into one CTA must preserve strict write-after-read ordering on the rolling convolution history buffer.
- Over-unrolling channel loops in the fused kernel can push register count past occupancy cliffs and spill to local memory, erasing bandwidth savings.
