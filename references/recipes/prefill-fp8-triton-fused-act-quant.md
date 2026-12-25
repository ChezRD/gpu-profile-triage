---
id: prefill-fp8-triton-fused-act-quant
op: gemm.projection
technique: single-pass-fused-per-token-fp8-quant
bottleneck: memory-bandwidth
hardware: NVIDIA sm_120 (Blackwell 8 GB VRAM; generalizes to any FP8-capable GPU)
regime: prefill B=1 at 4K context (M=4096, K=2048), per-token rowwise FP8 E4M3 activation quantization inside CUDA graph capture
verdict: CONDITIONAL
effect: Replacing multi-pass unfused `amax / divide / cast` activation quantization with a single-pass fused rowwise E4M3 kernel accelerated the quant op 39.7x (0.717 -> 0.018 ms at M=4096, K=2048, bit-exact), yielding +3.2% clean end-to-end 4K prefill throughput (8833 -> 9112 tok/s), strictly bounded by Amdahl's law (~16 ms / ~500 ms wall time).
model-scope: any FP8-prefill transformer using dynamic per-token E4M3 activation quantization
preconditions: no faster native/vendor fused quantization kernel is available; activations use per-token (rowwise) FP8 E4M3 scaling; fused kernel is graph-capturable with zero host synchronization
failure-modes: expecting a 40x operator speedup to yield >5% end-to-end prefill speedup when the quant ops total only ~3% of prefill wall time; mistaking cross-session laptop thermal/power variance (+-10-40%) for a +14% speedup; violating bit-exactness against the unfused reference at non-power-of-two K
---

## Hardware & Mathematical Mechanism

Dynamic per-token (rowwise) FP8 E4M3 activation quantization transforms $X \in \mathbb{R}^{M \times K}$ into quantized values $Q$ and per-row scales $s_i$:

$$s_i = \frac{\max_{j} |X_{i,j}|}{448.0}, \qquad Q_{i,j} = \text{cast}_{\text{E4M3}}\!\left(\text{clamp}\!\left(\frac{X_{i,j}}{s_i},\, -448,\, 448\right)\right)$$

An unfused multi-pass implementation executes separate `abs`/`amax`, scale-divide, clamp, and FP8-cast kernels, reading and writing the full $[M, K]$ activation tensor (16 MB in BF16 at $M=4096, K=2048$) multiple times across DRAM plus extra kernel-launch overhead (`0.717 ms/op`).

A **single-pass fused rowwise kernel** maps one CTA/warp group per token row (or row tile), loads the row once into registers/SMEM, computes the row `amax` via warp/block reduction in FP32, derives $s_i^{-1}$, and immediately scales and writes FP8 E4M3 outputs plus $s_i$—eliminating all intermediate global memory passes and host syncs while remaining CUDA-graph-capturable:

| Scope | Unfused multi-pass | Single-pass fused | Gain |
|---|---:|---:|---:|
| Operator (`M=4096, K=2048`) | 0.717 ms | **0.018 ms** | **39.7x** (bit-exact) |
| End-to-end 4K prefill (23 layers, ~500 ms wall) | 8,833 tok/s | **9,112 tok/s** | **+3.2%** |

By Amdahl's law, removing $23 \times (0.717 - 0.018)\text{ ms} \approx 16.1\text{ ms}$ from a ~500 ms prefill has a hard mechanistic ceiling of **~3.2%**, regardless of how large the standalone operator ratio (`39.7x`) appears.

## Actionable Rule

1. Always fuse per-token dynamic FP8 activation quantization (`abs -> row amax -> scale -> E4M3 cast`) into a single graph-capturable kernel with zero host synchronization, selecting the fastest available native or DSL-generated fused kernel over unfused fallback chains.
2. Compute the exact Amdahl ceiling ($\Delta t_{\text{op}} \times N_{\text{sites}} / t_{\text{e2e}}$) before end-to-end benchmarking so thermal/clock variance on mobile GPUs is never misattributed to the kernel.
3. Prefer a native fused kernel if present, falling back to a custom fused tile kernel before ever hitting a multi-pass eager fallback.

## Verification & Falsifier

- Verify bit-exactness of both quantized E4M3 tensor $Q$ and per-row FP32 scales $s$ against the unfused reference at target $K$ (e.g., $K = 2048$) and verify full-model greedy token parity (`126/128` unchanged).
- Run same-session interleaved A/B timings with pinned clocks (where supported) to isolate the ~3% gain from cross-session thermal drift.
- Falsifier: if measured end-to-end gain far exceeds the Amdahl ceiling (e.g., `+14%` when operator delta totals only `~3%` of wall time), suspect cross-session thermal/boost-clock drift or cold-start contamination and discard the measurement.

## Pitfalls

- Reporting cross-session laptop GPU prefill numbers (`7996 -> 9112 tok/s`, `+14%`) when thermal throttling causes $\pm 10\text{--}40\%$ session-to-session noise that dwarfs a 3% real gain.
- Ignoring zero-row edge cases ($\max |X_{i,j}| = 0$) where dividing by $s_i = 0$ produces `NaN`; clamp $s_i = \max(\text{amax}/448.0, \epsilon)$.
- Assuming a fast standalone quant kernel closes the entire gap to a full fused-GEMM FP8 pipeline when weight quantization, epilogues, or attention dominate the remaining 97% of prefill time.
