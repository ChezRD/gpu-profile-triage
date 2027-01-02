---
id: blockscaled-fp8-scope-by-M
op: gemm.projection
technique: M-scoped-blockscaled-fp8-dispatch
bottleneck: accuracy-parity
hardware: NVIDIA sm_100 (Blackwell)
regime: FP8 prefill projections across both small-M (B=1, M=15-128) and large-M (batched, M=8192)
verdict: CONDITIONAL
effect: Block-scaled FP8 (1x128/128x128, UE8M0 scales) cuts large-M GEMM time to 0.810x rowwise FP8 (-13.5% e2e, 38.94 -> 33.68 ms at M=8192) with 98.0% top-1 parity, but UE8M0 scale coarseness degrades small-M (B=1) teacher-forced top-1 from 99.2% to 96.9%.
model-scope: dense decoder and MoE transformer
preconditions: Blackwell tcgen05 block-scaled FP8 MMA hardware; K and N multiples of 128; fused group-128 activation quantization emitting TMA-aligned column-major UE8M0 scales without host sync
failure-modes: applying UE8M0 block-scaled FP8 unconditionally to small-M B=1 prefill drops top-1 agreement below 98%; emitting unaligned scales requires a separate scale-layout transform kernel that breaks graph capture or erases GEMM gains; validating FP8 GEMM backends only at B=1 misses batch-shape-dependent numerical divergence at B>=8
---

## Hardware & Mathematical Mechanism

On Blackwell (`sm_100`), hardware block-scaled FP8 tensor-core MMA (`tcgen05`) mandates **UE8M0** (unsigned power-of-two exponent, zero mantissa bits) scale factors on $1 \times 128$ activation blocks and $128 \times 128$ weight blocks. Compared to rowwise FP8 (`FP32` scale per activation row and per weight output channel across full $K$):

- **Finer $K$-granularity:** Localizing scales to 128-element $K$-blocks reduces outlier suppression across long $K$ reductions.
- **Coarser scale mantissa:** Rounding each block scale up to the nearest power of two ($2^{\lceil \log_2 s \rceil}$) wastes up to 1 factor of $2\times$ dynamic range (~0.5-1 bit of effective precision per block).

This creates opposite accuracy and latency regimes along the token dimension $M$:

| Regime | Block-scaled FP8 (UE8M0, $1\times 128$) | Rowwise FP8 (FP32 full-$K$) | Hardware effect |
|---|---|---|---|
| Large-$M$ batched prefill ($M \approx 8192$) | 98.0% top-1 (PASS), 0.810x GEMM time, -13.5% e2e | 97.9% top-1 (borderline/FAIL), 1.00x GEMM | Compute-bound; 19% GEMM gain dominates |
| Small-$M$ prefill ($B=1, M \approx 15\text{--}128$) | 96.9% top-1 (FAIL, ~3 extra argmax flips) | 99.2% top-1 (PASS) | UE8M0 quantization noise perturbs short KV/logit trajectories |

Because the two quantization schemes have complementary edge sensitivities, routing by $M$ passes accuracy gates that neither path passes alone. Furthermore, FP8 GEMM kernel selection is part of the numerical contract across batch sizes: alternative FP8 kernel families can match exact outputs at $B=1$ while diverging at $B=8$ due to differing accumulation orders or scale-rounding implementations.

## Actionable Rule

1. **Dispatch by $M$:** Route large-$M$ projections (batched prefill, $M$ above the crossover where GEMM speedup amortizes quant overhead) to `tcgen05` block-scaled FP8, and keep small-$M$ ($B=1$) prefill on rowwise FP32-scaled FP8.
2. **Fuse activation quantization and scale layout:** Emit `E4M3` activations and TMA-aligned, column-major UE8M0 scales in a single graph-capturable kernel (fusing preceding gated activations such as SiLU-mul when feeding MLP down-projections). Never run a separate runtime scale-repacking kernel.
3. **Pre-pack weights once at initialization:** Convert weights to $128\times 128$ FP8 with pre-transformed UE8M0 scale layout only for layers/paths scoped to block-scaled execution, and warm-compile JIT kernels prior to CUDA graph capture.
4. **Qualify every registered batch shape:** Validate numerical parity independently at $B=1$ and every batched shape ($B=8, 16, \dots$), never assuming $B=1$ parity transfers.

## Verification & Falsifier

- Microbenchmark block-scaled vs rowwise FP8 GEMM-only across exact model `(M, N, K)` shapes; stop if GEMM speedup does not exceed fused quantization overhead at target $M$.
- Run teacher-forced top-1 and logit-error parity separately on small-$M$ ($B=1$) and large-$M$ (batched) prompts rather than a single aggregate score.
- Inspect `nsys` / captured graph nodes to confirm zero runtime scale-transform kernels and zero host synchronizations.

## Pitfalls

- Pre-packing both rowwise and block-scaled weight copies doubles weight VRAM for scoped layers; budget VRAM explicitly before dual-path dispatch.
- UE8M0 power-of-two rounding cannot be fixed by increasing $K$-block count; if $K$ or $N$ is not a multiple of 128, padding overhead and boundary scale inaccuracy compound.
- Passing $B=1$ output-hash parity does not qualify an FP8 GEMM kernel family for batched execution.
