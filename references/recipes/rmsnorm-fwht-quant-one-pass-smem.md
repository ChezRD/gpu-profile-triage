---
id: rmsnorm-fwht-quant-one-pass-smem
op: rmsnorm
technique: fused-rmsnorm-fwht-quantization-single-pass
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (CUDA, sm_61-sm_121)
regime: memory-bandwidth-bound pre-GEMM activation normalization, Hadamard rotation, and INT8/INT4 quantization
verdict: WIN
effect: Fusing RMSNorm, pure-integer FWHT butterfly rotation, and block absmax INT8/INT4 quantization into one register/SMEM pass eliminates 2 global DRAM round-trips per layer.
model-scope: any quantized transformer using Hadamard/FWHT activation rotation
preconditions: hidden dimension divisible by FWHT block size (power of 2) and quantization group size; row fits in per-CTA register file + SMEM
failure-modes: launching RMSNorm, FWHT, and quantization as 3 separate kernels incurs 2 extra global FP16/FP32 read+write round-trips per layer; multiplying by 1/sqrt(N) inside every butterfly stage wastes FP instructions instead of folding into the quantization scale
---

## Hardware & Mathematical Mechanism

For a token activation row $x \in \mathbb{R}^D$, executing RMSNorm, Fast Walsh-Hadamard Transform (FWHT), and INT8/INT4 quantization as three unfused kernels transfers:
- Kernel 1 (RMSNorm): read $x$ (FP16), write $y$ (FP16/FP32)
- Kernel 2 (FWHT): read $y$, write $z$ (FP16/FP32)
- Kernel 3 (Quant): read $z$, write $q$ (INT8/INT4) + scales

This incurs **2 unnecessary global memory round-trips** ($4D \cdot \text{sizeof(FP16/FP32)}$ bytes per token per layer) plus 2 extra kernel launches. Because all three operations are row-local and element/block-structured, they fuse cleanly into a single SMEM/register pass:

1. **Vectorized load + RMS:** Load row $x$ once via 128-bit loads (`LDG.E.128`) into registers/SMEM; accumulate $\sum x_i^2$ via warp shuffle + CTA reduction and compute $\text{inv\_rms} = \text{rsqrt}(\frac{1}{D}\sum x_i^2 + \epsilon)$ using `__frsqrt_rn` (or fast reciprocal-sqrt bit approximation `0x5f3759df - (bits >> 1)` + 1 Newton-Raphson step where precision permits).
2. **In-register / SMEM FWHT:** Scale normalized elements by weight $\gamma_i \cdot \text{inv\_rms}$ and execute radix-2 butterfly stages $(a', b') = (a + b, a - b)$ in registers (via warp XOR shuffles `__shfl_xor_sync`) and SMEM for cross-warp stages. Omit the $\frac{1}{\sqrt{N_{\text{blk}}}}$ normalization factor from the butterflies and fold it directly into the final quantization scale constant.
3. **Block absmax + packed store:** Compute per-group $\max_i |z_i|$ via warp XOR reduction, derive scale $s = \frac{\max |z_i|}{q_{\max} \cdot \sqrt{N_{\text{blk}}}}$, quantize, and pack INT8/INT4 outputs directly on global store (`STG.E.128`).

## Actionable Rule

1. Fuse RMSNorm + FWHT + group-wise INT8/INT4 activation quantization into a single kernel that reads raw FP16/BF16 activations once and writes only packed quantized integers + block scales.
2. Keep inner FWHT stages in registers via `__shfl_xor_sync` and use padded/swizzled SMEM only for cross-warp stages ($> 32$ elements) to avoid bank conflicts.
3. Fold the Hadamard normalization factor $1/\sqrt{N_{\text{blk}}}$ into the quantization scale factor rather than applying per-stage floating-point multiplies.

## Verification & Falsifier

- Compare fused quantized outputs and dequantized vectors against an FP64 reference implementation: verify bit-exact integer parity (or cosine similarity $\ge 0.999$ / rel-L2 within 1 ULP quantization error).
- Inspect SASS/PTX (`cuobjdump`/`nvdisasm`) and `ncu` DRAM sector counts: confirm zero intermediate global FP16/FP32 stores/loads and total DRAM bytes equal to $1\times$ input read + $1\times$ packed quant write.
- Run `compute-sanitizer` (memcheck, racecheck, synccheck) to verify SMEM synchronization across cross-warp FWHT stages.

## Pitfalls

- Power-of-two FWHT strides in SMEM cause 32-way bank conflicts unless SMEM indexing is XOR-swizzled or padded.
- Folding $1/\sqrt{N_{\text{blk}}}$ into the scale requires ensuring intermediate butterfly sums do not overflow FP16; accumulate butterflies in FP32 (or scaled integer) before quantizing.
- Using 1-step Newton-Raphson `rsqrt` bit tricks instead of `__frsqrt_rn` can shift boundary quantization bins on outliers; verify precision against FP64 before choosing the approximation.
