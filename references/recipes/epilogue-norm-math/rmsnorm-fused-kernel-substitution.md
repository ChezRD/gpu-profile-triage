---
id: rmsnorm-fused-kernel-substitution
op: rmsnorm
technique: single-pass-fused-rmsnorm-kernel
bottleneck: launch-overhead
hardware: NVIDIA sm_100 / sm_103 (Blackwell)
regime: single-batch (B=1) graph-captured decode
verdict: WIN
effect: Replacing an unfused ~7-kernel RMSNorm sequence (pow/mean/rsqrt/mul chain) with a single fused RMSNorm kernel cuts end-to-end B=1 decode latency 1.33x on sm_100 (18.14->13.65 ms/tok) and 1.56x on sm_103 (5.18->3.31 ms/tok) at >=99.2% top-1 parity
model-scope: any
preconditions: launch-bound single-batch decode path (eager or graph-captured); unfused multi-kernel normalization chain present on the hot path
failure-modes: rejecting a correct fused kernel because its FP32 warp/CTA reduction order differs by <=1 ULP from sequential multi-kernel ops and fails bit-exact or overly tight 1e-4 op-level allclose checks
---

## Hardware & Mathematical Mechanism

Unfused eager RMSNorm decomposes $y_i = \frac{x_i}{\sqrt{\frac{1}{H}\sum_j x_j^2 + \epsilon}} \cdot w_i$ into `~7` separate pointwise and reduction GPU kernel launches (`square -> sum -> div -> add_eps -> rsqrt -> mul_x -> mul_w`), writing and re-reading intermediate vectors through L2/DRAM between every launch.

In `B = 1` decode, every layer runs two or more RMSNorms over a tiny `[1, H]` vector (`~4-16 KB`), putting execution solidly in the **launch-bound** regime (`t_fixed >> bytes / BW`). Replacing the 7-kernel chain with a single fused warp/CTA-reduction kernel produces a **super-linear** speedup relative to raw byte savings because each eliminated launch also removes an inter-kernel scheduling bubble inside the captured CUDA Graph:

| Hardware | Unfused Multi-Kernel Decode | Fused Single-Pass RMSNorm | End-to-End Speedup |
| --- | ---: | ---: | ---: |
| `NVIDIA sm_100` | `18.14 ms/tok` | `13.65 ms/tok` | **`1.33x`** |
| `NVIDIA sm_103` | `5.18 ms/tok` | `3.31 ms/tok` | **`1.56x`** |

The fused kernel accumulates `sum(x^2)` internally in FP32 across warp shuffles / block reductions, which changes floating-point addition order relative to an unfused reduction tree (`<= 1` ULP difference).

## Actionable Rule

- Always fuse RMSNorm (and, where adjacent, `residual_add + RMSNorm`) into a single register/SMEM-resident pass on decode paths; never leave `pow/mean/rsqrt/mul` unfused in `B = 1` serving.
- Evaluate fused reduction kernels against FP32/FP64 ground truth (`ULP` / `rel-L2`) and end-to-end teacher-forced top-1 parity (`>= 99.2%`), never against a bit-exactness bar tied to an unfused multi-kernel reference.

## Verification & Falsifier

- Inspect the captured graph or `nsys` kernel trace to confirm `~7` normalization launches collapse to `1` fused kernel per norm site and measure end-to-end `ms/tok` drop.
- Verify `<= 1-2` ULP deviation against FP64 reference and confirm end-to-end teacher-forced top-1 parity passes alongside a negative control that convicts real bugs.

## Pitfalls

- **False rejection under bit-exact gates:** Because floating-point addition is non-associative, a mathematically superior single-pass FP32-accumulate RMSNorm will fail both bit-exact equality and tight `atol = rtol = 1e-4` op-level checks against an unfused BF16/FP16 reference.
- On higher-throughput GPUs (`sm_103` vs `sm_100`), fixed per-launch scheduling gaps represent a larger share of total step time, making normalization fusion even more valuable (`1.56x` vs `1.33x`).
