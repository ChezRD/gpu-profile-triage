---
id: norm-quant-fold-blockscale-fp8
op: rmsnorm
technique: bit-exact-fused-rmsnorm-blockscale-fp8-quant
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: batched FP8 prefill (B >= 16, T >= 128; N = B*T up to 8192) with group-128 UE8M0 block-scaled activation quantization
verdict: CONDITIONAL
effect: Folding group-128 UE8M0 FP8 quantization into the producer fused_add_rmsnorm epilogue eliminates ~82 MB/fold of BF16 write+reread traffic and speeds batched prefill by 1.6-2.2% (-0.68 ms at B16x512, 34.106 -> 33.418 ms) with 100% bit-exact outputs (503/512 top-1 parity); at B=1 the fold saves ~0 ms (-0.356 ms across 72 folds).
model-scope: dense GQA transformers using block-scaled FP8 (group-128 UE8M0) activation quantization
preconditions: The norm output is consumed exclusively by FP8 quantized projections (e.g., QKV and gate/up inputs, not post-attention o_proj); workload is batched prefill with large token count N = B*T; scale packing runs inside a captured GPU graph.
failure-modes: Altering the norm's FP32 reduction tree or BF16 intermediate rounding shifts output by >= 1 ULP and can tip a razor-edge FP8 accuracy gate; running the column-major TMA-aligned UE8M0 scale packer eagerly (~12.7 us launch overhead) instead of inside a captured graph (~1.58 us) erases the fusion gain; applying the fold to B=1 decode where bandwidth savings are negligible.
---

## Hardware & Mathematical Mechanism

In block-scaled FP8 prefill (`group = 128`, power-of-two `UE8M0` scales), every quantized projection normally runs two back-to-back memory-bound kernels: (1) `fused_add_rmsnorm` writes a BF16 tensor $Y \in \text{BF16}^{N \times H}$ to HBM, and (2) a standalone activation-quantization kernel immediately reads $Y$ back from HBM to compute per-128-element `amax`, `UE8M0` exponent scales, and FP8 E4M3 outputs.

Folding quantization directly into the `fused_add_rmsnorm` epilogue eliminates the intermediate BF16 write + reread (`2 x 2 B x 8192 x 2560 = ~82 MB` per fold) and one kernel launch boundary across all norm-fed projections (`qkv` and `gate_up`; `o_proj` reads attention output rather than a norm and cannot fold):

| Workload Shape | Latency Delta | Relative Speedup |
| --- | ---: | ---: |
| `B=16, T=512` (`N=8192`) | `-0.68 ms` (`34.106 -> 33.418 ms`) | `-2.0%` |
| `B=16, T=128` (`N=2048`) | — | `-1.6%` |
| `B=64, T=128` (`N=8192`) | — | `-2.2%` |
| `B=1` decode (`72` folds) | `-0.356 ms` | `~0%` (not worthwhile) |

Payoff is bounded because RMSNorm's own row reduction dominates total time while quantization arithmetic merely relocates.

### Bit-Exact Fusion Construction for Razor-Edge Quantized Gates

Quantized FP8 top-1 gates frequently sit within 1 token of the failure floor (`502/512 = 98.0%`). A 1-ULP rounding shift from changing thread/warp reduction order can silently flip tokens. To guarantee **bit-exact** parity with the two-kernel baseline:
1. Replicate the baseline norm's **exact** FP32 accumulation order and intermediate **BF16 rounding** of normed $x$ before quantization—making normed $x$ byte-identical.
2. Compute the group-128 `amax` over those exact BF16-rounded values: because `max` is strictly associative and commutative, its result is bit-identical across any thread/warp layout.
3. Replicate the exact `UE8M0` scale calculation (`fast_log2_ceil` / `fast_pow2`) and FP8 cast verbatim $\Rightarrow$ `residual`, `xq`, and `scale` are 100% bit-identical (`503/512 = 98.2%` top-1, matching/beating baseline).

### Separating TMA Scale Layout Packing

Block-scaled FP8 Tensor Core GEMMs require column-major, TMA-aligned `int32`-packed `UE8M0` scale layouts. Hand-packing TMA-aligned scales inside the fused norm epilogue adds register complexity and correctness risk. Instead, emit raw FP32 `UE8M0` scales from the fused kernel and invoke a dedicated TMA scale-packing kernel **under CUDA graph capture** (`1.58 us` GPU time in-graph vs `12.7 us` eager launch-bound), reproducing bit-identical packed scales cheaply.

## Actionable Rule

1. Before writing a fused norm-quant kernel on a tight FP8 accuracy gate, first substitute the exact target norm reduction into the unfused two-kernel pipeline and verify it passes the accuracy gate.
2. Preserve exact FP32 norm reduction order and intermediate BF16 rounding before group-128 `amax` and `UE8M0` quantization so outputs match the two-kernel path bit-for-bit.
3. Emit raw `UE8M0` scales in the fused epilogue and keep TMA-aligned scale packing as a lightweight graph-captured step (`~1.6 us`).
4. Gate the optimization to batched prefill (`B >= 16, T >= 128`) with large hidden dimensions where `2 * 2 * N * H` bytes constitute a meaningful HBM share.

## Verification & Falsifier

- Assert exact bit-for-bit equality (`0` differing bits) on `residual`, quantized `xq` (FP8), and packed `UE8M0` scale tensors against the unfused two-kernel reference across multiple batch/sequence shapes.
- Verify with `ncu` that DRAM write+read bytes drop by $\approx 4 N H$ bytes per folded layer and that the TMA scale packer executes inside the captured graph (`<= 2 us`).

## Pitfalls

- Skipping the intermediate BF16 rounding of normed activations inside the fused kernel looks "more accurate" in FP32, but changes `amax` and FP8 quantization boundaries by 1 ULP and can fail razor-edge FP8 parity checks.
- Launching the TMA scale-packing kernel eagerly (`12.7 us x 71 folds = 0.90 ms`) destroys the entire `0.68 ms` bandwidth gain.
- Expecting batched-prefill fusion gains to transfer to `B=1` decode, where activations fit in L2 and HBM savings vanish.
