---
id: prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun
op: gemm.fp8_prefill
technique: shape-selective-fp8-and-fused-act-quant
bottleneck: compute-bound
hardware: NVIDIA sm_120 (Blackwell 8 GB laptop GPU)
regime: B=1 4K-token FP8 prefill on a 2B hybrid linear-attention + periodic full-attention decoder under 8 GB VRAM
verdict: CONDITIONAL
effect: On an 8 GB sm_120 GPU, unconditional +4 GB block-scaled FP8 weight prep triggers 20x prefill collapse (416 tok/s, 0.05x BF16; free VRAM 3.51 -> 0.00 GB, peak 7.83/8.55 GB), while warmup=0 JIT+capture artifacts (21.8-24 tok/s, ~180 s) fabricate 20-340x craters; load-time free-VRAM gating (>=12 GB) + skipping redundant prep restores 8,427 tok/s (1.077x BF16), and missing fused per-token quant (+30 ms, ~6%) + skinny BF16 projections (~40%) explain the 1.91x gap vs an all-FP8 stack (16,134 tok/s).
model-scope: hybrid linear-attention (GDN) + periodic full-attention decoders under VRAM-constrained FP8 prefill
preconditions: 8 GB VRAM envelope; target GPU (`sm_120`) supports native FP8 Tensor Core GEMM; fused single-pass per-token FP8 activation quantization is available; FP8 GEMM kernel beats BF16 on skinny projection shapes as well as square MLP shapes.
failure-modes: Allocating block-scaled FP8 weight copies (+4 GB) before verifying kernel support causes VRAM paging collapse; running unfused multi-pass activation quantization adds ~6% overhead; forcing row-wise scaled FP8 GEMM onto skinny projections regresses 0.72-0.88x vs BF16.
---

## Hardware & Mathematical Mechanism

Achieving full `~2x` FP8 Tensor Core prefill throughput over `BF16` on an 8 GB `sm_120` GPU (`M = 4096`) fails unless three coupled hardware/memory requirements hold simultaneously:

1. **Zero redundant weight-copy oversubscription & warm-only measurement:** Pre-converting and storing an extra `+4 GB` block-scaled FP8 weight copy on an 8 GB GPU—especially before confirming a compatible `sm_120` block-scaled GEMM kernel exists and `free_vram >= 12.0 GB` at model load time—drives free VRAM `3.51 -> 0.00 GB` (`7.83 / 8.55 GB` peak) and overflows VRAM into host memory paging, collapsing 4K prefill throughput `20x` to `416 tok/s` (`9.8 s` for 4K tokens, `0.05x BF16`). Avoiding duplicate weight prep immediately restores `8,427 tok/s` (`1.077x BF16`). Also enforce `warmup >= 1` + median-of-3: `warmup=0` absorbs `~180 s` of one-time JIT + CUDA graph capture (`21.8–24 tok/s` on both BF16 and FP8), fabricating 20–340x craters, while warm unfused rowwise FP8 matches BF16 (`7,713 vs 7,741 tok/s`, `0.996x`).
2. **Fused single-pass activation quantization:** Dynamic per-token FP8 quantization (`amax` reduction + divide + FP8 cast) implemented as separate unfused passes adds `+30 ms` (`51.7 -> 82.4 ms`, `~6%` of a `486 ms` 4K prefill), eroding a `1.136x` speedup down to `1.077x`. A dedicated fused per-token FP8 quantization kernel keeps quantization under `~4.7%` of total prefill time.
3. **Shape-dependent FP8 GEMM crossover (`M = 4096`):** Generic row-wise scaled FP8 GEMM runs `1.54x` faster than `BF16` on large square/wide MLP `gate_up` projections, yet runs **slower (`0.72-0.88x` BF16)** on skinny projections (`attn.o`, `mlp.down`, linear-attention projections). Masking FP8 to `gate_up` only caps row-wise gains, leaving a `1.91x` prefill gap (`8,427` vs `16,134 tok/s`) against an all-projection universal FP8 Tensor Core GEMM stack:

| Prefill Component (`4K` tokens) | Partial Row-Wise FP8 (`gate_up` only) | Full-Role Universal FP8 Stack |
| --- | --- | --- |
| Projection GEMMs | `53.4%` (`38.8% BF16 + 14.2% FP8`) | `57.7%` (all roles native FP8 Tensor Core) |
| Activation quantization | `~+30 ms` unfused fallback (`~6%` tax) | `4.7%` fused per-token FP8 kernel |
| Attention + linear recurrence | `~6.6%` | `~4.6%` attention + chunked recurrence |
| Norms / activations / glue | `~14%` | `~11%` fused norm/activation |

Residual gap breakdown (`232 ms` of `486 ms`): `~40%` still-`BF16` skinny projections, `~13%` missing fused activation quantization, `~10%` row-wise FP8 MFU deficit, `~10%` non-GEMM glue. Notably, prefill is compute-bound: eager dispatch without GPU graph capture still achieves `16,134 tok/s` once all projections use native FP8 kernels.

## Actionable Rule

1. **Fail-closed capability check before weight allocation:** Verify architecture support (`sm_120` native binary/JIT availability) *before* allocating block-scaled FP8 weight copies so 8 GB GPUs never page-thrash.
2. **Always pair FP8 prefill with a fused single-pass per-token quantization kernel** (`amax + reciprocal scale + E4M3 saturate cast` in one CTA pass per token row).
3. **Profile FP8 vs BF16 per projection shape (`(M, N, K)`):** Restrict generic row-wise FP8 GEMM to large `gate_up`-class shapes where `T_fp8 + T_quant < T_bf16`; only widen FP8 to skinny projections once an `sm_120`-tuned FP8 GEMM beats `BF16` on those exact `(M, N, K)` shapes.

## Verification & Falsifier

- Microbenchmark `(T_quant + T_fp8_gemm)` vs `T_bf16_gemm` on every distinct projection shape `(M=4096, N, K)` via `ncu` (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`, `dram__bytes.sum`).
- Monitor free VRAM after weight initialization (`free_vram > 0`) to guarantee zero host-memory fallback.
- Falsifier: if `(T_quant + T_fp8_gemm) >= T_bf16_gemm` on a projection role, enabling FP8 on that role is strictly negative and must be masked off.

## Pitfalls

- Do not assume GPU graph capture fixes a prefill throughput gap: at `M = 4096`, prefill is compute/MFU-bound, not launch-bound.
- Never place a runtime `cudaMemGetInfo` VRAM query inside a CUDA-graph-captured prefill body (breaks graph capture or adds host sync) — gate strictly once at model load time.
- Reusing a benchmark speedup measured in an environment that had a fused FP8 quantization kernel mispredicts latency by `~6%` if the deployment falls back to unfused activation quantization.
- Missing versioned runtime JIT libraries (e.g., `libnvrtc.so.12`) silently disable JIT-compiled fused FP8 kernels and drop execution onto slow fallback paths.
