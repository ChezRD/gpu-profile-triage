---
id: triton-flash-headdim256-sm87-shared-mem-floor
op: attention.prefill
technique: kernel-substitution
bottleneck: smem-capacity
hardware: NVIDIA sm_87 (Ampere, 164 KiB shared memory per SM)
regime: medium-context BF16 prefill (B=1, S~968, GQA 8:1, head_dim=256, additive block mask)
verdict: ANTI
effect: At head_dim=256 on sm_87 (164 KiB SMEM ceiling), a custom DSL FlashAttention-2 kernel overflows SMEM at BM=128 (~230 KiB > 164 KiB) and is forced down to 64x64 tiles that starve Tensor Cores—running 2x slower (1.85 ms vs 0.92 ms memory-efficient SDPA); meanwhile compiler-fused eager attention (236.5 ms) beats opaque SDPA (243.6 ms), and total attention is only 4.4% (~15 ms / 340.9 ms) of end-to-end wall.
model-scope: dense GQA decoder with head_dim >= 256
preconditions: head_dim >= 256 on an architecture where SMEM capacity < ~2 * BM * head_dim * 4 B (e.g. 164 KiB on sm_87); no hardware-tuned head_dim=256 flash backend exists; attention is a small share of end-to-end latency
failure-modes: assuming low % of peak TFLOP/s in generic SDPA implies a custom DSL FlashAttention kernel will win; ignoring the SMEM tiling cliff at head_dim=256 that forces BM=BN=64 and destroys MMA pipelining; replacing compiler-fused eager attention with an opaque SDPA call that introduces graph breaks (18 breaks here)
---

## Hardware & Mathematical Mechanism
FlashAttention keeps a query tile $Q_{\text{tile}} \in \mathbb{R}^{B_M \times D}$, streaming key/value tiles $K_{\text{tile}}, V_{\text{tile}} \in \mathbb{R}^{B_N \times D}$, and FP32 accumulation state on-chip in shared memory and registers. The shared-memory footprint scales linearly with head dimension $D$:
$$\text{SMEM}_{\text{tile}} \propto (B_M + k_{\text{stages}} \cdot B_N) \cdot D \cdot b$$
At $D = 256$ on NVIDIA `sm_87` (hardware limit `164 KiB` SMEM/SM):
- A $B_M = 128$ FlashAttention-2 tile requires `~230 KiB > 164 KiB`, failing with an out-of-resources error.
- Dropping to $B_M = B_N = 64$ fits inside `164 KiB` but severely reduces arithmetic intensity per CTA and starves Tensor Core MMA pipelines. Measured on `Q[1, 8, 968, 256]`, `K/V[1, 1, 968, 256]` (GQA `8:1`, BF16, additive block mask, scale `0.0625`):
  - Custom DSL FlashAttention (`64x64`): `1.85 ms/call` (`rel-err = 5.86e-3`, numerically faithful but `0.50x` speed).
  - Memory-efficient SDPA (hand-tuned `head_dim=256` path): `0.92 ms/call`.

Two higher-level effects seal the `ANTI` verdict on this regime:
1. **Graph fusion vs opaque call overhead:** Compiler-fused eager attention (`QK^T -> softmax -> PV` fused into surrounding ops) ran the full prefix stage in `236.5 ms`, beating opaque memory-efficient SDPA (`243.6 ms`) which forced `18` graph breaks.
2. **Amdahl ceiling:** Across 18 layers, total attention time was only `~15 ms` out of `340.9 ms` end-to-end (`4.4%`)—even an infinitely fast `0 ms` attention kernel could not clear a `>= 5%` (`17 ms`) end-to-end target.

## Actionable Rule
1. Compute the SMEM tile budget $(B_M + k_{\text{stages}} B_N) \cdot D \cdot b$ against the architecture's SMEM ceiling (`164 KiB` on `sm_87`) before writing a custom FlashAttention kernel for `head_dim >= 256`.
2. Check the Amdahl wall-time share of attention in `nsys` first; abort kernel rewrites if total attention share sits below the end-to-end speedup threshold.
3. Benchmark compiler-fused eager attention against opaque SDPA when sequence length $S \lesssim 1\text{K}$ and graph breaks are present.

## Verification & Falsifier
- Query SMEM usage per CTA via compiler resource reports or `ncu` (`launch__shared_mem_per_block_static`) and verify tile size $B_M \ge 128$ fits before expecting Tensor Core saturation at `head_dim = 256`.
- Reopen only if split-$D$ / BF16-accumulator tiling fits inside `164 KiB` at high occupancy, a vendor `head_dim=256` flash kernel becomes available on `sm_87`, or longer sequence lengths / larger batches push attention past 15–20% of wall time.

## Pitfalls
- Interpreting `"30% of peak TFLOP/s"` on `head_dim=256` SDPA as easy headroom without noticing the SMEM capacity cliff.
- Benchmarking an isolated attention kernel while ignoring `18` graph breaks that make opaque SDPA slower than fused eager attention inside the compiled stage.
