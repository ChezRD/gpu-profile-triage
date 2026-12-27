---
id: prefill-elementwise-glue-one-pass-exact
op: elementwise.glue
technique: single-pass-bit-exact-elementwise-and-conv-fusion
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (80-core M5 Ultra, 96 GB unified memory)
regime: eager (uncompiled) prefill, B=1, 2048-token chunks, GPU-paced short causal convs, gated MLP, message mixing, norms, and residuals
verdict: WIN
effect: Fusing eager prefill elementwise/conv chains into single-pass bit-exact kernels removes ~90 of ~125 ms of glue per 2048-token chunk (e.g., collapsing a 566 MB 14-pass conv to its 19 MB I/O floor), cutting 100K TTFT from 29.35 -> 24.62 s (+19.2% prefill tok/s, 3489 -> 4160 tok/s; -15.4% to -19.8% across contexts), with a second pass deleting cross-chain intermediates saving another 2.18% (25.11 -> 24.56 s).
model-scope: hybrid MoE and transformer models executing eager prefill with short depthwise causal convs, gating, mixing, and residual chains
preconditions: prefill runs eagerly so each elementwise op materializes a full `[T, C]` tensor in memory; downstream consumers need only the chain's final output (plus small state slices); prefill chunk is GPU-paced; decode/verify paths (small M <= 8) remain gated off the prefill fusion via row-count predicate
failure-modes: allowing floating-point FMA contraction in fused kernels breaks bit-exact parity (must disable contraction for eager-op chains); using 64-bit strided address calculation (`elem_to_loc`) costs more ALU than it saves; packing a whole chunk into a single huge command buffer keeps every eager intermediate alive and can OOM; transferring decode register-caching (18-45 FP32 regs/thread) to T=2048 prefill reduces occupancy for zero gain (+0.03%)
---

## Hardware & Mathematical Mechanism

During large-chunk eager prefill ($T = 2048$), GPU occupancy is already saturated and kernel launch overhead is negligible; **memory traffic (bytes read + written) is the sole bottleneck**.

Every unfused eager elementwise operator materializes a full $[T, C]$ tensor to unified memory. For example, a short causal depthwise convolution written as `concat + K shifted multiplies + (K-1) adds + rounding casts` performs **~14 full memory passes = 566 MB** on a `[2048, 2304]` BF16 tensor whose theoretical single-pass I/O floor is **19 MB** (one read + one write, a ~30x amplification).

**Stage 1 — Single-pass exact chain fusion:** Assign one thread per output element to read its $K$ window inputs directly and execute the exact FP32 operations in the exact rounding order of the unfused graph (each product and partial sum rounded separately, weight-dtype cast before residual add, scaling, output cast, with FP contraction explicitly disabled). This achieves strict bit-exactness (`array_equal`) while collapsing 14 passes to 1.

Measured per-chunk glue breakdown ($T=2048, S=10\text{K}$):
- Loop-message mixing: **50.2 ms**
- Short causal convs: **43.1 ms** (fusing cut chunk GPU 482.4 -> 441.9 ms at $S=10\text{K}$, 681.3 -> 641.9 ms at $S=98\text{K}$, paired 100K TTFT +7.04%: 29.343 -> 27.273 s)
- Norm + cast + residual: **17.0 ms**
- Clip + tau: **8.6 ms**
- Gate output: **5.8 ms**
Total glue represented **26.6% / 18.7%** of chunk GPU time at $S=10\text{K} / 98\text{K}$; fusing the top three classes removed ~90 of ~125 ms/chunk.

**Stage 2 — Deleting cross-chain intermediates:** Once each chain is one pass, further gains come from fusing across adjacent chain boundaries to delete materialized tensors between them:
- Post-scale `y * s` BF16 round-trip before MoE SwiGLU (**75.5 MB/call** eliminated, +0.96% TTFT),
- FP32 intermediate between loop-mix tail and RMSNorm (**56.6 MB/call** for $N=3$ eliminated, +0.75% TTFT),
- `[3, B, L, H]` FP32 stack copy replaced by a strided view + `float4` mix head (+0.54% TTFT).
Combined second-round savings delivered -2.18% on 100K TTFT (25.109 -> 24.562 s, realizing ~82% of the 0.67 s theoretical price).

## Actionable Rule

1. Price eager elementwise glue per prefill chunk by summing per-visit GPU execution times and confirming the GPU sum matches chunk wall time (GPU-paced).
2. Fuse the largest byte-amplifying chains first (short convs, message mixing, norm+cast+residual), disabling FMA contraction (`FP_CONTRACT OFF`) and matching exact cast/rounding order when bit-exact parity is required.
3. Gate fused prefill kernels strictly on large row counts ($T \gg 8$) so dispatch-bound decode/verify paths stay on their own optimal kernels.
4. After single-pass chains are done, audit remaining materialized tensors **between** fused kernels and fuse producer tails into consumer heads.
5. Avoid heavy per-thread register caching (e.g., 18-45 FP32 values live across barriers) at $T=2048$: unlike small-$M$ decode ($L \le 8$, where register caching won +1.46% TPOT), 2048 threadgroups already saturate an 80-core GPU and extra register pressure degrades occupancy (+0.03% net).

## Verification & Falsifier

- Validate bit-exact (`array_equal`) equality per fused call on real prefill chunk tensors, then verify whole-prefill logits, KV caches, and recurrent/conv states match hash-for-hash.
- Measure paired chunk GPU time and end-to-end TTFT across short (10K) and long (100K) contexts; compare realized savings against the priced DRAM byte reduction.

## Pitfalls

- Enabling compiler FP contraction (`FMA`) silently changes rounding by 1 ULP relative to separate multiply + add eager kernels, breaking strict bit-exactness.
- Using generic 64-bit strided indexing (`elem_to_loc`) inside inner elementwise loops adds integer ALU overhead that can erase memory savings; require contiguous 32-bit vectorized (`float4`/half4) indexing where tensors fit.
- Batching an entire 2048-token chunk into a single unbounded command buffer keeps all eager intermediates resident simultaneously and can OOM; budget command-buffer flush granularity per visit/layer.
