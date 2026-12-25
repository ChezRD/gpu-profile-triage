---
id: parity-seam-table-memoization
op: rope
technique: constant-table-memoization
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (M1-M4)
regime: single-request decode (B=1, prompt=512, output=128, ctx<=4096) where explicit parity seams execute on a host-dispatch-bound lazy-graph runtime
verdict: WIN
effect: Memoizing position-only FP32 RoPE cos/sin tables in coarse 1,024-row growth buckets eliminates 7,168 per-request recomputations (56 calls/step) while remaining bit-exact, cutting host-dispatch-bound decode latency by 5.7-6.3% (16.44 -> 15.40 ms/tok); caching RMSNorm FP32 weight cast alone saved only 0.25%.
model-scope: dense GQA decoder
preconditions: explicit non-fused parity ops replaced a fused kernel to preserve cross-backend numerical cast order; profiling confirms step latency is host-dispatch/graph-build bound (not GPU-execution bound); memoized values depend strictly on token position and immutable model parameters (never activations)
failure-modes: memoizing activation-dependent tensors; resizing tables by +1 row per decode step instead of coarse buckets (trading recompute for reallocation); expecting the same speedup on GPU-bound or graph-captured paths where host dispatch is already amortized
---

## Hardware & Mathematical Mechanism
Cross-backend numerical parity often requires replacing a single fused vendor kernel (e.g., NeoX RoPE or RMSNorm) with an explicit sequence of primitive ops to preserve exact `FP32` cast and reduction ordering. While this fixes discrete token drift, it expands 1 kernel launch into ~10–12 primitives and recomputes pure position-dependent constants—`arange`, `inv_freq`, outer product $p \cdot \text{scale} \cdot \omega_i$, concatenation, $\cos$, and $\sin$—on every layer and every token (`56` calls/step $\times$ `128` tokens = `7,168` redundant rebuilds per request).

When a small model on a lazy-graph runtime is **host-dispatch bound**, wall latency decomposes as:
$$t_{\text{tok}} = t_{\text{graph\_build}} + t_{\text{async\_schedule}} + t_{\text{gpu\_sync\_wait}}$$
Measured baseline (`16.44 ms/tok` on a 14-core unified-memory GPU): `12.19 ms` (`61.3%`) async scheduling + `3.68 ms` (`18.5%`) lazy graph construction = **79.8% host/control overhead**, vs only `4.02 ms` (`20.2%`) actual GPU wait. Cutting primitive node count directly cuts wall time without any custom GPU kernel.

Because row $p$ of a precomputed table over `arange(0, capacity)` computes the exact same `FP32` formula $p \cdot \text{scale} \cdot \omega_i$ as per-call `arange(offset, offset + L)`, slicing `[offset : offset + L]` is **algebraically and bit-for-bit identical**. Isolated ablation:
- Memoized RoPE `cos`/`sin` tables: `-5.714%` latency.
- Memoized RMSNorm `FP32` weight cast alone: `-0.253%` (within `0.10%` session drift—negligible beside the norm reduction itself).
- Combined: `16.438 -> 15.401 ms/tok` (`-6.31%`; independent A/B `-6.00%`), with peak memory rising modestly (`1.601 -> 1.774 GiB`). On a larger 2B decoder combined with local graph compilation, instance-owned position tables held a `2.50–3.49%` end-to-end gain (`+47.2 MB` peak).

## Actionable Rule
1. Profile decode first to split host graph-build/schedule time from GPU wait time; pursue table memoization when host dispatch dominates.
2. Identify every parity seam recomputing purely position- or weight-dependent constants and cache them on the **model instance** (never global/class-level, preserving multi-instance isolation).
3. Grow position tables in coarse row buckets (e.g., multiples of `1,024` rows) so reallocation happens at most once per bucket instead of once per token.
4. Ablate each memoized quantity independently; omit trivial single-op casts whose saving falls near measurement noise.

## Verification & Falsifier
- Sweep synthetic offsets across the bucket growth boundary (e.g., `offset = 1020..1030`) and assert **0-bit difference** (`max_abs == 0`) between memoized slices and per-call recomputation.
- Re-verify speedup on the exact target execution path (eager vs compiled/captured graph), since graph capture shrinks host-dispatch share and lowers the memoization ceiling.

## Pitfalls
- Memoizing tensors on class/global state, leaking table growth or differing rope scaling configs between concurrent model instances.
- Assuming a `-6%` host-dispatch win transfers unchanged to a GPU-bandwidth-bound large model or CUDA-graph-captured path.
