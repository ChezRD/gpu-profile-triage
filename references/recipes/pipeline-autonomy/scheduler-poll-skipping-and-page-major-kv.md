---
id: scheduler-poll-skipping-and-page-major-kv
op: e2e.scheduler
technique: scheduler-polling-and-kv-layout-verification
bottleneck: scheduling
hardware: NVIDIA sm_100 (Blackwell, TP2)
regime: continuous-batch decode (B=1..108) and prefill (1K-32K) on hybrid MoE/attention decoders
verdict: ANTI
effect: Skipping scheduler receive polls (intervals 2/4/8) reversed from +0.83% single-sweep trend to -0.54% (B=32) and -0.24% (B=108) under 7-round bracketed controls; switching to page-major KV layout regressed every cell (-1.32% to -40.12%) with zero usable KV capacity gain (3,819,548 tokens unchanged); disabling prefix/radix caching altered B=8 numerical outputs even after explicit cache flushes.
model-scope: hybrid linear-attention + full-attention MoE decoder and dense continuous-batch decoders
preconditions: reopen receive-poll skipping only when host polling is measured on the critical path via timeline profiling; reopen page-major KV only when the active attention kernel explicitly accelerates page-major access or increases usable KV token capacity
failure-modes: trusting sub-percent monotonic trends from unbracketed sweeps (temporal drift); switching KV memory layout without a matching attention-kernel fast path; mistaking a few MiB of allocator variance (28.40 vs 28.42 GiB) for real KV capacity gain; assuming disabling prefix/radix caching is semantically transparent when requests are flushed
---

## Hardware & Mathematical Mechanism

Three common serving-runtime configuration levers fail when applied without an underlying hardware or kernel-path mechanism:

1. **Scheduler receive-poll skipping (drift vs real gain):** Polling request queues every 2, 4, or 8 decode steps initially showed a monotonic-looking +0.54%, +0.66%, +0.83% gain at $B=32$ in a single-pass sweep while low batches were flat or slower. Re-testing interval 8 under **7-round bracketed controls** (`control-before / candidate / control-after`) reversed the result to **-0.54%** at $B=32$ and **-0.24%** at $B=108$. When host polling is not on the GPU-idle critical path, skipping polls only adds admission latency and cannot improve steady throughput.
2. **Page-major KV layout without kernel/capacity change:** Switching KV cache layout to page-major kept numerical outputs exact but regressed **every** tested regime:
   - Decode $B=1$: **-10.64%**
   - Decode $B=8\text{--}108$: **~ -1.3% to -2%**
   - Prefill 1K: **-40.12%**
   Reported free memory shifted trivially (28.40 -> 28.42 GiB) while usable KV capacity stayed identically **3,819,548 tokens**. Without an attention kernel optimized for page-major coalescing or a genuine reduction in fragmentation/padding overhead, changing stride order only worsens memory coalescing and address arithmetic.
3. **Prefix/radix cache policy is part of the numerical path:** Even when a benchmark explicitly flushes the prefix cache before every request, disabling prefix/radix caching changed frozen $B=8$ outputs during warmup on a hybrid decoder. Cache structures affect physical KV slot allocation order, batching metadata, and kernel dispatch geometry, which alters floating-point reduction order.

## Actionable Rule

1. **Bracket sub-percent runtime changes:** For any scheduler/host knob with apparent gain $< 2\%$, run multi-round bracketed `A / B / A` controls and require the candidate to beat both adjacent controls and the pooled mean before accepting.
2. **Require mechanism proof before KV layout changes:** Before benchmarking an alternative KV layout (page-major vs head-major vs token-major), confirm via profiler/source that either (a) the active attention kernel selects a faster memory-coalesced path or (b) exact allocatable KV token count strictly increases.
3. **Gate cache-policy toggles numerically across batch sizes:** Treat prefix/radix cache enablement as an execution-path change, not a pure reuse toggle; verify exact/parity outputs across representative batch sizes ($B=1, 8, \dots$) rather than assuming pre-request flushes guarantee identical outputs.

## Verification & Falsifier

- Inspect `nsys` traces to check whether scheduler receive polling actually causes GPU-idle gaps before tuning poll intervals.
- Audit exact usable KV token capacity and attention kernel coalescing/DRAM sectors in `ncu` before adopting a new KV memory layout.
- Run uncached multi-batch ($B=1$ and $B \ge 8$) numerical parity tests whenever changing prefix-cache or KV-allocator policies.

## Pitfalls

- A monotonic sequence across 3 parameter values (+0.54%, +0.66%, +0.83%) is easily created by gradual thermal or background-load drift in a single unbracketed sweep.
- Measuring a 20 MiB shift in reported free VRAM reflects allocator rounding/fragmentation noise, not increased usable KV capacity.
- Flushing a prefix cache does not make cache-enabled and cache-disabled execution paths bit-identical when hybrid state/KV slot layouts differ.
