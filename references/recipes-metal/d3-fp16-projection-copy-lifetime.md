---
id: d3-fp16-projection-copy-lifetime
op: gemm.projection
technique: persistent-weight-cast-caching
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: repeated FP16 linear projections driven from BF16 checkpoint weights
verdict: CONDITIONAL
effect: Materializing and sharing a single evaluated FP16 weight copy per model instance eliminates per-call BF16-to-FP16 cast bandwidth and transient allocator churn, trading static unified-memory residency for lower steady-state latency
model-scope: any
preconditions: target GPU executes FP16 projections faster or more accurately than BF16; weight dynamic range fits safely inside IEEE FP16 max finite value (65504) without overflow or underflow; unified memory has headroom for static residency
failure-modes: per-call cast re-evaluation inflating transient memory peaks and memory bandwidth; silent +/-Inf overflow when BF16 weights exceed 65504; attributing unrelated kernel or graph-compilation changes to weight-copy lifetime
---

## Hardware & Mathematical Mechanism

When a model checkpoint is stored in BF16 (8-bit exponent, range `~3.39e38`) but projections execute in FP16 (5-bit exponent, max finite `65504`, 10-bit mantissa), casting `W_bf16 -> W_fp16` inside a lazy graph on every forward step pays two recurring taxes:
1. **Bandwidth & launch tax:** reading `2 B/param` of BF16 and writing `2 B/param` of FP16 before every GEMM doubles memory traffic in decode.
2. **Allocator lifetime tax:** repeated transient allocations fragment the shared memory allocator cache and spike peak residency if multiple converted copies stay live across pipelined command buffers.

Materializing one evaluated FP16 weight tensor per model instance (and releasing the redundant BF16 buffer if no BF16 op remains) amortizes the conversion cost to one-time initialization and keeps residency deterministic (`2 B/param` single copy vs `4 B/param` if both live concurrently).

## Actionable Rule

- Audit weight value ranges (`max |W|`, non-finite count, subnormal fraction) before casting BF16 weights to FP16.
- Materialize and evaluate the FP16 weight buffer once at model load, share that single immutable buffer across all projection call sites, and drop the source BF16 copy if unused.
- Isolate the weight-lifetime change in A/B benchmarks with identical kernels and graph compilation settings so latency deltas are not confounded with kernel substitution.

## Verification & Falsifier

- Assert `0` `NaN`/`Inf` values in every converted FP16 weight matrix and check max quantization delta against BF16.
- Measure both **peak unified-memory residency** and **steady-state decode latency** (and count total cast kernel invocations per step, verifying `0` during steady-state inference).
- Falsify if static dual-copy residency pushes the system into swap/compression or if steady-state latency does not improve over native BF16 GEMM.

## Pitfalls

- Retaining both the original BF16 tensor and the cached FP16 tensor doubles static model weight memory (`2x`), which can trigger unified-memory pressure or paging on 8-16 GB devices.
- Lazy-graph runtimes will silently re-execute `cast(W_bf16, fp16)` on every step unless the cast output is explicitly evaluated and bound as a persistent weight handle.
