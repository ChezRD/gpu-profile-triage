---
id: mlx-defer-prefix-wait-to-first-token
op: e2e.pipeline
technique: deferred-host-sync-single-chunk-prefill
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: B=1 single-chunk prompt prefill (1 < len <= 513 at chunk size 512) under lazy-graph GPU submission followed by synchronized decode
verdict: CONDITIONAL
effect: Submitting a fresh single-chunk prefix asynchronously and deferring host synchronization to the first-token argmax boundary trims complete-answer latency by 0.71% (214.81 -> 213.28 ms, ratio 0.9929, upper 95% CI 0.9982) with exact output parity.
model-scope: autoregressive decoders on lazy-graph asynchronous GPU runtimes
preconditions: Fresh single-chunk prefill (`1 < len <= chunk_size + 1`, e.g. `<= 513` for chunk `512`); all submitted prefix KV buffer roots remain owned and live until the first-token `top1` boundary evaluates logits + cache roots (or explicit error/early-close drain).
failure-modes: Dropping ownership of async prefix KV roots before synchronization corrupts or frees live GPU buffers; extending deferred wait blindly to multi-chunk prefills without memory/backpressure bounds; mistaking trace-level kernel overlap for end-to-end latency gain.
---

## Hardware & Mathematical Mechanism

On lazy-graph unified-memory GPU runtimes, evaluating prompt prefill and immediately blocking the host (`sync`) before building the first decode/argmax step creates a CPU-GPU pipeline bubble:

```text
Eager barrier:    [Encode Prefix] -> [GPU Prefix ... ] -> [Host Sync] -> [Encode First Token] -> [GPU First Token]
Deferred barrier: [Encode Prefix] -> [Encode First Token] -> [Host Sync at top1]
                                     [GPU Prefix ... ] -> [GPU First Token]
```

For a single-chunk prompt (`1 < len <= 513` at chunk `512`), submitting the prefix asynchronously and deferring the host wait until the first-token `top1` materialization boundary lets the host encode first-token sampling/bookkeeping while the GPU finishes the prefix. End-to-end complete-answer latency dropped `214.81 -> 213.28 ms` (`ratio 0.9929`, upper 95% CI `0.9982`, `-0.71%`) with 100% identical generated outputs.

## Actionable Rule

1. Restrict deferred prefix synchronization strictly to fresh single-chunk prefills (`1 < len <= chunk_size + 1`); keep multi-chunk prefills on chunk-bounded synchronization to control peak workspace memory and host backpressure.
2. Retain explicit ownership of all submitted prefix KV-cache root buffers inside the session until the first-token `top1` boundary synchronously materializes logits, cache roots, and the sampled token scalar.
3. Implement a deterministic drain/cleanup hook (`close` / exception path) so early aborts wait on in-flight prefix work before releasing KV memory.

## Verification & Falsifier

- Measure full complete-answer wall time and TTFT/TPOT paired against synchronous prefill; confirm upper 95% confidence ratio `< 1.0` and 100% token-exact answers.
- Stress-test early-exit / exception paths to verify zero dangling asynchronous GPU accesses to freed KV buffers.
- Falsifier: if trace timelines show apparent kernel overlap but paired complete-answer wall time does not drop (`ratio >= 1.0`), the sync was not on the critical path or host encoding overhead was negligible.

## Pitfalls

- Kernel-time overlap on a GPU trace is never proof of a complete-answer latency win; host-feedback stalls downstream can absorb the saved gap.
- Allowing un-synchronized multi-chunk submission queues unbounded activation graphs in unified memory, risking memory-pressure spikes and compressor swapouts.
