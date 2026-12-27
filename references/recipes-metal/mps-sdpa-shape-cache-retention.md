---
id: mps-sdpa-shape-cache-retention
op: attention.prefill
technique: shape-keyed-driver-graph-cache-retention
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU (M4, 16 GiB unified memory)
regime: chunked long-context prefill (B=1, H=16, Q=512, D=128 BF16, additive BF16 mask) with monotonically growing KV lengths (512..7168..30720)
verdict: ANTI
effect: Allocator cache flushes and lower memory watermarks do not evict driver-retained per-shape compiled attention graphs; varied KV lengths grew retained driver memory from 50.87 MB to 2.366 GB (and 3.759 -> 8.066 GB across an 8K prefill) even after tensor deletion, causing 30K-token OOMs, while repeating a single shape stayed flat at 705.2 MB.
model-scope: dense transformers running chunked prefill with dynamic KV lengths on shape-keyed GPU graph backends
preconditions: Attention backend compiles and caches per-shape GPU execution graphs keyed by exact (Q, KV) dimensions in a process-wide driver cache without an exposed eviction API; chunked prefill visits many unique KV lengths.
failure-modes: Calling tensor allocator cache flushes or lowering allocator watermarks expecting driver memory to drop (15 flushes reclaimed only 8 MiB each while driver bytes doubled to 8.07 GB); attributing OOM solely to live tensor footprint while ignoring driver-side compiled graph retention.
---

## Hardware & Mathematical Mechanism

GPU graph-compilation backends (especially general additive-mask SDPA paths) key compiled kernel graphs and internal scratch plans by exact input tensor shapes `(B, H, Q_len, KV_len, D)`. During chunked prefill with chunk size `Q = 512`, step $k$ invokes SDPA with a brand-new shape `KV_len = 512 * k`.

Because those compiled graph artifacts and their backing driver buffers live in a **process-wide GPU driver cache** outside the host tensor allocator's free pool, deleting all live tensors and invoking allocator cache cleanup leaves the driver allocations pinned:

| Probe Scenario (`B=1, H=16, Q=512, D=128` BF16) | Post-Cleanup Retained Driver Bytes | Behavior |
| --- | ---: | --- |
| Varied growing KV lengths (`512..7168`) | `50.87 MB -> 2,366.42 MB` | Monotonic driver retention leak |
| Repeated static shape (`7x KV=7168`) | `705.18 MB` (flat) | Zero incremental growth |
| Real `8K` prefill (`15` explicit allocator flushes) | `3,758.93 MB -> 8,066.30 MB` | Each flush reclaimed only `~8 MiB` |
| `30,720`-token prefill (single process) | OOM (even at lowered watermarks) | Exceeds `16 GiB` unified memory |

### Process-Lifetime Isolation Bound (Diagnostic Workaround)

Bounding compiled shapes to one prefill call per child process (reaping each child process so the OS reclaims its driver graph cache) completed the `30,720`-input + `256`-output workload across `76` child processes, capping driver bytes at `10.22 GB` (`3.55 GB` immutable KV deltas with layerwise restoration and `75/75` hash-verified state handoffs)—proving the OOM is strictly process-scoped driver cache retention, though process spawning adds prohibitive wall time (`1,039.8 s`).

## Actionable Rule

1. Do **not** rely on tensor allocator cache flushes or memory-watermark tuning to cure monotonic driver-memory growth under variable-length attention.
2. Bound the cardinality of distinct `(Q_len, KV_len)` shapes submitted to a shape-keyed GPU graph backend per process—pad/bucket KV lengths to a small discrete set of static shapes (e.g., powers of two or fixed strides) with masking, or switch to a shape-polymorphic custom attention kernel that does not cache per-shape driver graphs.
3. Diagnose memory growth by contrasting a **varying-shape** arm against a **repeated-shape** arm in fresh processes, recording **both** active tensor bytes and total driver allocated bytes after synchronization and cleanup.

## Verification & Falsifier

- Run two bounded fresh-process probes (`varying KV = 512..7168` vs `repeated KV = 7168`), synchronize, delete all tensors, flush the allocator, and compare `driver_allocated_bytes`. Divergence proves shape-keyed driver retention rather than live-tensor leakage.
- After introducing static KV shape bucketing or a custom polymorphic kernel, verify `driver_allocated_bytes` stays flat across `8K` and `30K` chunked prefill.

## Pitfalls

- Tracking only tensor-allocator `allocated_bytes` misses multi-gigabyte driver-retained graph memory completely.
- Testing only short (`<= 4K`) sequences visits too few unique chunk shapes to trigger the `16 GiB` OOM cliff seen at `30K`.
