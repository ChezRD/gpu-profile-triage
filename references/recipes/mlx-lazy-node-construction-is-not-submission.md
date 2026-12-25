---
id: mlx-lazy-node-construction-is-not-submission
op: e2e.pipeline
technique: explicit-async-submission-boundary
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M1 Pro, M4, M5 Ultra; generalizes to any lazy-graph GPU runtime)
regime: decode, chunked prefill, and speculative verify on lazy-evaluation GPU graphs (B=1, T=1..16K)
verdict: CONDITIONAL
effect: In lazy-graph GPU runtimes, building graph nodes in host code order does not submit GPU work—explicit asynchronous submission before a host scalar drain is required to overlap execution (e.g., constructing 16K chunk-logits nodes measured -7.54 ms noise until explicit submission exposed their real +1906.80 ms / +14.21% cost, while async-submitting step t+1 before step t's host drain unlocked overlap); however, adding async boundaries around bandwidth-heavy Q4 dequantize-to-BF16 blocks does not win across all sequence lengths due to fence and memory-contention costs.
model-scope: dense GQA decoders, hybrid GDN/linear-attention decoders, and speculative-verify pipelines on lazy-graph runtimes
preconditions: runtime defers command-buffer encoding until an explicit evaluate/async-submit boundary; independent GPU work exists to overlap with host synchronization or scalar readback
failure-modes: inferring GPU execution overlap from host source-code ordering of lazy ops; omitting explicit async submission before a blocking host scalar read (serializes next step behind sync); assuming an async submission boundary is free when dequantized dense intermediates, extra fences, and memory bandwidth contention cancel overlap
---

## Hardware & Mathematical Mechanism

Lazy-graph GPU runtimes separate four distinct execution boundaries that host code often conflates:

1. **Stream assignment** (logical queue selection),
2. **DAG node construction** (CPU-only graph recording—submits **zero** GPU commands),
3. **Asynchronous submission** (compiling/encoding the DAG into a GPU command buffer without blocking the host),
4. **Host synchronization / scalar drain** (blocking the CPU until GPU completion to read a token ID or status flag).

Because node construction performs no GPU work, timing windows that construct lazy nodes without crossing boundary (3) measure only CPU pointer manipulation:
- **Prefill logits probe (M4, 16K context):** Constructing chunk-logits projection nodes (`width 1024 -> 151936`) inside the cache-state window measured `-7.54 ms` (pure noise). Adding an explicit submission on those exact nodes immediately exposed `+1906.80 ms` (`+14.21%`), proving constructed nodes stayed entirely idle until submitted.
- **Decode pipeline overlap (M5 Ultra):** Constructing decode step $t+1$ lazily before reading step $t$'s scalar token submitted step $t+1$ only *after* the host sync completed. Inserting an explicit asynchronous submit on step $t+1$ *before* blocking on step $t$'s scalar drain overlapped GPU compute with host readback and yielded net speedup (same mechanism for split-submitted speculative verify).
- **Non-universal overlap (M1 Pro, Q4/group64 MLP + GDN across $T \in \{1, 128, 512, 2048\}$):** Inserting batched async submission before linear-attention updates preserved exact output/state fidelity but improved only 2 of 4 sequence lengths, because dequantizing three affine Q4/group64 weight matrices to BF16 per call still saturated unified-memory bandwidth, while extending dense-array lifetimes and adding queue/fence overhead offset overlap at other shapes.

## Actionable Rule

1. Explicitly separate and place all four boundaries in scheduling code: construct the next step's graph, call **explicit async submit** on its outputs and updated cache state, and *only then* block on the previous step's host scalar drain.
2. Never trust a microbenchmark or window timer on a lazy-graph runtime unless every measured output tensor crosses an explicit submission and completion boundary inside the timed window.
3. For split-stream or mid-layer async submission (e.g., dequantize-ahead before linear attention), verify net gain across *every* target sequence length ($T = 1, 128, 512, 2048$) rather than cherry-picking winning shapes; account for extra live dense-tensor footprint and unified-memory contention.

## Verification & Falsifier

- Inspect GPU command-buffer timelines (`xctrace` / `nsys`) to verify that command buffer $t+1$ is already enqueued and running on the GPU *while* the host is draining step $t$'s scalar output (zero GPU idle bubble between steps).
- Falsifier: if adding an explicit submit inside a suspected timing window suddenly increases window time by $> 10\times$, the prior benchmark was measuring lazy node construction rather than GPU execution.

## Pitfalls

- Assuming host statement order (`build(A); build(B); sync(A)`) executes `A` and `B` concurrently; without `async_submit(B)` before `sync(A)`, `B` sits unsubmitted until after `sync(A)` returns.
- Extending the lifetime of temporary BF16-dequantized weight matrices across an async boundary, increasing peak unified-memory footprint and cache eviction pressure.
- Promoting a scheduling change that wins at 2 of 4 sequence lengths into a global default without identifying the hardware limiter causing regressions at the other shapes.
