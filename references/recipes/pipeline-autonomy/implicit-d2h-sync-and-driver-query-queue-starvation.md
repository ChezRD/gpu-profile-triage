# `implicit-d2h-sync-and-driver-query-queue-starvation`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `host-sync`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Hidden per-step device-to-host checks (boolean early-exit over GPU data, dynamic-shape allocation queries) or per-dispatch driver queries (`cudaDeviceGetAttribute`) drain the GPU command queue, triggering a positive-feedback queue-depth collapse that amplifies a 500 us host bubble into a multi-millisecond step stall.

## Mechanism & Math
Two subtle host-side idioms destroy asynchronous CPU-GPU pipelining:
1. **Implicit D2H syncs & "early-exit" traps:** Evaluating a GPU predicate on the host (reading a scalar/flag from device memory, `nonzero`/`unique` dynamic-shape output queries, or adding an "early-exit optimization" that checks on CPU whether all batch items finished) forces an implicit `cudaStreamSynchronize` + D2H copy. In overlapped or multi-stage pipelines, this collapses the entire overlap window (`3×` throughput drop documented in production sampling paths).
2. **Per-dispatch driver queries & Queue-Depth Positive Feedback Loop:** Querying fixed hardware attributes (`cudaDeviceGetAttribute`, `cudaGetDeviceProperties`) inside a per-layer `run()`/`isSupported()` loop wastes CPU time on every layer (`36 ns..tens of us` depending on driver/wrapper stack). Worse, in `nsys` traces (`cuda_kern_exec_sum`), any host delay that lets the GPU command queue drain creates a **self-reinforcing feedback loop**:
 $$\text{Extra host delay} \rightarrow \text{empty GPU queue} \rightarrow \text{inter-kernel idle gaps on every launch} \rightarrow \text{late arrival at next sync/collective}.$$
 A `500 us` host bubble can thus amplify into `>5 ms` of wall-clock slowdown when kernels are short and numerous.

## Actionable Rule
1. **Never implement host early-exit checks over GPU-computed booleans** inside hot step loops; compute fixed-shape masked/predicated results on device (`where`, `masked_fill`, device-side counter) and synchronize at most once at the end of the pipeline or via CUDA Graph Conditional nodes.
2. **Cache all process-invariant device properties** (`sm_count`, `l2_bytes`, `shared_mem_per_sm`, compute capability) once at engine/dispatcher construction — forbid `cudaDeviceGetAttribute` / `cudaGetDeviceProperties` on per-layer `run()`/`isSupported()` hot paths.
3. In `nsys`, inspect `cuda_kern_exec_sum` `Queue Time`: near-zero queue time across all kernels confirms the host is starving the GPU queue (fix host launch latency / build queue depth before the sync point), whereas high queue time means the GPU is saturated.

## Verification & Falsifier
- **Silicon probe (`sm_89`, RTX 4060 Ti):** Measured `cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, 0)` at `36.1 ns/call` raw C++ driver cost (`>100x` higher when wrapped in host metadata/dispatch layers across 60+ layers × hundreds of dispatches/sec). Production serving benchmarks record `~3×` throughput collapse (`10,607 -> 4,433 tok/s`) from a single per-request host boolean check (`cudaStreamSynchronize`) inside async sampling, and `nsys` inter-kernel bubble profiling shows `50–100 us` / `1–5 ms` / `>5 ms` gaps collapsing once host prep is pipelined ahead of GPU drain.
- **Falsifier:** Run `nsys stats -r cuda_api_sum,cuda_kern_exec_sum`: presence of `cudaStreamSynchronize` / `cudaDeviceGetAttribute` inside steady-state step windows paired with near-zero `Queue Time` on kernels proves host queue starvation.

## Pitfalls
- Replacing a `cudaStreamSynchronize` with a non-blocking `cudaMemcpyAsync` into **pageable** host memory still synchronously blocks the host thread on DMA staging (`nsys analyze` rule `cuda_memcpy_async`); always use pinned (`cudaMallocHost`) memory for async D2H readbacks.
