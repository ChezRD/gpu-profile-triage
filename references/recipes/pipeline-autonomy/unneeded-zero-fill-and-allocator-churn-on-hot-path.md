# `unneeded-zero-fill-and-allocator-churn-on-hot-path`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Zero-filling shared scratch/workspace buffers before kernels that unconditionally overwrite them wastes `+33.6%` DRAM write bandwidth (`FillFunctor` / `cudaMemsetAsync` storms), while `cudaMalloc`/`cudaFree`/`cudaEventCreate` inside hot loops injects implicit device synchronizations and `>5 ms` inter-kernel bubbles.

## Mechanism & Math
Two distinct hot-path allocator pathologies degrade throughput without touching compute kernels:
1. **Unneeded device zero-fill:** Allocators and buffer pools often default to zero-initializing scratch/workspace buffers (`cudaMemsetAsync(..., 0)` or elementwise `FillFunctor` kernels) "for safety." Every downstream consumer (GEMM workspace, attention metadata, Epilogue buffer) that unconditionally writes every element before reading pays an extra full-buffer DRAM write pass:
 $$\text{Traffic}_{\text{total}} = B_{\text{zero-fill}} + B_{\text{consumer\_rw}}.$$
 Because `zero -> uninit` is a silent speedup and `uninit -> zero` is a silent slowdown (neither fails functional tests unless a consumer truly reads unwritten bytes), zero-fills silently creep into shared pools.
2. **Allocator / Event lifecycle in hot loops:** Calling `cudaMalloc`/`cudaFree` (or creating/destroying `cudaEvent_t` per step) outside stream-ordered pools forces driver lock contention and implicit context synchronization, creating `1–5+ ms` inter-kernel GPU idle bubbles in `nsys` traces.

## Actionable Rule
1. Never zero-initialize shared scratch/workspace pools in the allocator; allocate uninitialized storage and require any consumer that relies on zeroed tails/accumulators to zero only its own required slice (or fuse tail-zeroing into `cp.async` 4-operand size=0 fill).
2. Pre-allocate all persistent workspaces, static graph I/O slots, and reusable `cudaEvent_t` handles at setup/warmup; forbid `cudaMalloc`/`cudaFree`/`cudaEventCreate` inside the per-step hot path (or use a pre-warmed stream-ordered `cudaMallocAsync` pool only outside graph capture).
3. Audit `nsys` `cuda_gpu_kern_sum` + `cuda_gpu_mem_time_sum` for unattributable `FillFunctor` / `memset` entries sized to workspace buffers.

## Verification & Falsifier
- **Silicon probe (`sm_89`, RTX 4060 Ti):** A `32 MiB` overwrite kernel (`0.284 ms`) preceded by `cudaMemsetAsync(..., 0)` took `0.379 ms` (**`+33.6%` overhead** from the redundant DRAM write pass).
- **Falsifier:** In `nsys`, sum `memset` + `FillFunctor` duration in `cuda_gpu_mem_time_sum`/`cuda_gpu_kern_sum` and check `cuda_api_sum` for `cudaMalloc`/`cudaFree`/`cudaEventCreateWithFlags` inside steady-state iteration ranges; non-zero counts inside steady state confirm the defect.

## Pitfalls
- Removing zero-initialization blindly when a partial-write consumer (e.g., atomic histogram, sparse scatter, or unmasked padded tail) reads unwritten elements creates silent non-deterministic NaNs/corruption; always verify consumer write-before-read coverage with `compute-sanitizer --tool initcheck --initcheck-address-space all`.
