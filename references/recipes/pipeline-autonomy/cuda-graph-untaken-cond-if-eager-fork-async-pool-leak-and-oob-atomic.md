---
id: cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic
op: e2e.pipeline
technique: cuda-graph-cond-if-exec-update-async-pool-smem-attr-and-oob-atomic-traps
bottleneck: scheduling
hardware: NVIDIA GPU (CUDA 12.4-13.5, sm_80-sm_120a)
regime: CUDA Graph runtime management, stream-ordered memory pools, dynamic shared-memory attributes, pinned host buffers, and predicated atomics
verdict: ANTI
effect: Untaken Cond IF costs 3.47x early-exit (2.09 vs 0.60 us/node); eager side-stream fork regresses 0.82x vs 1.61x inside a Graph; `cudaFree` on `cudaMallocAsync` returns `cudaSuccess` while leaking 64 MB forever; lowering `MaxDynamicSharedMemorySize` fails later launches with `cudaErrorInvalidValue`; `cudaGraphExecUpdate` returns `Success` on swapped kernels; OOB dummy atomic slows 31.99x; oversized `cudaHostAlloc` (2x256 MB vs 4x4 MB) stalls 27.8x (220.6 vs 7.93 ms).
model-scope: any CUDA runtime pipeline using CUDA Graphs, `cudaMallocAsync`, shared dynamic-SMEM kernels, or concurrent streams
preconditions: runtime invokes `cudaGraphExecUpdate`, `cudaMallocAsync`, `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`, side-stream forks, or OOB predicated atomics
failure-modes: silent VRAM exhaustion in async pools, silent execution of wrong kernels after graph update, `cudaErrorInvalidValue` launch failures on shared template instantiations, 32x atomic serialization, and multi-hundred-millisecond pinned allocation stalls
---

## Hardware & Mathematical Mechanism

Seven CUDA Runtime / Graph API traps measured on `RTX 4060 Ti (sm_89 @ 2535 MHz, CUDA 13.5.79)`:

1. **Untaken CUDA Graph Conditional `IF` Overhead (`3.47x` vs Early-Exit):**
   - Skipping a 100-step chain via untaken `cudaGraphConditionalNodeTypeIf` costs `2.09 us/node` vs `0.60 us/node` for a lightweight predicated early-exit kernel (**`3.47x`**). Use conditional graphs to skip heavy multi-kernel subgraphs, not tiny individual nodes.

2. **Side-Stream Fork: Eager Regression (`0.82x`) vs Captured Graph Win (`1.61x`):**
   - Forking tiny kernels onto a secondary stream via `cudaEventRecord` + `cudaStreamWaitEvent` in eager mode adds enough host/event overhead to regress **`0.82x`** vs sequential launches; capturing the exact same fork/join inside a CUDA Graph removes host submission overhead and accelerates **`1.61x`**.

3. **Synchronous `cudaFree` on `cudaMallocAsync` Pointer (`MEM-03`, Silent Pool Leak):**
   - Calling `cudaFree(p)` on a pointer returned by `cudaMallocAsync(&p, 64 MiB, st)` returns **`cudaSuccess`**, yet `cudaMemPoolAttrUsedMemCurrent` remains permanently stuck at `64 MiB` forever. Only `cudaFreeAsync(p, st)` returns the block to the pool (`used -> 0 MiB`).

4. **Lowering `cudaFuncAttributeMaxDynamicSharedMemorySize` (`MEM-05`):**
   - `cudaFuncAttributeMaxDynamicSharedMemorySize` is stored **process-wide per kernel instantiation**, not per call site. If launcher A sets `64 KiB` and launcher B later lowers the same template instantiation to `48 KiB`, launcher A's next `64 KiB` launch fails with **`cudaErrorInvalidValue`**. Always wrap attribute updates in a mutex + `cudaFuncGetAttributes` raise-only guard (`if (now.maxDynamicSharedSizeBytes < bytes) cudaFuncSetAttribute(...)`) and check the return status.

5. **Unkeyed `cudaGraphExecUpdate` Silently Accepts Swapped Kernels (`GRAPH-01`):**
   - Updating a cached `cudaGraphExec_t` from a new `cudaGraph_t` with the same topology (e.g., 1 kernel node) but a **different kernel function** returns `err = cudaSuccess` and `info.result = 0 (Success)` while executing the wrong computation. Key cached `cudaGraphExec_t` by kernel kind/topology and destroy+re-instantiate on key mismatch.

6. **OOB Dummy-Slot Atomic Serialization (`31.99x` Slowdown):**
   - Redirecting out-of-bounds threads to `atomicAdd(&dummy_slot, 0.0f)` serializes every OOB thread in the grid onto a single L2 cache line, running **`31.99x` slower** than `if (in_bounds) atomicAdd(...)`.

7. **Oversized `cudaHostAlloc` Stalls (`27.8x`):**
   - Allocating `2 x 256 MiB` pinned host slabs (`220.6 ms`) stalls **`27.8x`** longer than `4 x 4 MiB` (`7.93 ms`) due to OS page pinning and TLB shootdowns; size pinned staging pools to actual streaming chunk sizes.

## Actionable Rule

1. Always pair `cudaMallocAsync` with `cudaFreeAsync` (enforced statically by `MEM-03_CUDAFREE_ON_MALLOC_ASYNC`).
2. Wrap `cudaFuncAttributeMaxDynamicSharedMemorySize` in a thread-safe raise-only `cudaFuncGetAttributes` helper with strict error checking (enforced by `MEM-05_MAX_DYN_SMEM_LOWERED_OR_UNCHECKED`).
3. Key every cached `cudaGraphExec_t` by graph/kernel kind and destroy on mismatch before calling `cudaGraphExecUpdate` (enforced by `GRAPH-01_EXEC_UPDATE_UNKEYED`).
4. Predicate out OOB atomics (`if (valid) atomicAdd(...)`) instead of writing to a dummy address; reserve side-stream forks for captured CUDA Graphs; avoid tiny per-node Conditional `IF` wrappers; keep pinned staging allocations right-sized.

## Verification & Falsifier

- Run `gpu_diag.py hygiene <src> --strict` to verify zero `MEM-03`, `MEM-05`, and `GRAPH-01` violations.
- Query `cudaMemPoolGetAttribute(..., cudaMemPoolAttrUsedMemCurrent, ...)` after freeing async allocations and assert it returns to baseline (`0` leaked bytes).

## Pitfalls

- Relying solely on `cudaFree(p) == cudaSuccess` hides `cudaMallocAsync` pool leaks completely until VRAM OOMs minutes later.
- Assuming `cudaGraphExecUpdate` rejects kernel-function changes across same-topology graphs causes silent numerical corruption that passes return-code checks.
