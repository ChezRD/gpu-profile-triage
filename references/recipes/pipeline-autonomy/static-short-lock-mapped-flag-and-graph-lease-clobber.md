---
id: static-short-lock-mapped-flag-and-graph-lease-clobber
op: e2e.verification
technique: cross-context-shared-mutable-state-and-graph-lease-aliasing-traps
bottleneck: coherence-and-sync
hardware: NVIDIA GPU (CUDA 12.4-13.5, sm_75-sm_120a)
regime: multi-stream (M1), multi-CUcontext (M2), multi-process (M3), and CUDA Graph capture/replay (M4) runtimes sharing pinned/mapped flags, host caches, or default stream 0
verdict: ANTI
effect: Short-lock lazy `static` mapped flags (`MEM-06`/`CTX-01`) clobber 72.9% of M1 and 100% of M2 calls while passing all 4 `compute-sanitizer` tools with 0 errors; graph-captured short-lived leases (`CTX-03`) clobber 50.8% of M4 replays; unguarded global host caches (`CTX-02`) trigger TSan races; default-stream runtime ops (`CTX-04`) invalidate legacy-stream graph capture (`rc=906/901`); `.gpu`-scope stores on mapped RAM (`SYNC-18`) emit `STG.E.STRONG.GPU` with zero PCIe flush; unlocked constant `.tmp` cache writes lose 75% of M3 updates.
model-scope: any multi-stream, multi-context, multi-process, or CUDA Graph inference/training runtime
preconditions: runtime uses file/function-scope `static` mapped/GPU buffers, short mutexes released before stream sync, unguarded global host containers, leased pointers inside graph capture, default stream `NULL` helpers, or `.gpu`-scope atomics on host-mapped memory
failure-modes: silent cross-context/cross-stream data corruption invisible to `compute-sanitizer`, heap UAF in host variant caches, `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906)` / `INVALIDATED (901)`, stale host reads over PCIe, and multi-process cache truncation
---

## Hardware & Mathematical Mechanism

Six cross-context, cross-stream, and multi-process shared-state failure modes verified on `RTX 4060 Ti (sm_89, CUDA 13.x)` with barrier-synchronized canary harnesses (`0` `sleep`):

| Defect Class | AST Rule | Silicon / TSan Failure Observed | `4x compute-sanitizer` |
|---|---|---|---|
| Short-lock lazy `static s_flags[dev]` (`cudaHostAllocMapped`) | `MEM-06`, `CTX-01` | `175/240` M1 clobbers (`72.9%`), `60/60` M2 clobbers (`100%`) | **0 errors (BLIND)** |
| RAII lease returned to free-list before `cudaGraphLaunch` | `CTX-03` | `61/120` M4 graph replay clobbers (`50.8%`) | **0 errors (BLIND)** |
| Unguarded `static std::vector` / `CgRuntimeCtx::cache` | `CTX-02` | ThreadSanitizer `WARNING: data race` + `realloc` UAF | N/A (host) |
| Default-stream `cuMemsetD8` / `cuMemcpyHtoD` during legacy-stream capture | `CTX-04` | `w_ms=906`, `w_h2d=906`, `end_capture=901`, `graph=NULL` | N/A |
| `st.release.gpu` / device-scope atomic on mapped host RAM | `SYNC-18` | SASS `MEMBAR.ALL.GPU + STG.E.STRONG.GPU` (no `.SYS` flush) | **0 errors (BLIND)** |
| Unlocked constant `.tmp` path in multi-process JSON cache | M3 toolchain | `120/160` lost updates, `116` `FileNotFoundError`s (4 procs) | N/A (host) |

1. **Short-Lock Async Handle Escape (`MEM-06` + `CTX-01`):** Acquiring `std::lock_guard<std::mutex>` only around lazy `cudaHostAlloc(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer` into `static s_flags[dev]` drops the lock **before** `kernel<<<..., st>>>(..., d_ov) -> cudaStreamSynchronize(st) -> read h_ov`. Concurrent streams/contexts receive the exact same 8 B mapped address and overwrite each other's overflow flag and active-row counter. `compute-sanitizer --tool racecheck` only tracks intra-CTA shared memory and reports `0 errors`.
2. **Graph-Captured Lease Aliasing (`CTX-03`):** Borrowing a pooled slot inside `cudaStreamBeginCapture .. cudaStreamEndCapture` lets the RAII destructor recycle the pointer before `cudaGraphLaunch`; the next graph capture binds the identical device address, aliasing concurrent replays.
3. **Unguarded Global Host Caches & `MAX_DYNAMIC_SHARED` (`CTX-02`):** Mutating a process-wide `static std::vector` without a mutex (or checking/raising `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED` with relaxed atomics) triggers TSan data races and downward attribute clobbers.
4. **Legacy Stream-0 Capture Invalidation (`CTX-04`):** Synchronous `cuMemcpyHtoD`/`cuMemsetD8`/`cuStreamSynchronize(NULL)` inside a stream-aware runtime library implicitly synchronize legacy blocking streams (`CU_STREAM_DEFAULT`), returning `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906)` and invalidating active captures (`901`).
5. **Wrong PTX Memory Scope on Mapped Host Memory (`SYNC-18`):** `st.release.gpu` and plain `atomicAdd` emit `.GPU`-scope instructions without PCIe system ordering; host CPU reads require `__threadfence_system()` + `.sys` scope.

## Actionable Rule

1. Reject any mutable file-scope or function-local `static` / `__device__` GPU or pinned/mapped host buffer (`MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF`) and any mutex released before async stream completion (`CTX-01_SHORT_LOCK_SHARED_ASYNC_HANDLE`).
2. Reject unguarded mutations on process-wide host containers (`CTX-02_UNGUARDED_GLOBAL_HOST_CACHE`).
3. Forbid capturing leased/pooled or static shared pointers into CUDA Graphs (`CTX-03_GRAPH_CAPTURE_LEASED_PTR_ALIAS`) and forbid unconditional default-stream `NULL` calls in stream-aware runtimes (`CTX-04_DEFAULT_STREAM_CROSS_CTX_HAZARD`).
4. Forbid `.gpu`-scope PTX releases or device-scope atomics on host-mapped pointers (`SYNC-18_MAPPED_HOST_GPU_SCOPE_ATOMIC`).

## Verification & Falsifier

- Run `gpu_diag.py hygiene <src> --strict` and `gpu_diag.py audit --src-dir <src>`: must emit `0` `MEM-06`, `CTX-01..04`, and `SYNC-18` hazards (`AUDIT_CROSS_CTX_SHARED_STATE` is fail-closed in `coverage_gate` and `proof_packet`).
- Run barrier-synchronized multi-stream (`M1`), multi-`CUcontext` (`M2`), multi-process (`M3`), and concurrent graph-replay (`M4`) canary tests plus ThreadSanitizer on host runtimes.
- **Falsifier:** Immutable `static const` / `static constexpr` lookup tables and `_Thread_local` / `thread_local` error strings hold no shared mutable state and are exempted with `0` false positives.

## Pitfalls

- Relying on single-stream `compute-sanitizer` PASS (`0 errors`) creates a false guarantee for cross-stream and cross-context pointer aliasing.
- Testing graph capture only with `CU_STREAM_NON_BLOCKING` + `THREAD_LOCAL` hides default-stream `906`/`901` failures that break callers using `CU_STREAM_DEFAULT` legacy blocking streams.

## Related Recipes

- [per-context-owned-or-raii-leased-async-state-isolation](per-context-owned-or-raii-leased-async-state-isolation.md)
- [cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic](cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic.md)
- [device-lease-wrapper-inverts-lock-order](device-lease-wrapper-inverts-lock-order.md)
- [inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix](inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix.md)
- [ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync](../cuda-microarch/ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync.md)
- [sm89-atomic-f32-global-ftz-vs-shared-nonftz-and-sys-scope-downgrade](../cuda-microarch/sm89-atomic-f32-global-ftz-vs-shared-nonftz-and-sys-scope-downgrade.md)
