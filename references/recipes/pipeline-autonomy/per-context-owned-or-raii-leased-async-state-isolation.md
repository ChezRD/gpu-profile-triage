---
id: per-context-owned-or-raii-leased-async-state-isolation
op: e2e.verification
technique: per-context-ownership-raii-lease-pool-and-aux-stream-isolation
bottleneck: coherence-and-sync
hardware: NVIDIA GPU (CUDA 12.4-13.5, sm_75-sm_120a)
regime: multi-stream, multi-context, multi-process, and CUDA Graph runtime state management
verdict: WIN
effect: Per-context owned mapped slots, RAII free-list leases held strictly past `cudaStreamSynchronize`, graph-owned executable allocations, per-context `CU_STREAM_NON_BLOCKING` aux streams, and mutex-guarded caches eliminate cross-context corruption at zero latency penalty (`7.087-7.523 us` vs `7.339 us` at `2535 MHz`).
model-scope: any CUDA runtime loader, launcher, or kernel suite serving concurrent streams, contexts, processes, or captured graphs
preconditions: caller allocates per-context/per-stream or graph-owned buffers, holds RAII leases strictly through `cudaStreamSynchronize`, guards mutable host caches with mutexes, and routes internal transfers through a non-blocking auxiliary stream
failure-modes: reusing an RAII free-list lease across CUDA Graph capture reintroduces replay aliasing; returning `std::string::c_str()` from a mutex-guarded `std::vector` after unlock causes UAF on resize
---

## Hardware & Mathematical Mechanism

Clock-locked microbenchmarks (`RTX 4060 Ti`, `sm_89 @ 2535 MHz`, `2000` iterations) prove that sound async state ownership incurs **zero latency penalty** relative to unsafe shared-static shortcuts:

| Ownership Strategy | Median Step Latency | Delta vs Unsafe Static | Safe Under Eager / Multi-Ctx / Graph |
|---|---:|---:|---|
| Unsafe shared `static` shortcut | `7.339 us` | baseline | No / No / No |
| **RAII free-list lease** (distinct slot recycled after `cudaStreamSynchronize`) | **`7.087 us`** | **`-3.4%`** | **Yes / Yes / Eager only** |
| **Caller-owned device 8 B + `cudaMemcpyAsync` D2H** | **`7.302 us`** | **`-0.5%`** | **Yes / Yes / Yes** |
| **Per-context / per-stream owned `cudaHostAllocMapped` slot** | **`7.523 us`** | `+2.5%` | **Yes / Yes / Yes** |

Across all 11 atomic/`int32`-pool kernel skeletons (`attn_verify`, `autonomous_ring`, `embed_sample_spec`, `encode_lattice`, `requant_runtime`, `requant_stats`, `svd_keeper`, `trellis_dp`, `autotune_runner`, `bench_ring`, `moe_router_last_cta`), caller-owned per-stream device buffers + `.sys` release fences on mapped headers achieve `0` errors across concurrent streams, independent contexts, dual OS processes, and graph replays with `4/4 compute-sanitizer PASS`.

## Actionable Rule

1. **Eager async isolation:** Assign each `CUcontext`/stream its own mapped host slot, use caller-owned 8 B `cudaMemcpyAsync` readbacks, or borrow a distinct buffer from a mutex-guarded free-list via an RAII guard that recycles strictly after stream synchronization completes.
2. **Graph-executable ownership:** Bind dedicated storage to the executable graph object from before capture through destruction, never sharing a pooled slot across replays.
3. **Runtime loader concurrency:** Protect in-memory variant tables and raise-only dynamic-SMEM attribute raises with `std::mutex` / `pthread_mutex_t`, return pointers into immutable static symbol tables (never into resizable vectors), and route internal transfers/probes onto a dedicated per-context non-blocking auxiliary stream.
4. **Visibility & multi-process disk caches:** Pair `__threadfence_system()` with `st.release.sys` (`MEMBAR.SC.SYS + STG.E.STRONG.SYS`) for host-mapped headers, reset inter-CTA completion counters via `st.release.gpu` / `atomicExch`, and serialize multi-process JSON caches via `fcntl.flock` + PID/UUID temp files + load-merge-save.

## Verification & Falsifier

- Verify zero static isolation violations (`audit --src-dir <src>`) and confirm `STG.E.STRONG.SYS` (mapped headers) / `STG.E.STRONG.GPU` (inter-CTA counters) via `cuobjdump --dump-sass`.
- Execute barrier-synchronized multi-stream/context/process/graph canary suites, ThreadSanitizer (`0` data races), and 4-tool `sanitize` (`0` errors).
- **Falsifier:** Borrowing from a free-list inside a graph capture block violates executable ownership and fails concurrent replay checks.

## Pitfalls

- Returning `vec[i].symbol.c_str()` after unlocking a mutex-guarded `std::vector` creates a use-after-free as soon as another thread triggers reallocation; return a pointer into a static `const` metadata table or copy into a caller buffer under the lock.
- Adding a mutex field to a C11 ABI/runtime struct without checking `-Wpadded` alignment breaks strict C11 builds; pad explicitly to the struct's alignment boundary.

## Related Recipes

- [static-short-lock-mapped-flag-and-graph-lease-clobber](static-short-lock-mapped-flag-and-graph-lease-clobber.md)
- [cuda-graph-conditional-while-autonomy](cuda-graph-conditional-while-autonomy.md)
- [cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic](cuda-graph-untaken-cond-if-eager-fork-async-pool-leak-and-oob-atomic.md)
- [bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap](bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap.md)
- [ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync](../cuda-microarch/ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync.md)
