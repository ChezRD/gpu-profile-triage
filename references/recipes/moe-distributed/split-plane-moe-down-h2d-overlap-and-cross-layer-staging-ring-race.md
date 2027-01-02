# `split-plane-moe-down-h2d-overlap-and-cross-layer-staging-ring-race`

- **Op:** `moe.offload`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Splitting offloaded MoE expert refills inside a captured CUDA Graph (`main` copies `w13` + runs fused `up` while `aux` copies `w2`, joined by `down_ready`) hides `min(T_H2D(w2), T_up)` (**`1.554 -> 1.474 ms`**, `1.05×` on PCIe Gen4 `sm_89`); conversely, multi-bank H2D staging rings that sync only on intra-layer wrap (`batch >= n_banks`) suffer **100% (`4,096 / 4,096`) cross-layer data corruption**, and sizing dynamic SMEM without subtracting `cudaFuncGetAttributes().sharedSizeBytes` fails launch with **`cudaErrorInvalidValue`** when static SMEM exceeds a hardcoded reserve (`6,144 B > 4,096 B` on `sm_89` `101,376 B` opt-in limit)!

## Mechanism & Math
1. **`WIN` — Intra-layer split-plane MoE H2D overlap (`fill_split`) inside CUDA Graphs:**
   - Standard single-stream expert refill copies both `w13` (gate+up) and `w2` (down) for missed experts before launching `w13` compute: $T_{\text{serial}} = T_{\text{H2D}}(w_{13}) + T_{\text{H2D}}(w_2) + T_{\text{up}} + T_{\text{down}}$.
   - With a 2-stream graph-safe schedule using only stream-ordered events (zero host sync):
     1. `main_stream`: copy `w13` misses -> `cudaEventRecord(up_ready, main_stream)`.
     2. `aux_stream`: `cudaStreamWaitEvent(aux_stream, up_ready, 0)` -> copy `w2` misses -> `cudaEventRecord(down_ready, aux_stream)`.
     3. `main_stream`: launch fused `w13 + SwiGLU` concurrently with `w2` H2D -> `cudaStreamWaitEvent(main_stream, down_ready, 0)` -> launch `w2`.
   - Saves $\Delta T = \min(T_{\text{H2D}}(w_2),\, T_{\text{up}})$ per layer. Gate strictly on `rows > 1 && live_slots < experts && plane_count == 2 && !pdl` (at `M = 1`, `T_up` is tiny; incompatible with same-stream PDL).
2. **`ANTI #1` — Cross-layer H2D staging-ring bank overwrite race:**
   - Multi-bank pinned/device H2D staging rings (`n_banks = 2..8`) that wait only on intra-layer wrap (`if (batch_idx >= n_banks)`) silently race across layer boundaries: layer `L + 1`, `batch 0` reuses `bank 0` and overwrites pinned host memory while layer `L`'s final H2D DMA on `bank 0` is still queued behind compute (**`4,096 / 4,096` words corrupted** under an `8M`-cycle delay!).
   - Fix: persist per-bank `bank_in_flight[b]` across layers and chunks. Rather than keeping CPU prefetch threads attached to CUDA calling `cudaEventSynchronize(ev_stage_h2d[b])` (which is also illegal inside graph capture), prefer **GPU Command Processor monotonic-sequence bank leases** on `cudaHostAllocMapped` (`cuStreamWriteValue32` / `CU_STREAM_MEM_OP_ATOMIC_REDUCTION` writing `bank_free_seq[b]` once H2D/consumer retires -> detached CPU worker with **0 CUDA calls** waits on `bank_free_seq[b]` or `futex_wake` from `cuLaunchHostFunc_v2(CU_HOST_TASK_SPINWAIT)`, refills bank `b`, and stores `bank_ready_seq[b]` -> `cuStreamWaitValue32(copy_stream, d_bank_ready[b], seq, GEQ)` — `2.99 us` pure doorbell, `0` SM threads, `0` events, `0` stale L2 on `sm_89`, works inside top-level CUDA Graphs via `BatchMemOpNode`; fallback `ev_stage_h2d[b]` + `cudaStreamWaitEvent(copy_stream, ev_stage_done[b], 0)` when MemOps v2 are unavailable -> `0 / 4,096` diffs). Also enforce RAII single-stream slot affinity so C++ exception unwind drains queued DMA before freeing pinned buffers.
3. **`ANTI #2` — Hardcoded static SMEM reserve crashing opt-in dynamic SMEM launches:**
   - Requesting `optin_smem - 4096` dynamic SMEM fails with `cudaErrorInvalidValue` whenever compiler-emitted static `__shared__` exceeds `4096 B` (e.g. `6,144 B` on `sm_89`: `97,280 + 6,144 = 103,424 > 101,376`).
   - Always query `cudaFuncGetAttributes(&attr, kernel)` and compute `max_dyn = optin_smem - max(attr.sharedSizeBytes, kStaticReserve)` (`95,232 B`, `cudaSuccess`), stepping down in 2 KiB aligned increments on opt-in rejection instead of cliff-falling to a small static fallback.
4. **Companion WDDM/WSL2 DMA traps:**
   - Under Windows WDDM / WSL2 (`cudaDevAttrCanUseHostPointerForRegisteredMem == 0`), `cudaMemcpyBatchAsync` requires resolving pinned host pointers via `cudaPointerGetAttributes` (`attr.devicePointer`), bypassing batch mode during `cudaStreamIsCapturing` or when a wave contains pageable memory, and issuing periodic non-blocking `(void)cudaStreamQuery(stream)` kicks to prevent WDDM user-mode command batching starvation/TDR (guard off on SYCL where `StreamQuery` blocks!).

## Actionable Rule
- Use 2-stream event-joined `fill_split` (`w13` + `up` overlapped with `w2` H2D) for partially offloaded multi-token (`rows > 1`) MoE layers inside captured CUDA Graphs.
- Track persistent per-bank `bank_in_flight[b]` across layer boundaries on every multi-bank VRAM/H2D staging ring using detached-CPU CP doorbells (`cuStreamWriteValue32`/`cuStreamWaitValue32` or top-level Graph `BatchMemOpNode`, `2.99 us/rt`, `0` SM threads, `0` events; add `cuLaunchHostFunc_v2(CU_HOST_TASK_SPINWAIT)` + `futex` for sleeping CPU workers) and verify with a delay-kernel + immediate host `0xBAD0F00D` poison test.
- Always size opt-in dynamic SMEM by subtracting real `cudaFuncGetAttributes(&attr, kernel).sharedSizeBytes` from `cudaDevAttrMaxSharedMemoryPerBlockOptin`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, PCIe Gen4, `nvcc 13.5`):**
  - Captured CUDA Graph (`12 MiB` `w13` + `6 MiB` `w2` pinned H2D + `up`/`down` kernels): serial = `1.554 ms` vs `fill_split` = **`1.474 ms` (`-0.079 ms`, `1.05×`, bitwise identical)**.
  - Cross-layer staging-ring poison harness (`8M`-cycle `clock64()` compute delay + immediate host `0xBAD0F00D` overwrite on `bank 0`): intra-layer-only wrap -> **`4,096 / 4,096` words corrupted**; persisted `bank_in_flight[b]` `ev_stage_h2d` wait -> **`0 / 4,096` corrupted**.
  - Dynamic SMEM sizing on `k_static_6kb_dyn` (`optin = 101,376 B`, `attr.sharedSizeBytes = 6,144 B`): hardcoded `4 KiB` reserve (`97,280 B` dyn) -> **`rc = 1 (cudaErrorInvalidValue)`**; `optin - attr.sharedSizeBytes` (`95,232 B` dyn) -> **`rc = 0 (cudaSuccess)`**.
- **Falsifier:** When MoE experts are 100% GPU-resident (`live_slots == experts`) or `M = 1` with `T_up << T_H2D(w2)`, `fill_split` event fan-out adds graph edges without meaningful overlap.

## Pitfalls
- Never reuse the same `cudaEvent_t` across consecutive layers inside a single captured CUDA Graph without verifying graph dependency capture semantics (each `cudaEventRecord` captures a clean dependency edge in stream capture mode, but host-side `cudaEventSynchronize` is illegal during capture!).
- Never assume `attr.sharedSizeBytes` is identical between CUDA 12.x and CUDA 13.x or across template instantiations — always query `cudaFuncGetAttributes` at runtime.
- `CU_GRAPH_NODE_TYPE_BATCH_MEM_OP` (`BatchMemOpNode`) works in top-level CUDA Graphs (`3.13 us/rt` on `sm_89`), but **fails `cuGraphInstantiate` with `CUDA_ERROR_INVALID_VALUE`** inside `WHILE`/`IF` Conditional Graphs and `DeviceLaunch` graphs ([cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)).
