# `ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync`

- **Op:** `cuda.kernel`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Correct cross-CTA, async-proxy, and multi-GPU synchronization requires exact PTX memory scopes (`cta` / `cluster` / `gpu` / `sys`), `cuda::atomic_ref` acquire-release instead of `volatile`, `ld.relaxed.gpu`/`ld.cg` spin-polling followed by a single post-loop `acquire` fence (avoiding `CCTL.IVALL` L1 wipes on every spin), explicit `fence.proxy.async.shared::cta` between generic and TMA/bulk proxies, and full `mbarrier` init/parity-loop/inval lifecycle discipline.

## Mechanism & Math
1. **PTX Memory Scope Hierarchy (`cta` < `cluster` < `gpu` < `sys`):**
   - Two threads synchronize only when both release and acquire operations cover a scope containing both threads: `cta` (same block), `cluster` (`sm_90+` distributed shared memory across CTAs in one GPC), `gpu` (all SMs on one device), and `sys` (host CPU + peer GPUs over PCIe/NVLink).
   - Narrowing the scope (e.g., `thread_scope_block` across CTAs or `thread_scope_device` for host-visible pinned rings) compiles cleanly yet silently violates happens-before under load.
2. **Why `volatile` Is Broken for Synchronization vs. `cuda::atomic_ref`:**
   - `volatile` only prevents register caching of the target variable; it provides **zero** compiler reordering fence and **zero** hardware memory-ordering semantics across SMs or proxies.
   - Replace `volatile` flags with `cuda::atomic_ref<T, cuda::thread_scope_*>` (`<cuda/atomic>`) using `memory_order_release` (`st.release.<scope>`), `memory_order_acquire` (`ld.acquire.<scope>`), `memory_order_relaxed` (`ld.relaxed.<scope>`), and `cuda::atomic_thread_fence(order, scope)`.
3. **Inter-SM L1 Incoherence & Spin-Loop `CCTL.IVALL` Trap:**
   - L1 caches are **not coherent across SMs**. Polling a cross-CTA flag with `ld.acquire.gpu` inside a spin loop lowers on `sm_80..sm_89` to `MEMBAR.ALL.GPU + CCTL.IVALL`, invalidating the entire SM L1 cache on **every** poll iteration (`~0.51–0.55 us` + cold-L1 reload tax on subsequent loads).
   - The fast, sound pattern is **relaxed poll → single acquire**: spin on `ld.relaxed.gpu` (or `ld.cg`, bypassing L1 straight to coherent L2) until the flag transitions, then issue one `cuda::atomic_thread_fence(memory_order_acquire, thread_scope_device)` (or one final `ld.acquire.gpu`) after exiting the loop.
4. **Generic Proxy vs. Async Proxy Visibility:**
   - Regular thread loads/stores (`STS`/`LDS`) execute in the *generic proxy*, while TMA / `cp.async.bulk` execute in the *async proxy*. Data written by threads before an async bulk copy (or initialized via generic stores) is not ordered with the async proxy until `fence.proxy.async.shared::cta` executes.
5. **Complete `mbarrier` Lifecycle (`sm_80+` / `sm_90+` / `sm_120+`):**
   - **Init:** Single elected thread executes `mbarrier.init`, followed by `fence.mbarrier_init.release.{cta,cluster}` and a block/cluster barrier (`__syncthreads()` / `cluster.sync()`) before any arrival or wait.
   - **Dual counter:** Hardware tracks both thread `arrivals` and async transaction bytes (`expect_tx` / `complete_tx`). Never issue a manual thread `arrive` on behalf of a hardware async copy engine (double-counting causes premature phase flip), and never treat `expect_tx` alone as completion.
   - **Spurious wakeup in `mbarrier.try_wait.parity`:** PTX explicitly allows `try_wait.parity` to return early (`pred == 0`) on internal timeout before the phase completes; it **must** sit inside a predicate retry loop (`while (!try_wait)` / `@!%p bra wait_loop`).
   - **2-phase parity wrap & invalidation:** Falling two phases behind flips `phase ^= 1` back to an already-completed parity (silent early release). Before re-initializing or repurposing `mbarrier` SMEM, execute `mbarrier.inval` (checked by CUDA 12/13 `synccheck`).
6. **Cluster Synchronization (`sm_90+`, DSMEM):**
   - Split `barrier.cluster.arrive` + independent local compute + `barrier.cluster.wait` hides GPC-wide synchronization latency; always pair remote DSMEM writes with cluster-scoped release/acquire barriers before buffer reuse.

## Actionable Rule
1. **Match PTX scope to physical producer/consumer distance:** Use `cta` within a block, `cluster` for DSMEM, `gpu` across CTAs on one GPU, and `sys` for CPU/P2P rings; never downgrade scope for speed.
2. **Eliminate `volatile` spin loops and in-loop `ld.acquire.gpu`:** Poll with `atomic_ref::load(memory_order_relaxed)` (`ld.cg`/L2) inside the spin loop and emit a single `memory_order_acquire` fence after the loop exits.
3. **Always guard `mbarrier` with init fence, retry loop, and `inval`:** Pair `mbarrier.init` with `fence.mbarrier_init.release.*`, wrap every `mbarrier.try_wait.parity` in a retry loop, insert `fence.proxy.async.shared::cta` between generic SMEM writes and TMA/bulk reads, and call `mbarrier.inval` before re-init.

## Verification & Falsifier
- **Static & SASS proof:** Run `gpu_diag.py hygiene <src> --strict` (`SYNC-01`, `SYNC-05`, `SYNC-06`) to catch unlooped `mbarrier.try_wait`, missing `"memory"` clobbers, and `volatile` spin waits, and `gpu_diag.py ptxas-matrix` to confirm zero `L1_WIPE_IN_SPIN_LOOP` (`CCTL.IVALL`/`MEMBAR.ALL.GPU` inside short backward `BRA` loops).
- **Runtime proof:** Run `gpu_diag.py sanitize -- <binary>` (`racecheck --racecheck-report hazard` catches missing `fence.proxy.async.shared` and `cp.async` hazards; `synccheck` catches `mbarrier` double-init without `inval`).
- **Falsifier:** Any `L1_WIPE_IN_SPIN_LOOP` hit in SASS, any `racecheck` proxy-fence hazard, or any non-deterministic value drift across repeated runs under high SM contention invalidates the memory-ordering protocol.

## Pitfalls
- Treating `mbarrier.try_wait.parity` as a blocking wait without a loop: passes short unit tests when hardware completes within the timeout window, then silently reads garbage under heavy DRAM/TMA congestion.
- Assuming `volatile` pointers enforce ordering between payload stores and flag stores: `ptxas` and out-of-order memory pipelines can make the flag visible before the payload reaches L2.
- Calling `mbarrier.init` again on a reused shared-memory union without `mbarrier.inval` first: triggers undefined behavior and CUDA 12/13 `synccheck` failures.
