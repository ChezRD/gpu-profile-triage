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
4. **Generic Proxy vs. Async Proxy Visibility (`sm_90+` & CUDA `13.4+` `sm_120a` Read-Scoped TMA Reuse):**
   - Regular thread loads/stores (`STS`/`LDS`/`ldmatrix`) execute in the *generic proxy*, while TMA / `cp.async.bulk` / `tcgen05.mma` execute in the *async proxy* (note: `cp.async` writes SMEM in the *generic* proxy, so feeding `tcgen05.mma` requires `fence.proxy.async.shared::cta` — waiting on `mbarrier` alone does not cross proxies!).
   - **SM120 TMA SMEM stage-reuse WAR (CUDA `>= 13.4`):** Instead of heavy `fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S`) when consumers return an SMEM stage to TMA producers, use the asymmetric read-scoped pair: consumer `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;` + producer `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;` — verified in `nvcc 13.5 -arch=sm_120a` SASS to emit **`0` `FENCE.VIEW.ASYNC.S`** (two barrier-annotated scheduling slots).
   - **Producer exit drain & `tcgen05.alloc`:** Producer warps using `cp.async.mbarrier.arrive.noinc` or `tcgen05.mma` MUST drain in-flight copies (`cp.async.wait_all` / final `tcgen05.commit` wait) before exiting so async arrivals never hit freed CTA SMEM; lanes reading a `tcgen05.alloc` TMEM base pointer from SMEM need `__syncwarp()`.
   - **Cluster Split-K `st.async`:** Peer arrival waits for remote `st.async.shared::cluster.mbarrier::complete_tx::bytes` MUST use **`.acquire.cluster`** (`mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64`), never `.acquire.cta`.
5. **Complete `mbarrier` Lifecycle (`sm_80..sm_89` vs `sm_90+`):**
   - **Init:** Single elected thread executes `mbarrier.init`, followed by `fence.mbarrier_init.release.{cta,cluster}` (`sm_90+` cluster) and a block/cluster barrier (`__syncthreads()` / `cluster.sync()`) before any arrival or wait.
   - **Dual counter:** Hardware tracks both thread `arrivals` and async transaction bytes (`expect_tx` / `complete_tx`). Never issue a manual thread `arrive` on behalf of a hardware async copy engine (double-counting causes premature phase flip), and never treat `expect_tx` alone as completion.
   - **Architecture wait split (`sm_80..sm_89` vs `sm_90+`):** `mbarrier.try_wait.parity` **requires `.target sm_90+`** (`ptxas` hard error on `sm_89`); on `sm_80..sm_89` use token-based `mbarrier.test_wait.shared::cta.b64 p, [addr], state_tok` returned by `mbarrier.arrive`. In **both** cases (`test_wait` on `sm_80..sm_89` and `try_wait.parity` on `sm_90+`), PTX permits non-blocking / timeout early returns (`pred == 0`), so the wait **must** sit inside a retry loop (`while (!done)` / `@!%p bra wait_loop`).
   - **Synchronous CTA barrier cost:** On `sm_89`, `mbarrier` `arrive + test_wait` costs **`2.88×`** more than hardware `bar.sync` (`59.9` vs `20.8 ns/bar`) — reserve `mbarrier` for async `cp.async`/TMA/warpgroup producer-consumer pipelines, not plain synchronous CTA barriers.
   - **2-phase parity wrap & invalidation:** Falling two phases behind flips `phase ^= 1` back to an already-completed parity (silent early release). Before re-initializing or repurposing `mbarrier` SMEM, execute `mbarrier.inval` (checked by CUDA 12/13 `synccheck`, which also flags `Missing wait` when arriving threads exit before waiting prior to `mbarrier.inval`).
   - **Verified `sm_89` (`CUDA 13.5`) `mbarrier`, `cp.async`, `bar.sync`, and scope lowering:**
     - `mbarrier.init [bar], N` writes `lo32 = 0x40000000 - N` and `hi32 = 0x80000000 - N`; `arrive` returns `tok` with phase parity in bit `63` and `0x80000000 - remaining` in bits `[62:32]`; `mbarrier.arrive.noComplete` lowers to `MEMBAR.ALL.CTA` + `ATOMS.ADD [bar+4]`; `cp.async.mbarrier.arrive.noinc` emits `ARRIVES.LDGSTSBAR.64 [URZ]`; `mbarrier.arrive.expect_tx` requires `sm_90+`.
     - `cp.async.cg` supports `16 B` only (4/8 B rejected by `ptxas`; `.ca` allows `4`/`8`/`16 B`); `src-size < bytes` zero-fills `[src_size, bytes)` (`LDGSTS.E.BYPASS.128.ZFILL`) and `src-size == 0` accepts `src = NULL` (`!PT` predicate).
     - `bar.sync 1, 0` is silently accepted by `ptxas 13.5` and lowered to `BAR.SYNC.DEFER_BLOCKING 0x1` (all CTA threads); `atom.shared.sys.add.u32` is silently downgraded to plain `ATOMS.ADD` (dropping `.sys`).
     - In 3D blocks, `%laneid = lin % 32` wraps across `y`/`z`, while PTX `%warpid` (`SR_WARPID`) is the **SM hardware warp slot**, NOT `lin / 32` — never use `%warpid` to index per-warp SMEM arrays.
6. **Cluster Synchronization (`sm_90+`, DSMEM):**
   - Split `barrier.cluster.arrive` + independent local compute + `barrier.cluster.wait` hides GPC-wide synchronization latency; always pair remote DSMEM writes with cluster-scoped release/acquire barriers before buffer reuse.

## Actionable Rule
1. **Match PTX scope to physical producer/consumer distance:** Use `cta` within a block, `cluster` for DSMEM, `gpu` across CTAs on one GPU, and `sys` for CPU/P2P rings; never downgrade scope for speed.
2. **Eliminate `volatile` spin loops and in-loop `ld.acquire.gpu`:** Poll with `atomic_ref::load(memory_order_relaxed)` (`ld.cg`/L2) inside the spin loop and emit a single `memory_order_acquire` fence after the loop exits.
3. **Always guard `mbarrier` with init fence, retry loop, and `inval`:** Pair `mbarrier.init` with `fence.mbarrier_init.release.*`, wrap every `mbarrier.try_wait.parity` in a retry loop, insert `fence.proxy.async.shared::cta` between generic SMEM writes and TMA/bulk reads, and call `mbarrier.inval` before re-init.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) `cuobjdump -sass` + `ptxas` + NCU Evidence:**
  - **Spin-loop `CCTL.IVALL` SASS proof (`cuda::atomic_ref<int, thread_scope_device>`):**
    - `while (f.load(memory_order_acquire) == 0) {}` lowers on `sm_89` to `0270 ISETP -> 0280 CCTL.IVALL -> 0290 @!P0 BRA 0x250`, wiping the entire SM L1 cache on **every** poll iteration (thrashing sibling warps/CTAs on the same SM).
    - `while (f.load(memory_order_relaxed) == 0) {}; atomic_thread_fence(memory_order_acquire);` cleanly hoists `MEMBAR.ALL.GPU` + `CCTL.IVALL` strictly **after** the loop (`0290 @!P0 BRA 0x260 -> 02b0 MEMBAR.ALL.GPU -> 02d0 CCTL.IVALL`).
  - **ISA gate (`ptxas` 13.5):** compiling `mbarrier.try_wait.parity` for `sm_89` fails with `Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`; `mbarrier.test_wait` with the `mbarrier.arrive` token compiles cleanly on `sm_80..sm_89`.
  - **Synchronous CTA barrier NCU cost (`34` CTAs × `128t`, `512` barriers):** `bar.sync` (`__syncthreads()`) = **`10.66 us` (`20.8 ns/bar`, `185K` insts)** vs `mbarrier` `arrive + test_wait` = **`30.66 us` (`59.9 ns/bar`, `874K` insts — `2.88×` slower)**.
- **Static & Runtime Gates:** Run `gpu_diag.py hygiene <src> --strict` (`SYNC-01`, `SYNC-05`, `SYNC-06`), `gpu_diag.py ptxas-matrix` (`0` `L1_WIPE_IN_SPIN_LOOP`), and `gpu_diag.py sanitize -- <binary>` (`racecheck --racecheck-report hazard` + `synccheck`).
- **Falsifier:** Any `L1_WIPE_IN_SPIN_LOOP` hit in SASS, any `racecheck` proxy-fence hazard, or any non-deterministic value drift across repeated runs under high SM contention invalidates the memory-ordering protocol.

## Pitfalls
- Treating `mbarrier.try_wait.parity` as a blocking wait without a loop: passes short unit tests when hardware completes within the timeout window, then silently reads garbage under heavy DRAM/TMA congestion.
- Assuming `volatile` pointers enforce ordering between payload stores and flag stores: `ptxas` and out-of-order memory pipelines can make the flag visible before the payload reaches L2.
- Calling `mbarrier.init` again on a reused shared-memory union without `mbarrier.inval` first: triggers undefined behavior and CUDA 12/13 `synccheck` failures.
