# `ptxas-sm90-cp-async-cache-hint-and-tma-mispredication-traps`

- **Op:** `cuda.kernel`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Two silent `ptxas` codegen bugs on `sm_90+`: (1) before CUDA `13.4`, `ptxas` can misencode `cp.async ... .L2::cache_hint` cache-policy registers on `sm_90+`; (2) updating a cached boolean loop predicate inside a persistent tile-scheduler branch can cause `ptxas` to mispredicate the current tile's TMA coordinates — derive predicates directly from the tile index (`idx < total`), and on `sm_90+` use `mbarrier.try_wait.parity` with `suspend_time_hint` instead of tight-spinning `test_wait`.

## Mechanism & Math
Low-level PTX async-copy and Hopper/Blackwell TMA schedulers expose subtle `ptxas` codegen hazards that compile with zero warnings and pass shallow unit tests while corrupting production shapes:
1. **`cp.async .L2::cache_hint` Register Misencoding (`sm_90+`, CUDA `< 13.4`):**
   - Passing a 64-bit L2 eviction policy descriptor (`createpolicy.fractional`) via `cp.async.{cg,ca}.shared.global.L2::cache_hint.L2::256B` on `sm_90+` with toolkits older than CUDA `13.4` can trigger `ptxas` register misencoding, causing illegal memory accesses or silent data corruption.
   - Safe guard: enable `.L2::cache_hint` on `cp.async` only when `__CUDA_ARCH__ < 900 || (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))`. Keep `.L2::256B` prefetch hint unconditionally on `sm_80+`.
2. **Cached Boolean Predicate Causing TMA Coordinate Mispredication:**
   - Inside a persistent GEMM scheduler (`get_next_block`), maintaining a cached boolean flag updated inside the `if` branch (`if (has_more) { ... has_more = ...; }`) allows `ptxas` predication hoisting to mispredicate the **current** tile's TMA coordinate computation.
   - Deriving the branch directly from the loop counter (`dp_mn_next_index < mn_blocks`) keeps `ptxas` predicate liveness unambiguous.
3. **`mbarrier` Wait & Cluster Init Discipline (`sm_90+` vs `sm_80`):**
   - On `sm_90+`, replace busy-spin `mbarrier.test_wait.parity.shared::cta.b64` with `mbarrier.try_wait.parity.shared::cta.b64 p, [addr], parity, 10000000` (hardware sleep hint `10 ms` frees warp scheduler slots while waiting on TMA/async work).
   - For cluster-scoped mbarriers (`kUseCluster`), always execute `fence.mbarrier_init.release.cluster; barrier.cluster.arrive; barrier.cluster.wait;` before any CTA issues a TMA multicast load.

## Actionable Rule
1. Guard `cp.async ... .L2::cache_hint` on `sm_90+` behind CUDA `>= 13.4` (fall back to plain `.L2::256B` on older `sm_90+` toolkits).
2. In persistent TMA tile schedulers, compute the data-parallel loop condition directly from the tile index (`dp_mn_next_index < mn_blocks`), never from a cached boolean mutated inside the branch.
3. Use `mbarrier.try_wait.parity` with `suspend_time_hint` on `sm_90+` and explicit `fence.mbarrier_init.release.cluster` + `barrier.cluster.{arrive,wait}` for cluster mbarriers.

## Pitfalls & Falsifiers
- **Masking with `compute-sanitizer` only on `sm_89`:** Both bugs are `sm_90+`-specific (`ptxas` Hopper/Blackwell backend); always run `gpu_diag.py ptxas-matrix --archs ...,sm_90a,sm_100a,sm_120a` and validate TMA coordinate paths on `sm_90+` hardware.
