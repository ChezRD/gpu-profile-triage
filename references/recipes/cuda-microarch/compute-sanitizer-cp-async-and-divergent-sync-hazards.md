# `compute-sanitizer-cp-async-and-divergent-sync-hazards`

- **Op:** `cuda.kernel`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Default `compute-sanitizer` flags miss uninitialized `__shared__` reads (requires `--initcheck-address-space all`) and cross-tool coverage (`-fdevice-sanitize=memcheck` crashes `racecheck` with CUDA error 700), while `racecheck --racecheck-report hazard` and `synccheck` catch `cp.async` missing-wait RAW hazards and mismatched block barriers deterministically.

## Mechanism & Math
The four `compute-sanitizer` sub-tools check orthogonal correctness invariants and impose strict build/flag preconditions:
1. **`memcheck`:** Must pass **first** (all other tools assume memory-error-free execution). Binary instrumentation misses intra-allocation/adjacent-allocation overflows unless `--padding N` or compile-time `-fdevice-sanitize=memcheck` is used; however, `-fdevice-sanitize=memcheck` injects fat-pointer metadata that **corrupts `racecheck`, `initcheck`, and `synccheck`** (causing spurious illegal memory accesses).
2. **`initcheck`:** Defaults to `--initcheck-address-space global`, silently skipping `__shared__` reads. Passing `--initcheck-address-space all` tracks per-byte `__shared__` initialization across all active threads (catching small-`n_out` / partial-tile `M < tile_slots` uninitialized SMEM reads in compressed KV/GEMM owner packing). **Fix:** place contiguous `16 B`-aligned SMEM staging tiles (`kimg`/`vimg`) back-to-back and cooperatively sweep `(total_bytes / 16)` `uint4` zeros across the CTA before packing (**`29 -> 0` `initcheck` errors** on `M = 3 < 32`, `0` extra regs on `sm_89`).
3. **`racecheck`:** Detects `__shared__` WAW/WAR/RAW races and missing `cp.async.wait_group` / `mbarrier` synchronization (`invalid memcpy_async synchronization`). **Trap:** Intra-warp hazards emit `WARNING` (`0 errors` in summary) and exit `0` unless `--racecheck-report hazard` / `--racecheck-report all` is parsed for `0 hazards` / warnings! (Note: `racecheck` does *not* detect `__global__` races.) **Device-scoped `sm_89` (`CUDA 13.5`, driver `620.85.02`) blind spots:** `racecheck 13.5 --racecheck-report all` returned `RC=0` (`0 hazards`) on same-phase `__shared__` `atomicAdd`/`atomicMax` vs. plain shared read (`static_atomic_add`, `static_atomic_max`) and on cross-warp unsynchronized shared read/write (`t31` `atomicAdd` vs `t32` plain read) — always keep static DRF (`faial --mode drf`) mandatory alongside `racecheck`.
4. **`synccheck`:** Detects divergent `__syncthreads()` across non-exited warps in a CTA, `Missing wait` when threads arrive on an `mbarrier` phase and exit without waiting before `mbarrier.inval`, and `__syncwarp(mask)` when an executing lane is omitted from `mask`. **Blind spots:** It does *not* catch threads declared in `mask` that fail to reach `__syncwarp()`, nor exited threads before `BAR.SYNC`; on `sm_89` (`CUDA 13.5`, driver `620.85.02`), `synccheck` also returned `RC=0` (`0 errors`) on divergent `bar.warp.sync 0xffffffff` (`syncwarp_sites`, `syncwarp_round_skip`) because `ptxas 13.5` emits a `BSSY` + `CALL.REL.NOINC` thunk. Never extrapolate these `sm_89` passes to weaken checks on other GPUs or toolkits.

## Actionable Rule
1. Compile **two** test binaries (or keep sanitizer builds vanilla): `-O3 -lineinfo` for `racecheck`/`initcheck`/`synccheck`, and optionally `-fdevice-sanitize=memcheck` (or `--padding 256`) strictly for `memcheck`. Never pass a `-fdevice-sanitize=memcheck` binary to `racecheck`/`initcheck`/`synccheck`.
2. Always invoke:
 - `compute-sanitizer --tool memcheck --error-exitcode=1`
 - `compute-sanitizer --tool initcheck --initcheck-address-space all --error-exitcode=1`
 - `compute-sanitizer --tool racecheck --racecheck-report hazard --error-exitcode=1` (and assert `0 hazards`, not just `0 errors`!)
 - `compute-sanitizer --tool synccheck --error-exitcode=1`
3. Enforce `cp.async.commit_group` + `cp.async.wait_group <N>` + CTA-uniform `__syncthreads()` before any cross-warp SMEM read, and keep all `__syncthreads()` outside divergent `if` branches (predicate stores/loads, never early-`return` before a barrier).

## Verification & Falsifier
- **Silicon probe (`sm_89`, RTX 4060 Ti):**
 - `initcheck` default reported `0 errors` on an uninitialized `__shared__` read; `--initcheck-address-space all` caught all 32 `Uninitialized __shared__ memory read of size 4 bytes`.
 - `racecheck --racecheck-report hazard` caught `128 warnings` (`Potential RAW hazard detected (invalid memcpy_async synchronization)`) when `cp.async.wait_group 0` was omitted, while returning `0 errors` in the error count.
 - `synccheck` caught `32 errors` (`Barrier error detected. Divergent thread(s) in block`) when warp 0 and warp 1 entered different `__syncthreads()` sites.
 - Running `racecheck` on a `-fdevice-sanitize=memcheck` binary crashed the clean fixed kernel with `cudaErrorIllegalAddress (700)`.
 - After fixes, the `-O3 -lineinfo` binary passed all 4 tools with `0 errors, 0 hazards`.

## Pitfalls
- Treating `compute-sanitizer` exit code `0` without `--error-exitcode=1` as passing (by default, `compute-sanitizer` exits `0` even when errors are printed!).
- Forgetting `--target-processes all` when the target binary launches CUDA work in a child process (results in silent "0 kernels checked").
