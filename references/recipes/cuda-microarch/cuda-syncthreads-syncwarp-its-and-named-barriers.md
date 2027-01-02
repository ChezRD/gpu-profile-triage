# `cuda-syncthreads-syncwarp-its-and-named-barriers`

- **Op:** `cuda.kernel`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Under Volta+ Independent Thread Scheduling (`sm_70..sm_120`), lanes maintain independent program counters and never automatically reconverge after divergent branches: `__syncthreads()` requires strict CTA-uniformity (zero early returns or warp-only branches), named barriers (`bar.sync 0..15`) require warp-multiple participant counts (`b % 32 == 0`) plus `asm volatile(... ::: "memory")`, and `__syncwarp(mask)` / `*_sync(mask, ...)` must use explicit masks (never `__activemask()` or legacy unsynced warp intrinsics).

## Mechanism & Math
1. **Independent Thread Scheduling (ITS, `sm_70+`):**
   - Pre-Volta architectures shared one PC per warp (`SIMT` lockstep); starting at `sm_70`, each lane owns an independent PC and call stack (`BSSY`/`BSYNC` convergence barriers are compiler-scheduled, not architectural lockstep).
   - Consequently, implicit warp-synchronous communication through `__shared__` or `__global__` memory without `__syncwarp(mask)` / `__syncthreads()` is **Undefined Behavior**, and all legacy unmasked warp intrinsics (`__shfl`, `__shfl_up`, `__shfl_down`, `__shfl_xor`, `__ballot`, `__any`, `__all`) are deprecated/illegal.
2. **CTA-Uniformity of `__syncthreads()` / `bar.sync 0`:**
   - A block barrier (`__syncthreads()`, `__syncthreads_count/and/or`, `bar.sync 0`) inside `if (cond)` or a loop is legal **if and only if** `cond` evaluates identically for **every thread in the CTA** (CTA-uniform, NOT merely warp-uniform like `(threadIdx.x >> 5) == 0`).
   - Early `return` or `break` on `threadIdx.x >= N` before a subsequent `__syncthreads()` strands the remaining threads in permanent deadlock/UB.
   - `__syncthreads()` synchronizes threads and memory visibility of synchronous `STS`/`LDS` ops, but **does NOT wait** for in-flight `cp.async` (`LDGSTS`) copies; cross-warp consumption requires `cp.async.commit_group` + `cp.async.wait_group <N>` **prior** to `__syncthreads()`.
3. **Named Hardware Barriers (`bar.sync a, b` / `barrier.sync a, b`) & Compiler Reordering:**
   - Each CTA provides exactly **16 hardware barrier resources (`0..15`)**, where ID `0` is reserved for `__syncthreads()`.
   - Participant count `b` **must be a non-zero multiple of warp size (`32`)**, and every participating lane must supply the identical barrier ID `a`. **Critical ITS trap (`sm_89` deadlock verified):** in PTX, `bar.sync a, b` is an alias for **`barrier.sync.aligned a, b`**, which requires all 32 warp lanes to arrive converged; entering `bar.sync 1, 64` from divergent branches **permanently deadlocks on `sm_89` (`RC=124` timeout under `synccheck`)**, whereas unaligned `barrier.sync 1, 64` (or an explicit `__syncwarp()` before `bar.sync`) passes `synccheck` with `0` errors!
   - **Repeated block-reduction slot-0 WAR overwrite (`racecheck`):** Writing the final block-reduce value back into `warp_min[0]` inside a loop lets warp 0 overwrite `warp_min[0]` on the next iteration before slower warps read it (**`16` `racecheck` WAR errors** under `500 ns` warp skew); store the block result in dedicated `warp_min[32]` (`warp_min[33]`) + `__syncthreads()` (`0` hazards).
   - Pairing `bar.arrive <ID>` and `bar.sync <ID>` on the **same** barrier ID within the same thread group causes a double arrival and deadlock; ping-pong across distinct IDs (e.g., `1` and `2`) or use `mbarrier`.
   - Raw inline PTX `asm("bar.sync ...")` without `volatile` AND without the `"memory"` clobber permits `cicc`/`ptxas` to hoist or sink `STS`/`LDS`/`LDG`/`STG` across the barrier.
4. **`__syncwarp(mask)` Contract & `__activemask()` Hazard:**
   - Every lane whose bit is `1` in `mask` must execute the **same** `__syncwarp(mask)` / `*_sync(mask, ...)` with the identical `mask`, and no lane with bit `0` may execute it.
   - `__activemask()` snapshots only the lanes instantaneously executing in lockstep at that PC; under ITS and compiler code motion, different lanes observe inconsistent masks, causing silent corruption or deadlock.
   - Hoisting `shfl.sync(0xFFFFFFFFu, ...)` out of divergent branches and predicating the result with `SEL` simultaneously guarantees ITS mask soundness and eliminates `ptxas 13+` `CALL.REL.NOINC -> RET.REL.NODEC` + `STL`/`LDL.LU` outlining spills.
5. **Verified `sm_89` (`CUDA 13.5`) Warp-Collective Edge Semantics:**
   - **`shfl.sync.{up,down}.b32` delta masking:** hardware masks `delta` by **`31` (`0x1F`), NOT `width - 1`** — e.g. `delta=10, width=8` clamps every lane to self (`p=0`) instead of shifting by `10 % 8 = 2`.
   - **`SHFL.BFLY` (`__shfl_xor_sync`) inactive-lane trap:** `maxLane = (lane & ~(width - 1)) | (width - 1)`, `src = lane ^ (laneMask & 31)`. Only `src > maxLane` sets `p=0` and keeps self; if `src <= maxLane` and `src` is **inactive** in `mask`, hardware sets **`p=1` and returns `0`** (e.g. `mask=0x55555555, laneMask=1, width=32 -> lane 0 gets 0 (p=1)`).
   - **`__match_{any,all}_sync` bitwise equality:** compares raw 32/64-bit representations (`+0.0f` and `-0.0f` do not match; distinct NaN payloads produce distinct masks).
   - **CUDA 13.5 SIMD rename:** legacy `__vabsdiff2` is removed in CUDA `13.5`; use typed `__vabsdiffs2` / `__vabsdiffu2` / `__vabsdiffs4` / `__vabsdiffu4`.

## Actionable Rule
1. **Enforce CTA-uniform barriers:** Never place `__syncthreads*()` behind `threadIdx`-dependent branches, loops, or early `return`s; guard only loads/stores inside `if (tid < N)` and keep `__syncthreads()` unconditional.
2. **Always emit `asm volatile(... ::: "memory")` for inline PTX sync:** Every `bar.sync`, `barrier.sync`, `bar.arrive`, `bar.red`, `bar.warp.sync`, `cp.async.wait_*`, `mbarrier.*`, and `fence.*` inline PTX block must carry both `volatile` and `"memory"` clobber.
3. **Ban legacy warp ops and `__activemask()` collective masks:** Replace legacy `__shfl*`/`__ballot`/`__any`/`__all` with `*_sync(mask, ...)` using explicit masks (`0xFFFFFFFFu`, full-warp `__ballot_sync`, or static sub-warp masks), and prefer unconditional full-warp shuffles with predicated selection.
4. **Validate named barriers statically:** Keep IDs in `1..15` (leaving `0` for `__syncthreads()`), keep thread counts exact multiples of `32`, and never reuse the same barrier ID for consecutive `bar.arrive` + `bar.sync` without phase alternation.

## Verification & Falsifier
- **Static proof:** Run `gpu_diag.py hygiene <src> --strict` (`SYNC-01..04`) to catch missing `volatile`/`"memory"` clobbers, legacy warp ops, `__activemask()` masks, and invalid named barrier IDs/counts, plus `gpu_diag.py sync-check <src>` (LLVM `UniformityAnalysis`) to prove zero `DIVERGENT` CTA-wide barriers across the full CFG (including early returns).
- **Runtime proof:** Run `gpu_diag.py sanitize -- <binary>` (`synccheck` + `racecheck --racecheck-report hazard`) on edge shapes (`N % 32 != 0`, non-multiple block sizes) and `gpu_diag.py ptxas-matrix` to confirm zero `SHFL_TRAMPOLINE_SPILL` and zero unawaited `LDGSTS -> BAR.SYNC`.
- **Falsifier:** Any `BARRIER_DIVERGENCE_CTA` in `sync-check`, any `synccheck` error, or any `racecheck` `WARNING` invalidates the synchronization contract and must be fixed before benchmarking.

## Pitfalls
- Assuming `if ((threadIdx.x >> 5) == 0) { __syncthreads(); }` is safe because it is warp-uniform: `__syncthreads()` waits for **all** warps in the CTA, so restricting it to one warp is an immediate CTA deadlock.
- Passing `cp.async` without `commit_group` + `wait_group` before `__syncthreads()`: threads synchronize cleanly while SMEM still holds stale bytes from the previous iteration.
- Relying on `faial-drf` alone for warp-mask or ITS verification: `faial-drf` runs with `--ignore-warp-ops` and does not validate `__syncwarp` masks or `__activemask()` divergence.
