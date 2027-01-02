# `orthogonal-thread-coarsening-and-cp-async-l1-bypass`

- **Op:** `cuda.kernel`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Thread coarsening along the orthogonal (Y/Z) dimension preserves unit-stride warp coalescing (+14.7% BW on sm_89: 241.5 vs 210.6 GB/s vs X-coarsening), while unpipelined cp.async.cg L1 bypass regresses -14.5% (226.0 vs 264.5 GB/s) compared to cp.async.ca.

## Mechanism & Math
1. **Thread Coarsening Axis:** When each thread computes $k$ output elements (`thread coarsening`) to reuse loaded operands/registers, assigning $k$ contiguous elements along the **innermost (X) dimension** (`x0 = tid_x * k + {0..k-1}`) forces adjacent threads in a warp to access addresses separated by stride $k$, breaking 128 B warp burst coalescing into $k$ partial sector transactions. Assigning $k$ elements along an **outer dimension (Y or Z)** (`y0 = tid_y * k + {0..k-1}`) keeps all 32 lanes of a warp at consecutive X addresses on every step `0..k-1`, achieving full 100% sector efficiency while retaining $k$-fold register/shared reuse.
2. **Companion L2 Window & Swizzle Limits** (see `l2-persisting-access-window-hitratio-and-ctx-reset` and `persistent-cta-loop-and-group-m-register-cliff-on-ada`): Remapping 1D CTA IDs into `GROUP_SIZE_M x num_bn` blocks improves L2 hit rate **only** when the kernel is DRAM-bound and `working_set > L2` while the swizzled group slice `GROUP_M * BM * K + GROUP_N * BN * K` fits inside L2 (`<= 0.5 * L2`). Similarly, `cudaStreamAttributeAccessPolicyWindow` (`cudaAccessPropertyPersisting` on `sm_80+`) reserves at most `prop.persistingL2CacheMaxSize` (`22 MiB` of `32 MiB` on `sm_89`); setting `num_bytes * hitRatio > persistingL2CacheMaxSize` (or summing concurrent streams' persisting windows past it) causes hardware **random eviction thrashing inside the set-aside partition**, and failing to reset via `cudaAccessPropertyNormal` / `cudaCtxResetPersistingL2Cache()` starves subsequent kernels.
3. **`cp.async.cg` L1-bypass polarity:** `cp.async.cg` (`LDGSTS.E.BYPASS.128`) frees 4 registers vs `LDG+STS` and bypasses L1 for streaming multi-stage pipelines, but without pipelined overlap (`wait_group 0` every step) or when data has L1 reuse, bypassing L1 regresses (`-14.5%` measured vs `cp.async.ca`).

## Actionable Rule
1. Never coarsen a thread across the contiguous (stride-1) array dimension unless each thread loads a single aligned `128`-bit vector (`uint4`) and distributes across registers; default to coarsening along Y/Z (`x = tid_x`, `y = tid_y * k + r`).
2. Query `prop.l2CacheSize` and `prop.persistingL2CacheMaxSize` at runtime; enforce `sum(num_bytes * hitRatio) <= prop.persistingL2CacheMaxSize` across concurrent streams, reset L2 policy windows with `cudaAccessPropertyNormal` after the target stage, and enable `GROUP_SIZE_M` only when DRAM traffic drops in `ncu`.
3. Use `cp.async.cg` (`LDGSTS.E.BYPASS.128`) only inside multi-stage (`>= 2`) pipelined loops where SMEM reuse replaces L1 reuse; prefer `cp.async.ca` or direct `LDG.128` for single-stage/L1-reused loads.

## Verification & Falsifier
- **Silicon probes (`sm_89 @ 2535 MHz`):**
 - `coarsen_y_coalesced`: `0.556 ms` (**`241.53 GB/s`**) vs `coarsen_x_strided`: `0.637 ms` (`210.59 GB/s`) -> **+14.7% BW** from coarsening orthogonal to X.
 - `cp.async.ca_16B` (`LDGSTS.E.128`): `0.254 ms` (`264.52 GB/s`, `16 regs`) vs `cp.async.cg_16B` (`LDGSTS.E.BYPASS.128`) unpipelined: `0.297 ms` (`225.99 GB/s`, **`-14.5%`**).
 - Live `sm_89` query: `L2 = 32 MiB`, `persistingL2CacheMaxSize = 22 MiB`; `GROUP_M=8` tied row-major (`17.753 vs 17.747 ms`) when `A+B = 32 MiB` already fit L2, confirming `GROUP_M` should not be enabled blindly.
- **Falsifier:** NCU `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests` > `4` sectors/req confirms X-stride coalescing failure; `lts__t_sector_hit_rate` dropping after enabling `AccessPolicyWindow` confirms persisting-window oversubscription.

## Pitfalls
- Hardcoding `32 MiB` or `22 MiB` L2 budgets instead of querying `cudaGetDeviceProperties` breaks portability across 8 GB / datacenter SKUs.
