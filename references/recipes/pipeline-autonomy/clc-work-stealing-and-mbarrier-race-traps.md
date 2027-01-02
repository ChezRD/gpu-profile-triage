# `clc-work-stealing-and-mbarrier-race-traps`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Hardware Cluster Launch Control (sm_100+/sm_120+) speeds up only skewed workloads (e.g. ragged MoE/masked attention) while regressing uniform dense grids (-3.8% at 0.04 steal cost) and leaving last-wave SM starvation unchanged; meanwhile mbarrier phase/tx-count and TMEM-load-fence races cause silent 4-element corruptions.

## Mechanism & Math
On `sm_100+` / `sm_120+`, `clusterlaunchcontrol.try_cancel` lets a running CTA asynchronously cancel one **not-yet-launched** cluster in the same grid and inherit its CTA ID via an `mbarrier` transaction (`16 B` opaque response). Unlike an arbitrary software work queue: (1) if `remaining_tiles < SMs`, some SMs still sit idle in the final wave; (2) issuing `try_cancel` after observing a failed query is **undefined behavior**; and (3) on uniform-cost tiles (dense GEMM or unmasked attention), CLC's query/mbarrier overhead regresses vs static round-robin persistence. Separately, `mbarrier` tracks **two independent counters** (thread arrival count + async `expect_tx` byte count): manually arriving on behalf of an async DMA/MMA engine double-counts, and releasing a TMEM/SMEM accumulator stage under `elect_one()` or before `fence_view_async_tmem_load()` + full-consumer-warp `consumer_release` (at `ceil_div(sf_cols, epi_tile_n) - 1` for overlapping accumulators) causes silent WAR data corruption (`4` mismatched elements in production block-scaled GEMMs).

## Actionable Rule
1. Use **static persistent scheduling** for uniform dense GEMMs/attention and interleaved causal tiles; reserve **CLC work-stealing** strictly for data-dependent variable tile durations (block-sparse attention, heavily skewed MoE) where `tile_CV > 0.3` outweighs `~3–5%` CLC query overhead.
2. Never issue a second `clusterlaunchcontrol.try_cancel` from a CTA after `query_cancel.is_canceled` returns `false`.
3. Pair every `mbarrier.arrive.expect_tx` strictly 1-to-1 with its asynchronous byte-completing operation (`TMA`, `CLC`, `tcgen05.commit`), place `fence_view_async_tmem_load()` + full consumer-group release (not `elect_one`) before recycling overlapping accumulator columns (`idx = ceil_div(sf_cols, epi_tile_n) - 1`), and sync the entire compute warpgroup (not `__syncwarp`) after TMEM load fences when multiple warps share `dS`/epilogue buffers.

## Verification & Falsifier
- **Discrete-event 34-SM simulation (verified empirically):** With `steal_overhead = 0.04` tile-units, CLC regresses on `Uniform_35_tiles` (`2.000 -> 2.080`, `0.962x`), `Uniform_136_tiles` (`4.000 -> 4.160`, `0.962x`), and `Causal_272_tiles` (`9.677 -> 9.997`, `0.968x`), winning only on `Skewed_MoE` (`39.650 -> 38.654`, `1.026x+`).
- **PTX check (verified empirically):** `clusterlaunchcontrol.try_cancel` + `mbarrier.init` assemble cleanly on both `sm_100a` and `sm_120`.
- **Falsifier:** Any persistent dense GEMM where enabling CLC decreases throughput vs static persistence must revert to static rasterization; any overlapping-accumulator kernel failing `4-element` differential parity check must inspect `ceil_div` overlap release index and `fence_view_async_tmem_load()` placement.

## Pitfalls
- Treating `mbarrier.arrive.expect_tx` as proof that the async copy was already issued or finished (`expect_tx` only increments the pending byte counter).
