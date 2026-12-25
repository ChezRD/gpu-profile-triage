# `sub-4bit-sm-starved-tile-and-splitk-balance`

- **Op:** `gemm.projection`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** When `grid < sm_count * max_ctas_per_sm` leaves `waves < 1.0` (e.g., `grid=160`, `waves=0.67` on 34 SMs = `33%` wave-1 starvation), deterministic 2-stage Split-K (`2x..3x`) or halving `BN` restores `waves >= 1.34` without dropping below 4 warps/CTA.

## Mechanism & Math
Even when `grid > sm_count` (e.g., `grid = 160 > 34` SMs on `sm_89`), a lightweight kernel (`<= 32` regs, `128` threads, `<= 14 KiB` SMEM) allows `max_ctas_per_sm = 7`, giving `34 * 7 = 238` concurrent CTA slots per wave (`waves = 160 / 238 = 0.672`). One-third of every SM's resident wave capacity sits empty for the kernel's entire duration, reducing latency-hiding warp occupancy by `33%`.
Fixing `waves < 1.0` requires either:
1. **Deterministic 2-stage Split-K (`grid.z = 2` or `3`, `0 ATOM/RED`):** Raises `grid` from `160 -> 320` (`waves = 1.34`) or `480` (`waves = 2.02`), filling 100% of wave-1 slots while keeping `BN` weight reuse intact.
2. **Halving `BN` (`128 -> 64`) while preserving `>= 4` warps/CTA:** Doubles `grid_n` (`160 -> 320`, `waves = 1.34`) with zero second-stage reduction launch—strictly better than Split-K when activation `A` is small (`M <= 16`) and fits in L2/SMEM. Never shrink below `4` warps/CTA (`128` threads) or downshape `M=128 -> M=64` 2-warp CTAs, which strips latency hiding (`+15.6%` regression).

## Actionable Rule
1. Compute `wave_slots = sm_count * min(max_ctas_regs, max_ctas_smem, max_ctas_threads)`. Whenever `grid < wave_slots` (`waves < 1.0`), first try halving `BN` (keeping `>= 4` warps/CTA and `16 B` coalesced loads); if `BN` is already minimal, enable deterministic 2-stage Split-K (`grid.z = ceil(wave_slots / grid)`) with a small `f32` partial workspace (`0` global atomics).
2. Bound `GROUP_M * BM * K * weight_bytes <= 0.5 * L2_bytes` (`<= 16 MiB` on `sm_89` 32 MB L2) so widened grids do not thrash L2 weight reuse.

## Verification & Falsifier
- **Empirical probe:** `grid=160` on `34 SMs` at `7 CTAs/SM` = `238 slots`, `waves = 0.672` (`67.2%` active). `Split-K=2` or `BN/2` yields `grid=320`, `waves=1.34` (`100%` wave-1 fill); `Split-K=3` yields `grid=480`, `waves=2.02`.
- **Falsifier:** Enabling Split-K when `waves >= 1.5` (`grid >= 357`) adds global partial write+reduce traffic and extra launch overhead, regressing throughput (`15-50%` on already-saturated grids).

## Pitfalls
- Using `grid < sm_count` alone misses partial-occupancy starvation (`grid=160 > 34`, yet `waves=0.67 < 1.0`!). Always check `waves_per_sm < 1.0`.
