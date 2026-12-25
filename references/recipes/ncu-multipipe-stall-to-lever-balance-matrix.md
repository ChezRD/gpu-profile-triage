# `ncu-multipipe-stall-to-lever-balance-matrix`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Saturating Tensor Cores without choking ALU, LSU, SFU, or RF requires reading NCU warp-stall signatures jointly with pipe utilizations (`pipe_tensor`, `pipe_fma`, `pipe_alu`, `pipe_lsu`, `pipe_xu`, `DRAM%`) and applying the exact orthogonal rebalancing lever — eliminating blind occupancy or unroll tweaks that shift stalls from one pipe into another.

## Mechanism & Math

Every SM sub-partition (SMSP) issues at most **1 warp instruction per clock** across 5 orthogonal execution pipes (`TC`, `ALU/INT`, `FP32/FMA`, `LSU/MIO`, `SFU/XU`) plus the `UDP` uniform datapath (`0` SIMT registers). Peak multi-pipe efficiency means `TC` (or `DRAM` on memory-bound decode) is the sole limiting pipe (`>= 75–95%` of its stratified ceiling) while every helper pipe stays strictly below its hard saturation cliff:

| Dominant NCU Stall Signature | Companion Pipe / Counter State | Physical Root Cause | Exact Rebalance Lever (In Priority Order) |
|---|---|---|---|
| **`stall_barrier` (`> 10%`)** | `CTAs/SM == 1`, `TC < 70%`, `occ <= 25%` | Whole SM freezes on every `__syncthreads()` and tile epilogue | 1) Shrink SMEM to `<= 48–49 KiB` (`+1 KiB` rsv) to unlock **`2 CTAs/SM × 128t`** (`+27.8%` TOPS, `+20pp` TC).<br>2) If locked at `1 CTA/SM × 256t`, split into **`bar.sync 1/2, 128` ping-pong** (`+11.4%`, literal IDs).<br>3) Remove asymmetric producer/consumer skew before barrier. |
| **`stall_long_scoreboard` (`> 20%`)** | `DRAM < 65%`, `TC < 65%`, `L2 hit < 80%` | Global memory latency not hidden (`stages × T_compute < L_dram`) | 1) Increase `cp.async` pipeline depth (`2 -> 3` stages, watching `50 KiB` `2-CTA` cliff!).<br>2) Lift `warps/SMSP` from `1 -> 2..4` or add `2×` register ILP accumulators.<br>3) Add `CCTL.E.PF1/PF2` (`K+1` prefetch) on irregular paged KV/MoE loads; verify `.EF` polarity (`LDG.E.EF` streaming only, NEVER on batched reuse!). |
| **`stall_mio_throttle` (`> 8%`)** | `L1 Shared Conflicts > 0` | SMEM bank conflicts serializing `LDS`/`LDSM`/`STS`/`LDGSTS` | Apply closed-form XOR swizzle (`Swizzle<3,4,3>` / `(row >> shift)` matching 32/64/128 B row width) or `+4B/+16B` pad; prove `0` BC via `faial --mode bc` + `sass-conflicts`. |
| **`stall_mio_throttle` (`> 8%`)** | `L1 Shared Conflicts == 0` | LSU/MIO queue saturated (`> 2.0` `LDSM+LDS+SHFL` per `16-cyc` MMA, or `LDGSTS` burst) | 1) Split `cp.async` bursts across K-subtiles (`CpAsyncRange`), hoist `sb=0` preload.<br>2) Widen `LDSM.x2 -> LDSM.x4`, `LDS.S8 -> LDS.32/128`.<br>3) Eliminate cross-lane `SHFL.IDX` via lane-aligned weight pre-packing or `REDUX.*` (`5.1×` fewer LSU ops). |
| **`stall_short_scoreboard` (`> 8%`)** | `warps/SMSP <= 2`, `TC < 85%` | `LDSM`/`LDS`/`SHFL` or `MUFU` consumer reads result before `~20–28 cyc` latency completes | 1) Move `LDSM(k+1)` earlier using compile-time `frag0`/`frag1` double-buffering (`0 B` stack — ONLY if it doesn't cross an 8-reg occupancy cliff!).<br>2) Increase warp tile (`2×2` -> `2×4` MMA accumulators) to lengthen independent MMA chain between `LDSM` and use. |
| **`stall_math_pipe_throttle` (`> 20%`)** | **`TC >= 80%`** | **Healthy TC saturation!** Tensor Core pipe is full. | **Do NOT chase micro-stalls** — pivot to work reduction (lower bit-width, 2:4 `IMMA.SP`, `BMMA` if `p·q <= 3`, epilogue fusion, or larger batch). |
| **`stall_math_pipe_throttle` (`> 20%`)** | **`TC < 65%`**, `ALU` or `FMA` high | Helper math (`> 8` `ALU`/`FFMA` ops per `16-cyc` MMA) choking issue/collector | 1) Hoist loop indices, strides, and masks to **`UDP` (`UR`/`UIADD3`/`UIMAD`/`ULDC`)** (`0` SIMT ALU/RF).<br>2) Replace `FFMA` dequant behind `IMMA` with `LOP3`/`PRMT`/`IMAD` (`+12.7%` vs `+23.0%` interference).<br>3) Replace `I2F`/`F2I` (`8 cyc` `VQ_MUFU`) with `I2FP`/`F2IP` (`2 cyc`) or magic-bias `+12582912.0f`; replace `/3` with `(x*171)>>9` and eliminate `IMAD.WIDE/HI` (`4 cyc`). |
| **`stall_not_selected` (`> 25%`)** | `occ >= 67%`, `IssueSlotUtil` high, `TC`/`DRAM` stagnant | Over-subscribed warps thrashing issue ports, L1/L2, or RF banks | **Intentionally lower occupancy** (`67% -> 33–50%`, `2–4 w/SMSP`) to buy wider register tiles (`2×` ILP, higher L1/SMEM reuse, fewer global loads) and verify `3E` vs `2E+1O` RF bank parity (`sass-lsu-shfl-vs-lds-and-rf-parity-rules`). |
| **`stall_lg_throttle` (`> 10%`)** | `DRAM < 70%`, `LDG` width `< 16 B` | Narrow scalar global loads (`LDG.U8`/`U16`/`32`) exhausting LG issue queue | Vectorize to `16 B`-aligned `uint4`/`float4` (`LDG.E.128`) or `cp.async.cg 16B`; fuse separate elementwise readers into one pass. |
| **`stall_no_instruction` (`> 5%`)** | `.text > 64 KiB` (`> 4096` SASS insts) | L1 instruction-cache thrashing from excessive `#pragma unroll` | Cap outer `#pragma unroll 1` or split inner unroll factor to keep `.text <= 48–64 KiB` (`pragma-unroll-sra-mlp-icache-rf-and-smem-rules`). |

## Actionable Rule
1. Always inspect **paired** metrics (`primary pipe SOL%` + `top 3 stall_%` + `achieved/theoretical occ` + `L1 shared conflicts` + `waves`), never a single scalar counter in isolation.
2. Separate **healthy** `stall_math_pipe_throttle` (`TC >= 80%` -> PIVOT to algorithmic work reduction) from **pathological** `stall_math_pipe_throttle` (`TC < 65%` -> helper ALU/FFMA/SFU choking TC issue).
3. Enforce the per-MMA consumer co-issue envelope (`<= 2.0 LSU`, `<= 2.0 MUFU`, `<= 8 ALU/INT`, `4–6 UDP` per `16-cyc` MMA; halve all budgets on `8-cyc` datacenter `sm_80`/`sm_90a`/`sm_100a`) while keeping `>= 2 CTAs/SM`, `2–4 warps/SMSP`, and `eta_SM(T, N_SM) >= 0.85`.
4. After every rebalance edit, re-capture NCU at pinned clocks and verify that the **primary throughput metric** (`TOPS`, `GB/s`, or `ms`) improved — never accept a stall reduction that traded `barrier` for `long_scoreboard` or regressed wall time.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) NCU calibration across 4 regimes (`diag_ncu_v2.json`):**
  - *Pathological single-CTA barrier regime (`A1`):* `TC=47.2%`, `math=26.8%`, `barrier=14.0%`, `short_sb=13.1%`, `mio=2.5%` -> applying `2 CTA/SM × 128t` (`A2`) moved `TC` to **`67.3%` (+20.1pp)** and cut `mio` `2.5×` (`1.0%`) and `short_sb` (`9.9%`).
  - *Anti-pattern naive WS (`B3`):* `TC=45.1%`, `barrier=23.7%` (`BARRIER_BOUND`) -> replacing with literal-ID named-bar ping-pong (`B2`) lifted `TC` to **`59.5%` (+14.4pp)** and cut `barrier` to `10.4%`.
  - *Healthy TC saturation (`C1`):* `TC=99.4%`, `math_pipe_throttle=82.5%`, `not_selected=5.0%`, `short_sb=1.2%`, `mio=0.0%` (`175.06 TOPS`) — proves `stall_math_pipe_throttle > 80%` with `TC > 95%` is the **ceiling**, not a defect!
- **Falsifier:** On `sm_100a` (`tcgen05` asynchronous TMEM MMA) and `sm_90a` (`WGMMA`), Tensor Core issue stalls surface via `stall_wait` / `mbarrier` waits rather than `stall_math_pipe_throttle`; check `smsp__pipe_tensor_cycles_active` alongside `stall_wait` and `warpgroup` occupancy.

## Pitfalls
- Trying to drive `stall_math_pipe_throttle` to `0%` when `TC >= 85%` degrades throughput by starving the Tensor Core queue.
- Optimizing `TheoreticalOccupancy` from `33% -> 67%` via `-maxrregcount` when `stall_not_selected` is already high or `TC >= 80%` triggers register spills (`STL`/`LDL`) or halves register ILP, cutting real TOPS.
