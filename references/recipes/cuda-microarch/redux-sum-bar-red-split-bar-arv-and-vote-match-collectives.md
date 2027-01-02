# `redux-sum-bar-red-split-bar-arv-and-vote-match-collectives`

- **Op:** `cuda.kernel`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Live `sm_89 @ 2535 MHz` silicon measurements across hardware barrier and warp-collective pipes show: `REDUX.{SUM,MIN,MAX,AND,OR,XOR}` beats `5x SHFL.BFLY` `5.1x` solo and **`2.28x–4.22x` behind `IMMA.16832`** (escaping the `>2.0 LSU/MMA` SHFL cliff!), `BAR.RED.{POPC,AND,OR}` (`__syncthreads_count/and/or`, `0 B` SMEM) beats SMEM reductions `1.71x–2.47x` and SMEM `atomicAdd` `1.95x`, ping-pong `BAR.ARV + BAR.SYNC` speeds up `1 CTA/SM` producer-consumer loops `1.25x` (`-19.9%`), `__ballot_sync` (`VOTE.ANY`) packs 1-bit KV bit-planes `7.25x` faster than SMEM, and `__match_all_sync` wins `33.4x` on uniform global `+1` but regresses `0.64x–0.91x` on SMEM `+1` (already coalesced by `ATOMS.POPC.INC.32`).

## Mechanism & Measured Silicon Matrix (`sm_89 @ 2535 MHz`, `cuobjdump -sass`)

### 1. `REDUX.{SUM,MIN,MAX,AND,OR,XOR}` vs `5x SHFL.BFLY` Behind `IMMA.16832.S8`

| Benchmark (`sm_89`, `256t/CTA`) | `REDUX` Path (`REDUX.* UR*, R*`) | `5x SHFL.BFLY` Baseline | Speedup | Why It Wins |
|---|---|---|---:|---|
| **Isolated warp reduction** (all 6 ops) | **`2.05 SM-cyc/wop`** (`42.01 Gops/s`) | `10.44–10.54 SM-cyc/wop` (`8.2 Gops/s`) | **`5.09x–5.14x`** | `1` hardware `REDUX` vs `5` LSU `SHFL.BFLY` + `5` ALU ops |
| **`IMMA` + `1x` warp sum** (baseline `174.95T`) | **`158.54 TOPS`** (`+10.35%` ovh) | `69.39 TOPS` (`+152.13%` ovh!) | **`2.28x`** | Avoids crossing the `>2.0 LSU/MMA` `SHFL` cliff! |
| **`IMMA` + `2x` warp sums** | **`141.79 TOPS`** (`+23.38%` ovh) | `33.61 TOPS` (`+420.48%` ovh!) | **`4.22x`** | `10x SHFL` collapses TC to `19%`; `2x REDUX` stays at `81%` |

### 2. Hardware CTA Predicate Reductions (`BAR.RED.{POPC,AND,OR}` + `B2R.RESULT`)
- **`__syncthreads_count(pred)`** -> `BAR.RED.POPC.DEFER_BLOCKING` + `B2R.RESULT` (**`0 B` SMEM**): **`0.235 ms`** (`36.31 SM-cyc/CTA-op`, `2.374 G-CTA-ops/s`; `BAR.RED.{AND,OR}` = `0.252 ms`).
- Beats warp `__ballot_sync+__popc` + `SMEM[8]` + 1 barrier (`0.402 ms`) by **`1.71x`**, 2-barrier SMEM reduction (`0.580 ms`) by **`2.47x`**, and per-thread SMEM `atomicAdd` (`0.458 ms`, lowered to `ATOMS.POPC.INC.32`) by **`1.95x`**. Ideal for MoE active-token counts, sparse KV survivor counts, and CTA-wide early exit.

### 3. Split Arrive-Wait Barriers (`BAR.ARV` + `BAR.SYNC.DEFER_BLOCKING`)
- **Cross-pipe Producer-Consumer** (producer warps `LDG/SMEM + ALU`, consumer warps `IMMA + ALU`, ping-pong barrier IDs `0` and `1`): **`1.25x` (`-19.88%`, `0.384` vs `0.479 ms`)** at `1 CTA/SM` (`grid=34`, large-tile prefill regime) and **`1.09x` (`-7.89%`, `0.858` vs `0.931 ms`)** at `4 CTA/SM`.
- Same-pipe INT ALU at `4 CTA/SM`: only `1.01x–1.04x` (inter-CTA warp switching already hides stalls).
- **DEADLOCK FALSIFIER:** Issuing BOTH `bar.arrive 0, N` AND `bar.sync 0, N` by the same threads on the **same barrier ID `0`** double-arrives and deadlocks the GPU! Every participating thread must execute exactly **1** arrival per barrier phase — use ping-pong barrier IDs `0`/`1` (producers `bar.arrive 0 -> ALU -> bar.sync 1`; consumers `bar.sync 0 -> read -> bar.arrive 1`) or `mbarrier`.

### 4. Warp Collectives for 1-Bit KV Packing (`VOTE.ANY`) & Uniform Routing (`MATCH.ALL`)
- **1-bit `BMMA` KV bit-plane packing (`__ballot_sync` -> `VOTE.ANY`):** **`0.523 ms`** (`25.55 G-words/s`, `3.37 SM-cyc/word`) — **`7.25x` faster** than `SMEM[8][32]` gather (`3.793 ms`) and **`5.42x` faster** than SMEM `atomicOr` (`2.833 ms`).
- **`__match_all_sync` (`MATCH.ALL`) uniform fast-path:**
  - Global `+1` (`RED.E.ADD.STRONG.GPU`): **`33.40x`** at `100%` uniform (`0.641` vs `21.410 ms`), **`2.25x`** at `50%` uniform, `0.98x` at `0%`.
  - SMEM `val=3` (`ATOMS.ADD`): **`5.81x`** at `100%`, **`2.94x`** at `50%`, `0.78x` at `0%`.
  - **SMEM `+1` (`ANTI`, `0.64x–0.91x`):** `sm_89` hardware already coalesces SMEM `+1` into `ATOMS.POPC.INC.32` (`0.442` vs `0.690 ms` at `100%` uniform!). Also **`__match_any_sync`** on mixed warps regresses **`11.2x`** (`5.990` vs `0.533 ms`).

## Actionable Rule
1. **Replace every 5-step `SHFL.BFLY` integer warp sum/min/max/and/or/xor (`sm_80+`) with `redux.sync.*` (`__reduce_*_sync`)** — mandatory inside `IMMA`/`BMMA` loops (`2.28x–4.22x` speedup).
2. **Use `__syncthreads_count` / `_and` / `_or` (`BAR.RED.*`)** for all CTA-wide predicate counts and early-exit flags (`0 B` SMEM, `1.71x–2.47x` faster).
3. **Use ping-pong `bar.arrive 0` / `bar.sync 1` split barriers** specifically in `1 CTA/SM` cross-pipe producer-consumer kernels (`1.25x`), strictly 1 arrival/thread per barrier ID.
4. **Pack 1-bit KV/weight bit-planes via `__ballot_sync` (`7.25x`)**; use `__match_all_sync` only for global atomics or non-unit SMEM adds, NEVER for SMEM `+1` increments.

## Verification & Falsifier
- Inspect SASS for `REDUX.SUM.S32`, `BAR.RED.POPC.DEFER_BLOCKING`, `B2R.RESULT`, `BAR.ARV`, `VOTE.ANY`, `MATCH.ALL` (`0` parity errors across all tests; `sm_120a` SASS verified identical).
- Falsifier: `REDUX.SUM` supports `int32`/`uint32` only (no FP32 `REDUX.ADD` on `sm_80..sm_120a`); for FP32 sums, accumulate in INT32 fixed-point or use `SHFL.BFLY` strictly outside the `IMMA` inner loop.

## Related Recipes
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [moe-warp-match-aggregated-routing-atomics](../moe-distributed/moe-warp-match-aggregated-routing-atomics.md)
- [swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant](../epilogue-norm-math/swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant.md)
