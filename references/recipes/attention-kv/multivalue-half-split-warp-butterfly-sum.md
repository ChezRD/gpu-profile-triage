# `multivalue-half-split-warp-butterfly-sum`

- **Op:** `attention.decode`
- **Bottleneck:** `mio-throttle`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Reducing $P$ independent FP32 accumulators across 32 warp lanes via a half-split scatter-reduce butterfly requires only $P - 1 + (5 - \log_2 P)$ `SHFL.BFLY` instructions instead of $5P$ (`P=4`: `6` reduce + `3` gather = `9` vs `20`; `P=8`: `9` vs `40` = `4.44×` fewer shuffles) while staying **100% bitwise `0-ULP` identical** (`bit_diffs = 0`), speeding `P=8` warp reductions `4.77×` (`2,403 -> 504 us`) and 4-head multi-query block scoring `1.40–1.71×` on `sm_89`.

## Mechanism & Math
1. **Why naive $P \times 5$ `SHFL.BFLY` chokes `MIO`/`LSU`:** On Ampere/Ada (`sm_86`/`sm_89`), `SHFL.SYNC` runs on the shared `MIO`/`LSU` queue (`4.0 cyc/warp` throughput). When a warp reduces $P \in \{4, 8\}$ independent heads/rows/outputs (e.g., 4-head sparse-attention block scoring, `P=8` multi-row GEMV, or speculative multi-query scoring), issuing $P$ separate 5-step butterfly reductions emits $5P$ `SHFL.BFLY` instructions (`20` for `P=4`, `40` for `P=8`), even though every lane only needs its final value (or lane 0 only needs $P$ scalars).
2. **Exact `0-ULP` half-split butterfly identity:** At butterfly stride $16$: instead of exchanging both `v[i]` and `v[i+4]` across both halves of the warp, lanes `0..15` compute `v[i] + shfl_xor(v[i], 16)` while lanes `16..31` compute `v[i+4] + shfl_xor(v[i+4], 16)` using a **single** `SHFL.BFLY 16` per pair! Because floating-point addition is commutative ($a + b \equiv b + a$ bitwise in IEEE-754) and each value's reduction tree pairs the **exact same lanes** in the exact same order (`16 -> 8 -> 4 -> 2 -> 1`), the result is **100% bitwise identical (`memcmp == 0`, `0-ULP`)** to $P$ independent reductions:
   - `P = 4`: `2` (`xor 16`) + `1` (`xor 8`) + `3` (`xor 4,2,1`) = **`6` reduction shuffles** (each group of 8 lanes holds one head's exact sum) + optional `3` gather shuffles onto lane 0 = **`9` vs `20` shuffles**.
   - `P = 8`: `4` (`xor 16`) + `2` (`xor 8`) + `1` (`xor 4`) + `2` (`xor 2,1`) = **`9` shuffles** (each group of 4 lanes holds one accumulator's exact sum) vs **`40` shuffles (`4.44×` fewer)**.
3. **Register-resident multi-query `NQ` occupancy cliff:** Holding `NQ` queries × 4 heads in registers eliminates `4× LDS.128` SMEM reloads per key block, but pushing `NQ = 4` (64+ live FP32 query regs) raises register pressure past the 64-reg tier (`29 -> 44 -> 45 -> 64+` regs); if `NQ = 4` crosses the occupancy cliff (`> 80` regs), split into two `NQ = 2` passes.

## Actionable Rule
1. Whenever a warp reduces $P \in \{2, 4, 8, 16\}$ independent scalar accumulators across all 32 lanes, replace `for (p) warp_sum(v[p])` with the half-split scatter-reduce butterfly (`xor 16`, `xor 8`, ..., then parallel `xor 4, 2, 1`).
2. Keep the reduced results distributed across lane groups (`(lane & 3) == 0` writes `out[lane >> 2]`) whenever possible to avoid even the final gather shuffles.
3. For register-resident multi-query scoring (`NQ = 1..4`), check `ptxas -v` register count at `NQ = 4`; if it crosses an occupancy tier (`> 64` or `> 80` regs), run `2× NQ=2`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `32,768` warps/blocks, `D=128`, verified `bit_diffs = 0`):**
  - `P = 8` warp reduction (`64` inner iters): `8× warp_sum` (`40 SHFL`) = `2,403.12 us` vs `warp_sum8_split` (`9 SHFL`) = **`504.01 us` (`4.77×` speedup, `0` bit diffs)**.
  - `4-head` multi-query block scoring (`NQ = 1..4`, `32,768` blocks, `D=128`):
    - `NQ = 1`: `24.12 -> 17.26 us` (**`1.40×`**, `28/29` regs, `0` bit diffs).
    - `NQ = 2`: `43.74 -> 28.14 us` (**`1.55×`**, `44/44` regs, `0` bit diffs).
    - `NQ = 3`: `69.38 -> 40.65 us` (**`1.71×`**, `45/40` regs, `0` bit diffs).
    - `NQ = 4`: `84.08 -> 53.51 us` (**`1.57×`**, `SHFL: 80 -> 36`, `0` bit diffs; up to `2.33×` under cold cache).
  - **`P = 16, S = 4` recursive DFS `TR=2` extension (`eq=1`, `0-ULP`):** interleaving pairs `(h, h+8)` into a 3-deep DFS butterfly keeps the same `17` shuffles/slot as flat `TR=1` (vs `80` in naive `16× warp_sum`) while cutting live accumulator registers nearly in half: `naive = 0.139 ms`, `TR1_flat = 0.039 ms (3.58×, REG:125)`, **`TR2_dfs = 0.039 ms (3.58×, REG:64, -61 GPRs)`**.
- **Falsifier:** If a kernel is strictly DRAM-bandwidth-bound (`DRAM >= 85%` of peak) and only performs one warp reduction per `>= 1 KiB` of cold DRAM loaded, halving `SHFL` counts will be hidden behind memory latency (`< 3%` wall change).

## Pitfalls
- Always pass explicit `0xFFFFFFFFu` mask outside divergent branches (`sm_70+` Independent Thread Scheduling); never place half-split shuffles inside `if (lane < 16)`.
- When `P` is not a power of 2 (e.g., `P = 3` or `6`), pad up to the next power of 2 (`4` or `8`) with `0.0f` lanes — `9` shuffles for `P = 6` still beats `30` shuffles by `3.33×`.
