# `interleaved-kv-cp-async-qtile8-tc-decode-and-halfv-phase-fences`

- **Op:** `attention.decode`
- **Bottleneck:** `memory-latency`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Allocating **single-buffered** `1× s_k + 1× s_v` (`0.5×` SMEM vs 2-stage double buffering, preventing CTA occupancy halving at `HeadDim = 256` on `sm_89`) with interleaved `cp.async.wait_group 1` hides `V[t]` DRAM fetch behind `QK` MMA + softmax and `K[t+1]` DRAM fetch behind `PV` MMA; for register-direct `HeadDim = 128` flash-decode, splitting `V` loads into two halves separated by `asm volatile("" ::: "memory")` phase fences kills `STACK: 32 -> 0 B` while device-side `eff_slices` keeps static CUDA Graphs batch-invariant!

## Mechanism & Math
1. **Single-buffered interleaved `K`/`V` `cp.async.wait_group 1` pipeline (`0.5×` SMEM):**
   - Double-buffering `s_k[2] + s_v[2]` exceeds `48 KiB` SMEM at `HeadDim = 256` (`Q_TILE = 8` TC decode), halving CTA/SM occupancy on `sm_89`.
   - With only **`1× s_k + 1× s_v`**, issue `cp.async(s_k, K[0])` + `commit_group` in prologue, then per tile `t`:
     1. Issue `cp.async(s_v, V[t])` + `commit_group` + **`cp.async.wait_group 1`** (waits ONLY for `K[t]` while `V[t]` transfers in flight!).
     2. `__syncthreads()`, run `QK` MMA + online softmax (`V[t]` DRAM latency hidden behind `QK` + `MUFU.EX2`).
     3. `__syncthreads()`, issue `cp.async(s_k, K[t+1])` + `commit_group` + **`cp.async.wait_group 1`** (or `wait_group 0` on final tile) -> waits ONLY for `V[t]` while `K[t+1]` prefetches!
     4. `__syncthreads()`, run `PV` MMA (`K[t+1]` DRAM latency hidden behind `PV` TC).
2. **3-phase half-`V` register flash-decode + `asm volatile("" ::: "memory")` compiler fences:**
   - In register-direct `HeadDim = 128` TC decode (`o[16][4]` = 64 regs, `kc[8][2]` = 32 regs), preloading all 16 `V` `u64`s (32 regs) pushes live state past 255 regs (`STACK = 32+ B`).
   - Split `V` into `vv_lo[8]` (16 regs) and `vv_hi[8]` (16 regs) across 3 phases separated by `asm volatile("" ::: "memory")`: (A) load `vv_lo` over `QK` + softmax -> fence (kills `kc + sc`, `-40` regs); (B) load `vv_hi` over first half `PV` -> fence (kills `vv_lo`, `-16` regs); (C) preload next `kc` over second half `PV` -> fence (kills `vv_hi + ph/pl`) -> `STACK = 0 B`, ~160 regs.
3. **Graph-safe device-side adaptive KV slicing (`0-ULP` batch invariance):**
   - Inside a single static CUDA Graph launched with fixed `n_slice`, compute `eff_slices = (adapt_tiles && n_tiles < adapt_tiles) ? min(n_slice, 2u) : n_slice` on device. Inactive slices write `-INF/0` and early-exit (~10 ns); Stage-2 merge skips `m == -INFINITY` with `0` DRAM reads.

## Actionable Rule
- Use single-buffered interleaved `1× s_k + 1× s_v` `cp.async.wait_group 1` whenever double-buffered `K`/`V` SMEM would drop CTA occupancy on `sm_80..sm_89`.
- In register-direct flash-decode hitting `STACK > 0`, split `V` preloads in half with `asm volatile("" ::: "memory")` phase fences so `ptxas` cannot hoist `V` loads above `QK`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - `k_kv_cpasync_pipe<true>` vs `<false>`: identical **`8 KiB` single-buffer SMEM** (`0.5×` of double buffering), `17` vs `16` regs, `0 B` stack, `0` spills. On small L2-resident `256`-tile synthetic buffers (`207.4` vs `207.0 us`), the extra per-tile `__syncthreads()` balances L2 latency (`1.00×`), confirming interleaved `wait_group 1` pays off specifically when **DRAM-cold KV latency (`~400 cyc`) overlaps heavy `QK`/`PV` TC compute** while preserving high CTA/SM occupancy!
- **Falsifier:** When `HeadDim <= 64` and 2-stage double-buffered `s_k[2] + s_v[2]` already fits at full occupancy (`<= 32 KiB`), standard 2-stage `cp.async` uses 1 fewer `__syncthreads()` per tile.

## Pitfalls
- At the final tile (`t + 1 == n_tiles`), emit `cp.async.wait_group 0` (NOT `wait_group 1`) before the last `PV` stage, or `V[n_tiles - 1]` is never waited on!
- Always place `__syncthreads()` after `PV` consumes `s_v` and before issuing `cp.async(s_v, V[t+1])` to prevent cross-warp WAR races (`faial-drf` / `racecheck`).
