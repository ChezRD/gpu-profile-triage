# `warp-specialization-pingpong-ada-named-bar-vs-hopper-setmaxnreg`

- **Op:** `cuda.kernel`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Hardware warp specialization diverges sharply by architecture: on consumer `sm_86`/`sm_89` (no `setmaxnreg`/TMA), naive producer/consumer warp specialization **regresses `-16.6%` (`82.4` vs `98.8 TOPS`, `barrier=23.7%`)** by wasting `25%` of TC warps and full consumer RF per producer, whereas **intra-CTA named-barrier ping-pong (`bar.sync 1/2, 128` with literal barrier IDs)** boosts `1 CTA/SM × 256t` by **`+11.4%` (`TC: 47.2% -> 59.5%`)**, and Hopper/Blackwell (`sm_90a`/`sm_100a`) unlock true `setmaxnreg.dec 24..40` + `setmaxnreg.inc 232` TMA/WGMMA ping-pong.

## Mechanism & Math

### 1. Why Naive Producer/Consumer Warp Specialization Fails on `sm_80..sm_89`
- Without PTX `setmaxnreg` (`sm_90+`), `ptxas` allocates the **maximum** register count of the entire `__global__` function uniformly to **every warp** in the CTA (producers AND consumers).
- Splitting `8` warps into `2` `cp.async` producer warps + `6` MMA consumer warps:
  1. Gives `0` extra registers to the 6 consumers (producers still hold `128–168` unused regs/thread),
  2. Cuts peak Tensor Core issue capacity by `25%` (`6/8` warps),
  3. Forces lockstep cross-role rendezvous barriers (`stall_barrier` jumps `14.0% -> 23.7%` on `sm_89`).

### 2. What Actually Works on Consumer `sm_86`/`sm_89` (and Non-TMA Paths)
1. **First choice — `2 CTAs/SM × 128t` hardware staggering (`+27.8%`):** When SMEM can fit `<= 48–49 KiB`, let two independent CTAs overlap `IMMA` with `cp.async`/`__syncthreads()`/epilogue (zero wasted producer registers, `100%` TC warps). See `smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering`.
2. **Second choice (when SMEM `> 50 KiB` forces `1 CTA/SM × 256t`) — Intra-CTA Named-Barrier Ping-Pong (`+11.4%`, `TC +12.3pp`):**
   - Split the 8 warps into two 4-warp (`128t`) compute groups (`grp = threadIdx.x >> 7`).
   - Both groups remain **100% full Tensor Core consumers** on independent SMEM halves, synchronizing via **compile-time literal** named barriers (`bar.sync 1, 128` vs `bar.sync 2, 128`) and offsetting periodic epilogue/SFU phases by `tile_k / 2` so Group 0 runs `IMMA` while Group 1 runs `MUFU`/epilogue/wait.
   - **Critical `ptxas` barrier-reservation trap:** Passing a runtime register `bar_id = grp + 1` to `asm volatile("bar.sync %0, 128;" :: "r"(bar_id))` forces `ptxas` to conservatively reserve **all `16` barriers** (`used 16 barriers`), whereas explicit `if (grp == 0) asm volatile("bar.sync 1, 128;" ::: "memory"); else asm volatile("bar.sync 2, 128;" ::: "memory");` uses only **`3` barriers** and saves `3` registers!
3. **Register Double-Buffering (`frag0`/`frag1`) Break-Even Law:**
   - **Never index register arrays with runtime `k & 1` (`uint32_t a[2][8]; a[k & 1][...]`)** — `ptxas` spills the entire array to local stack (`128 B` stack frame, `-4.3%`). Always unroll by 2 with compile-time `a0`/`a1` variables (`0 B` stack).
   - **Occupancy threshold:** When `warps/SMSP >= 4` and `LDSM/IMMA <= 0.5` (`0` bank conflicts), hardware warp scheduling already achieves `99.4%` TC (`short_sb = 1.2%`); adding `frag0/frag1` costs `+8..+32` regs (risking an 8-reg occupancy cliff: `51 -> 59 > 56` = `-3.1%`). Use `frag0/frag1` interleaved `LDSM(k+1)` **strictly when `warps/SMSP <= 2`** (`1–2` warps/SMSP) or when `LDSM/IMMA` approaches `1.0–2.0`.

### 3. True Hardware Warp Specialization (`sm_90a` / `sm_100a` TMA + `setmaxnreg` Ping-Pong)
- On Hopper/Blackwell with TMA (`1` warp drives bulk tensor loads with `0` SIMT address burn) and `setmaxnreg`:
  - Producer WG (`128t` or `32t` TMA leader): `setmaxnreg.dec.sync.aligned.u32 24` (or `40`).
  - Two Consumer WGs (`2 × 128t` = `256t`): `setmaxnreg.inc.sync.aligned.u32 232` (total CTA RF = `(40 + 232 + 232) * 128 = 64,512 <= 65,536` regs/SM; `ptxas` static blended average `~168 regs/thread`).
  - Consumer WG0 and WG1 **ping-pong** `WGMMA`/`UMMA` vs `SFU` online softmax (`FlashAttention-3`) or TMA epilogue stores (`CUTLASS 3.5` Ping-Pong) via `mbarrier` / named `bar.sync`, keeping Tensor Cores near `100%` across tile boundaries.

## Actionable Rule
1. **On `sm_80..sm_89`:** Never dedicate idle producer warps without `setmaxnreg` (hard `-17%` regression). Use `2 CTAs/SM × 128t` first; if SMEM `> 50 KiB` pins you to `1 CTA/SM × 256t`, use **literal-ID** `bar.sync 1, 128` / `bar.sync 2, 128` half-CTA ping-pong (`+11.4%`, `TC +12.3pp`).
2. **Gate register double-buffering (`frag0`/`frag1`) on `warps/SMSP <= 2` or `short_sb > 5%`:** Always unroll by 2 with compile-time buffer names (`0 B` stack); do not add `+16..+32` live registers if `warps/SMSP >= 4` already saturates `TC > 95%`.
3. **On `sm_90a`/`sm_100a`:** Pair TMA producer (`setmaxnreg.dec 24..40`) with `2×` consumer WGs (`setmaxnreg.inc 232`) in ping-pong order, ensuring exact RF conservation (`sum(wg_regs * wg_threads) <= 65,536`) and matching `__launch_bounds__`.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `1 CTA/SM × 256t`, `56 KiB` SMEM, `0 B` stack, cold `128 MiB` stream):**
  - Monolithic `__syncthreads()`: `98.82 TOPS` (`TC=47.2%`, `barrier=14.0%`, `47 regs / 1 bar`).
  - **Named-Barrier Ping-Pong (`bar.sync 1/2, 128`):** **`110.04 TOPS` (+11.4%)**, **`TC=59.5%` (+12.3pp)**, `barrier=10.4%`, `49 regs / 3 bars`.
  - **Naive Prod/Cons WS (2p+6c, no `setmaxnreg`):** **`82.41 TOPS` (-16.6% ANTI!)**, `TC=45.1%`, `barrier=23.7%` (`BARRIER_BOUND`).
- **Live `sm_89` Register Double-Buffering (`2 CTA × 256t = 4 w/SMSP`, `0.5 LDSM/IMMA`, exact parity):**
  - Bursted `LDSM.x4` (`51 regs`, `0 B` stack): **`175.06 TOPS` (`TC=99.4%`, `short_sb=1.2%`)**.
  - Interleaved compile-time `frag0/frag1` (`59 regs`, `0 B` stack): `169.58 TOPS` (`TC=99.2%`, `short_sb=0%`, `-3.1%` from `51 -> 59` reg cliff).
  - Runtime-indexed `a[k & 1]` (`58 regs`, `128 B` stack spill): `161.40 TOPS` (`-7.8%`).
- **Falsifier:** On `sm_90a`/`sm_100a` with TMA + `setmaxnreg`, re-verify producer/consumer WS with `ncu`: it wins whenever consumer WGs need `> 168` regs AND TMA frees `100%` of producer SIMT cycles.

## Pitfalls
- **Hopper `setmaxnreg` hang:** Conflicting `__launch_bounds__` or divergent warp-group entry into `setmaxnreg.{inc,dec}` permanently deadlocks the SM; every warp in the warpgroup must execute `setmaxnreg` in uniform lockstep.
- **Runtime barrier ID register:** Passing a variable `id` to `bar.sync %0, N` reserves all `16` hardware barriers and blocks multi-CTA residency when SMEM would otherwise allow `2 CTAs/SM`.
