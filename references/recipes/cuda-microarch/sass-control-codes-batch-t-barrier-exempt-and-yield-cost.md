# `sass-control-codes-batch-t-barrier-exempt-and-yield-cost`

- **Op:** `cuda.kernel`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Every 128-bit `sm_70+` SASS instruction encodes stall `[108:105]`, inverted `!yield` `[109]`, and overloaded `[124:122]` (`batch_t` `START`/`START_TILE`/`END`/`BARRIER_EXEMPT` fuzzy-barrier & warp-priority vs `.reuse` when `usched_info in 17..27`); flipping `yield=0 -> 1` in a hot `sm_89` `FFMA` loop costs `3.34x-3.61x` (`1.11 -> 4.01 cyc/FFMA`), while binary-patched `BARRIER_EXEMPT` / warp priority yields up to `+31.9%` on microkernels (`+5.4%` E2E).

## Mechanism & Math
Since Volta (`sm_70`) through Ada (`sm_89`) and Blackwell (`sm_100`/`sm_120`), every 128-bit SASS instruction stores scheduling control metadata in the upper 64-bit word (`hi64 = bits[127:64]`):
- **Stall count (`bits [108:105]`, `hi[44:41]`):** 4-bit explicit fixed-latency cycle spacing (`0..15`) between consecutive issues of the same warp.
- **Inverted Yield flag (`bit 109`, `hi[45]`):** `1` = keep current warp (no-yield, emitted on hot-loop `FFMA`/`MOV` like `0x000fe2`/`0x000fe4`), `0` = yield to another warp (`0x000fc0` on `NOP` or `0x004fc8` on dependency-stalled instructions). Setting `yield=1` (`hi[45]=0`) inside an active arithmetic chain forces a scheduler switch penalty on every instruction even when all operands are ready.
- **Overloaded 3-bit control field (`bits [124:122]`, `hi[60:58]`, paired with `[109:105]` into the 8-bit `opex`):**
  - When `usched_info` is in the standard register-reuse range (`17..27`), bits `[124:122]` encode operand `.reuse` cache hints (`122=srcA`, `123=srcB`, `124=srcC`).
  - Outside that range (documented by HKUST(GZ)/Tsinghua 2026 SASS control-code dissection and observed >500K times in closed-source NVIDIA BLAS/DNN cubins, never emitted by public `nvcc`), bits `[124:122]` encode **`batch_t`**:
    - `1 = START`: elevates warp scheduling priority to high until `4 = END`.
    - `2 = START_TILE`: demotes older CTA warps to low priority until `4 = END`, letting younger CTAs overlap under Greedy-Then-Oldest (GTO) scheduling instead of leaving tail slots idle.
    - `5 = BARRIER_EXEMPT` (fuzzy barrier): allows independent instructions (address math, preloads, ALU) to issue *early* while a hardware barrier wait is still pending, hiding barrier arrival skew.

## Actionable Rule
1. **Audit `yield` bits in hand-tuned or patched SASS:** Keep `bit 109 = 1` (`no-yield`) on back-to-back arithmetic/MMA sequences with `stall = 1..2`; reserve `yield = 1` (`bit 109 = 0`) strictly for instructions immediately preceding long-latency memory/scoreboard waits so the scheduler switches away cleanly without stalling hot loops.
2. **Do NOT assume `nvcc` emits `BARRIER_EXEMPT` or `START_TILE`:** In standard CUDA C++/PTX, achieve similar overlap explicitly via multi-stage `cp.async`, warp-specialized producer/consumer roles, and hoisting independent arithmetic ahead of `__syncthreads()` (`BAR.SYNC`).
3. **Post-compile SASS patching (`batch_t` / `BARRIER_EXEMPT`):** Only apply `batch_t` binary injection as a pinned-arch (`sm_XX`) final-stage pass with full bit-exact parity + illegal-instruction testing, and NEVER overwrite bits `[124:122]` on instructions carrying `.reuse` (`usched_info in 17..27`).

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) binary-patch proof (`k_ffma_yield_test`, 65 `FFMA`s patched with `hi ^= 1 << 45`, `0x000fe4 -> 0x000fc4`):**
  - `yield=0` (`hi[45]=1`, original): `1.253 cyc/FFMA/SMSP` (`1w/SM`), `1.252` (`4w/SM`), **`1.109 cyc/FFMA/SMSP`** (`16w/SM`, 4w/SMSP).
  - `yield=1` (`hi[45]=0`, flipped): `4.189 cyc/FFMA/SMSP` (`1w/SM`, **`3.34x`** slower), `4.189` (`4w/SM`), **`4.009 cyc/FFMA/SMSP`** (`16w/SM`, **`3.61x`** slower).
- **Published binary-optimizer evidence (HKUST(GZ)/Tsinghua 2026):** Injecting `BARRIER_EXEMPT` + `START`/`START_TILE`/`END` achieved up to `+31.9%` on barrier/priority-bound microkernels and up to `+5.4%` E2E on production LLM inference.
- **Falsifier:** Verify with `nvdisasm -c -hex` that any patched instruction stays valid and measure pinned-clock `gpu__time_duration.sum` via `ncu`; if `stall_barrier` is `< 5%`, `BARRIER_EXEMPT` cannot deliver meaningful speedup.

## Pitfalls
- Flipping `bits [124:122]` without checking `usched_info` corrupts `.reuse` bank-conflict hints or emits an illegal-instruction trap (`CUDA_ERROR_ILLEGAL_INSTRUCTION`).
- Blindly lowering stall counts in fixed-latency pipes without scoreboard protection causes silent RAW data corruption because fixed-latency ALU pipes have no dynamic hardware interlocks.
