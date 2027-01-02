---
id: imad-wide-hi-vs-ffma-int-pipe-tradeoff
op: elementwise.epilogue
technique: sass-imad-cycle-budget-tradeoff
bottleneck: compute-bound
hardware: NVIDIA GPU (sm_75-sm_120, dual-issue FP32 + half-rate INT32/IMAD.WIDE)
regime: in-register 1D scaling, residual mixing, norm/epilogue arithmetic when converting FP32 kernels to Pure-INT
verdict: ANTI
effect: Blindly replacing in-register 1D FP32 FFMA scaling with int64 Q31 (IMAD.WIDE) or __mulhi (IMAD.HI) trades 1.0 cyc/warp native FP32 issue for 4.0 cyc/warp half-rate INT multiply (+reg-pair pressure), regressing kernel latency by +6.7% to +142%; adding BAR.SYNC to hoist <=4 MUFU ops similarly regresses +11%.
model-scope: any quantized CUDA kernel (Dense, MoE, Hybrid SSM/GDN/GDP)
preconditions: global/SMEM intermediates are already Pure-INT (0 mutable float*/half* buffers) and matrix inner loops already run on IMMA/dp4a/BMMA; candidate rewrite targets in-register 1D scalar scaling or division/transcendentals
failure-modes: equating fewer FP% instructions in SASS with faster execution causes catastrophic compute regressions when IMAD.WIDE/IMAD.HI (4.0 cyc/warp) replaces FFMA (1.0 cyc/warp on sm_86/sm_89/sm_120) or when an extra __syncthreads() (BAR.SYNC) costs more than the MUFU calls it eliminates
---

## Hardware & Mathematical Mechanism
On Ampere/Ada/Blackwell consumer SMs (`sm_86`/`sm_89`/`sm_120`), each SM sub-partition (SMSP) provides 16 dedicated FP32 lanes plus 16 dual-issue FP32/INT32 lanes, yielding **32 FP32 `FFMA` ops/cycle/SMSP (`1.0 cyc/warp`)** vs only **16 INT32 ALU ops/cycle/SMSP (`2.0 cyc/warp` for `IADD3`/`LOP3`/`SHF`/`PRMT`/32-bit `IMAD`)**, while 64-bit / high-half integer multiplies (`IMAD.WIDE`, `IMAD.HI` from `int64_t` Q31 or `__mulhi`) run at **half INT32 rate (`8 ops/cycle/SMSP` = `4.0 cyc/warp`)** and double register pressure via 64-bit register pairs.

Therefore, an in-register `FP32 -> Pure-INT` scalar rewrite is a net compute win **only** when the weighted SASS pipe-cycle delta is negative:
$$\Delta C = 1.0 \cdot \Delta N_{\text{FFMA}} + 2.0 \cdot \Delta N_{\text{INT32/IMAD}} + 4.0 \cdot \Delta N_{\text{IMAD.WIDE/HI}} + 2.0 \cdot \Delta N_{\text{I2F/F2I}} + 8.0 \cdot \Delta N_{\text{MUFU}} < 0$$
- **Win examples:** folding `u_raw += e_raw` in `int32` (`IADD3`, `2.0 cyc`) *before* `I2FP` eliminates both `I2FP` (`2.0 cyc`) and `FADD` (`1.0 cyc`) -> $\Delta C = +2 - 3 = -1$ cyc/elem plus `-1` register; replacing integer `/ 3` (`IMAD.HI`, `4.0 cyc`) with `(x * 171) >> 9` (`IMAD` + `SHF`, no `IMAD.HI`) removes high-half multiply stalls.
- **Anti-pattern examples:** replacing 1D 3-stream register mixing (`FFMA`, `1.0 cyc`) with `int64` Q31 (`IMAD.WIDE`, `4.0 cyc`) regresses `+142%` (`2.59 -> 6.27 us`); replacing with `__mulhi` (`IMAD.HI`, `4.0 cyc`) regresses `+6.7%` (`4.35 -> 4.64 us`); inserting an extra `__syncthreads()` (`BAR.SYNC`) to hoist `<= 4` `MUFU` ops regresses `+11.0%` (`7.01 -> 7.78 us`).

## Actionable Rule
1. **Separate memory/matrix Pure-INT (mandatory) from scalar register arithmetic (cycle-budgeted):** enforce `0` mutable `float*`/`half*` global/SMEM buffers and move all matrix/dot products onto `IMMA`/`dp4a`/`BMMA` (using Ozaki-2/3 for FP32 precision).
2. **Before converting any 1D in-register `FFMA` loop to fixed-point INT, count SASS cycles (`gpu_diag.py audit --binary`):**
   - Accept `int32` rewrites (`IADD3`, `LOP3`, `SHF`, `PRMT`, 32-bit `IMAD` magic-multiply like `(x * 171) >> 9`) when $\Delta C < 0$ (e.g. removing `I2FP`/`F2IP` conversions or `/ 3` `IMAD.HI` divides) or when register count drops across an occupancy boundary.
   - Reject `int64` Q31 (`IMAD.WIDE`) and `__mulhi` (`IMAD.HI`) replacements of native `FFMA` whenever they raise `imad_wide_hi_cycles` (`4.0 cyc/warp`) above the saved `FFMA` (`1.0 cyc/warp`) + `I2FP`/`F2IP` (`2.0 cyc/warp`) budget.
   - Never insert an extra `BAR.SYNC` solely to save `<= 4` `MUFU` instructions.

## Verification & Falsifier
- Run `gpu_diag.py audit --binary <exe>` before and after the edit and compare per-kernel `sass_pipe_audit` (`ffma_ops`, `int32_ops`, `imad_wide_hi_ops`, `conv_ops`, `mufu_ops`, `bar_ops`, `est_pipe_cycles`).
- Confirm net latency improvement with pinned-clock A/B benchmarks (`gpu_diag.py diff`); revert immediately if `est_pipe_cycles` or measured kernel `us` increases even if `FP%` dropped.

## Pitfalls
- Optimizing for a lower static `FP%` metric in `cuobjdump -sass` is a proxy trap: cutting `FP%` from `60% -> 18%` via `IMAD.WIDE` looks "cleaner" while running `2.4×` slower on silicon.
- Constant integer division by non-powers-of-two (e.g. `/ 3`, `/ 6`, `/ 24`) silently lowers to `IMAD.HI` (`4.0 cyc/warp`); for bounded indices (`x < 2048`), replace `/ 3` with `(x * 171) >> 9` (`0` `IMAD.HI`).
