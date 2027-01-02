# `sass-lsu-shfl-vs-lds-and-rf-parity-rules`

- **Op:** `cuda.kernel`
- **Bottleneck:** `mio-throttle`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Silicon SASS microbenchmarks establish that `__shfl` shares the SM-wide `0.5 inst/clk` LSU pipe with `LDS`, scalar `F2F`/`F2I`/`I2F` shares the 2-credit subcore `VQ_MUFU` queue with `MUFU` (`7.96 -> 16.65 clk` even when predicated off), and `ALU-Heavy` + `ALU-Lite` interleave to `1.0 cyc/inst`.

## Mechanism & Math
Hardware instruction-stream isolation establishes four microarchitectural constraints often misattributed in kernel tuning:
1. **`__shfl_*_sync` is an LSU/L1TEX data-path instruction:** `SHFL` and `LDS` share a single SM-wide `~0.5 warp-inst/clock` backend (`0.125/subcore`) and generate identical `mio_throttle` backpressure when mixed, while producing zero L1TEX tag requests (`lg_throttle == 0`). Replacing a single `LDS` with multi-step `SHFL` chains inside an already `LDS`-heavy inner loop worsens `mio_throttle`.
2. **`VQ_MUFU` / XU queue collisions & predicated-off cost:** Scalar 32-bit `F2F`, `F2I`, and `I2F` share the subcore-local 2-credit `VQ_MUFU` admission queue (`~8 clk/inst`) with `MUFU.RCP/EX2/TANH`, doubling latency (`7.96 -> 16.65 clk/inst`)—and **predicated-off `@!P` instructions still reserve admission credits and RF collector slots**. Packed `P`-suffixed conversions (`F2FP`, `I2FP`, `F2IP`, e.g., `__float22half2_rn`) execute on `ALU-Heavy` (`2-4 clk`, `0` XU credits). 64-bit conversions (`F2I.S64.F32`, `FP64`) contend on a separate **SM-wide** 18-19 clk unit across subcores.
3. **ALU-Heavy vs ALU-Lite, `sm_89` pipe arbitration, & RF parity banks:** `ALU-Heavy` (`IADD3`, `LOP3`, `PRMT`, `SHF`, `F2FP`, `I2FP`, `HMNMX2`) runs at `2.0 cyc/warp/SMSP`, whereas `ALU-Lite` (`MOV`, `SEL`, `FSEL`, `IADD`, `ISETP`) runs at `1.0 cyc` and fills the alternating slot (`IADD3 + MOV = 1.0 cyc/inst` vs `IADD3 + LOP3 = 2.0 cyc/inst`). On consumer Ada (`sm_89`), mixing `FFMA + IADD3 (1:1)` saturates **both** halves at `0.999 inst/clk/SMSP` (`1.001 cyc/inst`), whereas `FFMA + IMAD` arbitrates to `0.651–0.688 inst/clk/SMSP`, `HFMA2` (`2.032 cyc/inst`) shares the half-rate FMA/IMAD pipe with `IMAD` (`HFMA2 + IMAD = 0.44–0.50 inst/clk`, NOT `0.75`), and `FP64 DFMA` contends on a 1:64 SM-shared pipe (`~22 cyc/inst/SM`, `87.8 cyc/inst/SMSP` across 4 SMSPs). Three-source ops (`FFMA`, `IADD3`, `LOP3`) with same-parity (`3E`) GPR sources take `3.0 cyc` operand collection vs `2.0` (`2E+1O`) or `1.0` (`.reuse`). Crossing `INT <-> FP32` domains adds `+1` RAW stall cycle (`4 -> 5`).

## Actionable Rule
1. In `MIO_THROTTLED` kernels with heavy `LDS`/`LDSM`, minimize intra-warp `SHFL` cascades (use `m16n8k16` TC ops or register-only SWAR instead of shuffle trees inside K-loops).
2. Pack float<->half conversions into `half2` (`__float22half2_rn` -> `F2FP`) and keep scalar `F2I`/`I2F` out of `MUFU`-heavy epilogues (use `0x4B400000` bias or `I2FP`/`F2IP`).
3. Avoid `int64` (`F2I.S64`/`I2F.S64`) inside GPU kernels unless 64-bit range is strictly required, and avoid assuming `@!P`-predicated heavy instructions are free.

## Verification & Falsifier
- **Empirical probe:** `(int)__expf(x)` emits `MUFU.EX2` + `F2I.TRUNC.NTZ` (`VQ_MUFU`), while `__float22half2_rn` emits `F2FP.F16.F32.PACK_AB` (`ALU-Heavy`).
- **Silicon SASS microbenchmarks (`sm_89 @ 2535 MHz`):** `SHFL`/`LDS` both cap at `0.500 inst/clk/SM`; `F2I`/`I2F`/`F2F` vs `MUFU` collides `7.961 -> 16.648 clk/inst` (`16.523` even under `@P6`); `IADD3+MOV` runs `1.00 clk/inst` vs `IADD3+LOP3` `2.00 clk/inst`; `FFMA+IADD3 (1:1)` saturates `0.999 inst/clk/SMSP` (`1.001 cyc`), `FFMA+IMAD` hits `0.651–0.688 inst/clk`, `HFMA2+IMAD` caps at `0.436–0.496 inst/clk` (`2.02–2.29 cyc`), and `FP64 DFMA` measures `87.85 cyc/inst/SMSP` (`~22 cyc/SM`).
- **Falsifier:** If `smsp__inst_executed_pipe_xu` and `mio_throttle` are `< 5%`, `VQ_MUFU` conversion collisions are not the active bottleneck.

## Pitfalls
- Checking only `lg_throttle` misses `SHFL`/`LDS` saturation, which shows up in `mio_throttle` and `pipe_lsu`, not `lg_throttle`.
