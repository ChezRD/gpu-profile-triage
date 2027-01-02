# `MUFU.TANH` SiLU Win vs `F16x2` SFU Split, `LG2` FMA Offload Anti-Trap, and `MUFU.SIN/COS` Turn Convention

- **ID:** `mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti`
- **Verdict:** `CONDITIONAL`
- **Backend:** `cuda`
- **Operator:** `sfu-math`
- **Bottleneck:** `epilogue-fusion`
- **Source:** `core`
## Summary
- **Hook:** Not every SFU rewrite wins on `sm_89`: replacing `EX2+RCP` SiLU/sigmoid with `tanh.approx.f32` (`1 MUFU.TANH`) wins **`+86.8%`**, whereas PTX `ex2.approx.f16x2` / `tanh.approx.f16x2` silently split into **2 scalar `MUFU.*.F16`** (`+0.9..1.8%`, NOT `2x`), and pure-FMA `log2` (`0 I2F`) **regresses `-47.0%`** due to `INT32` pipe sharing.
- **When to use:** Always lower SiLU (`0.5*x*(1 + tanh.approx.f32(0.5*x))`) and sigmoid (`0.5 + 0.5*tanh.approx.f32(0.5*x)`) to single `MUFU.TANH`; keep `log2` on `MUFU.LG2`; audit `F2I`/`I2F` so conversions never collide with `MUFU` on `$VQ_MUFU`.
- **When NOT to use:** Do NOT convert FP32 streams to FP16x2 solely hoping for `2x` SFU throughput (`ex2.approx.f16x2` / `tanh.approx.f16x2` do not double SFU rate on `sm_89`); do NOT offload `MUFU.LG2` to bit-extract + Horner FMA unless `$VQ_MUFU` is completely choked by higher-priority ops.

## Mechanism & Silicon Findings (`sm_89`, RTX 4060 Ti @ 2535 MHz, `nvcc 13.4`, `cuobjdump -sass`)
1. **SiLU / Sigmoid via `MUFU.TANH` (`WIN`):**
   - `EX2 + RCP` (`2 MUFU`): `615.36 Gops/s` (`0.218 ms`).
   - `tanh.approx.f32` (`1 MUFU.TANH` + `FMUL` + `FFMA`): **`1149.75 Gops/s` (`+86.8%`, `0.117 ms`)**, `max_err = 9.17e-6` vs FP64.
2. **PTX `F16x2` SFU Expansion Trap (`ANTI`):**
   - `ex2.approx.f16x2`: `ptxas` emits **2× `MUFU.EX2.F16`** -> `1159.93` vs `1149.75 Gops/s` (`+0.9%`).
   - `tanh.approx.f16x2`: `ptxas` emits **2× `MUFU.TANH.F16`** -> `1170.29` vs `1149.75 Gops/s` (`+1.8%`).
   - `F16x2` still halves register/ALU cost for `HFMA2`/`HADD2`, but gives **zero SFU doubling** on `sm_89`.
3. **Software `log2` Offload Trap (`ANTI`):**
   - Even with `I2F`-free exponent extraction (`__uint_as_float((u >> 23) | 0x4B000000u) - 8388735.0f`) + centered Horner-4 FMA (`max_abs_err = 2.07e-3`), `100% Magic-H4` runs at `652.10 Gops/s` (`-47.0%`) and `50/50 MUFU.LG2 + Magic-H4` at `981.81 Gops/s` (`-20.2%`) vs `1230.72 Gops/s` for `100% MUFU.LG2` (`1.99e-7` err), because 4 `INT32` ops (`IADD3`/`SHF`/`LOP3`) contend with `FFMA` on `fp_int_shared = 0.5`.
4. **`MUFU.SIN`/`COS` Turn Convention & `F2I` Queue Contention:**
   - Hardware `MUFU.SIN`/`COS` take arguments in **turns ($2\pi$ cycles)**, not radians; `sin.approx.ftz.f32` emits `FMUL.RZ R, R, 0.15915494` (`1/(2pi)`) before `MUFU.SIN`.
   - `int -> float` lowers to `I2FP.F32.S32` on `int_pipe` (`0 VQ_MUFU`), but scalar `(int)f` still emits `F2I.TRUNC.NTZ` on `mio_pipe` (`$VQ_MUFU`), stalling concurrent `MUFU` ops — replace with `F2IP` (`cvt.pack.sat.s8`) or magic-bias `FADD 12582912.0f`.
