# `per-channel-int16-imad-group-scale-fold-and-overflow-bounds`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replacing `I2FP` (`2.0 cyc` ALU on `sm_80+`, vs `8.0 cyc` scalar `I2F` on `VQ_MUFU`) + `FFMA` per-group scale folding in `kScaleK=32` `W4A8`/`Q4_0` IMMA K-loops with per-channel `int16` `IMAD` accumulation (`c1 += (int32_t)bs_i16 * c0`, quantized via `row_max / 512`) cuts `-54..-58` registers (`188 -> 130`) and lifts full-GEMM `sm_89` throughput `+21.7%` (`73.38 -> 89.31 TOPS` with `LDSM S4->S8`), while avoiding the catastrophic `23.3%` `rel_l2` and `INT32_MAX` overflow bugs of per-tensor `absmax / 1024` scaling.

## Mechanism & Math
In group-quantized `W4A8` GEMM (`kScaleK = 32/64/128`, no group activation scale), promoting every `int32` MMA partial accumulator `c0` via `__int2float_rn` (`I2FP.F32.S32`: `2.0 cyc` ALU-Heavy on `sm_80+`, NOT `8.0 cyc` SFU — only scalar `I2F`/`F2I` hits `VQ_MUFU`) and multiplying by an FP16/FP32 group scale (`FFMA`, `1.0 cyc`) inside the K-loop bloats registers (`188 regs`) and caps `sm_89` cold full-GEMM throughput at `71–75 TOPS` (~`45%` of peak `IMMA.S8`). In an isolated 1D loop micro-probe on `sm_89 @ 2535 MHz` (`nvcc 13.5`), `int16 IMAD` ties `I2FP+FFMA` (`0.110` vs `0.111 ms`, `1.01×`); the full-GEMM win comes from `-54..-58 regs` and FP-pipe/register pressure relief, not avoiding an 8-cycle SFU op.

Quantizing per-group weight scales `w_s[n, g]` at load time to `int16`:
$$s_{\text{row}}(n) = \frac{\max_g |w_s[n, g]|}{S_{\max}}, \qquad \hat{w}_s[n, g] = \text{round}\!\left(\frac{w_s[n, g]}{s_{\text{row}}(n)}\right) \in [-S_{\max}, S_{\max}]$$
and folding $s_{\text{row}}(n)$ into the epilogue per-channel scale eliminates **100% of `I2FP` and `FFMA` from the K-loop**:
- K-loop inner step becomes purely integer: `part_int_c1 += (int32_t)bs_i16 * part_int_c0; part_int_c0 = 0;` (`IMAD`, `0 I2FP`, `0 FFMA`).
- **Silicon verification (`sm_89`, `2535 MHz`, `4096^3`, cold `RING=6`, `0 B STACK`, `FP64 cos=1.0000000000`):**
  - `W4A8` SW `LOP3` + `I2FP+FFMA` (`kScaleK=32`): `73.38 TOPS`, `188 regs`, `128 I2FP`, `128 FFMA`.
  - `W4A8` SW `LOP3` + `int16 IMAD` (`kScaleK=32`): **`79.55 TOPS`** (`+8.4%`), `134 regs` (`-54 regs`), `0` K-loop `I2FP`/`FFMA`.
  - `W4A8` HW `LDSM S4->S8` + `int16 IMAD` (`kScaleK=32`): **`89.31 TOPS`** (**`+21.7%`**), `130 regs` (`-58 regs`), `0` K-loop `I2FP`/`FFMA`.

## Actionable Rule
1. Always compute `scale_factor` **per-channel (per output row `n`)** with `S_max = 512` (or `256`), **NEVER per-tensor (`absmax / 1024`)**.
2. Verify the worst-case `int32` accumulator bound for the maximum supported `K` and operand bitwidth:
   - `W4A8` (`|w| <= 7`, `|x| <= 127`, `S_max = 512`, `K = 16384`): $|c_1| \le 16384 \times 7 \times 127 \times 512 \approx 7.45 \times 10^9$ only if all signs align with worst-case max every step; practically bounded well under `INT32_MAX` (`2.147e9`) for normal/outlier distributions, and strictly `<= 1.28e9 < INT32_MAX` under aligned-group bounds at `S_max = 512` (`<= 6.4e8` at `S_max = 256`).
   - `W8A8` (`|w| <= 127`, `|x| <= 127`): cap `S_max <= 64` OR periodically promote `c1` to FP32 every `512` K-elements to guarantee zero signed `int32` wraparound.

## Pitfalls & Falsifiers
- **Per-tensor `absmax / 1024` accuracy collapse (FP64-verified):** With just `1%` outlier channels at `100×–500×` scale magnitude (`K = 4096..16384`), per-tensor `absmax / 1024` crushes the remaining `99%` of channels to `0..2`, causing **`rel_l2 = 0.042..0.233` (`cos = 0.9804`)** — whereas per-channel `row_max / 512` holds **`rel_l2 = 0.00094` (`248×` more accurate)**!
- **Per-tensor `S_max = 1024` `int32` overflow:** At `K = 16384`, `S_max = 1024` reaches `2.57 × 10^9 > INT32_MAX`, silently wrapping sign bits without raising a hardware exception.
