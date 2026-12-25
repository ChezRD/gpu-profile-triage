# `ftz-subnormal-div-sqrt-speedup-vs-underflow-trap`

- **Op:** `sfu-math`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** On `sm_89`, `FFMA` suffers **0% hardware subnormal slowdown** (`0.244` vs `0.297 ms`, debunking the x86 denormal myth), whereas `.ftz` cuts `div.rn.f32` `1.89x` (`208 -> 176` insns), `div.approx.ftz` (`__fdividef`) **`71.65x`** (`40` insns), and `sqrt.approx.ftz` `1.59x` (`120 -> 40` insns) — prefer targeted `.ftz` intrinsics over blanket `-ftz=true` to avoid `< 2^-126` underflow `NaN`/`Inf` traps.

## Mechanism & Math
Developers porting CPU performance instincts often pass global `-ftz=true` (or `--use_fast_math`) thinking FP32 subnormals stall GPU FMA pipelines. Silicon measurements on Ada (`sm_89`) prove the exact opposite split:
1. **No Hardware FMA/ADD/MUL Subnormal Penalty:** Modern NVIDIA FP32 pipes (`sm_75..sm_120a`) handle subnormal inputs (`|x| < 2^-126 ~ 1.175e-38`) in hardware at full throughput (`FFMA` normal `0.297 ms` vs `FFMA` subnormal `0.244 ms` vs `FFMA.FTZ` subnormal `0.255 ms`). Global `-ftz=true` buys **0% speedup** on pure `FFMA`/`FADD`/`FMUL` loops.
2. **Where `.ftz` Delivers Massive Real Speedups (`div` / `sqrt` / `rcp` / `rsqrt` / `exp2`):**
   - IEEE `div.rn.f32` (default `-prec-div=true -ftz=false`) emits a full denormal-safe Newton-Raphson wrapper with exponent pre-scaling, overflow/subnormal branches, and slowpath calls (`208` SASS insns in 4-op loop, `1.066 ms`).
   - Adding `.ftz` (`div.rn.ftz.f32`) strips the subnormal rescaling branches (`176` insns, `0.565 ms`, **`1.89x` faster** at 0 ULP IEEE rounding for normals).
   - Switching to `div.approx.ftz.f32` (`__fdividef(a, b)`) collapses the entire wrapper into `MUFU.RCP + FMUL` (`40` insns, `0.015 ms`, **`71.65x` faster**!).
   - Likewise, `sqrt.rn.f32` (`120` insns, `0.085 ms`) drops to `40` insns (`0.054 ms`, **`1.59x` faster**) with `sqrt.approx.ftz.f32`.
3. **The Global `-ftz=true` Underflow / `NaN` Trap:**
   - Blanket `-ftz=true` / `--use_fast_math` attaches `.FTZ` to EVERY `FFMA`/`FMUL`/`FADD`/`FSETP` in the TU. Any intermediate product `< 1.175e-38` (e.g., `(1e-20f * 1e-20f) * 1e40f`, tiny variance `sum((x - mu)^2)` before `+ eps`, FP8/NVFP4/E4M3 low-exponent rescaling, or gradient accumulation under small loss scales) silently flushes to exact `0.0f`, turning `1 / sqrt(var)` into `Inf`/`NaN` or zeroing real gradients.

## Actionable Rule
1. **Never pass global `-ftz=true` or `--use_fast_math` for FMA throughput or on numerically sensitive norms/training/low-bit scaling kernels.**
2. **Use explicit per-op `.ftz` intrinsics strictly on hot divisions & transcendentals:** replace `/` with `__fdividef(a, b)` (`div.approx.ftz.f32`, `BAN-02`), `exp2f` with `ex2.approx.ftz.f32`, `rsqrtf` with `__frsqrt_rn` / `rsqrt.approx.ftz.f32`, `sqrtf` with `__fsqrt_rn` or `sqrt.approx.ftz.f32`, and `SiLU`/`sigmoid` with `tanh.approx.f32`.
3. **When IEEE 0.5-ULP division is genuinely required on normal-range inputs (`|b| in [2^-120, 2^120]`):** use `div.rn.ftz.f32` (or compile only that TU with `-ftz=true`) for **`1.89x`** over `div.rn.f32` without sacrificing normal-range rounding accuracy.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `136 CTAs x 256t`) silicon proof (`tmp_ftz_coissue_probe.cu`):**
  - `FFMA` normal: `0.2969 ms` | `FFMA` subnormal (`1e-40f`): `0.2442 ms` | `FFMA.FTZ` subnormal: `0.2554 ms` (`0%` subnormal penalty).
  - `div.rn.f32` (`208` SASS insns): `1.0659 ms` -> `div.rn.ftz.f32` (`176` insns): `0.5645 ms` (**`1.89x`**) -> `div.approx.ftz.f32` (`40` insns): `0.0149 ms` (**`71.65x`**).
  - `sqrt.rn.f32` (`120` insns): `0.0853 ms` -> `sqrt.approx.ftz.f32` (`40` insns): `0.0537 ms` (**`1.59x`**).
- **Falsifier:** Inspect `cuobjdump -sass` for `CALL.REL.NOINC` / `div_rn_noftz` or `>15` instructions per division; if absent, `-ftz=true` will yield `~0%` speedup while adding silent underflow risk.

## Pitfalls
- Assuming `--use_fast_math` only changes `div`/`exp`: it globally enables `-ftz=true`, `-prec-div=false`, `-prec-sqrt=false`, and `-fmad=true`, silently flushing subnormals inside `LayerNorm`/`RMSNorm` variance and `FP32` residual accumulators.
- Guarding `x == 0.0f` under `-ftz=true`: `FSETP.EQ.FTZ` treats subnormal `1e-40f` as equal to `0.0f`, which can break nonzero-denominator guards when mixing FTZ and non-FTZ translation units.
