---
id: xe1-rope-native-trig-1e6-overflow-cw-2pi-fmax-nan-and-welford
op: rope
technique: fp32-3limb-cody-waite-2pi-native-trig-fmax-nan-and-sg-welford
bottleneck: accuracy-parity
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, Xe1, IGC 26.44, no native FP64)
regime: long-context RoPE (`pos >= 16K..1M` rad), softmax/layernorm `fmax` vs ternary `NaN` propagation, and shifted-mean variance reductions (`N(1000, 0.01)`)
verdict: WIN
effect: Raw `native_sin(1e6f)` collapses to `0.350` error (100% garbage) and diverges `0.350` from IGC constant-folded literal `native_sin(1000000.0f)`, whereas FP32 3-limb Cody-Waite `2*pi` reduction + `native_sin/cos` achieves `3.48e-8` error (`10^7x` better, zero FP64) at `0.1417 ms` (`2.873x` faster than IEEE `sin/cos` `0.4070 ms`); parallel subgroup Welford achieves `0.05%` shifted-variance error at `0.0549 ms` (`1.335x` faster than 2-pass `0.0733 ms`, avoiding naive `E[x^2]-E[x]^2` `-0.0654` negative-variance `NaN`).
model-scope: any long-context RoPE, attention softmax/reduction, or LayerNorm/RMSNorm kernel on Alchemist/Battlemage Xe GPUs
preconditions: RoPE angles exceed `~1e4` radians (long contexts / low-frequency theta bands) or kernels compute shifted variance or `NaN`-sensitive `max` in FP32 without native FP64
failure-modes: catastrophic RoPE phase corruption (`0.35` abs error at `1e6` rad) hidden by IGC compile-time constant folding on literal test angles; `3.25x` latency blowup from full IEEE `sin/cos` (`721` insns); asymmetric `qNaN` leakage from ternary `a > b ? a:b`; negative variance -> `sqrt(NaN)` from single-pass `E[x^2] - E[x]^2`
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, IGC `26.44`, `SIMD32`/`SIMD16`, `DMESG_DELTA=0`)** against `FP64` reference:

| Angle `a` (rad) | Runtime `native_sin(a)` Err | Compile-Fold Literal vs RT Diff | IEEE `sin(a)` Err (`721` insns, `0.4070 ms`) | 3-Limb FP32 Cody-Waite + `native_sin` Err (`101` insns, `0.1417 ms`) |
|---|---|---|---|---|
| `0.5` | `1.89e-8` | `0.00e+0` | `1.09e-8` | `1.89e-8` |
| `100.0` | `7.53e-8` | `~0` | `1.57e-8` | `7.53e-8` |
| `10,000.0` | `4.70e-7` | `~0` | `6.86e-9` | `1.12e-7` |
| `100,000.0` | `3.87e-6` | `~0` | `4.28e-10` | `6.00e-8` |
| **`1,000,000.0`** | **`3.50e-01` (GARBAGE)** | **`3.50e-01` (FOLD DIVERGENCE)** | `5.04e-9` | **`3.48e-08` (`10^7x` better, `2.873x` faster than IEEE)** |

1. **DG2 `math.sin`/`math.cos` Large-Angle Collapse & Compile-Fold Trap:** Hardware `math.sin` / `math.cos` (`native_sin`/`native_cos`, `89` insns, `0.1253 ms`) uses a limited-precision range reducer that overflows by `1e6` radians (`err = 0.350`). Worse, when a unit test evaluates `native_sin(1000000.0f)` as a compile-time constant, IGC folds it on the host to exact `-0.3499935`, producing a **`0.350` silent divergence** between literal tests and live runtime inputs.
2. **Zero-FP64 3-Limb FP32 Cody-Waite `2*pi` Reduction:** Alchemist DG2 has no native FP64 hardware, so Payne-Hanek/FP64 reduction is unavailable or emulated. Splitting `2*pi` into 3 exact FP32 limbs (`p1 = 6.28125f`, `p2 = 0.0019353032112121582f`, `p3 = 3.9683742e-9f`) with `k = rint(x * 0.15915494309189533577f)` and three `fma(-k, p_i, r)` calls reduces `x` into `[-pi, pi]` before `native_sin(r)` / `native_cos(r)`. It emits only `101` insns (`0.1417 ms` vs `0.1253 ms` raw native = `+13%`, **`2.873x` faster than IEEE `sin/cos` `0.4070 ms`**) and keeps error at `3.48e-8` at `1e6` rad.
3. **`fmax`/`max` vs Ternary `NaN` Semantics (`default` == `-cl-fast-relaxed-math`):** On DG2 IGC `26.44`, both `fmax(a, b)` and `max(a, b)` return `1.0f` (`0x3f800000`) regardless of argument order (`(qNaN, 1.0f)` or `(1.0f, qNaN)`) under both default flags and `-cl-fast-relaxed-math`. By contrast, ternary comparisons are asymmetric: `one > qnan ? one : qnan` evaluates false and returns **`qNaN` (`0x7fc00000`)**, whereas `qnan > one ? qnan : one` returns `1.0f`.
4. **Shifted Variance (`N(1000, 0.01)`, `4096 x 1024`, `SIMD16`):** Single-pass naive `E[x^2] - E[x]^2` (`0.0465 ms`) suffers catastrophic cancellation and outputs **`-0.0654` (`64,921%` error -> `sqrt(NaN)`)**. Two-pass centered variance gets `0.00%` error in `0.0733 ms`. **Parallel subgroup Welford** (merging `(count, mean, M2)` tuples via `intel_sub_group_shuffle_xor`) achieves **`0.05%` relative error in `0.0549 ms` (`1.335x` faster than 2-pass)** with a single global memory pass.

## Actionable Rule

1. Never call raw `native_sin(theta)` / `native_cos(theta)` on unreduced RoPE angles (`pos * inv_freq`); wrap with 3-limb FP32 Cody-Waite `2*pi` reduction (`k = rint(x * 0.159154943f); r = fma(-k, 6.28125f, x); r = fma(-k, 0.0019353032f, r); r = fma(-k, 3.9683742e-9f, r);`) before `native_sin(r)` / `native_cos(r)`.
2. Use `fmax(a, b)` (never ternary `a > b ? a : b`) for softmax running-max and `NaN`-resilient reductions; if `NaN` propagation is desired, check `isnan()` explicitly.
3. Replace single-pass `E[x^2] - E[x]^2` and slow 2-pass LayerNorm variance with **parallel subgroup Welford** (`(count, mean, M2)` merged over `intel_sub_group_shuffle_xor`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>`: `ROPE_UNREDUCED_NATIVE_TRIG` (`AUDIT_XE_ROPE_NATIVE_TRIG`) must report `0` unreduced RoPE `native_sin`/`native_cos` sites.
- Test RoPE accuracy with **runtime buffer inputs** (never compile-time literals!) at `a in {0.5, 1e2, 1e4, 1e5, 1e6}` against FP64 CPU reference: max abs error must stay `<= 1e-6` across all ranges.
- Test LayerNorm variance on shifted synthetic data `N(1000.0, 0.01)`: relative variance error must stay `<= 0.1%` with `0` `NaN`s.
- **Falsifier:** If angles are proven strictly bounded to `[-2*pi, 2*pi]` (e.g., pre-reduced LUT or phase-wrapped oscillator), raw `native_sin`/`native_cos` has `<= 1.89e-8` error and needs no Cody-Waite pre-step.

## Pitfalls

- Validating `native_sin` with hardcoded literal angles (`native_sin(1e6f)`) silently tests IGC's host constant folder instead of DG2 `math.sin` hardware, hiding `0.350` runtime corruption.
- Using `sin(x)` / `cos(x)` without Cody-Waite silently pulls in IGC's `721`-instruction IEEE wrapper (`3.25x` slower and massive register pressure).

## Related Recipes

- [xe1-ftz-subnormal-ieee-div-slowpath-and-sfu-nr-offload](xe1-ftz-subnormal-ieee-div-slowpath-and-sfu-nr-offload.md)
- [xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack](xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack.md)
- [fp64-horner-rope-and-cody-waite-2pi-zero-spill](../numerics-and-quant/fp64-horner-rope-and-cody-waite-2pi-zero-spill.md)
- [sm89-sfu-compile-fold-divergence-and-welford-vs-naive-variance](../numerics-and-quant/sm89-sfu-compile-fold-divergence-and-welford-vs-naive-variance.md)
