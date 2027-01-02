---
id: xe1-ftz-subnormal-ieee-div-slowpath-and-sfu-nr-offload
op: sfu-math
technique: xe1-subnormal-fma-ieee-div-slowpath-and-sfu-magic-nr-boundaries
bottleneck: compute-bound
hardware: Intel Arc / Xe1 (acm-g10 / DG2, IGC 26.44, 2000 MHz locked steady-state)
regime: FP32 division, sqrt/rsqrt, exp2, subnormal FMA handling, and SFU-to-FPU Magic-NR/Cody-Waite offload on Xe1 XVE pipes
verdict: CONDITIONAL
effect: Xe1 FP32 FMA has `0.0%` hardware subnormal slowdown (`1.002x`), `-cl-denorms-are-zero` flushes `1e-40` to `0` while giving `1.000x` (zero) speedup on IEEE `a / b`, whereas `native_divide` / `-cl-fast-relaxed-math` eliminate IGC's `0x64000000:ud` + `math.inv` 24-op slowpath for `2.483x` (`452.5 -> 1,123.4 Gdiv/s`) while preserving subnormal FMA; `sqrt`/`rsqrt` already match `native_*` (`1.000x`); unlike CUDA `sm_89`, 100% Magic-NR (`0.426-0.626x`), 50/50 splits (`0.604-0.933x`), and Cody-Waite FPU `exp2` (`0.380x`) all regress on Xe1 — only `75/25` SFU+Magic-2NR on `1/x` wins (`+6.9%`, `1,207.0 Gops/s`).
model-scope: any softmax, RMSNorm, attention, activation, or pointwise FP32 OpenCL/SYCL kernel on Intel Xe1
preconditions: kernel executes FP32 divisions (`a / b`), `sqrt`/`rsqrt`/`exp2`, considers `-cl-denorms-are-zero`, or considers porting CUDA Magic-NR / Cody-Waite FPU SFU offload patterns to Xe1
failure-modes: silent `2.48x` throughput loss from IEEE `a / b` slowpath (`0x64000000:ud`), silent subnormal flush to `0` with `0%` speedup under `-cl-denorms-are-zero`, and `7-62%` throughput regressions from blindly porting CUDA 50/50 Magic-NR or Cody-Waite FPU `exp2` to Xe1
---

## Hardware & Mathematical Mechanism

Warmed (`>= 100 ms`), interleaved `A/B/B/A` microbenchmarks (`N = 262,144`, `ILP = 4`, `DMESG_DELTA = 0`) and `ocloc disasm` on Intel Arc A750 (`acm-g10` / DG2, `xe` KMD `7.0`, IGC `26.44`, `2000 MHz`):

| Kernel / Operation (`262K x 4 x 256`) | Default / Baseline | Candidate Variant | Ratio (`base/cand`) | Exact IGC ISA / Numerical Note |
|---|---|---|---|---|
| `fma` normal vs `1e-40f` subnormal | `0.0489 ms` (`10.99T`) | `0.0487 ms` (`11.01T`) | **`1.002x` (`0%` penalty)** | Default & `-cl-fast-relaxed-math` both preserve `fma(1e-40,1,1e-40) = 2.000e-40` |
| `fma` subnormal vs `-cl-denorms-are-zero` | `0.0489 ms` | `0.0487 ms` (`0.000e+00`) | `1.002x` (`0%` gain) | DAZ silently flushes `1e-40 -> 0.0` with zero throughput gain |
| IEEE `a / b` vs `-cl-denorms-are-zero` | `0.5932 ms` (`452.5 G/s`) | `0.5930 ms` (`452.7 G/s`) | **`1.000x` (`0%` gain)** | DAZ does NOT strip IGC's IEEE div wrapper (unlike CUDA `div.rn.ftz` `1.89x`) |
| IEEE `a / b` vs `native_divide` / `-cl-fast-relaxed-math` | `0.5932 ms` (`244` insns) | `0.2390 ms` (`123` insns, `1,123.4 G/s`) | **`2.483x` WIN** | IEEE emits `cmp (ge) 0x64000000:ud` + `sel` + `mul` + `math.inv` (`~24` ops/div vs `2`) |
| `sqrt` / `rsqrt` vs `native_sqrt` / `native_rsqrt` | `0.2377 / 0.2378 ms` | `0.2377 / 0.2376 ms` (`1,129 G/s`) | **`1.000-1.001x`** | IGC `26.44` already lowers both to `124` identical insns |
| `1/x`: `native_recip` vs `Magic-2NR` (`0x7EF311C2u`) | `0.2377 ms` (`1,129.3 G/s`) | `0.3795 ms` (`707.4 G/s`) | **`0.626x` LOSE** | `max_rel_err = 6.57e-6` (`Magic-3NR` `5.96e-8`, even slower) |
| `1/x`: `native_recip` vs `50/50` / **`75/25` SFU+Magic-2NR** | `0.2377 ms` (`1,129.3 G/s`) | `0.2548 ms` / **`0.2224 ms` (`1,207.0 G/s`)** | `0.933x` / **`1.069x` WIN** | Only `75/25` split balances Xe1 SFU (`1.13T`) against FPU (`11.0T`) |
| `1/sqrt(x)`: `native_rsqrt` vs `Magic-2NR` / `50/50` / `75/25` | `0.2377 ms` (`1,129.3 G/s`) | `0.5574` / `0.3314` / `0.2452 ms` | **`0.426x` / `0.718x` / `0.970x` LOSE** | `Magic-2NR` (`0x5F375A86u`, `4.67e-6`) takes `8` FPU/int ops, exceeding Xe1 SFU cost |
| `exp2`: `native_exp2` vs Cody-Waite FPU / `50/50` | `0.2370 ms` (`1,132.7 G/s`) | `0.6240 ms` / `0.3924 ms` | **`0.380x` / `0.604x` LOSE** | Degree-4 FPU `exp2` (`5.58e-5`) runs `2.63x` slower than Xe1 `math.exp` |

1. **IGC `26.44` IEEE Division Slowpath Fingerprint (`0x64000000:ud`):** Standard `a / b` compiles to a 24-instruction exponent-prescaling wrapper (`cmp (ge) ... 0x64000000:ud`, `sel 1.0:f`, `cmp (eq) 0:w`, `mul`, `math.inv`, `mul`, `cmp (eq)`, `mul`, `sel 1.0:f`), running `2.483x` slower than `native_divide(a, b)` (`math.inv + mul`). Passing `-cl-denorms-are-zero` does not remove this wrapper (`1.000x`), while `-cl-fast-relaxed-math` collapses it to `math.inv + mul` without flushing `fma` subnormals.
2. **Why CUDA SFU-Offload Formulas Invert on Xe1:** On NVIDIA Ada (`sm_89`), `VQ_MUFU` (`1.3T`) trails `FFMA` (`18.7T`) by `14.4x` on separate issue queues, so `50/50 Magic-2NR` (`+46.7%`) and Cody-Waite FPU `exp2` win cleanly. On Intel Xe1 (`2000 MHz`), `math.inv`/`math.rsqt`/`math.exp` sustain `1.13 TOPS` versus `11.0 TFLOPS` FP32 `mad` (`9.7x` ratio) and share XVE issue ports, so `100%` Magic-NR (`0.426-0.626x`) and Cody-Waite FPU `exp2` (`0.380x`) both regress sharply; only a `75/25` SFU + Magic-2NR split on pure `1/x` yields a modest `+6.9%` gain.

## Actionable Rule

1. Replace hot-loop FP32 `/` with `native_divide(a, b)` (or `a * native_recip(b)`) — or compile non-sensitive TUs with `-cl-fast-relaxed-math` — whenever `0x64000000:ud` + `math.inv` appears in IGC disassembly (`2.48x` speedup).
2. Never pass `-cl-denorms-are-zero` expecting FMA or IEEE-division speedups on Xe1 (`1.000-1.002x` speedup while silently zeroing subnormals).
3. Do **not** blindly port CUDA `Magic-NR` (`100%` / `50/50`) or Cody-Waite FPU `exp2` polynomials to Xe1; keep native `math.inv` / `math.rsqt` / `math.exp` (or `75/25` SFU + Magic-2NR strictly for pure `1/x`-bound loops with `ILP >= 4`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <dir>` (flags `AUDIT_XE_IEEE_DIV_SLOWPATH` on `0x64000000:ud` + `math.inv`) and `gpu_diag.py xe-isa-verify --expect no_ieee_div_slowpath`.
- **Falsifier:** Re-test on Xe2 (`bmg-g21`/`g31`) or future IGC releases if the FPU-to-SFU ratio widens beyond `12x` or if IGC starts lowering `a / b` under `-cl-denorms-are-zero` without the `0x64000000:ud` wrapper.

## Pitfalls

- Running sub-10 ms OpenCL microbenchmarks with only 8 warmups on `xe` KMD (`min=600 -> max=2000 MHz`) reads `2.5x` slow on the first kernel (`448.5` vs `1,116.5 Gops/s`); always warm up `>= 50-100 ms` and interleave `A/B/B/A`.
- Assuming `-cl-fast-relaxed-math` enables DAZ on Xe1 (unlike CUDA `--use_fast_math`): IGC `26.44` still preserves `fma(1e-40, 1, 1e-40) = 2e-40` unless `-cl-denorms-are-zero` is explicitly passed.

## Related Recipes

- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [ftz-subnormal-div-sqrt-speedup-vs-underflow-trap](../epilogue-norm-math/ftz-subnormal-div-sqrt-speedup-vs-underflow-trap.md)
- [magic-rcp-and-rsqrt-fma-nr-sfu-offload](../epilogue-norm-math/magic-rcp-and-rsqrt-fma-nr-sfu-offload.md)
- [cody-waite-fma-exp2-offload-zero-f2i](../attention-kv/cody-waite-fma-exp2-offload-zero-f2i.md)
