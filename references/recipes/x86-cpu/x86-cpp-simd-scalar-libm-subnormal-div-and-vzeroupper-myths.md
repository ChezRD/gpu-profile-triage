---
id: x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths
op: epilogue.math
technique: x86-cpp-vector-exp-poly-ftz-daz-subnormal-div-and-zen-vzeroupper-verification
bottleneck: compute-bound
hardware: AMD Zen 1 / Zen+ (znver1) and AMD Zen 4 (znver4) with GCC (13/16) and Clang (18/23)
regime: C/C++ SIMD softmax, SiLU/SwiGLU, RMSNorm, and decaying SSM/GDN state loops compiled with `-O3 -march=znver*`
verdict: ANTI
effect: Calling scalar `std::exp`/`expf` inside a hot C++ loop emits `call expf@plt` and collapses throughput by **`18.8x-19.1x` on Zen 4** (`2.811 vs 0.147 ns/el`) and **`5.4x-5.7x` on Zen+** (`2.676 vs 0.469 ns/el`); subnormal (`1e-40f`) inputs stall `vdivps` by **`2.78x` on Zen 4** (`1.927 vs 0.694 ns/vdiv`) and **`1.50x` on Zen+** (`2.851 vs 1.899 ns/vdiv`), completely eliminated by `MXCSR` `FTZ+DAZ`. Conversely, silicon measurements **debunk two Intel-specific myths on AMD Zen**: subnormal `vfmadd231ps` has **`1.00x` zero penalty** on both Zen+ and Zen 4, and missing `vzeroupper` before legacy SSE has **`1.00x` zero transition penalty** on both Zen+ and Zen 4.
model-scope: any C/C++ CPU softmax, activation (SiLU/GELU/SwiGLU), RMSNorm, or recurrent SSM/GDN inference kernel
preconditions: hot vector loop calls `libm` transcendentals (`expf`, `logf`, `tanhf`, `powf`), divides decaying states without `FTZ`/`DAZ`, or spends effort inserting manual `vzeroupper` guards on AMD Zen targets
failure-modes: silent `19x` scalar `libm` fallback in softmax/SiLU, `2.78x` division latency spikes when decaying hidden states underflow into subnormals, or wasted engineering time chasing Intel-only `vzeroupper`/subnormal-FMA myths on AMD Zen
---

## Hardware & Mathematical Mechanism

Measured directly on AMD Zen+ (`znver1`) and AMD Zen 4 (`znver4`) across GCC and Clang (`-O3 -march=znver*`):

| Phenomenon | Zen+ (`znver1`) Measured | Zen 4 (`znver4`) Measured | Verdict on AMD Zen |
|---|---|---|---|
| `std::exp(x)` (`call expf@plt`) vs AVX2 Estrin/Horner poly `exp2` | `2.676 vs 0.469 ns/el` (**`5.71x`** GCC / `5.40x` Clang) | `2.811 vs 0.147 ns/el` (**`19.09x`** GCC / `18.80x` Clang) | **REAL CLIFF (`ANTI`)** — `call expf@plt` destroys vectorization |
| Subnormal `1e-40f` in `vdivps` (default MXCSR vs `FTZ+DAZ`) | `2.851 vs 1.899 ns/vdiv` (**`1.50x`** slowdown) | `1.927 vs 0.694 ns/vdiv` (**`2.78x`** slowdown) | **REAL CLIFF (`ANTI`)** — set `_MM_FLUSH_ZERO_ON` + `_MM_DENORMALS_ZERO_ON` |
| Subnormal `1e-40f` in `vfmadd231ps` (default MXCSR vs `FTZ+DAZ`) | `0.3018 vs 0.3018 ns/vec` (**`1.00x`**) | `0.2319 vs 0.2319 ns/vec` (**`1.00x`**) | **MYTH ON AMD ZEN** — handled in hardware with zero assist penalty |
| Missing `vzeroupper` before legacy non-VEX SSE (`addps`/`mulps`) | `2.898 vs 2.898 ns/iter` (**`1.00x`**) | `2.781 vs 2.784 ns/iter` (**`1.00x`**) | **MYTH ON AMD ZEN** — AMD Zen has no AVX->SSE dirty-upper state stall (Intel-only!) |

1. **Scalar `libm` barrier:** Neither GCC (`-O3` without `-mveclibabi=svml`/`libmvec`) nor Clang vectorizes `std::exp` / `std::tanh` / `std::log` by default; every element issues `call expf@plt` through the PLT, serializing 8–16 SIMD lanes down to 1 scalar call (`19.1x` slower on Zen 4).
2. **Subnormal asymmetry on Zen:** Unlike Intel Haswell/Skylake (which microcode-assist subnormal `fmadd` at ~100 cycles), AMD Zen handles subnormal `fmadd`/`fmul` at full native throughput (`1.00x`), **but** subnormal `vdivps` still incurs a **`2.78x` (Zen 4) / `1.50x` (Zen+)** latency/throughput penalty that vanishes completely when MXCSR `FTZ` (`_MM_FLUSH_ZERO_ON`) and `DAZ` (`_MM_DENORMALS_ZERO_ON`) are enabled on worker threads.

## Actionable Rule

1. **Ban scalar `libm` calls inside hot SIMD kernels (`no_scalar_libm_call` gate):** replace `std::exp`/`expf`/`logf`/`tanhf` with inline vectorized range-reduction + degree-4/5 Horner/Estrin `exp2` polynomial (`19x` faster on Zen 4).
2. **Enable MXCSR `FTZ+DAZ` on inference worker threads** whenever decaying states (GDN/SSM/attention softmax denominators) can reach subnormal floats (`< 1.18e-38f`) before `vdivps`/`vsqrtps` (`2.78x` speedup on Zen 4).
3. **Do not waste profiling cycles on `vzeroupper` or subnormal-FMA tuning on AMD Zen-only targets** — keep `vzeroupper` only for Intel x86 portability (compilers emit it automatically at function exits).

## Verification & Falsifier

- Run `gpu_diag.py xe-cpu-audit <kernel.cpp|kernel.s> --arch znver4` and `gpu_diag.py xe-cpu-isa-verify <kernel.cpp|kernel.s> --arch znver4 --expect no_scalar_libm_call`: must report `0` `AUDIT_CPU_SCALAR_LIBM_CLIFF` (`scalar_libm_calls == 0`).
- **Falsifier:** On Intel Skylake/Haswell CPUs, both subnormal `vfmadd231ps` AND missing `vzeroupper` before legacy SSE **do** cause severe stalls (50–100+ cycles); keep `FTZ+DAZ` and compiler-emitted `vzeroupper` enabled on mixed Intel/AMD deployments.

## Pitfalls

- Enabling `FTZ+DAZ` globally via `-ffast-math` links `crtfastmath.o` into shared libraries and silently changes MXCSR for the entire host process; set and restore `_mm_getcsr()` / `_mm_setcsr()` scoped to worker threads instead.
- Benchmarking subnormal `fmul` inside a loop that re-initializes the array every iteration hides whether the penalty comes from `fmul` or `vdivps`; always isolate `vfmadd231ps` vs `vdivps` in-register.

## Related Recipes

- [x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks](x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks.md)
- [x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps](x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps.md)
