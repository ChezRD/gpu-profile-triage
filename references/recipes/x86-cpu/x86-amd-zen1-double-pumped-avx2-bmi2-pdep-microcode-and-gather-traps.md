---
id: x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps
op: gemv.quant
technique: amd-zen1-zen2-bmi2-pdep-microcode-vpgather-cross128-and-stlf-traps
bottleneck: compute-bound
hardware: AMD Zen 1 / Zen+ (znver1, double-pumped 2x128b AVX2) and AMD Zen 2 (znver2) vs AMD Zen 3/4 (znver3/znver4)
regime: C/C++ (GCC 13 / Clang 18, `-O3 -march=znver1` or generic `-march=x86-64-v3`) sub-byte weight unpack, indirect table gather, cross-lane permute, and reciprocal-division loops
verdict: ANTI
effect: On AMD Zen 1 / Zen+ (`znver1`), BMI2 `_pdep_u64`/`_pext_u64` is microcoded (`34.34-34.71 ns/op`, **`66.3x-125.5x` slower** than shift+mask SWAR `0.2765-0.5177 ns/op`), `vpgatherdps` is **`2.47x` slower** than scalar load+pack (`0.6058 vs 0.2455 ns/el`; still `1.61x` slower on Zen 4 GCC), cross-128b `vpermps` is **`3.08x-4.00x` slower** than in-lane shuffles (`0.1208 vs 0.0302 ns/lane`), hardware `vdivps` is **`1.59x-1.95x` slower** than `vrcpps+1 NR`, narrow-to-wide STLF (`8x32b -> 256b`) stalls **`1.52x`** (Clang), and `vmovntps` inside L1 is **`3.05x-3.35x` slower** while giving `0.98x` (`18.0 GB/s`) above L3.
model-scope: any CPU quantized weight unpacker (Q4/Q2/bitplane), MoE/PLE table gather, softmax/RMSNorm, or generic `x86-64-v3` binary running on AMD Zen 1 / Zen+ / Zen 2
preconditions: code emits BMI2 `pdep`/`pext`, AVX2 `vpgather*`, cross-128b-lane `vperm*`, hot `vdivps`, or narrow-to-wide stack/buffer forwarding on `znver1`/`znver2`
failure-modes: catastrophic `66x-125x` slowdown in quantized sub-byte unpackers compiled with `-mbmi2` / `-march=x86-64-v3`, `2.5x` gather regression in token/expert lookups, and `3-4x` cross-lane shuffle bottlenecks on double-pumped 2x128b AVX2 pipes
---

## Hardware & Mathematical Mechanism

Measured directly on AMD Zen+ (`znver1`, 6C/12T, 2×8 MiB dual-CCX L3, double-pumped 2×128b AVX2) with GCC 13.3 and Clang 18.1 (`-O3 -march=znver1`), contrasted with AMD Zen 4 (`znver4`):

| Trap / Instruction | Zen+ (`znver1`) GCC / Clang | Zen 4 (`znver4`) GCC / Clang | Root Cause & Fix |
|---|---|---|---|
| BMI2 `_pdep_u64` vs SWAR | `34.34 vs 0.5177` (**`66.3x`**) / `34.71 vs 0.2765` (**`125.5x`**) | `0.2369 vs 0.2027` (`1.17x`) / `0.2328 vs 0.1149` (`2.03x`) | Zen 1/Zen+/Zen 2 implement `pdep`/`pext` in slow non-pipelined microcode (~18-140 cyc); Zen 3+ has 3c hardware, yet vectorized SWAR still beats scalar `pdep` `2.03x` |
| `vpgatherdps` vs scalar load+pack | `0.6057 vs 0.2472` (**`2.45x`**) / `0.6058 vs 0.2455` (**`2.47x`**) | `0.3145 vs 0.1954` (**`1.61x`**) / `0.2545 vs 0.2610` (`0.98x`) | Microcoded gather loop underperforms explicit scalar loads + `_mm256_set_ps` / `vinsert*` |
| Cross-128b `vpermps` vs in-lane `vshufps` | `0.1208 vs 0.0392` (**`3.08x`**) / `0.1208 vs 0.0302` (**`4.00x`**) | `0.0290 vs 0.0134` (`2.17x`) | Double-pumped 2×128b shuffle unit splits 256b cross-lane permutes across multiple uOps/cycles |
| Peak FMA `xmm` vs `ymm` | Clang `53.1 vs 66.2 GF/s` (`1.25x`) | `69.2 vs 138.4 GF/s` (`2.00x`) | Confirms 2×128b double-pumped AVX2 pipes on `znver1` (`native_exec_pipe_bits=128`) |
| `vdivps` vs `vrcpps` + 1 NR | `0.2717 vs 0.1710` (**`1.59x`**) / `0.2717 vs 0.1396` (**`1.95x`**) | `0.0915 vs 0.0892` (`1.03x`) / `0.0869 vs 0.0866` (`1.00x`) | Zen 1/Zen+ lacks full-width 256b divider pipe; `vrcpps+1 NR` nearly doubles throughput on Zen+ |
| STLF `8x32b store -> 256b load` | `1.10x` (GCC) / **`1.52x`** (Clang: `4.329 vs 2.857 ns/it`) | `1.07-1.08x` | Narrow scalar stores followed by wide vector load miss fast store-to-load forwarding |
| `u8*s8` C++ auto-vec vs `vpmaddubsw` | `0.0949 vs 0.0322` (**`2.94x`**) / `0.0461 vs 0.0324` (`1.42x`) | GCC `1.01x` / Clang `4.14x` | Use explicit `_mm256_maddubs_epi16` + `_mm256_madd_epi16` on AVX2 CPUs |
| `vmovntps` (`>L3` vs `L1`) | `>L3`: `0.98-0.99x` (`18 GB/s`) / L1: **`3.05x-3.35x` slower** | `>L3`: `1.48x` (`52.4 GB/s`) / L1: `2.09x` slower | Single-thread memory ceiling negates NT benefit on Zen+; always catastrophic inside cache |

## Actionable Rule

1. **Ban `pdep` / `pext` (`BMI2`)** on `znver1`, `znver2`, and portable `x86-64-v3` kernels (`no_bmi2_pdep_pext` gate): always use shift+mask SWAR or SIMD `vpshufb` nibble LUT unpacking.
2. **Avoid `vpgather*` (`no_vpgather` gate)** on AMD Zen 1..4 for hot LUT / embedding / expert lookups; prefer contiguous cache-line blocks or scalar loads packed into registers.
3. **Keep shuffles in-lane (`128b`)** on `znver1` (`3-4x` faster than `vpermps`/`vperm2f128`) and replace hot `vdivps` with `vrcpps + 1 Newton-Raphson` (`1.59-1.95x` win on Zen+).
4. **Match store/load widths** (`256b -> 256b`, avoid `8x32b -> 256b` STLF stalls) and keep `vmovntps` off L1/L2 buffers (`3.35x` penalty).

## Verification & Falsifier

- Run `gpu_diag.py xe-cpu-audit <kernel.cpp|kernel.s> --arch znver1` and `gpu_diag.py xe-cpu-isa-verify <kernel.cpp|kernel.s> --arch znver1 --expect no_stack_spill no_bmi2_pdep_pext no_vpgather no_div_storm`: must report `0` `AUDIT_AMD_ZEN_BMI2_MICROCODE_TRAP`, `0` `AUDIT_INTEL_CPU_VPGATHER`, and `0` `AUDIT_INTEL_CPU_DIV_STORM`.
- **Falsifier:** On AMD Zen 3+ (`znver3`/`znver4`/`znver5`, `has_fast_bmi2_pdep=true`), scalar `pdep`/`pext` executes in 3 cycles hardware (`149x` faster than `znver1`) and is acceptable for cold scalar bit-manipulation, though vectorized SWAR still wins `2.03x` in bulk unpack loops.

## Pitfalls

- Compiling with `-march=x86-64-v3` or `-mbmi2` enables `_pdep_u64`/`_pext_u64` on CPUs that advertise BMI2 (including Zen 1/Zen+/Zen 2!) even though those cores execute `pdep`/`pext` via slow microcode.
- Testing cross-lane shuffles on Clang with constant indices allows the optimizer to fold `vperm2f128(vpermps(v, const))` into an in-lane instruction, hiding the true `4.00x` hardware penalty of dynamic cross-lane permutes.

## Related Recipes

- [x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks](x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks.md)
- [x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths](x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths.md)
