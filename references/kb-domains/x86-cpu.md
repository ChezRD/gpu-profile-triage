# KB Domain: x86_64 CPU SIMD (AMD Zen 1..5 & Intel AVX2/AVX-512) (`x86-cpu`)

Silicon-verified C/C++ and OpenCL CPU AVX2/AVX-512/VNNI/BF16 microarchitecture rules, double-pumped execution pipes, compiler auto-vectorization quirks, and BMI2/gather/subnormal traps.

- **Directory:** `references/recipes/x86-cpu/`
- **Total domain recipes:** **3** (CONDITIONAL=1, ANTI=2)
- **CLI filter:** `python3 scripts/gpu_diag.py recipes --domain x86-cpu [--search "..."]`

| id | op | bottleneck | backend | verdict | source | hook |
|---|---|---|---|---|---|---|
| [x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps](../recipes/x86-cpu/x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps.md) | gemv.quant | compute-bound | cpu | ANTI | kb | On AMD Zen 1 / Zen+ (`znver1`), BMI2 `_pdep_u64`/`_pext_u64` executes in slow microcode (`34.3-34.7 ns/op`, **`66.3x-125.5x` slower** than SWAR), `vpgatherdps` is `2.47x` slower than scalar load+pack (`1.61x` on Zen 4 GCC), cross-128b `vpermps` is `3.08x-4.00x` slower than in-lane shuffles, `vdivps` is `1.59x-1.95x` slower than `vrcpps+1 NR`, and narrow-to-wide STLF stalls `1.52x`. |
| [x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks](../recipes/x86-cpu/x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks.md) | gemm.projection | compute-bound | cpu | CONDITIONAL | kb | On AMD Zen 4 (`znver4`), double-pumped 512b FP32 FMA matches 256b AVX2 (`138.0 vs 138.4 GF/s`), while `vpdpbusd` hits `551.9 GIOP/s` (`4.00x` FP32), `vdpbf16ps zmm` beats `ymm` `1.50x` (`276.2 vs 184.3 GF/s`), explicit `#pragma GCC unroll` eliminates GCC SROA stack spills (`sub rsp, 0x640`, `1.60x`), explicit `vpdpbusd` beats Clang's missed `u8*s8` auto-vec (`vpmovzxbd+vpmovsxbd+vpdpwssd`) by `4.14x`, and `vmovntps` lifts `>L3` bandwidth `1.48x` (`52.4 GB/s`) while hurting L1 `2.09x`. |
| [x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths](../recipes/x86-cpu/x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths.md) | epilogue.math | compute-bound | cpu | ANTI | kb | Calling scalar `std::exp`/`expf` inside a C++ SIMD loop emits `call expf@plt` (`19.1x` slower on Zen 4, `5.7x` on Zen+ vs AVX2 polynomial); subnormal `vdivps` stalls `2.78x` on Zen 4 (`1.50x` on Zen+) and is eliminated by MXCSR `FTZ+DAZ`; conversely, subnormal `vfmadd231ps` (`1.00x`) and missing `vzeroupper` (`1.00x`) have ZERO penalty on AMD Zen 1..4. |
