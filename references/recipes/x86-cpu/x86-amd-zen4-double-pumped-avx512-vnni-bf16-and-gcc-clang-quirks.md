---
id: x86-amd-zen4-double-pumped-avx512-vnni-bf16-and-gcc-clang-quirks
op: gemm.projection
technique: amd-zen4-double-pumped-avx512-vnni-bf16-sroa-unroll-and-nt-stores
bottleneck: compute-bound
hardware: AMD Zen 4 (znver4, double-pumped 2x256b AVX-512, AVX-512 VNNI + BF16, 32 ZMM regs) and AMD Zen 5 mobile (znver5_mobile)
regime: C/C++ (GCC 16 / Clang 23, `-O3 -march=znver4`) and OpenCL CPU (`opencl-aot --march=avx512`) SIMD GEMM, INT8/BF16 dot-product, and large-buffer streaming kernels
verdict: CONDITIONAL
effect: Double-pumped 512b FP32 FMA matches 256b AVX2 (`138.0 vs 138.4 GF/s/core`, `1.00x`), while AVX-512 VNNI `vpdpbusd` reaches `551.9 GIOP/s` (`4.00x` FP32; `zmm` beats `ymm` `1.08x`), `vdpbf16ps zmm` hits `276.2 GF/s` (`1.50x` faster than `ymm` `184.3 GF/s` and `2.00x` FP32), `#pragma GCC unroll` fixes GCC SROA stack spills (`sub rsp, 0x640`, `1.60x` speedup `63.3 -> 100.8 GF/s`), explicit `vpdpbusd` beats Clang's missed `u8*s8` auto-vectorization (`vpmovzxbd+vpmovsxbd+vpdpwssd`) by `4.14x`, and `vmovntps` boosts `>L3` 64 MiB streaming from `35.4 -> 52.4 GB/s` (`1.48x`) while hurting L1 by `2.09x`.
model-scope: any CPU GEMM, quantized INT8/BF16 MoE/MLP offload, or vector streaming kernel targeting AMD Zen 4 / Zen 5 mobile
preconditions: target CPU implements AVX-512 on 256-bit physical execution pipes (`double_pumped_avx512=true`, `native_exec_pipe_bits=256`, `max_vec_bits=512`) with AVX-512 VNNI (`vpdpbusd`) and AVX-512 BF16 (`vdpbf16ps`)
failure-modes: assuming 512b FP32 FMA doubles throughput on Zen 4, relying on Clang auto-vectorization for `u8*s8` VNNI, leaving local `__m512 c[N]` accumulator arrays unrolled only implicitly on GCC (triggering `sub rsp` stack spills), omitting `-ffast-math`/`#pragma omp simd` on FP reductions (`17.1x-29.5x` scalar collapse), or using `vmovntps` on L1/L2-resident buffers
---

## Hardware & Mathematical Mechanism

Measured directly on AMD Zen 4 (`znver4`, 6C/12T, 32 KiB L1d, 1 MiB L2, 16 MiB L3) with GCC 16.2 and Clang 23.1 (`-O3 -march=znver4`) plus `llvm-mca -mcpu=znver4`:

| Kernel / Mechanism | GCC (`-O3 -march=znver4`) | Clang (`-O3 -march=znver4`) | Ratio / Finding |
|---|---|---|---|
| Peak FP32 FMA (`xmm` / `ymm` / `zmm`) | `69.2 / 138.4 / 137.4 GF/s` | `69.2 / 138.4 / 138.0 GF/s` | `zmm/ymm = 1.00x` (double-pumped 2×256b; `llvm-mca` `RThroughput 2.0 vs 1.0`) |
| Peak INT8 VNNI `vpdpbusd` (`ymm` vs `zmm`) | `516.3 vs 551.2 GIOP/s` | `513.1 vs 551.9 GIOP/s` | **`4.00x` FP32**; `zmm` `+7-8%` over `ymm` (fewer front-end uOps/byte) |
| Peak BF16 `vdpbf16ps` (`ymm` vs `zmm`) | `184.6 vs 275.7 GF/s` | `184.3 vs 276.2 GF/s` | **`zmm` is `1.50x` faster than `ymm`** and `2.00x` FP32 FMA |
| `u8 * s8` C++ dot vs explicit `vpdpbusd` | `0.0078 vs 0.0080 ns/el` (`1.0x`) | **`0.0319 vs 0.0077 ns/el`** | **Clang misses `vpdpbusd`** (`vpmovzxbd+vpmovsxbd+vpdpwssd`, **`4.14x` slower**) |
| `s8 * s8` C++ dot (no `vpdpbssd` on Zen 4) | `0.0240 ns/el` (`vpmovsxbw+vpmaddwd`) | `0.0252 ns/el` (`vpmovsxbw+vpmaddwd`) | **`3.1x` slower** than `u8*s8` VNNI; shift activations `+128` or use `vpabsb+vpsignb+vpmaddubsw` (`1.37-1.73x` faster) |
| Strict FP dot (`for (i) s += a[i]*b[i]`) | `0.6940 vs 0.0377 ns/el` (`18.4x` loss) | `0.9156 vs 0.0311 ns/el` (`29.5x` loss) | GCC emits `vmulps zmm` + 16× scalar `vaddss`; Clang emits pure scalar `vfmadd231ss` |
| 24-ZMM micro-GEMM (`__m512 c[24]`) | `0.0316` -> `0.0198 ns/fma` (`1.60x`) | `0.0197` / `0.0198 ns/fma` | GCC without `#pragma GCC unroll 24` fails SROA (`sub rsp, 0x640` stack spill) |
| Cross-lane shuffles (`ymm_inlane / ymm_x128 / zmm_x256`) | `0.0134 / 0.0290 / 0.0181 ns/lane` | `0.0134 / 0.0290 / 0.0181 ns/lane` | Cross-lane permutes are `1.36x-2.17x` slower than in-lane shuffles |
| Non-temporal `vmovntps` (`>L3 64 MiB` vs `L1 16 KiB`) | `52.4 vs 35.4 GB/s` (`1.48x`) / L1 `1.99x` loss | `52.3 vs 37.3 GB/s` (`1.40x`) / L1 `2.09x` loss | Huge `>L3` bandwidth win (eliminates RFO), **`2.0x` ANTI inside cache** |

1. **Where AVX-512 genuinely wins on Zen 4:** (a) **32 architectural vector registers** (`zmm0..31` / EVEX `ymm0..31`, eliminating spills on 16–24 accumulator GEMM tiles), (b) **`vpdpbusd`** (`551.9 GIOP/s`), (c) **`vdpbf16ps zmm`** (`276.2 GF/s`, `1.50x` faster than `ymm`), and (d) embedded memory broadcast (`DWORD BCST [reg+off]`) + half the front-end uOps per byte with zero frequency throttling.
2. **Where naive AVX-512 loses or stalls on Zen 4:** (a) cross-256b-lane permutes without exploiting `zmm16..31` or VNNI/BF16, (b) GCC failing SROA on un-unrolled `__m512 c[N]` arrays (`sub rsp` spills), and (c) Clang emitting `vpmovzxbd+vpmovsxbd+vpdpwssd` instead of `vpdpbusd` on plain C++ `u8*s8` loops.

## Actionable Rule

1. Use AVX-512 on `znver4` / `znver5_mobile` specifically for 32-register GEMM accumulators (`zmm16..31`), `vpdpbusd` INT8 (`u8*s8` with `+128` zero-point shift so signed weights avoid `s8*s8` fallback), and `vdpbf16ps zmm` (`512b`, never `256b` `ymm` for peak BF16).
2. Always annotate fixed-size vector accumulator loops (`__m512 c[N]`) with explicit `#pragma GCC unroll N` / `#pragma unroll N` so GCC performs full SROA into `zmm0..31` with `0` stack spills.
3. Never rely on compiler auto-vectorization for `u8*s8` VNNI (Clang misses `vpdpbusd` by `4.14x`) or strict FP reductions (`17-29.5x` scalar collapse without explicit vector accumulators or `-ffast-math`/`#pragma omp simd`).
4. Gate `vmovntps` / `_mm256_stream_ps` strictly to writes exceeding L3 capacity (`> 16-32 MiB`); never emit NT stores on L1/L2-resident scratch buffers (`2.09x` slowdown).

## Verification & Falsifier

- Run `gpu_diag.py xe-cpu-matrix <kernel.cpp|kernel.cl> --archs znver4,znver4_avx2,znver5` and `gpu_diag.py xe-cpu-audit <kernel.cpp|kernel.s> --arch znver4`: must report `0` stack spills (`no_stack_spill`), `0` scalar fallback (`no_scalar_fallback`), `0` missed VNNI (`AUDIT_CPU_VNNI_AUTO_VEC_MISS`), and `0` double-pumped cross-lane ZMM warnings (`AUDIT_AMD_DOUBLE_PUMPED_AVX512_OVERHEAD`).
- **Falsifier:** On desktop/server AMD Zen 5 (`znver5`, `native_exec_pipe_bits=512`, `double_pumped_avx512=false`), 512-bit execution pipes are full-width; re-verify `zmm` vs `ymm` FMA and cross-lane scaling on `znver5` silicon before downshifting to `256b`.

## Pitfalls

- Compiling with generic `-O3 -march=znver4` without checking disassembly hides Clang's `vpmovzxbd+vpmovsxbd+vpdpwssd` fallback (`4.14x` slower than `vpdpbusd`) and GCC's `sub rsp, 0x640` stack spill on `__m512 c[24]`.
- Comparing `zmm` vs `ymm` on L1-bandwidth-bound streaming loops (`2` loads + `1` store per element) masks execution-pipe differences; isolate pure compute throughput with in-register FMA/VNNI/BF16 loops or `llvm-mca -mcpu=znver4`.

## Related Recipes

- [x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps](x86-amd-zen1-double-pumped-avx2-bmi2-pdep-microcode-and-gather-traps.md)
- [x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths](x86-cpp-simd-scalar-libm-subnormal-div-and-vzeroupper-myths.md)
