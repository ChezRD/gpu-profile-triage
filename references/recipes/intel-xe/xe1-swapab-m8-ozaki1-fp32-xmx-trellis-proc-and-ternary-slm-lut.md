---
id: xe1-swapab-m8-ozaki1-fp32-xmx-trellis-proc-and-ternary-slm-lut
op: gemm.quant
technique: xe1-swapab-m8-xmx-crossover-ozaki1-s8u8-fp32-xmx-procedural-trellis-and-ternary-slm-lut
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX/XVE, OpenCL 3.0 NEO / IGC 26.44)
regime: small-batch decode/verify GEMM (`M=1..16`), Ozaki-I FP32-grade XMX emulation (`s8+u8`), procedural 16-bit trellis decode (`0x83DCD12D`), and 5-trit ternary (`1.58-bit`) unpack on Intel Xe1
verdict: WIN
effect: On `4096x4096` `W8A8`, `dp4a` GEMV dominates `M=1..4` (`0.053-0.074 ms`, `314-226 GB/s`), while **`SwapAB` `dpasw.8x8`** overtakes by **`1.53x`** at `M=8` (`0.075` vs `0.115 ms`, `223.4 GB/s`); 2-slice **Ozaki-I** (`3x dpasw.8x8` `s8+u8`, `0` spills, `0` `mach`) reaches **`0.71x` of `dpasw.f16`** (`33.5` vs `47.2 TFLOPS` on `2048^3` — `~2.5-3x` native FP32 XVE); procedural trellis (`x * 0x83DCD12Du` + `dot_4x8packed_us_int`, `0 B` SLM) beats `4 KiB` SLM LUT **`1.232x`** (`1,925` vs `1,562 Gw/s`); conversely, 5-trit ternary inverts CUDA — **`1 KiB` SLM LUT** beats `* 3` SWAR **`3.045x`** (`2,030` vs `667 Gw/s`, `1` vs `9` `mach`).
model-scope: any small-batch LLM decode/verify GEMM, FP32-sensitive projection without native TF32 XMX, trellis-quantized model, or 1.58-bit ternary LLM targeting Intel Xe1
preconditions: kernel dispatches small-M (`M=1..16`) quantized matmul, emulates FP32 GEMM on INT8 XMX, or decodes trellis/ternary weights into `dp4a`
failure-modes: running `dp4a` GEMV at `M >= 8` wastes `1.53x+` latency vs `SwapAB` `dpasw.8x8`; porting CUDA's `* 3` base-3 ternary SWAR onto Xe1 triggers `9x mach` emulation and loses `3.045x` to a `1 KiB` (`256`-entry) SLM LUT; using `4 KiB` SLM LUT for procedural trellis wastes SLM and loses `23.2%` to `x * 0x83DCD12Du`
---

## Hardware & Mathematical Mechanism

Direct silicon calibration on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` measures exact Xe1 crossovers across small-batch XMX, Ozaki-I FP32 emulation, and sub-4-bit codecs:

### 1. Small-Batch `M=1..16` Crossover (`4096 x 4096`, `W8A8` & `W4A8`)

| Kernel (`N=4096, K=4096`, `128-GRF`, `0` spill) | Batch `M` | Time | Effective BW | Achieved TOPS | Regime Winner |
|---|---:|---:|---:|---:|---|
| `W8A8` `dp4a` GEMV (`16`-lane SG/row, `uint4`) | `1` / `2` / `4` | **`0.053 / 0.057 / 0.074 ms`** | **`314.3 / 296.5 / 225.8 GB/s`** | `0.63 / 1.19 / 1.81` | **`dp4a` GEMV wins `M <= 4`** |
| `W8A8` `dp4a` GEMV (`16`-lane SG/row, `uint4`) | `8` / `16` | `0.115 / 0.193 ms` | `146.2 / 87.0 GB/s` | `2.34 / 2.78` | Compute-starved at `M >= 8` |
| **`W8A8` `SwapAB` `dpasw.8x8`** (`W` in `A`, `A` in `B`) | **`8`** | **`0.075 ms`** | **`223.4 GB/s`** | **`3.57 TOPS`** | **`1.53x` faster than `dp4a`!** |
| `W4A8` `SwapAB` (`i4_i8_k32`) vs `NoSwap` (`i8_i4_k32`) | `8` | `0.078` vs `0.075 ms` | `107.9` vs `111.5 GB/s` | `3.45` vs `3.57` | Bandwidth-bound (`1` `null` op at `2x1`) |

### 2. Ozaki-I 2-Slice (`s8+u8`, `3x dpasw.8x8`) vs `dpasw.f16` (`2048^3`, `0` Spill, `0` `mach`)

| `2048^3` XMX GEMM (`acm-g10 @ 2400 MHz`) | `dpas` / `mach` / `scr` | Time | Achieved TFLOPS | Ratio vs `dpasw.f16` |
|---|---|---:|---:|---:|
| `dpasw.f16` (`4x2` tile, `K16`) | `9` / `0` / `0` | `0.364 ms` | `47.2 TFLOPS` | `1.00x` |
| **Ozaki-I 2-Slice (`s8*s8 + s8*u8 + u8*s8`, `2x2` tile, `K32`)** | **`13` / `0` / `0`** | **`0.513 ms`** | **`33.5 TFLOPS`** | **`0.71x` (`~2.5-3x` FP32 XVE!)** |

### 3. Sub-4-Bit Codebook & Ternary Decode (`256K` Threads x `128` Iters x `4` Weights)

| Sub-4-Bit Codec Kernel (`128-GRF`, `0` spill) | `ocloc disasm` (`tot` / `dp4a` / `mach`) | Time | Throughput | Ratio |
|---|---|---:|---:|---:|
| **Procedural Trellis** (`x * 0x83DCD12Du` + `dot_4x8packed_us_int`) | `60` / `2` / `5` (`0 B` SLM) | **`0.070 ms`** | **`1,925.1 Gw/s`** | **`1.232x` WIN** |
| Symmetry-Factored `4 KiB` SLM LUT Trellis | `103` / `2` / `1` (`4 KiB` SLM) | `0.086 ms` | `1,562.1 Gw/s` | baseline |
| 5-Trit Ternary `* 3` Base-3 SWAR + `% 243` (CUDA idiom) | `88` / `2` / **`9` `mach`** | `0.201 ms` | `666.7 Gw/s` | **`3.045x` SLOWER (ANTI!)** |
| **5-Trit Ternary `1 KiB` (`256`-entry) SLM LUT** | **`62` / `2` / `1`** (`1 KiB` SLM) | **`0.066 ms`** | **`2,029.9 Gw/s`** | **`3.045x` WIN** |

1. **Exact `M=4 -> M=8` XMX Crossover:** Below `M=4`, `16`-lane subgroup `dp4a` GEMV saturates GDDR6 (`314.3 GB/s` at `M=1`) with minimal weight-layout overhead. At `M=8`, `dp4a` degrades to `146.2 GB/s` while `SwapAB` `dpasw.8x8` (`W` in `A`, `A` in `B`) jumps to `223.4 GB/s` (`1.53x` faster). On `W4A8` with `>= 4` accumulators, `SwapAB` (`i4_i8`) additionally avoids Xe1's `-21%` phantom-null `i8_i4` bloat.
2. **Ozaki-I Bridges Xe1's Missing TF32/FP64 XMX:** Because Xe1 `dpasw.{s8,u8}` runs at `2x` `dpasw.f16` (`218` vs `109 TFLOPS`) and supports zero-overhead mixed-sign `i8_u8` / `u8_i8`, a 2-slice (`3x dpasw`) Ozaki-I FP32-grade GEMM sustains `0.71x` of `dpasw.f16` (`33.5 TFLOPS` on `2048^3`, `0` spills, `0` `mach`) — `~2.5–3x` faster than native FP32 XVE.
3. **Why Trellis Wins Procedurally While Ternary Wins via `1 KiB` SLM LUT:** Procedural trellis (`x * 0x83DCD12Du`) needs only 1 multiply + `dot_4x8packed_us_int` (`0 B` SLM, `1,925 Gw/s`, `+23.2%` over `4 KiB` SLM LUT). By contrast, CUDA's base-3 `* 3` ternary SWAR loop emits `9x mach` on Xe1 (`667 Gw/s`), whereas a tiny `1 KiB` (`256`-entry) SLM LUT hits `2,030 Gw/s` (`3.045x` faster) without hurting DG2's `8 KiB` minimum SLM tier!

## Actionable Rule

1. **Dispatch `dp4a` GEMV for `M <= 4` and `SwapAB` `dpasw.8x8` for `M >= 8` on Xe1:** Saves `1.53x+` at `M=8` (`0.075` vs `0.115 ms`), and keeps `W4A8` in narrow-`A` `i4_i8` format.
2. **Use 2-Slice Ozaki-I (`s8+u8` `3x dpasw.8x8`) Whenever FP32-Grade GEMM Throughput Must Exceed Xe1 FP32 XVE (`~12-14 TFLOPS`):** Sustains `0.71x` of `dpasw.f16` with `0` spills and `0` `mach`.
3. **Use Procedural `0x83DCD12Du` + `dot_4x8packed_us_int` for 16-Bit Trellis (`1,925 Gw/s`, `0 B` SLM), and Use a `1 KiB` SLM LUT (Not `* 3` SWAR) for 5-Trit Ternary (`2,030 Gw/s`, `3.045x` Faster).**

## Verification & Falsifier

- Sweep `M in {1, 2, 4, 8, 16}` on target `(N, K)` shapes and inspect `ocloc disasm` for `0` `mach` in Ozaki-I / ternary SLM LUT kernels.
- **Falsifier:** On Xe2 (`bmg-g21`), native `tf32` XMX (`dpas.8x8 :tf32`) supersedes 2-slice Ozaki-I for FP32-grade GEMM; for 5-trit ternary on `bmg-g21`, re-check whether `* 3` SWAR still emits `mach`.

## Pitfalls

- Keeping `dp4a` GEMV active for `M=8..16` speculative verify batches on Xe1 (`1.53x+` slower than `SwapAB` `dpasw.8x8`).
- Porting CUDA's base-3 `* 3` ternary SWAR unpack onto Xe1 without checking `mach` counts (`3.045x` slower than a `1 KiB` SLM LUT that fits completely under DG2's `8 KiB` SLM floor).

## Related Recipes

- [xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win](xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win.md)
- [xe1-dpasw-i16-scale-mach-cliff-ozaki-fma-mod-and-u64-atomic](xe1-dpasw-i16-scale-mach-cliff-ozaki-fma-mod-and-u64-atomic.md)
- [swapab-small-m-tensor-core-mapping](../gemm-quant/swapab-small-m-tensor-core-mapping.md)
- [procedural-bytesum-codebook-fused-dp4a-and-dual-limb-int8](../gemm-quant/procedural-bytesum-codebook-fused-dp4a-and-dual-limb-int8.md)
- [ternary-5trit-base3-mul-and-unsigned-dp4a-gsum](../gemm-quant/ternary-5trit-base3-mul-and-unsigned-dp4a-gsum.md)
