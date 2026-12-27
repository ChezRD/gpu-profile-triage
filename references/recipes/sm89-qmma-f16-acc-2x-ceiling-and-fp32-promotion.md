# `sm89-qmma-f16-acc-2x-ceiling-and-fp32-promotion`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On `sm_89` (CUDA `>= 12.8`), `mma.m16n8k32.f16.e4m3.e4m3.f16` doubles FP8 Tensor Core throughput (`170.78` vs `83.55 TFLOPS`, **`4.02×` vs `HMMA.16816.F32`**) and halves accumulator registers vs `.f32` acc; periodic FP32 promotion caps K-drift (`2.30e-3 -> 3.99e-4` at `K=8192`), and for NVFP4 (`E2M1 × UE4M3`, `K <= 2048`), **2-IMAD table synthesis + 2-`prmt.b32`** (`0 / 752` errs for `c ∈ [80..126]`) with `kActMax = 3.0, kWeightUnit = 256.0` statically proves `max|acc| = 64,512 < 65,504` (`0` intermediate FP32 promotions, `0` Inf)!

## Mechanism & Math
On Ada (`sm_89`), `QMMA.16832` with FP32 accumulators (`f32.e4m3.e4m3.f32`) executes at half Tensor Core rate (`~88.3 TFLOPS` peak; `83.55 TFLOPS` measured in microbenchmark) and consumes 4 accumulator registers per `16x8` MMA tile. With CUDA >= 12.8 (`__CUDACC_VER_MINOR__ >= 8`), hardware exposes `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (`QMMA.16832.F16`), which packs 2 FP16 outputs per 32-bit register (2 accumulator registers per tile) and runs at full consumer Tensor Core rate (`~176.5 TFLOPS` peak; `170.78 TFLOPS` measured = **2.044x** over `.f32`, slightly ahead of `IMMA.16832.S8` at `161.08 TOPS` due to lower register pressure). However, accumulating dot products of width $K$ directly in FP16 suffers $O(\sqrt{K} \cdot 2^{-11})$ mantissa rounding drift and saturates at `65504` under unscaled outliers. Periodically promoting the inner FP16 partial accumulator `accum_temp_` into an outer FP32 accumulator `accum_ += accum_temp_ * scaleA * scaleB` every $P \in \{2, 4\}$ `K32` iterations (zeroing `accum_temp_` thereafter) bounds rel-L2 error flat across $K$.

### Zero-Promotion NVFP4 `E2M1 × UE4M3 -> E4M3` via 2-IMAD Table + 2-`prmt.b32` (`K <= 2048`)
On `sm_89` NVFP4 (`c ∈ [80..126]`, cold LUT only for `c < 80 || c == 127`), multiplying `UE4M3` code `c` by powers of two adds constant E4M3 exponent offsets and multiplying by `1.5` adds exact round-to-even `d = 4 + ((0x3Eu >> (c & 7)) & 1)`, synthesizing all 8 magnitudes of `E2M1 × UE4M3 / 256` in two IMADs:
```cpp
uint32_t d  = 4u + ((0x3Eu >> (c & 7u)) & 1u);
uint32_t lo = c * 0x01010100u + (d << 24) - 0x40404800u;
uint32_t hi = c * 0x01010101u + d * 0x01000100u - 0x30303838u;
```
Two inline PTX `prmt.b32` calls (`prmt(lo, hi, n & 0x7777u)` + bit-3 sign-ext `prmt(0x80808080u, 0x80808080u, n)`) decode 4 E4M3 weights branchlessly (`kScaleK = 0` in K-loop). Scaling row activations to `kActMax = 3.0f` statically proves `max|acc| = (448 * 6 / 256) * 3 * 2048 = 64,512 < 65,504` — verified **`0 / 752` table errors**, **`0` Inf** at `K = 2048`, and **`4.02×` faster** than `HMMA.16816.F32` (`53.8` vs `216.1 us` on `sm_89 @ 2535 MHz`)!

## Actionable Rule
1. Gate `mma.sync.aligned.m16n8k32...f16.{e4m3,e5m2}.{e4m3,e5m2}.f16` strictly on `__CUDA_ARCH__ >= 890` AND CUDA Toolkit `>= 12.8`.
2. Use `QMMA.16832.F16` only on dense/per-row/coarse-block FP8 GEMMs where `max |partial_dot| < 16384` over $P$ K-steps, and fold into FP32 every $P \le 4$ `K32` tiles (`K_promote <= 128`).
3. Keep fine-grained `K=32` `E8M0` block-scaled FP8 (`MXFP8`) on `IMMA.16832.S8` (`W8A8_G128` load-time repack) rather than `QMMA.F16`, because per-32 FP32 scale folding inside the inner loop destroys the 2x `QMMA.F16` advantage.

## Verification & Falsifier
- **Silicon probe (RTX 4060 Ti `sm_89` @ `2535 MHz`, CUDA 13.4):** `QMMA.16832.F16` = `0.835 ms` (`170.78 TFLOPS`, `22 regs`) vs `QMMA.16832.F32` = `1.707 ms` (`83.55 TFLOPS`, `28 regs`).
- **FP64 parity probe:** Pure FP16 rel-L2 rises from `3.97e-4` (`K=128`) to `2.30e-3` (`K=8192`), whereas `P=4` FP32 promotion holds `3.86e-4 .. 3.99e-4` across `K=128..8192`.
- **Falsifier:** If a kernel has per-32 K-block scaling or cannot afford 1x `FFMA` promotion per 128 K-elements without exceeding register caps (`> 128 regs`), `QMMA.16832.F16` loses to `IMMA.16832.S8`.

## Pitfalls
- Compiling `f16.e4m3.e4m3.f16` on `sm_86` or CUDA `< 12.8` fails at `ptxas`.
- Omitting FP32 promotion on `K >= 2048` projections or high-variance activations causes silent FP16 `Inf`/`65504` saturation and multi-ULP logit flips.
