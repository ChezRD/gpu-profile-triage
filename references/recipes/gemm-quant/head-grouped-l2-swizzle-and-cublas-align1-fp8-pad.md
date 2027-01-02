---
id: head-grouped-l2-swizzle-and-cublas-align1-fp8-pad
op: gemm.projection
technique: head-grouped-l2-swizzle-cublas-align1-and-fp8-32b-pad
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (CUDA, sm_80-sm_120a)
regime: multi-head KV/attention sweeps exceeding L2 and cuBLAS/cuBLASLt FP16/FP8 GEMMs with unaligned N or leading dimensions
verdict: WIN
effect: Head-grouped L2 swizzle (`blockIdx.x=tile, blockIdx.y=head`) speeds 128 MiB multi-head KV sweeps 2.37x (3919.6 -> 1656.5 us); padding cuBLAS N off align1 cliffs speeds N=257->272 by 1.51x (N=129 cliff = 2.58x); cuBLASLt FP8 requires C=nullptr at beta=0 (non-null C fails rc=7 despite heur=0) and 32B ld pad (N=1200 ld=1200->1216 gains -4.8%, 75.6 -> 79.4 TF/s).
model-scope: any multi-head attention prefill/decode kernel and FP16/FP8 cuBLAS/cuBLASLt projection layer
preconditions: multi-head KV working set exceeds L2 (> 1x L2, e.g. 128 MiB on 32 MiB L2); FP8 cuBLASLt matmul with beta == 0 and row/column dimensions not yet 32-byte aligned
failure-modes: launching unswizzled `blockIdx.x=head` evicts each head's KV from L2 before its sibling query tiles arrive; passing non-null FP16 `C` to cuBLASLt FP8 when `beta == 0` passes heuristic lookup yet fails `cublasLtMatmul` with status 7; assuming `COMPUTE_16F` is slower than `COMPUTE_32F` on consumer Ada (`sm_89` R=4.0 is 1.82x faster with `COMPUTE_16F`)
---

## Hardware & Mathematical Mechanism

Three orthogonal memory-hierarchy and vendor-GEMM layout rules govern multi-head attention and cuBLAS/cuBLASLt throughput on consumer GPUs (`RTX 4060 Ti, sm_89 @ 2535 MHz, 32 MiB L2`):

1. **Head-Grouped L2 Swizzle for Multi-Head KV / Prefill Attention (`2.37x`):**
   - When `grid = (n_heads, n_tiles)` maps `head = blockIdx.x` (the fast-varying CTA wave axis), concurrent CTAs stream distinct heads' KV blocks simultaneously, thrashing a `32 MiB` L2 cache whenever total KV exceeds L2.
   - Swapping the grid mapping to `tile = blockIdx.x`, `head = blockIdx.y` (or grouping tiles within one KV head across consecutive CTAs) keeps all concurrent CTAs on the same head's KV slice in L2. On a `128 MiB` (`4x L2`) multi-head KV sweep, head-grouped swizzle drops latency from `3919.6 us` to `1656.5 us` (**`2.37x`**).

2. **`cuBLAS` `align1` Dimension Cliff (`1.51x - 2.58x`):**
   - Odd or non-16-byte-aligned output dimensions (or unaligned device pointers) force `cuBLAS` to abandon vectorized 128-bit epilogue/load kernels (`align8`/`align16`) and fall back to scalar `align1` GEMM kernels.
   - Measured on `sm_89`: `N = 129` suffers a **`2.58x`** slowdown versus aligned `N = 128/144`; padding `N = 257 -> 272` runs **`1.51x` faster** despite computing `+5.8%` more FLOPs. For odd `n x n x n` batched GEMMs, padding `ld` alone does not cure `align1` — pad the matrix dimension itself (`np = n + 1`, or `mult-16` for FP8 where both `M % 16 == 0` and `ld % 16 == 0` are required).

3. **`cuBLASLt` FP8 `C=nullptr` (`beta == 0`) & `32 B` `ld` Pad (plus `sm_89` `COMPUTE_16F` Polarity):**
   - **Non-null `C` Trap (`rc = 7`):** With `D = CUDA_R_8F_E4M3` and `C = CUDA_R_16F` at `beta = 0.0f`, passing a non-null `C` pointer passes `cublasLtMatmulAlgoGetHeuristic` (`status = 0, nret = 1`) yet fails at execution in `cublasLtMatmul` with `CUBLAS_STATUS_INVALID_VALUE (7)`. Passing `C = nullptr` executes cleanly (`0.452 ms`).
   - **Alignment & `32 B` `ld` Pad:** `N = 1208` (div-8, not div-16) fails with `CUBLAS_STATUS_NOT_SUPPORTED (15)`. At `N = 1200` (`16 B`-aligned, not `32 B`), padding `ld` from `1200` to `1216` (`32 B`-aligned) improves throughput **`-4.8%`** (`75.6 -> 79.4 TF/s`), outperforming over-padding to `1280` (`73.6 TF/s`).
   - **`sm_89` `COMPUTE_16F` Polarity:** On consumer Ada (`sm_89`, `R = 4.0` half-rate FP32-acc Tensor Cores), `CUBLAS_COMPUTE_16F` runs **`1.82x` faster** than `CUBLAS_COMPUTE_32F` (`71.5` vs `39.3 TF/s`), the exact opposite of datacenter `R = 2.0` Hopper/Ampere where `COMPUTE_32F` matches peak rate.

## Actionable Rule

1. Map multi-head attention prefill/KV grids with query tiles on the inner `blockIdx.x` axis and `kv_head` on `blockIdx.y` (or group contiguous `q_tile` slices per head) so co-scheduled CTAs share one KV head in L2.
2. Pad `cuBLAS` GEMM dimensions (`N`, `K`, `ld`) to at least `16 B` (`8` FP16 / `16` FP8) to avoid `align1` fallback cliffs, and pad FP8 `cuBLASLt` `ld` to a `32 B` multiple (`+16` on `1200 -> 1216`, avoiding wasteful `128 B` over-padding).
3. Always pass `C = nullptr` to `cublasLtMatmul` whenever `beta == 0` on FP8 outputs (`CUDA_R_8F_E4M3`), and benchmark `COMPUTE_16F` vs `COMPUTE_32F` per target SM ratio `R` instead of assuming datacenter polarity on consumer GPUs.

## Verification & Falsifier

- Measure `ncu` `lts__t_sector_hit_rate.pct` before and after head-grouped swizzling on `>= 2x L2` KV workloads; verify hit rate rises and wall latency drops.
- Assert `cublasLtMatmul(...) == CUBLAS_STATUS_SUCCESS` with `C = nullptr` at `beta = 0` and verify `32 B`-aligned `ld` beats unpadded `16 B` `ld` under clock-locked timing.

## Pitfalls

- Swizzling grids when total KV already fits inside `< 0.7 * L2` yields zero L2 benefit; apply head-grouped ordering cleanly as the default grid layout (`blockIdx.x = q_tile, blockIdx.y = kv_head`) since it costs zero extra registers.
- Using `COMPUTE_16F` blindly without checking overflow on long-`K` (`K >= 2048`) projections can saturate FP16 accumulators at `65504`; pair with precision verification or periodic FP32 promotion.
