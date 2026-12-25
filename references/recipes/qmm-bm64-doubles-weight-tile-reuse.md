---
id: qmm-bm64-doubles-weight-tile-reuse
op: gemm.projection
technique: bm64-tile-widening-for-q4-weight-reuse
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M4, 16 GiB)
regime: batched large-M image-token GEMM (M=1024, 2304; 3-D batched (1, M, K)), affine Q4 group_size=64, BF16 activations
verdict: WIN
effect: Raising affine Q4 GEMM tile BM from 32 to 64 halves global weight-tile traffic while keeping 16-lane MMA K-accumulation bit-exact (0.0 max diff), accelerating all 6 projection shapes 4.25-6.26% (-5.45% to -6.01% weighted) and cutting end-to-end diffusion latency 4.6-6.0%.
model-scope: diffusion transformer
preconditions: Affine Q4 quantized GEMM (transpose=true, group_size=64, bits=4) with large M divisible by BM=64, BK % 32 == 0, BN <= group_size/2 (32), fixed K-order FP32 MMA accumulation, and threadgroup memory (BM + BN) * (BK + 16 / sizeof(T)) * 2 fitting the GPU limit.
failure-modes: Shrinking BN to 16 wastes N lanes (3.3-42% slower); raising BM to 128 exceeds M4 threadgroup-memory efficiency and regresses 1.6-14.5%; applying to small-M (< 512) projections where tile divisibility or occupancy fails; omitting batched 3-D dispatch paths from bit-exact verification.
---

## Hardware & Mathematical Mechanism
In a transposed affine Q4 quantized GEMM (`bits = 4`, `group_size = 64`), the default tile `(BM=32, BN=32, BK=32)` dispatches `ceil(M / 32) * ceil(N / 32)` threadgroups, reloading and dequantizing every `BN x BK` weight tile once for every `32` activation rows.

Within the legal tile space (`BM in {32, 64, 128}` dividing `M`, `BK in {32, 64}`, `BN <= group_size / 2 = 32`), widening **`BM` from `32` to `64`** (`(BM=64, BN=32, BK=32)`):
1. **Halves weight memory traffic and dequantization work:** Halving threadgroup count along `M` lets each loaded/dequantized Q4 weight tile serve `64` rows instead of `32` (`2x` weight reuse) while activation reads stay constant.
2. **Preserves bit-exact FP32 accumulation:** Because the 16-lane hardware matrix-multiply-accumulate (MMA) instruction fixes reduction order along `K` independently of `(BM, BN, BK)`, changing `BM` does not alter a single rounding operation (`max_abs_diff = 0.0` across all 12 legal tiles x 6 projection shapes on both 2-D and 3-D `(1, M, K)` batched paths, yielding bit-exact RGB image outputs).
3. **Fits the threadgroup-memory envelope:**
   `SMEM_bytes = (BM + BN) * (BK + 16 / sizeof(T)) * 2`
   On M4, `(64, 32, 32)` fits comfortably without collapsing threadgroup occupancy, whereas `(128, 32, 32)` inflates threadgroup memory past the occupancy sweet spot.

Measured tile-space outcomes on M4 (`M = 1024, 2304`, attention Q/K/V/O + MLP gate/up/down):
- **`(BM=64, BN=32, BK=32)`:** `4.25%–6.26%` faster on 6/6 shapes (`-5.45%` to `-6.01%` time-weighted); end-to-end diffusion `-5.4%` to `-6.0%` (`512x512`) and `-4.6%` to `-5.0%` (`1024x576`); peak memory/swap flat.
- **`(BM=32, BN=32, BK=64)`:** `~ -1%`, inconsistent across shapes.
- **`BN = 16` (all 12 variants):** `3.3%–42%` slower (N-lane underutilization).
- **`BM = 128`:** `1.6%–14.5%` slower (threadgroup-memory occupancy cliff).
- **Control `(32, 32, 32)`:** matches stock within `+0.04%–+0.25%`.

## Actionable Rule
1. For large-`M` (`M >= 512`, `M % 64 == 0`) affine Q4 `group_size = 64` GEMMs on unified-memory GPUs with `BM = 32` defaults, select `(BM=64, BN=32, BK=32)` whenever `(BM + BN) * (BK + 16 / sizeof(T)) * 2` stays within the architecture's high-occupancy threadgroup-memory limit.
2. Always size `BM` against the explicit threadgroup-memory formula rather than assuming larger `BM` (e.g. `128`) monotonically improves weight reuse.
3. Keep small-`M` projections (`M < 512`, such as text or conditioning heads) on smaller `BM` tiles to avoid wave underutilization or padding waste.

## Verification & Falsifier
- **Bit-exact tile matrix:** Assert `max_abs_diff == 0.0` against the `(32, 32, 32)` baseline across both 2-D `(M, K)` and 3-D batched `(1, M, K)` dispatch paths (which often take separate kernel entry points).
- **Control-tile calibration:** Compile `(32, 32, 32)` through the exact same custom-kernel dispatch path and confirm within `<= 0.3%` of baseline to isolate true tile gain from dispatch/compiler differences.
- **JIT compile amortization check:** Measure one-time per-process shader compilation latency (`~6.3–7.3 ms`) to verify it is negligible relative to end-to-end multi-step compute savings.

## Pitfalls
- **Untested 3-D batch path:** Diffusion transformers routinely pass `(1, M, K)` tensors hitting a batched kernel variant; testing only 2-D `(M, K)` misses dispatch/stride bugs.
- **Cross-GPU extrapolation:** Threadgroup-memory limits differ across Apple Silicon and discrete GPU generations; recompute the occupancy cliff before changing `BM` on another chip.
- **Unamortized short runs:** If a runtime caches compiled custom shaders only in memory (not on disk), every fresh process pays `~6–7 ms` compilation overhead—negligible for 40-step diffusion, potentially visible for single-call micro-jobs.
