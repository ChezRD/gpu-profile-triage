# `inplace-i32-to-f32-imma-epilogue-and-zero-vram-q8-repack`

- **Op:** `gemm.prefill`
- **Bottleneck:** `memory-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Eliminate 3 separate VRAM scratch allocations in INT8/FP16 prefill & quantized inference at `+0 B` steady-state VRAM: (1) alias `float* Y` directly as `int32_t*` for `CUBLAS_COMPUTE_32I` (`beta == 0, ldy == N, N % 4 == 0`) and convert in-place via `int4 -> float4` (`469.4 GB/s RW, 0 errs, 0 B scratch` on `sm_89`), (2) widen FP16 GEMM outputs (`ldc = 2*N` halves) to FP32 **backward from row end** (`356.5 GB/s RW, 0 errs, 0 B scratch`), and (3) repack resident `Q8_0` matrices **in-place** into 16B-aligned split-plane SoA (`+0 MiB` VRAM vs `+1.2 GiB` duplicate copy).

## Mechanism & Math
1. **Zero-allocation in-place `int32_t -> float` epilogue aliasing:**
   - When using INT8 Tensor Core GEMM (`CUBLAS_COMPUTE_32I` / `IMMA.S8`) with `beta == 0`, contiguous output (`ldy == N`), and `N % 4 == 0`, an `int32_t` matrix and a `float` matrix have the **exact same byte size** (`4 B/elem`).
   - Instead of allocating a separate `M × N × 4 B` `int32_t` scratch buffer (`32–128 MiB` during long prefill), pass `reinterpret_cast<int32_t*>(Y)` directly as the GEMM output for `rows_main = M & ~15`, then run a single 16B-vectorized `int4 -> float4` epilogue kernel reading and overwriting the exact same address (`0` extra VRAM, `0` inter-thread races because every thread reads and writes its own disjoint 16-byte word).
   - Pair with an epoch-keyed sibling activation `X_i8` cache (reusing quantized activations across `Q/K/V` or `gate/up` sibling projections) and direct `Q8_0 -> row-int8` conversion (avoiding intermediate FP16 weight materialization).
2. **Zero-allocation backward in-place `FP16 -> FP32` row widening:**
   - On backends where `FP16 -> FP16` GEMM is much faster than `FP16 -> FP32` (e.g., `6.7×` faster on RDNA2 `rocBLAS` `HH` vs `HSS`), write the `M × N` FP16 output into the **first half** (`2*N` bytes) of each `4*N`-byte FP32 row (`ldc = 2 * ldy` half-elements).
   - Launch 1 CTA per row (`256` threads) sweeping tiles **backward from `N - 1` down to `0`**: every tile `[base .. base+255]` loads `uint16_t` halves (`[0..2*N-1]`), executes `__syncthreads()`, and writes `float`s (`[0..4*N-1]`), then `__syncthreads()` before moving left. Because for every index `c`, byte offset `4*c >= 2*c`, writing from right to left **never overwrites an unread FP16 element** (`0 B` extra VRAM, `0` data races).
3. **Zero-extra-VRAM in-place `Q8_0` split-plane repacking:**
   - Keeping a second planar-packed copy of all dense `Q8_0` matrices steals `~1.2 GiB` VRAM (`~490` MoE expert slots on 16–24 GB cards). Repacking each matrix **in-place** (using a tiny single-matrix scratch buffer reused sequentially across layers) into 16B-aligned `int8` + separate `fp16` scale planes yields `+0.0 MiB` steady-state VRAM overhead while unlocking `LDG.128` coalescing.

## Actionable Rule
1. Whenever a prefill GEMM produces `int32_t` accumulators with `beta == 0`, `ldy == N`, and `N % 4 == 0`, alias the final `float* Y` buffer directly as `int32_t*` and run an in-place `int4 -> float4` scale epilogue (`0 B` scratch).
2. Whenever a backend requires fast `FP16 -> FP16` GEMM feeding an FP32 downstream consumer, set `ldc = 2 * ldy` (in `half` units) into the FP32 output buffer and widen each row **backward** with 1 CTA/row + tile `__syncthreads()` (`0 B` scratch).
3. Repack dense `Q8_0` matrices into planar SoA **in-place** one matrix at a time rather than holding dual raw + planar copies in VRAM.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `M = 2,048, N = 4,096` = `32 MiB` output buffer, `50` iters):**
  - `k_inplace_i32_to_f32` (`int4 -> float4`, `0 B` extra VRAM): **`142.96 us` (`469.4 GB/s` effective RW)**, **`0` errors** across `8,388,608` elements.
  - `k_inplace_f16_to_f32_backward` (`1 CTA/row`, `256t`, `0 B` extra VRAM): **`141.19 us` (`356.5 GB/s` effective RW)**, **`0` errors** across `8,388,608` elements.
- **Falsifier:** In-place `int32_t -> float` aliasing CANNOT be used when `beta != 0` (the residual accumulation reads `float Y` before the GEMM finishes) or when `N % 4 != 0` (tail rows require a tiny `<16`-row scratch buffer); backward FP16 widening requires `1` CTA per row (never cross-CTA on the same row without global barriers!).

## Pitfalls
- In backward `FP16 -> FP32` widening, ALWAYS include **both** `__syncthreads()` inside the tile loop (one between reading `h_row[c]` and writing `f_row[c]` so thread `255`'s write doesn't clobber thread `128`'s unread half within the same tile, and one after the write before stepping `base -= 256`!).
- Do not forget to invalidate any pointer-keyed GEMM scratch caches when aliasing `Y` as `int32_t*`.
