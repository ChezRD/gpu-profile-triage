# `nvcc-template-local-shared-bloat-and-byval-param-batching`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Four `sm_89 @ 2535 MHz`-verified compiler/launch layout rules: hoisting function-local `__shared__` out of 6 templated `__device__` helpers cuts static SMEM **`6×`** (`6,144 -> 1,024 B`, **`1 -> 2 CTA/SM`** @ 46 KiB), passing uniform `804 B` index structs by value beats H2D+ptr **`1.88×`** (`F16Runs 56×` **`1.59×`**), contiguous `VAL8=1` exception arrays beat scattered `VAL8=0` **`21.00×`**, and `ballot+popc` shared queues lose to padded `HZ1` on short bitstreams (**`0.85×`**).

## Mechanism & Math
1. **Per-instantiation static `__shared__` bloat in `nvcc`:**
   - Inside a dispatcher (`switch (mode)`) calling `template <int M> __device__ void phase(...)`, `nvcc`/`ptxas` assigns **separate non-overlapping static `__shared__` slots** to every template instantiation even when branches are mutually exclusive and separated by `__syncthreads()`. Hoisting the array to one file-scope `__shared__` (or passing an `extern __shared__` slice) forces reuse across all instantiations.
2. **By-value constant-memory parameter batching (`c[0x0]`):**
   - Packing small warp-uniform index lists (`struct { int count; int ids[200]; }`, `804 B`) or scatter-convert descriptors (`F16Runs`, `64` runs = `1,024 B`) **by value** eliminates `cudaMalloc`, separate descriptor H2D copies, and per-run kernel launches. Because induction variables `i` / `blockIdx.y` are warp-uniform, `c[0x0]` broadcasts via `ULDC` without divergent `LDC` replay.
3. **Contiguous (`VAL8=1`) vs scattered (`VAL8=0`) exception lists:**
   - In fixed-exponent compressed weight formats (`~2%` outliers), omitting a parallel `uint8_t exc_val[]` array to save `0.9%` VRAM forces random gathers `lo[row * K + col]`, destroying coalescing and adding a **`21×`** penalty on the exception pass.
4. **Short variable-rate bitstreams (`HZ1` vs `HZ2` vs `ballot+popc` queue):**
   - Replacing padded columns with a warp-shared `__ballot_sync + __popc` word queue adds lookahead synchronization overhead that loses to simple padded columns (`HZ1`) on short streams (`64` symbols/lane). Zero-`__brev` dual-LUT `HZ2` removes all `BREV` instructions (`7 -> 0`, `-4%` vs `HZ2_brev` on long streams).

## Actionable Rule
1. Never declare non-`extern` static `__shared__` arrays inside templated `__device__` helpers that are instantiated multiple times in one `__global__`; hoist them to a single file-scope `__shared__` buffer or pass an `extern __shared__` slice (safe when serialized by CTA barriers).
2. Pass small warp-uniform index lists (`<= 1 KiB`) and multi-buffer scatter descriptors (`F16Runs`) by value in kernel arguments instead of allocating/copying device metadata arrays.
3. Always store outlier/exception payloads contiguously (`VAL8=1`) instead of scattering back into the dense base plane (`VAL8=0`).
4. Keep short variable-rate bitstream slices on padded columns (`HZ1`); avoid warp-shared `ballot+popc` queues on short streams.

## Verification & Falsifier
- **Silicon + SASS (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - Template `__shared__` (6 instantiations of `uint32_t[256]`, `46 KiB` dyn SMEM): `local = 6,144 B` (**`occ@46K = 1 CTA/SM`**) -> **`hoisted = 1,024 B` (`occ@46K = 2 CTA/SM`, `-5,120 B`)**.
  - By-value `804 B` uniform param (per launch, 100×): `h2d+ptr = 0.0053 ms`, `resident_ptr = 0.0035 ms`, **`byval = 0.0028 ms` (`1.88×` vs `h2d+ptr`)**.
  - `F16Runs` `56×` scatter-convert (`~8 MiB`): `sep = 1.076 ms` -> **`batched_byval = 0.677 ms` (`1.59×`)**.
  - `fx` exception pass (`16K × 4K`, `2%` exc): `VAL8=0_scatter = 0.536 ms` -> **`VAL8=1_contig = 0.026 ms` (`21.00×`)**.
  - `HZ` decoder (`SHORT`, `64` syms/lane, `48 MiB`): `HZ1 = 0.278 ms (448 insts)`, `HZ2_brev = 0.292 ms (0.95×, BREV=7)`, `HZ2_nobrev = 0.296 ms (0.94×, BREV=0)`, **`queue_ballot = 0.326 ms (0.85×)`**.
  - `HZ` decoder (`LONG`, `1024` syms/lane, `33 MiB`): `HZ1 = 0.330 ms`, `HZ2_brev = 0.423 ms (0.78×)`, **`HZ2_nobrev = 0.406 ms (0.81×, BREV=0)`**, `queue_ballot = 0.395 ms (0.83×)`. *(Caveat: synthetic test used fixed `max_w`, isolating decoder overhead without measuring bidirectional byte-packing savings.)*
- **Falsifier:** Indexing a by-value `struct` array with a lane-varying (`threadIdx.x`) index triggers divergent `LDC c[0x0][R*]` serialization (caught by `audit_sass.py`).

## Pitfalls
- Checking only `sizeof(lut)` (`1,024 B`) in source misses `nvcc`'s `6×` static SMEM duplication; always verify `cudaFuncGetAttributes(&a).sharedSizeBytes`.
- Leaving `VAL8=0` scattered exception gathers in compressed weight formats saves `< 1%` VRAM while multiplying exception-pass latency `21×`.
