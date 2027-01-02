# `vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap`

- **Op:** `cuda.kernel`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Row-strided `float4`/`uint4` 16B casts fault with `misaligned address` whenever `leading_dim_bytes % 16 != 0` even on 256B-aligned allocations, while uninitialized sub-warp `__shfl_down_sync(0xFFFFFFFF)` slots silently return `0.0` for all-negative `max` reductions.

## Mechanism & Math
1. **16-byte stride alignment trap:** `cudaMalloc` guarantees `>= 256 B` base-pointer alignment, so row 0 is 16B-aligned. However, row `r` sits at `base + r * ld * sizeof(T)`. Whenever `(ld * sizeof(T)) % 16 != 0` (e.g., `K=1025` FP32 or `K=1026` FP16), odd rows land on 4B/8B boundaries and hardware `LDG.E.128`/`STG.E.128`/`cp.async.16` raises `CUDA_ERROR_MISALIGNED_ADDRESS` (or passes spuriously only when `-O3` dead-code-eliminates `.yzw` components!).
2. **Sub-warp `0xFFFFFFFF` reduction trap:** In a 2-stage block reduction where `num_warps = blockDim.x / 32 < 32` (e.g., `8` warps for `256` threads) write to `smem[0..num_warps-1]`, warp 0 reading `smem[lid]` and calling `__shfl_down_sync(0xffffffffu, m, off)` reads uninitialized/zeroed `smem[num_warps..31]`. For `sum`, `0.0f` is the additive identity so the bug hides; for **`max` over all-negative logits**, `0.0f > -5.0f` silently corrupts the maximum to `0.0f`!
3. **Softmax boundary padding trap:** Padding out-of-bounds logits with `0.0f` instead of `-INFINITY` adds $\exp(0) = 1.0$ per padded element to the softmax denominator, silently shrinking all valid probabilities.

## Actionable Rule
1. Guard all `16 B` vector casts (`float4`/`uint4`/`cp.async.16`) with `(((uintptr_t)base | ((uintptr_t)ld * sizeof(T))) & 15u) == 0u` and fall back to `4 B`/scalar loads for unaligned strides or row tails.
2. In warp-0 cross-warp reductions, always initialize out-of-range lanes to the **exact algebraic identity**: `float m = (lid < num_warps) ? smem[lid] : IDENTITY;` (`0.0f` for sum, `-INFINITY` for max, `+INFINITY` for min).
3. Pad softmax/attention out-of-bounds elements with `-INFINITY` (and guard all-masked rows against `0/0` NaN).
4. Test every kernel on prime/non-power-of-two shapes (`N=1, 33, 257, 1025`), all-negative `max` inputs, and non-contiguous strides under `compute-sanitizer --tool memcheck,racecheck,synccheck`.

## Verification & Falsifier
- **Empirical probe:**
 - `bad_max_reduce` on `[-5.00 .. -7.55]` (`256` threads, `0xffffffff` mask) returned **`0.0000`** vs **`-5.0000`** (`good_identity`).
 - `unsafe_float4_row(K=1025)` with 256B-aligned `cudaMalloc` failed with `misaligned address` (`Invalid __global__ read of size 16 bytes` at `0x1000ce01604`).
- **Falsifier:** If `K` is statically verified `K % (16 / sizeof(T)) == 0` AND `base % 16 == 0` at every call site, `16 B` loads are unconditionally safe.

## Pitfalls
- Checking only `(uintptr_t)ptr % 16 == 0` on row 0 or testing only power-of-two shapes (`128, 256, 1024`) completely misses both stride-misalignment crashes and partial-tile `-inf` padding bugs.
