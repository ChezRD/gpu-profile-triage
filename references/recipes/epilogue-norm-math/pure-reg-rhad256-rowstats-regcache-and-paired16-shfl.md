---
id: pure-reg-rhad256-rowstats-regcache-and-paired16-shfl
op: rmsnorm
technique: pure-reg-rhad256-rowstats-regcache-paired16-shfl
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (CUDA, sm_80-sm_120a)
regime: memory-bandwidth-bound row normalization, randomized Hadamard rotation, quantization, and 16-bit warp reductions
verdict: WIN
effect: Pure-register RHad256 (`0x8777788878887888ULL`, 28 regs, 0 B SMEM) reaches 249.0 GB/s vs 231.0 GB/s SMEM FWHT (1.078x) and cuts 50x-outlier quant rel-L2 9.67x (4.006e-2 -> 4.143e-3); uint4 row-stats reg-cache (C<=512) speeds 2-pass stats 1.073x (32 -> 27 regs); paired 16-bit XOR shuffles speed half/int16 reductions 1.924x (131.4 -> 68.3 us).
model-scope: any transformer or attention/norm pipeline using block-256 Hadamard rotation, small-C row statistics, or 16-bit warp reductions
preconditions: block size 256 (8 elements per lane across 32-lane warp) for RHad256; hidden dimension C <= 512 with 16-byte row alignment for uint4 register caching; two independent 16-bit values per lane for paired XOR shuffles
failure-modes: running FP16 WHT on subnormal rows (mx < 1e-2f) loses 8/10 subnormal inputs unless prescaled in FP32 first; spilling >8 registers/lane for C > 512 erases the register-cache win
---

## Hardware & Mathematical Mechanism

Row-wise normalization, Hadamard outlier suppression, and warp reductions on consumer GPUs are limited by SMEM barrier overhead, redundant DRAM passes, and LSU warp-shuffle throughput:

1. **Pure-Register Randomized Hadamard-256 (`RHad256`, `0 B` SMEM):**
   - Each lane of a 32-thread warp loads 8 contiguous floats (`2 x float4`) covering a full 256-element block.
   - Apply a deterministic 64-bit bent-function sign pattern (`constexpr uint64_t BENT = 0x8777788878887888ULL;`, flipping sign when `(BENT >> ((lane * 2 + (i >> 2)) & 63)) & 1ULL`), execute the 3 local radix-2 butterfly stages across `v[0..7]` in registers, then execute the 5 cross-lane stages (`s = 1, 2, 4, 8, 16`) with `__shfl_xor_sync(0xFFFFFFFFu, v[i], s)` and `sign = (lane & s) ? -1.0f : 1.0f`, scaling once by `1 / 16` (`0.0625f`) before unsigned bit-max `REDUX.MAX` quantization.
   - Measured on `sm_89 @ 2535 MHz`: `28` registers, `0 B` SMEM, **`249.0 GB/s`** vs `243.9 GB/s` plain quant and `231.0 GB/s` SMEM FWHT (**`1.078x`** over SMEM FWHT), while cutting quantization `rel-L2` on a `50x` channel outlier by **`9.67x`** (`4.006e-2 -> 4.143e-3`).
   - **Subnormal `half2` FP16 WHT Guard (`* 0.0625h` Collapse):** Executing WHT butterflies and the `* 0.0625h` (`1/16`) normalization directly in `half2` flushes **`8/10`** subnormal FP16 inputs (`0x0001..0x000a`) to exact zero; either run butterflies in FP32 (matching `RHad256` above) or prescale in FP32 whenever row `mx < 1e-2f` before entering `half2` butterflies (`8/10 -> 0/10` collapsed rows).

2. **Scalar `uint4` Register-Cached Two-Pass Row Statistics (`C <= 512`):**
   - For `C <= 512` FP16/BF16 rows (`<= 1024 B/row`, 1 warp per row), loading the entire row once into 2 `uint4` registers per lane (`16` half elements/lane) eliminates the second global read during variance computation after the warp mean reduction.
   - Measured on `sm_89 @ 2535 MHz` (`C = 512`): **`1.073x`** faster with fewer registers (`32 -> 27` regs) because address state is not kept live across two passes.

3. **Paired 16-Bit Warp XOR Shuffles (`1.924x`):**
   - Packing two independent 16-bit lanes (`half2` / `nv_bfloat162` / `int16x2`) into a single `uint32_t` cuts `__shfl_xor_sync` LSU instruction count in half, reducing a 5-stage butterfly reduction from `131.4 us` to `68.3 us` (**`1.924x`**) on `sm_89`.

## Actionable Rule

1. For 256-element randomized Hadamard rotation + quantization, use pure-register warp `RHad256` (`0x8777788878887888ULL`, `8` floats/lane, `0 B` SMEM) instead of SMEM-staged FWHT; guard low-magnitude FP16 rows (`mx < 1e-2f`) with FP32 prescaling before butterflies.
2. For two-pass row statistics (`LayerNorm` / `RMSNorm` / variance) at `C <= 512` (`<= 16` half elements/lane), cache the loaded `uint4` vectors in registers across the mean and variance passes instead of rereading global memory or staging in SMEM.
3. Whenever reducing two independent 16-bit accumulators across a warp, pack them into one `uint32_t` before `__shfl_xor_sync` to halve LSU shuffle traffic.

## Verification & Falsifier

- Verify `RHad256` orthogonality ($H^T H = I$) and quantization `rel-L2` against FP64 reference on synthetic `50x` outlier rows and subnormal FP16 rows (`0x0001..0x000a`, `0/10` zeros).
- Check `ptxas-matrix` for `0 B` stack, `0 B` SMEM, and `<= 32` registers on both `RHad256` and `rowStats` reg-cache kernels; verify clock-locked speedup over SMEM FWHT and two-pass global reads.

## Pitfalls

- Extending the `uint4` register cache beyond `C = 512` (`> 2` `uint4` per lane) raises register pressure past 64 regs/thread and can trigger local spills; fall back to two-pass streaming or SMEM for `C > 512`.
- Using `fmaxf` inside the post-`RHad256` scale reduction silently drops `NaN`; use unsigned bit-max `(__float_as_uint(v) & 0x7FFFFFFFu)` + `__reduce_max_sync`.
