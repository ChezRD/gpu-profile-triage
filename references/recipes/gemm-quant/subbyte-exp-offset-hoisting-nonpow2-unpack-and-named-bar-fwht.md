# `subbyte-exp-offset-hoisting-nonpow2-unpack-and-named-bar-fwht`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Four register-level quantization/rotation optimizations: (1) hoist `2^kExpOffset` dequant exponent bias out of the K-loop into group scales or epilogue (`0` per-weight scaling multiplies); (2) stitch cross-word `3/5/6/7`-bit non-power-of-two weights in 1 `lop3_and_or` + shift; (3) keep 3-bit-mantissa `M3BFloat16` intermediate scales for exact power-of-two FP8 token scaling (`448 = 1.75 * 2^8`); (4) run multi-tile CTA FWHT with per-tile named `bar.sync (tile+1), kLanes` (`kTiles < 16`) instead of CTA-wide `__syncthreads()`.

## Mechanism & Math
1. **Compile-Time Exponent-Offset Hoisting (`0` Per-Weight Rescale in K-Loop):**
   - Fast bit-manipulation dequantizers (e.g., sub-byte `FP4`/`FP6`/`INT` -> `FP16`/`BF16`/`FP8`) naturally produce values shifted by a fixed power-of-two exponent offset `2^(-kExpOffset)` relative to IEEE-754 bias.
   - Rather than multiplying every unpacked weight by `2^kExpOffset` inside the K-loop, compute `total_offset` at compile time, construct `2^k` in 1 constant (`(kExpOffset + bias) << mantissa_bits`), and push the entire offset onto **group scales** (`offset.y`, as long as max scaled value stays below `BF16` max `2^128`) or the **epilogue** (`offset.x`).
2. **Cross-Word `3 / 5 / 6 / 7`-Bit Unpacking (`1 LOP3` + Shift):**
   - For dense non-power-of-two bitwidths (`kTotalBits ∈ {3, 5, 6, 7}`, padded lane width `kPadded = 4` or `8`, `kPadBits = kPadded - kTotalBits`), values straddling adjacent 32-bit words `val1`, `val2` reconstruct branchlessly via:
     `lop3_and_or(val2, right_mask, (val1 & left_mask) >> kPadBits)` (RTL) or `lop3_and_or(val1, left_mask, (val2 & right_mask) << kPadBits)` (LTR), avoiding bit-serial extraction loops in `Q3_K`/`Q5_K`/`Q6_K`/`K5V5`.
3. **Exact Power-of-Two Token Scaling via `M3BFloat16`:**
   - For two-pass `DynamicGroup(E4M3) + DynamicToken` quantization, `448 = 1.75 * 2^8` depends only on the exponent and whether the top 3 mantissa bits exceed `1.75` (`(scale & 0x7F) > 0x60` -> `exponent += 1`). Note BF16 ties-to-even rounding: live `sm_89` verification (`nvcc 13.5`) confirms `447.0f` and `449.0f` both round to BF16 `0x43E0` (mantissa `0x60`, so `(bf16 & 0x7F) > 0x60` is `false` for `449.0f` and only turns `true` at `>= 450.0f` unless comparing raw FP32 mantissa bits `(f32_bits & 0x7FFFFFu) > 0x600000u`). Storing compact 3-mantissa-bit scales (`M3BFloat16`) derives exact power-of-two token scales in 3 integer ops without FP32 division.
4. **Multi-Tile Register + Named-Barrier FWHT (`bar.sync 1..15`):**
   - Run stages `0..log2(kValuesPerLane)-1` purely in registers (`lo + hi`, `lo - hi`), stages up to `32` lanes via `__shfl_xor_sync` (`fmaf(val, sign, other)`), and for `kLanes > 32` with multiple tiles per CTA (`1 < kTiles < 16`) synchronize each tile independently via `asm volatile("bar.sync %0, %1;" :: "r"(tile + 1), "r"(kLanes) : "memory")` instead of stalling all warps on `__syncthreads()`.

## Actionable Rule
1. Never multiply unpacked weights by a constant power-of-two dequant bias inside the GEMM K-loop — hoist `2^kExpOffset` into group-scale loads or the epilogue (checking `BF16`/`FP16` overflow headrooms at compile time).
2. Use single-`lop3` cross-word stitching for `3/5/6/7`-bit dense packs and `bar.sync (tile + 1), kLanes` for multi-tile CTA Hadamard rotations (`1 < kTiles < 16`, reserving barrier `0` for `__syncthreads()`).

## Pitfalls & Falsifiers
- **Named barrier ID ceiling (`0..15`):** Hardware provides only 16 named barriers per CTA (`0` is `__syncthreads()`), so per-tile named barriers require `kTiles < 16` (`bar_id = tile + 1 ∈ 1..15`); fall back to `__syncthreads()` when `kTiles >= 16`.
- **`FP16` exponent headroom:** `FP16` has only `2^15` max range; cap mainloop `offset.x <= 15 - kBits + 1` and push remaining `kExpOffset` to the FP32 epilogue to prevent `Inf` overflow.
