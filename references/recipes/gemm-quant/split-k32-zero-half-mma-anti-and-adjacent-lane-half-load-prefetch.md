# `split-k32-zero-half-mma-anti-and-adjacent-lane-half-load-prefetch`

- **Op:** `gemm.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Splitting `K=16` scale groups (`Q6_K`, `NVFP4`, `IQ1_M`) by issuing `2× mma.m16n8k32` with half-zeroed operands (`ANTI`) wastes **`2.30×`** Tensor Core time (`253.24` vs `110.31 us`) and `+8` regs (`33` vs `25`) compared to `2× native mma.m16n8k16` on `sm_89`; separately, adjacent-lane 16B half-load + `__shfl_xor_sync(..., 1)` cuts K-quant prefetch registers **`-25%` (`64 -> 48` regs)** — apply ONLY when crossing a spill/occupancy boundary (`0.85×` slower when registers aren't tight), while 4-op IEEE-754 `UE8M0` bit-split + `E4M3` sign-XOR matches `frexpf` bit-for-bit (`0` diffs, `1.07×` faster).

## Mechanism & Math
1. **`ANTI`: Half-zeroed `2× mma.m16n8k32` vs native `2× mma.m16n8k16`:**
   - Formats with `scale_stride == 16` (`Q6_K`, `NVFP4`, `IQ1_M`) cannot apply a single FP32 scale across `K=32`. A tempting shortcut is to keep an `m16n8k32` pipeline and issue two `mma.m16n8k32` instructions per 32-element block — zeroing the upper half (`a2=a3=b1=0`) on the first and the lower half (`a0=a1=b0=0`) on the second.
   - On Ampere/Ada (`sm_80..sm_89`), `mma.m16n8k32` takes `2×` the Tensor Core cycles of `mma.m16n8k16` regardless of zero operands! Issuing two half-zeroed `m16n8k32` instructions burns **twice the TC cycles (`2.30×` slower)** and **8 extra registers** vs two native `mma.m16n8k16` instructions!
2. **`CONDITIONAL`: Adjacent-lane 16B half-load + `SHFL.BFLY 1` expand for K-quant prefetch:**
   - In `Q4_K`/`Q5_K` superblocks, adjacent lanes (`uj = lane & 1`) decode low vs high nibbles of the **same** 32-byte `qs` block. Having each lane prefetch only its own 16-byte half (`qs[bi*2 + uj]`) and swap halves via `4× __shfl_xor_sync(0xffffffffu, ..., 1)` right before unpack cuts live prefetch registers by **`-16` regs (`64 -> 48`)**.
   - **Crossover rule:** When a kernel is *already* below its register cap (`<= 64` regs, `0 B` spills), the `4× SHFL` LSU overhead slows inner loops by `~15%` (`26.36 -> 31.09 us`). Use it strictly when those `-16` regs prevent `STL`/`LDL` spills or drop a kernel across an occupancy cliff (`> 128 -> <= 128` or `> 80 -> <= 80` regs)!
3. **`WIN`: 4-op branchless `UE8M0` scale split + 4-lane `E4M3` sign-XOR (`sm_89+`):**
   - When transcoding block-quantized weights (`Q8_0`/`IQ4_NL`/`IQ3_S`) into `MXFP8`/`E4M3`, split any FP32 scale `d` into its exact IEEE-754 exponent byte `ue8m0 = (u >> 23) & 0xFF` and normalized mantissa `m = __uint_as_float((u & 0x807FFFFFu) | 0x3F800000u)` in `[1.0, 2.0)` without `frexpf`/`log2f`, convert 4 magnitudes via native `sm_89` `cvt.rn.satfinite.e4m3x2.f32`, and apply 4 sign bits via `packed ^ (((s4&1)<<7)|((s4&2)<<14)|((s4&4)<<21)|((s4&8)<<28))`.

## Actionable Rule
1. **Never** emulate `K=16` scale splitting with half-zeroed `mma.m16n8k32` on `sm_80..89`; always emit native `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` (`2.30×` faster, `-8` regs).
2. Apply adjacent-lane 16B half-load + `SHFL.BFLY 1` K-quant prefetch **only** when `ptxas-matrix` shows spills (`STACK > 0`) or occupancy-tier drops (`> 80` / `> 128` regs), never on already-clean `<= 64`-reg streaming kernels.
3. Use 4-op IEEE-754 bit-split + `E4M3` sign-XOR for one-pass `Q* -> MXFP8/E4M3` transcoding (`0` diffs vs `frexpf`).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `272 CTAs`, `50` iters):**
  - `k_mma_k16_vs_k32zero` (`2,048` inner iters): `2× m16n8k32 (zero-half)` = `253.24 us` (`33` regs) vs `2× native m16n8k16` = **`110.31 us` (`2.30×` faster, `25` regs)**.
  - `k_kquant_prefetch` (`32 MiB`, `4`-stage prefetch): `full 32B` = `26.36 us` (`64` regs) vs `half 16B + SHFL.BFLY 1` = `31.09 us` (`0.85×`, **`48` regs = `-16` regs / `-25%`**).
  - `k_ue8m0_e4m3_transcode` (`4M` blocks, native `cvt.rn.satfinite.e4m3x2.f32`): `frexpf` = `272.06 us` vs 4-op bit-split + sign-XOR = **`255.45 us` (`1.07×`, `0` fp8 diffs, `0` ue8m0 diffs)**.
- **Falsifier:** On `sm_120a`, `m16n8k16` carries the same `weight_x2 = 2` cost as `m16n8k32` (and native `OMMA.SF` `K=64` handles `NVFP4`/`MXFP4` directly), so check `isa_ladder.toml` per rung rather than assuming `2×` `k16` speedup on Blackwell.

## Pitfalls
- IEEE-754 `UE8M0` bit-split assumes `d` is a positive normal finite float (`d >= 1.18e-38f`); clamp `d == 0.0f` to `ue8m0 = 0, mant = 0.0f` so zero-scale blocks do not produce `mant = 1.0f`!
- Avoid per-tensor FP8 `E4M3` dense GEMM on narrow `N <= 256` or high-dynamic-range weights where `E4M3`'s 3-bit mantissa causes logit drift (`IMMA.S8` `CUBLAS_COMPUTE_32I` gives higher accuracy and equal/better throughput on `sm_89`).
