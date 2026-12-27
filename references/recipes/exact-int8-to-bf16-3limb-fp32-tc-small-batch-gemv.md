# `exact-int8-to-bf16-3limb-fp32-tc-small-batch-gemv`

- **Op:** `gemm.decode`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Every signed `int8` (`[-128, 127]`) converts bit-exactly into `BF16` with zero rounding (`(__float_as_uint((float)a) >> 16) | (__float_as_uint((float)b) & 0xFFFF0000u)`, verified **`0 / 65,536` errors**); pairing it with a lossless 24-bit **3-limb `FP32 -> 3×BF16`** activation split on `mma.m16n8k16.f32.bf16` delivers **`2.23e-6` rel-L2 (`532×` tighter than `Q8_1` activation quant `1.19e-3`)** on heavy-tailed `50×` outlier activations for small-batch (`T = 3..8`) quantized decode/verify!

## Mechanism & Math
1. **Lossless `int8x2 -> bf16x2` bit-packing:**
   - Every integer in `[-128, 127]` requires at most 7 mantissa bits beyond the leading `1`, so its IEEE-754 FP32 representation has **16 exact zero low bits** `[15:0]`.
   - Packing two signed bytes `(a, b)` into one `uint32_t` `bf16x2` register needs zero rounding or shift-masking beyond:
     ```cpp
     uint32_t pk = (__float_as_uint((float)a) >> 16) | (__float_as_uint((float)b) & 0xFFFF0000u);
     ```
2. **Exact 24-bit 3-limb FP32 activation decomposition (`u = u_h + u_m + u_l`):**
   - For heavy-tailed activations (e.g. `1%` channels at `50×` sigma, where per-block `Q8_1` quant loses `> 1e-3` rel-L2 and explodes KL divergence), split each FP32 activation into 3 exact BF16 limbs covering all 24 mantissa bits:
     ```cpp
     nv_bfloat16 bh = __float2bfloat16(u);
     float r1 = u - __bfloat162float(bh);
     nv_bfloat16 bm = __float2bfloat16(r1);
     nv_bfloat16 bl = __float2bfloat16(r1 - __bfloat162float(bm));
     ```
3. **Per-block scaled split-accumulator `m16n8k16.f32.bf16` (`T = 3..8`, `K % 64 == 0`):**
   - Keep each `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` strictly inside one 32-column weight scale block, issuing 1 `hi` MMA (`w * x_h -> ph`) and 2 `lo` MMAs (`w * x_m + w * x_l -> pl`), then applying the block weight scale `da` once per 32 columns via `__fmaf_rn(da, ph, hi)` / `__fmaf_rn(da, pl, lo)` before summing `hi + lo` in the epilogue.
   - At `T = 1..2`, fall back to direct FP32 FMA with streaming `ld.global.nc.L1::no_allocate.v2.u32` (since Tensor Core `N = 8` pads `6..7` dead columns).

## Actionable Rule
- When `Q8_1` activation quantization degrades quality on outlier-heavy layers (e.g., down-projection or speculative verify `T = 3..8` on `Q8_0` weights), switch activations to exact 3-limb `BF16` and weights to zero-rounding `int8x2 -> bf16x2` bit-packing on `mma.m16n8k16.f32.bf16` rather than falling back to slow scalar FP32 FMA loops.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Exhaustive `int8x2 -> bf16x2` bit-pack across all `256 × 256 = 65,536` `(a, b)` pairs: **`0 / 65,536` errors**.
  - Heavy-tailed dot product (`K = 4096`, `1%` channels at `50×` outlier magnitude) vs FP64 reference:
    - `Q8_1` activation quant (`dp4a`/`IMMA.S8`): `rel-L2 = 1.186e-3`.
    - Exact `int8 -> bf16` + 3-limb `FP32 -> 3×BF16` MMA: **`rel-L2 = 2.227e-6` (`532×` tighter!)**.
- **Falsifier:** On well-behaved (post-FWHT / outlier-free) layers or large compute-bound prefill (`T >= 64`), 3× BF16 MMA costs `3×` the Tensor Core cycles of 1-limb `IMMA.S8` (`6×` lower peak TOPS on `sm_89`), so reserve 3-limb BF16 strictly for memory-bound small-batch `T = 3..8` or proven outlier-sensitive layers.

## Pitfalls
- Remember to mask the upper halfword `(__float_as_uint((float)b) & 0xFFFF0000u)` — even though integer floats have zeros in `[15:0]`, keeping the mask explicit prevents compiler assumptions from breaking if extended to non-integer inputs.
- Never fold `lo` into `hi` inside the inner K-loop before applying per-block scale `da`; keeping separate `(hi, lo)` FP32 accumulators preserves low-limb precision across long `K`.
