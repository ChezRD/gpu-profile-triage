# `ozaki3-and-split-fp16-for-high-dynamic-range-recurrence`

- **Op:** `linear_attention.recurrent_state`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** When a recurrent state block exhibits extreme intra-block dynamic range (`>= 2^9` outlier ratio) where 2-slice `Ozaki-2` (`14b` mantissa) degrades `13x` (`3.89e-3` rel-L2, worse than `BF16`), switching to 3-slice `Ozaki-3` (`6x IMMA.S8`, `21b` -> `4.26e-5`) or block-scaled 3-pass split-FP16 (`3x HMMA`, `22b` -> `2.66e-7`) restores accuracy inside `<= 48 KB` SMEM.

## Mechanism & Math
Block-exponent `Ozaki-2` represents each block element as two signed `int8` slices (`[-127, 127]`, base `2^7`) scaled by a single shared block exponent, yielding `~14–15` effective mantissa bits via `3x IMMA.S8` (`hi*hi + 2^-7*(hi*lo + lo*hi)`). While superior to `BF16` (`7b` mantissa) on uniform-scale distributions, any single outlier in the block shifts the shared exponent up, sacrificing lower bits of every normal entry in that block:
- **Empirical probe:** Adding one `500.0` outlier (`~500x` std) causes `Ozaki-2` error to jump `13x` from `3.02e-4` to **`3.89e-3`** (worse than `BF16`'s `1.83e-3`!).
- **Stepping up precision when outliers exist:**
 1. **`Ozaki-3` (`3` int8 slices, `6x IMMA.S8`, ~21b mantissa):** Drops the outlier block error `91x` to **`4.26e-5`**, and cuts 100-step recurrent rollout drift `129x` (`5.64e-4 -> 4.38e-6`).
 2. **Block-scaled 3-pass split-FP16 (`3x HMMA.16816`, ~22b mantissa):** Scales rows/tiles by `2^(14 - e)` into FP16 `(hi, lo)` pairs (`hi = f16(x*sc); lo = f16(x*sc - hi)`) and runs `lo*hi + hi*lo + hi*hi`, achieving **`2.66e-7`** even with the `500.0` outlier while preserving `<= 48 KB` SMEM (`2 CTAs/SM`) — useful on architectures without fast `IMMA.S8` or when `3x HMMA` beats `6x IMMA` on register/SMEM budget (`32` regs/frag vs `3` `int8` slice arrays).

## Actionable Rule
1. Default quantized dense/state Tensor Core paths to `Ozaki-2` (`3x IMMA.S8`) only after verifying intra-block dynamic range `< 2^9` (`~512x`) on real activation/state traces.
2. When intra-block outlier ratios reach `>= 2^9` or multi-hundred-step recurrent drift exceeds `1e-4` rel-L2, either tighten exponent block granularity (e.g., per-row or per-32 K-slice instead of per-tile) or upgrade to **3-slice `Ozaki-3` (`6x IMMA.S8`)** / **block-scaled 3-pass split-FP16 (`3x HMMA`, `0` global FP16 intermediates)**.
3. Always validate multi-step rollout (`>= 100` steps) against an `FP64` reference before accepting a slice count.

## Verification & Falsifier
- Empirical measurement: Outlier `500.0` block rel-L2: `Ozaki-2 = 3.89e-3`, `Ozaki-3 = 4.26e-5`, `Split-FP16 = 2.66e-7`; 100-step rollout: `BF16 = 7.61e-3`, `Ozaki-2 = 5.64e-4`, `Ozaki-3 = 4.38e-6`.
- **Falsifier:** If `Ozaki-2` with finer per-row or per-`32`-element block exponents achieves `<= 1e-4` rel-L2 at lower cycle cost than `Ozaki-3`, keep `Ozaki-2`; never use `Ozaki-3` (`2x` IMMA ops) where `Ozaki-2` already passes long-horizon FP64 parity.

## Pitfalls
- Applying `Split-FP16` (`HMMA`) inside sub-5-bit weight dequant loops violates pure-INT weight rules; restrict `Split-FP16` strictly to high-dynamic-range FP32-emulation boundaries (`GDN` state/WY) where `Ozaki-2` fails and `SMEM <= 48 KB` prohibits full `FP32` tiles.
- Dropping `lo*lo` in `Ozaki-3` (`6` vs `9` products) is safe (`2^-14` floor), whereas forgetting `2^-14` shifts on `(0,2), (1,1), (2,0)` corrupts mantissa reconstruction.
