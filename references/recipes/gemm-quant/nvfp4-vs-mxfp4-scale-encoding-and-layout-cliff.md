# `nvfp4-vs-mxfp4-scale-encoding-and-layout-cliff`

- **Op:** `gemm.projection`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** MXFP4 (block-32 UE8M0, 6.25% scale overhead) and NVFP4 (block-16 E4M3FN + FP32 tensor scale, 12.5% overhead) are non-interchangeable: NVFP4 cuts outlier-heavy rel-L2 1.76x (0.0952 vs 0.1671), while replacing NVFP4's E4M3FN with UE8M0 degrades error 1.36x and PTX ue4m3 is a distinct 7-bit format.

## Mechanism & Math
Two 4-bit block-scaled `E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) formats differ in granularity, scale representation, and hardware MMA instruction kind:
- **MXFP4:** 1 `UE8M0` pure-exponent scale ($2^{e - 127}$, 8 bits) per **32** `E2M1` elements (`16 B` packed). Scale overhead = $1 / 16 = \mathbf{6.25\%}$ of packed data. Maps to `kind::mxf4.block_scale` (or `mxf8f6f4`).
- **NVFP4:** 1 `E4M3` (`e4m3fn`, 4 exp + 3 mantissa bits) block scale per **16** `E2M1` elements (`8 B` packed) plus an optional `FP32` tensor-level scale. Scale overhead = $1 / 8 = \mathbf{12.5\%}$ of packed data (excluding padding). Maps to `kind::mxf4nvf4.block_scale`.
**Three silent traps:** (1) `UE8M0` rounds every block scale up to a power of 2, wasting up to 2x dynamic range inside a 16- or 32-element group vs `E4M3FN`'s 3 mantissa bits (`+36%` to `+76%` higher rel-L2 under outliers); (2) PTX `ue4m3` (7-bit unsigned format in PTX 9.3 §5.2.3) is **not** identical to `e4m3fn` or `e4m3fnuz`; (3) block-scaled MMA on `sm_100a`/`sm_120a` requires hardware-permuted, 128-row-aligned scale-factor tensors (`LayoutSFA`/`LayoutSFB`) in TMEM/registers — row-major scale indexing or MoE ragged token offsets not rounded to 128-token scale-factor boundaries silently misaligns scales.

## Actionable Rule
1. Keep **MXFP4** (`B32 UE8M0`, `6.25%` overhead) and **NVFP4** (`B16 E4M3FN + F32`, `12.5%` overhead) strictly separate in both weight packing and MMA descriptor selection (`kind::mxf4` vs `kind::mxf4nvf4`); never convert NVFP4 `E4M3` scales to `UE8M0`.
2. On `sm_61..sm_89`, execute `NVFP4` (`K=16`) via exact `IMMA.16816.S8` (or quality-gated `Macro-128` SMEM LUT) and `MXFP4` (`K=32`) via `PRMT` exponent-shift `IMMA.16832.S8`; on `sm_100a`/`sm_120a`, use native `OMMA.SF`/`UTCOMMA` (`K=64`) with canonical permuted 128-row scale layouts.
3. For MoE ragged contiguous grouped GEMMs (`sm_100a`), avoid per-group TMA tensormap updates on uniform-shape weights (`A`/`SFA`) by indexing contiguous expert slabs, updating tensormaps only for variable-length activations (`B`/`SFB`) padded to scale-factor alignment.

## Verification & Falsifier
- **FP64 parity simulation (verified empirically):**
 - `NVFP4 (B16 E4M3FN + F32)`: rel-L2 = **`0.09518`** (`1.76x` tighter than `MXFP4`).
 - `MXFP4 (B32 UE8M0)`: rel-L2 = **`0.16706`**.
 - `B16 UE8M0`-corrupted NVFP4: rel-L2 = **`0.12928`** (`1.36x` worse than true `NVFP4`).
- **Falsifier:** Differential check against FP64 reference immediately exposes `E4M3` vs `UE8M0` scale mismatch (`> 30%` rel-L2 jump) or non-permuted `SFA/SFB` stride errors.

## Pitfalls
- Applying `K=32` `IMMA` across two adjacent `K=16` NVFP4 scale blocks without per-16 scale folding breaks accuracy parity.
