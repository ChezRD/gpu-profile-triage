# `nvfp4-mla-native-fp4-attention-and-selective-rope-residual`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Storing Multi-Head Latent Attention (`MLA`) KV caches in `NVFP4` (`E2M1` + `UE4M3` block-16) and running both `BMM1` (`QK^T`) and `BMM2` (`PV`) natively on Blackwell FP4 Tensor Cores halves KV bandwidth vs. FP8 without dequantization, **but** plain `NVFP4` across the RoPE positional slice (`k_pe`) inflates `softmax KL` to `3.47e-2`; adding a **selective 2nd `NVFP4` residual plane strictly on the `64` RoPE channels (`+11.1%` KV)** cuts `softmax KL` **`18.4×`** (`1.89e-3`), beating even **block-16 `FP8 E4M3` `k_pe`** at identical `+11.1%` bytes by **`1.86×`** while staying 100% native FP4 TC.

## Mechanism & Math
1. **Why MLA pairs naturally with native FP4 Tensor Core attention (`sm_100`/`sm_120`):**
   - MLA compresses keys and values into a single shared low-rank latent vector $c_t^{KV}$ (`D_nope = 512`) concatenated with a small decoupled RoPE positional key $k_t^{pe}$ (`D_rope = 64`), total `576` dims per token.
   - Quantizing the latent vector to `NVFP4` (`E2M1` with `UE4M3` scale per `16` elements = `0.5625 B/elem`) cuts KV cache capacity and decode DRAM reads nearly **`2×` vs. FP8** and **`3.5×` vs. FP16**. On Blackwell (`sm_100a`/`sm_120a`), executing both `QK^T` (`BMM1`) and `PV` (`BMM2`) directly on native FP4 Tensor Cores eliminates runtime FP4->FP8/BF16 dequantization overhead.
2. **Why decoupled RoPE (`k_pe`) breaks under single-plane 4-bit quantization:**
   - Decoupled RoPE carries high-amplitude low-frequency positional sinusoids concentrated in a tiny `64`-dim subspace (`11.1%` of the `576`-dim MLA cache).
   - Quantizing `k_pe` with a single `4`-bit `E2M1` plane introduces phase and amplitude errors across long relative distances (`theta = 10K..500K`), directly corrupting positional attention peaks even when the `512`-dim content latent $c_t^{KV}$ tolerates single-plane `NVFP4` cleanly.
3. **Why a 2nd `NVFP4` residual plane beats `FP8 E4M3` on `k_pe` at identical `+11.1%` KV bytes:**
   - Keeping a second `NVFP4` residual plane $r^{pe} = \mathrm{NVFP4}(k^{pe} - \hat{k}^{pe}_1)$ exclusively for the `64` RoPE dimensions yields ~`6.5` effective bits of local precision per `16`-element block (two `E2M1` codebooks with independent `UE4M3` scales), whereas `FP8 E4M3` provides only `3` explicit mantissa bits (`~4` effective bits) even with block-16 scaling.
   - Crucially, the 2nd `NVFP4` residual preserves uniform `NVFP4` block-16 memory alignment and executes on the **same native FP4 Tensor Core pipeline** (`<q_pe, k_pe_1> + <q_pe, r_pe>`) without mixed FP4/FP8 inner-loop dispatch.

## Actionable Rule
1. **Never quantize MLA `k_pe` (RoPE slice) to single-plane `4`-bit without residual protection:** Pair single-plane `NVFP4` on `c_KV` (`D_nope = 512`) with a **selective 2nd `NVFP4` residual plane on `k_pe`** (`+11.1%` KV bytes) — it outperforms `FP8 E4M3` `k_pe` (even block-16 FP8!) at identical memory cost and approaches `BF16 k_pe` accuracy at `2.7×` smaller overhead (`+11.1%` vs `+29.6%`).
2. **Execute both `BMM1` and `BMM2` in native FP4 on Blackwell (`sm_100a`/`sm_120a`)** rather than dequantizing `NVFP4` KV back to FP8/BF16 in SMEM/registers; on pre-Blackwell GPUs without native FP4 TC (`sm_80..sm_89`), use integer `IMMA` quantized KV (`k5v5`/`k4v4` or `q8_0`) instead.
3. **Gate FP4 MLA KV on long-context (`16K–32K+`, `theta = 500K`) needle-in-a-haystack and `2K`-token KL**, specifically stressing positional retrieval where `k_pe` errors surface.

## Verification & Falsifier
- **Multi-regime exact FP64 verification with real RoPE (`D_nope = 512, D_rope = 64`, `E2M1 + UE4M3` block-16, exact `FP8 E4M3` & `BF16`):**
  - **`L = 4,096, theta = 10,000, rope_amp = 3.5×`:**
    - `Plain NVFP4 (+0.0% KV)`: `RMSE = 0.1390`, `KL = 1.10e-2`, `out_relL2 = 0.1689`.
    - `NVFP4 + FP8 per-tensor (+9.9% KV)`: `RMSE = 0.0672`, `KL = 2.44e-3`, `out_relL2 = 0.0801`.
    - **`NVFP4 + 2nd NVFP4 residual (+11.1% KV)`:** **`RMSE = 0.0586`, `KL = 1.72e-3`, `out_relL2 = 0.0583`** (matches `BF16` `KL = 1.64e-3` at `2.7×` smaller overhead).
  - **`L = 16,384, theta = 500,000, rope_amp = 4.5×` (equal-byte FP8 vs 2nd-NVFP4 comparison):**
    - `Plain NVFP4 (+0.0% KV)`: `RMSE = 0.2158`, `KL = 3.47e-2`.
    - `NVFP4 + FP8 E4M3 per-tensor (+9.9% KV)`: `RMSE = 0.0815`, `KL = 4.44e-3`.
    - `NVFP4 + FP8 E4M3 per-tok(64) (+10.5% KV)` / `block-16 (+11.1% KV)`: `RMSE = 0.0749`, `KL = 3.51e-3`.
    - **`NVFP4 + 2nd NVFP4 residual (+11.1% KV)`:** **`RMSE = 0.0608`, `KL = 1.89e-3`** (**`18.4×` lower KL vs plain NVFP4**, **`1.86×` lower KL vs block-16 FP8 at identical `+11.1%` bytes**, vs `BF16 +29.6%` `KL = 1.65e-3`).
- **Falsifier:** Measure `16K–32K+` long-context positional retrieval accuracy and `2K` decode KL with and without the selective `k_pe` residual plane; if single-plane `NVFP4` already passes accuracy gates on a specific model (rare for RoPE hybrids), drop the `11.1%` residual plane.

## Pitfalls
- Testing `NVFP4` MLA only on short prompts (`<= 256` tokens) misses RoPE phase drift that ruins long-context retrieval at `16K–128K`.
- Storing `k_pe` in `FP8` or `FP16` while keeping `c_KV` in `NVFP4` not only loses `1.86×` KL vs 2nd `NVFP4` residual at identical bytes, but also forces mixed-format scalar/HMMA/QMMA math inside the inner `BMM1` loop.
