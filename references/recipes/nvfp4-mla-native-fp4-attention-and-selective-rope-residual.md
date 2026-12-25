# `nvfp4-mla-native-fp4-attention-and-selective-rope-residual`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Storing Multi-Head Latent Attention (`MLA`) KV caches in `NVFP4` (`E2M1` + `UE4M3` block-16) and running both `BMM1` (`QK^T`) and `BMM2` (`PV`) natively on Blackwell FP4 Tensor Cores halves KV bandwidth vs. FP8 without dequantization, **but** plain `NVFP4` across the RoPE positional slice (`k_pe`) inflates attention `softmax KL` to `4.7e-2`; adding a **selective secondary FP4 residual strictly on the `64` RoPE channels** (`+11.1%` KV bytes) cuts logit RMSE **`6.4×`** and `softmax KL` **`68.3×`**.

## Mechanism & Math
1. **Why MLA pairs naturally with native FP4 Tensor Core attention (`sm_100`/`sm_120`):**
   - MLA compresses keys and values into a single shared low-rank latent vector $c_t^{KV}$ (`D_nope = 512`) concatenated with a small decoupled RoPE positional key $k_t^{pe}$ (`D_rope = 64`), total `576` dims per token.
   - Quantizing the latent vector to `NVFP4` (`E2M1` with `UE4M3` scale per `16` elements = `0.5625 B/elem`) cuts KV cache capacity and decode DRAM reads nearly **`2×` vs. FP8** and **`3.5×` vs. FP16**. On Blackwell (`sm_100a`/`sm_120a`), executing both `QK^T` (`BMM1`) and `PV` (`BMM2`) directly on native FP4 Tensor Cores eliminates runtime FP4->FP8/BF16 dequantization overhead.
2. **Why decoupled RoPE (`k_pe`) breaks under single-plane 4-bit quantization:**
   - Decoupled RoPE carries high-amplitude low-frequency positional sinusoids concentrated in a tiny `64`-dim subspace (`11.1%` of the `576`-dim MLA cache).
   - Quantizing `k_pe` with a single `4`-bit `E2M1` plane introduces phase and amplitude errors across long relative distances, directly corrupting positional attention peaks even when the `512`-dim content latent $c_t^{KV}$ tolerates single-plane `NVFP4` cleanly.
3. **Selective secondary FP4 residual compensation (`+11.1%` KV, `68×` lower KL):**
   - Keeping a second `NVFP4` residual plane $r^{pe} = \mathrm{NVFP4}(k^{pe} - \hat{k}^{pe}_1)$ **exclusively for the `64` RoPE dimensions** preserves uniform `NVFP4` block-16 memory alignment and native FP4 Tensor Core execution (`<q_pe, k_pe_1> + <q_pe, r_pe>`), adding only `11.1%` KV memory while restoring near-FP8 positional accuracy.

## Actionable Rule
1. **Never quantize MLA `k_pe` (RoPE slice) to single-plane `4`-bit without residual or higher-precision protection:** Pair single-plane `NVFP4` on `c_KV` (`D_nope = 512`) with either a **selective 2nd `NVFP4` residual plane on `k_pe`** (for unified native FP4 TC BMM on Blackwell) or FP8/BF16 storage for the tiny `k_pe` slice (`+11–22%` total KV).
2. **Execute both `BMM1` and `BMM2` in native FP4 on Blackwell (`sm_100a`/`sm_120a`)** rather than dequantizing `NVFP4` KV back to FP8/BF16 in SMEM/registers; on pre-Blackwell GPUs without native FP4 TC (`sm_80..sm_89`), use integer `IMMA` quantized KV (`k5v5`/`k4v4` or `q8_0`) instead.
3. **Gate FP4 MLA KV on long-context (`32K+`) needle-in-a-haystack and `2K`-token KL**, specifically stressing positional retrieval where `k_pe` errors surface.

## Verification & Falsifier
- **Evidence (exact IEEE-754 simulation, `L = 4,096`, `D_nope = 512`, `D_rope = 64` with `4.5×` low-freq RoPE channels, `E2M1 + UE4M3` block-16):**
  - `Plain NVFP4 (nope + rope, +0.0% KV)`: `logit_RMSE = 0.2369`, `softmax_KL = 4.715e-02`.
  - **`NVFP4 + selective 2nd FP4 residual on RoPE k_pe (+11.1% KV)`:** **`logit_RMSE = 0.0369`** (**`6.4×` lower**), **`softmax_KL = 6.900e-04`** (**`68.3×` lower KL**).
- **Falsifier:** Measure `32K+` long-context positional retrieval accuracy and `2K` decode KL with and without the selective `k_pe` residual plane; if single-plane `NVFP4` already passes accuracy gates on a specific model (rare for RoPE hybrids), drop the `11.1%` residual plane.

## Pitfalls
- Testing `NVFP4` MLA only on short prompts (`<= 256` tokens) misses RoPE phase drift that ruins long-context retrieval at `32K–128K`.
- Quantizing `k_pe` to FP16 while keeping `c_KV` in `NVFP4` forces mixed-format scalar/HMMA math inside the inner `BMM1` loop unless the kernel fuses a unified FP4 residual dot product cleanly.
