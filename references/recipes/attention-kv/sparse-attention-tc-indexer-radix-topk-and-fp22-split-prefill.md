# `sparse-attention-tc-indexer-radix-topk-and-fp22-split-prefill`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replacing scalar sparse-attention pooling/top-k selection with `mma.sync` indexer scoring + SMEM radix top-k (`23.5x-127x`) and dense FP16/FP32 prompt GEMMs with split-precision FP22 `3x HMMA` (`75x` tighter rel-L2 than FP16, `KL=0`) removes the 8K prefill cliff (`2.26x` end-to-end).

## Mechanism & Math
Long-context (`2K–8K`) prefill on hybrid linear + sparse-attention models suffers a quadratic or scalar collapse when dense prompt projections, sparse-attention indexers, and top-k selection fall off Tensor Cores:
1. **Sparse-Attention Indexer & Radix Top-K:** Computing sparse key-block relevance scores via `mma.sync.m16n8k16` (`qsa_pool` parallelized: `20.6 -> 0.47 ms`, **44×**) paired with an SMEM bit/radix top-k selector (`qsa_select`: `26.1 -> 0.21 ms` **127×** at 2K, `142.9 -> 6.07 ms` **23.5×** at 8K) feeds a single-sync `mma.sync` union-of-pools sparse attention kernel (`749.5 -> 192.3 ms` at 8K, **3.90×**).
2. **Split-Precision FP22 Dense Prompt GEMM:** Standard FP16 `HMMA.16816.F32` suffers `~11`-bit input truncation (`rel_L2 ~ 2.6e-4`, `max_abs ~ 8.2e-2` with outliers), perturbing MoE router gates, whereas FP32 SIMT `FFMA` lacks Tensor Core throughput. Splitting `float` inputs into `(hi, lo)` 16-bit limbs ($x \approx x_{\text{hi}} + x_{\text{lo}}$, `~22` mantissa bits) and issuing **3 `HMMA.16816.F32`** ops ($A_{\text{hi}} B_{\text{hi}}$, $A_{\text{hi}} B_{\text{lo}}$, $A_{\text{lo}} B_{\text{hi}}$) with L2 output-block grouping cuts dense prefill GEMM latency (`330.2 -> 257.1 ms` at 2K, `1,321 -> 1,000 ms` at 8K) at **`KL = 0`**.

## Actionable Rule
1. Profile prefill by operator family (`gemm_group`, `dense_gemm`, `gdn`, `sparse_pool`, `sparse_select`, `attn`) at both `2K` and `8K`; eliminate any scalar `top-k` or non-TC indexer before tuning GEMMs.
2. When dense prompt projections require `> FP16` precision to keep MoE routing `KL = 0`, use 3-HMMA split-precision FP22 (`hi + lo` 16-bit limbs in `uint16_t`/`uint32_t` SMEM) + L2 output-block grouping instead of falling back to SIMT FP32.

## Verification & Falsifier
- **Empirical probe:** Compiled `probe_fp22_split_mma_kernel` cleanly (`40 regs`, `0 B stack`, `0 spills`, `3 × HMMA.16816.F32`); on `K=2048` with `64×` outliers vs FP64, FP22 achieved `rel_L2 = 3.454e-6` and `max_abs = 1.465e-3` vs FP16's `rel_L2 = 2.592e-4` (**75× tighter**) and `max_abs = 8.233e-2` (**56× tighter**).
- **2-pass 13-bit radix Top-K silicon probe (`sm_89 @ 2535 MHz`, `131K` elems, `k = 2048`):** Replacing 4-pass 8-bit MSB radix select (`hist[256]`) with a 13-bit MSB pass (`hist[8192] = 32 KiB`, overwritten **in-place** by `cand[4096]` `uint2` pairs on Pass 2 + parallel binary-search merge, total **`42,128 B` SMEM**) cuts latency **`1.91×`** (**`0.275 -> 0.144 ms`**, `REG:22`, `STACK:0` vs `REG:14`).
- **Falsifier:** Verify router top-k index parity (`KL = 0`, `0` routing flips) and confirm `ncu` shows `HMMA.16816.F32` active on dense GEMM + indexer kernels.

## Pitfalls
- Fixing only `gemm_group` MoE kernels while leaving scalar `qsa_select` (`143 ms`) and non-TC sparse attention (`750 ms`) untouched, which leaves an 8K throughput cliff.
- Dropping the third cross-term (`A_lo * B_hi`) in FP22 or forgetting `uint16_t`/`uint32_t` packed SMEM staging.
