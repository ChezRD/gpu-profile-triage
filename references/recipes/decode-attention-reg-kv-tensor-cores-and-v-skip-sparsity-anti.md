# `decode-attention-reg-kv-tensor-cores-and-v-skip-sparsity-anti`

- **Op:** `attention.decode`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** At long context (`32K–260K`), running GQA (`R <= 8, D=128`) or MLA (`TILE=32`) split-K decode attention directly on Tensor Cores by streaming `K`/`V` straight from KV cache into registers (zero SMEM staging) reaches `776–846 GB/s` and `+22%` to `+64%` decode speed; conversely, attempting to skip `V` reads on 16-key blocks with tiny softmax weights is an `ANTI` pattern on diffuse long-context text (`0.0%` skippable blocks at `64K`).

## Mechanism & Math
1. **Direct register-KV Tensor Core split-K decode (`WIN` for GQA `R <= 8` & MLA):**
   - At `M=1` decode, a single KV head serves $R$ query heads (GQA) or a shared latent vector $c_t^{KV}$ (MLA). Scalar FMA kernels spend heavy instruction/register overhead looping over `R` heads or staging tiles through shared memory with CTA barriers.
   - Packing all $R \le 8$ query heads into Tensor Core `B`-operand registers once per split and streaming `16`-key runs of `K` and `V` directly from global KV cache into `A`-operand registers (`mma.m16n8k16` / `WMMA` `TILE=32`) eliminates shared-memory staging and inner-loop `BAR.SYNC`, fusing `16×8` score/value math into hardware MMA instructions while warps split the sequence length across SMs to saturate DRAM (`776–846 GB/s` on `sm_86`).
2. **Why naive block-level `V`-skipping fails on realistic long-context attention (`ANTI`):**
   - Block `V`-skip heuristics compute `S = Q K^T` for a `16`-key block and branch around loading `V` whenever the block's softmax mass $\sum_{j=1}^{16} p_j < \epsilon$ (e.g., `1e-5`).
   - On natural long-context text (`64K` tokens), global attention heads frequently exhibit diffuse tail distributions (attention sink on token 0 plus moderate logit spread $\sigma \approx 1.0..1.5$). Even if individual keys are small, the 16-key block sum rarely drops below safe accuracy thresholds — yielding **`0.0%` skipped blocks** while adding predicate branches, warp divergence, and extra register pressure to every single iteration.

## Actionable Rule
1. **Use split-K Tensor Core decode with register-resident `Q` and direct KV-to-register streaming** whenever `R <= 8` (GQA) or MLA latent dimension maps cleanly to `mma`/`WMMA` tiles (keeping `0 BAR.SYNC` in the KV scan loop and merging splits via warp-parallel Stage-2 reduction; in Pure-INT KV stacks use quantized `IMMA` with the same 1-read-KV / zero-SMEM-staging principle).
2. **Do NOT add conditional block `V`-skip branches blindly:** First profile the empirical 16-key block softmax-mass histogram (`sum(p_blk) < 1e-5` and `< 1e-4`) on real `32K–64K` natural-text prompts across all layers. Only implement conditional `V`-skip if measured skippability exceeds **`> 40%`** on target workloads AND end-to-end latency improves despite warp divergence; otherwise use explicit pre-filtered sparse indexing (e.g., coarse 1-bit/radix top-k page selection) that skips both `K` and `V` cleanly without per-block branches.

## Verification & Falsifier
- **Evidence:**
  - **Direct register-KV TC decode (`sm_86` 24 GB GPU):**
    - GQA (`R <= 8`, `D=128`, `65K` context): FP16 KV decode rose `63 -> 77 tok/s` (`+22.2%`, `846 GB/s`); FP8 KV rose `53 -> 84 tok/s` (`+58.5%`, `776 GB/s`), making FP8 KV faster than FP16 at depth.
    - MLA (`TILE=32` WMMA split-K + fused residual/RMSNorm/Q8, 2 GPUs): `8K` decode `96.7 -> 120.3 tok/s` (`+24.4%`); `260K` filled context `38.6 -> 63.5 tok/s` (**`+64.4%`**).
  - **Block `V`-skip failure (`64K` context):**
    - Empirical real `64K` natural-text run: **`0.0%`** of 16-key steps were skippable.
    - **Exact FP64 softmax verification (`L = 65,536`, `4,096` blocks of `16` keys + attention sink):**
      - Diffuse real-text regime (`σ = 1.0`, sink `+2.0`): `sum < 1e-4` = **`0.2%`**, `sum < 1e-5` = **`0.0%`**, `max < 1e-5` = **`0.0%`**.
      - Moderate spread (`σ = 1.5`, sink `+2.5`): `sum < 1e-4` = `9.4%`, `sum < 1e-5` = **`0.0%`**, `max < 1e-5` = **`0.3%`**.
      - Only strongly peaked synthetic/specialized heads (`σ = 3.0..5.0`, sink `+4..5`) reach `48.9%–96.2%` at `sum < 1e-5`.
- **Falsifier:** Measure `DRAM_BW_achieved / DRAM_BW_peak` on `32K+` decode (target `>= 80%`) and log the fraction of 16-key blocks with `sum(p_blk) < 1e-5` on real `64K` text. If skippability is `< 30%`, delete conditional `V`-skip branches and use contiguous streaming or upfront page-level sparse prefiltering.

## Pitfalls
- Validating `V`-skip on synthetic sharp-peak logits (`σ >= 4`) predicts `> 90%` savings that collapse to `0.0%` on real prose/code global attention heads.
- Launching split-K TC attention with `grid.x = n_q_heads` instead of `n_kv_heads` multiplies KV DRAM reads by $R$ and negates the Tensor Core bandwidth advantage.
