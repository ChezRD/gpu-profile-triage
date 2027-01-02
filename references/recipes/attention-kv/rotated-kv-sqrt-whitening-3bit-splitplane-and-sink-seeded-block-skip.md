# `rotated-kv-sqrt-whitening-3bit-splitplane-and-sink-seeded-block-skip`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** In sub-4-bit rotated KV caches (`K4V2`/`K3V2`/`K2V2`), soft `sqrt`-whitening (`sigma_eff = var^{1/4}`) folded once per block into the rotated query (`H(sigma_eff * s * q)/sqrt(D)`) cuts softmax KL **`2.89x–3.06x`** vs no whitening and **`1.23x–1.24x`** vs full `1/sigma` whitening (`0` extra per-token ops), while `3`-bit split-plane (`2b u32 + 1b u16`) cuts L1TEX load sectors **`6.0x`** (`1.23x` fewer SM cycles on `sm_89`); conversely, post-quant `norm_match` (`r/rms(recon)`) degrades 2-bit `K`/`V` MSE, and Cauchy-Schwarz block-skip (`q*mu + kappa*||q*sigma||`) skips `0.0%–1.6%` on diffuse text (`sink <= 6 nat`) and only pays off (`22%–32%` skip at `relL2 < 1e-3`) on strong learned sinks (`>= 10–12 nat`) with `sink`-seeded `out.max` in every Split-K partition.

## Mechanism & Math
1. **Per-Block Soft `sqrt`-Whitening with Query-Side Diagonal Folding (`WIN`):**
   - Real LLM Keys and Values combine static per-channel means `mu` (removed before FWHT per `kv-hadamard-rotation-requires-k-mean-removal-first`) with strongly heterogeneous channel standard deviations `sigma_c` (some outlier channels `6x` wider, some quiet channels `0.04x` narrow).
   - Dividing by **full** `sigma_c` before FWHT amplifies quantization noise when multiplying back by `sigma_c` on channels with large query components or tiny variance. Dividing instead by **`sigma_eff = sqrt(max(sigma_c, 1e-4)) = var^{1/4}`** equalizes extreme outlier channels without over-amplifying quiet ones.
   - **Zero per-token decode overhead:** Because `sigma_eff` and `mu_K` are stored once per `128`-token block, the attention kernel folds them into `Q` **once per block**:
     - `q_mean = dot(q, mu_K)`
     - `q_rot = FWHT_D(sigma_eff * signs * q) / sqrt(D)`
     - Each token's logit is then a pure rotated-domain inner product: `ATT_SCALE * (q_mean + k_scale * dot(k_hat, q_rot))`.
2. **Why `norm_match` (`scale = r_raw / rms(k_recon)`) Is Mixed (`CONDITIONAL` / `ANTI` at 2-bit):**
   - Lloyd-Max scalar quantization shrinks expected energy (`E[q^2] < E[v^2]`). Rescaling `tok_sc` by `r_raw / rms(q)` preserves token L2 norm at `0` extra bytes, giving a tiny `~2–3%` softmax KL improvement on `3–4`-bit `K`, **but** exceeds the MMSE-optimal scalar `<v, q>/||q||^2` — slightly worsening `out_relL2` on `2`-bit `V` (`0.0532 -> 0.0539`) and worsening *both* `KL` and `out_relL2` on `2`-bit `K` (`3.00e-2 -> 3.02e-2`).
3. **3-Bit Bit-Plane Split Packing (`2b low u32 + 1b high u16`) for 4-Token-per-Lane KV (`WIN` for L1TEX):**
   - Packing 4 tokens x 4 elements of `3`-bit codes as a contiguous 48-bit (`6 B/lane`) stream forces `6x LDG.E.U8` byte loads (`12.58M` L1TEX sectors on `67.1 MB`).
   - Splitting each 3-bit code `[b2 b1 b0]` across 4 tokens per lane into **`128 B` of aligned `uint32_t` (2-bit low plane, `1 B/tok`) + `64 B` of aligned `uint16_t` (1-bit high nibble, `4 b/tok`)** keeps exact `3.0` bpe (`192 B`/group) while replacing `6x LDG.E.U8` with `1x LDG.32 + 1x LDG.U16` (**`6.0x` fewer L1TEX load sectors**, `1.23x` fewer SM cycles).
4. **Sink-Seeded Cauchy-Schwarz Block-Skip & Flat `anc_node` Tree-Verify Indexing (`CONDITIONAL`):**
   - Using per-block `(mu_K, sigma_K)` statistics without touching the `128`-token K/V payload, an upper bound `upper = ATT_SCALE * (q*mu_K + kappa * ||q * sigma_K||_2) / ln(2)` can skip an entire block whenever `upper < out.max - delta_log2` (guarded by `dist >= rel_cap` and `min_recent_blks`).
   - **Critical Split-K seeding rule:** Without seeding `out.max[h] = sink_logit[h] * log2(e)` in every split (`1..N-1`), non-zero splits start at `-inf` and barely skip (`9.5%` vs `31.7%`). Even **with** seeding, diffuse/moderate text (`sink <= 6 nat`) yields `0.0%–1.6%` skips (matching `decode-attention-reg-kv-tensor-cores-and-v-skip-sparsity-anti`), and aggressive thresholds (`kappa = 2.0, delta = 8`) collapse accuracy (`KL = 7.28, relL2 = 0.414`).
   - For speculative tree verification, a flat `anc_node[node][depth]` (`16 x 16` `uint8_t`) table lets a unified attention kernel map `pos >= start_pos` via `slot = start_pos + anc_node[node][pos - start_pos]` with `visible = start_pos + depth[node] + 1` — zero 2D attention mask and zero wasted KV reads on non-ancestor branches.

## Actionable Rule
1. **Prefer `sqrt`-whitening (`var^{1/4}`) folded into `Q` once per block** (after `mu_K` subtraction and `4`-token FP16 sink retention) over both unwhitened and full `1/sigma` rotated sub-4-bit KV.
2. **Disable `norm_match` (`r_raw / rms(recon)`) on 2-bit `K` and 2-bit `V`**; if tested on 3–4-bit `K`, gate strictly on both `softmax_KL` and `out_relL2`.
3. **Store 3-bit KV in warp-aligned `2b u32 + 1b u16` split-planes** to eliminate `6x` byte-wide L1TEX sector amplification.
4. **Gate Cauchy-Schwarz block-skip strictly on models with strong learned sinks (`>= 10–12 nat`) and measured skip rate `>= 25%`** using `sink`-seeded `out.max` in every Split-K partition and conservative bounds (`kappa >= 3.0, delta_log2 >= 12..16`).

## Verification & Falsifier
- **Exact FP64 KV accuracy probe (`L = 2,048`, `D = 128`, `blk = 128`, `4` FP16 sinks, `6` `6x` outlier channels + `16` `0.04x` quiet channels, `32` queries):**
  - `K4V2`: `none` (`KL = 7.33e-3, relL2 = 0.0727`) -> `full 1/sigma` (`KL = 2.97e-3, relL2 = 0.0638`) -> **`sqrt` (`KL = 2.39e-3` = `3.06x` vs none / `1.24x` vs full, `relL2 = 0.0532`)**.
  - `K3V2`: `none` (`KL = 2.65e-2, relL2 = 0.0822`) -> `full` (`KL = 1.08e-2, relL2 = 0.0705`) -> **`sqrt` (`KL = 8.80e-3` = `3.01x` vs none / `1.23x` vs full, `relL2 = 0.0579`)**.
  - `K2V2`: `none` (`KL = 8.67e-2, relL2 = 0.1115`) -> `full` (`KL = 3.70e-2, relL2 = 0.0773`) -> **`sqrt` (`KL = 3.00e-2` = `2.89x` vs none / `1.23x` vs full, `relL2 = 0.0703`)**; enabling `norm_match` regressed `K2V2` (`KL = 3.02e-2, relL2 = 0.0713`).
- **Calibrated FP64 block-skip probe (`L = 8,192`, `63` sealed `128`-tok blocks, `8` splits):**
  - Diffuse (`sigma = 1.0, sink = 3 nat`) & moderate (`sigma = 1.5, sink = 6 nat`): `0.0%–1.6%` skipped across `kappa in {2, 3}, delta in {8, 12, 16}` (no-op).
  - Strong sink (`sigma = 1.5, sink = 10 nat`): unsafe `kappa = 2, delta = 8` skipped `87.3%` but destroyed output (`KL = 7.28, relL2 = 0.414`); safe `kappa = 3, delta = 12` skipped `1.6%`.
  - Peaked retrieval (`sigma = 2.0, sink = 12 nat`, clustered drift `1.5`): `unseeded` skipped `9.5%` vs **`sink`-seeded `31.7%` (`3.3x` more skips, `relL2 = 9.22e-4`, `KL = 1.72e-2`)** at `kappa = 3.0, delta = 12.0`, and `22.2%` (`relL2 = 5.01e-4`) at `kappa = 2.0, delta = 16.0`.
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, NCU `67.1 MB` 3-bit KV unpack, `0.0` parity diff):**
  - Packed 12-bit (`6x LDG.E.U8`): `12,582,900` L1TEX sectors, `810,495` SM cycles (`326.0 us`).
  - **Split-plane `2b u32 + 1b u16` (`1x LDG.32 + 1x LDG.U16`):** **`2,097,150` L1TEX sectors (`6.0x` lower)**, **`659,750` SM cycles (`1.23x` fewer)**, `325.0 us` (`90.3%` DRAM).
- **Falsifier:** Measure per-head skip ratio and post-softmax `KL`/`relL2` across real `8K–64K` prompts; if skip rate under `relL2 < 1e-3` is `< 25%`, strip the block-skip branch and keep contiguous streaming.

## Pitfalls
- **Ignoring `use_sqrt_whiten` in the block-skip norm:** When `stats` stores `sigma_eff = sqrt(sigma_K)`, the true standard deviation for Cauchy-Schwarz is `sigma_eff^2` (not `sigma_eff`) — forgetting to square it underestimates the upper bound and silently drops relevant blocks!
- **Skipping recent or relative-bias blocks:** Never evaluate block-skip on blocks within `rel_cap` (where additive relative bias can lift logits above `q*mu_K + kappa*||q*sigma_K||`) or within `min_recent_blks` of the current token.
