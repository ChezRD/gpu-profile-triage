# `moe-dynamic-evict-first-and-short-k-splitk-cutoff`

- **Op:** `gemm.projection`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Select `LDG.E.EF` (evict-first) dynamically by tile reuse (`evict_weights_first = (tokens_per_expert <= block_m)` for dense, `<= block_m / 2` for MoE) instead of binary `M=1`-only rules, disable Split-K/Stream-K when `M <= 16, K <= 5120` (reduction `~5 us` rivals the `~6 us` weight read), and disable `TMA` in favor of `cp.async` on `sm_120` for `M <= 16` or indexed MoE.

## Mechanism & Math
Static binary dispatch heuristics often leave `5–20%` bandwidth on the table across consumer `sm_80..sm_120` dense and MoE shapes:
1. **Dynamic `LDG.E.EF` (Evict-First) Polarity:**
   - Every weight tile is reused across $\lceil \text{tokens\_per\_expert} / \text{block\_m} \rceil$ M-tiles.
   - When `tokens_per_expert <= block_m` (dense) or `tokens_per_expert <= block_m / 2` (MoE, where routing skew leaves many experts under-filled), each weight chunk is streamed **at most once** — setting `LDG.E.EF` prevents cold weights from evicting hot activations, KV cache, and router tables from L2.
   - Conversely, once `tokens_per_expert > block_m`, multiple M-tiles reuse the same weight columns — `.EF` destroys L2 weight reuse and must be turned **OFF** (`LDG.E` allocate-normal).
2. **Short-K Split-K / Stream-K Overhead Cutoff:**
   - Splitting `K` across CTAs adds a pipeline refill plus a global reduction pass (~`5 us`), while streaming a `4096 × 4096` 4-bit weight matrix takes only ~`6 us`.
   - For `M <= 16, K <= 5120` (or `M <= 32, K <= 4096`), a single-wave data-parallel grid (`block_m = 8/16/32`, `block_n = 64/128`) beats Split-K/Stream-K even when some SMs stay idle; keep Split-K/Stream-K strictly for `K > 5120` where the tile duration hides reduction latency.
3. **`sm_120` Consumer Blackwell Small-M & MoE Rules:**
   - Disable `TMA` in favor of `cp.async` when `M <= 16` or for `INDEXED` MoE (TMA descriptor/barrier overhead exceeds savings on short irregular tiles).
   - Enable warp specialization (`use_warp_spec`) **only** when CTA warps are an exact multiple of complete 4-warp warpgroups; otherwise fall back to symmetric warps.

## Actionable Rule
1. Parameterize `evict_weights_first` on `tokens_per_expert <= block_m` (dense) and `tokens_per_expert <= block_m / 2` (MoE) rather than hardcoding `M == 1`.
2. Gate Split-K/Stream-K OFF for `M <= 16, K <= 5120` (verify against 1-wave data-parallel grid with `gpu_diag.py diff`).
3. On `sm_120`, keep `cp.async` active for `M <= 16` and indexed MoE; only enable `TMA` and warp-spec at larger batched M with full warpgroups.

## Pitfalls & Falsifiers
- **Uniform `tokens_per_expert` estimate under heavy MoE skew:** If top-1/top-2 hot experts receive `4×–8×` average `tokens_per_expert`, `M / num_experts` underestimates their reuse; use `max_tokens_per_expert` or per-group dispatch when routing is heavily Zipf-skewed (`route-sim` `skew_ratio < 0.4`).
- **Stream-K global spin-locks:** If deterministic bit-exactness or `ATOM == 0, RED == 0` is required, use deterministic 2-stage Split-K reduction instead of Stream-K atomic spin-locks.
