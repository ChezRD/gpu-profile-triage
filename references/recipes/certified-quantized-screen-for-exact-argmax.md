---
id: certified-quantized-screen-for-exact-argmax
op: gemm.lm_head
technique: certified-quantized-branch-and-bound-argmax
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (80-core, ~1.1 TB/s)
regime: greedy decode and greedy speculative verification (M=2-3 rows), large unquantized vocab projection (V=201,024 x H=2,304, BF16 926 MB)
verdict: CONDITIONAL
effect: Screening with an affine Q8_g64 copy (507 MB) + rigorous L1 error certificate cuts head-chain latency 2.14x (1092.5 -> 510.5 us) with exact bitwise-identical argmax (median 1 survivor, max 25, 0 certificate failures) and 1.64-2.27% e2e decode TPOT reduction.
model-scope: decoders with large unquantized output projections whose sole consumer is greedy argmax
preconditions: Argmax is the only consumer of logits; unquantized output head is DRAM-bandwidth-bound; extra memory exists for a Q8 copy + per-group error table (~0.55x head size); epilogue monotonicity/thresholds can be tabulated; survivor recheck reuses the exact production per-row reduction kernel.
failure-modes: Q4 quantization error bounds are too loose (~27 logits, 58-63% fallback rate at K=4096); assuming smooth epilogues like softcap tanh are monotone in BF16; mismatching NaN or tie-breaking semantics vs the reference argmax; omitting a full-pass fallback on certificate failure.
---

## Hardware & Mathematical Mechanism

When `lm_head` (`V x H` in `BF16`, `926 MB`) feeds exclusively into `argmax`, computing all `V` exact logits wastes `~50%` of memory bandwidth on rows far below the maximum. A two-stage certified branch-and-bound screen cuts DRAM reads nearly in half while guaranteeing exact argmax identity by mathematical construction:

1. **Quantized lower/upper bound pass (`Q8_g64`, `506.6 MB`, `466 us` at `1.09 TB/s`):**
   At load time, precompute the per-row, per-group maximum weight quantization error `E_{i,g} = max_{j in g} |W_{i,j} - dequant(W_{i,j})|` (rounded up toward `+inf`). At runtime, compute group L1 norms `||x_g||_1` once per token row and evaluate for every vocab row `i`:
   ```text
   y_hat_i = dot(dequant(W_i), x)
   delta_i = sum_g E_{i,g} * ||x_g||_1 + eps_fp32_accum
   LB_i    = y_hat_i - delta_i
   UB_i    = y_hat_i + delta_i
   ```
   Any row `i` with `UB_i < max_k LB_k` is provably incapable of winning `argmax` and is eliminated.
2. **Exact epilogue threshold mapping:** Because floating-point epilogues such as `softcap(z) = 30 * tanh(z / 30)` are **not** strictly monotone over all `BF16` bit patterns (exhibiting 8 decreasing steps at `|z| >= 236` due to rounding/transcendental approximation), map the pruning threshold through a precomputed per-BF16-pattern threshold table rather than assuming monotonicity.
3. **Exact survivor recheck:** Gather only the `S` surviving weight rows (`S <= K`) and run the **exact same per-row BF16 reduction kernel** as the unscreened path so surviving logits are bitwise identical. If `S == 0`, `S > K`, or any bound is non-finite, fall back to the full `BF16` pass.

Why bit-width is decisive (observed across real decoder rows with median `||x||_1 = 7,722`, range `3,713..9,916`):

| Screen Format | Median Bound `delta_i` | Median / Max Survivors | Fallback Rate |
| --- | --- | --- | --- |
| `Q4_g64` | `~27` logits | `26,937` / `>4,096` | `58-63%` at `K=4,096` (unusable) |
| `Q8_g64` | `2.36` logits | `1` / `25` | `0%` at `K=64` (exact on `45,290` real + `3,418` near-tie rows) |

## Actionable Rule

1. Census real hidden-state rows before implementing: measure `||x||_1`, top-1 vs top-2 logit margins, and survivor counts across candidate bit-widths. Abort if `Q8` cannot certify `>99.9%` of rows within a small cap `K` (e.g., `K <= 64`).
2. Exhaustively probe the epilogue over all `65,536` `BF16` bit patterns for monotonicity anomalies and probe the reference argmax for exact NaN-precedence and tie-breaking rules (e.g., first NaN wins, smallest index breaks ties).
3. Reuse the identical per-row reduction kernel on gathered survivors, keep the fast path free of host synchronization, and maintain a device-side fallback counter.

## Verification & Falsifier

- Validate exact token identity against the full unquantized pass on both natural decode trajectories and adversarially constructed near-ties (perturbing `x` along `W_a - W_b` of the top-2 rows until the margin approaches `0`).
- Measure isolated head-chain latency (`1092.5 -> 510.5 us`) and DRAM bytes read (`926 -> 507 MB`) via GPU counters.
- Falsifier: if `||x||_1` grows relative to logit gaps (e.g., poorly scaled final norm or flat distributions), survivor count spikes past `K` and fallbacks negate the bandwidth savings.

## Pitfalls

- Inapplicable to temperature sampling, top-k/top-p, or logprob return modes that require the full logit distribution.
- Recomputing survivors with a different GEMV reduction tree introduces ULP drift that breaks exact tie parity.
- Do not use an uncertified FP8/Q8 top-K screen when exact greedy equivalence is required; without an L1 error certificate, narrow top-2 margins silently flip tokens.
