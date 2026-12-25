# `speculative-small-model-tau-ceiling-and-sampling-bias`

- **Op:** `decode.speculative-schedule`
- **Bottleneck:** `scheduling`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Speculative decoding loses end-to-end when mean acceptance length $\tau$ falls below $1 + (K c_{\text{draft}} + \Delta c_{\text{verify}})/c_{\text{base}}$ (e.g., $\tau=1.81, K=3$ loses `0.86x` at `B=1` and `0.81x` at `B=inf` on an 8B target), when `temp=0` benchmarks mask real sampling (`~70 vs 47 tok/s`), or when wide verify blocks (`block=8`) collide with concurrency (`-30..-38.5%`).

## Mechanism & Math
The speculative decoding speedup over autoregressive decode is strictly bounded by:
$$S = \frac{\tau}{1 + \frac{K \cdot c_{\text{draft}} + (c_{\text{verify}}(K+1) - c_{\text{base}})}{c_{\text{base}}}}$$
where $\tau \in [1, K+1]$ is mean accepted tokens per verify step. Four deployment regimes push $S < 1$:
1. **Small/Fast Target or Compute-Saturated Batching:** On an 8B unquantized target on a fast 48 GB GPU, an autoregressive draft-head ($K=3$) measured $\tau = 1.81$ (per-position $44\%/23\%/14\%$), giving $S = 0.86\times$ at `B=1` (`45.7 -> 39.1 tok/s`, implied step cost `2.12x` base -> break-even $\tau^* = 2.12$) and $S = 0.81\times$ at high request rate (`2589 -> 2103 tok/s`) because batching leaves zero spare compute for drafting.
2. **Greedy `temp=0` Acceptance Bias:** Measuring speculative acceptance at `temperature=0` overstates token predictability; production vendor sampling (`temp > 0, top_p, top_k`) drops acceptance sharply (`~70 -> 47 tok/s`, `~170 -> 140 tok/s`).
3. **Verify-Width × Concurrency Collapse:** Raising block-diffusion draft window (`NSPEC=3 -> 7`, block `4 -> 8` under power-of-2 mask constraints) loses `-4.8%..-6.6%` at `B=1` and collapses **`-30.0%..-38.5%`** at `x4` concurrency (`743 -> 456–520 tok/s`).
4. **Short Suffix Misfires:** Prompt-lookup n-gram length `3` triggers false syntax hits (`self.`, `if (`) that override a trained drafter and get rejected; `suffix=10` filters syntax noise while `suffix=24` rarely fires.

## Actionable Rule
1. Log live $\tau$ and compute the empirical break-even threshold $\tau^* = (K c_{\text{draft}} + c_{\text{verify}})/c_{\text{base}}$ first; disable speculation automatically whenever $\tau < \tau^*$ or when continuous batching shifts the target step from bandwidth-bound to compute-bound.
2. Benchmark speculative decoding strictly under production sampling parameters (`temp`, `top_p`, `top_k`) and at target concurrency (`x1, x4, x8+`), never `temp=0` `B=1` alone.
3. Prefer compact verify blocks (`NSPEC=3` / block 4) under concurrency and set prompt-lookup minimum suffix length to `~10` tokens when paired with a neural drafter.

## Verification & Falsifier
- **Empirical probe:** Derived $\tau^* = 1.81 / (39.1/45.7) = 2.116$ for the observed 8B an autoregressive draft-head run (`K=3`), proving $\tau = 1.81 < \tau^*$ guarantees negative speedup.
- **Falsifier:** Run paired `speculative=off` vs `on` under production sampling at both `B=1` and target concurrent load; disable if `tok/s_on < 1.03 * tok/s_off` or `tau <= tau*`.

## Pitfalls
- Averaging `temp=0` and `temp=1.0` benchmarks to hide stochastic acceptance drop, or tuning `NSPEC` at `B=1` and deploying at `conc >= 4`.
