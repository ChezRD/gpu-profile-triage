# `speculative-drafter-kv-head-pruning-breaks-acceptance`

- **Op:** `speculative.draft`
- **Bottleneck:** `acceptance-rate`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Aggressively pruning a small speculative drafter's KV window (`head_k = 512` or `256`) at `64K` context saves `< 2.2%` round time (`0.79 ms` out of `36.75 ms/rnd`) but collapses acceptance length (`5.06 -> 3.79 / 3.53 tok/rnd`), destroying end-to-end decode speed by `-23.5%` to `-28.7%` (`137.8 -> 105.4 / 98.0 tok/s`).

## Mechanism & Math
End-to-end speculative decoding throughput is governed by the exact ratio of accepted tokens per verification round $\tau(\text{cfg})$ to total round latency $T_{\text{round}} = T_{\text{target\_verify}} + T_{\text{draft}}(\text{cfg})$:
$$\text{tok/s}(\text{cfg}) = \frac{\tau(\text{cfg})}{T_{\text{target\_verify}} + T_{\text{draft}}(\text{cfg})}.$$
Pruning a drafter's KV cache from full/managed context to a narrow budget $k$ improves net throughput **if and only if** the relative acceptance drop is strictly smaller than the relative round-time reduction:
$$\frac{\Delta \tau}{\tau_{\text{base}}} < \frac{\Delta T_{\text{draft}}}{T_{\text{round,base}}}.$$
When the target model's verification pass dominates round latency ($T_{\text{target\_verify}} \gg T_{\text{draft}}$ — typical for small/lightweight drafters such as 5-layer DFlash/DSpine/EAGLE heads paired with a 27B+ target), $T_{\text{draft}}$ is only `5%–15%` of $T_{\text{round}}$. Consequently, even a `50%` speedup on draft attention saves only `~2%` of $T_{\text{round}}$, leaving a razor-thin break-even tolerance (`~2%` acceptance drop). Unlike target self-speculation with well-tuned streaming sinks (MagicDec/TriForce, where the draft shares full target representations), aggressively truncating a small drafter's KV cache starves long-range contextual alignment with the target model and collapses $\tau$ by `25%–30%`.

## Actionable Rule
1. Compute the break-even acceptance floor $\tau_{\min} = \tau_{\text{base}} \cdot (T_{\text{round,base}} - \Delta T_{\text{draft}}) / T_{\text{round,base}}$ **before** enabling any drafter KV pruning, head pruning, or draft-depth reduction.
2. When draft attention accounts for `< 5%` of total `ms/round`, do **not** prune the drafter's KV budget or lower draft precision; spend optimization effort on target verification (`trit_verify` / `IMMA` KV verify) and preserving acceptance length $\tau$.
3. Gate every speculative-decoding flag on full long-context (`>= 16K–64K`) multi-turn end-to-end `tok/s`, `tok/round`, `pos1_hit`, and greedy/repetition stability (`max8g`), never on isolated draft-kernel microseconds.

## Verification & Falsifier
- **Analytical break-even + verified `64K` long-context decode sweep (`sm_89`, `27B` target + lightweight drafter, `d=1024`, all runs matched `2,502–2,505 tok/s` prefill):**
  - Baseline (full draft KV): **`137.79 tok/s`**, `tau = 5.06 tok/rnd`, `36.75 ms/rnd`, `pos1 = 88.6%`, `max8g = 6`.
  - Break-even math for saving `0.79 ms/rnd` (`-2.15%` round time): requires `tau >= 4.95 tok/rnd` (max tolerable drop = `-0.11 tok/rnd`).
  - Pruned draft KV (`head_k = 512`): saved `0.79 ms/rnd`, but dropped `tau = 5.06 -> 3.79` (`-25.1%`) -> **`105.37 tok/s` (`-23.5%` net regression)**.
  - Pruned draft KV (`head_k = 256`): dropped `tau = 5.06 -> 3.53` (`-30.2%`) -> **`98.00 tok/s` (`-28.9%` net regression)**.
  - Enabling draft MTP (`df_mtp = 1`) on the same setup also regressed both latency and acceptance (`37.90 ms/rnd`, **`124.40 tok/s`**, `-9.7%`).
- **Falsifier:** In **self-speculative** long-context regimes (`>= 128K` or large batch size) where the draft model is the target model itself with a sparse KV budget (MagicDec / TriForce) and draft KV read exceeds `> 30%` of `T_round`, sparse draft KV with attention sinks + local window CAN satisfy $\Delta\tau/\tau < \Delta T_{\text{draft}}/T_{\text{round}}$; verify the inequality directly on `64K+` workloads before enabling.

## Pitfalls
- Tuning speculative draft flags on short `30–64` token prompts hides long-context KV alignment loss because the entire prompt fits inside the pruned window (`k=256/512`).
- Optimizing a `2 ms` draft kernel in isolation while ignoring a `-0.5 tok/rnd` acceptance drop looks like a kernel win in `ncu` while costing `-10%` E2E `tok/s`.
