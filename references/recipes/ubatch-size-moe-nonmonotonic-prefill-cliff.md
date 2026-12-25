# `ubatch-size-moe-nonmonotonic-prefill-cliff`

- **Op:** `moe.activation`
- **Bottleneck:** `scheduling`
- **Backend:** `any`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Prefill micro-batch size (`ubatch`) barely moves dense models (+4..+8%) and leaves decode unchanged, yet swings MoE prefill dramatically in opposite directions (+57% up to 4096 on one MoE vs peaking +35% at 1024 and crashing -58% at 4096 on another) while inflating compute-scratch memory 3x.

## Mechanism & Math
Prefill micro-batch size $U$ controls how many prompt tokens are processed per grouped-MoE dispatch:
- **Dense models:** Projections are already GEMMs with full weight reuse at $M \ge 512$, so raising $U$ from `512` to `2048–4096` changes prefill only `+4%..+8%`.
- **MoE models (non-monotonic cliff):** With $E$ routed experts and top-$k$, expected tokens per expert scale as $M_e \approx \frac{U \cdot k}{E}$. Below saturation ($M_e < \text{BM}_{\min}$), raising $U$ increases Tensor Core arithmetic intensity (`+35%` to `+57%`). However, once $U$ pushes temporary activation/dispatch workspaces past L2/SMEM/VRAM limits or routes nearly all $E$ experts per step with fragmented sparse gather buffers, prefill throughput **collapses `-58%`** (`1135 -> 353 tok/s` at `U=4096` vs `U=1024`), while compute-scratch footprint triples (`3.2 -> 9.8 GB`).

## Actionable Rule
1. Never leave `ubatch=512` as a blind default and never blindly maximize `ubatch=4096` on MoE models.
2. Sweep $U \in \{256, 512, 1024, 2048, 4096\}$ on each MoE architecture at target context length and select the **smallest $U$ within `2%` of peak prefill `tok/s`** (capping compute-scratch VRAM/GTT footprint).

## Verification & Falsifier
- **Field data across 8 models:** Dense models gained `+4%..+8%` (`U=512 -> 2048`); large 235B MoE climbed `+57%` (`571 -> 894 pp/s` at `4096`), while sparse MoEs peaked at `1024` (`+9%..+35%`) and regressed `-19%..-58%` at `4096` (`838 -> 1135 -> 353 pp/s`), with `U=2048` inflating scratch `3.2 -> 9.8 GB`.
- **Falsifier:** Measure `(pp_tok_s, peak_scratch_bytes)` across $U \in \{512, 1024, 2048, 4096\}$; reject any $U$ whose marginal `pp_tok_s` gain is `< 2%` over the smaller $U$.

## Pitfalls
- Tuning `ubatch` once on a dense model or a single MoE and hardcoding `4096` globally across all MoE families.
