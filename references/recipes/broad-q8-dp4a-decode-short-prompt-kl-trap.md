# `broad-q8-dp4a-decode-short-prompt-kl-trap`

- **Op:** `gemm.projection`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Broad single-plane Q8 activation quantization (`__dp4a` decode) passes 24-token KL gates (`0.0033-0.0037`) and row-0 2K checks (`<= 3.8e-4`) yet explodes ~50x to `0.186-0.217` mean KL over 200 tokens at 2K context on 40-layer hybrid recurrent+sparse models while adding `0.10-0.19 ms/tok` quant overhead.

## Mechanism & Math
When all active weights fit in VRAM (`2.10–2.51 GB/tok`, setting a `2.24–2.68 ms` DRAM bandwidth floor at `936 GB/s`), replacing scalar/FP16-accumulate decode GEMVs with broad single-plane symmetric Q8 activation quantization ($\Delta_x = \max |x| / 127$) + `__dp4a` fails on two axes:
1. **Arithmetic vs bandwidth mismatch:** Dynamic per-row activation quantization adds `~0.34 ms/tok` (`+0.10–0.19 ms/tok` net over baseline) that cannot break below the DRAM weight-read floor (`2.24–2.68 ms`), and even default `__dp4a` `moe_down` regressed speculative decode `-4.5%` (`213.1 -> 203.5 tok/s`).
2. **Horizon-amplified recurrent drift:** With channel outliers ($r_{\text{out}} = \max|x|/\text{rms}(x) \gg 1$), single-plane 8-bit quantization coarsens non-outlier channels by $r_{\text{out}}/127$. Across 40 layers of slow-decay linear-attention recurrence ($S_t = \alpha S_{t-1} + k_t v_t^T$, $\alpha \lesssim 1$) and sparse attention, per-step error integrates across tokens: KL divergence scales quadratically with accumulated logit error ($\text{KL} \approx \frac{1}{2}\Delta z^T \Sigma \Delta z$). Short prompts (`T=24`) and `row-0` checks (`T=2048, step=0`) see `<= 3.8e-4..0.0037` KL, hiding a `~50×` explosion (`0.186–0.217`, or `0.048–0.101` decode-only) over `200` generated tokens at `2K` depth.

## Actionable Rule
1. Never gate decode activation quantization on short prompts (`T <= 64`) or `row-0` prefill-boundary logits alone; enforce a **2K+ context, 200+ generated-token mean KL gate (`< 0.01`)** on hybrid recurrent/sparse models.
2. Reject broad single-plane Q8 activation quantization when `T=1` is DRAM-bandwidth-bound and quant overhead (`>= 0.10 ms/tok`) exceeds weight-read savings; restrict integer dot products to two-limb/higher-precision residuals or insensitive projections verified over 200+ decode steps.

## Verification & Falsifier
- **Empirical probe:** On a 40-layer bounded recurrent hybrid with `25×` outlier scale and `alpha=0.997`, single-plane Q8 decode produced `row0_KL = 0.00029 / mean_KL = 0.00036` at `T=24` vs `mean_KL = 0.00513` (`14.2×` decode-only amplification, `row0_KL = 0.00670`) over `200` steps at `T=2048`, confirming the empirical field trap (`0.0033 -> 0.186..0.217`).
- **Falsifier:** Compute per-token KL vs FP32/FP64 across `200` committed tokens starting at `context >= 2048`; fail if `mean_KL > 0.01` even when `T=24` passes `< 0.004`.

## Pitfalls
- Promoting an integer decode kernel based on `short24` KL (`0.0033`) and plain `T=1` tok/s without measuring speculative verify throughput and 2K-depth multi-step KL.
