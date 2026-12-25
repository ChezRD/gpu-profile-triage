---
id: step-reuse-skips-transformer-forwards-with-near-linear-latency-gain
op: e2e.pipeline
technique: adaptive-denoising-step-skip-reuse
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (M4; generalizes to any compute-bound diffusion GPU)
regime: multi-step diffusion transformer image denoising (B=1, 40 steps, 512x512 and 1024x576)
verdict: WIN
effect: Skipping the lowest-change interior transformer forwards via a lightweight batched embedding-change probe and reusing the prior guidance-adjusted noise prediction cut end-to-end denoising latency nearly linearly with skip fraction: -24.39%/-24.36% at 10/40 steps skipped (0.25) and -47.11%/-48.28% at 20/40 skipped (0.50), with only +0.03% zero-skip control overhead.
model-scope: compute-bound diffusion transformers (DiT / image and video denoisers)
preconditions: transformer forward dominates total generation time (>= 90%, here 95.4%); skipped steps still execute scheduler latent updates; step-selection probe amortizes cleanly over the full trajectory (~7-10 ms total); start and end schedule steps are protected from skipping
failure-modes: aggressive skip ratios degrading fine text, edges, or structural detail (quality loss is nonlinear even though speedup is linear); using step-reuse on very short schedules (e.g., 4-8 steps) where probe overhead is visible and adjacent steps differ too strongly; skipping first or final denoising steps
---

## Hardware & Mathematical Mechanism

When a diffusion transformer forward accounts for fraction $f_{\text{fwd}}$ of total generation time (here $f_{\text{fwd}} = 95.4\%$), while the ODE/SDE scheduler update and latent write are negligible, skipping $k$ of $S$ denoising forwards by reusing the prior step's guidance-adjusted velocity/noise prediction yields theoretical speedup:

$$\text{Speedup fraction} \approx \frac{k}{S} \cdot f_{\text{fwd}} - \frac{t_{\text{probe}}}{T_{\text{total}}}$$

A single batched conditioning/embedding evaluation (`time_text_embed`) scores step-to-step change across the schedule in ~7–10 ms total (`+0.03%` overhead on a 40-step run), deterministically selecting the $\text{round}(\text{ratio} \cdot S)$ lowest-change interior steps while protecting both schedule endpoints.

Measured paired AB/BA latency deltas across two resolutions (40 denoising steps):

| Skip ratio | Steps skipped | `512x512` latency | `1024x576` latency | Zero-skip control (`ratio=0.01`) |
|---|---:|---:|---:|---:|
| 0.25 | 10 / 40 | **-24.39%** | **-24.36%** | +0.03% |
| 0.50 | 20 / 40 | **-47.11%** | **-48.28%** | +0.03% |

Latency reduction scales almost 1:1 with $k / S$ across resolutions and execution orders, with bit-identical outputs across run orders for a fixed deterministic skip schedule. However, perceptual quality degrades **nonlinearly** as skip ratio rises (e.g., fine typography / poster details at `1024x576` show artifacts before coarse composition does).

## Actionable Rule

1. Profile the denoising loop first and apply step-reuse only when transformer forward execution dominates ($\ge 90\%$ of total step latency) and adjacent denoising steps have smooth trajectories ($S \gg 8$).
2. Always run a **zero-skip control arm** (evaluating the step-change signal without skipping any forward pass) to verify fixed probe overhead is negligible.
3. Enforce a deterministic skip schedule with protected boundary steps (`PROTECTED_FRACTION` at start and end plus a `MIN_STEPS` floor) so critical early structure formation and final detail refinement never skip.
4. Keep the reuse ratio conservative (e.g., $\le 0.25$ default) and expose an exact `ratio = 0` rollback switch, gating every ratio choice with resolution- and prompt-tier semantic/visual evaluation.

## Verification & Falsifier

- Run paired AB/BA timing with a deterministic skip set, asserting `actual_skips == selected_skips` and bit-identical output pixels across run orders.
- Evaluate perceptual/semantic fidelity across prompt tiers (including high-frequency text and dense layouts) at every deployed resolution.
- Falsifier: if measured latency gain falls substantially below $(k / S) \cdot f_{\text{fwd}}$, inspect scheduler/VAE decode share or synchronization overhead; if zero-skip control adds $> 1\%$, the probe is not amortized properly.

## Pitfalls

- Extrapolating perceptual quality linearly from latency savings (`0.25 -> -24%` looks clean, `0.50 -> -48%` can break typography and fine geometry).
- Skipping step 0 or the final denoising steps, where guidance gradients and high-frequency detail convergence are largest.
- Failing to keep the ODE/SDE scheduler stepping forward on reused steps, which stalls noise-schedule progression.
