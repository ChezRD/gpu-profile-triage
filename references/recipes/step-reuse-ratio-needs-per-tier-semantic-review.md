---
id: step-reuse-ratio-needs-per-tier-semantic-review
op: e2e.pipeline
technique: localized-artifact-gating-for-diffusion-step-reuse
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic, measured on Apple Silicon unified-memory GPU M4)
regime: diffusion image denoising (40 steps, 512x512 and 1024x576) with timestep-skip / feature-reuse caching
verdict: CONDITIONAL
effect: Diffusion step reuse scales latency near-linearly (-24.4% at 0.25 skip ratio; -47.1% to -48.3% at 0.50), but localized 32x32 hottest-window diffs caught severe artifacts (12.74/255 at 0.25 on 1024x576; 24.75-116.55/255 at 0.50) even while global SSIM (0.9975) and PSNR (41.9 dB) appeared clean.
model-scope: diffusion transformer using step-skipping or feature-caching schedules (TeaCache-style reuse, cached timesteps)
preconditions: pre-registered per-case localized quality rubric calibrated against synthetic positive/negative controls prior to measurement; stock baseline verified pixel-identical to reference (`max|d| = 0`); rollback path to 0% skip preserved
failure-modes: admitting a step-reuse ratio based on global similarity (SSIM/PSNR/mean abs diff) while localized high-energy artifacts degrade fine text or edges; extrapolating a ratio passing at 512x512 (hottest 5.57-7.97/255) to 1024x576 (12.74/255); widening acceptance thresholds post-hoc after observing a tier failure
---

## Hardware & Mathematical Mechanism

Skipping transformer denoiser steps via cached residual reuse reduces compute linearly with skip fraction $r$: skipping 10/40 steps ($r = 0.25$) saves **-24.4%** wall time and skipping 20/40 steps ($r = 0.50$) saves **-47.1% to -48.3%**.

However, trajectory integration error under step reuse is **spatially concentrated**, not uniform white noise. Global averages (PSNR, SSIM, mean $|d|$) dilute localized structural defects across millions of unchanged background pixels:
- On a 1024x576 dense-text poster at $r = 0.25$, **85.6% of total squared-difference energy** concentrated in the top 1% of pixels.
- Global metrics looked benign (**SSIM 0.9975**, **PSNR 41.9 dB**, OCR/foreground IoU unchanged), yet the worst $32\times 32$ spatial window averaged **12.74 / 255** — exceeding the calibrated **8.0 / 255** artifact ceiling.

| Test case & resolution | $r = 0.25$ hottest $32\times 32$ diff | $r = 0.25$ verdict | $r = 0.50$ hottest $32\times 32$ diff | $r = 0.50$ verdict |
|---|---:|---|---:|---|
| Scene composition 512x512 | 7.97 / 255 (margin 0.03) | PASS (fragile) | 28.51 / 255 | FAIL |
| Scene composition 1024x576 | 5.27 / 255 | PASS | 27.87 / 255 | FAIL |
| Dense-text poster 512x512 | 5.57 / 255 | PASS | 24.75 / 255 | FAIL |
| Dense-text poster 1024x576 | **12.74 / 255** | **FAIL** | 116.55 / 255 | FAIL |

Threshold calibration on synthetic controls established exact separation before testing reuse tiers:
- **Passing controls:** identity (`0`), $\pm 1$ LSB, mild blur $\sigma = 0.4$ (hottest window **4.35 / 255**).
- **Failing controls:** 1-px shift (hottest window **16.31 / 255**), blur $\sigma = 1.0$, JPEG q70, 2x downsample, and mismatched prompt.

## Actionable Rule

1. Pre-register the skip-ratio ladder and calibrate localized artifact metrics (hottest $32\times 32$ window mean $|d|$ and top-1%-pixel squared-diff energy concentration) on synthetic positive/negative controls **before** evaluating reuse candidates.
2. Verify pixel-exact baseline reproducibility (`max|d| = 0`) prior to attributing any diff to step reuse.
3. Gate **every** skip ratio independently across all target resolutions and content classes (including fine-detail/text-heavy prompts); any single case failure fails the tier (uncertain = fail).
4. Report global SSIM/PSNR as secondary reference metrics only — localized error concentration and hottest-window checks govern acceptance.
5. Never accept a failing skip tier silently; any explicit product override (e.g., shipping $r = 0.25$ while blocking $r = 0.50$) must document the exact failing resolution/case as a known limitation and provide an instant $r = 0$ rollback.

## Verification & Falsifier

- Compute full-image diff maps, top-1% energy concentration, and sliding $32\times 32$ hottest-window mean $|d|$ alongside SSIM/PSNR across every `(ratio, resolution, prompt)` cell.
- Verify baseline-vs-reference `max|d| = 0` on fresh runs before scoring candidate tiers.
- Falsifier: if a reuse tier passes global SSIM $> 0.995$ / PSNR $> 40$ dB yet exceeds the calibrated hottest-window threshold on high-frequency detail, classify the tier as FAIL.

## Pitfalls

- A pass with tiny margin (7.97 vs 8.00) at 512x512 does not transfer to higher resolutions (1024x576 failed at 12.74).
- Adding unregistered intermediate ratios or widening thresholds after observing a failure destroys calibration power.
- Lowering the skip ratio below $0.25$ restores quality margin but cuts latency savings proportionally below a ~23-29% target band; re-price both latency and localized quality for any new tier.
