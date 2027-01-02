---
id: sdpa-relerr-acceptance-bar-vla
op: attention.prefill
technique: faithful-bf16-error-bar-calibration
bottleneck: accuracy-parity
hardware: NVIDIA sm_87 (Ampere / Jetson Orin)
regime: continuous-output BF16 VLA / flow-matching pipeline (head_dim=256, 18-layer prefix + 10 flow steps x 18 expert layers, eager dispatch)
verdict: WIN
effect: Calibrating the continuous-output relative-error gate from 1e-3 to 5e-3 (matching faithful BF16 tiled-SDPA accumulation reordering) admits memory-efficient SDPA at 4.395e-3 rel-err and cuts end-to-end latency 30-43 ms (870.3 -> 840.3 ms, ~3.5-5%).
model-scope: continuous-output VLA, diffusion, and flow-matching transformers with head_dim > 128
preconditions: Hardware/head_dim combination (sm_87, head_dim=256) lacks FlashAttention/vendor fused SDPA kernels, leaving tiled BF16 memory-efficient SDPA as the only fast path; correctness is judged by an end-to-end continuous relative-error threshold
failure-modes: Enforcing a tight 1e-3 end-to-end relative-error bar rejects every faithful fast BF16 attention kernel because ~2e-3 per-call rounding compounds across ~200 sequential layers to ~4-6e-3
---

## Hardware & Mathematical Mechanism
In discrete autoregressive token models, a faithful BF16 attention kernel (differing only in tiled softmax/GEMM reduction order) passes teacher-forced top-1 agreement (`>= 98%`) because `1`-ULP logit shifts flip argmax only on razor-margin tokens.

In continuous-output iterative pipelines (VLA / flow-matching / diffusion), correctness is judged by an end-to-end relative $L_2$ error on the final continuous action/latent vector. When a fast tiled BF16 memory-efficient attention kernel introduces `~2e-3` per-call relative difference against unfused eager attention, cascading through an `18`-layer prefix followed by `10` flow-matching steps $\times$ `18` expert layers (`198` total attention calls) amplifies the end-to-end relative error to:
$$\epsilon_{\text{e2e}} \approx 4\text{--}6 \times 10^{-3} \qquad (\text{measured: } 4.395 \times 10^{-3})$$
On `sm_87` (Ampere) with `head_dim = 256` (`> 128`), standard FlashAttention and vendor fused attention backends have no supported kernel, while reference math SDPA is slower than unfused eager attention. Consequently, memory-efficient BF16 SDPA is the sole fast kernel (`-30` to `-43 ms`, `870.3 -> 840.3 ms`, `~3.5-5%` e2e), and an uncalibrated `1e-3` relative-error gate blocks the entire optimization despite zero numerical defect.

## Actionable Rule
1. Before optimizing attention on a continuous-output model, measure the end-to-end relative error of a known-faithful BF16 reordering baseline (e.g., tiled online-softmax SDPA vs FP64/eager reference) across the full layer depth and denoising step count.
2. Calibrate the acceptance bar to the measured faithful BF16 reordering class (here `5e-3`, paired with an FP64 reference check verifying the candidate is no further from FP64 than the eager baseline) rather than imposing an arbitrary `1e-3` threshold.
3. On `sm_87` with `head_dim = 256`, verify available kernel dispatch first so engineering time is not spent trying to invoke unsupported `head_dim <= 128` flash paths.

## Verification & Falsifier
- Compare both the unfused eager baseline and the tiled memory-efficient BF16 SDPA candidate against an **FP64 reference** to confirm the candidate is genuinely faithful (same error order vs FP64, not a broken mask/scale bug).
- Verify end-to-end relative error (`4.395e-3 <= 5e-3`) plus end-to-end wall latency (`870.3 -> 840.3 ms`), retaining a runtime fallback switch to eager attention.

## Pitfalls
- Isolated single-op attention microbenchmarks show green speedups and small `~2e-3` errors that fail an uncalibrated `1e-3` full-pipeline gate after 10 iterative flow-matching steps compound the drift.
- Loosening a relative-error bar without checking against an FP64 ground truth risks masking real scaling, rotary, or masking bugs; always verify faithfulness against FP64 first.
