# `batched-mtp-step2-tree-and-soft-mtp-kl-distillation`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Replacing serial `M=1` multi-step MTP rollouts (`K * 0.7 ms` weight-read latency + stale-hidden decay) with a single batched `B=2..4` step-2 MTP forward (`~0.9 ms` vs `4 * 0.7 = 2.8 ms` via multi-row `dp4a` GEMM) scores `t+2` across top-`B` `T1` branches simultaneously for ensembling with block-diffusion `d=1` logits; optional zero-overhead Soft-MTP straight-through KL self-distillation aligns MTP heads to adapted targets without extra parameters.

## Mechanism & Math
Native Multi-Token Prediction (MTP) layers (used in Qwen3-Next and Nemotron hybrid backbones) excel at predicting `t+1` because they consume the target model's exact final hidden state $h_{L-1}$. Running the MTP layer **serially** at `M=1` for `K=3..4` autoregressive draft steps hits two walls:
1. **Linear DRAM weight-read wall:** Each `M=1` pass streams the full quantized MTP layer weights (`~0.7 ms × K = 2.1-2.8 ms` for `K=3..4`).
2. **Hidden-state drift:** Steps `>= 2` lack fresh target $h_{L-1}$, causing single-chain greedy acceptance to decay rapidly.

Two complementary levers fix both bottlenecks:
1. **Batched `B=2..4` Step-2 MTP Tree Expansion (Zero Training):** Instead of `K` serial `M=1` calls, run **one** batched step-2 MTP forward over the top `B = 2..4` candidates from step-1 `T1_mtp` using a multi-row quantized GEMM (`dp4a` multi-row / small-M `IMMA`, reading weights **once** for all `B` branches: `~0.9 ms` vs `4 × 0.7 = 2.8 ms`, `~3×` faster per branch!). Ensemble the resulting `t+2` probabilities with the parallel block-diffusion drafter's `d=1` lattice scores so both depth `d=0` (`T1`) and depth `d=1` (`T2`) are reinforced by the MTP + diffusion ensemble while block diffusion carries `d=2..15`.
2. **Soft-MTP Straight-Through KL Self-Distillation (Lightweight Adaptation):** As proven in *Soft-MTP: Multi-Token Prediction Done Right* (2026), standard cross-entropy MTP training decomposes into a useful KL self-distillation gradient (pulling the MTP head toward the target's own NTP distribution) plus a low-SNR residual gradient that degrades alignment as scale grows. A one-line straight-through gradient-recovery trick strips the noisy residual using existing NTP + MTP cross-entropy ops—adding **0 extra parameters** and **~0 training compute** (no full-vocab KL matrix)—making it ideal for fast self-distilled KL adaptation of an MTP layer after LoRA / loop-adapter fine-tuning.

## Actionable Rule
1. **Never** roll a native MTP block serially at `M=1` beyond `K=1..2` when a parallel block-diffusion drafter is present; if `d=1` acceptance is the bottleneck, launch **one** batched `B=2..4` step-2 MTP pass reading weights once and mix its logits with block-diffusion `d=1` scores.
2. Always benchmark **zero-training** DMTP dual-anchor first (see [dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap](dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap.md)); add batched step-2 (`~0.9 ms`) ONLY if measured `Δtau / tau > Δdraft_ms / round_ms` on pinned clocks.
3. When fine-tuning or adapting a target backbone (e.g., reasoning/loop adapter) degrades native MTP top-1 accuracy, run lightweight **Soft-MTP** straight-through KL self-distillation on the MTP head rather than standard hard-label cross-entropy.

## Verification & Falsifier
- **Evidence:** Multi-row `B=4` quantized GEMM amortizes MTP weight DRAM reads `~3×` (`~0.9 ms` vs `~2.8 ms` serial `4 × M=1`). Soft-MTP (2026) improves both speculative acceptance rate and base NTP perplexity with 0 extra parameters across 167M–1.2B models and supports both DeepSeek-style and Meta-style MTP heads with fused cross-entropy kernels.
- **Falsifier:** On fast targets where total round time is `< 10 ms`, an extra `~0.9 ms` step-2 MTP pass requires `>= +9-10%` net $\tau$ gain just to break even; abort if `ablate` shows net negative `tok/s` (check [speculative-small-model-tau-ceiling-and-sampling-bias](speculative-small-model-tau-ceiling-and-sampling-bias.md)).

## Pitfalls
- Running batched `B=4` step-2 MTP sequentially *after* block diffusion instead of overlapping or pricing against `Δround_ms` can eat all of its $\tau$ gain.
- Fine-tuning an MTP head with naive hard-target cross-entropy after target-adapter changes leaves low-SNR gradient noise that hurts greedy/top-k alignment compared to Soft-MTP KL gradient recovery.
