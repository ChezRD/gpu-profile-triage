---
id: token-truncation-speeds-attention-but-fails-long-infographic-semantic-review
op: attention.prefill
technique: prompt-token-truncation
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M4, 16 GB)
regime: diffusion transformer denoising (B=1, 1024x1024, image_kv=4096 concatenated with text_kv=55..2034, 10-40 steps)
verdict: ANTI
effect: Truncating long prompts from 2,034 to 498 text tokens cut per-step latency by -5.2% (22.31 -> 21.14 s), one-time text-cache cost by -64% (20.68 -> 7.39 s), and 10-step total time by -10.1% (255.68 -> 229.91 s), but catastrophically failed semantic parity on dense long prompts (PSNR 11.685 dB, SSIM 0.71765, 99.998% pixels changed, OCR mismatch); short-prompt tests (<512 tokens) hide the defect completely.
model-scope: multimodal diffusion transformers with concatenated text+image self-attention (key = concat(text_k, image_k))
preconditions: Single-shot long prompt whose text_kv length exceeds the proposed truncation cap so truncation discards conditioning tokens; semantic/OCR quality is part of the acceptance contract.
failure-modes: Validating a token cap solely on short-prompt test suites (<512 tokens) where truncation is a bit-exact no-op; assuming linear per-token latency scaling when text-encoder/cache cost grows quadratically O(L^2) (marginal cost is 2.1x steeper from 917->2034 vs 55->917); conflating one-time O(L^2) text-cache savings with per-step O(L) attention savings; mistaking step-0 JIT compilation overhead (+17.4 s) for per-step scaling.
---

## Hardware & Mathematical Mechanism

In diffusion transformers that concatenate text and image keys (`K = concat(K_text, K_img)` with `T_img = 4096`), text token count $L_{\text{text}}$ enters total latency through two distinct asymptotic terms across $S$ denoising steps:

$$T_{\text{total}}(L_{\text{text}}, S) = \underbrace{c_0 + c_1 L_{\text{text}} + c_2 L_{\text{text}}^2}_{\text{one-time text encoder / text-KV cache}} + S \cdot \underbrace{\big(t_{\text{MLP}} + t_{\text{attn}}(T_{\text{img}} + L_{\text{text}})\big)}_{\text{per-step denoise}}$$

Forced-evaluation profiling on M4 (`1024x1024`, `T_img = 4096`) isolates the exact sensitivity:
- **MLP is invariant to $L_{\text{text}}$:** flat at `12.58 s/step` (already at `~92.85%` of measured BF16 GEMM hardware ceiling).
- **Attention scales with $L_{\text{text}}$:** `+1.45 s/step` (`8.53 -> 9.97 s/step`) between short and long text.
- **Super-linear total marginal cost:** Across `text_kv = 55 / 917 / 2034`, mean per-step latency rises `20.75 / 21.45 / 22.31 s` (marginal slope jumps `2.1x` from `0.83` to `1.75 ms/token`), while one-time `text_cache` jumps `6.13 -> 20.68 s` due to the $O(L_{\text{text}}^2)$ term.

| Metric (`4,278`-char prompt, 10 steps) | Stock Cap (`2048`, `text_kv=2034`) | Hard Cap (`512`, `text_kv=498`) | Delta |
| --- | ---: | ---: | ---: |
| One-time `text_cache` | `20.68 s` | `7.39 s` | `-64%` |
| Mean per-step denoise | `22.31 s` | `21.14 s` | `-5.2%` (`-1.17 s/step`) |
| Total 10-step generation | `255.68 s` | `229.91 s` | `-10.1%` (peak RAM flat `6.00 -> 5.99 GB`) |
| Semantic / OCR parity (same seed) | Reference | `PSNR 11.685 dB`, `SSIM 0.71765` | **FAIL** (`5/5` rubric dims, `99.9977%` pixels changed, OCR unequal) |

Because hard truncation discards the tail of information-dense prompts (`3,178` raw tokens cut to `512`), the speed gain comes entirely from corrupting the conditioning signal—not from hardware efficiency.

## Actionable Rule

1. Reject naive hard prompt truncation as a latency optimization whenever prompts can exceed the cap and semantic/OCR fidelity matters.
2. Separate and report the one-time $O(L^2)$ text-conditioning cost independently from the per-step $O(L)$ attention cost (their ratio shifts by `4x` between 10-step and 40-step schedules, and repeated-prompt caching already drives `text_cache` near `0`).
3. Attack long-prompt diffusion latency with **exact-math** long-key SDPA optimizations (`T_kv = 4096 + 2034 = 6130`) rather than lossy input truncation; only consider compression if it is structure-preserving and passes full long-prompt OCR/semantic review.

## Verification & Falsifier

- Never rely solely on short-prompt regression suites (`L < cap`) where truncation is a bit-exact no-op; pair every length-sensitive optimization with over-cap dense prompts evaluated on same-seed PSNR/SSIM, full/line-level OCR equality, and layout/semantic review.
- Exclude step-0 JIT compilation time (`+17.4 s` long vs short) when measuring per-step marginal token latency.

## Pitfalls

- Extrapolating linearly from short-to-medium token counts (`55 -> 917`) underestimates long-prompt cost by `>2x` because it misses the quadratic $O(L^2)$ text-cache term.
- Checking only whether a few keywords still appear in the rendered image misses layout drift and line-level OCR corruption.
