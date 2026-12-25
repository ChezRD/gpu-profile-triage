---
id: fp8-b1-stage1-razor-rejects-faithful-fusion
op: rope
technique: fused-qknorm-rope-kv-store
bottleneck: accuracy-parity
hardware: NVIDIA sm_100 (Blackwell)
regime: single-sequence (batch=1) FP8 prefill feeding a long teacher-forced decode (n=128)
verdict: ANTI
effect: Fusing QKNorm+RoPE+KV-store cuts 8k-token FP8 prefill latency by 5.0% (51.7 -> 49.1 ms) but drops B=1 teacher-forced top-1 parity from 99.2% (127/128) to 96.9% (124/128, below a 98% bar) via <=1 BF16 ULP K-cache drift; on BF16 projections the identical kernel passes (98.4%) and saves 1.8-2.7 ms.
model-scope: dense GQA decoder
preconditions: Single-sequence (B=1) FP8 prefill whose KV cache is reused by all subsequent decode steps, where baseline FP8 teacher-forced parity already sits within <= 3 tokens of the acceptance threshold.
failure-modes: Porting a "faithful" (<=1 BF16 ULP) Q/K fusion onto a razor-margin B=1 FP8 path causes systematic KV amplification across every decode step; partial RoPE+store fusion still injects ~2 ULP drift via cached vs on-the-fly trigonometry.
---

## Hardware & Mathematical Mechanism
In single-sequence (`B = 1`) prefill followed by `N = 128` teacher-forced decode steps, the prefill pass writes the prompt's entire `K` and `V` cache **once**, and every subsequent decode step attends over those same cached vectors. Consequently, any perturbation to prefill `Q`/`K`—even a faithful `<= 1` BF16 ULP rounding difference—acts as a persistent bias across all `128` decode steps rather than an isolated single-step error.

Fusing Q/K RMSNorm + RoPE + KV-cache store computes RMSNorm inside the kernel using a 16-lane FP32 reduction and skips the intermediate BF16 store/reload between standalone RMSNorm and RoPE. This produces a `<= 1` BF16 ULP difference in rotated `Q`/`K`:
- **BF16 projection path (WIN):** Baseline parity has slack (`126/128 = 98.4%` vs `98%` threshold); the fused kernel passes and cuts prefill latency by `1.8 ms` at 4k and `2.6–2.7 ms` (`-5.0%`, `51.7 -> 49.1 ms`) at 8k.
- **Batched FP8 prefill (neutral/safe):** Each sequence's KV feeds only its own short decode, eliminating the single-KV-feeds-all-steps amplifier (`512/512 = 100%` parity with the unfused FP8 path).
- **B=1 FP8 prefill (ANTI):** Baseline FP8 sits at `127/128 = 99.2%` (`<= 3`-token margin above `98%`). The `<= 1` BF16 ULP fusion reliably flips `~3` tokens to `124/128 = 96.9%`—the exact same `124/128` failure produced by an unrelated `B=1` FP8 perturbation (coarse `UE8M0` weight-scale quantization). The failure is governed by the thin FP8 numerical margin, not a kernel bug.

## Actionable Rule
1. Measure baseline `B = 1` teacher-forced token parity margin before enabling any faithful (`<= 1` ULP) Q/K or KV-write fusion under FP8 projections; guard the fusion **OFF** for FP8 when margin is `<= 3` tokens while keeping it **ON** for BF16 projections.
2. To make fused QKNorm+RoPE+KV-store safe on razor-margin FP8 paths, make the fused kernel's in-kernel RMSNorm **bit-exact** to the unfused reference: replicate the exact warp/lane reduction width, reduction tree order, and intermediate BF16 rounding before applying RoPE so `Q`/`K` drift drops to `0` ULP.
3. Avoid partial fusions as workarounds: RoPE+store alone still introduces `~2` ULP drift if it switches between cached and on-the-fly `cos`/`sin`, while store-only fusion recovers `< 0.5 ms`.

## Verification & Falsifier
- **Differential ULP audit:** Compare prefill output `K` cache tensors between unfused and fused paths; verify `0` ULP difference (bit-exact) before re-testing on a razor-margin FP8 path.
- **Dual-regime parity test:** Validate both `B = 1` long teacher-forced decode (`n >= 128`) and batched multi-sequence parity separately; passing `100%` batched parity does not guarantee `B = 1` FP8 safety.

## Pitfalls
- **Misdiagnosing margin exhaustion as a kernel bug:** Seeing `100%` batched parity alongside a `B = 1` FP8 failure means the kernel is faithful (`<= 1` ULP) but the FP8 baseline cannot absorb any extra prefill KV drift.
- **Assuming BF16 validation transfers to FP8:** An identical fused kernel can be a clean `WIN` on BF16 projections (`-2.7 ms` @ 8k, `98.4%` parity) and an `ANTI` on FP8 projections (`96.9%` parity).
