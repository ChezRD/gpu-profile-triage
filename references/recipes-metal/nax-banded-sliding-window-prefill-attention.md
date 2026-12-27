---
id: nax-banded-sliding-window-prefill-attention
op: attention.prefill
technique: tensor-unit-banded-sliding-window-flash-attention
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU with matrix tensor units (M5-class, 80-core, 96 GB)
regime: prefill (B=1, 2048-query chunks, sliding window W=1024, H_q=24, H_kv=8, D=128, BF16, per-query sinks + relative distance bias)
verdict: CONDITIONAL
effect: Tensor-unit banded sliding-window attention is 2.39-2.54x faster than SIMD-group MMA flash attention (~550 vs ~1388 us; ~47 vs ~18.6 TFLOP/s) and cuts TTFT -4.1% to -7.9%, but 1-ULP faithful reordering flips greedy trajectories and can cut speculative draft acceptance by 4.2-10.2%.
model-scope: sliding-window / banded attention decoder with relative distance bias and attention sinks
preconditions: GPU exposes hardware matrix tensor units; relative bias extent equals window size W; no left padding; D=128 BF16 with >=32 queries; workload acceptance allows faithful (<=1 BF16 ULP) non-bit-exact prefill numerics
failure-modes: Larger tiles degrade throughput (BK=64 drops speedup to 1.19-1.35x; BQ=128 drops to 1.87x); casting P to FP16 before PV costs ~20% with zero accuracy benefit; under greedy decode with speculative verification, 1-ULP prefill drift changes generated text and can lower draft acceptance rates enough to regress total latency
---

## Hardware & Mathematical Mechanism
Sliding-window attention with window size $W = 1024$ and per-distance relative bias `rel[i, h, d]` visits only key tiles intersecting $[q_{\text{first}} - W + 1,\; q_{\text{last}}]$. For a query block of height $B_Q = 64$ and key block of width $B_K = 32$, the first active key tile index is:
$$k_{\text{start}} = \left\lfloor \frac{q_{\text{first}} - W + 1}{B_K} \right\rfloor$$
Inside the active band, a single fused predicate on distance $d = q - k$ replaces separate causal and band-mask passes:
$$\text{score}(q, k) = \begin{cases} \text{scale} \cdot (Q_q \cdot K_k^\top) + \log_2(e) \cdot \text{rel}[q, h, d] & \text{if } 0 \le d < W \\ -\infty & \text{otherwise} \end{cases}$$
with per-query attention sinks initializing online softmax accumulators.

Executing $Q K^\top$ and $P V$ on dedicated GPU matrix tensor units rather than SIMD-group MMA instructions lifts useful throughput from `~18.6 TFLOP/s` to `~47 TFLOP/s` (`~550 us` vs `~1388 us` at $L=2047/2048$, `2.39-2.54x` speedup), reducing prefill TTFT by `-6.7%` at `100K` (`24.62 -> 22.97 s`), `-7.9%` at `10K`, and `-4.1%` at `1K`.

**Why it is CONDITIONAL (faithful numerics vs speculative decode):** Tensor-unit MMA grouping alters accumulation order within `<= 1 BF16 ULP` per row (`max_abs <= 1.00x`, `mean_abs <= 0.99x` of incumbent vs FP32 reference). On deterministic greedy decoding with speculative multi-token verification and `ignore_eos`, a `1`-ULP prefill perturbation diverges greedy text within `7-18` tokens; if the new token trajectory yields lower draft acceptance (`-4.2%` to `-10.2%` tokens/cycle), decode regression (`+1.07%` TPOT, `+12.1 s` total) easily outweighs a `~1.1%` sliding-prefill share.

## Actionable Rule
1. Use tile configuration **`B_Q = 64`, `B_K = 32`, and FP32 probability matrix `P`** for banded tensor-unit sliding-window attention at `D = 128`, BF16.
2. Restrict the key-tile loop strictly to `[floor((q_first - W + 1) / B_K), floor(q_last / B_K)]` and fuse causal mask, window mask, and `log2(e) * rel` bias into a single `0 <= d < W` branch.
3. Confirm the deployment's numerical acceptance contract **before** enabling: deploy for TTFT-dominated workloads, non-speculative/sampled decoding, or suites with a calibrated faithful-perturbation allowance (built from `>= 5` independent faithful perturbations); do not deploy under bit-exact or uncalibrated greedy+speculative latency gates.

## Verification & Falsifier
- Verify FP32-reference `max_abs <= 1.00x` and `mean_abs <= 0.99x` of the incumbent kernel across real layer dumps, and confirm `<= 1 BF16 ULP` row deviation.
- Benchmark tile sweep (`BQ=64/BK=32` vs `BK=64` vs `BQ=128` vs FP16 `P`) and measure both TTFT and end-to-end speculative acceptance rate before promotion.

## Pitfalls
- Increasing tile size (`BK=64 -> 1.19-1.35x`, `BQ=128 -> 1.87x`) hurts occupancy and register/SRAM efficiency relative to `BQ=64, BK=32`.
- Rounding attention probabilities `P` to FP16 before `PV` slows the kernel by `~20%` without improving accuracy.
- Measuring only prefill TTFT misses downstream speculative-acceptance shifts triggered by faithful greedy-text divergence.
