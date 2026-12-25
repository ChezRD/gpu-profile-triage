---
id: exact-gemv-wide-multivector-one-pass
op: gemm.projection
technique: bit-exact-multivector-single-weight-pass-gemv
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core dual-die GPU, 96 GB)
regime: bit-exact speculative multi-row verification (L=3, 3 vectors/row -> V=9 vectors) and B=1 decode on wide BF16 GEMV (W [8600, 2304], 39.6 MB, 20 calls/verify)
verdict: WIN
effect: Processing all V=3L verification vectors in one wide-grid GEMV dispatch reads the 39.6 MB weight once instead of L times with 100% bit-exact parity to single-row decode, cutting kernel time from 98 us to 39-42 us, paired TPOT by +2.32% to +2.66%, and full-trial runtime by -6.77% (427.02 -> 398.11 s, stacked with BF16 transport).
model-scope: any model running bit-exact multi-row speculative verification over wide small-M GEMV projections
preconditions: Vendor folded M=3L GEMM/GEMV is not bit-equal to decode's M=3 GEMV (forcing L serial calls); decode's GEMV accumulation order per vector does not depend on vectors-per-threadgroup; output width N is large enough (e.g., 8600 rows) that assigning one SIMD-group per output row saturates all GPU cores; shader compilation flags match the baseline library.
failure-modes: Assuming vendor batched M=3L dispatch is bit-identical to single-row decode (diverges at L >= 2); packing multiple output rows per SIMD-group causes register spills (~275 us vs ~40 us); applying the kernel blindly to shapes where decode selects a different k_lanes or tiling kernel; merging narrow-N projections where grid width drops below GPU core saturation.
---

## Hardware & Mathematical Mechanism

Exact speculative verification requires every verified token row to produce bit-identical results to single-token decode. When the vendor runtime's batched $M = 3L$ kernel changes K-reduction order or tile math (breaking bit-exactness for $L \ge 2$), an exact verifier falls back to issuing $L$ separate per-row calls plus contiguous copies and concatenation—re-reading the `39.6 MB` weight matrix $W \in \text{BF16}^{8600 \times 2304}$ $L$ times per layer.

Inspecting the decode kernel (`k_lanes = 32`, one 32-lane SIMD-group per output row) reveals why a single weight pass can stay **bit-identical**:
1. Each lane $k \in [0, 31]$ loops over 256-`float4` K-blocks and computes:
   $$\text{acc} = \sum_{i=0}^{7} \text{dot}\!\big(\text{float4}(w_4[\text{base} + 32i + k]),\; \text{float4}(x_4[\dots])\big), \qquad \text{result} \mathrel{+}= \text{acc}$$
2. After the K-tail, lanes reduce via `simd_shuffle_down` (`16 -> 8 -> 4 -> 2 -> 1`) and perform one final cast to BF16.
3. Because a vector's floating-point reduction tree depends **only** on `k_lanes` and block order—not on how many input vectors share the threadgroup (`vecs_per_tg`)—iterating over all $V = 3L$ vectors per loaded weight block produces **bit-exact** outputs while reading $W$ once instead of $L$ times.

| Measurement | Baseline ($L=3$ Serial Calls) | One-Pass Multi-Vector ($V=9$) | Delta |
| --- | --- | --- | --- |
| 8 rotating `39.6 MB` weight probe | `98 us` | `39–42 us` | `~2.4x` faster |
| Single command-buffer verify (`1K` / `10K`) | `17.86 ms` / `18.22 ms` | `17.33 ms` / `17.69 ms` | `-0.53 ms` |
| Paired TPOT (`1K` / `100K`) | `12.32 ms` / `14.13 ms` | `12.00 ms` / `13.82 ms` | `+2.66%` / `+2.32%` |
| Single-row decode (`V=3`) | `38–40 us` | `35–39 us` | Neutral |

At the measured tip, the wide projection reaches `1.005 ms` per 1K verify cycle against an `0.873 ms` attainable memory-bandwidth floor (`1.15x` of roofline). Keeping one SIMD-group per output row preserves an `8600`-row grid that easily saturates an 80-core dual-die GPU.

## Actionable Rule

1. Capture the GPU shader timeline to identify the exact GEMV kernel and `k_lanes` executed during single-row decode for the target $(M, N, K)$ shape.
2. Verify whether the vendor library's folded $M = L \cdot M_0$ dispatch is already bit-exact; if not, implement a multi-vector kernel replicating the exact per-lane block accumulation, tail, `simd_shuffle_down` order, and final cast.
3. Maintain **one SIMD-group per output row** so the dispatch grid stays wide enough to saturate all compute units, and match JIT compiler math flags (FMA contraction, fast-math settings) to the baseline shader library.
4. Restrict dispatch strictly to shapes whose decode kernel uses the matched `k_lanes` and accumulation tree.

## Verification & Falsifier

- Assert 100% bit-exact elementwise equality (`0` ULP diff) against the baseline per-row decode kernel across random seeds, $L \in \{1, 2, 3\}$, real hidden states (`560/560` calls), and end-to-end verify cycles (logits, KV cache, recurrent state).
- Benchmark with rotating weight matrices whose aggregate size exceeds LLC (`8 x 39.6 MB = 317 MB`) to confirm real memory-bandwidth reduction rather than cache reuse.

## Pitfalls

- Packing 4 output rows per SIMD-group overflows register files and regresses latency by `~7x` (`~275 us` vs `~40 us`).
- Narrow-$N$ matrices can under-fill GPU cores if merging shrinks total threadgroups; verify grid width $\gg$ active SM/core count.
- Runtime library upgrades or mismatched shader compilation flags (e.g., differing FMA contraction rules) can silently break bit-exactness; re-verify equality on every toolchain update.
