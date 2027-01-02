---
id: decode-beat-sglang-same-day-board
op: gemm.decode
technique: bandwidth-roofline-attribution-and-head-quantization
bottleneck: memory-bandwidth
hardware: NVIDIA sm_120 (Blackwell 8 GB laptop GPU)
regime: B=1 graph-captured decode at 4K context on a 2B hybrid linear-attention + full-attention decoder
verdict: CONDITIONAL
effect: Under GPU graph capture, body+head GEMMs consume 83.7% of step time (10.62/12.68 ms); halving lm_head bytes via FP8 + top-K BF16 repair yields +5.9% decode throughput (73.9 -> 78.3 tok/s), whereas swapping a slice of M=1 BF16 body GEMMs to an alternative vendor backend regressed -8.7% (93.7 -> 85.5 tok/s).
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoders under VRAM-constrained B=1 decode
preconditions: Decode step is captured in a GPU graph so CPU launch overhead is already amortized; VRAM headroom stays strictly positive after graph capture to prevent host-memory paging thrash.
failure-modes: Swapping isolated M=1 GEMV backends when weights already hit the HBM bandwidth floor; allowing static KV reservation to exhaust 8 GB VRAM (collapsing throughput from ~71-91 tok/s to 17-19 tok/s paging thrash); comparing cold first-step latency against warm-steady medians.
---

## Hardware & Mathematical Mechanism

At `B = 1` (`M = 1`) under GPU graph replay, a 2B hybrid decoder's per-step latency (`12.68 ms/step`) is overwhelmingly dominated by streaming static weight matrices from DRAM:

| Operator Bucket | Time (`ms/step`) | Share | Primary Limiter |
| --- | ---: | ---: | --- |
| Body BF16 GEMV + FP8 `lm_head` | `10.621` | `83.7%` | DRAM weight bandwidth (`8.79 ms` body + `1.64 ms` head) |
| Elementwise / buffer copies | `1.061` | `8.4%` | Already launch-coalesced inside graph |
| Linear-attention recurrence (GDN) | `0.424` | `3.3%` | State bandwidth + small grid |
| Split-K flash decode attention | `0.280` | `2.2%` | Short-context (`4K`) KV reads |
| Logit top-K BF16 repair tail | `0.177` | `1.4%` | Small gather + dot |
| Norms (`RMSNorm`) | `0.113` | `0.9%` | Activation bandwidth |

From this attribution follow two strict roofline laws:
1. **Bytes moved, not kernel swaps, move the floor:** Because `M = 1` BF16 body GEMVs already saturate HBM bandwidth, routing a subset of projections (`attn.v`, recurrence gates/out) to an alternative vendor GEMM library cannot reduce DRAM bytes and instead regressed `-8.7%` (`93.7 -> 85.5 tok/s`) on same-session A/B trials due to suboptimal `M=1` wave tiling.
2. **Quantizing the largest unquantized matrix moves the floor directly:** Converting the vocabulary projection (`lm_head`) from `BF16` to `FP8` with a small top-K `BF16` repair pass cuts head DRAM traffic nearly in half, delivering `+5.9%` end-to-end decode throughput (`73.9 -> 78.3 tok/s`) with only `1.4%` (`0.177 ms/step`) repair overhead.

## Actionable Rule

1. Before attempting `M = 1` GEMV kernel substitutions under graph capture, compute achieved DRAM bandwidth (`Bytes_weights / T_gemv`). If already near hardware HBM ceiling, reject backend swaps and attack **weight byte volume** (lower precision quantization, structured compression, or `lm_head` FP8 + top-K repair).
2. Enforce strict VRAM headroom on 8 GB GPUs (`free_vram > 0` after graph capture and KV allocation); discard any run exhibiting host-memory paging thrash (`< 25%` of roofline `tok/s`).
3. Always match warm-steady measurement windows across paired A/B arms (discarding cold first-decode warmup) in the same hardware session.

## Verification & Falsifier

- Profile the decode step with `nsys` and `ncu` (`dram__throughput.avg.pct_of_peak_sustained_elapsed`) to verify whether body GEMVs sit at the HBM ceiling.
- Check `nvidia-smi` / driver free-memory telemetry post-capture to confirm zero unified/host-memory oversubscription.
- Falsifier: if an alternative `M = 1` GEMV kernel cannot beat the incumbent in a paired same-session e2e run despite isolated microbenchmark gains, wave-tail overhead or cache eviction invalidates the substitution.

## Pitfalls

- Isolated `M = 1` GEMV microbenchmarks with warm L2 caches routinely over-predict e2e speedups when full-model weights stream cold from DRAM.
- Comparing against stale cross-day baseline throughput numbers invites false wins/losses due to driver clock drift and thermal throttling; always run paired same-session A/B comparisons.
- Non-GEMM operators totaling `< 10%` of step time (recurrence `3.3%`, attention `2.2%`, norms `0.9%`) cannot move e2e latency past Amdahl's bound regardless of how aggressively they are rewritten.
