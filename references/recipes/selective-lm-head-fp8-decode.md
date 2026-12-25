---
id: selective-lm-head-fp8-decode
op: gemm.projection
technique: selective-fp8-lm-head-with-top-k-bf16-dot-repair
bottleneck: memory-bandwidth
hardware: NVIDIA sm_120 (Blackwell 8 GB Laptop GPU)
regime: B=1, M=1 graph-captured decode with large untied vocabulary lm_head (~1 GiB BF16 weights/token, hidden=2048)
verdict: CONDITIONAL
effect: Quantizing only the decode lm_head to row-wise FP8 halves its ~1 GiB/token weight traffic (1.65x microbench), and adding dynamic top-4 BF16 logit repair restores 99.2% top-1 parity (pure FP8 failed at 97.7%) while raising 4K/8K decode from 75.8/71.9 to 84.2/81.3 tok/s; replacing the tiny K=4 repair GEMM (18.8% of 4K GPU time) with row-wise FP32 dot products adds another +4.5-5.4% at 8K (79.2 -> 82.8-83.5 tok/s).
model-scope: large-vocabulary dense and hybrid decoders with untied lm_head weights
preconditions: M=1 decode is weight-bandwidth bound and the lm_head accounts for a dominant share of per-token weight bytes; hardware supports row-wise FP8 GEMM; top-K candidate BF16 repair runs inside the captured decode graph without host sync.
failure-modes: Shipping pure row-wise FP8 lm_head without top-K repair fails greedy accuracy gates on close argmax ties (97.7% vs 98% bar); using K=1 repair still fails accuracy; implementing K=4 repair as a tiny GEMM wastes ~18.8% of GPU-busy time in underfilled GEMM launch/tile overhead; widening FP8 to MLP/recurrent layers without re-gating risks accuracy collapse.
---

## Hardware & Mathematical Mechanism

For a large-vocabulary decoder with untied `lm_head` weights (e.g., $V \approx 150\text{K–250K}, H = 2048$), `lm_head` alone streams `~1 GiB` of BF16 weights per generated token at `M=1`—completely memory-bandwidth bound ($I \approx 1\text{ FLOP/byte}$).

Quantizing **only** the decode `lm_head` weight matrix to row-wise FP8 E4M3 halves its DRAM read bytes (`~1 GiB -> ~512 MiB`), yielding a `1.65x` isolated `M=1` kernel speedup while leaving attention, recurrent layers, MLP, and prefill untouched in BF16.

### Why Pure FP8 Fails Argmax and How Top-$K$ Repair Fixes It

Because FP8 E4M3 has only 3 mantissa bits, near-tie logits among the top few vocabulary candidates can invert ordering:
- **Pure FP8 `lm_head`:** `125/128` (`97.7%`) top-1 agreement—fails a `98%` greedy parity gate.
- **FP8 `lm_head` + Top-$K$ BF16 Repair:** Gather the top-$K$ FP8 logit indices on-device, recompute exact dot products for those $K$ rows using the resident BF16 `lm_head` weights, scatter the exact logits back, and take `argmax`.

| Repair Configuration | Top-1 Parity | `4K` / `8K` Decode Throughput | Notes |
| --- | ---: | ---: | --- |
| BF16 `lm_head` baseline | `99.2%` (`127/128`) | `75.8 / 71.9 tok/s` | `~1 GiB` weight read/token |
| Pure FP8 `lm_head` (`K=0`) | `97.7%` (`125/128`, **FAIL**) | — | Close argmax tie flips |
| FP8 + `K=1` repair | **FAIL** | — | Cannot fix swaps where true #1 ranks #2..#4 |
| FP8 + `K=2` repair | PASS | No gain over `K=4` | Marginally lower repair safety |
| FP8 + `K=4` tiny GEMM repair | `99.2%` (`127/128`, `254/256`) | `84.2 / 81.3 tok/s` | Repair GEMM takes `18.8%` of `4K` GPU time |
| FP8 + `K=4` row-wise FP32 dot repair | `99.2%` (`127/128`) | `82.8–83.5` vs `79.2 tok/s` matched `8K` (`+4.5–5.4%`) | Eliminates tiny-GEMM launch/tile tax |

Computing $K=4$ rows of length $H=2048$ is only `8,192` FMAs (`16 KB` of BF16 weights). Dispatching a full tiled GEMM for `[1, 2048] x [4, 2048]^T` severely underfills Tensor Cores and accounts for `18.8%` of `4K` GPU-busy time; a lightweight row-wise FP32 dot-product kernel eliminates that overhead cleanly inside the captured graph.

## Actionable Rule

1. Restrict row-wise FP8 decode quantization selectively to the bandwidth-dominant `lm_head` first before touching internal transformer layers.
2. Always pair FP8 `lm_head` with on-device dynamic top-$K$ (`K=4`) BF16 logit recomputation and scatter prior to `argmax`, keeping $K$ configurable and reporting pure-FP8 accuracy separately.
3. Implement the tiny-$K$ (`K <= 8`) repair pass as a direct row-wise FP32 dot-product kernel rather than invoking a general tiled GEMM library.

## Verification & Falsifier

- Validate teacher-forced top-1 greedy parity across $\ge 128$ and $\ge 256$ tokens against the BF16 reference, confirming pure-FP8 failure (`< 98%`) and `K=4` restoration (`>= 99%`) alongside a negative control.
- Profile inside the captured decode graph with `nsys`/`ncu` to confirm the `K=4` repair step drops well below `5%` of GPU-busy time when switched from tiny GEMM to row-wise FP32 dot products.

## Pitfalls

- Retaining both BF16 and FP8 copies of a `1 GiB` `lm_head` adds `~512 MiB` of resident VRAM—verify headroom on 8 GB GPUs so extra weights do not trigger allocator oversubscription.
- Assuming tiny `K=4` linear projections are negligible inside a CUDA graph ignores fixed tile setup and CTA underutilization (`18.8%` of step time).
