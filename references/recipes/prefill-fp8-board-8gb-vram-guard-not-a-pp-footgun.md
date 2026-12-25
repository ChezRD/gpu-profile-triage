---
id: prefill-fp8-board-8gb-vram-guard-not-a-pp-footgun
op: gemm.projection
technique: vram-gated-fp8-weight-prep-and-warm-measurement
bottleneck: memory-capacity
hardware: NVIDIA sm_120 (Blackwell 8 GB VRAM)
regime: prefill B=1 at 4K context with CUDA graph capture under an 8 GB VRAM ceiling
verdict: CONDITIONAL
effect: On an 8 GB sm_120 GPU, apparent 20x-340x prefill collapses (21.8-24 tok/s, ~180 s) are cold-start JIT + graph-capture artifacts (`warmup=0`) affecting BF16 and FP8 equally; steady-state rowwise FP8 matches BF16 (7713 vs 7741 tok/s, 0.996x) when unfused activation-quantization eats the 0.22-0.59x FP8 GEMM gain, while the real hazard is VRAM exhaustion (dual BF16+FP8 weights drive free VRAM 3.51 -> 0.00 GB, peak 7.83/8.55 GB).
model-scope: hybrid linear-attention (GDN) + periodic full-attention decoders and dense decoders on 8 GB GPUs
preconditions: 8 GB VRAM budget where model weights consume ~3.8 GB; prefill runs FP8 projections alongside BF16 fallback/decode weights; block-scaled FP8 weight preparation would allocate an additional ~4 GB copy
failure-modes: benchmarking prefill with warmup=0 / repeats=1 (absorbs ~180 s one-time JIT + graph capture into a single arm and fabricates a 20x regression); gating block-scaled FP8 weight preparation solely on library availability without checking free VRAM (causes immediate OOM on 8 GB GPUs); assuming fast FP8 scaled-matmul microbenchmarks deliver end-to-end speedup when activation quantization runs unfused
---

## Hardware & Mathematical Mechanism

Two independent hardware effects frequently get conflated on 8 GB `sm_120` GPUs running FP8 prefill:

1. **Cold-start JIT + capture contamination vs. steady-state parity:** At `warmup=0, repeats=1`, a single 4K prefill absorbs ~180 s of one-time kernel JIT compilation and CUDA graph capture, dropping measured throughput to **21.8 tok/s** (BF16) and **24 tok/s** (FP8). Comparing one cold arm against one warm arm fabricates a 20x–340x throughput "crater". Under proper warm steady-state timing (`warmup >= 1`, median-of-3, 4096-token prefill):

| Configuration (warm median-of-3, 4K prefill) | Prompt tok/s | Relative |
|---|---:|---:|
| BF16 baseline | **7,740.8** | 1.000x |
| Rowwise FP8 prefill (unfused act-quant) | **7,713.4** | 0.996x |

Hardware FP8 scaled matmul on `sm_120` is genuinely fast (`0.22–0.59x` BF16 microbenchmark latency), so FP8 projections should yield ~1.10x prefill speedup; however, without a fused per-token activation-quantization kernel, multi-pass eager `amax / divide / cast` overhead consumes the entire ~10% GEMM gain.

2. **8 GB VRAM capacity cliff:** Retaining rowwise FP8 projection copies alongside BF16 weights expands allocated VRAM from `3.76 GB` to `4.85 GB` (`7.83 GB` peak / `8.55 GB` total, driving free VRAM `3.51 -> 0.00 GB`). Enabling block-scaled FP8 weight preparation (which requires an additional `+4 GB` transformed weight buffer) purely on kernel-library presence will immediately OOM any 8 GB GPU.

## Actionable Rule

1. Enforce `warmup >= 1` (covering JIT compilation and CUDA graph capture) and multi-repeat medians on every prefill benchmark; never compare a cold-start run against a warm run.
2. Gate block-scaled FP8 weight preparation at model load time on **both** hardware/kernel availability **and** a free-VRAM threshold (e.g., `free_vram >= 12.0 GB`): large-VRAM GPUs (`sm_90`/`sm_100`) keep block-scaled FP8, while 8 GB GPUs automatically downgrade to zero-extra-copy rowwise or BF16 without adding any host sync on the captured hot path.
3. On 8 GB cards, recover real FP8 prefill speedup by (a) replacing multi-pass activation quantization with a single-pass fused per-token FP8 quantization kernel, and (b) freeing redundant BF16 weight copies for layers executed purely in FP8.

## Verification & Falsifier

- Instrument VRAM at load boundaries (`base_weights`, `post_fp8_init`, `peak_prefill`, `free_vram`) and confirm the load-time VRAM guard skips `+4 GB` block-scaled weight prep when `free_vram < threshold` with zero hot-path host syncs.
- Run paired warm benchmarks (`warmup >= 1, repeats >= 3`) alongside `nsys` to confirm JIT and graph capture occur strictly outside the timed window.
- Falsifier: if BF16 and FP8 both exceed 100 s on repeat 0 and drop to ~0.53 s on repeat 1, any apparent 20x difference was cold-start contamination rather than kernel throughput.

## Pitfalls

- Toggling a GEMM backend switch that is dead code on a rowwise-only model path and crediting it for a warm-vs-cold measurement jump.
- Placing a runtime `cudaMemGetInfo` VRAM query inside a CUDA-graph-captured prefill body instead of once at model load time (breaks graph capture or adds host sync).
- Evaluating FP8 GEMM microbenchmarks (`0.22–0.59x` BF16) without including activation quantization time in the operator budget.
