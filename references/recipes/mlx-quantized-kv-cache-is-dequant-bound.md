---
id: mlx-quantized-kv-cache-is-dequant-bound
op: kv-cache
technique: unfused-kv-quantization-fallback
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (M1 Pro)
regime: B=1 prefill and decode at 1K/4K/16K context with 8-bit group-quantized KV cache lacking a fused quantized attention kernel
verdict: ANTI
effect: Unfused 8-bit KV quantization cuts KV payload by 44% but materializes dequantized K/V before standard SDPA, regressing prefill TTFT by 1.35x (1K), 2.03x (4K), and 1.91x (16K: 18.14 -> 34.63 s) with no statistically valid decode gain (p=0.25) once host-bandwidth-starved baseline outliers are excluded.
model-scope: GQA decoders using group-quantized integer KV caches
preconditions: The runtime attention backend has no fused quantized SDPA kernel and falls back to explicit K/V dequantization followed by dense FP16/BF16 attention.
failure-modes: Benchmarking decode alone while ignoring 2x prefill TTFT regressions; mistaking a compute-bound flat int8 curve vs a bimodal bandwidth-starved BF16 curve (19.65 vs 23.08 ms at 16K) for a real speedup; choosing KV group size 64 without checking accuracy (187/193 failed the 97% bar vs 191/193 passing at group size 32).
---

## Hardware & Mathematical Mechanism

Quantizing K/V tensors to 8-bit integers with per-group scales reduces stored KV memory by ~44%. However, that byte reduction converts into speed **only** if the attention kernel fuses dequantization directly into registers inside the online-softmax $Q K^\top$ / $P V$ tiles.

When the attention dispatch lacks a fused quantized kernel, every attention call executes a two-stage decomposition:
1. Read packed 8-bit K/V + scales and **materialize full FP16/BF16 K/V buffers** back to memory.
2. Execute standard dense SDPA reading those freshly materialized FP16/BF16 buffers.

Total memory traffic increases (8-bit read + 16-bit write + 16-bit read $>$ single 16-bit read) and compute overhead explodes on every prefill chunk:

| Context Length | BF16 KV TTFT | Unfused 8-bit KV TTFT | Ratio |
| --- | ---: | ---: | ---: |
| `1K` | `400.96 ms` | `539.97 ms` | `1.35x` slower |
| `4K` | `2,086.73 ms` | `4,229.28 ms` | `2.03x` slower |
| `16K` | `18,141.56 ms` | `34,632.94 ms` | `1.91x` slower |

### Bimodal Measurement Trap & Group-Size Accuracy Floor

- **Measurement artifact:** At `16K` decode, the unfused 8-bit path is compute-bound (flat latency across host memory states), whereas the BF16 path is memory-bandwidth-bound and bimodal (`19.65 ms` clean vs `23.08 ms` under host contention). Uncontrolled screens that sample the contended BF16 mode fabricate an 8-bit decode win that vanishes under clean paired blocking (`p = 0.25`).
- **Numerical granularity:** Per-group scale granularity governs precision—group size `64` dropped accuracy to `187/193` (below `97%`), whereas group size `32` cleared (`191/193`) at slightly higher scale overhead.

## Actionable Rule

1. Verify at the kernel/dispatch level that quantized KV uses a **fused in-register dequantization SDPA kernel** before adopting KV quantization for speed; reject any unfused dequantize-then-SDPA fallback unless VRAM capacity (not latency) is the sole constraint.
2. Always evaluate **both** prefill TTFT and decode TPOT across `1K/4K/16K` tiers when changing KV storage format.
3. Gate KV quantization group size (e.g., `g=32` vs `g=64`) on end-to-end accuracy before benchmarking throughput.

## Verification & Falsifier

- Inspect the GPU trace / kernel timeline during quantized attention: a valid fused path issues **one** quantized SDPA kernel with zero standalone `dequantize` kernel launches and no temporary FP16/BF16 K/V buffer allocation.
- Measure paired TTFT and TPOT across clean (non-contended) blocks and verify memory read bytes drop proportionally to bit-width reduction.

## Pitfalls

- Checking only decode TPOT hides `1.9x–2.0x` prefill TTFT regressions caused by per-chunk KV materialization.
- Assuming lower stored KV bytes automatically reduce DRAM traffic—unfused dequantization *increases* total memory traffic by adding a full 16-bit write+read round-trip.
