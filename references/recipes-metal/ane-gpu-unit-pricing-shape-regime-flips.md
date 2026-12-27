---
id: ane-gpu-unit-pricing-shape-regime-flips
op: gemm.projection
technique: heterogeneous-accelerator-unit-pricing
bottleneck: dispatch-fallback
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU)
regime: per-op unit pricing across decode/verify (M in {1, 8}) and prefill (T in {512, 1408}), FP16/BF16/INT8 per-channel
verdict: CONDITIONAL
effect: NPU FP16 beats GPU on MLP/attention projection GEMMs across buckets (1.15-7.3x, up to 11x where GPU hits slow split-K) but loses 3-4x on elementwise norms/RoPE once placed; small-M norms/RoPE and narrow N=256 decode GEMMs silently fall back to CPU; NPU-to-GPU handoff adds 1.8-3.1 ms at T=1408 (~40% of down-projection time)
model-scope: SwiGLU dense GQA decoders (hidden 2048-2560, intermediate 6144-9216)
preconditions: paired same-process same-seeded measurements; per-program hardware placement verified before timing; FP16 NPU conv layout with K split <= 4096; handoff copy/transpose cost included in any cross-engine schedule
failure-modes: mistaking CPU-fallback latency for NPU speed; omitting per-handoff copy/transpose cost in split schedules; assuming INT8 per-channel accelerates compute-bound prefill; selecting BF16 over FP16 on GPUs where FP16 is both faster and higher-precision; trusting noisy host wired-memory deltas on a shared system
---

## Hardware & Mathematical Mechanism

Heterogeneous unified-memory SoCs exhibit sharp winner flips across `(op class, M bucket, output width N, actual device placement)`:

- **Weight-bandwidth vs dispatch overhead:** NPU inference has low fixed launch overhead and runs `M = 1` GEMMs near its weight-bandwidth limit (`~50 GB/s`), whereas GPU small-`M` kernels are dispatch-bound and narrow-`N` projections (`N = 256, K = 2048`) can fall into inefficient split-K GPU kernel regions near `T = 512`.
- **Elementwise arithmetic intensity:** Norms and RoPE stay below the NPU tiny-program placement threshold at `M in {1, 8}` (silently falling back to CPU). At `T >= 512` they place on NPU but have low FLOP/byte intensity, where GPU FP32 accumulators win by `3-4x`.
- **Quantized weight edge:** Per-channel INT8 weights halve compiled program bytes (`24 -> 12 MB` per MLP projection), yielding `1.5-1.6x` speedup only in weight-bandwidth-bound decode (`M in {1, 8}`) at `~4.3x` higher numerical error than GPU BF16, and only `1.0-1.3x` in compute-bound prefill.
- **Cross-engine handoff:** Moving activations from NPU layout back to GPU (host view + transpose/cast + synchronize) costs `1.8-3.1 ms` at `T = 1408` (~40% of a `down_proj` NPU execution), dominating naive op-level splits.

| Regime (`hidden=2048, inter=6144`) | NPU FP16 | GPU BF16 (FP16) | Winner |
| --- | --- | --- | --- |
| MLP gate/up/down (`M=1,8 / T=512 / T=1408`) | `0.54-0.58 / 2.8-3.0 / 6.4-7.3 ms` | `0.65-0.75 (0.48-0.50) / 3.8 / 9.8 ms` | NPU `1.15-2.16x` |
| `q_proj` (`N=2048, M=1 / M=8`) | `0.30 / 0.27 ms` | `1.49 / 1.98 ms` | NPU `5.0-7.3x` |
| `k_proj` (`N=256, T=512`) | `0.50 ms` (on-NPU) | `5.52 ms` (slow split-K) | NPU `11x` |
| `k/v_proj` (`N=256, M=1`) | `0.047 ms` (**CPU fallback**) | `0.33 ms` | Invalid as NPU price |
| RMSNorm / RoPE (`M=1,8`) | **CPU fallback** | `0.16-0.18 ms` | GPU (avoid CPU illusion) |
| RMSNorm / RoPE (`T=512 / T=1408`) | `0.97 / 2.53 ms`, `1.02 / 2.56 ms` | `0.29 / 0.61 ms`, `0.39 / 0.88 ms` | GPU `3-4x` |
| SDPA (`T=1408`, GPU-only) | — | `2.78 ms` BF16 / `2.74 ms` FP16 | GPU FP16 (`~8x` lower error) |

## Actionable Rule

1. Price every `(op, M, N, K)` cell paired (same process, same seeded tensors, `5` warmup + `15` timed iterations, median and IQR) on both accelerators before scheduling.
2. Keep elementwise ops (RMSNorm, RoPE) and attention on GPU FP16; offload only large GEMM blocks to NPU when the end-to-end gain exceeds the measured cross-engine handoff cost (`t_handoff = 1.8-3.1 ms` per boundary at `T = 1408`).
3. Use GPU FP16 instead of BF16 when hardware FP16 provides equal/faster throughput and `~8x` lower numerical error (10-bit vs 7-bit mantissa).
4. Bound NPU memory residency statically via `compiled_program_bytes * N_resident_layers` rather than noisy host wired-memory counters.

## Verification & Falsifier

- Query the accelerator compute-placement planner for every compiled program and cross-check `CPU_time / wall_time`; reject any "NPU" measurement with significant CPU time as a silent fallback.
- Validate composite schedules end-to-end including every layout transpose and synchronization boundary; falsify a split if `t_npu_stage + t_handoff >= t_gpu_stage`.

## Pitfalls

- Silent CPU fallback can appear artificially fast (e.g., `0.047 ms` for `k_proj` at `M = 1`) and corrupt unit-pricing models if placement is unverified.
- Unit tables are never additive without boundary pricing: omitting the ~40% handoff tax at `T = 1408` overestimates split-schedule gains.
- Per-channel INT8 NPU weights help decode bandwidth, not compute-bound prefill, and carry a ~4.3x accuracy penalty relative to GPU BF16.
