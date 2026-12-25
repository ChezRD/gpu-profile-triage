---
id: cpu-gpu-prefill-column-split-needs-join-below-saving
op: gemm.projection
technique: heterogeneous-cpu-gpu-column-split
bottleneck: host-sync
hardware: Apple Silicon unified-memory SoC (M4 10-core GPU: WIN; M1 Pro GPU: ANTI)
regime: long-context dense prefill (B=1, M >= 4095 rows/call, BF16 weights on GPU, FP32 column slice on CPU)
verdict: CONDITIONAL
effect: Splitting 25% of projection output columns onto CPU saved 1.84% paired TTFT on M4 (0.85-0.88x per-call projection time), but regressed M1 Pro by 1.392x at 4K (2082 -> 2898 ms) where a 3.125% control still lost 1.141x due to a ~2.1 ms/call cross-device join penalty exceeding the ~0.8 ms/call CPU saving.
model-scope: dense transformer projections during large-M prefill (thousands of rows per call)
preconditions: Per-call GPU matmul time reduction from offloading a column fraction f strictly exceeds the fixed per-call cross-device synchronization and concatenation join cost; CPU:GPU effective GEMM throughput ratio is roughly >= 1:2.
failure-modes: Porting a calibrated split fraction across different SoC generations without re-measuring join cost; extrapolating isolated per-call matmul speedups to end-to-end TTFT; attempting to tune an adaptive fraction f(L) when even a tiny ~3% control loses to fixed join latency.
---

## Hardware & Mathematical Mechanism

For a dense projection $Y = X W^\top$ with $M \ge 4095$ rows, partitioning output columns into GPU share $(1-f)N$ (BF16) and CPU share $f N$ (FP32) and concatenating the outputs along the column axis obeys:

$$t_{\text{split}}(f) = \max\!\big((1-f)\,t_{\text{GPU}},\; f\,t_{\text{CPU}}\big) + t_{\text{join}}$$

Two opposing hardware effects determine whether $t_{\text{split}}(f) < t_{\text{GPU}}$:
- **Compute saving:** Reducing GPU output columns shrinks GPU matmul execution time by up to $\Delta t_{\text{GPU}} = f\,t_{\text{GPU}}$ (bounded by CPU arm completion $f\,t_{\text{CPU}}$).
- **Cross-device join overhead ($t_{\text{join}}$):** Splitting into a CPU stream forces mid-graph materialization of input $X$ in shared memory, CPU-GPU synchronization barriers, and a GPU-side concatenation re-entering the lazy command graph on **every** projection call.

| Hardware Target | Split Config | Per-Call / e2e Outcome | Physical Cause |
| --- | --- | --- | --- |
| Apple M4 (10-core GPU) | `f = 25%` (`M=4095`) | `0.85–0.88x` per-call `q/k/v/o`; `-1.84%` paired TTFT (bit-identical tokens) | High CPU:GPU ratio; saving exceeds join |
| Apple M1 Pro | `f = 25%` (`4K`) | `2082 -> 2898 ms` (`1.392x` slower) | Join (`~2.1 ms/call`) >> CPU saving (`~0.8 ms/call`) |
| Apple M1 Pro | Calibrated per-role `f` | `1.237x` slower | Join still dominates across 140 calls (`294 ms`) |
| Apple M1 Pro | `f = 3.125%` control | `1.141x` slower | Isolates fixed `~2.1 ms/call` join floor |

Because `140 calls x 2.1 ms/call = 294 ms` of pure join overhead exceeds the entire recoverable projection compute saving on M1 Pro, **no** split fraction $f \in (0, 1)$ can beat GPU-only execution.

## Actionable Rule

1. Before implementing or tuning a CPU/GPU column split on any unified-memory SoC, run a 3-arm screen at the real prefill row count $M$: (a) GPU-only, (b) tiny-fraction control (`f ~ 3%`), and (c) candidate fraction (`f ~ 20–25%`).
2. If the tiny-fraction control (`f ~ 3%`) is slower than GPU-only, **stop immediately**—the loss is fixed cross-device join overhead, not split-ratio miscalibration.
3. Pursue heterogeneous column splitting only when $t_{\text{join}} < f \cdot t_{\text{GPU}}$ (typically requiring a high CPU:GPU GEMM ratio $\ge 1:2$ or a design that eliminates per-call mid-graph materialization and cross-device concatenation).

## Verification & Falsifier

- Measure the tiny-fraction (`3.125%`) control against GPU-only over full prefill layers: `t(3.125%) - t(0%)` directly estimates $t_{\text{join}}$ per layer/call.
- Validate end-to-end paired TTFT across $\ge 10$ interleaved blocks and verify exact token output parity (FP32 CPU vs BF16 GPU rounding must not alter argmax/greedy tokens).

## Pitfalls

- Stronger GPUs with higher core counts (e.g., Pro/Max/Ultra tiers) reduce $t_{\text{GPU}}$ faster than CPU performance scales, shrinking $\Delta t_{\text{GPU}}$ below $t_{\text{join}}$ and flipping a base-SoC win into a regression.
- Measuring a single isolated matmul call hides command-buffer breaks and mid-graph materialization stalls introduced across consecutive transformer layers.
