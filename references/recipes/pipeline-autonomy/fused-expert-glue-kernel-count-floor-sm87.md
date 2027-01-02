---
id: fused-expert-glue-kernel-count-floor-sm87
op: e2e.pipeline
technique: pointwise-chain-kernel-fusion
bottleneck: launch-overhead
hardware: NVIDIA sm_87 (Ampere embedded, Jetson Orin)
regime: iterative flow-matching / diffusion denoise expert, B=1, tiny M (M<=64 tokens) replayed across many layers and steps inside a captured CUDA graph
verdict: WIN
effect: Collapsing per-layer pointwise chains (AdaRMSNorm affine + RoPE) into single fused kernels inside a captured graph cut step latency 347.55 -> 316.00 ms (-31.55 ms, -9.1%; cumulative -13.7% from 365.95 ms) by eliminating a ~3.5 us/kernel in-graph execution floor, while lowering end-to-end relative error from 5.859e-3 to 3.906e-3.
model-scope: iterative denoise / action-expert transformers with per-layer norm-affine, RoPE, and residual pointwise chains at small M
preconditions: token count is tiny (M <= 64) so per-op data (~100 KB) has ~1 us HBM floor and execution is bounded by fixed per-kernel in-graph overhead (~3.5 us on sm_87); loop is captured in a CUDA graph; fused reductions accumulate in FP32 where the reference reduces in FP32
failure-modes: judging fused-kernel numerical fidelity by isolated per-op max|delta| on random inputs instead of end-to-end rollout error; manually forcing intermediate BF16 rounding inside a fused kernel (causes double-rounding drift); fusing tiny-M `act*mul` or GEMM epilogues where savings are ~0; JIT-compiling a custom kernel inside graph capture instead of during side-stream warmup
---

## Hardware & Mathematical Mechanism

Inside a captured CUDA graph, host launch latency is already eliminated, leaving pure GPU execution time. When an iterative expert (e.g., 18 layers $\times$ 10 denoising steps = 180 layer executions, 370 norm sites) operates on tiny sequences ($M = 50, H = 1024$), each pointwise tensor is only $\sim 100\text{ KB}$ ($\sim 1\text{ us}$ at HBM bandwidth). Yet an uncompressed eager AdaRMSNorm (FP32 variance + rsqrt + `(1 + scale) * x + shift`) emits $\sim 9$ tiny kernels and takes **~35 us** inside the graph—governed by a **fixed per-kernel in-graph execution floor of ~3.5 us on `sm_87`**, not memory bandwidth:

$$t_{\text{glue}} \approx N_{\text{layers}} \cdot N_{\text{steps}} \cdot \sum_{\text{ops}} k_{\text{kernels}} \cdot t_{\text{floor}} \quad (t_{\text{floor}} \approx 3.5\text{ us on sm\_87})$$

In-graph microbenchmark ranking at $M = 50$ across 18 layers $\times$ 10 steps:
- AdaRMSNorm affine (370 sites): **12.9 ms**
- RoPE: **8.0 ms**
- Gated residual: **3.6 ms**
- KV concatenation: **3.5 ms**
- `act(gate) * up`: **2.0 ms** (and GEMM+SwiGLU epilogue fusion delivers $\approx 0$ gain at $M=50$, unlike large-$M$ regimes)

**Numerical subtlety of fused precision:** Fusing AdaRMSNorm in FP32 accumulation with a single final BF16 round improves fidelity over the eager BF16-intermediate chain (`relerr 5.859e-3 -> 3.906e-3`). Conversely, fusing RoPE in FP32 is *more accurate* than a BF16-intermediate reference (`q*cos + rotate_half(q)*sin`), so in isolation it drifts away from the BF16 reference (`9.8e-3`); attempting to mimic eager by inserting intermediate BF16 casts double-rounds and worsens drift. Combined norm + RoPE fusion stays well inside tolerance (`3.906e-3`) because norm accuracy recovery dominates the error budget.

## Actionable Rule

1. Rank all in-graph pointwise glue operators with a lightweight in-graph microbenchmark before writing any fused kernel; fuse strictly in descending order of total kernel-count-floor time (AdaRMSNorm affine first, then RoPE).
2. Collapse each multi-kernel pointwise chain into a single kernel that accumulates reductions and affine transforms in FP32 and rounds to BF16 once on output.
3. Warm up and JIT-compile all custom fused kernels on a side stream *before* CUDA graph capture begins, and swap modules/kernels strictly during capture so the reference execution path remains unaltered.
4. Skip GEMM-epilogue `act*mul` fusion at tiny $M \le 64$ unless profiling shows it ranks near the top.

## Verification & Falsifier

- Measure in-graph microbenchmark latency per fused op vs. eager chain; confirm per-site time drops from $\sim k \cdot t_{\text{floor}}$ to $\sim 1 \cdot t_{\text{floor}}$ (e.g., AdaRMSNorm `35 us -> ~4-6 us`).
- Validate end-to-end numerical accuracy against the unoptimized reference across the full iterative rollout (here `relerr 3.906e-3 < 8e-3` threshold), not isolated per-op `max |delta|`.
- Falsifier: if per-op latency scales linearly with tensor bytes ($t \gg 3.5\text{ us}$ per kernel), the regime is bandwidth-bound rather than kernel-count-bound; fuse only to eliminate DRAM round-trips, not launch floors.

## Pitfalls

- Relying on isolated per-op `max |delta|` against a BF16 eager reference, which penalizes genuinely more accurate FP32-accumulating fusions by 1 BF16 ULP.
- Inserting artificial intermediate BF16 casts inside a fused RoPE kernel to chase BF16 eager parity; this introduces double-rounding that increases divergence.
- Triggering first-time kernel JIT compilation inside `cudaStreamBeginCapture`, which aborts capture.
