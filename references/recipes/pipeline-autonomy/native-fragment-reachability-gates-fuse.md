---
id: native-fragment-reachability-gates-fuse
op: e2e.pipeline
technique: regime-split-kernel-reachability-gating
bottleneck: measurement
hardware: GPU (NVIDIA sm_100 / sm_103, Apple Silicon unified-memory GPU)
regime: operator fusion nomination across distinct prefill, graph-decode, and distributed TP/DP/EP serving paths
verdict: ANTI
effect: Proving regime-split dispatch counts prevents zero-ceiling fusions: of six native ops (add-RMSNorm, QK-norm, RoPE+KV-store, KV-store, SwiGLU), only SwiGLU executed in graph-decode (144 calls vs 0 for the others), giving a 160 KB/layer QK-norm+RoPE fusion a 0% decode ceiling; similarly, M16/M32 MoE kernels winning +8.25% in isolation got 0 hits under TP8/DP8/EP8 serving where local rank M=1..2.
model-scope: dense GQA decoder, MoE, and diffusion/VAE pipelines
preconditions: distinct execution paths exist for prefill vs captured graph decode, or distributed parallelism splits global batch into smaller per-rank local M; target metric focuses on a specific regime
failure-modes: assuming an enabled code path executes without measuring per-regime kernel launch counts; counting calls during CUDA-graph replay (which bypasses host dispatch) instead of graph capture; extrapolating global batch size to per-rank local kernel M under TP/DP/EP; treating source-level logical view counts (e.g., 11,844 views) as physical device copies or removable GPU time
---

## Hardware & Mathematical Mechanism

For any target end-to-end metric $T_{\text{metric}}$, the absolute upper bound on speedup from fusing two adjacent operators $A \to B$ is strictly gated by their **actual executed boundary time on that metric's path**:

$$\Delta_{\max}(A \to B \mid \text{metric}) = \frac{N_{\text{reached}}(\text{metric}) \cdot t_{\text{boundary}}(A, B)}{T_{\text{metric}}}$$

If $N_{\text{reached}}(\text{metric}) = 0$, the ceiling is identically **0%**, regardless of how expensive $A$ or $B$ is in isolation or in another regime. Four recurring hardware/runtime mechanisms produce zero-reachability illusions:

1. **Prefill vs captured-decode path divergence:** On a dense GQA decoder ($B=16$), profiling dispatch counts split by regime (during **graph capture** vs **batched prefill**) revealed:

   | Native op | Graph-decode capture calls | Batched-prefill calls |
   |---|---:|---:|
   | SwiGLU | 144 | 0 |
   | QK-norm / RoPE+KV-store / KV-store | 0 | 144 |
   | Add-RMSNorm (A / B) | 0 | 288 |

   Although fusing QK-norm + RoPE+KV-store eliminated 160 KB/layer (~0.06 ms/layer at $B=16$) and accounted for 22.5% of the native fragment in prefill, decode already routed through a separate fused prelude, leaving SwiGLU bounded only by external GEMMs (0 fusible native boundaries).
2. **Distributed local-M shrinkage:** Under TP8/DP8/EP8 serving on `sm_103`, an MoE GEMM kernel specialized for $M=16/32$ (which improved isolated GEMM p50 by 8.25%, containing graph region by 5.89%, and `ncu` kernel duration by 13.92%) received **zero hits** in production because distributed sharding reduced per-rank local token buckets to $M \in \{1, 2\}$.
3. **Logical source ops vs physical GPU work:** Counting 11,844 source-level prefix-view constructions in a lazy-graph decoder did not establish physical copies; eliminating them preserved all outputs but measured ratio 1.0063 (upper 95% CI 1.0197, no speedup).
4. **Silent priority shadowing / fallback:** When multiple dispatch seams exist, a higher-priority selector or missing AOT binary can silently route execution to a fallback kernel while leaving the candidate's counter at zero.

## Actionable Rule

1. Before writing a fusion or custom kernel, record actual **per-regime GPU kernel launch counts and local per-rank tensor shapes** on the exact target workload (`nsys`/profiler trace during eager prefill and during CUDA-graph capture, never replay alone).
2. Map the full production launch trace (e.g., all 228 launches of a decoder pass) to executed operator regions before nominating fusions.
3. Compute $\Delta_{\max} = N_{\text{reached}} \cdot t_{\text{boundary}} / T_{\text{metric}}$ strictly from reached launches; discard any candidate whose reached ceiling falls below the noise floor.

## Verification & Falsifier

- Snapshot per-op execution counters or inspect `nsys` kernel symbol histograms separately for prefill and graph capture; verify $N_{\text{reached}} > 0$ on the target metric path before and after integration.
- Under TP/DP/EP serving, log the runtime histogram of per-rank local $M$ (not global batch size) before selecting tile dimensions ($B_M$).
- Falsifier: if the candidate kernel emits zero launches in the production trace, any end-to-end timing difference is measurement noise, not candidate effect.

## Pitfalls

- Configuration/code presence never proves runtime reachability; silent fallbacks and higher-priority megakernels routinely shadow candidate seams.
- Counting host-level view or wrapper invocations conflates metadata operations with physical GPU kernel launches and DRAM traffic.
- Re-open a zero-reachability rejection only if upstream routing changes move the ops onto the target metric's path or the optimization objective shifts to the regime where they execute (e.g., TTFT/prefill).
