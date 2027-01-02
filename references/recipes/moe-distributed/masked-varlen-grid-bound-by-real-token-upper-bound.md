---
id: masked-varlen-grid-bound-by-real-token-upper-bound
op: moe.activation
technique: grid-bound-tightening
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell)
regime: decode variable-length masked MoE activation/quantization inside a fixed CUDA-graph allocation slab (e.g., slab=1024, topk=8, real batch B=128)
verdict: CONDITIONAL
effect: Launching a worst-case slab grid (8,192 CTAs) when only 1,024 CTAs hold real routed rows wastes 87.5% of CTAs (~5.9 us of 7.15 us, 82.6%) scanning expert prefix metadata; bounding grid = min(slab_tokens, num_real_tokens) * topk uses a host-known invariant without D2H sync and projects 7.15 -> 1.98 us (-72% kernel, -2.5% local MoE chain).
model-scope: MoE
preconditions: allocated CUDA-graph token slab greatly exceeds real routed tokens (B << slab_tokens); every CTA scans masked_m metadata before early exit; host/graph-bucket already knows a safe upper bound num_real_tokens satisfying sum(masked_m) <= num_real_tokens * topk
failure-modes: reading masked_m back to the host via D2H breaks CUDA graph capture and costs more than the kernel; at large-batch prefill the slab is nearly full so bounding saves nothing; treating the linear CTA-churn projection as a verified end-to-end win before patching and timing
---

## Hardware & Mathematical Mechanism
CUDA-graph-compatible MoE kernels commonly size buffers and launch grids to a static maximum slab envelope:
$$\text{grid}_{\text{slab}} = \text{slab\_tokens} \times \text{top-}k$$
For `slab_tokens = 1024, topk = 8`, the kernel launches `8,192` CTAs regardless of actual batch size. At decode batch $B = 128$, at most `128 * 8 = 1,024` routed expert rows exist. The remaining `7,168` CTAs (**87.5%**) still launch, schedule onto SMs, scan the 32-expert `masked_m` prefix table, discover their index exceeds valid rows, and return empty-handed.

Sweeping real token count $B$ while holding `slab_tokens` fixed exposes a linear latency model:
$$t(B) = t_{\text{empty\_grid}} + c \cdot B$$
Measured on `sm_100` at $B=128$, total kernel time was `7.15 us`, of which `~5.9 us` (**82.6%**) was fixed empty-CTA launch + `masked_m` prefix scan overhead—completely insensitive to uniform vs skewed expert routing, and insensitive to register/compiler tuning (all variants within `+/-0.31%`).

Because total routed rows across all experts obey the strict routing invariant $\sum_e \text{masked\_m}[e] \le \text{num\_real\_tokens} \times \text{top-}k$, tightening the grid per graph bucket to:
$$\text{grid} = \min(\text{slab\_tokens},\; \text{num\_real\_tokens}) \times \text{top-}k$$
preserves exact masked semantics with **zero D2H synchronization** and reduces projected `B=128` latency from `7.15 -> 1.98 us` (`-72%` kernel, `-2.5%` local MoE chain).

## Actionable Rule
1. Count launched CTAs vs active (non-early-return) CTAs in `ncu` at production decode batch sizes.
2. Sweep real token count $B$ at fixed slab size; if latency exhibits a large $B \to 0$ intercept and weak scaling with $B$, grid churn dominates over arithmetic.
3. Prove the upper-bound invariant $\sum_e \text{masked\_m}[e] \le \text{num\_real\_tokens} \times \text{top-}k$ across all padding, token-dropping, and graph-bucket configurations.
4. Tighten the launch grid to `min(slab_tokens, num_real_tokens) * topk` before attempting complex persistent-kernel rewrites.

## Verification & Falsifier
- Verify bit-exact equality (`max_abs == 0`) between the slab-sized grid and bounded grid across uniform, skewed, padded, and edge-case routing distributions.
- Confirm reduced grid wave count and latency in `ncu`/`nsys` on both isolated kernels and the full end-to-end MoE graph before promoting past `CONDITIONAL`.

## Pitfalls
- Issuing a `cudaMemcpyAsync` D2H of `masked_m` to compute exact grid size—this inserts a host-sync stall larger than the entire `7.15 us` kernel and breaks graph capture.
- Assuming register tuning or compiler flags will speed up a kernel spending >80% of its time in empty-CTA scheduling and metadata scans.
