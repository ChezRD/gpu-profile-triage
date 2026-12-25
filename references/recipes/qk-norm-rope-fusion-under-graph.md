---
id: qk-norm-rope-fusion-under-graph
op: rope
technique: op-fusion
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell) and Apple Silicon unified-memory GPU
regime: CUDA-graph decode across batch sizes (B=1 vs B=64, short and 2K contexts) for GQA decoders with per-head Q/K RMSNorm before NeoX RoPE
verdict: CONDITIONAL
effect: Fusing Q/K head RMSNorm and RoPE collapses 368 launches/token (1,137 -> 769), yet under CUDA graph at B=1 saves only ~1% (2.80 -> 2.76 ms/tok); at B=64 the verdict flips—because norm+RoPE GPU-busy bytes scale 64x, the same fusion recovers ~0.28 ms/step (-7.6% short, -4.5% long).
model-scope: dense GQA decoder with per-head Q/K RMSNorm + NeoX RoPE
preconditions: packed QKV layout; fused Q/K RMSNorm+RoPE kernel available; workload has non-trivial GPU-busy share in separate norm+RoPE kernels (large batch B or uncaptured eager path)
failure-modes: assuming launch-count reduction translates to wall speedup inside a CUDA graph at B=1; replacing cheap separate kernels with a heavier fused kernel that raises GPU-busy time even while lowering launch count; extrapolating B=1 graph neutrality to B=64 batched decode (or vice versa)
---

## Hardware & Mathematical Mechanism
Per-head Q/K RMSNorm followed by rotary position embedding (NeoX RoPE) normally dispatches 3 kernels per layer (`q_norm`, `k_norm`, `qk_rope`). Fusing them into a single pass removes intermediate DRAM round-trips on $Q$ and $K$ and eliminates $2L$ kernel launches per step (e.g., `1,137 -> 769`, `-368` launches/token).

Under CUDA graph replay, however, host launch latency is already amortized, so wall-time reduction is governed strictly by **GPU-busy execution savings**:
$$\Delta t_{\text{graph}} = \sum_{\ell=1}^{L} \left( t_{\text{norm},Q} + t_{\text{norm},K} + t_{\text{rope}} - t_{\text{fused}} \right) \propto B \cdot \frac{\text{bytes}(Q, K)}{BW_{\text{DRAM}}}$$

This creates a sharp **batch-size phase transition**:
- **At $B = 1$ (CUDA graph, `sm_100`):** Q/K activation bytes are tiny relative to weight-streaming GEMMs (`mlp.gate_up` dominates). Removing 368 launches moved wall time only `2.80 -> 2.76 ms/tok` (`~1.01x`), and after whole-step graph capture on a serving path with `3.43 ms` total replay, Q/K-norm+RoPE fell below the 5% ceiling. Similarly, on `B=1` unified-memory GPU (`Q16/K8`, `head_dim=128`, BF16), collapsing `26 -> 5` graph primitive nodes yielded `-0.10%` to `-0.73%` (no win).
- **At $B = 64$ (distinct-prompt static batched decode, `sm_100`):** Activation traffic scales $64\times$, making separate norm and RoPE kernels a substantial GPU-busy fraction that graph capture cannot hide. Fusing them recovered `~0.28 ms/step` at both short and long contexts:

| Regime (`B=64`, `sm_100`) | Separate Norm + RoPE | Fused QK-Norm + RoPE | Delta |
|---|---:|---:|---:|
| Short context (`64:256`) | 3.636 ms/step | 3.360 ms/step | -0.276 ms (-7.6%) |
| Long context (`2048:64`) | 6.365 ms/step | 6.077 ms/step | -0.288 ms (-4.5%) |

Numerical fidelity remained well within faithful-fusion tolerances (`Q rel-err = 5.8e-3`, `V` exact, `127/128 = 99.2%` teacher-forced top-1, `0/8` immediate free-running divergences).

## Actionable Rule
1. Under graph capture, score Q/K-norm + RoPE fusion by its **GPU-busy duration share** in `nsys`/`ncu`, never by raw kernel launch count eliminated.
2. Re-evaluate the fusion whenever decode batch size $B$ increases (e.g., $B=1 \to B \ge 32\text{--}64$): a neutral fusion at $B=1$ frequently flips into a top-lever win at high batch sizes.
3. Keep the fused kernel opt-in for $B=1$ graph decode unless the fused implementation strictly lowers device-busy time on that exact shape.

## Verification & Falsifier
- Measure summed GPU kernel duration of `(q_norm + k_norm + rope)` vs `fused_qk_norm_rope` in `nsys` across both $B=1$ and production batched $B$; confirm `sum_gpu_busy(fused) < sum_gpu_busy(separate)`.
- Verify `V` invariance, `Q/K` relative error (`<= 1e-2`), and multi-step teacher-forced top-1 parity (`>= 99%`).

## Pitfalls
- Declaring Q/K-norm+RoPE fusion permanently dead after testing only $B=1$ under CUDA graph, missing a `-7.6%` win at $B=64$.
- Counting graph primitive nodes collapsed (`26 -> 5`) as equivalent to GPU wall-time saved without measuring end-to-end paired latency.
