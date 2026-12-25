---
id: causal-axis-context-kv-cache-denoise
op: kv-cache
technique: causal-axis-context-kv-caching
bottleneck: compute-bound
hardware: NVIDIA sm_100 (Blackwell)
regime: iterative causal-frame diffusion rollout, B=1, saturated sliding window T=32, 10 denoising steps/frame under graph replay
verdict: WIN
effect: Cuts saturated frame latency from 123.73 to 39.49 ms (-68.08%, denoiser forward 12.37 -> 3.95 ms, GPU busy 127.05 -> 39.72 ms) with 0.0 rel-L2 numerical drift across 200-frame rollouts, even as launches/frame rise from 8430 to 8692.
model-scope: diffusion transformer with causal frame axis (diffusion forcing, autoregressive world models)
preconditions: Attention is strictly causal along the axis rewritten by the inner denoising loop; only the final position is mutated per step; prefix positions and their conditioning remain invariant across inner steps; saturated window has fixed shape
failure-modes: Enabling top-left causal masking at q_len=1 masks all keys except position 0; unkeyed caches silently serve stale context on window slides; recomputing linear projections at M=1 vs M=32 introduces GEMM rounding drift that compounds across long feedback rollouts; capturing shared K/V buffers inside a graph-private memory pool causes cross-graph memory aliasing
---

## Hardware & Mathematical Mechanism
In a causal-frame iterative denoiser (e.g., 16 spatiotemporal transformer blocks, sliding window $T=32$, $S=10$ denoising steps per frame), spatial attention, layer norms, MLPs, and per-frame conditioning operate independently per frame, while temporal attention is strictly causal. When only the last frame $x_{:, T-1}$ is denoised across steps $s = 1 \dots S$ and prefix frames $x_{:, 0:T-1}$ have constant noise level and conditioning, the fraction of redundant device work is:
$$f_{\text{redundant}} = \frac{S - 1}{S} \cdot \frac{T - 1}{T} = \frac{9}{10} \cdot \frac{31}{32} = 87.2\%$$
Running the full $T=32$ body on step 1 populates persistent post-projection, post-rotary $K, V$ buffers for positions $0 \dots T-2$. Steps $2 \dots S$ execute an incremental $T=1$ body on $x_{:, T-1}$, append the new key/value slice at index $T-1$, and attend over all $T$ positions without recomputing prefix activations.

Because the incremental $T=1$ body issues nearly the same number of kernels (`867` vs `843` per forward; `8692` vs `8430` per frame), speedup is bounded by small-grid occupancy latency (`~3.4 us`/kernel): incremental forward is `4.3x` faster rather than `32x`, proving that launch count is a topology descriptor rather than an optimization objective when GPU busy is near `99.4%`.

## Actionable Rule
1. **Prove causality empirically first:** perturb only the last frame and assert bitwise equality on all prefix outputs; perturb position $T-2$ and assert the last frame changes (non-vacuity check); assert prefix inputs and conditioning are bitwise identical across inner steps.
2. **Key cache reuse on device:** combine bitwise equality checks on invariant prefix slices (`x[:, :-1]`, noise levels, conditioning) with a single device-side logical `AND` reduction and one scalar host readback (avoiding three separate pipeline drains). Any mismatch or `NaN` (which compares unequal) triggers a full refill.
3. **Disable top-left causal masking on incremental attend:** at `q_len=1`, pass `is_causal=False` over the full `[0..T-1]` K/V buffer.
4. **Preserve exact GEMM shapes for invariant projections:** cache the last row of any conditioning linear layer whose batch dimension would change (e.g., `M=32 -> M=1`) from the full pass so rounding remains bitwise identical.
5. **Allocate shared K/V buffers outside graph captures:** capture the full-window (`T=32`) and incremental (`T=1`) bodies as two separate graphs reading/writing persistent eagerly allocated fixed-address buffers; keep variable-shape ramp steps (`T=1..31`) eager.

## Verification & Falsifier
- Validate bitwise parity (`rel-L2 = 0.0`, zero differing output bytes) at full production rollout length (e.g., 200 frames, not only short 36-frame smoke tests) plus a negative control that perturbs cached state and confirms high error (`rel-L2 ~ 0.67`).
- Confirm in `nsys` that GPU busy drops proportionally (`127.05 -> 39.72 ms/frame`) while per-step kernel count remains near-constant.

## Pitfalls
- A shape change (`M=32` vs `M=1`) in a small projection (e.g., `Linear(25, 1024)`) can pass a 36-frame gate at `0.0` error yet diverge to `rel-L2 = 1.637e-1` over 200 autoregressive feedback frames.
- Using `is_causal=True` with `q_len=1` silently attends only to frame `0` under top-left mask alignment.
- Allocating cached K/V tensors inside one captured graph's private pool corrupts memory when replayed alongside the second graph.
