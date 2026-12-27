---
id: d3-partial-half-split-rope
op: rope
technique: partial-rotary-split-half-single-pass-kernel
bottleneck: memory-bandwidth
hardware: GPU (architecture-agnostic, tested on Apple Silicon unified-memory GPU BF16)
regime: partial Rotary Positional Embeddings (d_rot < D) using split-half pairing
verdict: CONDITIONAL
effect: Rotates only the active d_rot/2 coordinate pairs in-place/single-pass while copying the untouched D - d_rot suffix once, avoiding wasted trigonometric work and redundant slice-concatenation memory passes.
model-scope: transformer decoders with partial RoPE (e.g., rotary fraction 25%-50% of head dimension D)
preconditions: rotary dimension d_rot < head dimension D and d_rot is even; split-half pairing layout `(x[i], x[i + d_rot/2])` for `0 <= i < d_rot/2` with identity suffix `x[d_rot : D]`
failure-modes: applying interleaved `(2i, 2i+1)` pairing instead of split-half `(i, i + d_rot/2)` silently corrupts attention logits; slicing, rotating, and concatenating via separate ops doubles DRAM traffic on the unrotated suffix; computing cos/sin in BF16 instead of FP32 introduces phase drift at long sequence positions
---

## Hardware & Mathematical Mechanism

For a head vector $x \in \mathbb{R}^D$ with partial rotary dimension $d_{\text{rot}} < D$ and split-half layout, the transform at token position $p$ is:

$$\begin{aligned}
y_i &= x_i \cos\theta_{p,i} - x_{i + d_{\text{rot}}/2} \sin\theta_{p,i}, & 0 \le i < \frac{d_{\text{rot}}}{2} \\
y_{i + d_{\text{rot}}/2} &= x_i \sin\theta_{p,i} + x_{i + d_{\text{rot}}/2} \cos\theta_{p,i}, & 0 \le i < \frac{d_{\text{rot}}}{2} \\
y_j &= x_j, & d_{\text{rot}} \le j < D
\end{aligned}$$

Unfused execution splits $x$ into `[x_rot, x_pass]`, rotates `x_rot`, and concatenates `[y_rot, x_pass]`, reading and writing the untouched suffix $D - d_{\text{rot}}$ an extra time (plus temporary allocation for `y_rot`). For a 50% partial RoPE head, this adds ~50-100% avoidable memory traffic.

Assigning one thread/work-item per rotary pair ($0 \le i < d_{\text{rot}}/2$) to load both halves $(x_i, x_{i+d_{\text{rot}}/2})$, compute the 2D rotation in FP32, and store both outputs — alongside one work-item per suffix element ($d_{\text{rot}} \le j < D$) performing a single coalesced copy (or zero-touch when executed in-place) — hits the minimum memory traffic floor:
- **Out-of-place:** $2 \cdot D \cdot \text{sizeof}(T)$ bytes per head-token.
- **In-place:** $2 \cdot d_{\text{rot}} \cdot \text{sizeof}(T)$ bytes per head-token (zero traffic on the suffix).

## Actionable Rule

1. Map thread indices over $[0, d_{\text{rot}}/2)$ to rotate split-half pairs $(i, i + d_{\text{rot}}/2)$ in FP32 before rounding back to BF16/FP16.
2. When mutating Q/K buffers in place, do not touch elements $[d_{\text{rot}}, D)$ at all; when writing to a new destination buffer, copy $[d_{\text{rot}}, D)$ in the same kernel launch using coalesced vector loads/stores.
3. Compute or store $\cos\theta_{p,i}, \sin\theta_{p,i}$ in FP32 so long-context positions do not suffer BF16 phase quantization.

## Verification & Falsifier

- Compare both rotary halves $[0, d_{\text{rot}}/2)$, $[d_{\text{rot}}/2, d_{\text{rot}})$ and the unchanged suffix $[d_{\text{rot}}, D)$ against an FP64 reference across multiple positions (including $p = 0, 1$, mid-context, and max context).
- Verify bit-exact identity on the suffix $[d_{\text{rot}}, D)$ and $\le 1\text{ ULP}$ BF16/FP16 error on the rotated prefix.
- Confirm via GPU profiler that only a single kernel executes with DRAM bytes matching the theoretical $2D$ (out-of-place) or $2d_{\text{rot}}$ (in-place) floor.

## Pitfalls

- Confusing split-half RoPE `(i, i + d_rot/2)` with interleaved RoPE `(2i, 2i+1)` passes shape checks but destroys model accuracy.
- Computing $p \cdot \text{inv\_freq}_i$ in BF16 or FP16 loses fractional phase bits past $p \approx 2048$.
- Uncoalesced strided accesses when head dimension is non-contiguous degrade achieved bandwidth below the theoretical floor.
