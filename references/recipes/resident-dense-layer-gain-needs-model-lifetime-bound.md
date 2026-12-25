---
id: resident-dense-layer-gain-needs-model-lifetime-bound
op: e2e.pipeline
technique: block-scoped-prepared-weight-lifetime
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU (M4, 16 GiB unified memory)
regime: 32-layer diffusion transformer (T=1024/2304 image tokens, 128/512 text tokens, BF16 activations over Q4 base weights)
verdict: CONDITIONAL
effect: Pre-preparing dense BF16 weights for a custom 64x64x32 GEMM sped up a single warm resident block by 9.97-10.47% (e.g., 372.43 -> 335.31 ms), but retaining prepared weights across all 32 blocks consumed 13 GiB on a 16 GiB host and failed at 0/40 steps; bounding weight preparation to single-block scope completed both resolutions with exact RGB and 1.47-6.34% end-to-end reduction.
model-scope: multi-layer diffusion transformers and streaming quantized models on capacity-limited unified-memory GPUs
preconditions: Prepared dense/repacked weight buffers fit comfortably alongside base Q4 weights, activations, and decoder/VAE only when scoped to a single block (or explicitly budgeted across all layers); GEMM dimensions satisfy tile alignment (M, N multiples of 64; K multiple of 32).
failure-modes: Extrapolating a warm single-resident-layer speedup percentage linearly across all 32 layers while ignoring one-time preparation cost and 32x memory accumulation; accumulating 13 GiB of private prepared weights on a 16 GiB host alongside Q4 weights + VAE; misattributing a capacity-induced crash to a kernel correctness bug; claiming an un-paired epilogue variant beats a baseline without direct A/B pairing.
---

## Hardware & Mathematical Mechanism

A custom tiled BF16 GEMM (`64x64x32` NT tile, FP32 accumulation, BF16 store; $M, N \equiv 0 \pmod{64}, K \equiv 0 \pmod{32}$) operating on pre-repacked dense BF16 weights (`QKV`, `gate/up`) eliminates runtime dequantization and suboptimal layout strides inside a single resident transformer block:

| Single Resident Block Shape (`T_img / T_text`) | Baseline Block | Prepared-Weight Custom GEMM | Reduction |
| --- | ---: | ---: | ---: |
| `T=1024`, short text | `145.35 ms` | `130.51 ms` | `-10.21%` |
| `T=1024`, long text | `147.42 ms` | `131.99 ms` | `-10.47%` |
| `T=2304`, short text | `366.63 ms` | `328.38 ms` | `-10.43%` |
| `T=2304`, long text | `372.43 ms` | `335.31 ms` | `-9.97%` |

However, a **single-block resident benchmark** hides two system-level costs that govern full-model scaling over $L = 32$ blocks:
1. **Lifetime memory scaling ($O(L)$ vs $O(1)$):** Keeping prepared dense BF16 weights resident for all `32` blocks simultaneously consumes **`13 GiB`** of private weight storage *on top of* the base Q4 weights, intermediate activations, and VAE—exceeding a `16 GiB` unified-memory host and failing before finishing step `1/40`.
2. **Streaming preparation amortization:** If weights must be decoded/prepared per block to stay within `16 GiB`, the single-block preparation cost $t_{\text{prep}}$ must be strictly smaller than the block's compute saving $\Delta t_{\text{block}}$ across the denoising steps executed on that block.

Bounding prepared-weight lifetime strictly to **block scope**—materializing one block's prepared tensors inside a scoped lifetime, evaluating the block, releasing temporary decoded arrays immediately before moving to the next block, and falling back to the standard path for non-tile-multiple shapes—caps extra memory at $1/L$ (`~400 MiB`), completes both `1024`- and `2304`-token images with exact RGB outputs, and preserves `1.47%` (small) to `6.34%` (wide) net end-to-end reduction.

## Actionable Rule

1. Before scaling a prepared-weight kernel from 1 resident layer to an $L$-layer model, compute exact peak memory:
   $$M_{\text{peak}} = M_{\text{base\_weights}} + M_{\text{activations}} + M_{\text{VAE/KV}} + k \cdot M_{\text{prepared\_block}}$$
   where $k = L$ for persistent caching and $k = 1$ for block-scoped streaming.
2. Whenever $k = L$ threatens host/VRAM capacity, enforce **strict block-scoped lifetime** ($k = 1$): evaluate each block and explicitly release its prepared buffers before preparing the next block.
3. Include cold preparation latency and peak memory telemetry in every transfer benchmark; route non-aligned shapes (`M, N % 64 != 0` or `K % 32 != 0`) cleanly to the fallback kernel.

## Verification & Falsifier

- Measure full-model end-to-end wall time (including preparation) and peak resident/driver memory across all $L$ blocks on the smallest target RAM configuration (`16 GiB`), verifying zero OOMs and bit-exact/exact-RGB output parity.
- Compare `t_prep + t_custom_block` vs `t_baseline_block` directly to verify streaming preparation pays for itself per block.

## Pitfalls

- Multiplying a warm 1-layer resident speedup (`10.4%`) across `32` layers assumes zero preparation time and infinite RAM.
- Treating a capacity crash during all-layer transfer as a kernel math defect rather than a `13 GiB` lifetime leak.
- Comparing an epilogue-fused variant (`10.39–11.29%` vs native) against the base GEMM (`9.97–10.47%` vs native) without direct paired A/B measurement.
