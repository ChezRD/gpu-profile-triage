---
id: hoist-weight-preparation-across-causal-prefill-tiles
op: e2e.pipeline
technique: layer-major-prefill-loop-interchange
bottleneck: memory-bandwidth
hardware: NVIDIA sm_89 (Ada, 24 GB)
regime: long-prompt B=1 causal prefill with tiled W4A16 quantized weights (e.g., 1,064 tokens = 16 x M64 tiles + 40-row tail across 64 layers)
verdict: WIN
effect: Interchanging prefill from tile-major to layer-major hoists per-layer W4A16 weight layout preparation out of the token-tile loop (1,024 -> 64 preparations, +20 MiB VRAM), cutting TTFT by -13.69% (4.903 -> 4.232 s) with bit-exact parity; role-selective padded 17th-M64 tail cuts a further -6.61% (mixer) and -8.25% (MLP gate/up), while MLP down and nonzero-offset long-context blocks diverge numerically.
model-scope: causal hybrid linear-attention (GDN/SSM) + full-attention transformers with dynamic quantized weight layout preparation
preconditions: Weight layout preparation (repack/transpose/scale/zero-point) is invariant across token tiles within a layer; full-prompt residual/normalized activations and a single reusable transformed-layer workspace fit in VRAM; each layer processes token tiles in strictly causal order; padded inactive tail rows never mutate recurrent or KV state.
failure-modes: Caching transformed weights across all layers exhausts VRAM; reordering token tiles inside a layer corrupts causal GDN/KV state; evaluating a separate tail pass without counting its repeated weight preparation fabricates a speedup; zero-padding MLP down projections into an M64 tile alters rounding and flips greedy tokens (diverging at token 11); reusing a zero-offset layer-major schedule on nonzero-offset 32K blocks corrupts state and propagates upstream non-bitwise tail differences.
---

## Hardware & Mathematical Mechanism

When quantized W4A16 GEMM kernels require on-the-fly weight layout preparation (repacking, transposing, scale/zero-point formatting) into a per-call workspace, a **tile-major** prefill loop (`for tile in 0..T-1: for layer in 0..L-1`) executes layout preparation $L \times T$ times (`64 layers x 16 M64 tiles = 1,024` preparations for a `1,024`-token prefix).

Because layer $l$'s transformed weights $W_l^*$ are identical across all token tiles $t \in [0, T-1]$, **loop interchange** to **layer-major** order (`for layer in 0..L-1: prepare(W_l); for tile in 0..T-1: ...`) preserves all causal data dependencies—layer $l+1$ begins only after layer $l$ completes the prompt, and within layer $l$ every GDN recurrence and KV-cache write advances in strictly increasing token order—while reducing weight preparation by $T\times$ (`1,024 -> 64`) using only **one** reusable layer workspace (`+20 MiB` peak VRAM: `19,363 MiB`, `5,201 MiB` free).

### Quantitative Breakdown Across Boundary Extensions

| Stage / Boundary | Schedule | TTFT / Block Latency | Numerical Parity |
| --- | --- | --- | --- |
| First `1,024` rows (`16 x M64`) + exact `5 x M8` tail | Layer-major hoist | `4.903 -> 4.232 s` (`-13.69%`; e2e `-8.57%`) | Bit-exact (`5,242,880` BF16 values + M1 decode) |
| Padded 17th `M64` (`40` active + `24` zero rows), **all families** | Shared layer prep | `1.487 -> 1.208 s` (`-18.73%`) | **FAIL** (greedy token flip at index 11) |
| Padded 17th `M64`, **mixer roles only** | Shared layer prep | `1.490 -> 1.392 s` (`-6.61%`) | **PASS** (exact greedy tokens) |
| Padded 17th `M64`, **MLP `gate/up` only** (`down` kept on `5 x M8`) | Shared layer prep | `1.387 -> 1.273 s` (`-8.25%`) | **PASS** (exact greedy tokens) |
| Nonzero-offset `1,064`-row block in `32K` prefill | Reused padded block | `374.26 -> 168.30 ms` (`2.22x`) | **FAIL** (`rel-L2 0.0053/0.0098/0.0259`; `~6.99 MB` state diff) |

At `32K` context, repeated per-tile weight preparation still consumes `13.43%` of late-prefill GPU time (`43.34 ms / M64 tile`), showing why hoisting matters—but any nonzero-offset block must strictly separate workspace row indices from global RoPE/KV cache offsets and avoid feeding non-bitwise padded projections into downstream stateful blocks.

## Actionable Rule

1. Verify that weight preparation depends only on layer weights (invariant to token tile index) and allocate full-prompt activation buffers plus exactly **one** reusable prepared-layer workspace.
2. Interchange loops to `outer = layer`, `inner = causal token tile`, keeping within-layer kernels, token ordering, and decode paths identical.
3. Keep ragged prompt tails (`L mod 64`) on exact smaller tiles unless a marginal role-selective test proves padded `M=64` execution inside the **same** layer preparation preserves end-to-end greedy tokens (masking/excluding padded rows from recurrent and KV updates).
4. For multi-block long contexts (`> 1K`), explicitly parameterize global KV/RoPE offsets separately from workspace row indices and re-verify exact state parity before enabling padded tails upstream of later blocks.

## Verification & Falsifier

- Compare full-prompt final residual/norm tensors and one post-prefill M1 decode step **bit-for-bit** against tile-major prefill.
- Never benchmark a standalone padded tail without including weight preparation in both arms; preparation exclusion is only valid when the tail executes inside the enclosing layer's single preparation.
- Validate end-to-end greedy token sequences, not just single-layer cosine similarity (`cos >= 0.999997` and `rel-L2 <= 0.0025` still missed the token-11 greedy flip when `MLP down` was padded).

## Pitfalls

- Retaining prepared weights for all $L$ layers simultaneously explodes VRAM capacity; always overwrite one shared layer workspace.
- High single-layer cosine similarity does not guarantee greedy-token stability when non-bitwise padded GEMM tiles compose across mixer and MLP `down` projections.
- Reusing a zero-offset layer-major schedule on subsequent long-context blocks corrupts RoPE positions and recurrent state even when leaf kernels pass unit tests.
