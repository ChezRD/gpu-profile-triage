---
id: mlx-padded-batch-retains-m1-projection-reduction
op: gemm.projection
technique: noncontiguous-padded-batch-gemv-dispatch
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (M4-class)
regime: single-batch (B=1) multi-row BF16 speculative verification (1 to 8 causal rows sharing projection weights)
verdict: CONDITIONAL
effect: Padding rows to stride K+1 with strided view (rows, 1, K) prevents contiguous-batch GEMM folding, preserving exact M=1 BF16 reduction trees while collapsing 8x projection launches (2360 -> 295) and cutting verification time by ~68% (3599.8 -> 1142.6 ms; independent 3532.7 -> 1139.5 ms).
model-scope: dense decoder / transformer with shared projection weights and independent row reductions
preconditions: Target GPU GEMM dispatcher routes M=1 batched strided inputs to 3D-grid GEMV when batch stride != K; owned padded allocation covers all reads; strict bit-exact BF16 reduction parity is required across multi-row verify
failure-modes: Contiguous [rows, 1, K] reshape folds batch into matrix M=rows and switches to tiled GEMM with different BF16 reduction order; fake singleton strides trigger hidden materialization copies; compiler or driver updates can change the folding predicate; copy/pad overhead can regress individual tail cases
---

## Hardware & Mathematical Mechanism
When verifying $R \in \{1 \dots 8\}$ candidate tokens in BF16 under a bit-exact single-token reduction contract, issuing $R$ separate $M=1$ GEMV launches preserves each row's exact reduction tree but multiplies projection kernel launches by $R\times$ (e.g., `2360` calls across `42` layers for $R=8$).

Simply reshaping activations to a contiguous `[R, 1, K]` tensor fails bit-exactness because vendor batched-GEMM dispatchers inspect contiguity predicates: when the batch stride equals $K$, the dispatcher folds the batch dimension into $M = R$ and selects a tiled GEMM kernel whose accumulation order differs from the $M=1$ GEMV kernel.

**Stride-breaking invariant:** Allocate an owned buffer of size $R \cdot (K + 1)$ elements, write each length-$K$ row into its $K+1$-strided slot, and construct a zero-copy strided view:
$$\text{shape} = (R, 1, K), \qquad \text{strides} = (K + 1,\; K,\; 1)$$
paired with the transposed weight matrix broadcast with batch stride `0`.
- Every row's $K$ elements and singleton $M=1$ dimension remain contiguous, so vectorized inner loads stay intact.
- Because $\text{stride}_0 = K + 1 \ne K$, the dispatcher's contiguous-batch folding predicate returns false and launches a **single** 3D-grid GEMV (`grid.z = R`, vector strides `2049`/`6145` for $K = 2048/6144$) executing the exact `M=1` BF16 reduction kernel independently on every slice.
- **Memory safety:** Maximum read offset is $(R - 1)(K + 1) + (K - 1) = R(K + 1) - 2 < R(K + 1)$, strictly inside the owned allocation.

On M4-class hardware (`R=8`, `42` layers), projection dispatches dropped `8x` (`2360 -> 295`) while preserving bitwise equality across logits, `84` KV tensors, and all intermediate taps; end-to-end verification improved `68.3%` (`3599.8 -> 1142.6 ms`; independent replication `67.8%`, `3532.7 -> 1139.5 ms`), though individual workload cases could still sit near `1.03x`.

## Actionable Rule
1. When bit-exact $M=1$ GEMV arithmetic is required across $R > 1$ small verification rows, pad activations to row stride $K + 1$ in an owned buffer and dispatch a single batched GEMV with `shape=(R, 1, K), strides=(K+1, K, 1)` and weight batch stride `0`.
2. Always include the padding/copy kernel cost inside the end-to-end timed region; never extrapolate speedup from dispatch counts alone.
3. Re-verify the backend's actual dispatched kernel variant (`grid.z = R` GEMV vs folded GEMM) after any runtime, compiler, or shape change, and retain an unbatched `M=1` rollback path.

## Verification & Falsifier
- Screen all widths $R \in \{1 \dots 8\}$ across all projection roles (`Q/K/V/O/gate/up/down`) with real model weights and non-zero inputs, asserting bitwise equality on logits and full KV/recurrent state against sequential $M=1$ execution.
- Inspect dispatched pipeline/grid geometry (`grid.z = R`, stride `K+1`) to prove the backend neither folded into tiled GEMM nor inserted a hidden contiguous copy.

## Pitfalls
- Using a synthetic stride without backing storage (`rows * (K + 1)`) risks out-of-bounds reads or triggers an implicit contiguous materialization copy that defeats the trick.
- Reduced kernel launch counts prove dispatch consolidation, not physical DRAM traffic reduction or roofline efficiency; validate full workload distributions because tail cases can regress when copy overhead outweighs dispatch savings.
- Changing scheduling or batching geometry on a different model/runtime without re-checking consumed arithmetic can alter generation lengths and break exactness.
