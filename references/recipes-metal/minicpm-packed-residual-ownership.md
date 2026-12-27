---
id: minicpm-packed-residual-ownership
op: rmsnorm
technique: layout-change
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU
regime: graph-compiled BF16 single-request decode (residual add + RMSNorm producer feeding multiple consumers)
verdict: CONDITIONAL
effect: Packing residual and normalized outputs into one co-located buffer reduces allocation count, but pays off only when every downstream consumer accepts fixed zero-copy strided/offset views without triggering hidden materialization copies or violating cast-order parity.
model-scope: dense GQA decoder
preconditions: both downstream consumers (next-block residual stream and projection input) consume fixed static views into the packed buffer under graph capture; normalization cast-before-weight-multiply ordering is preserved exactly
failure-modes: inferring end-to-end speedup from fewer buffer allocations without timing whole requests; consumers forcing contiguous copies on sliced/strided views (negating co-location); aliasing static packed buffers across graph steps; altering BF16/FP32 cast order prior to RMSNorm weight scaling
---

## Hardware & Mathematical Mechanism
In a transformer block, fused residual-add + RMSNorm produces two tensors of shape `[B, T, H]`: the updated residual stream $r' = r + x$ and the normalized activation $y = \operatorname{RMSNorm}(r') \odot \gamma$. Co-locating $(r', y)$ into a single contiguous allocation `[2, B, T, H]` (or interleaved buffer) reduces allocator traffic and can keep both writes inside one fused kernel epilogue.

However, on lazy-graph / unified-memory runtimes, buffer co-location interacts with two hardware constraints:
1. **Zero-copy view vs gather/copy insertion:** If either consumer (e.g., an attention/MLP GEMM or subsequent residual add) requires a specific alignment, contiguity, or ownership contract incompatible with a sub-buffer view, the compiler inserts a hidden copy kernel that adds $2 B T H \cdot b$ bytes of DRAM traffic—turning a layout optimization into a net regression.
2. **Numerical cast ordering:** Computing `FP32 -> BF16` before multiplying by $\gamma_{\text{BF16}}$ versus multiplying in `FP32` and casting once changes rounding on every layer's hidden state. Co-locating outputs must not alter the precision boundary of the fused norm kernel.

## Actionable Rule
1. Co-locate residual and normalized outputs into a packed buffer only after confirming in the compiled graph/command-buffer trace that **both** consumers bind zero-copy fixed views with zero inserted copy/gather kernels.
2. Preserve the exact upstream cast order immediately preceding the RMSNorm scale multiply.
3. Validate shape, dtype, buffer aliasing, and end-to-end request latency after graph capture rather than inferring a gain from reduced allocation counts.

## Verification & Falsifier
- Inspect the compiled graph / GPU command-buffer trace to confirm no copy/contiguous kernel is emitted on either view and no cross-step buffer aliasing occurs.
- Verify bit-exact or strict ULP parity on both $r'$ and $y$ against the unpacked reference, and benchmark whole-request decode latency in paired runs.

## Pitfalls
- Counting reduced allocator calls as a performance proxy when DRAM traffic is unchanged or increased by view-copy insertion.
- Breaking graph-capture lifetime invariants by mutating the residual half of a packed buffer while the normalized view is still live in a downstream consumer.
