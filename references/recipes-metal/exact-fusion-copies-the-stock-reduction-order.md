---
id: exact-fusion-copies-the-stock-reduction-order
op: rmsnorm
technique: reduction-order-and-contraction-matched-fusion
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M5-class, 80-core, 96 GB)
regime: B=1 decode, speculative verify (M=3 rows), and chunked prefill (up to M=2048 rows) in mixed BF16/FP32 under bit-exact acceptance
verdict: WIN
effect: Fusing L2-clip, cast-wrapped RMSNorm, and conv-window chains while matching stock thread mapping and per-region FP contraction cut verify primitives 4098 -> 3108, GPU time 20.33 -> 19.16 ms, chunk prefill -18.6 to -18.9 ms, and e2e latency -3.62% / -2.55% with 100% bitwise equality.
model-scope: any
preconditions: Reference kernel source or reduction topology is known for the exact shape dispatch branch; target width stays within the same dispatch branch (e.g., D <= 4096)
failure-modes: Disabling FP contraction on a contracted reduction drifts ~0.25% of rows (31/12288) by 1 BF16 ULP; enabling FMA contraction across separately rounded eager ops breaks bit-exactness; generic 64-bit per-element stride addressing makes the fused kernel slower than the unfused launches; crossing a width dispatch threshold silently switches reference reduction trees
---

## Hardware & Mathematical Mechanism
IEEE-754 floating-point addition and fused multiply-add (FMA) are non-associative. Consequently, a fused GPU kernel is bitwise identical to an unfused reference chain if and only if it preserves four properties at every intermediate step:
1. **Thread-to-element mapping and reduction fold order:**
   - Single-row RMSNorm ($D \le 4096$): threadgroup size $32 \cdot \lceil \lceil D/4 \rceil / 32 \rceil$, `4` consecutive elements per thread accumulating `acc += x_i * x_i`, SIMD warp reduction, zeroed shared-memory partial reduction, second SIMD sum, high-precision `rsqrt(acc / D + eps)`, and output `w * cast<T>(x * inv)` in the exact promoted type $T$.
   - Row sums: `D = 128` maps `32` lanes $\times$ `4` consecutive elements + SIMD sum; `D = 16` uses `1` thread per row summing sequentially from index `0`; small strided reductions (length `8`) fold strictly left-to-right from `0.0`.
2. **Per-region FP contraction policy:** Reference compiled reductions allow the compiler to fuse `acc += x_i * x_i` into FMA, whereas a chain of separate eager elementwise kernels rounds after every instruction. One fused kernel therefore often requires **both** modes: default contraction inside the copied reduction loop and explicit contraction disable (`#pragma clang fp contract(off)`) on the fused elementwise segments.
3. **Row-count invariance:** Because per-row reduction topology depends solely on row width $D$ and not batch/row count $M$, a kernel proven bitwise exact at $M=1$ (decode) or $M=3$ (verify) remains bitwise exact at $M=2048$ (prefill chunks) provided $D$ stays inside the same dispatch branch.
4. **Low-overhead strided addressing:** Evaluating generic 64-bit multi-dimensional index translation per element regressed fused GPU time (`20.31 -> 20.63 ms`, slower than 4 unfused launches). Precomputing a single 32-bit row base from tensor strides restored the speedup (`20.35 -> 20.05 ms`).

## Actionable Rule
1. Inspect the reference implementation for the exact width branch (`D <= 4096`, `D = 128`, `D = 16`) and mirror its thread mapping, SIMD/shared reduction order, rounding casts, and promoted output dtype verbatim.
2. Scope `#pragma clang fp contract(off)` strictly to fused elementwise regions that replace separately rounded eager ops; keep default FP contraction inside copied reduction loops that contract in the reference.
3. Compute a 32-bit row base address once per row/CTA rather than invoking 64-bit per-element coordinate decoding inside inner loops.
4. Gate dispatch strictly on supported `(D, dtype)` branches and fall back to the stock kernel outside proven boundaries.

## Verification & Falsifier
- Test bitwise equality across thousands of rows (at least `10,000+` rows including contiguous, strided views, and odd/even prefill chunk sizes like `1023`, `2047`, `2048`)—never rely on 1-row unit tests, which miss `~0.25%` (`31/12288`) 1-ULP contraction mismatches.
- Validate end-to-end state parity (logits, KV rows, recurrent conv state, and greedy tokens) alongside paired GPU command-buffer timing.

## Pitfalls
- Flipping FP contraction globally across a kernel file breaks either the reduction sub-tree (off by 1 BF16 ULP) or the fused elementwise tail (FMA merges two roundings into one).
- Computing the RMS output product in FP32 when the reference multiplies `w * cast<BF16>(x * inv)` in BF16 breaks bit-exactness at layer 0.
- Crossing a hidden width threshold (e.g., `D > 4096` switching to a looped reduction) silently invalidates the copied fold tree.
