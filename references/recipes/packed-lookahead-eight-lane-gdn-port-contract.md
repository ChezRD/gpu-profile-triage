---
id: packed-lookahead-eight-lane-gdn-port-contract
op: linear_attention.recurrent
technique: packed-uint32-lookahead-eight-lane-simd-contract
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5) / 32-lane SIMD GPUs
regime: B=1 Gated DeltaNet (GDN) decode recurrence with fixed head geometry (Hk=16, Hv=32, Dk=Dv=128)
verdict: CONDITIONAL
effect: Packing BF16 q/k/v/beta loads into uint32 words with 1-step lookahead and 8-lane SIMD reductions tightly couples lane indexing to (Hk=16, Hv=32, Dk=Dv=128); porting to another head geometry requires re-deriving the lane-to-head mapping from scratch.
model-scope: hybrid linear-attention (GDN) decoders with fixed GQA-like key/value head ratios
preconditions: Fixed batch `B=1`, `H_k=16`, `H_v=32`, `D_k = D_v = 128`; `BF16` inputs `q/k/v/beta` aligned for packed 32-bit word loads; `FP32` decay `g` and recurrent state `S`; kernel returns both step output and updated final state.
failure-modes: Blindly transferring a generic 8-lane mapping across mismatched `(H_k, H_v, D_k, D_v)` geometries corrupts head/lane indexing; carrying over a legacy isolated-kernel rejection onto a newly bundled/fused implementation without re-benchmarking.
---

## Hardware & Mathematical Mechanism

For `B = 1` Gated DeltaNet (GDN) decode recurrence, each step updates a per-head state matrix `S` (`D_k x D_v = 128 x 128` in `FP32`) using `BF16` vectors `q, k, v, beta` and `FP32` decay `g`, where `H_v = 32` value heads share `H_k = 16` key/query heads (`2:1` group ratio).

A specialized packed-lookahead 8-lane kernel optimizes memory throughput and latency hiding via four coupled hardware choices:
1. **Packed `uint32` loads:** Reading two adjacent `BF16` elements per 32-bit word halves scalar load instructions for `q, k, v, beta`.
2. **One-timestep lookahead:** Prefetching next-step `q/k/v/beta/g` words into registers overlaps DRAM/L2 load latency with current-step `FP32` state FMA updates.
3. **8-lane SIMD subgroup reductions:** Partitioning a 32-lane SIMD group into four 8-lane reduction groups (`128 / 8 = 16` elements per lane, or `8` packed `uint32` pairs) aligns dot-product reductions directly to `D_k = D_v = 128` with 3-step butterfly shuffles (`xor 1, 2, 4`).
4. **Dual output + state writeback:** Returning both the projected output vector and updated `FP32` final state in one kernel avoids an extra state-commit pass.

Because the packed `uint32` pairing, `H_k:H_v` broadcasting (`16 -> 32`), and 8-lane shuffle stride are hard-wired into thread/lane index arithmetic, the head and dimension layout is part of the kernel's **ABI and port contract**, not a generic runtime parameter.

## Actionable Rule

1. Treat `(B=1, H_k, H_v, D_k, D_v)`, packed `uint32` alignment, and 8-lane subgroup boundaries as an explicit kernel contract checked at dispatch time.
2. When porting to any model with different `H_k`, `H_v`, or `D_k/D_v` (or non-multiple-of-16 head dimensions), re-derive the lane-to-head and packed-word index equations mathematically instead of patching a generic 8-lane template.
3. Re-measure packed-lookahead performance whenever the enclosing execution pipeline changes (e.g., fused/bundled dispatch); never transfer a stale rejection from an isolated legacy kernel onto a redesigned bundled kernel.

## Verification & Falsifier

- Validate both the step output vector AND the updated `FP32` final state `S_t` against an `FP64` reference across multi-step sequences (`T >= 64`) with non-symmetric per-head test patterns that expose swapped `H_k/H_v` indices.
- Check zero out-of-bounds packed loads at sequence tails (`t = T - 1` where lookahead must predicate off).
- Falsifier: if per-head outputs match on uniform synthetic inputs but diverge when each head `h in [0, H_v-1]` holds distinct values, the `H_k -> H_v` broadcast or packed lane index mapping is broken.

## Pitfalls

- One-step lookahead without tail predication reads one step past the end of `q/k/v/beta` buffers on the final token (`t == T - 1`), causing silent memory faults or NaN poisoning.
- Reusing a `D=128` 8-lane packed kernel on `D=64` or `D=256` silently misaligns shuffle masks and state strides unless explicitly re-derived.
