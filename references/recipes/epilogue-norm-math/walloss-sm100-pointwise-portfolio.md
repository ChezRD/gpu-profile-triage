---
id: walloss-sm100-pointwise-portfolio
op: rmsnorm
technique: dependency-closed-seam-fusion
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: fixed-contract B=1 iterative transformer action generation under CUDA graph capture (648-792 unequal-width expert residual-to-RMSNorm seams)
verdict: WIN
effect: Fusing the dependency-closed 6-kernel expert residual-add + FP32 RMSNorm + BF16 copy seam into one expert-aware kernel (32 regs, 1,152 B SMEM, 0 B spills) cuts global DRAM traffic 4.19x (1,114,816 -> 266,240 B/seam), collapses graph children 14,624 -> 10,448, and reduces paired end-to-end latency by 15.71% (69.48 -> 58.56 ms) at rel-L2 = 2.24e-3.
model-scope: fixed-routed unequal-width transformer action heads / multi-expert decoders
preconditions: residual add is immediately consumed by ordinary RMSNorm; fixed expert slices and widths; BF16-rounded residual semantics with FP32 variance reduction and FP32 norm weights; graph-static non-aliasing buffers
failure-modes: fusing a plain dense residual+norm seam that lacks extra scatter/cast/copy DRAM round-trips (on a dense 1024-width unified-memory decoder, cutting 20.4% of primitive nodes regressed latency -1.05%); breaking BF16 residual rounding before FP32 sum-of-squares; downcasting FP32 norm weights to BF16; mutating buffers in-place without proving alias lifetimes
---

## Hardware & Mathematical Mechanism
Under CUDA graph replay, replacing a single pointwise kernel rarely moves wall time because launch latency is already hidden. The high-leverage target is a **dependency-closed multi-kernel chain** that wastes DRAM bandwidth on intermediate full-width materializations.

In the baseline fixed-expert seam, every compact expert projection executed six separate kernels:
1. Scatter compact expert delta into a full-width zero buffer;
2. Add full-width delta to full-width residual (BF16);
3. Upcast full-width residual to FP32;
4. Compute RMSNorm in FP32;
5. Downcast normalized output back to BF16;
6. Copy active slice into the next expert's full-width buffer.

By carrying normalized state explicitly between fixed layers, a single expert-aware fused kernel reads only the active delta and residual slice, writes the BF16-rounded residual update $r' = \operatorname{BF16}(r + \delta)$, retains those exact BF16-rounded values in registers across an FP32 sum-of-squares reduction, multiplies by the FP32 norm weight $\gamma$, and overwrites the private delta buffer with the normalized BF16 output (leaving inactive residual lanes untouched and inactive normalized lanes zero).

**Quantitative hardware impact (`sm_100`, `32 x 1024` seam):**
- **Global DRAM traffic per seam:** `1,114,816 B -> 266,240 B` (**4.19x reduction**, `-76.1%`).
- **Resource efficiency:** `32 registers/thread`, `1,152 B` shared memory, `0 B` stack/local spills.
- **Graph execution:** `648` postfix seams exposed `8.95 ms` of removable GPU busy time vs `1.41 ms` for the replacement launches (`7.54 ms` projected). Covering all `792` seams reduced graph children `14,624 -> 10,448`, graph-child GPU busy `53.11 -> 43.20 ms`, and order-balanced paired end-to-end latency `69.480 -> 58.562 ms` (**-15.71%**, `rel-L2 = 2.235e-3`).

**Negative transfer boundary (dense seam without round-trips):** Transferring the exact same BF16-rounded residual + FP32 RMSNorm fusion to a dense `width=1024` single-request decoder on a unified-memory GPU (which had no expert scatter/convert/copy round-trips) reduced non-view primitive count by `20.38%`, yet paired latency regressed `-1.05%` (`1/5` positive blocks). This confirms that **deleted DRAM round-trips—not fewer graph nodes or launches—drive the speedup**.

## Actionable Rule
1. Map the full dependency-closed pointwise chain in `nsys` and sum total intermediate global DRAM bytes before writing a fused kernel; target chains with redundant full-width scatters, casts, and copies.
2. Preserve exact numerical rounding boundaries inside the fused kernel: round `residual + delta` to BF16 before upcasting to FP32 for the RMS sum-of-squares reduction, and keep norm weights in FP32.
3. Prove buffer non-aliasing and lifetime safety before in-place overwrites, compile/load kernels prior to CUDA graph capture (zero alloc/sync during replay), and retain a generic fallback for dynamic routing or adaptive/gated norms.

## Verification & Falsifier
- Audit compiled SASS with `cuobjdump --dump-resource-usage` / `nvdisasm` to verify `0 B` local/stack spills (`LDL`/`STL == 0`) and low register pressure (`<= 32` regs/thread).
- Measure total global read+write bytes in `ncu` (`dram__bytes.sum`) and verify end-to-end `rel-L2` parity plus order-balanced same-process wall-time reduction.

## Pitfalls
- Fusing a standalone 2-op dense residual+norm under graph capture expecting a double-digit win when no full-width scatter/cast/copy traffic is eliminated.
- Skipping the intermediate BF16 round of `residual + delta` before FP32 variance reduction, or downcasting FP32 norm weights to BF16, which alters downstream rollout parity.
