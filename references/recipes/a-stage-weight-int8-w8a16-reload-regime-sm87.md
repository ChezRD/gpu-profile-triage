---
id: a-stage-weight-int8-w8a16-reload-regime-sm87
op: gemm.projection
technique: fused-w8a16-weight-only-quantization
bottleneck: memory-bandwidth
hardware: NVIDIA sm_87 (Ampere; INT8 TC, no FP8 TC; 4 MB L2)
regime: small-M iterative denoise projections (B=1, M=50, 18 layers x 10 steps, ~623 MB weight working set >> 4 MB L2)
verdict: CONDITIONAL
effect: Fused W8A16 int8-weight / bf16-activation GEMM on faithful roles (gate, up, q) cuts e2e latency from 315.3 ms to 303.9 ms (-11.4 ms / -3.6%) at zero added e2e rel-L2 error (3.906e-3 == bf16 baseline), capping near ~13 ms due to the ~42 ms reload-bound roofline.
model-scope: dual-expert transformer / small-M action decoder (GQA 8:1, head_dim 256)
preconditions: Weight working set across layers exceeds L2 capacity so weights reload from HBM/DRAM every step; kernel fuses int8->bf16 register dequantization into the MMA loop with FP32 accumulation and per-channel epilogue scaling; composed role subset is validated on the end-to-end numerical gate.
failure-modes: Benchmarking a single weight in a tight graph loop keeps it L2-resident (hiding the 2x byte cut as ~1.03x); FP8 software casts on sm_87 (no FP8 TC) run 0.1-0.6x bf16; narrow-N projections (N=256) lose to dequant/launch overhead (0.56x); composing quantized roles degrades accuracy non-monotonically; compute-bound stages (M=968) gain ~1.01x while hurting error (2-4e-2).
---

## Hardware & Mathematical Mechanism

At $B=1, M=50$ on `sm_87`, projection arithmetic intensity sits well below the Ampere compute ridge, and 18 layers $\times \sim 35\text{ MB} \approx 623\text{ MB} \gg 4\text{ MB L2}$ forces full DRAM/HBM weight reloads on every denoise step. Because latency follows $t \approx t_{\text{fixed}} + \text{bytes} / \text{BW}$, halving weight storage from BF16 (2 B/elem) to INT8 (1 B/elem) yields a theoretical $2.0\times$ bandwidth reduction.

`sm_87` lacks FP8 Tensor Cores, and the bottleneck is memory traffic rather than MMA throughput. A fused **W8A16** kernel loads 1-byte INT8 weights, up-converts to BF16 in registers, executes BF16$\times$BF16 MMA with FP32 accumulation, and folds per-output-channel FP32 scales in the epilogue—preserving BF16 activation fidelity without materializing a dequantized BF16 weight matrix in global memory. Across distinct-weight sweeps, the $2.0\times$ byte cut realizes $\sim 1.6\times$ kernel speedup (`gate` $1.68\times$, `up` $1.69\times$, `q` $1.54\times$, $\sim 80\%$ realization after register cast, $M=50$ MMA under-fill, and non-weight traffic).

Quantization error across projection roles is **non-monotonic under composition**:

| Quantized Role Subset | e2e rel-L2 Error | Wall-Time Gain |
| --- | --- | --- |
| `gate, up, q` | `3.906e-3` (matches BF16) | `-10.0 to -11.4 ms` |
| `gate, up, q, o` | `5.9e-3` | `-10.0 ms` (`o` adds ~0 speed) |
| `gate, up, down` | `4.9e-3` | `-9.4 ms` |
| `gate, up, down, q, o` | `1.95e-2` (exceeds `8e-3` bar) | `-11.8 ms` |
| All 7 projections | `2.7e-2` (exceeds `8e-3` bar) | `-8.8 ms` |

Because `gate, up, q` account for ~58% of the ~42 ms reload-bound GEMM budget, weight-only W8A16 hits a hard roofline ceiling near ~13 ms unless finer per-group scales unlock `down` or compute-bound stages adopt W8A8 INT8 TC.

## Actionable Rule

1. Verify DRAM/HBM reload dominance using a **distinct-weight sweep** whose aggregate weight bytes exceed $4\times$ L2 capacity before adopting W8A16.
2. Fuse INT8$\rightarrow$BF16 conversion into registers inside the GEMM K-loop; never run a standalone dequantization pass that writes BF16 weights back to global memory.
3. Exclude narrow-$N$ projections (e.g., $N=256$ K/V projections) where cast and epilogue overhead exceeds the byte reduction.
4. Select the exact quantized role subset jointly against end-to-end numerical error rather than assuming additive error from single-role tests.

## Verification & Falsifier

- Run a distinct-weight multi-layer graph sweep (`18 x ~8 MB >> 4 MB L2`) and confirm the sum of per-role kernel times matches `nsys` per-step GEMM time (~4.26 ms/step $\times 10 \approx 42.6$ ms).
- Measure isolated `ncu` DRAM read bytes (must drop ~50% on quantized roles) and confirm no global-memory dequantized weight traffic.
- Validate end-to-end output rel-L2 on the exact composed role set against FP32/BF16 reference with a negative control that perturbs scales and triggers failure.

## Pitfalls

- Single-weight tight microbenchmarks keep weights L2-hot (4 MB L2 on `sm_87`), falsely reporting ~1.03x break-even and hiding real DRAM bandwidth wins.
- Software FP8 E4M3$\rightarrow$BF16 conversion on pre-Ada GPUs without FP8 TC is compute-bound and regresses to 0.1-0.6x BF16.
- Applying weight-only quantization to compute-bound prefill/context stages ($M \ge 512$) yields negligible speedup (~1.01x) while degrading numerical accuracy.
