---
id: d3-gdn-fused-operand-preparation
op: gdn.recurrent
technique: rounding-preserving-operand-prep-fusion
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M2)
regime: Gated DeltaNet (GDN) prefill with contiguous BF16 projections
verdict: CONDITIONAL
effect: Fusing Q/K/V and depthwise-convolution operand preparation eliminates intermediate memory traffic only when every original BF16 rounding boundary is preserved; dropping a rounding step compounds error across recurrent state updates.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: Contiguous BF16 Q, K, V projections feeding a depthwise convolution and recurrent GDN state update where unfused operand prep incurs measurable bandwidth or dispatch overhead.
failure-modes: Keeping FP32 register intermediates across a boundary where the unfused chain rounded to BF16 shifts recurrent state trajectories; misordered Q/K/V channel slices or transposed depthwise weights corrupt boundary sequence rows silently.
---

## Hardware & Mathematical Mechanism
In Gated DeltaNet (GDN) prefill, linear projections produce contiguous BF16 `Q`, `K`, and `V` tensors that undergo short depthwise convolution, gating/normalization, and recurrent state updates (`S_t = alpha_t * S_{t-1} + ...`).

Because the recurrence integrates per-token perturbations over the full sequence length `T`, a seemingly benign optimization—fusing operand preparation so intermediates stay in FP32 registers instead of round-tripping through BF16 memory—changes the quantization noise floor at every step `t`. Those 1-ULP BF16 differences accumulate inside the state matrix `S_t`, causing the final state and downstream token logits to drift from the reference.

Additionally, fused prep kernels rely directly on contiguous channel packing of `(Q, K, V)` and the exact memory layout of the depthwise convolution weights (channel-major vs tap-major) as well as zero-padding semantics at sequence boundaries (`t = 0` and `t = T - 1`).

## Actionable Rule
1. Fuse GDN operand preparation **only** if every BF16 rounding point present in the unfused chain is explicitly reproduced (e.g., round to BF16 in registers at each logical tensor boundary before feeding the next stage).
2. Assert exact `Q`, `K`, `V` channel ordering, contiguity, and depthwise convolution weight layout before dispatching the fused kernel.
3. Gate deployment on bit-exact or strict rel-L2 parity of both every prepared operand and the post-recurrence state `S_T`.

## Verification & Falsifier
- **Per-operand & state audit:** Run both unfused and fused operand preparation on realistic BF16 prefill sequences and compare:
  1. Each prepared operand (`Q_prep`, `K_prep`, `V_prep`, gates) elementwise against the unfused chain.
  2. First (`t = 0`) and last (`t = T - 1`) sequence rows specifically to catch depthwise-convolution padding and boundary-index defects.
  3. Final recurrent state `S_T` against FP64 and unfused BF16 references.
- **Bandwidth check:** Confirm via GPU trace/profiler that eliminating intermediate writes produces net end-to-end prefill wall-time reduction once rounding-preserving casts are in place.

## Pitfalls
- **Interior-only spot checks:** Checking mean error across middle sequence tokens misses off-by-one depthwise-convolution padding bugs that only manifest at row `0` or row `T - 1`.
- **Higher precision causing parity failure:** Holding FP32 precision across a fused stage is mathematically "more accurate" in isolation but breaks parity against a BF16-trained or BF16-verified recurrent reference.
