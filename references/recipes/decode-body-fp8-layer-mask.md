---
id: decode-body-fp8-layer-mask
op: gemm.projection
technique: selective-layer-quantization
bottleneck: accuracy-parity
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: single-sequence decode (B=1, M=1) body MLP and attention projections at 4K-8K context
verdict: CONDITIONAL
effect: Applying rowwise FP8 quantization selectively to even-numbered layers' MLP gate/up projections raises decode throughput from 87.8/85.8 to 91.1/89.9 tok/s (4K/8K) while preserving teacher-forced top-1 parity (127/128 and 255/256), whereas all-layer gate/up, any mlp_down mask, or composing attn_q with even gate/up fails numerical parity.
model-scope: hybrid linear-attention + full-attention decoder with residual hidden-body projections
preconditions: rowwise FP8 M=1 projection kernel is faster than BF16/FP16 baseline; explicit per-layer and per-role mask is configurable; teacher-forced multi-step top-1 trajectory gate serves as acceptance authority
failure-modes: assuming locally passing per-role FP8 masks compose linearly (attn_q + even mlp_gate_up fails even though each passes alone); quantizing mlp_down projections directly feeding the residual stream; inferring multi-step decode safety from M=1 single-layer cosine similarity
---

## Hardware & Mathematical Mechanism
During $M=1$ decode, body projections are strictly memory-bandwidth bound: halving weight precision from 16-bit (BF16) to 8-bit (FP8 E4M3) halves weight DRAM reads per projection. However, quantization noise injected inside the residual highway accumulates across depth $L$:
$$h_{\ell+1} = h_\ell + W_{\text{down},\ell}\,\sigma\!\left(W_{\text{gate/up},\ell}\,\text{norm}(h_\ell)\right)$$
Two structural asymmetries govern numerical sensitivity:
1. **Pre-nonlinearity vs direct residual injection:** `mlp_down` writes directly into the accumulated residual state $h_{\ell+1}$, so even half-layer (odd/even) FP8 masks on `mlp_down` perturb downstream logits enough to fail multi-step top-1 parity. By contrast, `mlp_gate_up` passes through SiLU/gating before `mlp_down`, damping part of its quantization error.
2. **Non-monotonic error composition:** Quantization perturbations across roles and layers interfere constructively on borderline argmax margins. Restricting FP8 `mlp_gate_up` to even-numbered layers kept accumulated drift within margin (127/128 at depth 128, 255/256 at depth 256; negative controls failed at 110/128), yielding +3.8–4.8% end-to-end decode throughput (`87.8 -> 91.1 tok/s` at 4K, `85.8 -> 89.9 tok/s` at 8K). Adding `attn_q` (which passed in isolation) or most individual odd layers pushed cumulative drift over the top-1 flip threshold.

## Actionable Rule
1. Before discarding FP8 decode-body quantization globally on a sensitive model, test explicit per-role and alternating (even/odd) layer masks—prioritizing pre-nonlinearity projections (`mlp_gate_up`) over direct residual writers (`mlp_down`).
2. Treat every `(role, layer_mask)` combination as an independent candidate that must pass the full end-to-end teacher-forced trajectory gate; never assume two independently passing subsets compose safely.
3. Keep selective layer masks opt-in until paired same-session decode throughput and depth-qualified accuracy gates both pass.

## Verification & Falsifier
- Measure steady-state decode tok/s at target context lengths (e.g., 4K and 8K) in paired runs with clocks locked.
- Run a teacher-forced top-1 token agreement gate at depth $\ge 128\text{--}256$ tokens alongside a known-bad negative control (e.g., all-layer FP8) to confirm gate sensitivity.

## Pitfalls
- Treating an isolated $M=1$ operator cosine or single-layer error metric as sufficient to approve multi-layer decode quantization.
- Greedily merging independently passing role masks (`attn_q` + `even mlp_gate_up`) without re-running the full trajectory parity gate.
