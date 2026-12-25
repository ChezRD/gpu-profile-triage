---
id: decode-gemm-flashinfer-tail
op: gemm.projection
technique: role-selective-small-m-gemm-dispatch
bottleneck: dispatch-fallback
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: single-batch (B=1) graph-captured decode across attention and linear-attention projections (4K-8K context)
verdict: CONDITIONAL
effect: Routing only narrow small-M decode projections (attn.v and linear-attention a/b/out) to specialized BF16 kernels inside a static captured graph yields +2.3-4.4% warm same-session decode throughput (86.4->88.4 and 83.3->87.0 tok/s at 4K/8K), while wide-K mlp.down risks top-1 numerical drift and cold long-context runs flatten the gain
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: static graph-captured M=1 decode path; per-role microbenchmark and end-to-end parity verified on the exact target GPU; explicit per-projection dispatch map
failure-modes: applying a specialized small-M kernel blindly to wide-K down-projections (causing top-1 parity failure); mistaking warm same-session throughput lifts for cold-start long-context wins under thermal/memory-clock variance
---

## Hardware & Mathematical Mechanism

At `B = 1` decode (`M = 1`), BF16 projections are memory-bandwidth and tail-wave limited (`t = t_fixed + bytes(W) / BW_eff`). General-purpose vendor GEMM heuristics optimize for broad `(M, N, K)` coverage and can suffer wave quantization or excess split-K epilogue overhead on specific narrow-output shapes (`attn.v`, linear-attention gating/state projections `a`, `b`, `out`).

Specialized small-M BF16 kernels reduce launch/reduction overhead on those narrow shapes, improving warm same-session throughput on `sm_120` from `86.4 -> 88.4 tok/s` (`+2.3%` at 4K) and `83.3 -> 87.0 tok/s` (`+4.4%` at 8K). However:
- **Numerical sensitivity on wide `K`:** Small-M specialized kernels applied to large-`K` `mlp.down` projections change accumulation order enough to cause greedy top-1 flips on sensitive prompts.
- **Thermal/context variance:** On power- and VRAM-constrained mobile `sm_120` GPUs, cold-start and 8K-context runs exhibit higher clock/memory-controller noise, frequently flattening small (`2-4%`) projection-tail wins.

## Actionable Rule

- Maintain an explicit **per-role static dispatch map** inside the graph-captured `M = 1` decode path rather than swapping the GEMM backend globally.
- Restrict specialized small-M kernels to narrow verified roles (`attn.v`, linear-attention `a`, `b`, `out`); keep wide-`K` `mlp.down` and unverified projections on the baseline GEMM path.
- Keep role-selective swaps opt-in until both warm same-session and independent cold-start pinned-clock runs clear noise bounds with full accuracy parity.

## Verification & Falsifier

- Run per-role microbenchmarks (`M = 1`) and full captured-graph end-to-end decode at both `4K` and `8K` contexts across warm and cold restarts with locked GPU clocks.
- Verify strict logit/top-1 numerical parity on every mapped role independently; immediately exclude any role (such as `mlp.down`) that induces top-1 divergence.
- Falsify default promotion if independent cold runs fall inside the run-to-run noise band.

## Pitfalls

- Do not assume a small-M kernel that wins on narrow `N` projections is safe or faster on wide-`K` `mlp.down` — both tile geometry and accumulation error scale differently with `K`.
- Laptop/mobile GPUs exhibit significant boost-clock drift between warm back-to-back sessions and cold runs; always validate small (`< 5%`) decode gains with locked clocks and cold restarts.
