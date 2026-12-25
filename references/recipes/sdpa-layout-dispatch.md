---
id: sdpa-layout-dispatch
op: attention.prefill
technique: tensor-layout-aligned-fast-path-dispatch
bottleneck: scheduling
hardware: NVIDIA sm_100 (Blackwell) (generalizes to any GPU with multi-backend attention dispatchers)
regime: long-sequence prefill SDPA where tensor rank/layout determines backend selection
verdict: WIN
effect: Reshaping attention inputs from 3D `(heads, seq, dim)` to 4D `(batch, heads, seq, dim)` eliminated a silent fallback to an unfused generic math backend, flipping operator throughput from 0.87x (slower than tiled GEMM baseline) to 3.10x (3.56x net speedup from layout alone).
model-scope: any transformer using dispatched fused SDPA / FlashAttention kernels
preconditions: vendor or runtime attention API dispatches across multiple backends (fused Flash/memory-efficient kernels vs unfused math fallback) based on tensor rank, contiguity, dtype, head dimension, and mask format
failure-modes: silent fallback to an $O(S^2)$ unfused math backend without raising an exception or warning; blaming kernel implementation or hardware roofline before checking which backend binary actually executed
---

## Hardware & Mathematical Mechanism

High-level attention APIs are **dispatcher front-ends** over heterogeneous kernel portfolios:
- **Fast fused backends** (FlashAttention / hardware-specialized tensor-core SDPA): keep $QK^\top$ scores and online softmax strictly in on-chip SRAM/registers ($O(S)$ HBM traffic), but enforce rigid dispatch preconditions—typically 4D tensors `(batch, heads, seq, dim)`, specific stride/contiguity alignment (last-dim stride 1, 16-byte aligned), supported FP16/BF16 dtypes, bounded `head_dim`, and restricted mask shapes.
- **Generic unfused math fallback:** Materializes the full $[H, S, S]$ attention score and probability matrices in DRAM ($O(S^2)$ traffic) via separate GEMM, softmax, and GEMM launches.

When any precondition misses—such as passing 3D `(heads, seq, dim)` tensors instead of 4D `(batch, heads, seq, dim)`—the dispatcher **silently** falls back to the unfused math path:
- 3D `(heads, seq, dim)`: **0.87x** (loses even to a plain tiled GEMM reference).
- 4D `(batch, heads, seq, dim)`: **3.10x** (same mathematical operation, zero algorithmic change, **3.56x** relative speedup).

The same silent-fallback cliff applies across dtypes, non-contiguous slices, unsupported head dimensions, and arbitrary float attention masks.

## Actionable Rule

1. Always normalize SDPA inputs to the exact rank, stride, contiguity, dtype, and mask contract required by the fast fused backend (e.g., 4D `(batch, heads, seq, dim)` with unit last-dimension stride).
2. Whenever a fused attention call underperforms its theoretical bandwidth/compute floor, audit **backend dispatch identity** before tuning tiles or writing custom kernels.
3. Explicitly lock or assert the fast backend in tests (disabling the generic math fallback) so future shape, mask, or dtype changes fail loudly instead of silently degrading by 3–4x.

## Verification & Falsifier

- Profile with `nsys` or `ncu` and inspect executed kernel symbol names: a fast fused dispatch emits a single Flash/SDPA kernel per call, whereas a silent math fallback emits separate `gemm -> softmax -> gemm` launches plus an $O(S^2)$ workspace allocation.
- Falsifier: disable the generic math fallback via backend selection controls and re-run; if the call raises an unsupported-configuration error, the production path was silently running on the slow fallback.

## Pitfalls

- Passing squeezed 3D tensors at `batch = 1` to save boilerplate; the 1-line `.unsqueeze(0)` / reshape difference costs 3.5x throughput.
- Passing a materialized boolean or additive float mask when a pure causal flag suffices, which can also eject dispatch from the fastest fused kernel.
- Assuming identical kernel dispatch across different `head_dim` or sequence-length buckets without checking `nsys` kernel symbols for every deployed shape.
