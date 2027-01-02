---
id: walloss-native-gqa-fixed-attention
op: attention.prefill
technique: native-gqa-causal-mask-no-kv-expand
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell), NVIDIA sm_110 (Blackwell), NVIDIA sm_89 (Ada)
regime: batch-1 fixed full+postfix causal attention (H_q=16, H_kv=2, T=638, D=128, BF16) under captured graph replay
verdict: WIN
effect: Replacing K/V head expansion (1,16,638,128) with native GQA BTHD flash attention (1,2,638,128) removes 4.57 MB of K/V payload per call, cutting end-to-end latency -17.80% on sm_100 (80.83 -> 66.44 ms) and -13.97% on sm_110 (340.18 -> 292.66 ms).
model-scope: dense GQA decoder, continuous-action VLA with fixed full+postfix causal masks
preconditions: Fixed boolean attention masks are provably identical to bottom-right causal alignment; H_q is an integer multiple of H_kv; native-GQA flash kernel is graph-capturable and clears target numerical fidelity
failure-modes: Generic host GQA flags can silently fall back to unfused math SDPA and run slower than expanded K/V; arbitrary non-bottom-right masks cannot use standard causal flash attention; exact mask equivalence does not guarantee cross-backend numerical parity (failed 0.0527 vs 0.005 rel-L2 on sm_89)
---

## Hardware & Mathematical Mechanism
When an attention path expands $H_{\text{kv}} = 2$ key/value heads to match $H_q = 16$ query heads (`repeat_interleave`) before invoking SDPA, it materializes $(1, 16, 638, 128)$ tensors in HBM instead of consuming native $(1, 2, 638, 128)$ `BTHD` tensors:
$$\Delta \text{Bytes}_{\text{KV/call}} = 2 \cdot (H_q - H_{\text{kv}}) \cdot T \cdot D \cdot b_{\text{elem}} = 2 \cdot 14 \cdot 638 \cdot 128 \cdot 2 = 4,573,184\text{ bytes}$$
When fixed boolean masks—here full prefix rows `1..638` and postfix rows `607..638`—are mathematically identical to **bottom-right causal masking**, invoking a graph-capturable native-GQA tiled flash-attention kernel directly on unexpanded `BTHD` K/V eliminates both the repeat-transpose copy kernels and `8x` K/V HBM traffic.

Measured cross-architecture outcomes:
- **`sm_100` (captured graph):** end-to-end call time dropped `80.834 -> 66.442 ms` (`-14.392 ms`, `-17.80%`), graph-child GPU busy dropped `71.657 -> 56.333 ms`, graph node count dropped `19,790 -> 17,234`, full-model `rel_L2 = 2.647e-3`.
- **`sm_110` transfer:** end-to-end call time dropped `340.177 -> 292.656 ms` (`-13.97%`).
- **`sm_89` numerical fidelity contrast:** swapping to a direct head-major native-GQA flash kernel ran `3.52x` faster on core attention with bitwise-identical KV caches, yet failed full-layer numerical parity (`rel_L2 = 0.0527` vs `0.005` bar). Keeping the incumbent split-CTA attention arithmetic while batching scheduling across `M = 8` queries stayed bitwise exact (`5/5`), cutting attention `14.718 -> 6.809 ms` and TTFT `1.593 -> 1.488 s` (`-6.64%`).

## Actionable Rule
1. Capture real production `Q/K/V` tensors and boolean masks (never rely solely on random smoke inputs) and prove exact equivalence to bottom-right causal masking offline **before** graph capture.
2. Benchmark expanded SDPA, generic GQA SDPA, and dedicated graph-capturable native-GQA flash attention using GPU events **inside captured graphs**—never trust eager host wall-clock timings.
3. Verify full-model numerical parity and negative controls after integrating: treat backend substitution (different accumulation tree) and multi-query shape batching (identical arithmetic, new scheduling) as separate hypotheses if strict fidelity fails.

## Verification & Falsifier
- Verify offline mask equivalence for both full (`1..T`) and postfix (`T - M + 1..T`) ranges against bottom-right causal masks, then pin fixed shape/mask metadata before graph capture.
- Inspect `nsys` captured-graph child busy time (`71.66 -> 56.33 ms`) and node count (`19,790 -> 17,234`) alongside full-pipeline relative L2 parity.

## Pitfalls
- Enabling a generic GQA flag in high-level SDPA wrappers can silently fall back to unfused reference math attention, running slower than explicit K/V head expansion.
- Performing dynamic boolean mask validation inside a captured graph breaks capture safety; attest fixed mask geometry eagerly once at initialization.
- Exact geometric mask equivalence and identical KV-cache bytes do **not** guarantee acceptable full-layer output L2 error across different attention kernels (`0.0527` failure on `sm_89`).
