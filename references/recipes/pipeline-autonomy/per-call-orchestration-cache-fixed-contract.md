---
id: per-call-orchestration-cache-fixed-contract
op: e2e.pipeline
technique: cross-call-invariant-mask-and-rope-caching
bottleneck: launch-overhead
hardware: NVIDIA sm_87 (Ampere)
regime: batch-1 fixed-contract iterative diffusion / flow-matching decode under compiled/captured-graph execution
verdict: CONDITIONAL
effect: Caching invariant attention masks, RoPE tables, and persistent captured-graph buffer refreshes across calls keyed by exact padding-mask equality yields a bitwise-identical (max|delta|=0.0) +5.08 ms (+1.5%, 351.97->346.76 ms) paired speedup
model-scope: fixed-contract iterative diffusion / flow-matching / multimodal VLA pipelines
preconditions: observation layouts, attention masks, and RoPE tables are invariant across calls for fixed padding/shape contracts; cache is keyed on exact bitwise equality of the padding masks; per-call orchestration wall share is measured first
failure-modes: variable-length or dynamic-mask workloads invalidating the cache every call (~0 reclaim); summing isolated synchronized component times and over-counting reclaim by ignoring host/GPU overlap; caching read-only inference-mode tensors that force compiled graph wrappers to clone or error; repeatedly memcpy-ing invariant constants into static captured-graph buffers every call
---

## Hardware & Mathematical Mechanism

Fixed-contract iterative decoders (diffusion samplers, flow-matching action heads) commonly reuse attention masks and RoPE tables across inner denoising steps, yet still **rebuild** those identical tensors from scratch on every outer forward call.

On `sm_87`, per-call invariant orchestration overhead decomposes into:
- Prefix additive 2-D attention mask construction (`BF16 [1, 1, 968, 968]`): `~0.5 ms`
- Suffix denoise mask + RoPE table construction: `~1.3 ms`
- Defensive tensor clones at the compiled-graph boundary: `~0.13 ms`
- Persistent captured-graph buffer refresh copies: `~0.14 ms`
- Plus host-serialized launch overhead across `~30` tiny kernels (`~2 ms` isolated GPU work, `~5 ms` real paired end-to-end wall share on a `~352 ms` step).

Caching these tensors **across calls** using the exact same helper functions guarantees **bitwise equality (`max |Δ| = 0.0` across all 7 cached tensors, zero numerical drift)** and recovers `+5.08 ms` (`+1.5%`, `351.97 -> 346.76 ms`; stacking cleanly to `+20.53 ms / +5.6%`, `368.44 -> 347.92 ms` alongside other optimizations).

## Actionable Rule

1. Measure the true orchestration wall share via full end-to-end paired A/B before optimizing — do not expect `> 2%` unless orchestration dominates step latency.
2. Key the cross-call cache on an exact bitwise equality check of the small input padding/attention masks (plus fixed shape/dtype/max-KV-len metadata), automatically rebuilding whenever any mask bit or shape changes.
3. Allocate cached tensors with standard mutable tensor storage semantics (not restricted inference-only view modes) so compiled-graph entries consume them zero-copy without defensive per-call clones.
4. Copy invariant masks/RoPE tables into static CUDA-Graph persistent input buffers **once per captured graph instance** (keyed on graph instance identity so any graph recapture refreshes the buffers).

## Verification & Falsifier

- Assert exact bitwise equality (`max |Δ| == 0.0`) between cached and freshly built masks/RoPE tensors across all cached outputs, and confirm identical end-to-end numerical parity (`relerr` unchanged to the last digit).
- Measure paired end-to-end A/B latency (`cache OFF` vs `cache ON`) rather than summing isolated synchronized sub-stage timers; verify automatic cache invalidation by mutating a single bit in the padding mask.

## Pitfalls

- **Isolated-sum over-counting:** Timing each mask-builder with explicit device syncs destroys host/GPU pipelined overlap and overstates real end-to-end reclaim.
- **Stale captured-graph pointers:** If a CUDA Graph is recaptured with new persistent input buffer addresses, keying the one-time buffer refresh on graph identity is mandatory to avoid reading uninitialized memory.
- **Dynamic padding contracts:** Variable prompt lengths or dynamic sensor masks break cross-call invariance and turn the cache into pure key-check overhead unless bucketed by shape/mask hash.
