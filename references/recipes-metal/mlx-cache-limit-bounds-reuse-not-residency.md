---
id: mlx-cache-limit-bounds-reuse-not-residency
op: e2e.pipeline
technique: allocator-reuse-cache-bounding
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU (M1 Pro, M4) + neural coprocessor (NPU)
regime: model initialization and steady-state inference under tight unified-memory caps
verdict: CONDITIONAL
effect: Capping a GPU runtime's allocator cache limit (e.g., 1 GiB) bounds only freed reusable buffers held in the allocator pool—not live tensor residency, total process RSS, or external NPU/coprocessor allocations—and shows host- and workload-sensitive latency variance that cannot be generalized across devices.
model-scope: any large model running on unified-memory SoCs near physical memory ceilings (especially heterogeneous GPU + NPU pipelines)
preconditions: GPU runtime uses a caching memory allocator with a configurable reuse pool ceiling; total unified-memory budget must account for live GPU tensors, reusable pool, coprocessor buffers, and host OS overhead separately
failure-modes: treating an allocator reuse-cache limit as a hard peak-memory cap (OOMs when live tensors + coprocessor allocations exceed budget); generalizing a single host's tuned cache limit to different RAM sizes or workloads; ignoring allocation-thrashing latency when the cache limit is set below the per-step transient working set
---

## Hardware & Mathematical Mechanism

On unified-memory SoCs, physical DRAM is shared across live GPU tensors, the GPU allocator's freed-buffer reuse cache, separate coprocessor (NPU) runtime allocations, and host process memory:

$$M_{\text{physical\_peak}} = M_{\text{live\_gpu}} + M_{\text{cache\_gpu}} + M_{\text{coprocessor}} + M_{\text{host}}$$

Configuring the GPU allocator's cache limit $C_{\max}$ (e.g., $C_{\max} = 1\text{ GiB}$) constrains **only** $M_{\text{cache\_gpu}} \le C_{\max}$ (the pool of already-freed buffers retained to satisfy future allocations without OS page faults or driver allocation calls). It exerts zero direct control over:
- $M_{\text{live\_gpu}}$ (model weights, KV cache, live activations, and compiled-graph buffers),
- $M_{\text{coprocessor}}$ (weights and scratchpads allocated outside the GPU runtime by a neural coprocessor), or
- $M_{\text{host}}$ (tokenizer, runtime metadata, OS buffers).

Setting $C_{\max}$ creates a host-dependent tradeoff:
- **Too high:** Retained freed slabs inflate $M_{\text{physical\_peak}}$, pushing unified memory into OS compression/swap or OOM kills when $M_{\text{live\_gpu}} + M_{\text{coprocessor}}$ spikes.
- **Too low ($C_{\max} < M_{\text{transient\_step}}$):** Freed transient buffers are returned to the OS mid-step and re-allocated via kernel driver calls on the next step, adding unpredictable latency variance (as seen when an identical 1 GiB setting failed an initial latency gate on a 9B model and passed only on independent reassessment).

## Actionable Rule

1. Size unified-memory headroom explicitly as $M_{\text{avail}} - (M_{\text{live\_gpu}} + M_{\text{coprocessor}} + M_{\text{host}})$ first; never use the GPU allocator cache limit as a substitute for bounding live KV cache or coprocessor residency.
2. Set $C_{\max}$ per target host and workload at least as large as the peak transient single-step scratch working set while staying strictly below remaining unified-memory headroom.
3. Account for NPU/coprocessor allocations via OS-level process footprint (`phys_footprint` / RSS) rather than relying solely on the GPU runtime's internal memory counter.

## Verification & Falsifier

- Monitor both GPU-allocator counters (`active_bytes`, `cache_bytes`) and OS-level total physical footprint (`phys_footprint`, swap-ins/pageouts) across cold load, peak prefill, and long-context decode.
- Falsifier: if lowering $C_{\max}$ does not reduce OS `phys_footprint` below the unified-memory cap, the pressure comes from $M_{\text{live\_gpu}}$ or $M_{\text{coprocessor}}$ (not reuse caching); if lowering $C_{\max}$ increases driver allocation time or step latency variance, $C_{\max}$ is below the transient working set.

## Pitfalls

- Copying a tuned cache cap (e.g., `1 GiB`) blindly from a 16 GiB host to a 32 GiB or 96 GiB host, or from a dense GPU-only model to a hybrid GPU+NPU model.
- Relying on GPU runtime peak-memory reports alone when a neural coprocessor holds gigabytes of weights outside the GPU allocator's accounting.
- Interpreting a single noisy benchmark run under memory pressure as proof that a cache-limit change is universally beneficial.
