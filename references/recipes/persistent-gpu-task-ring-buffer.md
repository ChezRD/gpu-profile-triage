---
id: persistent-gpu-task-ring-buffer
op: e2e.pipeline
technique: persistent-cta-device-task-ring-buffer
bottleneck: host-sync
hardware: NVIDIA GPU (sm_70+)
regime: dynamic MoE routing, ragged continuous batching, or multi-step decode where static graph capture breaks
verdict: CONDITIONAL
effect: Launching persistent CTAs polling a lock-free device task ring with a pinned mapped host handoff ring eliminates per-step cudaStreamSynchronize and host launch storms while sustaining steady SM utilization
model-scope: MoE, ragged-batch continuous decoder, any dynamic-topology inference pipeline
preconditions: GPU supports system-scope atomics and mapped pinned memory (cudaHostAllocMapped); workload grid fits within resident persistent CTA budget (1..K CTAs/SM) without starving concurrent kernels
failure-modes: deadlock from oversubscribing persistent CTAs or missing acquire/release fences; PCIe polling traffic saturating host-device bus if host-mapped ring is polled by every CTA instead of a single coordinator; broken visibility across PCIe without __threadfence_system()
---

## Hardware & Mathematical Mechanism

Dynamic MoE expert routing, variable-length ragged continuous batching, and cross-layer control flow produce data-dependent launch geometries that break static CUDA Graph topologies. Falling back to eager per-layer host launches introduces host-sync bubbles (`cudaStreamSynchronize` to read routing counts or sampled token IDs) and microsecond launch gaps between short kernels.

A persistent-kernel architecture inverts control:
1. **Persistent resident grid:** Launch `N_SM * K` CTAs (`1 <= K <= max_resident_CTAs/SM`) once for the serving session.
2. **Device-resident lock-free task ring:** Worker CTAs pop work descriptors from a ring buffer in global memory synchronized via `cuda::atomic` `memory_order_acquire` / `memory_order_release` on `head`/`tail` indices.
3. **Host-device mapped ring:** Host enqueues incoming requests and reads completed token IDs through a small pinned, device-mapped ring (`cudaHostAllocMapped`). Device writes flush across PCIe via `__threadfence_system()` before advancing the release tail, eliminating per-step `cudaStreamSynchronize` calls entirely.

## Actionable Rule

- Keep persistent CTA count within the SM residency cap so all worker blocks are simultaneously active and cannot deadlock waiting on unscheduled blocks.
- Restrict PCIe-mapped host-ring polling to a single leader thread/CTA (which fans out descriptors into the device-local ring) to avoid `N_SM`-way PCIe read amplification.
- Pair every descriptor write with a release fence (`__threadfence_system()` for host-visible writes, `cuda::atomic` release for device-only rings) and every consumer read with an acquire load.
- Use exponential backoff or `nanosleep` in idle polling loops to avoid wasting memory-controller bandwidth and power when queues are empty.

## Verification & Falsifier

- Profile with `nsys` and confirm `0` per-step `cudaStreamSynchronize` calls and continuous kernel occupancy without inter-layer launch gaps.
- Run under `compute-sanitizer --tool racecheck` and `compute-sanitizer --tool synccheck` across ragged-batch stress tests to verify zero shared/global data races and barrier deadlocks.
- Falsify against static graph capture when topology is fixed: if shapes are static, captured graphs avoid persistent-CTA register/SMEM partitioning limits.

## Pitfalls

- **Oversubscription deadlock:** Launching more persistent CTAs than can reside concurrently on the GPU deadlocks if active CTAs wait on tasks produced by unscheduled CTAs.
- **Missing system fence:** Device-scope `__threadfence()` does not guarantee visibility to host reads over PCIe; host-visible completion flags require `__threadfence_system()`.
- **Static resource partitioning:** Persistent mega-kernels carry the maximum register and SMEM footprint of all dispatched sub-ops, which can reduce occupancy compared to specialized kernels if sub-ops have mismatched resource profiles.
