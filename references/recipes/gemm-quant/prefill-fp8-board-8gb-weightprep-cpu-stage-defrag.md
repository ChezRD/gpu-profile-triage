---
id: prefill-fp8-board-8gb-weightprep-cpu-stage-defrag
op: gemm.projection
technique: gpu-quant-cpu-stage-allocator-defrag
bottleneck: memory-capacity
hardware: NVIDIA sm_120 (Blackwell 8 GB VRAM, OS/WSL2 shared-memory oversubscription)
regime: dual-residency (BF16 decode + FP8 prefill) B=1 T=4096 prefill under captured graph replay on 8 GB VRAM
verdict: WIN
effect: On 8 GB VRAM GPUs with silent host-backed oversubscription (e.g. WSL2), flushing the caching allocator before graph-pool allocation drops reserved VRAM from 8.9-10.5 GB to 5.2 GB (preventing 25x PCIe-paging craters: ~322 -> ~10,566 tok/s), and staging GPU-quantized FP8 weights through host RAM before flushing eliminates the remaining ~1.6 GB pinned-segment fragmentation tail (reserved 8502 -> 4978 MB, frag 24 MiB -> 11,253 tok/s, 9.65x recovery, byte-identical weights; remaining gap vs native FP8 12,338 tok/s is dual-copy 5.3 vs 3.16 GB footprint).
model-scope: hybrid linear-attention (GDN/SSM) + periodic full-attention decoder
preconditions: Dual weight residency (BF16 + FP8) approaches physical VRAM limit (8 GB) where allocator fragmentation pushes reserved memory past physical capacity into PCIe paging; strict parity requires GPU-exact FP8 E4M3 rounding
failure-modes: Quantizing weights on CPU to avoid GPU transients alters ~0.05% of FP8 E4M3 bytes (12,738/25M) and causes parity failures; calling allocator cache flush while persistent FP8 tensors sit interleaved inside transient segments fails to reclaim the ~1.6 GB tail; defragmentation cannot fix underlying dual-copy capacity footprint
---

## Hardware & Mathematical Mechanism
When preparing prefill FP8 E4M3 weights from resident BF16 weights on an 8 GB VRAM GPU, per-layer concatenation and FP32 scaling (`w.to(fp32) / scale`) create `~4.8 GB` of large transient allocations inside the host-side GPU caching allocator. If the persistent quantized FP8 output tensor for each layer is allocated on the GPU immediately after those transients, the caching allocator carves the persistent FP8 tensor **out of the same memory segments** as the transients.

Because a GPU caching allocator can only return a segment to the OS driver when **100% of blocks inside that segment are free**, calling a cache flush after the preparation loop leaves every segment containing even one persistent FP8 tensor pinned:
- Naive GPU prep + cache flush: reserved drops only from `8502 MB -> 6562 MB` (peak `7048 MB`, a `~1.6 GB` un-reclaimable fragmentation tail).
- Combined with `~1 GB` of co-resident OS/process VRAM on an `8 GB` card, reserved memory hits the physical VRAM edge, forcing OS-managed shared-memory oversubscription (PCIe paging) during captured prefill graph replay and crashing throughput up to `25x` (`366-1166 tok/s`).

**Exact defragmentation protocol (zero numerical drift):**
1. Quantize each layer's weight **on the GPU** using the exact production FP8 E4M3 kernel.
2. Immediately copy the small quantized FP8 result + scale to host RAM and free the GPU FP8 tensor inside the loop.
3. After all layers finish, **zero** persistent FP8 tensors reside on the GPU; flushing the caching allocator returns 100% of transient segments (`reserved -> ~3.7 GB`).
4. Upload all staged FP8 weights back to the GPU contiguously into a clean, unfragmented pool (`reserved = 4978 MB`, fragmentation tail `= 24 MiB`).

Peak drops safely below physical VRAM, prefill recovers `9.65x` (`1166 -> 11,253 tok/s` same-session) and decode improves (`78 -> 87 tok/s`), while FP8 weight hashes remain 100% bitwise identical.

### Footprint Roofline vs GEMM Compute Roofline (`sm_120` 8 GB, `T=4096`)

| Configuration | Resident / Reserved VRAM | Warmed Prefill | Primary Bottleneck |
| --- | ---: | ---: | --- |
| Dual BF16 + FP8 (unflushed allocator) | `5.3 GB` (`8.9–10.5 GB` reserved) | `~322 tok/s` (`25x` crater) | Silent WSL2/OS PCIe paging |
| Dual BF16 + FP8 (post-prep `empty_cache` flush only) | `5.3 GB` (`5.2–6.56 GB` reserved) | `~10,566 tok/s` (`1.24x` BF16) | `~1.6 GB` pinned-segment frag + dual footprint |
| Dual BF16 + FP8 (GPU quant -> CPU stage -> flush -> contiguous upload) | `5.3 GB` (`4,978 MB` reserved, `24 MiB` frag) | **`11,253 tok/s`** | Dual-copy footprint (vs single-copy FP8) |
| Native FP8-only weights (no BF16 copy) | `3.16 GB` | `~12,338 tok/s` | Fits with `> 3 GB` headroom |

Microbenchmarks confirm row-wise FP8 GEMM already hits `1.5–2.45x` BF16; on 8 GB cards, adding extra dual-copy FP8 projections without dropping redundant BF16 copies pushes reserved memory back into bimodal PCIe oversubscription craters.

## Actionable Rule
1. Whenever offline/load-time GPU weight quantization allocates large FP32/BF16 transients near a physical VRAM ceiling, never keep persistent quantized outputs on the GPU during the loop.
2. Keep quantization compute strictly on the GPU, stage quantized outputs to host RAM per layer, flush the GPU allocator once zero persistent outputs remain, and then upload all quantized tensors contiguously.
3. Track `reserved_bytes < physical_VRAM - co_resident_margin` directly rather than relying on isolated wall-clock runs whose PCIe-thrash severity fluctuates with OS memory state.

## Verification & Falsifier
- Trace GPU allocator `allocated` vs `reserved` bytes before and after the flush+repack step; confirm `reserved - allocated` fragmentation tail drops from `~1.6 GB` to `< 50 MiB`.
- Hash the resulting GPU-resident FP8 weight tensors against the naive GPU-only path and assert exact bitwise equality (catching any accidental CPU rounding drift).
- Run a negative-control parity test alongside same-session prefill/decode throughput confirmation.

## Pitfalls
- **Do not move FP8 quantization to CPU** to dodge GPU transients: CPU vs GPU FP8 E4M3 rounding differs on `~0.05%` of weights (`12,738 / 25,000,000` on a single layer), flipping greedy argmax tokens and failing strict parity gates.
- Flushing the allocator cache *after* allocating persistent outputs inside transient segments leaves pinned segments intact.
- Defragmentation recovers only the `~1.6 GB` allocator fragmentation tail—it does not reduce the `~5.3 GB` true dual-copy footprint (`BF16 + FP8`) compared to single-copy native FP8 (`~3.16 GB`).
