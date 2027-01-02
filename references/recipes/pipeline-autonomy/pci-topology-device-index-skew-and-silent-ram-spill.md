# `pci-topology-device-index-skew-and-silent-ram-spill`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-capacity`
- **Backend:** `any`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Drivers that silently spill excess VRAM into host RAM/GTT collapse decode 2.5-3.8x (`130 -> 34-51 tok/s`) while process RSS stays ~0.5 GB, while iGPU/dGPU API index mismatch (`10x` slowdown), behind-switch `x16` endpoint lies (`x4` root port), and consumer root-complex P2P (`-15..-28%`) silently ruin multi-GPU scaling.

## Mechanism & Math
Four hardware-topology and driver-memory mechanisms cause silent order-of-magnitude slowdowns on consumer workstations:
1. **Silent VRAM -> Host RAM Spill (GTT / Shared GPU Memory):** Instead of failing fast with OOM, drivers/allocators can spill scratch or KV allocations over PCIe (`x4`/`x8` Gen4 = `7–14 GB/s` vs `288–936 GB/s` VRAM—a `20–65×` bandwidth drop!). Decode collapses `130 -> 34–51 tok/s` while OS process `RSS` stays tiny (`~0.5 GB`) because device buffers live in kernel GTT/mapped pages. Large micro-batch scratch (`ubatch=2048 -> 9.8 GB` vs `ubatch=512 -> 3.2 GB`) triggers this silently.
2. **Cross-API Device Index Skew:** Graphics/graphics API and Compute (compute API) APIs enumerate PCIe/integrated GPUs in different orders, and an iGPU reports shared system RAM (`~30 GiB`) as "VRAM"—causing index-based selection (`DEV=1`) to run silently on the iGPU at `10×` slower throughput (`10 vs 100 tok/s`).
3. **PCIe Switch Endpoint Masking:** Multi-GPU cards with an on-board PCIe bridge report `x16` at the GPU endpoint even when plugged into an `x4` CPU root port or M.2 riser (`14.4 vs 28.5 GB/s`), capping TP all-reduce by the narrowest hop.
4. **Root-Complex P2P vs Host-Pinned All-Reduce & `mmap` Hang:** On consumer motherboards lacking a PCIe switch, uncached P2P writes bounce through the CPU root complex and contend on GPU 0 (`-15%..-28%` vs host-mapped DDR5 single-hop collectives); meanwhile registering tens-of-GiB `mmap` files as GPU userptr can hang driver initialization (`5+ min` at 3% GPU activity vs `20 s` via direct I/O).

## Actionable Rule
1. Always map GPUs by **PCIe Bus ID** (cross-checking compute vs graphics APIs) and read PCIe `current_link_width/speed` at the **CPU root port under active load** (not the GPU endpoint at idle).
2. Monitor hardware/driver spilled-memory counters (`USED_GTT`, OS display-driver shared GPU memory, unified page migrations) after long-context (`16K+`) runs; enforce explicit VRAM headroom (`>= 640–768 MiB`) and bound prefill micro-batch scratch (`ubatch <= 512..1024`) to keep host-spilled GPU memory `< 100 MB`.
3. On consumer root-complex multi-GPU boards (no PLX switch), benchmark host-mapped pinned RAM collectives against P2P (`cudaDeviceCanAccessPeer`), and bypass `mmap` userptr registration (`direct I/O`) on `>= 30 GiB` model loads if driver init stalls.

## Verification & Falsifier
- **Live RTX 4060 Ti check:** `nvidia-smi` confirmed `00000000:01:00.0` at `PCIe Gen4 x8` (`max width 8`, not `x16`).
- **`cudaHostAllocMapped` zero-copy trap (`sm_89 @ 2535 MHz`, `8.3 MiB` 4K image, `CUDA 13.5`):** Gating `cudaHostAllocMapped` solely on `cudaDevAttrIntegrated > 0` hurts multi-pass kernels and coherent dual-memory superchips (`HBM + C2C`): on discrete PCIe, a `1×` streaming read ran faster mapped (`0.695` vs `0.788 ms` H2D+VRAM, `0.88×`), **but a `9×` 2D stencil collapsed `3.09×` (`2.544` vs `0.823 ms`)**. Always probe multi-pass reuse bandwidth before enabling mapped zero-copy.
- **Falsifier:** Run a `16K` context trace while polling `USED_GTT` / shared GPU memory / `cudaMemGetInfo`; any non-zero host spillover (`> 100 MB`) or root-port link `< x8` invalidates in-VRAM scaling claims.

## Pitfalls
- Checking only `ps` RSS or GPU endpoint link width while missing gigabytes of GTT/shared-RAM spillover or an `x4` M.2 riser bottleneck.
