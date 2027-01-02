---
id: pageable-staging-and-p2p-write-probe
op: e2e.pipeline
technique: pinned-dma-and-p2p-validation
bottleneck: host-sync
hardware: NVIDIA GPU (CUDA, PCIe / IOMMU multi-GPU)
regime: host-to-device / device-to-host transfers and multi-GPU peer-to-peer memory access
verdict: ANTI
effect: Pageable H2D/D2H transfers silently fall back to synchronous CPU staging at ~2.7 GB/s (vs >20 GB/s pinned PCIe DMA), and trusting cudaDeviceCanAccessPeer without an active write-fence-readback probe silently causes hangs or data corruption under IOMMU.
model-scope: any
preconditions: runtime performs recurring H2D/D2H transfers or cross-GPU P2P copies/writes
failure-modes: allocating host transfer buffers with malloc/new instead of pinned memory breaks asynchronous stream overlap and throttles bandwidth to ~2.7 GB/s; enabling P2P solely on cudaDeviceCanAccessPeer capability bit fails silently on IOMMU-restricted PCIe topologies
---

## Hardware & Mathematical Mechanism
GPU DMA engines require physical page addresses that cannot be migrated or swapped out during transfer. When an H2D or D2H transfer targets pageable host memory (`malloc` / OS virtual memory), the CUDA driver must:
1. Synchronize/allocate a temporary pinned staging buffer in host RAM;
2. Copy data on the CPU between pageable memory and the staging buffer;
3. Issue DMA from the staging buffer to the GPU.

This double-hop degrades transfer throughput from full PCIe Gen4/Gen5 DMA ($\sim 25\text{--}50\text{ GB/s}$) down to $\sim 2.7\text{ GB/s}$ on low-bandwidth/contended hosts and forces implicit stream synchronization on the host, blocking overlap with GPU compute. *(Live `sm_89` PCIe Gen4 x8 64 MiB warm check: H2D `pageable=11.59` vs `pinned=11.43 GB/s`, D2H `11.12` vs `12.36 GB/s [1.11×]` — the `~2.7 GB/s` figure is host/topology-dependent; the universal penalty is implicit sync & lost async overlap.)*

Separately, in multi-GPU PCIe systems, `cudaDeviceCanAccessPeer` queries hardware/driver topology metadata rather than executing a live PCIe peer transaction. When IOMMU / ACS (Access Control Services) is enabled in BIOS/OS, peer BAR writes may be dropped, rerouted improperly, or hang despite `cudaDeviceCanAccessPeer == 1`.

## Actionable Rule
1. Allocate all recurring host transfer buffers with page-locked (pinned) memory (`cudaMallocHost` / `cudaHostAlloc`) and pair transfers with `cudaMemcpyAsync` on the target stream.
2. Never trust `cudaDeviceCanAccessPeer` alone: at initialization, run an active P2P write-and-readback probe using `cudaMemcpyPeer` plus a device-side peer write followed by `__threadfence_system()` and host/peer verification before enabling direct P2P paths.
3. Fall back cleanly to staged pinned-host transfers if the live P2P probe fails.

## Verification & Falsifier
- Capture an `nsys` CUDA API + GPU trace (`nsys profile --trace=cuda`) and verify `pageable_memcpy_calls == 0` across steady-state inference and measured H2D/D2H bandwidth matches PCIe link roofline.
- Run the P2P write + `__threadfence_system()` + readback sentinel check across every enabled `(src_gpu, dst_gpu)` pair at startup and assert exact sentinel equality.

## Pitfalls
- Registering huge pageable buffers dynamically per step (`cudaHostRegister` in hot loops) incurs OS page-table lock overhead worse than pre-allocating a reusable pinned ring buffer.
- Using `__threadfence()` (device scope) instead of `__threadfence_system()` during peer probes fails to guarantee visibility across PCIe/system memory.
