# `hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing`

- **Op:** `kv-cache`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** GPU attention kernels require a **`layer-first`** KV layout in HBM (`[layer, page, ...]`), but offloading scattered per-layer slices (`4–16 KiB`) directly over PCIe collapses link bandwidth to `2.5–7.8 GB/s`; coalescing all layers of each page into a contiguous **`page-first`** staging buffer on GPU (`0.02–0.42 ms` at HBM speed) before DMA/RDMA saturates PCIe (`12.8–13.3 GB/s`) for **`1.52×` to `5.10×` end-to-end speedup** on live `sm_89` silicon.

## Mechanism & Math
1. **The layout mismatch between GPU compute and PCIe/NVMe/RDMA offload:**
   - **GPU HBM (`layer-first`):** Attention executes layer $0, 1, \dots, L-1$ sequentially, so contiguous per-layer KV pools maximize L2/DRAM coalescing during forward passes.
   - **Host RAM / NVMe / RDMA (`page-first`):** Offloading or restoring a logical KV prefix page touches all $L$ layers and both $K$ and $V$ (`2L` small slices). For `48` layers × `2 (K+V)` = `96` slices per page, a `4 KiB`–`16 KiB` quantized KV slice forces `3,072` separate tiny DMA commands per `32` pages, choking PCIe TLP packetization and CUDA driver submission overhead.
2. **GPU-side HBM gather/scatter + coalesced PCIe DMA math:**
   - HBM bandwidth (`288–1,000+ GB/s`) is **`20–80×` faster** than consumer PCIe (`12–25 GB/s`).
   - Spending `~0.02–0.42 ms` in a single GPU gather kernel to pack `2L` scattered slices into a contiguous **page-first** staging buffer (`384 KiB – 6 MiB` per page) turns `3,072` tiny DMA calls into `32` contiguous bursts, lifting PCIe efficiency from `19%` to `98%` of link peak and enabling zero-copy single-object writes to host RAM, NVMe, or RDMA peers.
3. **Crossover threshold by slice size:**
   - When each `(layer, K/V, page)` slice is small (`<= 16–32 KiB`, typical for quantized `k4v4`/`k5v5`/FP8/MLA pages), PCIe launch/TLP overhead dominates and page-first coalescing yields **`1.5×–5.1×` end-to-end gain**.
   - Once individual slices exceed `>= 64–128 KiB`, scattered PCIe already reaches `~80–85%` of link peak and the extra HBM gather narrows net gain to `1.06×–1.15×`.

## Actionable Rule
1. **Keep `layer-first` KV in GPU HBM for attention, and convert to `page-first` for host/NVMe/RDMA tiers** via a lightweight GPU gather/scatter kernel into a pinned staging ring buffer whenever per-layer-page slice size is `<= 32 KiB`.
2. **Always use pinned (`cudaMallocHost`) host staging buffers and a dedicated async copy stream** so `page-first` H2D/D2H transfers overlap with compute on the main stream (`cudaMemcpyAsync` on pageable memory silently serializes and drops bandwidth `2–3×`).
3. **Overlap layer-by-layer prefetch only when per-layer transfer size is large enough to saturate PCIe** (`>= 64 KiB` per batch of restored pages); otherwise coalesce across layers into contiguous `page-first` chunks first.

## Verification & Falsifier
- **Evidence (live RTX 4060 Ti `sm_89 @ 2535 MHz`, `48` layers × `2 (K+V)` × `32` pages, pinned host memory, PCIe Gen4 ×8 ~`13.3 GB/s` ceiling):**
  - **`4 KiB` slice (`12.0 MiB`, `3,072` scattered vs. `32` coalesced `384 KiB` calls):**
    - D2H: scattered **`5.121 ms` (`2.46 GB/s`)** -> coalesced **`0.986 ms` (`12.76 GB/s`)** + HBM gather `0.019 ms` = **`5.10×` end-to-end speedup** (`5.19×` raw DMA).
    - H2D: scattered **`5.051 ms` (`2.49 GB/s`)** -> coalesced **`1.038 ms` (`12.12 GB/s`)** = **`4.78×` end-to-end speedup**.
  - **`16 KiB` slice (`48.0 MiB`, `3,072` scattered vs. `32` coalesced `1.5 MiB` calls):**
    - D2H: scattered **`6.498 ms` (`7.75 GB/s`)** -> coalesced **`3.844 ms` (`13.09 GB/s`)** + HBM gather `0.417 ms` = **`1.52×` end-to-end speedup**.
    - H2D: scattered **`7.958 ms` (`6.32 GB/s`)** -> coalesced **`3.836 ms` (`13.12 GB/s`)** = **`1.87×` end-to-end speedup** (`2.07×` raw DMA).
  - **`64 KiB` slice (`192.0 MiB`):** D2H `11.17 -> 13.12 GB/s` (`1.06×` E2E); H2D `10.39 -> 13.31 GB/s` (`1.15×` E2E).
- **Falsifier:** Measure effective PCIe GB/s (`total_kv_bytes / (dma_ms + gather_ms)`) on your actual page/layer slice size via `nsys`; if scattered DMA already exceeds `85%` of host-to-device pinned bandwidth (`slice >= 64–128 KiB`), skip the extra HBM gather pass.

## Pitfalls
- Issuing `2L` individual `cudaMemcpyAsync` calls per evicted page inside a Python/host loop adds massive CPU launch overhead on top of PCIe fragmentation (`< 3 GB/s` effective).
- Using unpinned host memory for `page-first` KV caches silently forces synchronous host staging copies inside the CUDA driver and destroys compute-DMA overlap.
