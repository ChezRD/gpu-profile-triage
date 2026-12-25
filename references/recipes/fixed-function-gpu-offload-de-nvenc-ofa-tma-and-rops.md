# `fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Five non-SM fixed-function GPU engines run orthogonally to CUDA/Tensor Cores (`0%` SM compute burn, sharing only DRAM/PCIe): Blackwell's `600 GB/s` Hardware Decompression Engine (`cuMemBatchDecompressAsync`), `sm_90+` TMA bulk copy/reduce (`cp.reduce.async.bulk.tensor`), Dual Copy Engines, NVENC `ME-only` / `NVOFA` optical flow (`8`-session consumer GeForce cap), and Rasterizer/ROP blending + CUDA Green Contexts (`cuGreenCtxCreate`).

## Mechanism & Math
When SMs are compute- or register-saturated, offloading orthogonal work onto fixed-function GPU die blocks reclaims free silicon throughput without stealing warp issue slots:

| Fixed-Function Block | Target Archs | Offloadable Workload | SM Burn | Hard Constraints & `ANTI` Boundary |
|---|---|---|---|---|
| **Hardware Decompression Engine (`DE`)** (`cuMemBatchDecompressAsync` / `nvCOMP v4.2+`) | Blackwell (`sm_100`, `sm_120`) | In-transit **LZ4 / Snappy / Deflate / GZip** decompression up to **`600 GB/s`** streaming from PCIe/C2C/VRAM (compressed checkpoints, cold MoE/KV pages, columnar analytics) | `0%` SM & `0%` CPU | Requires batched async chunks (`paramsArray`) on a CUDA stream; tiny `< 4 KB` per-token chunks pay API/launch latency. |
| **TMA (`cp.async.bulk` & `cp.reduce.async.bulk.tensor`)** | Hopper/Blackwell (`sm_90+`) | Multi-D tensor DMA, cluster multicast, and **SM-free global `.add`/`.min`/`.max` reductions** directly from SMEM -> GMEM | `1` uniform thread/CTA (`0` per-thread regs) | Requires 16B alignment + tensor map descriptor; for `M <= 16` or indexed MoE on `sm_120`, `cp.async` often beats `TMA`. |
| **Dual / Async Copy Engines (`CE` / DMA)** | All modern CUDA GPUs | Bidirectional H2D + D2H (`cudaMemcpyAsync` on non-blocking streams with pinned host memory) overlapped with SM compute | `0%` SM | Only overlaps with **pinned** (`cudaHostAlloc`) host memory and non-default streams (`cudaStreamNonBlocking`); pageable RAM forces silent sync! |
| **NVENC `ME-only` & Optical Flow Accelerator (`NVOFA`)** | Turing+ (`sm_75+`, excl. DC compute-only SKUs) | Hardware block-matching motion vectors (`4x4`/`2x2`/`1x1` grids), SAD/template matching, stereo disparity, CV tracking | NVENC: `~0%` SM (`+2 W`, steals `~7%` IMMA / `~13%` DRAM BW); **NVOFA: `8` hidden SM CUDA kernels/call!** | **Measured `sm_89` trap (`nsys`):** every `nvOFExecute` (`CUdeviceptr`) launches `5x Gaussian_Subsample2x2_Luma_BL2BL_v2` + `Convert_PL2BL` + `2x Convert_BL2PL` on SMs + `~468 us` host stall -> **`0%` overlap (`-0.7%`) with 100%-busy `IMMA` without Green Contexts!** NVENC has driver-dependent session caps (newer drivers allow `>=10`, older GeForce caps at `3-8`) -> **`ANTI` for sub-ms LLM decode**. |
| **Rasterizer + ROPs (`glBlendFunc` / Vulkan interop)** | Graphics-capable GPUs (`sm_75/86/89/120`) | Heavy-contention 2D scatter/histograms, database spatial joins, conservative raster binning using hardware ROP atomic FP32/blend caches | `0%` SM `atomicAdd` | High Vulkan/OpenGL-CUDA external-semaphore + render-pass setup latency; pays off ONLY on large batched 2D scatter/join workloads, never micro-kernels. |
| **CUDA Green Contexts (`cuGreenCtxCreate`)** | CUDA 12.4+ (`sm_80+`) | Spatial SM partitioning (pinning e.g. `10%` SMs for latency-critical decode/comm and `90%` for prefill/background work on one GPU) | Isolates SM contention | Does NOT partition DRAM bandwidth or L2 cache — heavy L2-thrashing co-tenants still interfere unless L2 persistence / `.EF` is bounded. |

## Actionable Rule
1. **Compressed PCIe/VRAM streaming on Blackwell (`sm_100`/`sm_120`):** Route LZ4/Snappy/Deflate cold-weight, KV-offload, or dataset streams through `cuMemBatchDecompressAsync` (`nvCOMP`) on a dedicated stream overlapped with compute, keeping SMs 100% dedicated to math.
2. **SM-free global reductions on `sm_90+`:** Replace epilogue Split-K/gradient `atomicAdd` loops with `cp.reduce.async.bulk.tensor.{add,min,max}` (TMA reduction) from SMEM to GMEM whenever output tiles are contiguous and 16B-aligned.
3. **Co-located latency + throughput pipelines:** Use `cudaStreamNonBlocking` + pinned host memory for DMA overlap, and `cuGreenCtxCreate` (Green Contexts) to reserve dedicated SMs for latency-critical decode/NCCL rings instead of letting large prefill grids starve tail latency.
4. **NVENC `ME-only` / `NVOFA` / ROP offload gate:** Only adopt on batch 2D/vision/spatial workloads with zero-copy CUDA-interop surfaces (`CUarray`/Vulkan external mem) where total surface-format conversion + sync latency is `< 10%` of the replaced SM kernel time; respect the `8`-session consumer GeForce NVENC limit.

## Verification & Falsifier
- **Live consumer Ada (`sm_89`, `165 W` TDP, pinned `2535 MHz` & unpinned) empirical overlap proofs:**
  - **Dual Async Copy Engines (`asyncEngineCount=2`, `256 MiB` pinned DMA):** `IMMA + H2D + D2H` 3-way overlap finishes in `24.30 ms` vs `62.20 ms` serial (`-60.9%` wall-time, `+0.2%` vs max, `22.14 GB/s` bidirectional PCIe); `IMMA + D2D` (`227.8 GB/s`) finishes in `21.85 ms` vs `40.33 ms` (`-45.8%`, `+1.8%` vs max).
  - **NVENC (`2x 1080p h264_nvenc`, `ENC=100%`) concurrent with `IMMA.16832` / `BW-read`:** adds only **`+2.1-2.4 W`** (`83.7 -> 85.8 W`, `0 MHz` TDP clock drop on `165 W` board), but reduces `IMMA` by **`-7.1%`** (`165.89 -> 154.19 TOPS` pinned, `164.03 -> 153.63 TOPS` unpinned) and steals **`-12.7%`..`-14.6%` DRAM BW** from `BW-read` (`249.03 -> 217.30 GB/s`, `~32 GB/s`).
  - **NVOFA v5.0 (`libnvidia-opticalflow.so.1`, `1920x1080`, `grid=4x4`, `GRAY8 + COST`, `CUdeviceptr`) concurrent with `IMMA.16832` (`2` `cudaStreamNonBlocking` streams, 1 process):** Solo = **`677.7 us/frame` (`191.2 Mblocks/s`)**; concurrent `IMMA (34.81 ms) + 50x OFA (33.89 ms)` serialized to **`69.21 ms` (`0%` overlap, `-0.7%` vs serial sum; even with 2 host threads or `34`-CTA half-grid!)** because `nsys` revealed `8` hidden SM CUDA kernels per `nvOFExecute` (`5x Gaussian_Subsample2x2_Luma_BL2BL_v2`, `1x Convert_PL2BL`, `2x Convert_BL2PL`) plus `~468 us/call` host blocking (`23.42 ms` host return for `50` calls).
- **Hardware specifications & API verification:**
  - Blackwell `DE`: `cuMemBatchDecompressAsync(CUmemDecompressParams*, count, flags, errorIndex, stream)` (`nvCOMP v4.2+`, up to `600 GB/s` LZ4/Snappy/Deflate/GZip).
  - `TMA` `cp.reduce.async.bulk.tensor` (`sm_90+`) and `cuGreenCtxCreate` (CUDA 12.4+) verified in CUDA Driver/PTX specifications.
- **Falsifier:** Capture an `nsys` timeline (`gpu_diag.py nsys-capture`) showing the fixed-function engine row (`Copy Engine` / `NVENC` / `DE` / `GreenCtx` streams) executing **in parallel** with SM compute kernels; if the fixed-function engine runs serially before/after SMs or interop syncs exceed saved SM time, revert to a fused SM kernel.

## Pitfalls
- Using `cudaMemcpyAsync` on non-pinned host memory or on default stream `0` silently serializes Copy Engine DMA against SM kernels (`default-stream-implicit-sync-serializes-side-streams`).
- Trying to repurpose NVENC/OFA/ROPs for sub-millisecond per-token LLM decode burns more time in surface layout conversion and driver submission than a 50 us fused CUDA kernel.
- Assuming CUDA Green Contexts isolate DRAM bandwidth or L2 cache: SMs are partitioned spatially, but L2 and DRAM remain shared across all green contexts.
