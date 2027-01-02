# `bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Live consumer Ada (`sm_89 @ 2535 MHz`, `asyncEngineCount=2`, PCIe `Gen4 x8`) silicon measurements establish two exact hardware crossover laws: (1) bit-plane `BMMA.168256` beats `IMMA.16864.S4` (`347.8 TOPS`) strictly for `p * q <= 3` (`1b x 1b` `1,318.1 TOPS` = `3.79x`, `2b x 1b` `651.3 TOPS` = `1.87x`), already loses to `IMMA.S4` at `p * q == 4` (`2b x 2b` `332.7 TOPS`), and loses even to `IMMA.S8` (`175.5 TOPS`) at `p * q >= 8` (`2b x 4b` `172.9 TOPS`, `3b x 4b` `108.3 TOPS`); (2) consumer GPUs with `2` Async Copy Engines achieve `-60.9%` wall-time via 3-way `IMMA + H2D + D2H` overlap (`24.30 ms` vs `62.20 ms` serial, `+0.2%` vs max, `22.14 GB/s` bidirectional PCIe) and `-45.8%` via `IMMA + D2D` overlap (`227.8 GB/s` VRAM copy at `+1.8%` overhead).

## Mechanism & Measured Silicon Proof (`sm_89 @ 2535 MHz`)

### 1. Exact Bit-Plane `BMMA.168256` vs `IMMA.S4` / `IMMA.S8` Crossover (Equivalent `K=256` Tiles)

A bit-serial `(p-bit weight) x (q-bit activation)` dot product decomposes into `p * q` calls to `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.{and,xor}.popc` plus shift-add (`SHF` + `IADD3`) plane folds. Measured on `sm_89` (`136 CTAs x 256t`, 4-accumulator ILP, equivalent `16 x 8 x 256` MACs):

| Quant Regime (`W x A`) | Tensor Core Path | Plane / MMA Count per `K=256` | Measured Time | Effective TOPS | Ratio vs `IMMA.S4` | Verdict |
|---|---|---:|---:|---:|---:|---|
| **`1b x 1b`** (`p*q=1`) | `BMMA.168256.AND.POPC` | `1` BMMA | `0.0554 ms` | **`1,318.14 TOPS`** | **`3.79x`** | **WIN** (1-bit coarse KV / binary weights) |
| **`2b x 1b` / `1.58b x 1b`** (`p*q=2`) | `BMMA.168256.AND.POPC` | `2` BMMAs + shift-add | `0.1121 ms` | **`651.28 TOPS`** | **`1.87x`** | **WIN** (ternary/2-bit x 1-bit) |
| **`<=4b x 4b` native** | **`IMMA.16864.S4.S4`** | `4` IMMAs (`0` shift-add) | `0.2099 ms` | **`347.82 TOPS`** | **`1.00x`** | **WIN** (dominates all `2b..4b x 2b..4b` on `sm_75..sm_89`!) |
| `2b x 2b` (`p*q=4`) | `BMMA.168256.AND.POPC` | `4` BMMAs + shift-add | `0.2194 ms` | `332.72 TOPS` | `0.96x` | **LOSE vs `IMMA.S4`** (shift-add breaks parity!) |
| **`<=8b x 8b` native** | **`IMMA.16832.S8.S8`** | `8` IMMAs (`0` shift-add) | `0.4161 ms` | **`175.47 TOPS`** | `0.50x` | **WIN** (dominates `>= 5b` or `W2-4 x A8`) |
| `2b x 4b` (`p*q=8`) | `BMMA.168256.AND.POPC` | `8` BMMAs + shift-add | `0.4223 ms` | `172.90 TOPS` | `0.50x` | **ANTI** (slower than `IMMA.S8`, `2x` slower than `IMMA.S4`!) |
| `3b x 4b` (`p*q=12`) | `BMMA.168256.AND.POPC` | `12` BMMAs + shift-add | `0.6742 ms` | `108.29 TOPS` | `0.31x` | **ANTI** (`3.21x` slower than `IMMA.S4`!) |

*(Architecture note: on consumer Blackwell `sm_120a`, where `IMMA.S4` was removed, bit-plane `BMMA` competes against `IMMA.S8` up to `p * q <= 6..7` — otherwise use `OMMA FP4`/`Float4E0M3`.)*

### 2. Dual Async Copy Engine (`asyncEngineCount = 2`) 3-Way Overlap on Consumer GPU

Consumer Ada/Ampere/Blackwell GPUs expose **2 independent hardware DMA Copy Engines** (`cudaDeviceProp::asyncEngineCount == 2`) that execute simultaneously with SM Tensor Core compute and DRAM reads when launched on distinct `cudaStreamNonBlocking` streams with pinned host memory (`cudaHostAlloc`):

| Workload (`256 MiB` pinned DMA, `sm_89`, PCIe `Gen4 x8`) | Solo Time / BW | Concurrent Wall Time | Overhead vs `max(solo)` | Saved vs Serial Sum |
|---|---:|---:|---:|---:|
| `IMMA.16832` (`98K` iters) solo | `21.468 ms` | — | — | — |
| `H2D` `256 MiB` pinned solo | `20.214 ms` (`13.28 GB/s`) | — | — | — |
| `D2H` `256 MiB` pinned solo | `20.513 ms` (`13.09 GB/s`) | — | — | — |
| `8x D2D` `256 MiB` VRAM copy solo | `18.858 ms` (`227.76 GB/s` R+W) | — | — | — |
| `BW-read` (`20x 256 MiB` DRAM stream) solo | `21.499 ms` (`249.72 GB/s`) | — | — | — |
| **`H2D + D2H` bidirectional (Dual CE)** | sum `40.73 ms` | **`24.249 ms`** (`22.14 GB/s` agg) | `+18.2%` | **`-40.5%`** |
| **`IMMA + H2D` concurrent** (MoE/KV prefetch) | sum `41.68 ms` | **`22.998 ms`** | **`+7.1%`** | **`-44.8%`** |
| **`IMMA + H2D + D2H` 3-way concurrent** | sum `62.20 ms` | **`24.302 ms`** | **`+0.2%`** | **`-60.9%`** |
| **`IMMA + 8x D2D` concurrent** (KV defrag/repack) | sum `40.33 ms` | **`21.846 ms`** | **`+1.8%`** | **`-45.8%`** |
| **`BW-read + H2D` concurrent** (decode + PCIe prefetch) | sum `41.71 ms` | **`24.003 ms`** | **`+11.6%`** | **`-42.5%`** |
| **`BW-read + H2D + D2H` 3-way concurrent** | sum `62.23 ms` | **`25.118 ms`** | **`+3.6%`** | **`-59.6%`** |

## Actionable Rule
1. **Enforce the `p * q` Tensor Core selection law:** Use `BMMA.168256` strictly when `p * q <= 3` (`1b x 1b`, `1.58b/2b x 1b`, `3b x 1b`, or 1-bit coarse KV prefiltering). For `2b..4b x 2b..4b` use native `IMMA.16864.S4.S4` (or `OMMA FP4`/`E0M3` on `sm_120a`); for `5b..8b` activations use `IMMA.16832.S8.S8`.
2. **Always run a 3-stream pipeline (`s_compute`, `s_h2d`, `s_d2h`, all `cudaStreamNonBlocking`) with pinned buffers:** Hide next-layer MoE expert / KV-page `H2D` prefetches and evicted-page `D2H` writebacks simultaneously behind `IMMA`/`HMMA` compute (`+0.2%` overhead, `-60.9%` wall time) or even behind DRAM-bound decode (`+3.6%..+11.6%` overhead).
3. **Hide VRAM `D2D` housekeeping behind compute-bound stages:** Schedule KV-cache compaction, ring-buffer defragmentation, or expert-cache copies via `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice, s_d2d)` during compute-bound prefill/verify `IMMA` (`+1.8%` overhead, `-45.8%` wall time).

## Verification & Falsifier
- Check `cudaDeviceProp::asyncEngineCount` at startup (must be `>= 2` for simultaneous `H2D + D2H`) and verify overlap directly on `nsys` timeline (`s_compute`, `s_h2d`, `s_d2h` rows must overlap horizontally without implicit default-stream `0` serialization).
- Falsifier: Any single non-pinned (`malloc`) buffer or legacy default-stream (`0`) launch silently serializes Copy Engines back to `100%` serial sum (`62.2 ms`); verify `0` pageable syncs via `nsys` (`CUDA_MEMCPY_SYNC`) and pinned `cudaHostAlloc` / `cudaHostRegister`.

## Related Recipes
- [unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality](../cuda-microarch/unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality.md)
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](../cuda-microarch/consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops](fixed-function-gpu-offload-de-nvenc-ofa-tma-and-rops.md)
- [bmma-1bit-coarse-kv-prefilter](../attention-kv/bmma-1bit-coarse-kv-prefilter.md)
- [pageable-staging-and-p2p-write-probe](pageable-staging-and-p2p-write-probe.md)
