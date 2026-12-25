# `kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch`

- **Op:** `kv-cache`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Sub-byte quantized KV formats with non-power-of-two per-token bytes (`704 B/tok`, `4 tok = 2,816 B`) waste `31.25%` (`1,280 B`) inside a `4 KiB` NVMe/DMA slot—erasing compression on disk—whereas sizing the page to an exact `4 KiB` multiple (`K5V4` `640 B/tok`, `32 tok = 20,480 B = 5 × 4 KiB`, `0 B` pad) preserves 100% capacity gain, cuts LRU lookups `8×`, speeds sparse decode `+4.2%..+7%`, and pairs with `L-3` lookahead prefetch over a 3-tier `VRAM LRU -> OS Buffered Page Cache -> NVMe` hierarchy (`9.58×` over `O_DIRECT` at `96.8%` hit, avoiding DRAM-less SSD post-`fsync` `12.8 ms` `p99` cliffs).

## Mechanism & Math
1. **4 KiB Storage & DMA Alignment Waste (`page_pad_waste_pct`):**
   - For block-quantized KV (`32`-element groups with `UE8M7` or `FP16` scales), compute exact per-token bytes across `(n_kv, head_dim)` and check alignment to the `4,096 B` NVMe/DMA page quantum:
     $$\text{page\_pad\_waste\_pct} = 1 - \frac{\text{tokens\_per\_page} \times \text{bytes\_per\_tok}}{\lceil (\text{tokens\_per\_page} \times \text{bytes\_per\_tok}) / 4096 \rceil \times 4096}$$
   - Example (`n_kv = 2, D = 256`, `32` groups/tok):
     - **FP8 (`1,024 B/tok`):** `4 tok = 4,096 B` (`0.0%` pad).
     - **Symmetric 5-bit `K5V5` (`22 B/32 el` = `704 B/tok`):** `4 tok = 2,816 B` inside a `4,096 B` slot wastes **`1,280 B` (`31.25%`)**, inflating on-disk size right back to FP8 (`160 GiB` instead of `110 GiB` at `16 × 1M` tokens).
     - **Asymmetric `K5V4` (`640 B/tok`, `4`-bit V drops `v_lo1`):** `32 tok = 20,480 B = 5 × 4,096 B` (**`0.0%` pad**), keeping the full `1.60×` storage reduction (`100 GiB` at `16 × 1M`), cutting LRU directory lookups `8×` (`64` vs `512` pages for `2,048` attended tokens), and lifting NVMe sequential efficiency (`16–20 KiB` random reads deliver `1.8×` higher MB/s than `4 KiB`). At `D = 128` (`320 B/tok`), the same `0 B`-pad `20,480 B` quantum holds `64 tok`.
     - **Symmetric `K4V4` (`576 B/tok`):** `7 tok = 4,032 B` (`1.6%` pad) or `64 tok = 36,864 B = 9 × 4,096 B` (`0.0%` pad).
   - **Hybrid Long-Context KV Tier Crossover (`256K` vs `1M`, `K5V4` `5.0 b/el`):**
     - **SSM/Mamba-2 + few dense global layers (`6` global, `H_kv = 2, D = 128, rep = 16`):** `1M` KV = `1.875 GiB` (`16 × 256K` = **`7.5 GiB`**, `64 tok = 20 KiB`), fitting **100% in `16 GiB` VRAM without NVMe**; however dense global attention scales `O(L)` to `1M` (needing `IMMA.16832` + speculative drafting to amortize KV passes).
     - **SWA(`2K`) + moderate dense global (`13` global, `D = 128, rep = 16`):** SWA layers stay constant (`78 MiB` FP16), `16 × 256K` `K5V4` = `16.25 GiB`, still `O(L)` decode latency at `1M`.
     - **Linear-attn + sparse block-indexed global (`10` sparse, `D = 256, rep = 8`):** larger KV footprint (`25.0 GiB` for `16 × 256K` `K5V4`, `32 tok = 20 KiB`) requiring tiered VRAM LRU + Host/NVMe offload, **but attention latency stays `O(1)` (`~4.3 ms` at `top-2,048`) all the way to `1M` concurrent context**.
2. **Multi-Plane PCIe Fragmentation vs. GPU `page-first` Packing:**
   - Offloading `6` separate quantized KV planes (`K_hi4`, `K_lo1`, `K_sc`, `V_hi4`, `V_lo1`, `V_sc`) per 4-token block (`480 B` slices) collapses PCIe Gen4 ×8 to **`0.31 GB/s`** (`2.3%` of `13.45 GB/s` peak). Packing all planes into a single contiguous `page-first` staging slot on GPU before pinned DMA yields **`23.92×`** speedup (`0.31 -> 7.45 GB/s` at `4 tok`; `11.14–12.34 GB/s` at `16–64 tok`), with crossover where scattered DMA catches up around `64–180 KiB/slice`.
3. **DRAM-less Consumer NVMe Post-`fsync` Flush & 3-Tier `L-3` Prefetch:**
   - Consumer DRAM-less NVMe drives exhibit severe background SLC-flush tails immediately after `fsync`: `O_DIRECT` random `4 KiB` latency spikes to **`p99 = 12.8 ms`** (`p99/p50 = 112×`, `4–82 MB/s` vs `632–1,347 MB/s` steady-state).
   - High-entropy rotated/quantized KV (`FWHT + 4/5-bit`) does not compress under `btrfs compress=zstd:3`, so `O_DIRECT` preserves `mincore = 0.0%` (unlike compressible BF16/FP16), but still suffers raw SSD latency and queue-depth bottlenecks.
   - A 3-tier **`VRAM LRU -> OS Buffered Page Cache (RAM) -> NVMe`** hierarchy with **`L-3` lookahead prefetch** into a pinned ring (`cudaMallocHost` + dedicated `io_stream` + `k_scatter_pages` + `cudaStreamWaitEvent`) hides GPU compute behind I/O and serves warm hits at `1 µs` `p50` (`4,007 MB/s`).
   - Size prefetch depth by the **prefetch headroom ratio**:
     $$\text{prefetch\_headroom} = \frac{T_{\text{compute}}(L-k \dots L-1)}{T_{\text{io\_miss}}(\text{layer } L)}$$
     When `< 1.0`, the pipeline is I/O-bound: reduce miss rate (adaptive cache bonus), enlarge page size (`4 -> 16/20 KiB`), or add host RAM page-cache tier.

## Actionable Rule
1. **Design quantized KV page sizes to hit `page_pad_waste_pct <= 2%` against `4,096 B`:** verify `tokens_per_page * bytes_per_tok % 4096 == 0` at compile time (`static_assert`) whenever KV pages cross PCIe or NVMe boundaries.
2. **Never offload multi-plane quantized KV as separate per-plane transfers:** pack all planes (`hi`, `lo`, `scale`) into one contiguous slot before DMA (`page-first` staging for slices `<= 32 KiB`).
3. **Default to 3-tier `VRAM LRU -> Buffered Page Cache -> NVMe` on consumer Linux NVMe (without custom raw block-device kernel modules):** overlap `L-k` (`k = 2..3`) `pread` + pinned H2D + GPU slot scatter on a dedicated non-blocking `io_stream`, and gate storage benchmarks with `mincore()`, `/proc/self/io` `read_bytes`, and `nvme_tail_ratio = p99_us / p50_us` (`> 10×` flags post-`fsync` DRAM-less controller flush).

## Verification & Falsifier
- **Live Silicon & Local NVMe Evidence (RTX 4060 Ti `sm_89 @ 2535 MHz`, PCIe Gen4 ×8 `13.45 GB/s`, DRAM-less Gen4 ×4 NVMe on `btrfs compress=zstd:3` + `chattr +C` NOCOW, `0 B` stack, 4/4 `compute-sanitizer` PASS):**
  - **PCIe `layer-first` vs `page-first` (`32` pages, `10` layers):** `6`-plane `480 B` slices `2.959 ms` (`0.31 GB/s`) -> GPU-packed `0.124 ms` (`7.45 GB/s`, **`23.92×`**); `1`-slot `2,816 B` `0.494 -> 0.106 ms` (`4.67×`); crossover at `180 KiB/slice` (`0.94×`).
  - **NVMe steady-state vs post-`fsync` (`nocow O_DIRECT QD=32`):** post-`fsync` `4 KiB` `p50/p99 = 199 / 12,926 µs` (`77 MB/s`); settled `4 KiB` `p50/p99 = 186 / 373 µs` (`161,821 IOPS`, `632 MB/s`); `16 KiB` `1,157 MB/s`; `64 KiB` `1,347 MB/s`.
  - **Skewed `20,000 × 4 KiB` (`QD=16`):** at `96.8%` hit, Buffered **`19.5 ms` (`4,007 MB/s`, `p50 = 1 µs`)** vs `O_DIRECT` `186.9 ms` (`418 MB/s`, **`9.58×`**); at `80.0%` hit, Buffered **`4.24×`** faster.
  - **End-to-end 10-layer `256K` `K5V4` `20 KiB` pipeline (`bs = 28`, `miss = 3.6%`):** `L-3` prefetch cut cold `O_DIRECT` TPOT **`19.51 -> 16.68 ms` (`+17.0%`)** by hiding `10.8 ms` GPU compute behind `15.84 ms` NVMe; `WARM_BUFF` at `bs = 48` (`75 GiB` KV, `750 MiB` VRAM LRU) hit **`13.46 ms` TPOT (`3,566 tok/s`, `pread = 1.12 ms/step`)**.
  - **NSYS overlap proof (`bs = 28`, `4` steps):** sum of kernel times **`63.43 ms` > `62.919 ms`** wall window (`Pageable = 0`, `180` pinned H2D overlapped on `io_stream`).
- **Falsifier:** Inspect `nsys` `dma_overlap_pct` and `kernel_concurrency_ratio` plus `mincore()` before/after every run. If `nvme_tail_ratio > 10×`, wait for controller flush to settle or move hot KV pages into host RAM page cache. If host RAM pressure drops `WARM_BUFF` `mincore()` below `80%`, pin an explicit `cgroup v2 MemoryMax` working-set budget.

## Pitfalls
- Benchmarking `O_DIRECT` immediately after creating and `fsync`-ing a `512 MiB` file on a DRAM-less NVMe measures background SLC writeback contention (`77–120 MB/s`, `12.8 ms` `p99`), not steady-state read throughput (`632–1,347 MB/s`).
- Measuring `WARM_BUFF` right after a heavy `COLD_ODIR` sweep under low free host RAM can silently evict the page cache (`mincore` dropping from `100%` to `11.7%`); always log `mincore_before -> mincore_after` and `/proc/self/io` `read_bytes`.
