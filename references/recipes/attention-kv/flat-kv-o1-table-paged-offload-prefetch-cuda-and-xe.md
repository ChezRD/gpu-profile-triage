---
id: flat-kv-o1-table-paged-offload-prefetch-cuda-and-xe
op: kv-cache
technique: flat-kv-direct-o1-table-s3fifo-clock2b-2choice-eviction-and-lookahead-offload-crossover
bottleneck: io-bandwidth
hardware: NVIDIA CUDA (`sm_61..sm_120a`, e.g. PCIe Gen4 x8) & Intel Arc Xe1/Xe2 (`acm-g10`, `bmg-g21`, e.g. PCIe Gen3 x16, Level Zero / OpenCL / ESIMD)
regime: long-context sparse or hybrid attention (`64K..512K+`) with bounded VRAM cold-KV LRU/S3-FIFO/CLOCK pool backed by pinned host RAM / NVMe
verdict: WIN
effect: Dual-vendor silicon shootout on RTX 4060 Ti (`sm_89 @ 2535 MHz`, PCIe Gen4 x8, `0 B STACK`, `0 spills`) + Intel Arc A750 (`acm-g10 @ 2000 MHz`, `115 W` cap, PCIe Gen3 x16, `0` spills, `DMESG_DELTA=0`, exact `32/32` parity on both) + 5-workload hit-rate suite (`256K..512K` ctx): (1) replacing serial `O(n_miss*C)` LRU (`33.5 ms` CUDA / `42.7 ms` Xe1 at `C=4096, m=128`) with parallel `O(1)*` dense-table kernels cuts latency `1,801x` (CUDA `18.58 us`) / `2,502x` (Xe1 `17.06 us` with subgroup-scan `HistRadix`, `27.5x` faster than `tid==0` scan `469.9 us`), **`5,789x-6,653x`** on CUDA for **`GPU S3-FIFO` (`5.78 us`, `+5.98..+6.97 pp` hit-rate over Exact LRU)**, **`2-bit Aging CLOCK` (`5.59 us` CUDA / `12.69 us` Xe1, `+1.6..+2.7 pp` over Exact LRU, `32 slots/ctz`, `0 CAS`)**, and **`2-Choice-4Way` (`5.07 us` CUDA / `5.20 us` Xe1 = `8,210x`, strict `O(1)`, `0` conflict drops vs `58` on `4-Way` ANTI)** — while revealing a critical Xe1 divergence where single-lane `tid==0` `S3-FIFO` promotion slows `5.94x` (`75.40 us` at `m=128`) vs bitset `CLOCK-2b` (`12.69 us`); (2) on `20 KiB` `page-first` fetch, unoverlapped zero-copy gather beats per-page DMA on both vendors (`12.1 vs 6.1 GB/s` CUDA Gen4 x8 `2.00x`; `10.8 vs 6.2 GB/s` Xe1 Gen3 x16 `1.75x`, `2.50x` vs 6-plane `4.3 GB/s`), and under `40L` `L-2` lookahead (`~340-351 us/L`) Dual-CE `L2_OvDMA` flips to win at `m>=64` on CUDA (`14.44-15.98 ms`, `97.2%` hidden, `2.03x`), while on single-CCS Xe1 `L2_OvEU_ZC` cannot overlap (`+0.54 ms` slower than sequential) whereas **Closed-Replay `BCS0`** hides `81.4-91.3%` during SIMT windows at `m=16..64` (`13.76-14.57 ms`, `1.29x` vs `Seq_EU_ZC`) before crossing back to `Seq_EU_ZC` (`23.41 vs 26.75 ms`) once `BCS0` (`6.2 GB/s`) exceeds layer compute at `m=128`; (3) per-page device allocs collapse `4.22-4.89x` on Xe1 DG2 (`0.99x` on CUDA) — always allocate one `2 MiB` VRAM slab.
model-scope: any sparse-attention, block-indexed, or hybrid long-context LLM engine offloading cold KV blocks to host RAM or NVMe on CUDA or Intel Xe
preconditions: full KV cache exceeds VRAM budget (`64K..512K+` context), hot working set per step (`|sel_cold| <= C`) fits a fixed VRAM cold pool, and attention kernels consume mapped physical slot/row indices
failure-modes: serial single-thread LRU scans stall `8.4-42.7 ms` at `C=1024..4096`; leaving `tid==0` scalar scans in Xe1 SIMD16 lanes inflates `HistRadix` `27.5x` (`469.9 -> 17.06 us`) and `S3-FIFO` `5.94x` vs `CLOCK-2b` (`75.4 vs 12.7 us` at `m=128`); naive `4-Way` set-associative caches suffer `-3.1 pp` hit-rate loss AND `58` conflict drops under `M=8` speculative verify; `6-plane` scattered DMA collapses to `1.3 GB/s` (CUDA Gen4 x8) / `4.3 GB/s` (Xe1 Gen3 x16); on single-CCS Xe1, `L2_OvEU_ZC` serializes on `CCS0` (`+0.54 ms` worse than sequential) and immediate `BCS0` loses `+3.0-3.3 ms` to host enqueue tax; separate per-page `zeMemAllocDevice` shatters DG2 `PPGTT` (`4.22-4.89x` collapse); static per-device pinned flags clobber `72.9-100%` of concurrent contexts; on Intel Xe1 (`xe` KMD 7.0), `zexDriverImportExternalPointer` silently reads `0x00000000` from EU kernels, `flags=2u` stickily poisons CCS0 `11-32x`, and `BCS0 || XMX` chokes `4-7x`
---

## Hardware & Mathematical Mechanism

### 1. Flat KV Memory Geometry & `O(1)*` Dense Tables

Carve one `2 MiB`-aligned contiguous VRAM slab per layer into three static regions `[0 .. S + R + C*g)`:
1. **Sink `[0 .. S)`:** `c < S -> phys = c` (`O(1)`, `0` table reads).
2. **Local Ring `[S .. S + R)`:** power-of-2 ring `r = c & (R - 1)`; `if (ring_cell[r] == c) phys = S + r` (`O(1)` tag check).
3. **Cold Pool `[S + R .. S + R + C*g)`:** `C` slots of `g` (or `B`) tokens managed by dense arrays (never hash chains or linked lists):
   - **`loc[G]` (`int32`):** direct `gid -> slot | -1` (`O(1)` collision-free read: `phys = S + R + loc[gid] * g + (c & (g - 1))`).
   - **`owner[C]` (`int32`):** reverse `slot -> gid | -1` (`O(1)` victim invalidation `loc[owner[v]] = -1`).
   - **Recency/frequency metadata:** either `stamp[C]` (`uint32` monotonic tick), `ref_lo/ref_hi[C/32]` (`2-bit` aging bitset), or `S3-FIFO` (`12.5%` Small ring + `87.5%` Main ring + `freq[C]`).
   - **Host backing `page_tbl[H, B_max]`:** packs all quantized planes (`k_hi4, v_hi4, k_lo1, v_lo1, k_sc, v_sc`) of one `(kv_head, block B)` into a single `4 KiB`-aligned `page-first` page (`20 KiB` for `K5V4, B=64, D=256`, `0 B` pad) supporting lazy alloc and CoW prefix sharing (`ref_count`).

### 2. Dual-Vendor Silicon Shootout — 9 Eviction & `O(1)*` Table Algorithms (CUDA + Xe1 Latency & 5-Workload Hit-Rate)

Measured on **two separate systems with different motherboard/PCIe generations**:
- **CUDA (`sm_89`):** RTX 4060 Ti 16 GB (`@ 2535 MHz`, PCIe **Gen 4 x8**, `0 B STACK`, `0 spills`, `A0 == A1` exact `32/32` parity).
- **Intel Xe1 (`acm-g10`):** Arc A750 8 GB (`@ 2000 MHz`, `115 W` cap, PCIe **Gen 3 x16**, `0` spills, `DMESG_DELTA=0`, `A0 == A1` exact `32/32` parity, `0` bijection errors).
- **Hit-Rate Suite:** 5-workload LLM trace suite (`G=8192`, `C=512`, `topk=64`, `400` decode steps).

| Algorithm (`1 CTA/WG = 256t`, `C=4096`) | CUDA `m=32` | CUDA `m=128` | Xe1 `m=8` | Xe1 `m=32` | Xe1 `m=128` | Zipf Hit | Scan Pollute | Spec `M=8` (Drops) | Cross-Vendor Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`A5_S3FIFO` (12.5% Small + 87.5% Main)** | `6.33 us` | **`5.78 us`** | `10.09 us` | `24.75 us` | `75.40 us` | **`65.93%`** | **`50.80%`** | **`64.69%` (`0`)** | **#1 CUDA WIN / Xe1 `m<=16`** |
| **`A2b_CLOCK_2BIT` (2-bit aging bitset)** | `5.27 us` | **`5.59 us`** | **`5.41 us`** | **`6.86 us`** | **`12.69 us`** | **`62.41%`** | **`46.01%`** | **`60.68%` (`0`)** | **#1 Xe1 & PORTABLE WIN** |
| **`A2_CLOCK_1BIT` (1-bit ref bitset)** | `4.85 us` | **`5.03 us`** | `5.30 us` | `6.76 us` | `11.96 us` | `61.36%` | `45.12%` | `59.53%` (`0`) | **WIN** |
| **`A3c_2Choice_4Way` (strict `O(1)` 2-set)** | `4.77 us` | **`5.07 us`** | **`4.42 us`** | **`4.58 us`** | **`5.20 us`** | `59.71%` | `43.43%` | `57.64%` (`0`) | **#1 LATENCY (`C>=16K`, `8,210x` Xe1)** |
| **`A1_HistRadix_Par` (Exact LRU, sg16 scan)** | `18.52 us` | **`18.58 us`** | `16.22 us` | `16.33 us` | **`17.06 us`** | `59.95%` | `43.83%` | `57.99%` (`0`) | **WIN (Exact Det.; `27.5x` vs `tid0` Xe1)** |
| `A3b_8Way_SetAssoc` (strict `O(1)`) | `4.87 us` | `5.18 us` | `4.37 us` | `4.89 us` | `5.62 us` | `58.59%` | `42.95%` | `56.98%` (`0`) | CONDITIONAL |
| `A4_Sampled4_Random` (`CAS` spikes) | `4.69 us` | `5.11 us` | `4.58 us` | `5.51 us` | `7.38 us` | `59.07%` | `43.06%` | `56.89%` (`0`) | CONDITIONAL |
| **`A3a_4Way_SetAssoc`** | `4.37 us` | `5.06 us` | `4.37 us` | `4.78 us` | `4.99 us` | `56.89%` | `42.12%` | **`55.02%` (`58`!)** | **ANTI (Drops!)** |
| **`A0_Serial_LRU` (`tid==0` baseline)** | `8,484.7 us` | **`33,463.4 us`** | `2,817.6 us` | `10,792.7 us` | **`42,692.2 us`** | `59.95%` | `43.83%` | `57.99%` (`0`) | **ANTI (`6,653-8,210x`!)** |

- **Why `S3-FIFO` wins on CUDA (`5.78 us`) while `CLOCK-2b` (`12.69 us`) & `2-Choice-4Way` (`5.20 us`) win on Xe1 at high `miss`:** Exact LRU inserts every one-hit-wonder cold miss with the freshest timestamp `ns`, evicting frequently reused hot blocks; `S3-FIFO` (`+5.98..+6.97 pp`) and `CLOCK-2b` (`+1.6..+2.7 pp`) shield the hot working set from scan noise and `M=8` speculative verify bursts. On **Intel Xe1 (`acm-g10`)**, single-lane `tid==0` serial walks execute at `1/16` SIMD16 efficiency:
  - Leaving a `tid==0` equal-key scan in `A1_HistRadix` costs **`469.87 us`** on Xe1; replacing it with parallel `sub_group_scan_exclusive_add` (`A1_HistRadix_Par`) drops it **`27.5x` to `17.06 us`** (`9.57 us` at `C=1024`, `12.17 us` at `C=2048` — faster than CUDA `18.58 us`!).
  - `A5_S3FIFO`'s Small->Main promotion loop walks 1 slot at a time on `tid==0`, costing `80.91 us` (global ring) / `75.40 us` (packed `uint32` SLM ring) at `m=128`, whereas **`A2b_CLOCK_2BIT`** processes **32 slots per `ctz(avail)`** inside `1.5 KiB` SLM (`5.41 / 6.86 / 12.69 us` at `m=8/32/128`, **`5.94x` faster than `S3-FIFO` on Xe1** with `0` `atomic_icas`).
  - **`A3c_2Choice_4Way`** runs all `miss` threads in parallel (`0` serial `tid==0` loop), winning raw latency on **both** vendors (`5.07 us` CUDA / `5.20 us` Xe1 with shift-xor hash vs `5.41 us` with `32x32` mul `mach`) while eliminating `100%` of `4-Way` conflict drops (`0` vs `58` drops on `Spec_Verify_M8`).

### 3. Transport & 40-Layer `L-2` Lookahead Crossover (Different PCIe Bus Generations!)

**A. NVIDIA RTX 4060 Ti (`sm_89 @ 2535 MHz`, PCIe Gen 4 x8, `20 KiB` `K5V4` `page-first`, `40L` compute = `14.05 ms` / `351.2 us/L`):**

| Misses / Layer (`MiB/L`) | `T0_6plDMA` (`ANTI`) | `T2_ZC_20K` (1-str) | `T3_DMA_20K` (1-str) | `40L Seq_DMA` | `40L Seq_ZC` | `40L L2_OvDMA` (Dual-CE) | `40L L2_OvZC` (SM 2nd str) | Best Winner (Gen4 x8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`4`** (`0.08 MiB`) | `50.2 us` (`1.6`) | **`9.5 us` (`8.1 GB/s`)** | `11.8 us` (`6.5 GB/s`) | — | — | — | — | **Zero-Copy `ld.global.cs`** |
| **`16`** (`0.31 MiB`) | `320.4 us` (`1.0`) | **`28.6 us` (`10.7 GB/s`)** | `48.5 us` (`6.3 GB/s`) | `16.63 ms` | `15.50 ms` | `14.59 ms` | **`14.12 ms` (`+0.07 ms`)** | **`L2_OvZC` (`99.5%` hidden)** |
| **`64`** (`1.25 MiB`) | `1,003.7 us` (`1.3`) | **`123.4 us` (`9.9 GB/s`)** | `183.2 us` (`6.7 GB/s`) | `23.58 ms` | `18.74 ms` | **`14.44 ms` (`+0.40 ms`)** | `15.41 ms` (`+1.36 ms`) | **`L2_OvDMA` (`97.2%` hidden, `1.63x`)** |
| **`128`** (`2.50 MiB`) | `1,902.9 us` (`1.3`) | **`201.5 us` (`12.1 GB/s`)** | `403.4 us` (`6.1 GB/s`) | `32.44 ms` | `23.28 ms` | **`15.98 ms` (`+1.94 ms`)** | `18.84 ms` (`+4.79 ms`) | **`L2_OvDMA` (`2.03x` vs Seq_DMA)** |

**B. Intel Arc A750 (`acm-g10 @ 2000 MHz`, `115 W` cap, PCIe Gen 3 x16, `flags=0u`, `2 MiB` slab, `40L` SIMT compute = `13.62 ms` / `340.4 us/L`, NO XMX):**

| Misses / Layer (`MiB/L`) | `T0_6plBCS` (`ANTI`) | `T2_EU_ZC_0u` (`CCS0`) | `T3_BCS_20K` (`BCS0`) | `40L Seq_EU_ZC` | `40L L2_OvEU_ZC` (`CCS\|\|CCS`) | `40L L2_OvBCS_Imm` | `40L L2_OvBCS_ClosedReplay` | Best Winner (Gen3 x16, SIMT) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`4`** (`0.08 MiB`) | `20.5 us` (`4.0`) | **`10.6 us` (`7.7 GB/s`)** | `11.0 us` (`7.5 GB/s`) | — | — | — | — | **EU Zero-Copy (`flags=0u`)** |
| **`16`** (`0.31 MiB`) | `73.9 us` (`4.4`) | **`33.1 us` (`9.9 GB/s`)** | `47.0 us` (`7.0 GB/s`) | `15.23 ms` | `15.80 ms` (`+0.57`) | `17.06 ms` | **`13.76 ms` (`+0.14 ms`)** | **`L2_OvBCS_Closed` (`91.3%` hidden)** |
| **`64`** (`1.25 MiB`) | `338.6 us` (`3.9`) | **`123.0 us` (`10.7 GB/s`)** | `202.4 us` (`6.5 GB/s`) | `18.74 ms` | `19.30 ms` (`+0.56`) | `17.60 ms` | **`14.57 ms` (`+0.95 ms`)** | **`L2_OvBCS_Closed` (`81.4%` hidden, `1.29x`)** |
| **`128`** (`2.50 MiB`) | `604.9 us` (`4.3`) | **`241.9 us` (`10.8 GB/s`)** | `422.3 us` (`6.2 GB/s`) | **`23.41 ms`** | `23.95 ms` | `23.67 ms` | `26.75 ms` | **`Seq_EU_ZC` (`BCS0 > compute`)** |

- **Two Distinct Transport Crossover Laws:**
  1. **CUDA (Gen 4 x8, Dual-CE + Multi-Stream SM):** Unoverlapped `ld.global.cs.v4` zero-copy beats per-page `cudaMemcpyAsync` **`2.00x`** (`12.1` vs `6.1 GB/s`). Under `L-2` lookahead, `L2_OvZC` wins at `m <= 16` (`99.5%` hidden), then **flips to Dual-CE `L2_OvDMA` at `m >= 32..64`** (`97.2%` hidden, `1.63-2.03x`) by sparing SMs.
  2. **Intel Xe1 (Gen 3 x16, Single-CCS + Single-BCS0):** Unoverlapped `EU_ZC(0u)` beats per-page `BCS0` **`1.75x`** (`10.8` vs `6.2 GB/s`) and 6-plane `BCS0` **`2.50x`** (`4.3 GB/s`). Under `L-2` lookahead, **`L2_OvEU_ZC` CANNOT overlap on single-CCS DG2** (`QueueGroup 0: numQueues=1` serializes both immediate lists, adding `+0.54-0.57 ms`), and immediate `BCS0` loses `+3.0-3.3 ms` to host enqueue tax — **only pre-recorded Closed-Replay `BCS0`** overlaps cleanly with SIMT compute (`91.3%` hidden at `m=16`, `81.4%` at `m=64`, `1.29x` faster than `Seq_EU_ZC`), flipping back to `Seq_EU_ZC` once `BCS0` time (`422 us` at `m=128`) exceeds layer compute (`340 us`) — and **strictly forbidden during XMX (`dpas`) windows** (`BCS0 || XMX` chokes `4-7x`).

### 4. Cross-Vendor Implementation Matrix: CUDA (`sm_61..sm_120a`) vs Intel Xe (`acm-g10` / `bmg-g21`)

| Dimension | NVIDIA CUDA (`sm_61..sm_120a`, Gen 4 x8 testbed) | Intel Arc Xe1 (`acm-g10`, Gen 3 x16 testbed) & Xe2 (`bmg-g21`) |
|---|---|---|
| **VRAM Pool Allocation** | Single `2 MiB` `cudaMalloc` slab (`157.6 us / 247.9 GB/s` on `40 MiB`; per-page `cudaMalloc` is `0.99x` due to internal sub-alloc, `+3.5 ms` alloc tax) | Single `2 MiB`-aligned `zeMemAllocDevice` slab (**`0.99-1.02x`**, `306-314 GB/s` across `8,192` random pages; per-page alloc **collapses `4.22-4.89x`**!) |
| **Update Kernel Eviction & SLM** | `<= 43.1 KiB` static SMEM (`sm_61`), `0 LDS.8/STS.8`; **`S3-FIFO` (`5.78 us`, `+6..7 pp`)** & **`CLOCK-2b` (`5.59 us`, `4.6 KiB`)** top winners | `uint32` SLM only (`uchar`/`ushort` = `4.7x` cliff), zero `tid==0` loops over `C` (`sg16` scan cuts `HistRadix` `27.5x` `469.9 -> 17.06 us`); **`CLOCK-2b` (`5.4-12.7 us`, `1.5 KiB` SLM, `0 CAS`)** & **`2-Choice-4Way` (`4.4-5.2 us`, shift hash)** beat `S3-FIFO` (`75.4 us` at `m=128`) **`5.94-14.5x`** |
| **Zero-Copy Mapped Fetch** | `cudaHostAlloc(Mapped)` + `ld.global.cs.v4/v8` (`12.1 GB/s`, `2.00x` vs unoverlapped DMA, `0` sync in CUDA Graph) | `zeMemAllocHost(0u)` ONLY (`10.8 GB/s`, `1.75x` vs `BCS0`); **BAN `flags=2u`** (`11-32x` sticky CCS0 poison); **BAN `zexImport` from EU** (reads `0x00000000`!) |
| **Overlapped `L-2` Prefetch** | Dual-CE `L2_OvDMA` for `m >= 32..64` (`1.63-2.03x`), `L2_OvZC` for `m <= 16` (`99.5%` hidden) | **Non-XMX/SIMT windows (`m=16..64`):** Closed-Replay `BCS0` (`81-91%` hidden, `1.29x` vs `Seq_EU_ZC`); **XMX windows or `m>=128`:** `EU_ZC(0u)` / `CPU3T` (NEVER `BCS0 || XMX` `4-7x` choke; never `L2_OvEU_ZC` on 1-CCS) |
| **Host-GPU Control Sync** | Per-context slot or RAII free-list lease (NEVER static per-GPU flag -> `72.9-100%` clobber); single-sync batch-planned prefill (`v1.3`) | `ev_both` (`0u` + L0 events) or `zexCommandListAppendWaitOnMemory(HOST_SCOPE)`; per-queue slots (NEVER static USM -> `99%` clobber) |

## Actionable Rule

1. **Choose the `O(1)*` eviction algorithm by vendor and miss regime:** on **CUDA**, default to **`GPU S3-FIFO`** (`5.78 us`, `+6..7 pp` hit-rate) or **`2-Bit Aging CLOCK`** (`5.59 us`, `+1.6..+2.7 pp`); on **Intel Xe1 (`acm-g10`)**, default to **`2-Bit Aging CLOCK`** (`5.41–12.69 us`, `1.5 KiB` SLM, `0 CAS`, `5.94x` faster than serial-promotion `S3-FIFO` at `m=128`) or **`2-Choice-4Way`** with shift-xor hash (`4.42–5.20 us`, strict `O(1)`, `0` drops) when `C >= 16K` (use `S3-FIFO` on Xe1 only when decode `m <= 16`); use **`HistRadix_Par`** (`17.06 us` Xe1 / `18.58 us` CUDA, strictly parallel `sub_group_scan` — never a `tid==0` scan!) only when bit-exact deterministic `(stamp, owner)` LRU is required; **never** deploy serial LRU (`33.5–42.7 ms`) or `4-Way` set-associative (`58` drops).
2. **Pack multi-plane quantized KV into `4 KiB`-aligned `page-first` pages (`20 KiB` for `K5V4`, `0 B` pad) backed by a single `2 MiB`-aligned VRAM slab** (`0` per-page allocations, mandatory on Intel DG2).
3. **Route fetch transport by vendor, PCIe regime, and engine type:** on **CUDA**, use `ld.global.cs.v4` zero-copy when unoverlapped or `m <= 16` (`12.1 GB/s`), and switch to **`L-2` Lookahead Dual-CE `cudaMemcpyAsync`** at `m >= 32..64` (`97.2%` hidden, `2.03x`); on **Intel Xe1**, use **Closed-Replay `BCS0`** only during non-XMX SIMT windows when `BCS0_time <= compute_time` (`m=16..64`, `81-91%` hidden), and use **`zeMemAllocHost(0u)` `EU_ZC`** (`10.8 GB/s`) / `CPU3T` during XMX windows or heavy misses (`m >= 128`).

## Verification & Falsifier

- **End-to-End & Dual-Vendor Silicon Proof:**
  - **PR #2 E2E on RTX 4060 Ti (`131K` ctx, `q8_0/q4_0`, 7 `nsys` runs + 2 paired 31.7K E2E):** parallel stamp-LRU cut `flat_*` `6.12x` (`112 MiB`) and `15.74x` (`224 MiB`), lifting T1 decode `+9.0%` / `+56.7%` (`3/3` needles); on RTX 2060, `512K` update dropped `1.11 -> 0.50 ms/L` and zero-`I2F` magic-bias `q4_0` dequant (`CVT_FP_INT: 64 -> 0`, `0` diffs across `33.5M` pairs) cut `128K` attention `0.34 -> 0.13 ms/L`.
  - **Live CUDA Silicon (`sm_89 @ 2535 MHz`, PCIe Gen 4 x8, `0 B STACK`):** verified exact `A0 == A1` (`32/32` victims), `S3-FIFO` (`5.78 us`), `CLOCK-2b` (`5.59 us`), `2-Choice-4Way` (`5.07 us`), and `40L` `L-2` crossover (`L2_OvZC 14.12 ms` at `m=16` vs `L2_OvDMA 14.44-15.98 ms` at `m=64..128`).
  - **Live Intel Xe1 Silicon (`acm-g10 @ 2000 MHz`, `115 W` cap, PCIe Gen 3 x16, `0` spills, `DMESG_DELTA=0`):** verified exact `A0 == A1` (`32/32` victims) and `bad_bijection=0` (`A2`/`A2b`/`A5`), `A1_HistRadix_Par` `27.5x` speedup (`469.9 -> 17.06 us`), `A2b_CLOCK_2BIT` (`5.41–12.69 us`, `5.94x` faster than `A5_S3FIFO_SLM` `75.40 us` at `m=128`), `A3c_2Choice_4Way` (`5.20 us`, `8,210x` vs `A0`), `T2_EU_ZC_0u` (`10.8 GB/s`, `1.75x` vs `BCS0`), and `40L` `L-2` `ClosedReplay BCS0` (`13.76–14.57 ms` at `m=16..64` vs `L2_OvEU_ZC` `15.80–19.30 ms`).
- **Falsifier:** Never equate PCIe numbers across different motherboard generations (Gen 4 x8 vs Gen 3 x16 differ in latency, link topology, and Root Complex DMA overhead). If your workload has `> 25%` cold misses every step (`fetch_ms > layer_compute_ms`), even `L-2` lookahead cannot hide PCIe: add primal-dual adaptive cache pricing (`pi`) or enlarge VRAM `C`. On discrete Arc DG2, enforce `power2_max=105-115 W` / `max_freq <= 2000 MHz` during heavy XMX+offload stress to avoid `0x8086:0x4fa0 PCI_COMMAND=0000` VRM resets.

## Pitfalls

- Leaving a `tid==0` scalar loop over `C` (or serial per-slot Small->Main promotion in `S3-FIFO` at high `m`) on Intel Xe1 SIMD16 lanes causes `5.94-27.5x` latency blowups (`469.9 us` on naive `HistRadix`, `75.4 us` on `S3-FIFO` at `m=128`); always use `sub_group_scan_exclusive_add` or `32-slot/ctz` bitset `CLOCK-2b`.
- Launching `L2_OvEU_ZC` on a second immediate list on single-CCS Intel DG2 (`QueueGroup 0: numQueues=1`) does NOT overlap with full-GPU compute (`+0.54-0.57 ms` slower than sequential), and submitting per-page immediate `BCS0` copies adds `+3.0-3.3 ms` host enqueue overhead vs Closed-Replay `BCS0`.
- Deploying `4-Way` set-associative caches for `M > 1` speculative verify causes silent conflict drops (`58` drops at `M=8`) when `>= 5` unique blocks hash to one set.
- Storing a single `static` per-device pinned overflow/status flag creates a silent cross-context clobber (`72.9-100%` on CUDA, `99%` on Xe).

## Related Recipes

- [hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing](hierarchical-kv-offload-layer-first-vs-page-first-pcie-dma-coalescing.md)
- [sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split](sparse-kv-adaptive-cache-price-bonus-and-directory-payload-split.md)
- [kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch](kv-page-4kib-alignment-and-tiered-dramless-nvme-l3-prefetch.md)
- [xe1-paged-kv-2mib-slab-vs-perpage-cliff-and-dg2-block2d-hang](../intel-xe/xe1-paged-kv-2mib-slab-vs-perpage-cliff-and-dg2-block2d-hang.md)
- [static-short-lock-mapped-flag-and-graph-lease-clobber](../pipeline-autonomy/static-short-lock-mapped-flag-and-graph-lease-clobber.md)
