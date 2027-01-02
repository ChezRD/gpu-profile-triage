---
id: 8warp-prefetch-and-cooperative-uint4-unpack
op: gemm.projection
technique: multi-warp-row-striding-prefetch-and-cooperative-uint4-unpack
bottleneck: memory-bandwidth
hardware: NVIDIA sm_80+ (Ampere / Ada / Hopper / Blackwell)
regime: DRAM-bound M=1 GEMV and sub-4-bit quantized prefill GEMM
verdict: WIN
effect: Replaces 1-warp/16-row GEMV with 8-warp row striding + next-block prefetch to sustain ~745 GB/s effective bandwidth; widens sub-4-bit prefill kTK from 32 to 64 for 256-thread cooperative uint4 SMEM dequantization (2.4-3.3x speedup).
model-scope: any
preconditions: Memory-latency-bound M=1 quantized GEMV experiencing long_scoreboard stalls, or sub-4-bit quantized prefill GEMM on sm_80+ with 256-thread CTAs where narrow kTK underutilizes threads during dequantization.
failure-modes: Insufficient SMEM capacity when doubling kTK from 32 to 64 (reducing active CTAs/SM); unaligned global loads preventing 128-bit uint4 vectorization; register pressure from excessive prefetch depth causing local memory spills.
---

## Hardware & Mathematical Mechanism
Two distinct utilization ceilings limit quantized linear projections:

1. **M=1 GEMV latency hiding (`long_scoreboard` stalls):**
   Assigning 1 warp to process 16 rows sequentially provides too few independent outstanding DRAM requests per SM to cover global memory round-trip latency (~400–600 cycles). Warps stall on `long_scoreboard` waiting for weight tiles, starving the DRAM controllers. Deploying 8 warps per CTA striding across output rows while software-prefetching the next quantized weight block multiplies memory-level parallelism (MLP), overlapping DRAM latency with dequantization and FMA accumulation to sustain `~745 GB/s` on high-bandwidth GPUs. *(Live 34-SM `sm_89` `288 GB/s` peak check on `128 MiB` cold weights: simple `1w16r` already reaches `266.4 GB/s` [`92.5%`] vs strided `8w` `__ldcs` `259.0 GB/s` [`0.97×`], so only switch when `long_scoreboard` + under-saturated DRAM BW confirm latency starvation.)*
2. **Sub-4-bit prefill cooperative unpack (`kTK` width):**
   In a 256-thread CTA performing sub-4-bit weight dequantization into shared memory, a narrow K-tile (`kTK = 32`) produces too few packed `uint4` (128-bit) words to keep all 256 threads busy during the unpack phase, leaving lanes idle before the CTA barrier. Widening `kTK` from `32` to `64` doubles the packed tile footprint so all 256 threads participate cooperatively in 128-bit `uint4` loads and register-level bitfield unpacking into SMEM, amortizing barriers and delivering `2.4–3.3x` higher prefill throughput.

## Actionable Rule
1. For DRAM-bound `M=1` GEMV, configure 8 warps/CTA striding across rows and issue explicit next-block prefetch loads before the inner dot-product/dequant loop instead of mapping 1 warp per 16 rows.
2. For sub-4-bit quantized prefill kernels on `sm_80+` using 256-thread CTAs, widen `kTK` from `32` to `64` and map all 256 threads onto 128-bit `uint4` cooperative global-to-SMEM dequantization loads.
3. Verify shared-memory footprint and register count stay within the 2+ CTA/SM occupancy envelope after widening `kTK`.

## Verification & Falsifier
- **Hardware counters (`ncu`):** Confirm `smsp__warp_issue_stalled_long_scoreboard_per_warp_active` drops sharply and `dram__throughput.avg.pct_of_peak_sustained_elapsed` approaches peak sustained DRAM bandwidth on GEMV.
- **SASS & spill audit (`nvdisasm` / `cuobjdump`):** Confirm 128-bit `LDG.E.128` (`uint4`) loads are emitted with `0 B` local stack spill (`lmem`).
- **Prefill microbenchmark:** Measure isolated sub-4-bit GEMM TFLOPS at `kTK = 32` vs `kTK = 64` across prefill `M` shapes; expect `2.4–3.3x` speedup where unpack previously bottlenecked MMA issue.

## Pitfalls
- **SMEM occupancy cliff:** Doubling `kTK` doubles staged weight SMEM; if total SMEM crosses the per-SM occupancy threshold (e.g. >48–50 KB on `sm_89`), CTA residency halves and can erase the unpack gain.
- **Misaligned sub-4-bit strides:** Non-16-byte-aligned row strides break `uint4` loads into narrower transactions, increasing MIO/LSU pressure.
- **Over-prefetching registers:** Prefetching more than one block ahead in 8-warp GEMV inflates live register count and can trigger spills or halve warp occupancy.
