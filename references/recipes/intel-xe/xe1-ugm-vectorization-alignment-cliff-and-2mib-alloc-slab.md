---
id: xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab
op: gemm.projection
technique: xe1-lsc-ugm-uint4-vectorization-alignment-and-2mib-neo-slab-pool-cliff
bottleneck: memory-bandwidth
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 424 GB/s GDDR6, xe KMD 7.0 + Level Zero / IGC 26.44)
regime: global GDDR6 LSC load/store vector width (`uchar/ushort/uint/uint2/uint4`), unaligned `vload` scalarization, and hot-path device buffer allocation churn
verdict: WIN
effect: On DG2 `64 MiB` GDDR6, `load.ugm.d32x4` (`325.5 GB/s`) beats `load.ugm.d8u32` `6.10x` (`53.4 GB/s`), `d16u32` `3.07x` (`106.2 GB/s`), `d32` `1.50x` (`217.1 GB/s`), `+4 B`-misaligned `vload4` `1.23x` (`265.0 GB/s`), and `+1 B`-misaligned `vload16` `8.02x` (`40.6 GB/s`, scalarized to `10` `d32` ops); `store.ugm.d32x4` (`506.5 GB/s`) beats `store.ugm.d8u32` `11.29x` and `d16u32` `4.32x`; and hot-path `clCreateBuffer`/`zeMemAllocDevice` hits an exact `2,048 KiB -> 2,052 KiB` (`2 MiB`) NEO slab-pool cliff (`24.2-27.0 -> 293.0-354.3 us/call`, `10.9-13.1x` jump into `xe` KMD).
model-scope: any quantized weight/KV reader, activation writer, or scratch-allocating inference runtime on Intel Xe1
preconditions: kernel reads/writes quantized `int8`/`fp16`/`bf16` global tensors using scalar `uchar`/`ushort` or byte-misaligned `vload16`, or allocates `> 2 MiB` temporary device buffers inside forward layers
failure-modes: severe `6.1-11.3x` GDDR6 collapse from `load/store.ugm.d8u32` or `3.1-4.3x` from `d16u32`, `8.02x` scalarization storm from `+1 B`-misaligned `vload16`, and `10.9-13.1x` (`~330 us/call`) `xe` KMD page-table bind stalls when temporary allocations exceed `2 MiB`
---

## Hardware & Mathematical Mechanism

Measured on live Intel Arc A750 (`acm-g10` / DG2, `64 MiB` GDDR6, `28 x 256 x 8` threads, warmed, `DMESG_DELTA = 0`) and disassembled via `ocloc disasm` (IGC `26.44`):

| Global Access / Alloc Pattern | Measured Latency | Effective BW / Cost | Slowdown vs `uint4` (`16 B`) | Exact IGC `26.44` LSC ISA / Driver Path |
|---|---:|---:|---:|---|
| Read `uchar` (`1 B`) | `1.2572 ms` | `53.4 GB/s` | **`6.10x` slower** | `send.ugm ... // load.ugm.d8u32.a32.ca.ca` |
| Read `ushort` (`2 B`) | `0.6319 ms` | `106.2 GB/s` | **`3.07x` slower** | `send.ugm ... // load.ugm.d16u32.a32.ca.ca` |
| Read `uint` (`4 B`) | `0.3092 ms` | `217.1 GB/s` | `1.50x` slower | `send.ugm ... // load.ugm.d32.a32.ca.ca` |
| Read `uint2` (`8 B`) | `0.2144 ms` | `313.0 GB/s` | `1.04x` | `send.ugm ... // load.ugm.d32x2.a32.ca.ca` |
| **Read `uint4` (`16 B`, aligned)** | **`0.2061 ms`** | **`325.5 GB/s`** | **`1.00x` (optimal)** | `send.ugm ... // load.ugm.d32x4.a32.ca.ca` (`4` ugm ops) |
| Read `vload4` (`+4 B` misaligned) | `0.2532 ms` | `265.0 GB/s` | `1.23x` slower | `load.ugm.d32x4` splits 64 B cachelines (`-18.6%`) |
| Read `vload16` (`+1 B` misaligned) | `1.6535 ms` | **`40.6 GB/s`** | **`8.02x` slower** | Scalarizes into `10` `load.ugm.d32` + byte-shift ops |
| Write `uchar` / `ushort` vs **`uint4`** | `1.4958 / 0.5721` vs **`0.1325 ms`** | `44.9 / 117.3` vs **`506.5 GB/s`** | **`11.29x` / `4.32x`** | `store.ugm.d8u32` / `d16u32` vs `store.ugm.d32x4` |
| Hot `clCreateBuffer` `<= 2,048 KiB` | `24.2-27.0 us/call` | NEO internal slab pool | `1.0x` | Recycled in user-space NEO allocator (`64-2048 KiB`) |
| Hot `clCreateBuffer` **`>= 2,052 KiB`** | **`293.0-354.3 us/call`** | **`xe` KMD `GEM_CREATE`** | **`10.9-13.1x` cliff!** | Bypasses NEO `2 MiB` pool into KMD BO + page-table bind |

1. **Global LSC Vectorization & Alignment Invariant:** Every Xe1 LSC `send.ugm` transaction consumes a full DataPort slot regardless of payload width. Issuing `load/store.ugm.d8u32` (`1 B`) or `d16u32` (`2 B`) for `int8` weights, `fp16`/`bf16` activations, or `int8` KV caches burns `4-16x` more LSC messages and collapses GDDR6 throughput to `45-117 GB/s` (`3.07-11.29x` below `uint4`). Keeping `16 B` base alignment is equally mandatory: a `+4 B` offset loses `-18.6%` to cacheline splits, and a `+1 B` offset forces IGC to scalarize `vload16` into `10` separate `d32` loads (`40.6 GB/s`, `8.02x` slower).
2. **The Exact `2 MiB` (`2,048 -> 2,052 KiB`) NEO Allocator Slab-Pool Cliff:** User-space NEO caches device allocations up to exactly `2,048 KiB` (`24-27 us` create+fill+release). Crossing to `2,052 KiB` (`+4 KiB`) escapes the user-space pool directly into `xe` KMD `GEM_CREATE` + GPUVM page-table bind (`293-354 us/call`), turning 40 per-layer temporary buffers into `13+ ms` of pure host/KMD stall.

## Actionable Rule

1. Pack global reads/writes of `int8`/`uint8`/`fp16`/`bf16` tensors into `16 B`-aligned `uint4` (minimum `uint2` = `8 B`) transactions so IGC emits `load.ugm.d32x4` / `store.ugm.d32x4` with `0` `d8u32`/`d16u32` ops.
2. Pad every row stride and quantized block layout to a multiple of `16 B` (never use `40 B` AoS or byte-offset `vload16` slices that trigger `1.23-8.02x` alignment penalties).
3. Pre-allocate all `> 2 MiB` scratch/intermediate device buffers once in engine initialization (a reusable bump/ring arena); never call `clCreateBuffer` / `zeMemAllocDevice` inside layer loops.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <dir>` (flags `AUDIT_XE_SCALAR_UGM_BYTE_D16` on any `load/store.ugm.d8u32` or `d16u32` in LSC disassembly) and `gpu_diag.py xe-isa-verify --expect no_scalar_ugm_byte_d16`.
- Profile hot layer loops with `gpu_diag.py xe-trace` and confirm `0` `zeMemAllocDevice` / `clCreateBuffer` calls per layer.
- **Falsifier:** Small 1D metadata/tail-element cleanup writes (`< 1%` of total bytes) may legitimately emit a single `store.ugm.d8u32`; verify hot inner loops use `d32x4`/`d32x2`.

## Pitfalls

- Writing `vload16(0, byte_ptr + offset)` assuming hardware handles arbitrary byte offsets cleanly: on DG2, `+1 B` misalignment compiles to `10` scalar `d32` loads and collapses GDDR6 to `40.6 GB/s` (`8.02x` slower).
- Testing hot-path temporary buffer allocation with a `1 MiB` microbenchmark hides the `10.9-13.1x` `xe` KMD cliff that immediately fires once real layer activations exceed `2,048 KiB`.

## Related Recipes

- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock](xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock.md)
- [vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap](../cuda-microarch/vectorized-16b-stride-alignment-and-subwarp-shfl-mask-trap.md)
- [looped-kv-scalar-u16-load-and-kloop-i2fp-anti](../cuda-microarch/looped-kv-scalar-u16-load-and-kloop-i2fp-anti.md)
- [unneeded-zero-fill-and-allocator-churn-on-hot-path](../pipeline-autonomy/unneeded-zero-fill-and-allocator-churn-on-hot-path.md)
