---
id: xe1-paged-kv-2mib-slab-vs-perpage-cliff-and-dg2-block2d-hang
op: attention.kv-cache
technique: xe1-paged-kv-perpage-alloc-ppgtt-tlb-cliff-vs-2mib-slab-and-dg2-esimd-lsc-load-2d-ccs-hang
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (`acm-g10`, `xe` KMD `7.0`, Level Zero NEO / IGC `26.44`, oneAPI ESIMD) & Battlemage Xe2 (`bmg-g21`) / Xe3 (`lnl-m`, `ptl-h`) AOT
regime: long-context Paged KV-Cache (`KV=64K..128K`, `page=16..128`, `H_kv=4, G=8, D=128`) and ESIMD `lsc_load_2d` cross-generation AOT compilation
verdict: ANTI
effect: Two critical Xe1 paged-memory and AOT ISA failure modes proven on Arc A750 (`2400 MHz`): (1) allocating KV pages with separate per-page `zeMemAllocDevice` calls + 64-bit pointer tables shatters GPU `PPGTT`/TLB and collapses `KV=64K` `K8 dpasw` bandwidth **`4.22-4.89x` (`0.471-0.545 ms`, `61.5-71.3 GB/s` vs `0.112 ms`, `300.6 GB/s`)** plus `4.8-33.7 ms` alloc tax, whereas a **`2 MiB`-aligned single slab + random `page_table` incurs `0.99-1.02x` (zero tax!) even at `KV=128K` (`8,192` random pages, `306-314 GB/s`)**; (2) `icpx -fsycl-targets=spir64_gen -Xs "-device acm-g10"` **silently compiles ESIMD `lsc_load_2d` into `load_block2d.ugm.d8.a64` with ZERO warnings/errors**, yet executing it on DG2 immediately **hangs CCS0 (`xe: Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1`)** — `load_block2d` is native only on Xe-HPC / Xe2 (`bmg-g21` `dpas.8x8 (16|M0)`) / Xe3 (`lnl-m`, `ptl-h`).
model-scope: any paged-KV serving engine or ESIMD kernel targeting Intel Arc Alchemist (DG2) alongside Battlemage (Xe2) / Xe3
preconditions: KV cache allocates per-page device buffers inside a loop, or SYCL ESIMD code invokes `lsc_load_2d` / `lsc_store_2d` while compiling for `acm-g10` / `acm-g11`
failure-modes: per-page `zeMemAllocDevice` collapses paged-KV bandwidth `4.22-4.89x` due to GPU `PPGTT`/TLB thrashing; compiling ESIMD `lsc_load_2d` for `acm-g10` succeeds silently at AOT time and causes a hard DG2 CCS engine reset at runtime; disassembling Xe2/Xe3 AOT ZEBins with hardcoded `ocloc disasm -device dg2` silently yields `0` `.asm` files (`kernels=0`) and masks ISA defects
---

## Hardware & Mathematical Mechanism

Direct silicon & AOT verification on `Intel Arc A750 (acm-g10, locked 2400 MHz, xe KMD 7.0, Level Zero NEO / IGC 26.44, oneAPI icpx + ocloc)`:

### 1. Paged KV-Cache `2 MiB` Slab (Zero Tax) vs Per-Page `zeMemAllocDevice` (`4.22-4.89x` Collapse)

Measured on `H_kv=4, G=8, D=128` `K8 dpasw` decode attention with fully random Fisher-Yates shuffled `page_table` (`DMESG_DELTA=0`):

| Context & Layout (`K8 dpasw`) | Page Size (`#Pages`) | Latency | Effective BW | vs Contiguous | Alloc Tax |
|---|---:|---:|---:|---:|---:|
| `KV=64K` (`32 MiB`) Contiguous Ref | — | `0.112 ms` | `300.6 GB/s` | `1.00x` | — |
| **`KV=64K` `2 MiB`-Aligned Single Slab + Random `page_table`** | `16..128` (`512..4,096`) | **`0.111-0.113 ms`** | **`296.1-301.1 GB/s`** | **`1.00-1.02x` (WIN)** | `~0 ms` |
| `KV=64K` Separate Per-Page `zeMemAllocDevice` (**ANTI**) | `128` (`512` allocs) | **`0.471 ms`** | **`71.3 GB/s`** | **`4.22x` SLOWER** | `+4.8 ms` |
| `KV=64K` Separate Per-Page `zeMemAllocDevice` (**ANTI**) | `64` (`1,024` allocs) | **`0.479 ms`** | **`70.1 GB/s`** | **`4.29x` SLOWER** | `+10.9 ms` |
| `KV=64K` Separate Per-Page `zeMemAllocDevice` (**ANTI**) | `32` (`2,048` allocs) | **`0.545 ms`** | **`61.5 GB/s`** | **`4.89x` SLOWER** | `+33.7 ms` |
| `KV=128K` (`64 MiB`) Contiguous Ref | — | `0.215 ms` | `311.8 GB/s` | `1.00x` | — |
| **`KV=128K` `2 MiB`-Aligned Single Slab + Random `page_table`** | `16..128` (`1,024..8,192`) | **`0.214-0.219 ms`** | **`305.9-313.7 GB/s`** | **`0.99-1.02x` (WIN)** | `~0 ms` |

- Inside a single `2 MiB`-aligned slab (`zeMemAllocDevice(..., alignment=2<<20)`), the GPU covers all `64 MiB` with `32` `2 MiB` huge `PPGTT` entries, so even `8,192` randomly scattered `page=16` hops stay 100% TLB-resident (`0.99-1.02x` zero tax).
- Separate per-page `zeMemAllocDevice` calls scatter small `4 KiB`/`64 KiB` virtual mappings across thousands of disjoint `PPGTT` entries, stalling every `send.ugm` on page-table walks (`4.22-4.89x` slowdown).

### 2. DG2 Silent AOT Miscompile & CCS0 Hardware Hang on ESIMD `lsc_load_2d` vs Native Xe2 (`bmg-g21`)

- **DG2 (`acm-g10`) Silent Hang (`ANTI`):** `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device acm-g10"` compiles `lsc_load_2d` without any compile-time diagnostic, emitting `load_block2d.ugm.d8.a64` / `load_block2d.ugm.d8v.a64` + `dpas.8x8 (8|M0)` into the `acm-g10` ZEBin ELF. Because Alchemist DG2 lacks hardware 2D block-load LSC units, launching the kernel immediately hangs CCS0 and triggers a kernel DRM engine reset (`xe: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=2, state=0x289`).
- **Battlemage Xe2 (`bmg-g21`) & Xe3 (`lnl-m`, `ptl-h`) Native ISA:** Disassembling with `ocloc disasm -device bmg-g21` verifies native Xe2 `load_block2d.ugm.d8.a64` + `load_block2d.ugm.d8v.a64` (`wr:1+0, rd:4` — half the GRFs due to 64 B Xe2 GRFs) paired with `dpas.8x8 (16|M0)` (`SIMD16`).
- **Disassembler Trap:** Running `ocloc disasm -device dg2` against a `bmg-g21` / `lnl-m` / `ptl-h` AOT ZEBin silently produces `0` `.asm` files; multi-generation audit tools must probe `("dg2", "bmg-g21", "lnl-m", "ptl-h")` until `.asm` files are extracted.

## Actionable Rule

1. Always back Paged KV-Cache pools with a single `2 MiB`-aligned `zeMemAllocDevice` slab indexed by an integer `page_table` (zero indirection tax up to `8,192` random pages); never allocate per-page `zeMemAllocDevice` buffers inside a loop (`AUDIT_XE_PAGED_KV_PER_PAGE_ALLOC`).
2. Never emit ESIMD `lsc_load_2d` / `lsc_store_2d` (`load_block2d.ugm` / `store_block2d.ugm`) in binaries targeting Alchemist DG2 (`AUDIT_XE_DG2_BLOCK2D_HANG` hard fail); use 1D `lsc_block_load` on Xe1 and gate `lsc_load_2d` strictly to Xe2/Xe3 (`bmg-g21`, `lnl-m`, `ptl-h`) builds audited with `--no-alchemist`.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <aot_exe_or_dir> --src-dir <src>`: fails closed (`passed=False`, `AUDIT_XE_DG2_BLOCK2D_HANG`) on any `load_block2d.ugm`/`store_block2d.ugm` when targeting DG2, flags `AUDIT_XE_PAGED_KV_PER_PAGE_ALLOC` on looped per-page `zeMemAllocDevice`, and auto-probes `dg2/bmg-g21/lnl-m/ptl-h` in `ocloc disasm`.
- **Falsifier:** When explicitly targeting Battlemage (`bmg-g21`) or Xe3 (`lnl-m`, `ptl-h`), pass `--no-alchemist` to `xe-audit`; `load_block2d.ugm` is native and fast on Xe2/Xe3.

## Pitfalls

- Relying on `icpx -Xs "-device acm-g10"` exit code `0` to verify hardware ISA legality misses `load_block2d` and causes hard GPU hangs in production.
- Testing Paged KV performance only with sequential `page_table[i] = i` or small `KV <= 4K` hides the `4.22-4.89x` `PPGTT`/TLB cliff of per-page allocations until `KV >= 32K`.

## Related Recipes

- [xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab](xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab.md)
- [xe1-8gib-vram-ttm-eviction-cliff-and-make-memory-resident](xe1-8gib-vram-ttm-eviction-cliff-and-make-memory-resident.md)
- [xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop](xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop.md)
