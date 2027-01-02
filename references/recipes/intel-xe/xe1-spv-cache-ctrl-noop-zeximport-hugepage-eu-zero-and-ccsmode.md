---
id: xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode
op: e2e.runtime
technique: xe1-zex-import-hugepage-dma-only-shared-usm-memadvise-and-ccsmode-limits
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, Level Zero NEO 26.44, xe KMD 7.0)
regime: OpenCL SPIR-V cache controls, 1 GiB+ host external pointer import with 2 MiB hugepages, `zeMemAdvise` on Shared USM, and `ccs_mode=2/4` on DG2
verdict: ANTI
effect: Four DG2 `xe` KMD `7.0` / IGC `26.44` traps verified on silicon — (1) `SPV_INTEL_cache_controls` (`CacheControlLoadINTEL`) on OpenCL SPIR-V `OpInBoundsPtrAccessChain` is silently ignored (`load.ugm.d32x4.a64.ca.ca`, `372 GB/s`; true `5.22x` `L1S_L3UC` requires SYCL ESIMD), (2) `MADV_HUGEPAGE` speeds up `1 GiB` `zexDriverImportExternalPointer` **`90.8x`** (`163.5 -> 1.8 ms`) and boosts `BCS0` H2D `+10.1%` (`10.18 -> 11.21 GB/s`), **yet EU kernels reading `zexImport` pointers silently read `0x00000000` (`DMA-only`!)**, (3) `zeMemAdvise` + `Prefetch` on Shared USM returns `0x0` as a no-op (`176-201 GB/s`, half GDDR6), and (4) `ccs_mode=2/4` resets GT cleanly (`12 ms`) yet L0 `26.44` still exposes only `ord=0 numQueues=1`.
model-scope: any out-of-core MoE host-pool runtime, OpenCL L3-streaming kernel, or Shared-USM / multi-slice scheduler targeting Intel Arc DG2
preconditions: runtime uses `zexDriverImportExternalPointer` for host arenas, patches OpenCL SPIR-V with `SPV_INTEL_cache_controls`, calls `zeCommandListAppendMemAdvise`, or switches `ccs_mode=2/4` expecting multiple L0 compute queues
failure-modes: silent `0x00000000` data corruption when GPU EU kernels dereference `zexDriverImportExternalPointer` buffers on `xe` KMD `7.0`; `90.8x` slower host-pool import (`163.5 ms/GiB`) without `MADV_HUGEPAGE`; assuming `SPV_INTEL_cache_controls` works from OpenCL C without checking `ocloc disasm`; expecting `zeMemAdvise` to recover `400 GB/s` device BW on Shared USM
---

## Hardware & Mathematical Mechanism

Direct silicon probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, Level Zero NEO / IGC 26.44, xe KMD 7.0)` establish four hard runtime/compiler boundaries:

| Mechanism Tested on `acm-g10` (`xe` KMD `7.0`, `26.44`) | Return / ISA Result | Measured Silicon Behavior | Practical Rule |
|---|---|---|---|
| **OpenCL SPIR-V `SPV_INTEL_cache_controls`** (`0 2`, `1 0` on `OpInBoundsPtrAccessChain`) | Compiles `0x0`, emits **`load.ugm.d32x4.a64.ca.ca`** | `kv8M_reread = 0.0215 ms` (**`372 GB/s`**, L3 evicted!) | **Ignored by OpenCL IGC `26.44`**; use **ESIMD** `lsc_block_load` for `5.22x` `L1S_L3UC`! |
| **`zexDriverImportExternalPointer` (`1 GiB`) `4 KiB` vs `MADV_HUGEPAGE`** | Both `rc=0x0` | Import: **`163.5 -> 1.8 ms` (`90.8x`!)**, `BCS_H2D`: `10.18 -> 11.21 GB/s` (`+10.1%`) | **Always `MADV_HUGEPAGE` before `zexImport`!** |
| **GPU EU kernel reading `zexDriverImportExternalPointer` (`a64`)** | Runs with `0` errors | **`chk = 0x00000000` (expected `0x3c3c3c3c`) — SILENT ZERO READ!** | **ANTI!** `zexImport` is **`AppendMemoryCopy` DMA-only**; use `zeMemAllocHost(0u)` for `EU_H2D/D2H`! |
| **`zeCommandListAppendMemAdvise`** (`PREFERRED_LOCATION` / `READ_MOSTLY` / `+Prefetch`) on `64 MiB` Shared USM | All `rc=0x0` | `1st`: `0.379–0.381 ms` (`177 GB/s`), `2nd`: `0.333–0.339 ms` (**`198–201 GB/s`**) | **Silent no-op** (~50% of `zeMemAllocDevice` `400+ GB/s`) |
| **Sysfs `ccs_mode = 2` and `ccs_mode = 4`** (`tile0/gt0/ccs_mode`) | GT reset (`12 ms`), `dmesg` clean | `zeDeviceGetCommandQueueGroupProperties` still reports **`ord=0 numQueues=1`** | L0 `26.44` on DG2 does not expose extra `CCS` queues under `ccs_mode=2/4` |

1. **`zexDriverImportExternalPointer` Is DMA-Only on `xe` KMD `7.0` (Silent Zero-Read Hazard):** Importing `1 GiB` of `MADV_HUGEPAGE` host RAM via `zexDriverImportExternalPointer` is extraordinarily fast (`1.8 ms` vs `163.5 ms` on `4 KiB` pages, `90.8x`) and reaches full PCIe 3.0 x16 `BCS0` H2D (`11.21 GB/s`) and D2H (`10.72 GB/s`). However, passing that imported pointer directly into an OpenCL/L0 EU kernel (`k_eu_seq_chk`, compiled `-cl-intel-greater-than-4GB-buffer-required`) silently reads all zeros (`chk = 0x00000000`) with zero runtime or `dmesg` errors! Always allocate `EU_H2D`/`EU_D2H` host rings with `zeMemAllocHost(0u)`.
2. **Why OpenCL `SPV_INTEL_cache_controls` Fails While ESIMD Succeeds:** Even when `OpDecorate %ptr CacheControlLoadINTEL 0 2` (L1 Streaming) + `1 0` (L3 Uncached) is validly attached to the `OpInBoundsPtrAccessChain` pointer inside OpenCL-emitted SPIR-V, IGC `26.44` lowers it to default `.ca.ca` (`372 GB/s` KV re-read), whereas SYCL ESIMD `lsc_block_load<..., cache_hint::streaming, cache_hint::uncached>` emits true L3-bypass loads (`2,194 GB/s`, `5.22x`).

## Actionable Rule

1. **Use `MADV_HUGEPAGE` Before `zexDriverImportExternalPointer` (`90.8x` Faster Import), and Restrict Imported Pointers Strictly to `zeCommandListAppendMemoryCopy` DMA:** Never dereference `zexDriverImportExternalPointer` buffers inside EU kernels on `xe` KMD `7.0` (`AUDIT_XE_ZEX_IMPORT_EU_HAZARD`); use `zeMemAllocHost(0u)` for `EU_H2D`/`EU_D2H`.
2. **Never Rely on `zeCommandListAppendMemAdvise` on Shared USM or `SPV_INTEL_cache_controls` in OpenCL C on DG2 `26.44`:** Allocate GPU-resident tensors with `zeMemAllocDevice` (`400+ GB/s` vs `200 GB/s` Shared USM, `AUDIT_XE_MEM_ADVISE_NOOP`), and write L3-bypass streaming kernels in SYCL ESIMD.
3. **Do Not Switch `ccs_mode=2/4` Expecting Multiple L0 `CCS` Queues on DG2 `26.44`:** Triggers a `12 ms` GT reset while L0 still exposes `numQueues=1`.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` to flag `AUDIT_XE_MEM_ADVISE_NOOP` and `AUDIT_XE_ZEX_IMPORT_EU_HAZARD` (annotate DMA-only imports with `// ZEX_IMPORT_DMA_ONLY_OK`).
- Always verify any host-imported EU kernel with a non-zero sentinel checksum (`0x3c3c3c3c`) before benchmarking bandwidth.
- **Falsifier:** Newer `xe` KMD / NEO releases may wire `zexDriverImportExternalPointer` into EU stateless page tables, honor OpenCL `SPV_INTEL_cache_controls` (check `ocloc disasm` for `.uc`), or expose `numQueues=2/4` under `ccs_mode=2/4`.

## Pitfalls

- Benchmarking `EU_H2D` bandwidth on a `zexDriverImportExternalPointer` buffer without verifying a non-zero output checksum: silent `0x00000000` reads produce bogus `182–406 GB/s` numbers that hide complete data corruption!
- Importing multi-GiB `malloc`/`mmap` host expert pools with `4 KiB` pages instead of `MADV_HUGEPAGE` (`163.5 ms/GiB` = `~2.6 s` wasted startup on a `16 GiB` pool vs `29 ms`).

## Related Recipes

- [xe1-lsc-l3uc-bypass-5x-kv-protection-and-replay-vs-megakernel](xe1-lsc-l3uc-bypass-5x-kv-protection-and-replay-vs-megakernel.md)
- [xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h](xe1-d2h-bcs0-choke-no-bycpu-import-and-fused-eu-d2h.md)
- [xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab](xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab.md)
