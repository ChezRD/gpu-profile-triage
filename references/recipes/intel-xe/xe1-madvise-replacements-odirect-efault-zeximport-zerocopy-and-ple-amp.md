---
id: xe1-madvise-replacements-odirect-efault-zeximport-zerocopy-and-ple-amp
op: storage.nvme-stream
technique: xe1-madvise-replacements-odirect-zeximport-zerocopy-and-ple-read-amp
bottleneck: io-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, xe KMD 7.0, Level Zero NEO 26.44, ext4)
regime: replacing `zeMemAdvise` / Linux `madvise` for out-of-core MoE expert streaming (`1.4 MiB` blocks) and indexed `4 KiB` token-table disk loads on Intel Xe1
verdict: CONDITIONAL
effect: On `xe` KMD `7.0` + `ext4`, `O_DIRECT` (`pread` or `io_uring`) directly into `zeMemAllocHost(0u|4u)` fails with **`errno=14 (EFAULT)`** (`0 B` read), `zexDriverImportExternalPointer` rejects `MAP_SHARED PROT_READ` file maps (`0x70000002`), and default `mmap + MADV_NORMAL` suffers **`27.8x` read amplification** (`55.5 MiB` disk read for `2.0 MiB` of `4 KiB` rows, `510.76 ms`, `21.7%` page-cache pollution); replacing them with **zero-copy `io_uring(O_DIRECT, QD=64) -> mmap(ANON)+MADV_HUGEPAGE+zexImport -> BCS0 -> VRAM`** hits **`85.36 ms` (`5.98x` faster, `0.0%` page cache, `1.00x` disk amp, `512/512` VRAM checksum pass)**, while `T1 mlock` + `T2 io_uring O_DIRECT` hits **`15.38 ms` (`33.2x` faster at 80/20 skew)** and `HostUSM(0u)` EU direct reads (`11.27 GB/s`) beat per-expert `1.4 MiB` `BCS0` (`8.67 GB/s`) by `+30%`.
model-scope: any out-of-core MoE or indexed `4 KiB` embedding-table runtime streaming from Linux storage and host RAM into Intel Arc DG2 VRAM
preconditions: runtime loads sparse `4 KiB` token rows from disk (`ext4`/NVMe) or streams `1-2 MiB` expert blocks from host RAM into DG2 VRAM via Level Zero
failure-modes: passing `zeMemAllocHost(0u|4u)` pointers to `O_DIRECT` `pread`/`io_uring` triggers `-EFAULT` (`errno=14`) and silent stale-buffer reads if `cqe.res` is unchecked; importing `MAP_SHARED` read-only file `mmap` via `zexDriverImportExternalPointer` fails with `0x70000002`; relying on `mmap + MADV_NORMAL` causes `27.8x` read amplification and page-cache thrashing; calling `madvise(MADV_HUGEPAGE)` on `zeMemAllocHost(0u)` succeeds (`rc=0`) without improving steady-state 2nd-touch bandwidth
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, Linux 7.0 xe KMD, ext4 /dev/sdc2, Level Zero NEO 26.44, 0 dmesg errors)` verify both the host-to-GPU transport replacements (for `zeMemAdvise`) and storage `madvise` replacements (for cold/skewed `4 KiB` indexed loads):

### 1. Host-to-VRAM MoE Streaming Replacements (`64 x 1.4 MiB` & `64 MiB` Steady-State, `CCS0` Atomic Ratio `1.00x`)

| Host Allocation / Transport Path | `1stWr` / `2ndWr` CPU | `BCS0` (`64M` / `1.4M`) | `EU_Rd` Direct | Checksum / Poison | Verdict |
|---|---:|---:|---:|---|---|
| `zeMemAllocHost(0u)` (4K cached) | `3.45` / **`8.58 GB/s`** | `11.01` / `8.67 GB/s` | **`11.27 GB/s`** | `BOK/EOK`, `1.00x` | **WIN (`EU_H2D` + `BCS0`)** |
| `zeMemAllocHost(0u)` + `madvise(MADV_HUGEPAGE)` | `3.30` / `8.59 GB/s` | `11.11` / `8.64 GB/s` | `11.23 GB/s` | `rc=0`, `BOK/EOK` | No-op steady-state |
| `zeMemAllocHost(4u)` (`BIAS_WRITE_COMBINED`) | `3.70` / `8.48 GB/s` | `11.18` / `8.64 GB/s` | `11.27 GB/s` | `BOK/EOK`, `1.00x` | Parity with `0u` (zero poison) |
| **`mmap(ANON)+MADV_HUGEPAGE+zexImport`** | **`8.05`** / `6.83 GB/s` | **`11.19`** / `8.61 GB/s` | **`0x00000000`!** | **`BOK/ENO` (DMA-only!)** | **WIN (`BCS0` + `O_DIRECT`), ANTI (`EU`)** |
| `file mmap(MAP_SHARED, PROT_READ) + zexImport` | — | **`rc=0x70000002`** | — | Rejected (`INVALID_ARG`) | **ANTI** |
| **`file mmap(MAP_PRIVATE, PROT_RW) + zexImport`** | — | **`0.45 ms / 4 MiB`** | DMA-only | **`PASS_ALL_1024_ROWS`** | **WIN (file DMA staging)** |

### 2. Storage `madvise` Replacements for Cold & Skewed `4 KiB` Indexed Tables (`512` Random Rows = `2.00 MiB`, `ext4`, `mincore=0%` Start)

| Cold `4 KiB` Indexed Load Strategy (`Disk -> Host -> BCS0 -> VRAM`) | Read + `BCS0` | `mincore` (`B -> A`) | Disk Read (`Amp`) | `VRAM` Checksum | Speedup vs `MADV_NORMAL` |
|---|---:|---|---:|---|---:|
| **`mmap + MADV_NORMAL`** (`128 KiB` default readahead) | **`510.76 ms`** | `0.0% -> 21.7%` | **`55.50 MiB` (`27.8x`)** | `OK` | `1.00x` (**ANTI**) |
| `pread(O_DIRECT, QD=1)` -> **`zeMemAllocHost(0u/4u)`** | **`-EFAULT`** | `0.0% -> 0.0%` | **`0.00 MiB`** | **`FAIL` (`errno=14`)** | **ANTI (driver reject)** |
| `pread(O_DIRECT, QD=1)` -> `mmap(HP)+zexImport` | `233.09 ms` | `0.0% -> 0.0%` | `2.00 MiB` (`1.00x`) | `OK` | `2.19x` |
| `pread(buf, POSIX_FADV_RANDOM)` -> `HostUSM(0u)` | `205.02 ms` | `0.0% -> 0.8%` | `2.00 MiB` (`1.00x`) | `OK` | `2.49x` |
| `mmap + MADV_RANDOM` | `177.52 ms` | `0.0% -> 0.8%` | `2.00 MiB` (`1.00x`) | `OK` | `2.88x` |
| `mmap + MADV_RANDOM + batch MADV_WILLNEED` | `97.86 ms` | `0.0% -> 0.8%` | `2.00 MiB` (`1.00x`) | `OK` | `5.22x` |
| **`io_uring(O_DIRECT, QD=64)` -> `mmap(HP)+zexImport` -> `BCS0`** | **`85.36 ms`** | **`0.0% -> 0.0%`** | **`2.00 MiB` (`1.00x`)** | **`PASS_ALL_512`** | **`5.98x` (Zero-Copy WIN)** |
| `io_uring(O_DIRECT, QD=64)` -> `bounce` -> `HostUSM(0u)` -> `BCS0` | `55.27 ms` | `0.0% -> 0.0%` | `2.00 MiB` (`1.00x`) | `OK` | `9.24x` (`HostUSM`-safe) |
| **`T1 mlock(64 hot)` + `T2 io_uring(O_DIRECT, 20% miss)`** | **`15.38 ms`** | **`0.1%`** | **`0.40 MiB`** | `OK` | **`33.21x` (Skewed WIN)** |

1. **Why `O_DIRECT -> zeMemAllocHost` Fails (`errno=14 EFAULT`) While `mmap(HP)+zexImport` Succeeds Zero-Copy:** Linux `xe` KMD `7.0` maps `zeMemAllocHost` buffers as `VM_PFNMAP`/`VM_IO` regions that cannot be pinned by block-layer `get_user_pages` during `O_DIRECT`, causing `pread` and `io_uring` `IORING_OP_READ` to return `-EFAULT` (`0 B` read). Conversely, ordinary anonymous `mmap(MAP_PRIVATE|MAP_ANONYMOUS)` backed by `madvise(MADV_HUGEPAGE)` and registered via `zexDriverImportExternalPointer` stays standard kernel-pinnable user RAM, enabling true **zero-copy `NVMe/ext4 (io_uring O_DIRECT QD=64) -> Hugepage RAM -> BCS0 DMA -> VRAM`** with `0.0%` page-cache growth and `512/512` verified VRAM words.
2. **Picking the Exact Buffer Class for MoE vs Indexed Tables:**
   - **MoE expert RAM pool consumed by EU kernels (`EU_H2D`):** use **`zeMemAllocHost(0u)`** (`11.27 GB/s` direct EU PCIe streaming — `+30%` faster than `1.4 MiB` per-expert `BCS0` `8.67 GB/s`, zero `CCS0` poison, and zero `0x00000000` EU read hazard).
   - **Indexed `4 KiB` disk tables (`T2` cold misses) uploaded via `BCS0`:** use **`T1 mlock()` hot slab + `T2 io_uring(O_DIRECT, QD=64)`** targeting either a `4 KiB`-aligned bounce buffer (for `EU_H2D`) or **`mmap(ANON)+MADV_HUGEPAGE+zexDriverImportExternalPointer`** (zero-copy for `BCS0`-only DMA). If stuck on `mmap`, always combine `MADV_RANDOM` + batched `MADV_WILLNEED` (`5.22x` over `MADV_NORMAL`).

## Actionable Rule

1. Never pass `zeMemAllocHost(0u|4u)` pointers directly to `O_DIRECT` `pread` or `io_uring`; always assert `cqe.res == len` / `pread == len` and route `O_DIRECT` either to `mmap(ANON)+MADV_HUGEPAGE+zexDriverImportExternalPointer` (DMA `BCS0`-only, annotated `// ZEX_IMPORT_DMA_ONLY_OK`) or to a `4 KiB`-aligned bounce buffer before copying to `zeMemAllocHost(0u)`.
2. Never use default `mmap + MADV_NORMAL` for sparse `4 KiB` indexed tables; replace with `T1 mlock` + `T2 io_uring(O_DIRECT, QD=64)` (or `MADV_RANDOM` + batched `MADV_WILLNEED` when `O_DIRECT` is unavailable).
3. Never call `zexDriverImportExternalPointer` on a `MAP_SHARED PROT_READ` file mapping (`0x70000002`); use `MAP_PRIVATE PROT_READ|PROT_WRITE` or anonymous `MADV_HUGEPAGE` RAM instead.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>`: flags `L0_ODIRECT_HOST_USM_EFAULT` (`AUDIT_XE_ODIRECT_HOST_USM_EFAULT`), `L0_ZEX_IMPORT_MAP_SHARED_RO` (`AUDIT_XE_ZEX_IMPORT_MAP_SHARED_RO`), and `PLE_MMAP_MADV_NORMAL_AMP` (`AUDIT_XE_MMAP_MADV_NORMAL_AMP`).
- Measure `mincore()` before/after, `/proc/self/io` `read_bytes`, and end-to-end VRAM readback checksums after zeroing destination buffers prior to every timed run.
- **Falsifier:** On a future `xe` KMD release where `pread(O_DIRECT, host_usm_ptr, 4096, 0)` returns `4096` (`errno=0`) and passes a non-zero VRAM sentinel checksum, direct `O_DIRECT -> HostUSM` can replace the `zexImport`/bounce staging buffer.

## Pitfalls

- Failing to zero the destination buffer before timing `O_DIRECT -> HostUSM` hides `-EFAULT` (`0 B` read) behind stale data from a previous test and reports a bogus `1.7 ms` "win".
- Passing a `zexDriverImportExternalPointer` buffer used for zero-copy `O_DIRECT` into an EU compute kernel silently reads `0x00000000` on `xe` KMD `7.0`; strictly confine `zexImport` to `BCS0` `AppendMemoryCopy`.

## Related Recipes

- [xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode](xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode.md)
- [xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock](xe1-zero-d2h-vring-moe-and-3tier-ple-io-uring-mlock.md)
- [nvme-moe-streaming-buffered-vs-odirect-btrfs-zstd-and-tmpfs-traps](../moe-distributed/nvme-moe-streaming-buffered-vs-odirect-btrfs-zstd-and-tmpfs-traps.md)
