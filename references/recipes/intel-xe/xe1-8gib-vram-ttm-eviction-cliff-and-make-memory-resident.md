---
id: xe1-8gib-vram-ttm-eviction-cliff-and-make-memory-resident
op: e2e.runtime
technique: xe1-8gib-vram-ttm-eviction-threshold-and-make-memory-resident-pinning
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 8 GiB VRAM / 7,965.4 MiB usable, xe KMD 7.0, Level Zero NEO 26.44)
regime: approaching or exceeding 7,965 MiB physical VRAM on 8 GiB consumer Intel Arc GPUs during multi-layer LLM weight/KV residency
verdict: ANTI
effect: On `xe` KMD `7.0` (`totalSize = 7,965.4 MiB`), `zeMemAllocDevice` returns `ZE_RESULT_SUCCESS (0x0)` even at `9,024 MiB` (`+1.06 GiB` overcommit), silently triggering TTM eviction at **`8,000 -> 8,256 MiB`** that collapses first-touch layer bandwidth **`69.4x`** (`378.0 -> 5.4-5.6 GB/s` PCIe round-trip thrashing) while 2nd-touch repeats still read `385-391 GB/s`; pinning hot buffers with **`zeContextMakeMemoryResident`** (`rc=0x0`) holds them at **`372.7-383.6 GB/s` (`68.5x` protection)** all the way through `9,024 MiB` overcommit, and `zeContextEvictMemory` (`1.5 GiB`) completes in `0.01 ms`.
model-scope: any LLM/VLM runtime allocating near or above 7.5-8.0 GiB of device buffers on 8 GiB Intel Arc DG2 GPUs
preconditions: runtime allocates multiple device weight, KV-cache, and staging buffers via `zeMemAllocDevice` without enforcing a strict VRAM residency budget or calling `zeContextMakeMemoryResident`
failure-modes: trusting `zeMemAllocDevice == ZE_RESULT_SUCCESS` as proof of VRAM fit causes silent `69.4x` multi-layer TTM thrashing (`5.5 GB/s`) once total resident working set crosses `~7,965 MiB`; benchmarking a single buffer in a tight loop masks TTM eviction because `Hot_2nd_GB/s` rebounds to `391 GB/s` after the first evicted pass migrates back
---

## Hardware & Mathematical Mechanism

Direct overcommit sweeps on `Intel Arc A750 (acm-g10, locked 2400 MHz, xe KMD 7.0, Level Zero NEO 26.44, 0 dmesg errors)` report `zeDeviceGetMemoryProperties.totalSize = 7,965.4 MiB (7.78 GiB)` and expose an exact binary cliff when stepping `256 MiB` active `zeMemAllocDevice` chunks past physical VRAM:

| Total Allocated & Touched (`MiB`) | `zeMemAllocDevice` | Unpinned `d_hot` `1st` / `2nd` BW | Pinned (`MakeMemoryResident`) `d_hot` `1st` / `2nd` BW | Protection Gain |
|---:|---|---:|---:|---:|
| `6,976` | `0x0` | `388.6` / `393.3 GB/s` | `379.1` / `390.9 GB/s` | `1.00x` (fits VRAM) |
| `7,744` | `0x0` | `375.8` / `391.5 GB/s` | `389.3` / `395.7 GB/s` | `1.04x` (fits VRAM) |
| `8,000` | `0x0` | `378.0` / `394.5 GB/s` | `383.5` / `389.5 GB/s` | `1.01x` (edge) |
| **`8,256`** (`+291 MiB` over) | **`0x0` (NO ERROR!)** | **`5.5`** / `385.9 GB/s` (**`69.4x` CLIFF!**) | **`375.6`** / `391.8 GB/s` | **`68.3x` WIN** |
| **`8,512`** | **`0x0`** | **`5.5`** / `391.1 GB/s` | **`383.6`** / `397.0 GB/s` | **`69.7x` WIN** |
| **`9,024`** (`+1.06 GiB` over) | **`0x0`** | **`5.6`** / `388.3 GB/s` | **`372.7`** / `394.9 GB/s` | **`66.6x` WIN** |

- **Explicit Eviction Recovery:** Calling `zeContextEvictMemory` on `6 x 256 MiB` (`1.5 GiB`) of cold chunks returned `rc = 0x0` in `0.01 ms` and immediately restored unpinned `d_hot` 1st-pass read bandwidth to **`377.6 GB/s`** (`chk = OK`).

1. **Why Multi-Layer LLMs Collapse `69x` While Single-Buffer Microbenches Look Healthy:** Once active device allocations exceed `~7,965 MiB`, `xe` KMD's TTM manager evicts least-recently-used device buffers to system RAM without failing `zeMemAllocDevice`. On a 40-layer transformer, every forward pass cycles across all layers so layer `0` is evicted before the next token begins — paying a full round-trip PCIe migration (`~5.5 GB/s`) on **every** layer! A microbenchmark that touches one buffer repeatedly sees `5.5 GB/s` only on pass 1 and `391 GB/s` on passes 2..N, completely hiding the defect.
2. **Real Hardware Pinning via `zeContextMakeMemoryResident`:** Unlike `zeCommandListAppendMemAdvise` (silent no-op on Shared USM), `zeContextMakeMemoryResident` on `zeMemAllocDevice` genuinely locks the BO in VRAM under `xe` KMD `7.0` (`372.7–383.6 GB/s` even at `9,024 MiB` total device allocations).

## Actionable Rule

1. Enforce a hard VRAM residency cap (`<= 0.95 * totalSize`, i.e., `<= 7,550 MiB` on an `8 GiB` / `7,965 MiB` DG2 card) in the memory governor — never rely on `zeMemAllocDevice != ZE_RESULT_SUCCESS` to detect VRAM exhaustion.
2. Pin critical hot buffers (KV cache, VRAM staging ring, static hot experts, activations) via **`zeContextMakeMemoryResident(ctx, dev, ptr, size)`**, and explicitly release cold buffers via `zeContextEvictMemory` before freeing or swapping tiers.
3. Audit first-pass bandwidth across the full multi-layer working set (cycling every active tensor between measurements) to verify `0` TTM evictions.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` (flags `L0_VRAM_OVERCOMMIT_UNPINNED` / `AUDIT_XE_VRAM_OVERCOMMIT_UNPINNED` when overcommit/eviction code omits `zeContextMakeMemoryResident`).
- Measure `Hot_1st_GB/s` after touching all other allocated device buffers; any drop from `>350 GB/s` to `<20 GB/s` proves silent TTM eviction.
- **Falsifier:** On larger-VRAM cards (`12-16 GiB`, e.g., A770 / B580) adjust the residency ceiling dynamically from `zeDeviceGetMemoryProperties.totalSize * 0.95` rather than hardcoding `7,550 MiB`.

## Pitfalls

- Pinning more than `totalSize` with `zeContextMakeMemoryResident` leaves zero slack for desktop compositor / runtime scratch buffers and can cause allocation failures; cap pinned residency to `<= 95%` of `totalSize`.
- Confusing `zeCommandListAppendMemAdvise` (no-op on Shared USM) with `zeContextMakeMemoryResident` (working VRAM residency pin on `zeMemAllocDevice`).

## Related Recipes

- [xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode](xe1-spv-cache-ctrl-noop-zeximport-hugepage-eu-zero-and-ccsmode.md)
- [xe1-madvise-replacements-odirect-efault-zeximport-zerocopy-and-ple-amp](xe1-madvise-replacements-odirect-efault-zeximport-zerocopy-and-ple-amp.md)
