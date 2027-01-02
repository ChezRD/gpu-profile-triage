---
id: xe1-slm-32bank-uint4-and-grf128-vs-256-simd8
op: gemm.projection
technique: xe1-slm-32bank-uint4-vnni-tile-bk1-db-and-lsc-store-hints
bottleneck: smem-bank-conflict
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 192 KiB L1+SLM/XC, 64 KiB SLM/WG, 16 MiB L3; re-verify Xe2 `lsc_load_2d`)
regime: SLM staging for XMX (`joint_matrix` / ESIMD `dpas`/`dpasw`), GRF 128 vs 256 selection, and global LSC streaming stores/fences on Alchemist
verdict: WIN
effect: Xe1 SLM hits `2,529.8 GB/s` with `uint4` vs `535.7 GB/s` with `uchar` (`4.72x`) and drops `5.52x` on 32-bank conflicts; CUDA-style `BN_LD=65` padding regresses `joint_matrix` `-6.7%` (`16x load.slm.d32x8t`) while `VNNI-tile` emits `8x d32x32t` (`+14.3%`); ESIMD `u4xs8` prefers `flat+t8x4` over `slm_scatter` and `BK=1 DB-SLM` beats `BK>=2`/`NO-SLM` (`2.1-2.4x`); avoid `store.ugm.{wt,uc}.uc` (`3.3x` slower) and hot-loop `fence.ugm.{evict,invalidate}` (`+45 us/launch`).
model-scope: any SLM-tiled GEMM, attention, or streaming-store kernel targeting Intel Xe1 (OpenCL / SYCL ESIMD)
preconditions: kernel stages tiles in SLM, uses `joint_matrix` or ESIMD `dpas`/`dpasw`, tunes `128-GRF` vs `256-GRF`, or sets explicit LSC global store cache hints/fences
failure-modes: severe `4.72-5.52x` SLM bandwidth collapse from byte/d16 accesses or stride-16/32 conflicts, `-6.7%` regression from CUDA `+1` `BN_LD=65` padding, `3.3x` streaming-store slowdown from `store.ugm.{wt,uc}.uc`, `+45 us` penalty per `fence.ugm.{evict,invalidate}`, and missed spills when checking only legacy `spill_mem_size` instead of ZEBin v1.74 `spill_size`
---

## Hardware & Mathematical Mechanism

Measured on Intel Arc Alchemist (`acm-g10` / DG2, `28` Xe-cores, `192 KiB` L1+SLM per Xe-core, max `64 KiB` SLM/WG, `16 MiB` unified L3, `423.5 GB/s` GDDR6) and verified via `ocloc disasm` (`.text.<kernel>.asm` + `.ze_info` v1.74):

| Memory / Staging Pattern | Measured Bandwidth / Latency | ISA / Hardware Cause |
|---|---|---|
| SLM `uint4` (`16 B/item`) vs `uint` `stride=1` | **`2,529.8`** vs `2,011.1 GB/s` | Full 32-bank wide vector burst (`2400 MHz`) |
| SLM `uint` stride `2 / 4 / 8 / 16 / 32` | `1,630.6 / 1,178.5 / 1,064.3 / 409.0 / 364.3 GB/s` | `stride=16` `4.92x`, **`stride=32` `5.52x`** (full 32-way bank serialization) |
| SLM `uchar` (`4x1 B`) / `local_accessor<half>` (`d16`) | `535.7 GB/s` (`4.72x` slower than `uint4`) | Byte-wide and 16-bit `load/store.slm.d16` waste word width |
| `joint_matrix` B-tile (`M=512, N=4096, K=2048`) | `BN_LD=64` `443.3 us`, `BN_LD=65` **`473.0 us` (`-6.7%`)**, `BN_LD=68` `461.7 us` -> **`VNNI-tile` `413.8 us` (`+14.3%`)** | `64/65/68` emit `16x load.slm.d32x8t`; `VNNI-tile [sub][n_blk][p][n_loc]` emits `8x load.slm.d32x32t` (`0 d32x8t`) |
| ESIMD `s8xs8` vs `u4xs8` SLM staging | `s8xs8`: `slm_scatter` `338.3` vs transpose `354.5 us`; `u4xs8`: **`flat+t8x4` `399.6`** vs `slm_scatter` `408.2 us` | `8x8` dword transpose costs `8` GRFs on `s8xs8`, but halves to `4` GRFs (`store.slm.d64x2t:4`) on `u4xs8` |
| ESIMD double-buffer depth (`128x128` tile) | **`BK=1` (`BUFS=2`, `16-19 KiB`) `334-379 us`** vs `BK=2` `418.5`, `BK=4` `396.0 + 320 B spill`, `NO-SLM` `781-834 us` | `BK=1` fits `>= 3` WGs/Xe-core with `1` barrier/step (`2.1-2.4x` faster than pure L1) |
| LSC `32 MiB` streaming store (warmed) | `wb.wb 236`, `st.wb 232`, `st.uc 192` vs **`store.ugm.wt.uc 71`**, **`store.ugm.uc.uc 72 GB/s` (`3.3x` slower)** | `wt.uc`/`uc.uc` breaks write-combining; `fence.ugm.{evict,invalidate}.gpu` adds **`+44.9-46.5 us/launch`** |

1. **GRF 128 vs 256 & Native `SIMD8` XMX:** Every Alchemist XMX kernel (`dpas.8x8`/`dpasw.8x8`) compiles natively to `simd_size: 8`, `grf_count: 128` (`has_dpas: true`). On high-register XVE kernels (`96` live floats), `-cl-intel-128-GRF-per-thread` downgrades to `SIMD8` (`7.88 TFLOPS`), whereas `-cl-intel-256-GRF-per-thread` preserves `SIMD16` (`8.19 TFLOPS`, `+4%`) at 4 hw threads/XVE (`-ze-opt-large-register-file=0` is an invalid OpenCL build option).
2. **Global Cache Ceiling & ZEBin v1.74 Metadata:** Unified `16 MiB` L3 delivers `6,993 GB/s` (`4 MiB`) and `2,828 GB/s` (`12 MiB`), while GDDR6 sustains `423.5 GB/s` read and `432.7 GB/s` R+W copy. Always parse both legacy (`spill_mem_size`/`private_mem_size`) and ZEBin v1.74 (`spill_size`/`private_size`) keys in `.ze_info`.

## Actionable Rule

1. Pack SLM reads/writes as `uint4` (minimum `uint`, `slm_alignment >= 16`) and replace `joint_matrix` `BN_LD=65` padding with `VNNI-tile` layout (`0` `load.slm.d32x8t`).
2. For `128x128` ESIMD XMX tiles on Xe1, use `BK=1` double-buffered SLM (`<= 21.8 KiB` for `>= 3` WGs/Xe-core), `slm_scatter` for `s8xs8`, and `flat+t8x4` for `u4xs8`.
3. For streaming global writes, use `wb.wb`, `st.wb`, or `st.uc`; forbid `store.ugm.wt.uc`, `store.ugm.uc.uc`, and hot-loop `fence.ugm.{evict,invalidate}`.
4. Use `dpasw` before paying the 2x occupancy cost of `256-GRF` on XMX kernels, and parse both legacy and ZEBin v1.74 `.ze_info` spill keys.

## Verification & Falsifier

- Run `gpu_diag.py xe-isa-verify --expect zero_spill no_private_mem no_byte_slm no_d16_slm no_xmx_d32x8t_slm no_store_ugm_wt_uc no_fence_ugm_evict simd8_xmx`.
- **Falsifier:** On Xe2 (`bmg-g21`/`g31`), XMX widens to `SIMD16` and hardware 2D block loads (`lsc_load_2d`) exist; re-verify `BN_LD` and `BK` depth per architecture.

## Pitfalls

- Checking only `.ze_info` `spill_mem_size` silently false-PASSes ZEBin v1.74 binaries that emit `spill_size` / `private_size`.
- Applying CUDA `+1` shared-memory stride padding (`BN_LD=65`) without inspecting `ocloc disasm` silently regresses `joint_matrix` B-loads by `-6.7%` and misses the `+14.3%` `VNNI-tile` win.
- Measuring LSC `load` cache hints on the first cold row before GPU clocks/DRAM warm up creates a fake `3.5x` speedup artifact; always warm up and interleave `A/B/B/A`.

## Related Recipes

- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook](../cuda-microarch/cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook.md)
