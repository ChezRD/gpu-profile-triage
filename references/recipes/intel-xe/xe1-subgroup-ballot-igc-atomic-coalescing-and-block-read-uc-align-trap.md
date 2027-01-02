---
id: xe1-subgroup-ballot-igc-atomic-coalescing-and-block-read-uc-align-trap
op: gather.compact
technique: subgroup-ballot-igc-atomic-coalescing-early-exit-and-block-read-alignment
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 EUs, OpenCL 3.0 NEO / IGC 26.44, xe KMD 7.0)
regime: stream compaction, sparse early-exit filtering, and quantized byte/word global block loads on SIMD16 OpenCL kernels
verdict: WIN
effect: IGC 26.44 automatically coalesces uniform-address per-lane `atomic_inc`/`atomic_add` into an in-GRF prefix sum plus one scalar `(1|M0) atomic_iadd` (`1.00-1.02x` parity with manual `sub_group_ballot+cbit` globally and `1.21x` faster in SLM); `sub_group_all` early-exit gives `1.40x/2.70x/3.64x` at `50%/90%/99%` zero compute-heavy blocks; `intel_sub_group_block_read_uc16` hits `424.0 GB/s` (`2` sends vs `4`) but silently truncates misaligned byte pointers to `ptr & ~3` (`off_b=1,2,3` corrupt silently!).
model-scope: any OpenCL or SYCL sparse compaction, token/expert filtering, or quantized byte/int32 streaming kernel on Intel Xe1
preconditions: kernel uses `intel_reqd_sub_group_size(16)`, `cl_khr_subgroup_ballot`, `cl_intel_subgroups_char`, or uniform-counter global/SLM atomics
failure-modes: silent data corruption from passing non-4B-aligned `uchar*` offsets to `intel_sub_group_block_read_uc*`, wasted instruction overhead from manual ballot compaction in SLM when IGC already emits scalar `(1|M0) atomic_iadd`, and zero speedup from `sub_group_all` early-exit placed after DRAM reads on memory-bound kernels
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, xe KMD 7.0, 0 dmesg errors)` expose four critical Xe1 behaviors that diverge from CUDA intuitions:

| Microbenchmark (`acm-g10 @ 2400 MHz`) | Baseline | Variant / Condition | Silicon Result | ISA / Mechanism |
|---|---|---|---|---|
| Divergent `sub_group_ballot(1).x` (only odd lanes active) | `lane & 1` branch | Active-lane mask check | `0xaaaa` (exact active lanes) | Execution mask `Emask` (`f0.0`) clears inactive lane bits cleanly |
| Global compaction (`16M u32`, `1%/12%/50%/90%` match) | Per-lane `atomic_inc(cnt)` | `sub_group_ballot+cbit` / `scan` | `0.192/0.887/0.899/0.912 ms` vs `0.187/0.887/0.898/0.910 ms` (`1.00-1.02x`) | IGC auto-lowers uniform `atomic_inc` to GRF prefix-sum + `(1\|M0) send.ugm atomic_iadd` |
| SLM contention (`256K` threads, `64` iters, `50%` active) | Per-lane `atomic_inc(&lcnt)` | Manual `sub_group_ballot+cbit` | **`0.063 ms` vs `0.076 ms`** (`ballot` is `0.83x` slower) | IGC already emits `(1\|M0) send.slm atomic_iadd`; manual ballot adds `cbit` + broadcast |
| `sub_group_all(v == 0)` early-exit (compute-heavy `64x` SFU) | No skip (`0.312 ms`) | `0%/50%/90%/99%` zero blocks | `0.322 / 0.223 / 0.116 / 0.086 ms` (**`0.97x / 1.40x / 2.70x / 3.64x`**) | Uniform subgroup skip bypasses SFU body cleanly; `+3%` check tax at `0%` zero |
| `sub_group_all(v == 0)` early-exit (memory-bound `8x` FMA) | No skip (`0.197 ms`) | `0%/50%/90%/99%` zero blocks | `0.196 / 0.196 / 0.195 / 0.196 ms` (`1.00-1.02x`) | `64 MiB` GDDR6 read (`423 GB/s`) already paid before the early-exit test |
| Global `block_read4(uint* + off_u32)` alignment | `off_u32 = 0` | `off_u32 = 1, 2, 3, 4` (`4..16 B`) | **`exact=1` on all 4 B offsets** | `2x send.ugm (1\|M0) load.ugm.d32x32t` requires 4 B alignment, not 16 B |
| Global `block_read_uc16(uchar* + off_b)` alignment | `off_b = 0,4,8,12,16` (`exact=1`) | **`off_b = 1, 2, 3`** | **`exact=0` (returns `off_b=0` bytes!)** | `load.ugm.d32x32t` silently masks base address to `ptr & ~3` with zero fault |
| Global streaming BW (`128 MiB` in + `16-32 MiB` out) | `vload4` (`423.0 GB/s`) / `scalar_uc` (`418.2 GB/s`) | `blk4` (`422.5`) / `blk_uc16` (`424.0 GB/s`) | GDDR6-saturated (`~424 GB/s`), `blk*` cuts addr GRFs `2->1` and sends `4->2` | Uniform scalar `(1\|M0)` transpose block load avoids per-lane address generation |

1. **IGC Automatic Subgroup Atomic Coalescing:** Unlike NVCC (where naive per-lane `atomicAdd` on a shared counter serializes 32x unless rewritten with `__ballot_sync` + `__popc`), IGC 26.44 proves the counter pointer is subgroup-uniform and synthesizes an in-GRF Kogge-Stone prefix sum (`mov (16|M0) r17 0 -> masked mov 1 -> add tree`) followed by a single `(1|M0) send.{ugm,slm} atomic_iadd`. Writing manual ballot compaction only pays off when the compiler cannot prove address uniformity or when a custom reduction is needed.
2. **Silent 4-Byte Pointer Truncation on `intel_sub_group_block_read_uc*`:** Both `intel_sub_group_block_read4(uint*)` and `intel_sub_group_block_read_uc16(uchar*)` lower to `send.ugm (1|M0) load.ugm.d32x32t`. Hardware enforces 4-byte dword alignment by dropping the low 2 address bits (`ptr & ~3`). For `uint*` pointers every element offset is naturally 4 B aligned (`off_u32=1,2,3` all pass), but for `uchar*` pointers (`block_read_uc*` on quantized weight streams or packed byte buffers), any offset `off_b % 4 != 0` silently reads from `off_b & ~3` with zero compiler warning and zero runtime error.
3. **Where `sub_group_all` Early-Exit Works:** Subgroup-uniform early exit scales linearly with zero-block sparsity (`3.64x` at `99%` zeros) only when the skipped body is compute-heavy (or when a compact metadata mask lets the subgroup skip global reads altogether). Testing values *after* loading them from GDDR6 in a bandwidth-bound kernel yields `1.00-1.02x`.

## Actionable Rule

1. **Enforce 4-Byte Alignment on Every `intel_sub_group_block_read_uc*` Call:** Never pass an arbitrary byte offset (`ptr + off_b`) to `intel_sub_group_block_read_uc*`; guarantee `((uintptr_t)ptr & 3) == 0` and `(off_b & 3) == 0` via compile-time multiples of 4 (`* 4/8/16/256`, `<< 2`, or `& ~3`), or fall back to aligned `uint4` loads + bit shifts when unaligned byte starts occur.
2. **Check ISA Before Hand-Rolling Ballot Compaction:** Inspect `ocloc disasm` for `(1|M0) atomic_iadd.{ugm,slm}` on uniform counters. If IGC already coalesces the atomic, keep simple `atomic_inc`/`atomic_add` (especially in SLM, where manual ballot is `0.83x` slower); use `sub_group_ballot` + `popcount` (`cbit`) when the counter address is non-uniform or when building explicit bitmasks across divergent lanes (where `sub_group_ballot(1)` safely masks inactive lanes).
3. **Gate `sub_group_all` Early-Exit on Compute-Heavy or Pre-Load Masks:** Apply `sub_group_all` before expensive math/SFU/XMX bodies (`>=1.4-3.6x` at `>=50-99%` sparsity) or on compact metadata bitmasks before global loads; do not add post-load `sub_group_all` checks to pure bandwidth-bound kernels.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src> --dump-dir <disasm>` to flag unverified byte offsets in `intel_sub_group_block_read_uc*` (`AUDIT_XE_OPENCL_BLOCK_READ_UC_MISALIGN`) and inspect `ocloc disasm` for `(1|M0) atomic_iadd` vs per-lane `(16|M0) atomic_iadd`.
- Verify byte-offset correctness with a host test checking `off_b = 0, 1, 2, 3, 4` against a scalar reference before deploying `block_read_uc*` on packed tensors.
- **Falsifier:** If `intel_sub_group_block_read_uc*` receives a statically 4-byte-aligned offset (`sg * 256`, `off << 2`, `off & ~3`, or explicit `// ALIGN4_OK` proof) or operates on `uint*` (`block_read4/8`), alignment truncation cannot occur (`exact=1`).

## Pitfalls

- Assuming `intel_sub_group_block_read4` requires 16-byte alignment (it only needs 4-byte alignment) while overlooking that `intel_sub_group_block_read_uc*` also requires 4-byte alignment despite accepting `const __global uchar*`.
- Porting CUDA warp-aggregated `atomicAdd` boilerplate into Xe1 SLM kernels without checking ISA — IGC already coalesces uniform SLM `atomic_inc`, making the manual ballot path `17%` slower.
- Relying on `sub_group_all` after reading dense `float4` tiles from GDDR6 and expecting speedup when the kernel is already pinned at `423 GB/s`.

## Related Recipes

- [xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab](xe1-ugm-vectorization-alignment-cliff-and-2mib-alloc-slab.md)
- [xe1-atomic-fadd-nonftz-slm-cas-emul-noret-and-sg-moe-agg](xe1-atomic-fadd-nonftz-slm-cas-emul-noret-and-sg-moe-agg.md)
- [xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16](xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16.md)
- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
