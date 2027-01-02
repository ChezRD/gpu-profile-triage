---
id: xe1-pragma-unroll-sra-indirect-grf-and-runtime-branch-bloat
op: gemm.projection
technique: full-unroll-sra-avoid-indirect-grf-and-compile-time-specialization
bottleneck: register-pressure
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, Xe1, IGC 26.44, 128/256 GRF)
regime: inner-loop private accumulator arrays (`acc[N]`) and runtime-guarded optional epilogue/feature branches inside hot OpenCL/SYCL compute kernels
verdict: WIN
effect: Partial or disabled unrolling on a local `float acc[8]` array produces `0 B` spill and `0 B` private memory in `.ze_info` yet runs `5.904x` (`unroll(4)`, `0.5553 ms`, `16` `r[a0.0]` ops) to `7.153x` (`unroll(1)`, `0.6735 ms`, `4` `r[a0.0]` ops) slower than full `#pragma unroll` (`0.0941 ms`, `0` `r[a0.*]` ops) because IGC lowers un-SRA'd local arrays to indirect GRF register-file indexing (`mov ... r[a0.0]`); runtime `bool` guards bloat ISA `9.4x` (`791` vs `84` insns) even when untaken (`enable=0`).
model-scope: any Intel Xe1/Xe2 kernel with private accumulator arrays (`acc[4..16]`), tile fragments, or runtime feature flags
preconditions: hot inner loop indexes a thread-private array with a non-unrolled or partially unrolled loop counter, or keeps large dead optional branches compiled behind runtime `bool` flags
failure-modes: silent `5.9x-7.2x` compute collapse that passes `spill_size == 0` and `private_size == 0` gates because IGC uses indirect address-register GRF indexing (`r[a0.*]`) instead of scratch spills; `9.4x` I-cache bloat and register-file inflation from runtime-guarded dead code
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, `28` Xe-cores, IGC `26.44`, `SIMD32`, `128 GRF`, `N=262,144`, `iters=256`, `A/B/B/A`, `DMESG_DELTA=0`)**:

| Variant | `.ze_info` `spill_size` / `private_size` | ISA Lines | `r[a0.*]` Indirect GRF Ops | Median Time | Slowdown vs Full Unroll |
|---|---|---|---|---|---|
| `#pragma unroll` (full SRA) | `0 B` / `0 B` | `239` | `0` | `0.0941 ms` | `1.000x` (baseline) |
| `opencl_unroll_hint(4)` (partial) | `0 B` / `0 B` | `217` | `16` | `0.5553 ms` | **`5.904x` slower** |
| `opencl_unroll_hint(1)` (disabled) | `0 B` / `0 B` | `171` | `4` | `0.6735 ms` | **`7.153x` slower** |
| Runtime `bool enable=0` guard | `0 B` / `0 B` | `791` (`9.4x`) | `0` | `0.0917 ms` | `1.008x` (low-reg loop; I-cache bloat) |
| Compile-time specialized (`#if 0`) | `0 B` / `0 B` | `84` | `0` | `0.0909 ms` | `1.000x` |

1. **Zero-Spill Indirect GRF Addressing (`r[a0.0]`):** On NVIDIA GPUs (`sm_89`), a partially unrolled local array spills to local stack (`STL`/`LDL`) and is immediately caught by `ptxas` `STACK > 0`. On Intel Xe1 (IGC `26.44`), IGC instead keeps `acc[8]` inside the GRF register file and emits address-register indirect moves (`mov (16|M0) r4.0<1>:ud r[a0.0]<1;1,0>:ud` and `mov (16|M0) r[a0.0]<1>:ud r12.0<1;1,0>:ud`) with **`spill_size = 0`** and **`private_size = 0`** in `.ze_info`.
2. **Why `r[a0.*]` Costs `5.9x-7.2x`:** Every indirect GRF read/write serializes through the per-thread scalar address register `a0.0` with scoreboard drains (`{F@1}`, `{F@2}`, `{I@7}`), inserts extra address setup plus read-modify-write copy traffic around every FMA, and breaks software pipelining across the 8 accumulators. Note that `unroll(4)` does **not** trigger Scalar Replacement of Aggregates (SRA) — IGC still emits `16` `r[a0.0]` ops inside the 2-iteration loop (`5.904x` slower!).
3. **Distinguishing Benign `a0.0` from Indirect GRF `r[a0.*]`:** Normal Xe1 `send.ugm ... a0.0 0x24280500 {ExBSO}` uses bare `a0.0` as an extended binding-table/surface-state descriptor (`bss[a0.0]`), which is completely benign (`k_sra_full` has `6` bare `a0.0` tokens and `0` `r[a0.*]` tokens). Only bracketed **`r[a0.<n>]`** indicates indirect GRF register indexing.
4. **Runtime `bool` Guard I-Cache Bloat:** A runtime-guarded branch (`if (enable_extra) { ... }`) inflates compiled ISA `9.4x` (`791` vs `84` lines) even when uniformly untaken (`enable_extra = 0`). On trivial 2-register loops the uniform branch skip costs only `+0.8%`, but in hot GEMM/attention kernels the dead path inflates live-range register pressure (pushing `128 -> 256 GRF` or spills) and evicts hot inner loops from the per-subslice instruction cache.

## Actionable Rule

1. Always apply **full** `#pragma unroll` (never partial `unroll(2)` / `unroll(4)` or `unroll(1)`) on every loop that indexes a thread-private register array (`acc[N]`, fragment arrays, quant tile buffers) so IGC performs complete SRA with **`0` `r[a0.*]` instructions**.
2. Specialize optional epilogues, activation modes, and debug/parity paths at compile time (`template <bool>` or `-D` macro variants) rather than runtime `bool` parameters inside hot inner loops.
3. Gate all compiled Xe binaries with `gpu_diag.py xe-isa-verify --expect zero_spill no_private_mem no_indirect_grf` and `gpu_diag.py xe-audit` (`AUDIT_XE_INDIRECT_GRF_ARRAY`).

## Verification & Falsifier

- Disassemble with `ocloc disasm` and run `gpu_diag.py xe-isa-verify --expect zero_spill no_private_mem no_indirect_grf --dump-dir <dir>`: must report `0` `r[a0.*]` indirect GRF ops on every hot kernel.
- Run `gpu_diag.py xe-audit --dump-dir <dir>`: `summary.indirect_grf_array` must be `0` (`AUDIT_XE_INDIRECT_GRF_ARRAY` absent from `diag_manifest.json`).
- **Falsifier:** A kernel with `send.ugm ... a0.0` binding-table descriptors and `0` `r[a0.*]` operands must pass `no_indirect_grf` with `0` false positives; if full `#pragma unroll` pushes a huge outer loop (`N >= 32`) into `spill_size > 0`, split the tile or move the array to vector-packed SLM (`uint4`) rather than keeping `r[a0.*]`.

## Pitfalls

- Trusting `.ze_info` `spill_size: 0` and `private_size: 0` as proof that private arrays were scalar-replaced into direct GRFs — IGC hides failed SRA behind `r[a0.*]` indirect GRF indexing at `5.9x-7.2x` cost.
- Assuming partial unroll (`opencl_unroll_hint(4)` on an 8-element array) avoids indirect indexing: IGC requires **complete** constant-index elimination (`unroll(8)` / full `#pragma unroll`) to eliminate `r[a0.*]`.

## Related Recipes

- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [pragma-unroll-sra-mlp-icache-rf-and-smem-rules](../cuda-microarch/pragma-unroll-sra-mlp-icache-rf-and-smem-rules.md)
