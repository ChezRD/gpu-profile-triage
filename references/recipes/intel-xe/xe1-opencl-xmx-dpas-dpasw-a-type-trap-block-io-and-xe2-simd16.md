---
id: xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16
op: gemm.projection
technique: opencl-xmx-dpasw-a-operand-width-local-block-io-and-xe1-xe2-portability
bottleneck: compute-bound
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, Xe1 SIMD8) & Battlemage (bmg-g21, Xe2 SIMD16, IGC 26.44)
regime: pure OpenCL 3.0 XMX kernels using `cl_intel_subgroup_matrix_multiply_accumulate`, `cl_intel_subgroup_split_matrix_multiply_accumulate`, and `cl_intel_subgroup_local_block_io`
verdict: WIN
effect: Pure OpenCL 3.0 exposes full `dpas`, `dpasw` (`split_matrix_mad_k32`), and `i4_i4`/`i8_i4` XMX (`365.10 TOPS` `i4_i4`, `200.4 TOPS` `i8_i8`; `54.20 TOPS` end-to-end 0-spill 128-GRF INT8 GEMM = `13.98x` vs `dp4a` and `+8.8%` over `dpas.8x8` via `dpasw.8x8` + `intel_sub_group_block_read4/8` cutting SLM reads `32 -> 6`), while wrong A-operand width (`short8` on Xe1 SIMD8 or `int8` on Xe2 SIMD16) compiles with `Build succeeded.` and silently drops `dpas` (`dpas=0`).
model-scope: any OpenCL XMX GEMM, MoE projection, or quantized linear kernel targeting Intel Xe1 (DG2) and Xe2 (Battlemage/Lunar Lake)
preconditions: OpenCL kernel calls `intel_sub_group_*_matrix_mad_*` or `split_matrix_mad_*` with `intel_reqd_sub_group_size` and SLM staging
failure-modes: silent `dpas=0` miscompile with `Build succeeded.` when passing `short8` A-operand on Xe1 SIMD8 (`f16`/`bf16`/`i8`) or `int8` A-operand on Xe2 SIMD16 (`i8`); compile failure (`-11`) on `bmg-g21` from `intel_reqd_sub_group_size(8)`; `4x` excess scalar SLM sends without `intel_sub_group_block_read8`; `ZE_RESULT_ERROR_DEVICE_LOST` hang when chaining 8x `dpas.8x2` `{Atomic}` ops with `block_read2` on IGC 26.44
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, Xe1 `SIMD8`, OpenCL 3.0 NEO / IGC `26.44`, `DMESG_DELTA=0` on all clean runs)** and cross-compiled to **Battlemage (`bmg-g21`, Xe2 `SIMD16`)** via `ocloc`:

### 1. Silent `dpas=0` A-Operand Width Trap (`acm-g10` Xe1 vs `bmg-g21` Xe2)
| Target Arch & Required SG Size | OpenCL Builtin | A-Operand Type | `ocloc` Result | Disassembled `dpas` |
|---|---|---|---|---|
| `acm-g10` (`SIMD8`) | `f16_f16` / `bf16_bf16_matrix_mad_k16` | **`short8` (WRONG)** | `Build succeeded.` | **`dpas=0` (SILENTLY DROPPED!)** |
| `acm-g10` (`SIMD8`) | `f16_f16` / `bf16_bf16_matrix_mad_k16` | **`int8` (RIGHT)** | `Build succeeded.` | `dpas.8x8 (8\|M0) :hf/:bf` |
| `acm-g10` (`SIMD8`) | `i8_i8` / `i8_i8_split_matrix_mad_k32` | `int8` / `int4` | `Build succeeded.` | `dpas.8x8` / `dpasw.8x8 (8\|M0) :b` |
| `acm-g10` (`SIMD8`) | `i4_i4_matrix_mad_k64` / `i8_i4_k32` | `int8` (`s4_s4` invalid!) | `Build succeeded.` | `dpas.8x8 (8\|M0) :s4 :s4` / `:s4 :b` |
| `bmg-g21` (`SIMD16`) | `f16_f16` / `bf16_bf16_matrix_mad_k16` | **`short8` (RIGHT)** | `Build succeeded.` | `dpas.8x8 (16\|M0) :hf/:bf` |
| `bmg-g21` (`SIMD16`) | `i8_i8_matrix_mad_k32` | **`int8` (WRONG)** | `Build succeeded.` | **`dpas=0` (SILENTLY DROPPED!)** |
| `bmg-g21` (`SIMD16`) | `i8_i8_matrix_mad_k32` | **`short8` (RIGHT)** | `Build succeeded.` | `dpas.8x8 (16\|M0) :b :b` |
| `bmg-g21` (`SIMD8` attr) | any XMX kernel | `intel_reqd_sub_group_size(8)` | **Compile error `-11`** | Unsupported on Xe2 |

### 2. Pure OpenCL INT8 GEMM (`M=1024, N=4096, K=2048 = 17.18 GOP`, `0 B` spill, `128-GRF`, `8 KiB` DB-SLM, `mism=0`)
| Kernel (`acm-g10`) | SLM Load ISA | Median Time | Throughput | Speedup vs `dp4a` |
|---|---|---|---|---|
| `k_gemm_dp4a` (`SIMD16`, `vload4`) | none | `4.430 ms` | `3.88 TOPS` | `1.00x` |
| `k_xmx_dpas_8x8` (`block_read8`) | `8x load.slm.d32x32t` (vs `32x d32` scalar) | `0.345 ms` | `49.83 TOPS` | **`12.85x`** (`mism=0`) |
| **`k_xmx_dpasw_8x8` (`split_matrix_mad_k32` + `block_read4`)** | **`6x load.slm.d32x32t`** | **`0.317 ms`** | **`54.20 TOPS`** | **`13.98x`** (`+8.8%` vs `dpas`, `mism=0`) |

1. **Why Wrong A-Operand Width Silently Emits `dpas=0`:** OpenCL `CTHeader.h` overloads the exact same builtin name (`intel_sub_group_*_matrix_mad_*`) for both `int8` (`8` lanes x `32` bits = `32 B`/row on Xe1 `SIMD8`) and `short8` (`16` lanes x `16` bits = `32 B`/row on Xe2 `SIMD16`). Passing the opposite generation's overload resolves cleanly in the Clang frontend (`Build succeeded.`), then fails to match the backend target's systolic intrinsic width and is **silently eliminated (`dpas=0`)**.
2. **Missing `intel_reqd_sub_group_size` Trap:** Omitting `__attribute__((intel_reqd_sub_group_size(8)))` on Xe1 lets IGC compile the kernel at `SIMD16` or `SIMD32`, breaking `get_sub_group_local_id()` 0..7 lane addressing. Always declare `intel_reqd_sub_group_size(8)` on Xe1 and `(16)` on Xe2 explicitly.
3. **Pure-OpenCL `dpasw` + `cl_intel_subgroup_local_block_io`:** `intel_sub_group_i8_i8_split_matrix_mad_k32(int4 a_half, int8 b, int8 c)` exposes native `dpasw.8x8` directly in OpenCL C without SYCL/ESIMD: pair even/odd subgroups along `N` (`half_a = (sg & 1) * 4`), load `int4` via `intel_sub_group_block_read4(&sA[...])` and `int8` via `intel_sub_group_block_read8(&sB[...])`. Local block IO replaces `32x load.slm.d32` scalar reads with `6x load.slm.d32x32t` (`5.3x` fewer SLM sends), cuts A-GRFs by `50%`, fits in `128-GRF` with `0 B` spill, and beats `dpas.8x8` by `+8.8%` (`54.20` vs `49.83 TOPS`).
4. **Low `rcount` (`dpas.8x1`/`8x2`) & IGC `26.44` Hang Hazard:** In synthetic peak loops `dpas.8x1..8x8` all sustain `182–218 TOPS` (`i4_i4` reaches `365.10 TOPS`, `i8_i4` `179.16 TOPS`), but in real SLM-tiled GEMMs splitting an 8-row tile into `8x` chained `dpas.8x2` `{Atomic}` ops with `intel_sub_group_block_read2` (`load.slm.d32x16t`) can trigger IGC `26.44` SWSB/scheduler hangs (`ZE_RESULT_ERROR_DEVICE_LOST`). Always use `dpas.8x8` / `dpasw.8x8` (`<= 4` chained ops per `{Atomic}` macro).
5. **OpenCL INT4 XMX Naming:** The OpenCL builtin uses `i4`/`u4` (`intel_sub_group_i4_i4_matrix_mad_k64`, `u4_u4_matrix_mad_k64`, `i8_i4_matrix_mad_k32`, `u8_i4_matrix_mad_k32`), **not** `s4` (`s4_s4` fails to compile).

## Actionable Rule

1. Always annotate every OpenCL XMX kernel with `__attribute__((intel_reqd_sub_group_size(8)))` on Xe1 (`int`/`int2`/`int4`/`int8` A-operand) or `(16)` on Xe2 (`short`/`short2`/`short4`/`short8` A-operand), and gate binaries with `gpu_diag.py xe-isa-verify --expect dpas zero_spill no_low_rcount_dpas no_opencl_xmx_scalar_slm`.
2. Use `cl_intel_subgroup_split_matrix_multiply_accumulate` (`split_matrix_mad_k32` -> `dpasw.8x8`, even/odd subgroup A-split) paired with `intel_sub_group_block_read4/8` (`load.slm.d32x32t`) and `vload4` global coalesced loads to stay in `128-GRF` with `0 B` spill.
3. Avoid `dpas.8x1`/`dpas.8x2` in tiled GEMMs (`AUDIT_XE_LOW_RCOUNT_DPAS`); keep `dpas.8x8`/`dpasw.8x8` with `<= 4` chained accumulators per macro.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <dir> --src-dir <src>`: must report `0` `OPENCL_XMX_MISSING_REQD_SG`, `0` `OPENCL_XMX_A_TYPE_MISMATCH`, `0` `AUDIT_XE_LOW_RCOUNT_DPAS`, `0` `AUDIT_XE_XMX_SCALAR_SLM`, and `dpas_kernels > 0`.
- Run `gpu_diag.py xe-isa-verify --expect dpas dpasw zero_spill no_low_rcount_dpas no_opencl_xmx_scalar_slm --dump-dir <dir>`.
- **Falsifier:** Small-`M` (`M <= 2`) decode kernels that intentionally invoke a single unchained `dpas.8x2` with `M=2` cannot pack 8 rows; verify `dp4a` vs `dpas.8x2` with `A/B/B/A` (`dp4a` usually wins for `M < 16`).

## Pitfalls

- Trusting `ocloc compile` `Build succeeded.` on OpenCL XMX kernels without verifying `dpas > 0` in `ocloc disasm` — wrong `short8`/`int8` A-operand width silently deletes every `dpas` instruction.
- Compiling `intel_reqd_sub_group_size(8)` OpenCL XMX kernels directly for Battlemage (`bmg-g21`) fails build (`-11`); guard subgroup size and A-operand type with `-DXE2_SIMD16`.
- Profiling `xe-hotspots` on `xe` KMD 7.0 without `ZET_ENABLE_METRICS=1` and `Device Timing Summary` / `Kernel Properties` fallback yields empty `kernels: []` (`0x78000004`).

## Related Recipes

- [xe1-opencl-dp4a-lowering-sat-free-auto-vec-and-swar-i4-unpack](xe1-opencl-dp4a-lowering-sat-free-auto-vec-and-swar-i4-unpack.md)
- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
