---
id: xe1-mesa-anv-brw-vs-igc2644-and-xe2-bmg-trap-matrix
op: e2e.verification
technique: xe-mesa-anv-brw-vs-igc2644-compiler-parity-and-xe2-bmg-g21-trap-scoping
bottleneck: kernel-selection
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, Mesa ANV 25.2.8 & IGC 26.44) & Battlemage Xe2 (bmg-g21, IGC 26.44)
regime: cross-backend Vulkan (Mesa ANV Brw) vs OpenCL/L0 (IGC 26.44) codegen comparison and Xe1 vs Xe2 (`bmg-g21`) trap scoping
verdict: CONDITIONAL
effect: Live `INTEL_DEBUG=cs` on Arc A750 (`Mesa ANV 25.2.8`) proves three major IGC `26.44` defects are **IGC-only** — Mesa Brw lowers `shared float atomicAdd` to **native `slm atomic_fadd` (`0` CAS)** vs IGC's `atomic_icas.slm`, lowers `tanh(0.5*x)` SiLU to **`25` insts / `3` `math`** (`1.5x` vs `exp2`) instead of IGC's `814` insts / `56` `math.*` (`7.01x` cliff), and lowers `int32*int32` to `2x mul :d :uw + add` (`0` `mach`); however, Mesa ANV `VK_KHR_cooperative_matrix` exposes only **4** symmetric `8x8` modes (`f16/bf16->f32`, `i8->i32`, `u8->u32`; no `i4`/`i2`/`mixed-sign`). Cross-compiling on **`bmg-g21` (Xe2)** proves `tanh` (`428` vs `39` insts), `abs_diff(uchar4)` (`68` insts), `__generic` SLM (`4 ugm / 2 slm`), `shfl` LUT (`2x r[a0.*]`), and SLM `atomic_icas` **all persist on Xe2 IGC `26.44`**, while `mad24` `mach` (`0` vs `1`) and phantom-null asymmetric `dpas` vanish on Xe2.
model-scope: any Vulkan (`anv`) or OpenCL/SYCL (`igc`) LLM inference engine targeting Intel Xe1 (Alchemist) and Xe2 (Battlemage) GPUs
preconditions: codebase compares Vulkan Mesa ANV vs OpenCL/Level Zero IGC codegen or targets both `acm-g10` (Xe1) and `bmg-g21` (Xe2)
failure-modes: misattributing IGC `26.44` compiler bugs (SLM `atomic_icas`, `7.01x` `tanh` bloat, `int32` `mach`) to Xe1 silicon when Mesa ANV proves hardware `slm atomic_fadd` and lean `tanh`/`mul` exist; assuming Vulkan `VK_KHR_cooperative_matrix` on ANV `25.2.8` exposes `INT4`/`INT2` or mixed-sign `dpas`; assuming Battlemage (`bmg-g21`) automatically fixes IGC `26.44` `tanh`, `abs_diff(uchar4)`, `shfl` LUT, `__generic` SLM, or SLM `atomic_icas` traps
---

## Hardware & Mathematical Mechanism

Live `INTEL_DEBUG=cs` disassembly on `Intel Arc A750 (acm-g10, Mesa ANV 25.2.8, Vulkan 1.4.318, 0 dmesg errors)` paired with `ocloc -device acm-g10` vs `-device bmg-g21` (`IGC 26.44`) separates hardware limits from compiler-specific traps:

| Pattern / Kernel | `acm-g10` IGC `26.44` (OCL/L0) | `acm-g10` Mesa ANV `25.2.8` (Vulkan Brw) | `bmg-g21` Xe2 IGC `26.44` | True Root Cause |
|---|---|---|---|---|
| **`tanh(0.5*x)` SiLU** vs `exp2+recip` | **`814` insts, `56` `math.*`** vs `66` / `16` | **`25` insts, `3` `math`** (`exp+inv`) vs `16` / `2` | **`428` insts, `28` `math.*`** vs `39` / `8` | **IGC bug (persists on Xe2!)** |
| **SLM `float` `atomicAdd`** | **`atomic_icas.slm` (`fadd=0`)** | **Native `slm atomic_fadd` (`0` CAS!)** | **`atomic_icas` (`fadd=0`)** | **IGC bug (persists on Xe2!)** |
| **`int32 * int32` / `mad24`** | `mach` (`acc0` emulation) | **`2x mul :d :uw + add` (`0` `mach`)** | **`0` `mach`** (`k_mad24_int`) | **Xe1 IGC lowering (fixed in Brw & Xe2)** |
| **XMX `dpas` Matrix Modes** | `f16/bf16/i8/u8/i4/u4/i2/u2` + mixed-sign + `dpasw` | **Only 4 modes (`8x8x16` `f16/bf16->f32`, `8x8x32` `i8/u8->i32`)** | `SIMD16` `dpas` + `tf32`/`hf`/`bf` acc (`0` `dpasw`) | **Vulkan ANV extension limit vs OCL/ESIMD** |
| **`abs_diff(uchar4)`** | `87` insts (`0` `sad2`) | N/A (SPIR-V) | **`68` insts (`0` `sad2`)** | **IGC scalarization (persists on Xe2!)** |
| **`__generic` ptr to `__local`** | `134` insts (`4 ugm / 4 slm`) | N/A (SPIR-V explicit storage class) | **`67` insts (`4 ugm / 2 slm`)** | **OpenCL/IGC (persists on Xe2!)** |
| **`sub_group_shuffle` 16-entry LUT** | `34` insts, **`2x r[a0.*]`** | — | `29` insts, **`2x r[a0.*]`** | **IGC indirect GRF (persists on Xe2!)** |
| **Asymmetric `i8_i4` phantom `null` `dpas`** | `8/40` phantom `rX null rX rX` (`-21%`) | N/A (no `i4` coop-mat) | **`0` phantom `null` `dpas`** | **Xe1-only IGC errata (fixed on Xe2)** |

1. **IGC `26.44` vs Mesa ANV `25.2.8` (Brw) Trade-Off on DG2:** Mesa ANV proves DG2 hardware natively supports `slm atomic_fadd`, clean `25`-instruction `tanh` SiLU (`exp+inv`), and `0`-`mach` `int32` multiplication (`2x mul :d :uw + add`). However, ANV `25.2.8` `VK_KHR_cooperative_matrix` exposes only `4` symmetric `8x8` modes (`f16/bf16 -> f32`, `i8 -> i32`, `u8 -> u32`) — lacking `INT4` (`436 TOPS`), `INT2`, mixed-sign `i8_u8` (Ozaki-I), and `dpasw` split-register tiles that OpenCL 3.0 / ESIMD expose.
2. **Xe1 vs Xe2 (`bmg-g21`) Gate Scoping:** Audit gates for `tanh` SiLU, `abs_diff(uchar4)`, `__generic` SLM pointers, `sub_group_shuffle` LUT `r[a0.*]`, and IGC SLM `atomic_icas` apply to **both Xe1 and Xe2** on IGC `26.44`. Only `asymmetric_wide_a_dpas` / `dummy_dpas_bloat` and `dpasw` (`split_matrix_mad`) are **Xe1-only**.

## Actionable Rule

1. **Use OpenCL 3.0 / ESIMD (Not Vulkan `VK_KHR_cooperative_matrix`) When `INT4`/`INT2`, Mixed-Sign Ozaki-I (`i8_u8`), or `dpasw` Are Required on DG2:** Mesa ANV `25.2.8` only exposes symmetric `f16/bf16/i8/u8` `8x8` cooperative matrices.
2. **Use `gpu_diag.py xe-audit --backend vulkan` With `INTEL_DEBUG=cs` Dumps:** Ensure ISA parsers match Mesa Brw space-delimited syntax (`math exp`, `sync nop`, `sync bar`, `slm MsgDesc: ( atomic_fadd`), not just IGC dot-delimited syntax (`math.exp`, `sync.nop`, `atomic_fadd.slm`).
3. **Keep `tanh`, `abs_diff(uchar4)`, `__generic` SLM, `shfl` LUT, and SLM `atomic_icas` Gates Enabled on Both `acm-g10` (Xe1) and `bmg-g21` (Xe2):** Cross-compilation proves IGC `26.44` still emits all five defects on Battlemage.

## Verification & Falsifier

- Run `INTEL_DEBUG=cs <vk_app>` and pass the dump to `gpu_diag.py xe-audit --backend vulkan --dump-dir <dir>` to verify `math`, `sync`, `dpas`, and `atomic_fadd` counts match Brw output.
- Run `gpu_diag.py xe-ocloc-matrix <kernel.cl> --archs acm-g10,bmg-g21` on new IGC upgrades to detect when `tanh` / `abs_diff(uchar4)` / SLM `atomic_icas` are finally fixed.
- **Falsifier:** Future Mesa ANV releases adding `VK_KHR_cooperative_matrix2` or `INT4` cooperative matrices, or future IGC releases fixing SLM `atomic_fadd` / `tanh`, shift the backend balance; re-verify live via `vulkaninfo` and `ocloc disasm`.

## Pitfalls

- Parsing Mesa ANV `INTEL_DEBUG=cs` logs with IGC-only regexes (`math\.`, `sync\.nop`, `atomic_fadd\.slm`) silently undercounts `math`, `sync`, and `atomic_fadd` ops as `0`.
- Disabling `AUDIT_XE_TANH_SILU_SLOWPATH`, `AUDIT_XE_ABS_DIFF_UCHAR4`, or `AUDIT_XE_ATOMIC_CAS_LOOP` when porting OpenCL kernels from Alchemist (`acm-g10`) to Battlemage (`bmg-g21`): IGC `26.44` reproduces all of them on Xe2.

## Related Recipes

- [xe1-tanh-silu-7x-trap-generic-slm-shfl-lut-and-xor-transpose](xe1-tanh-silu-7x-trap-generic-slm-shfl-lut-and-xor-transpose.md)
- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
- [xe1-atomic-fadd-nonftz-slm-cas-emul-noret-and-sg-moe-agg](xe1-atomic-fadd-nonftz-slm-cas-emul-noret-and-sg-moe-agg.md)
- [xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win](xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win.md)
