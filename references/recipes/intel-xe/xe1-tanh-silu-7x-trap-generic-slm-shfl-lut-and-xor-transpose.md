---
id: xe1-tanh-silu-7x-trap-generic-slm-shfl-lut-and-xor-transpose
op: epilogue.math
technique: xe1-exp2-silu-typed-slm-const-lut-xor-transpose-and-sg-scan
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XVEs, OpenCL 3.0 NEO / IGC 26.44)
regime: fused LLM epilogues (SiLU/SwiGLU), 16-entry quantized LUTs, generic vs typed SLM pointers, 2D float4 SLM transpose, WG prefix-sum, and L0 PIPE_CONTROL dispatch scaling
verdict: ANTI
effect: Porting CUDA/Metal epilogue & micro-kernel idioms blindly onto Xe1 causes severe inversions — `tanh(0.5*x)` SiLU bloats to `890` insts (`56` `math.*`) and regresses **`7.01x`** (`92.1` vs `645.7 Gelem/s` for `native_exp2+native_recip`; `half4` `exp2+recip` hits `730.7 Gelem/s` and `half4` ALU hits `2.12x` FP32), `__generic` SLM pointer indirection regresses **`1.92x`** (`145` vs `60` insts), `SIMD16` `sub_group_shuffle` 16-entry LUT regresses **`2.26x`** via `8x r[a0.*]` (`228` vs `515 Glookup/s` `__constant`), and `pad=+16` `float4` SLM transpose regresses **`2.48x`** vs `0 B` **`XOR-swizzle`** (`0.510` vs `0.206 ms`); meanwhile `sub_group_scan` beats Blelloch **`3.97x`** (`0.103` vs `0.409 ms`) and L0 `PIPE_CONTROL` stays flat (`+0.88 -> +0.52 us` up to `G=16384`).
model-scope: any LLM activation epilogue, 4-bit nonlinear codebook unpacker, SLM transpose/scan kernel, or multi-launch runtime targeting Intel Xe1
preconditions: OpenCL/SYCL kernel uses `tanh()` for SiLU/GELU, casts `__local` into generic pointers, indexes a 16-entry LUT with `sub_group_shuffle`, or pads 2D `float4` SLM tiles by `+8`/`+16` floats
failure-modes: `7.01x` SiLU slowdown from porting CUDA's `MUFU.TANH` lowering onto Xe1 (which has no hardware `math.tanh`), `2.26x` slowdown from `r[a0.*]` indirect GRF shuffles vs `__constant`/SLM LUTs, `1.92x` slowdown from runtime generic-pointer SLM/UGM branching, and `2.17-2.48x` 128-bit bank-conflict loss from `pad=0` or `pad=+16` on 32-bank SLM
---

## Hardware & Mathematical Mechanism

Direct silicon transfer probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` falsify four popular CUDA/Metal idioms and calibrate their Xe1 replacements:

| CUDA / Metal Idiom Tested on Xe1 | ISA Lowering (`ocloc disasm`) | Baseline vs Idiom | Ratio | Xe1 Verdict |
|---|---|---|---|---|
| **SiLU `0.5*x*(1+tanh(0.5*x))`** vs `native_exp2+native_recip` | `890` insts, **`56` `math.*`** vs `123` insts, `16` `math.*` | `0.729 ms` (`92.1`) vs **`0.104 ms` (`645.7 Gelem/s`)** | **`7.010x` SLOWER** | **ANTI** (no HW `math.tanh` on Xe1!) |
| **`half4` `native_exp2+native_recip` SiLU** & **`half4` FMA ALU** | `161` insts, `88` `:hf` ops | `0.092 ms` (`730.7 Gelem/s`) / `2,841` vs `1,343` ALU | **`+13.1%` / `2.116x`** | **WIN** (`half` ALU is `2.12x` FP32) |
| **`int8x4 -> half4` `0x6400` magic-sub** vs `convert_half4` | `100` vs `98` insts (`0/4096` mism) | `0.062` vs `0.063 ms` (`2,164` vs `2,135 Gelem/s`) | `0.987x` (parity) | **NEUTRAL** (Xe1 has no `VQ_MUFU` choke) |
| **16-entry LUT via `SIMD16` `sub_group_shuffle`** vs `__constant` / `SLM` | **`8x r[a0.*]`** indirect GRF vs `10` `ugm` / `9` `slm` | `0.589 ms` (`228`) vs **`0.260` (`515`) / `0.263 ms` (`510`)** | **`2.26x` SLOWER** | **ANTI** (use `__constant` or `SLM` LUT) |
| **OpenCL `__generic` ptr to `__local`** vs typed `__local` / `(ulong)->(__local*)` | **`145` insts (`6 slm + 6 ugm`)** vs `60` insts (`6 slm`) | `0.248 ms` vs **`0.129 ms`** (`uintptr` = `0.129 ms`) | **`1.92x` SLOWER** | **ANTI** (runtime address-space branch) |
| **`32x128` `float4` SLM Transpose:** `pad=0 / +4 / +8 / +16` vs **`XOR-swizzle`** | 32-bank 128-bit bank-conflict sweep | `0.446 / 0.255 / 0.295 / 0.510 ms` vs **`0.206 ms`** | **`2.17-2.48x` WIN** | **`XOR` beats `pad=+16` `2.48x` at `0 B` pad** |
| **256-elem WG Prefix-Sum:** `sub_group_scan` + 1-SG carry vs Blelloch | Hardware subgroup scan vs 16-barrier SLM tree | **`0.103 ms`** vs `0.409 ms` | **`3.97x` FASTER** | **WIN** |
| **Barrier stagger (`512` thr/XC):** `WGS=64/128` vs `WGS=256/512` | `8/4` vs `2/1` WGs/XC | **`0.039 / 0.040 ms`** vs `0.044 / 0.045 ms` | **`+15.4%`** | **WIN** (prefer `WGS=64..128`) |
| **By-val struct args (`64/256/512/1024 B`)** vs global ptr (`closed CL`) | Indirect-data GRF payload | `1.04 / 1.06 / 1.09 / 1.20 us` vs `1.04 us` | `+0.05 us <=512 B` | **WIN** (flat up to `512 B`) |
| **L0 `PIPE_CONTROL` (`AppendBarrier`)** vs `G_prod = 1..16384` | Closed CL `256` chained launches (`dep - indep`) | `+0.85..0.88 us` (`G<=112`) -> **`+0.52 us` (`G=4K..16K`)** | **Flat / shrinking** | **INVERSION vs Metal** (no wide-grid cliff!) |

1. **Why `tanh` Regresses `7.01x` and `sub_group_shuffle` LUT Regresses `2.26x`:** Unlike NVIDIA `sm_89` (`MUFU.TANH` and `PRMT`), Xe1 Extended Math lacks hardware `math.tanh` — IGC `26.44` expands `tanh()` into a multi-branch polynomial + `math.exp` + `math.inv` (`890` insts, `56` `math.*`), while `x * native_recip(1 + native_exp2(-x * LOG2E))` uses just `16` `math.*` ops (`123` insts). Similarly, dynamic-lane `sub_group_shuffle(val, nibble)` lowers to `r[a0.*]` indirect GRF indexing (`228 Glookup/s`), losing `2.26x` to `__constant` (`515 Glookup/s`) or SLM (`510 Glookup/s`) lookups.
2. **Why `__generic` SLM Stripping Hurts `1.92x` While `XOR-Swizzle` Beats `+16` Pad `2.48x`:** Passing `__local` pointers through generic helper parameters (`float*`) forces IGC to emit both `load.slm` and `load.ugm` guarded by runtime tag branches (`145` vs `60` insts). On DG2's 32-bank SLM, `float4` accesses stride 4 banks/thread, so `pad=+16` aliases directly onto the same banks (`0.510 ms`, worse than `pad=0` `0.446 ms`), whereas `0 B` `XOR-swizzle` (`col_f4 ^ (row & 7)`) eliminates all conflicts (`0.206 ms`) without risking pow2 SLM occupancy cliffs.

## Actionable Rule

1. **Ban `tanh()` in Xe1 SiLU/GELU Epilogues:** Always lower SiLU/Sigmoid with `native_exp2` + `native_recip` (`645.7 Gelem/s` FP32, `730.7 Gelem/s` `half4`), never CUDA's `0.5*x*(1 + tanh(0.5*x))` (`7.01x` slower).
2. **Keep `__local` Address Space Qualifiers Explicit on All Helpers and Use `XOR-Swizzle` + `sub_group_scan` in SLM:** Never route `__local` buffers through `__generic` pointers (`1.92x` slowdown), never pad `float4` SLM tiles by `+8`/`+16` floats (use `col_f4 ^ (row & 7)` for `2.48x` speedup at `0 B` extra SLM), and replace Blelloch scans with `sub_group_scan_inclusive_add` + 1-SG carry (`3.97x`).
3. **Use `__constant` or `SLM` for 16-Entry Nonlinear Quant LUTs (Not `sub_group_shuffle`):** Dynamic `sub_group_shuffle` LUTs trigger `r[a0.*]` (`2.26x` slower); use native `convert_half4` for `int8 -> half4` rather than `0x6400` magic-sub boilerplate (`0.987x`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src> --dump-dir <disasm>` and assert `0` `AUDIT_XE_TANH_SILU_SLOWPATH`, `0` `AUDIT_XE_GENERIC_PTR_SLM`, and `0` `AUDIT_XE_SHFL_LUT_INDIRECT`.
- Inspect `ocloc disasm` to verify `0` `r[a0.*]` indirect GRF lookups in LUT paths and `0` `load.ugm` duplicates in SLM helper loops.
- **Falsifier:** If exact IEEE `tanh()` accuracy is mandatory outside hot epilogues, annotate `// TANH_EXACT_OK`; on Xe2+ (`bmg-g21`), re-verify `sub_group_shuffle` and `tanh` lowering in `ocloc disasm`.

## Pitfalls

- Copying CUDA's `0.5f * x * (1.0f + tanhf(0.5f * x))` fast-SiLU recipe directly into OpenCL kernels on Intel Arc causes a silent `7.01x` epilogue bottleneck.
- Padding `32x128` `float4` SLM tiles by `+16` floats (trying to keep 64-byte alignment) actually increases 32-bank conflicts (`0.510 ms` vs `0.446 ms` unpadded and `0.206 ms` XOR-swizzled) while inflating SLM toward DG2's pow2 cliff.
- Assuming DG2 `PIPE_CONTROL` has Metal's super-linear wide-grid drain penalty (`12+ us` at `14K` WGs): DG2 stays at `+0.52..0.88 us` across `G=1..16384`, so aggressive kernel fusion should target DRAM traffic rather than imaginary barrier drains.

## Related Recipes

- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-pragma-unroll-sra-indirect-grf-and-runtime-branch-bloat](xe1-pragma-unroll-sra-indirect-grf-and-runtime-branch-bloat.md)
- [mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti](../epilogue-norm-math/mufu-tanh-silu-vs-f16x2-split-and-lg2-offload-anti.md)
- [sts128-fp32-tile-padding-trap-and-xor-swizzle](../cuda-microarch/sts128-fp32-tile-padding-trap-and-xor-swizzle.md)
- [dependent-dispatch-boundary-grows-with-grid](../metal/dependent-dispatch-boundary-grows-with-grid.md)
