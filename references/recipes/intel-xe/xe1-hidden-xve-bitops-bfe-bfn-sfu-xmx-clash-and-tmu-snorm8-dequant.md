---
id: xe1-hidden-xve-bitops-bfe-bfn-sfu-xmx-clash-and-tmu-snorm8-dequant
op: gemm.quant
technique: xe1-native-bfe-bfi-bfrev-unpack-xmx-sfu-clash-and-tmu-snorm8-dequant
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XVEs, 28 TMUs, OpenCL 3.0 NEO / IGC 26.44)
regime: sub-byte quantized weight/KV unpacking (`Q3/Q5/Q6/K5V5`), fused XMX+XVE/TMU inner loops, and L3-hot INT8-to-FP32 dequantization on Intel Xe1
verdict: WIN
effect: Unlike CUDA `sm_89` (where `bfe.s32` emulates 5 ops and `BREV`/`POPC` share `MUFU`), Xe1 lowers dynamic `bitfield_extract_signed` (`bfe` `4.53 cyc`, `3,801 Gops/s`), `bfi` (`4.70 cyc`), `bfrev` (`4.65 cyc`), and `cbit`/`lzd` (`6.44 cyc`) to native fast ALU ops (`4x bfe/dpasw` costs only `+9.8%`); conversely, `SFU` (`math.exp2`) clashes with XMX `dpasw.8x8` (`+32.3%..+44.6%` even at `1x SFU/dpasw`), `abs_diff(uchar4)` scalarizes to `53.15 cyc` (`11.7x` slower), and TMU `CL_RGBA+CL_SNORM_INT8` dequantizes `4x int8 -> 4x FP32` with `0` `I2F` at `440.6 Gw/s` in L3 (`0.97x` LSC) and `+14.9%` behind `dpasw.8x8`.
model-scope: any quantized LLM GEMM, sub-byte KV-cache unpacker, or fused epilogue/dequant kernel targeting Intel Xe1 (OpenCL / SYCL)
preconditions: kernel unpacks 3/5/6-bit streams, computes bitmasks/popcount, interleaves math or texture reads inside `dpas`/`dpasw` loops, or dequantizes `int8` weights/KV to `FP32`
failure-modes: interleaving `native_exp2`/`native_rcp` (`math.*` SFU) inside Xe1 XMX `dpas`/`dpasw` loops causes `+32-45%` pipe contention (unlike CUDA's free `<=2 MUFU/MMA`); calling OpenCL `abs_diff(uchar4)` triggers massive 40-op scalarization (`53.15 cyc/SIMD16`, `11.7x` slowdown); using TMU `CL_SNORM_INT8` on cold DRAM (`0.82x` LSC) or when `-128` must remain distinct from `-127`
---

## Hardware & Mathematical Mechanism

Direct silicon microbenchmarks on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` expose major pipe-architecture inversions compared to NVIDIA Ada (`sm_89`):

### 1. Solo Hidden XVE Bit / Boolean / SIMD Ops (`7,168` SIMD16 threads, `512 x 64` ops)

| OpenCL Builtin / Pattern | Real `acm-g10` ISA Lowering | Solo Time | Throughput | `cyc/SIMD16/EU` | vs CUDA `sm_89` |
|---|---|---|---|---|---|
| **`bitfield_extract_signed(x, dyn, 5)`** | **1-op native `bfe`** (`64x`) | **`0.989 ms`** | **`3,801.2 Gops/s`** | **`4.53`** | **INVERTED!** CUDA `bfe.s32` = 5-op emul (`10.99 cyc/w`, `ANTI`) |
| **`bit_reverse(x)`** | **1-op native `bfrev`** (`64x`) | **`1.015 ms`** | **`3,701.8 Gops/s`** | **`4.65`** | **INVERTED!** CUDA `BREV` sits on `MUFU` (`9.32 cyc/w`) |
| **`bitfield_insert(a, b, dyn, 5)`** | Native `bfi1+bfi2` | **`1.026 ms`** | **`3,663.8 Gops/s`** | **`4.70`** | Native sub-byte KV/weight bit-packing (`K5V5`/`Q5`) |
| `bitfield_extract_signed(x, const, 5)` | **1-op native `bfe`** (`64x`) | `1.034 ms` | `3,633.6 Gops/s` | `4.73` | Same 1-op hardware pipe as dynamic offset |
| **`popcount(x)` / `clz(x)`** | **1-op `cbit` / `lzd`** (`64x`) | `1.408 / 1.417 ms` | `2,669.8 / 2,652.1 Gops/s` | `6.44 / 6.49` | **`1.44x` faster than Xe1 SFU** (NOT on SFU!) |
| 3-input `(a&b)\|(~a&c)` (`bfn`) | Native `bfn.0x..` (`183x` total) | `1.887 ms` | `1,991.2 Gops/s` (per 3-op chain) | `~3.0/bfn` | Xe1 equivalent of CUDA `LOP3` (arbitrary 3-input LUT) |
| `native_exp2(x)` (`SFU` baseline) | `math.exp` (`64x`) | `2.025 ms` | `1,856.0 Gops/s` | `9.27` | Dedicated Extended Math pipe |
| **`abs_diff(uchar4, uchar4)` (ANTI!)** | **Scalarized (`2,529` insts, `0` `sad2`!)** | **`11.612 ms`** | **`323.6 Gops/s`** | **`53.15`** | **INVERTED!** CUDA `__vabsdiffu4` = 1-op `VABSDIFF4` (`2.27 cyc`) |

### 2. Pipe Co-Issue Behind `dpasw.8x8` (`128-GRF`, `2x2` tile, `7,168` SIMD8 SGs, `512 x 32` ops)

| Co-Issued Ops per `dpasw.8x8` | Time | Slowdown vs Base | Achieved XMX | Physical Pipe Law |
|---|---|---|---|---|
| Baseline pure `dpasw.8x8` (`k_co_base`) | `2.240 ms` | `1.000x` | `214.76 TOPS` | `8` cycles/dpasw on XMX |
| **`+ 4x bfe` (dynamic signed 5-bit unpack)** | **`2.460 ms`** | **`1.098x` (`+9.8%`)** | **`195.53 TOPS`** | **Best sub-byte weight unpacker behind XMX!** |
| **`+ 1x TMU read_imagef<RGBA, SNORM_INT8>`** | **`2.575 ms`** | **`1.149x` (`+14.9%`)** | **`186.84 TOPS`** | **4x hardware `int8 -> FP32` + OOB clamp per `dpasw` with `0` `I2F`!** |
| `+ 4x popcount` (`cbit`) | `2.895 ms` | `1.292x` (`+29.2%`) | `166.17 TOPS` | Slower than `bfe`/`mad`; keep `<= 1-2` per `dpasw` |
| `+ 4x bfn` chains (`12` `bfn` ops/step) | `3.175 ms` | `1.417x` (`+41.7%`) | `151.53 TOPS` | Exceeds `8`-cycle XVE issue budget (`>8` ops/dpasw) |
| **`+ 1x / 2x / 4x SFU` (`native_exp2`)** | **`3.238 / 3.017 / 2.963 ms`** | **`1.446x / 1.347x / 1.323x`** | **`148.6 - 162.3 TOPS`** | **ANTI!** Xe1 `math.*` (SFU) clashes with XMX `dpasw` (`+32..45%` even for `1x`!) |
| `+ 2x SFU + 2x popcount` | `3.552 ms` | `1.586x` (`+58.6%`) | `135.42 TOPS` | Compound XMX+SFU+ALU issue contention |

### 3. TMU Hardware Dequant (`CL_RGBA + CL_SNORM_INT8 -> float4`) vs `LSC char4 + I2F`

- **Exact hardware mapping (`k_u3_tmu_snorm8_verify`):** `int8(-128) = -1.0000000`, `int8(-127) = -1.0000000`, `int8(-126) = -0.9921260`, `int8(127) = +1.0000000` (`max(q / 127.0f, -1.0f)` — exact for symmetric `[-127, +127]` quants, `0` XVE `I2F`/`PRMT`/`mad`!).
- **L3-hot (`4 MiB`, `1024x1024` RGBA8, `16` iters):** TMU `0.152 ms` (**`440.6 Gw/s`**) vs `LSC char4 + convert_float4` `0.148 ms` (`454.5 Gw/s`, **`0.97x`**) — matches LSC while freeing XVE completely (and hides behind `dpasw.8x8` at `+14.9%`).
- **DRAM-cold (`64 MiB`, `4096x4096` RGBA8):** TMU `0.461 ms` (`145.7 Gw/s`) vs LSC `0.377 ms` (`177.8 Gw/s`, **`0.82x`**) — linear `LSC` wins on pure cold DRAM streaming.

## Actionable Rule

1. **Use Native `bitfield_extract_signed` (`bfe`) and `bitfield_insert` (`bfi`) for Sub-Byte (`3/5/6`-bit) Quant Unpack/Pack on Xe1:** Unlike CUDA `sm_89`, dynamic `bfe` is a 1-op fast ALU instruction (`4.53 cyc`, `3,801 Gops/s`) that co-issues `4x` per `dpasw.8x8` at only `+9.8%`.
2. **Never Interleave `math.*` (`SFU`) Inside Xe1 XMX `dpas`/`dpasw` Loops:** Even `1x native_exp2`/`native_rcp` per `dpasw` degrades XMX by `+32..45%` (`AUDIT_XE_XMX_SFU_COISSUE_CLASH`); replace in-loop transcendentals with FP32 `mad` polynomials (`<= 8` FMA/`dpasw` = `1.001x` free in `128-GRF`) or move `math.*` outside the K-loop.
3. **Ban OpenCL `abs_diff(uchar4, uchar4)` on Xe1:** IGC `26.44` scalarizes it to `~40` ops (`53.15 cyc/SIMD16`, `AUDIT_XE_ABS_DIFF_UCHAR4`); use packed `dp4a` or `short2` arithmetic instead.
4. **Use TMU `CL_RGBA + CL_SNORM_INT8` Strictly for L3-Hot or XMX-Co-Issued Dequant (`[-127, +127]`):** Offloads `4x int8 -> 4x FP32` + 2D OOB clamping at `440.6 Gw/s` in L3 (`+14.9%` behind `dpasw.8x8`); keep cold DRAM streaming on coalesced `LSC uint4`.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <disasm> --src-dir <src>` and `gpu_diag.py xe-isa-verify --expect dpas no_xmx_sfu_clash`: assert `0` `AUDIT_XE_XMX_SFU_COISSUE_CLASH` (`dpas >= 8` with `math.* >= 4`) and `0` `AUDIT_XE_ABS_DIFF_UCHAR4`.
- Inspect `ocloc disasm` to confirm `bfe`/`bfi1`/`bfi2`/`bfrev`/`cbit` native lowering and `0` scalarized `abs_diff` chains.
- **Falsifier:** A single epilogue `math.inv` / `math.rsq` outside the XMX K-loop (`math_sfu_ops < 4`) does not stall the inner systolic loop and is exempted from `AUDIT_XE_XMX_SFU_COISSUE_CLASH`; TMU `CL_SNORM_INT8` is bit-exact only for symmetric `[-127, +127]` weights (maps `-128` to `-1.0f`).

## Pitfalls

- Porting CUDA's `<= 2 MUFU / IMMA` free-SFU rule directly to Xe1: on DG2 `math.*` competes directly with `dpasw.8x8` (`+44.6%` at `1x SFU/dpasw`), whereas `FP32 mad` (`<= 8/dpasw`) is completely free.
- Assuming OpenCL `abs_diff(uchar4)` maps to hardware `sad2` like CUDA `__vabsdiffu4 -> VABSDIFF4`: IGC `26.44` emits `~40` scalar instructions (`53.15 cyc`).
- Using TMU `CL_RGBA + CL_SNORM_INT8` for cold DRAM streaming GEMV where linear `LSC` is `1.22x` faster (`177.8` vs `145.7 Gw/s`).

## Related Recipes

- [xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee](xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [xe1-opencl-dp4a-lowering-sat-free-auto-vec-and-swar-i4-unpack](xe1-opencl-dp4a-lowering-sat-free-auto-vec-and-swar-i4-unpack.md)
- [unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality](../cuda-microarch/unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality.md)
