# `unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Live consumer Ada (`sm_89 @ 2535 MHz`) silicon probes across underutilized SM pipes and 32-bit SIMD/bit instructions reveal: behind `16-cyc` `IMMA`/`BMMA`, `4x HFMA2` (`8` FP16 FMAs) hides at `+4.2%..+6.4%` (`2.7x` cheaper than `4x FFMA`), `1x-2x tex2D` bilinear TMU hides at `+1.2%..+7.0%`, `tex1Dfetch<char4->float4>` performs `9,307 Gw/s` hardware `int8->FP32` dequant with `0` `I2F`/`PRMT`/`FFMA`, `ULDC` (`1.00x`) beats divergent `LDC` `16.16x`, while `POPC`/`CLZ`(`FLO`)/`BREV` physically share the `8-9 cyc` `MUFU`/`XU` pipe (colliding `+118%..+169%` with `MUFU.EX2`), `DFMA` (`1/64` rate) explodes `+392.6%` at `1/MMA`, and `__vminu4`/`__vmaxs4`/`__vadd4`/`__vavgu4`/`bfe.s32` are multi-instruction SASS emulations (`6.3-11.4 cyc/w`) unlike native 1-inst `VABSDIFF4`/`IDP.2A`/`IDP.4A`/`PRMT.RC8`/`PRMT.F4E`/`BMSK` (`2.1-2.6 cyc/w`).

## Mechanism & Measured Silicon Matrix (`sm_89 @ 2535 MHz`)

### 1. Underutilized SM Pipes Co-Issued Behind `16-cyc` `IMMA.16832` / `BMMA.168256`

| Co-Issued Pipe / Instruction | Measured Rate / Overhead (`sm_89`) | Physical Pipe & Resource Law | Optimal Use in Sub-5-Bit / Pure-INT / FP16 Kernels |
|---|---|---|---|
| **`HFMA2` (`FP16x2`, 2 ops/inst)** | `4x HFMA2`: **`+4.2%`** (`IMMA`), **`+6.4%`** (`BMMA`); `8x`: `+27.3%` | `2x` elements/inst and `2.7x` lower interference with `IMMA` than `4x FFMA` (`+11.5%`) | Per-group/per-channel `half2` scale+bias folds or 2-weight `LOP3(0x64006400)+HADD2` unpack inside `IMMA`/`BMMA` K-loops |
| **`TMU` `tex2D<float4>` (bilinear `TEX`)** | `1x TEX`: **`+1.6%`** (`IMMA`), **`+1.2%`** (`BMMA`); `2x TEX`: **`+7.0%`** | Dedicated texture/filter unit delivers `4-8` interpolated FP32 outputs per MMA with near-zero ALU burn | Non-linear activation / codebook / 2D LUT interpolation (`9-bit` `1.8` coord precision) overlapped with `IMMA`/`BMMA` |
| **`TMU` `tex1Dfetch<char4->float4>` (`TLD.SCR.LZ`)** | Solo: **`9,306.6 Gw/s`** (`95%` of `LDG+PRMT+FFMA` `9,769 Gw/s`), `1x` w/ `IMMA`: `+17.7%` | Hardware TMU `cudaReadModeNormalizedFloat` converts `4x int8 -> 4x FP32` (`[-1, 1]`) with **`0 I2F`, `0 PRMT`, `0 FFMA`** | Offloads `int8`/`int16` weight or KV dequant off saturated SM `INT`/`FMA`/`VQ_MUFU` pipes when L1-resident |
| **`ULDC` (warp-uniform `__constant__` -> `UR`)** | `4x ULDC`: **`1.00x`** (`0.219 ms`) vs `4x LDG`: `1.08x` vs divergent `4x LDC`: **`16.16x` slower** (`3.540 ms`) | Uniform Datapath (`ULDC` + `UIADD3` + `ULOP3`) uses `0` per-thread GPRs; divergent `LDC` serializes 32 lanes | Put warp-uniform scale tables, tile strides, and bitmasks in `__constant__`; NEVER index `__constant__` by lane |
| **`POPC` / `CLZ` (`FLO.U32`) / `BREV`** | Solo **`9.0-9.3 cyc/w`**; `2x EX2 + 2x {POPC,CLZ,BREV}` w/ `IMMA`: **`+118.4%..+169.1%`** | **TRAP:** Physically executed on the `XU`/`MUFU` pipe (`8-9 cyc/w`), sharing the `<= 2.0/MMA` budget with `MUFU.EX2/RCP/TANH`! | Never mix `__popc`/`__clz`/`__brev` into `MUFU`-saturated softmax/SiLU loops; use SWAR/INT or `BMMA.POPC` instead |
| **`DFMA` (`FP64`, `1/64` consumer rate)** | `1x DFMA / 1 IMMA`: **`+392.6%`** (`79.7 cyc/MMA`); `1x / 4 IMMA`: **`+19.1%`** | Single SM-shared FP64 unit stalls warps if density exceeds `~1 DFMA / 16-32 MMA` | Restrict FP64 strictly to low-frequency scalar accumulators (epilogue LSE, 128K RoPE phase, Kahan sums), never inner K-loops |

### 2. Real SASS Lowering of 32-Bit SIMD (`__v*4`) & Bit-Manipulation Ops (`sm_89`, `cuobjdump -sass`)

Do not trust PTX mnemonic names — inspect actual SASS lowering before adopting SIMD-in-32b intrinsics:

| PTX / CUDA Intrinsic | Real `sm_89` SASS Lowering | Measured `cyc/w` | Throughput | Verdict |
|---|---|---:|---:|---|
| `__dp4a` (`dp4a.u32.u32`) | **Native `1x IDP.4A.U8.U8`** | **`2.14`** | `5,167 Gops/s` | **WIN** (4x 8-bit MAC/inst) |
| `__vabsdiffu4` | **Native `1x VABSDIFF4.U8`** | **`2.27`** | `4,865 Gops/s` | **WIN** (4x uint8 `|a-b|`/inst; trellis/VQ distance) |
| `prmt.b32.rc8` | **Native `1x PRMT.RC8`** | **`2.28`** | `4,837 Gops/s` | **WIN** (1-op byte sign-extension `int8->int32`) |
| `bmsk.clamp.b32` | **Native `1x BMSK`** | **`2.34`** | `4,707 Gops/s` | **WIN** (1-op dynamic bitmask `(pos, width)`) |
| `__dp2a_lo` / `__dp2a_hi` | **Native `1x IDP.2A.LO.U16.U8`** | **`2.42`** | `4,550 Gops/s` | **WIN** (underused `16b x 8b` 2-way dot: `int16` scale/weight x `int8` act!) |
| `prmt.b32.f4e` / `.b4e` | **Native `1x PRMT.F4E`** | **`2.56`** | `4,314 Gops/s` | **WIN** (1-op cross-word byte extract for `3/5/6/7`-bit streams) |
| `__vavgu4` | Emulated `2x LOP3 + IMAD.IADD + SHF` | `6.30` | `1,750 Gops/s` | **ANTI** (4-inst SWAR expansion) |
| `__vadd4` | Emulated `3x LOP3 + IMAD.IADD` | `6.76` | `1,633 Gops/s` | **ANTI** (4-inst SWAR expansion) |
| `__popc` / `__clz` / `__brev` | `1x POPC` / `FLO.U32` / `BREV` on **`XU/MUFU`** | `9.02-9.32` | `1,184-1,224 Gops/s` | **CONDITIONAL** (`8-9c`, competes with `MUFU.EX2/RCP`!) |
| `__vminu4` / `__vmaxs4` | Emulated `3-4x LOP3 + IMAD.IADD + SHF + PRMT` | `10.82-11.38` | `970-1,020 Gops/s` | **ANTI** (`5x` slower than `VABSDIFF4`!) |
| `bfe.s32` (dynamic offset) | Emulated **`3x PRMT + SHF.R.S32.HI + SGXT`** | **`10.99`** | `1,004 Gops/s` | **ANTI** (5 SASS ops! Replace with `SHF + LOP3` or `PRMT.F4E` + `BMSK`) |

## Actionable Rule
1. **Use `HFMA2`, `TMU`, and `ULDC` before spilling onto `FFMA`/`LDC`:** Inside `IMMA`/`BMMA` K-loops, prefer `<= 4x HFMA2` (`+4.2%..+6.4%`) over `FFMA` (`+11.5%`), use `tex2D<float4>` (`+1.2%..+1.6%`) or `tex1Dfetch<char4->float4>` (`TLD.SCR.LZ`, `0` SM `I2F`/`PRMT`) when SM ALU/SFU pipes are saturated, and route warp-uniform tables through `ULDC` (never lane-divergent `LDC`).
2. **Treat `POPC`/`CLZ`/`BREV` as `MUFU` instructions:** Count them directly inside the `<= 2.0 XU/MMA` budget alongside `MUFU.EX2`/`RCP`/`RSQ`/`TANH`.
3. **Restrict consumer `FP64` (`DFMA`) to `<= 1 / 16-32 MMA`** (scalar epilogue reductions / long-context RoPE phase only).
4. **Use only native 1-inst 32-bit SIMD/bit ops (`IDP.4A`, `IDP.2A`, `VABSDIFF4`, `PRMT.{F4E,B4E,RC8}`, `BMSK`)** and ban emulated `__vminu4`/`__vmaxs4`/`__vadd4`/`__vavgu4` and dynamic `bfe.s32` in inner unpack loops.

## Verification & Falsifier
- Verify actual SASS lowering via `cuobjdump -sass <cubin>` (confirm `IDP.2A`/`VABSDIFF4`/`BMSK`/`PRMT.F4E`/`TLD.SCR.LZ`/`ULDC`, zero `LDC` bank-stalls, zero emulated `3x PRMT + SGXT` from `bfe.s32`).
- Falsifier: `tex1Dfetch<char4->float4>` normalized `[-1, 1]` maps `-128` and `-127` both to `-1.0f` (`max(v / 127.0f, -1.0f)` per CUDA texture spec) — exact for symmetric `[-127, +127]` quantized weights/KV, NOT bit-exact if `-128` carries distinct value `-128/127`.

## Related Recipes
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut](../gemm-quant/sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut.md)
- [texture-tmu-and-rt-core-ttu-offload-boundaries](texture-tmu-and-rt-core-ttu-offload-boundaries.md)
- [bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap](../pipeline-autonomy/bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap.md)
