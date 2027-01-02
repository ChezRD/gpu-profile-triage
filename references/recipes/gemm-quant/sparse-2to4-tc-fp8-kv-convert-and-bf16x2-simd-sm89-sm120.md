# `sparse-2to4-tc-fp8-kv-convert-and-bf16x2-simd-sm89-sm120`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Live `sm_89 @ 2535 MHz` silicon measurements establish exact throughput and traps across 2:4 sparse Tensor Cores, hardware FP8 KV conversion, and BF16x2/FP16x2 SIMD: `IMMA.SP.S8` (`349.9T` peak / `273.0T` w/ SMEM+E, `1.68x`) and `IMMA.SP.S4` (`699.5T` / `546.5T`, `1.69x`, 4:8 nibble-pair granularity) deliver real 1.68x wins, whereas `sm_89` rejects F16-acc sparse FP8 so `QMMA.SP.F32` (`175.0T` peak / `166.2T` w/ SMEM+E) only matches dense F16-acc `QMMA` (`174.4T` / `176.52T` ceiling, `0x` net gain over dense F16-acc; `1.99x` only vs dense F32-acc `87.9T`), FP8 hardware KV pack/unpack (`F2FP.F8`) beats INT8 `1.28x–1.58x`, `HMNMX2` beats scalar `1.32x` while `HSETP2+selp` regresses `0.36x`, and `sm_120a` supports native `LDG.256`/`STSM`/`OMMA.SF.SP` but rejects FP4 stochastic rounding `cvt.rs`.

## Mechanism & Measured Silicon Matrix (`sm_89 @ 2535 MHz` & `sm_120a` SASS)

### 1. 2:4 Structured Sparsity Tensor Cores (`mma.sp::ordered_metadata`, `136 CTAs x 256t`)

| MMA Format | Peak 4-Acc Reg ILP | Ratio vs Dense | With SMEM + Metadata `E` (`2x2` warp tile) | Ratio vs Dense (SMEM) | Verdict |
|---|---:|---:|---:|---:|---|
| **`IMMA.SP.16864.S8.S8`** | **`349.89 TOPS`** | `1.996x` (`175.31T`) | **`273.01 TOPS`** (`-22.0%`) | **`1.683x`** (`162.21T`) | **WIN** (real `1.68x` after metadata) |
| **`IMMA.SP.168128.S4.S4`** | **`699.48 TOPS`** | `1.996x` (`350.41T`) | **`546.48 TOPS`** (`-21.9%`) | **`1.685x`** (`324.32T`) | **WIN** (note: `s4` 2:4 is **8-bit pair / `4:8` nibble** granularity!) |
| `HMMA.SP.16832.F16` | `173.56 TFLOPS` | `1.992x` (`87.15T`) | `95.60 TFLOPS` (`-44.9%`) | `1.274x` (`75.04T`) | **CONDITIONAL** (`sm_89` dense `HMMA.16816.F16` ceiling is `88.26T`, sparse `176.52T`; SMEM/metadata bandwidth eats nearly half the 2x peak) |
| `QMMA.SP.16864.F32.E4M3` | `175.01 TFLOPS` | `1.990x` vs F32-acc (`87.94T`) | `166.18 TFLOPS` | `1.916x` vs F32-acc | **ANTI vs Dense F16-acc** (`sm_89` rejects sparse FP8 F16-acc; `QMMA.SP.F32` `175.01T` only ties dense `QMMA.16832.F16.E4M3` `174.36T` / `176.52T` ceiling while paying 2:4 pruning + metadata cost — wins `~1.9x` only when FP32 acc is strictly required) |

### 2. Hardware FP8 KV-Cache & Weight Conversion (`sm_89` `F2FP.F8`) vs INT8

| Path (`16M` DRAM & `16 KB` L1-resident) | Real SASS | L1 Compute (`Gelem/s`) | Speedup vs INT8 | DRAM (`16M` elems) |
|---|---|---:|---:|---|
| **FP8 quant** (`cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32`) | `F2FP.SATFINITE.{E4M3,E5M2}.F32.PACK_AB_MERGE_C` | **`2,522–2,525`** (`17.5c/4e`) | **`1.28x`** vs `magic+I2IP` (`1,964`), **`2.15x`** vs `F2I` (`1,171`) | `0.323 ms` (DRAM-sat ~`258 GB/s`) |
| **FP8 -> FP16x2 dequant** (`cvt.rn.f16x2.{e4m3x2,e5m2x2}`) | `F2FP.F16.{E4M3,E5M2}.UNPACK_B` | **`2,769–2,776`** (`15.9c/4e`) | **`1.37x`** vs INT8 `PRMT` (`2,022`), **`2.14x`** vs `I2F` (`1,300`) | **`0.214 ms` (`1.58x` vs INT8->FP32 `0.337 ms`)** |

### 3. BF16x2 / FP16x2 Non-TC SIMD Pipe (`sm_89`) & Blackwell `sm_120a` SASS Map
- **`HMNMX2` / `HMNMX2.BF16_V2`** (2-element `min`/`max`/clamp): **`1.32x`** (`6,977` vs `5,272 Gops/s` FP32).
- **`HFMA2` / `HFMA2.BF16_V2`**: non-TC peak runs near `1:1` with `FFMA` (`21.57` vs `19.14 TFLOPS` = `1.13x`), but a 4-op fused pipeline (`HSET2 + HMNMX2 + HFMA2.BF16_V2`) hits **`1.42x`** compute (`9,912` vs `6,985 Gops/s`) and **`1.99x`** DRAM (`0.283` vs `0.562 ms`).
- **Proven `ANTI` patterns:** `HSETP2 + selp.b16` regresses **`0.36x` (`-64%`)** due to `PRMT + SEL` scalarization; `HSET2 + LOP3` gated select (`g > 0 ? v : 0`) regresses **`0.67x`** vs `FSETP + FSEL`; `set.bf16x2` is rejected on `sm_89` (`sm_90+` only); `ptxas 13.5` on `sm_89` also rejects all four direct BF16<->FP8 conversions (`cvt.rn.bf16x2.{e4m3x2,e5m2x2}`, `cvt.rn.satfinite.{e4m3x2,e5m2x2}.bf16x2` — widen losslessly via `f16x2 -> f32 -> bf16x2`).
- **Verified `sm_89` (`CUDA 13.5`) `mma.sp` selector & metadata traps:** `sp_*_k64` (`s8`/`u8`/`fp8`) and `sp_*_k128` (`s4`/`u4`) only allow `psel == 0` (short `sp_*_k32`/`k64` allow `0..1`); `mma.sp m16n8k32.f32.f16` (both `.sp` and `::ordered_metadata`) with `psel = 2/3` **compiles cleanly under `ptxas 13.5` yet traps `cudaErrorIllegalInstruction (715)` on `sm_89`**; duplicate `{0,0}` 2:4 metadata executes silently (`sp_f16_k32=30.0f`, `sp_s8_k64=30`, `sp_s4_k128=21`) without trapping; TF32 `mma.sp` uses 1:2 sparse metadata with canonical nibbles `0x4`/`0xE` only; `mma.sp m16n8k32.{e4m3,e5m2}` is rejected by `ptxas 13.5` on `sm_89`.
- **Consumer Blackwell (`sm_120a`) verified SASS (`nvcc 13.5`):** native `ld.global.v8.b32` -> **`LDG.E.ENL2.256`**, `stmatrix.m8n8.x4` -> **`STSM.16.M88.4`**, `cvt.rn.satfinite.e2m1x2.f32` -> **`F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C`**, and native 2:4 sparse **`OMMA.SF.SP.168128`** (NVFP4/MXFP4) + `QMMA.SP.16864`. **TRAP:** `cvt.rs.satfinite.e2m1x4.f32` (hardware stochastic rounding FP4) is **rejected on `sm_120a`** (datacenter `sm_100a`/`sm_103a` only!).

## Actionable Rule
1. **Use 2:4 sparse `IMMA.SP.S8` / `IMMA.SP.S4` only when structured sparsity is real (`1.68x` end-to-end TC gain)**; on `sm_89`, NEVER use sparse FP8 (`QMMA.SP.F32` `175.0T` peak / `166.2T` w/ SMEM+E) when dense F16-acc `QMMA` (`174.4T` / `176.52T` ceiling) meets accuracy — 2:4 sparsity buys `0x` extra ceiling over dense F16-acc and only helps (`~1.9x`) when FP32 accumulation is mandatory.
2. **For FP8 KV-cache or FP8->FP16 activation pipelines on `sm_89+`, use native `cvt.rn.satfinite.e4m3x2` / `cvt.rn.f16x2.e4m3x2` (`F2FP.F8`)** — beats software bit-unpack and INT8 `PRMT` by `1.28x–1.58x`.
3. **In `FP16x2`/`BF16x2` elementwise epilogues, use `HMNMX2` and `HSET2+HFMA2`**, and ban `HSETP2 + selp.b16` (`0.36x`) and `HSET2+LOP3` selects (`0.67x`).
4. **Guard `cvt.rs` (stochastic rounding FP4) strictly to `sm_100a`/`sm_103a`** — never assume consumer `sm_120a` exposes datacenter `.rs` instructions.

## Verification & Falsifier
- Confirm `IMMA.SP`/`QMMA.SP`/`F2FP.SATFINITE.E4M3`/`HMNMX2`/`LDG.E.ENL2.256`/`STSM` via `cuobjdump -sass` (`0` mismatches vs FP64/CPU oracle).
- Falsifier: `IMMA.SP.168128.S4` enforces `2:4` sparsity at **8-bit pair (`4:8` nibble)** granularity, not arbitrary independent nibbles — mispacking metadata `E` silently corrupts dot products.

## Related Recipes
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](../cuda-microarch/consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement](blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement.md)
- [sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut](sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut.md)
