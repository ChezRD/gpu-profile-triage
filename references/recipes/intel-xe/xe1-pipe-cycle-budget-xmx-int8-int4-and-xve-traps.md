---
id: xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps
op: gemm.projection
technique: xe1-xmx-xve-pipe-ceilings-esimd-dpasw-lut-soa-and-m-crossover
bottleneck: compute-bound
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 28 Xe-cores / 448 XVEs; re-measure Xe2 SIMD16)
regime: quantized GEMM/GEMV, codebook dequantization, activation layout, and Ozaki/CRT precision emulation on Xe1 (`slpc_ignore_eff_freq=1`, PL1 `2000 MHz` XMX vs `2350-2400 MHz` XVE)
verdict: WIN
effect: Calibrated Xe1 pipe ceilings (`dpas.s4 349T`, `dpasw.s8 170T` with `0.0%` XVE FPU co-issue penalty vs `XVE dp4a 5.7-17.5T`, `half2 24.2T`, `short2 23.5T`, `mach 4.88T`, `SFU 1.7T`), ESIMD wins (`dpasw -6.6%`, `u4xs8+t8x4 -9.2%`, `iselect` GRF-LUT `3.48x` vs `uint64_t >>`, `32 B`-aligned `Q8_1` SoA `+16.4%` BW), exact XVE-to-XMX crossover (`M_cross = 22-40`), and wave-collapse floors (`NTH >= 32`, `W >= 28` avoiding `1.77x` narrow-MoE stall).
model-scope: any quantized dense/MoE GEMM, GEMV, or emulated high-precision matmul targeting Intel Xe1 (SYCL ESIMD / OpenCL)
preconditions: kernel selects between XVE and XMX (`dpas`/`dpasw`), unpacks 2-8 bit quantized weights/codebooks, formats quantized activations, or tiles narrow `N=512` MoE shapes on DG2
failure-modes: severe `10-30x` compute loss from SYCL `dot_acc` (`5.74T`) or `int32` `mach` (`4.88T`), `3.48x` slowdown from `uint64_t >>` LUTs, `1.77x` wave-collapse stall on `128x128` narrow MoE (`W=4 < 28`), and `990.6 vs 879.1 us` regression from 2-slice ESIMD on split-scale `Q6_K`
---

## Hardware & Mathematical Mechanism

Calibrated on Intel Arc A750 (`acm-g10` / DG2, `28` Xe-cores / `448` XVEs, `slpc_ignore_eff_freq=1`, `ocloc disasm` verified):

| Hardware Pipe / Kernel Pattern | Measured Throughput / Latency | Key Microarchitectural Mechanism |
|---|---|---|
| XMX `dpas.8x8` `FP16/BF16` (PL1 `2000 MHz`) | `86.8` peak / `79.0 TFLOPS` (4-acc) | Native `SIMD8`; `joint_matrix` exposes only `fp16/bf16/tf32/i8/u8` |
| XMX `dpas` / `dpasw` `INT8` (`8x8x32`) | `174.3 / 160.3` (`dpasw 174.0 / 169.8 TOPS`) | `dpasw` halves A-GRFs; `4x` FP32 `mad (4\|M0)`/dpas co-issues at **`0.0%` penalty** (`175.23 TOPS`) |
| XMX `s8xs4` / `s4xs4` / `s8xs2` / `s2xs2` | `170.2` / `349.1 (343.5)` / `171.3` / `349.9 TOPS` | Requires `esimd::xmx::dpas`/`dpasw` (`0.5x`/`0.25x` B-GRFs) |
| XVE `half2` / `short2` / `BFN3` / `Dual FMA+IADD` / `FP32 FMA` (`2.35-2.4 GHz`) | `24.23` / `23.51` / `21.19` / `16.24` / `13.11 T(FL)OPS` | `1.31-1.46 cyc/inst` (`BFN3 0.40 cyc`) |
| XVE Traps (`OCL dp4a` / `SYCL dot_acc` / `int32 mul+mach` / `SFU`) | `17.46` / `5.74` / `4.88` / `1.70 T(FL)OPS` | `dot_acc` `3x` behind OCL `dp4a`; `int32` mul lowers to `mul+mach` via `acc0` (`4.8x` slower than `short2`) |
| Full Quantized GEMM (`M=512, N=4096, K=2048`, `8.59 GOP`, `0 B` spill) | `Q8_0 dpasw 315.9 us` (`-6.6%`), `Q4_K u4xs8+t8x4 399.6 us` (`-9.2%`) | `iselect` GRF-LUT `519.6 us` beats `uint64_t >>` (`1,810.1 us`, **`3.48x`**) and scalar LUT (`909.8 us`); `Q6_K` prefers `joint_matrix FP16` (`879.1` vs `990.6 us`) |
| Activation `Q8_1` Layout (`40 B` AoS vs `32+4+4` SoA) | `213.7 -> 248.7 GB/s` (**`+16.4%`**) | `40 B` AoS breaks 16B alignment and doubles `mach` (`6 -> 3`) |

1. **Exact XVE-to-XMX Crossover (`M_cross`, `K=2048`, `NTH >= 32`):** `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` cross at **`M_cross ~= 22-24`** (`5.4-10.6x` XMX win at `M=512`); `Q8_0 (dpasw)` at **`M_cross ~= 34`** (`6.0x` at `M=512`); 3-bit 512-entry SLM-gather LUT (`IQ3_*`, `630.9 us` = `13.6 TOPS`, SLM-gather bound) at **`M_cross ~= 38-40`** (`3.7-7.3x` at `M=512`).
2. **Wave-Collapse Bounds:** Launching `128x128` tiles on narrow MoE matrices (`N=512, M=128` -> only `4` WGs on `28` Xe-cores) regresses **`1.77x`** (`177.2` vs `100.0 us` for `64x64`), and `NTH=8` stalls small-`M` XMX at `257-596 us`. Enforce **`NTH >= 32`** and **`W = ceil(M/BM) * ceil(N/BN) >= 28`**.
3. **Ozaki-2/3/CRT & Scaled-Integer (`ue8m7`) Ceilings:** Emulated high-precision GEMM ceilings on Xe1 are `Ozaki-2` (`3x dpasw s8`) `56.6T` (breaks when intra-block dynamic range `>= 2^9`), `Ozaki-3` (`6x s8`) `28.3T`, `Split-FP16` (`3x hf`) `26.3T`, `CRT S=8` (`FP32+`) `21.2T`, and `CRT S=16` (`FP64` without hardware `:df`) `10.6T`. Never emit `int32 % m` (`mach` `4.88T`) in CRT prep/epilogues; use `FP32 FMA` magic-bias (`12582912.0f`, `13.11T`) or `short2` (`23.51T`). Map `i16_ue8m7` states to `short2`; do not replace deep FP32 residual highways with `i8_ue8m7` without full-context KLD verification.

## Actionable Rule

1. Route quantized GEMMs with `M >= M_cross` (`24` for 4-6b, `34` for 8b, `40` for 3b LUT) to `ESIMD dpasw` (`s8xs8`) or `dpas` (`u4xs8 + flat+t8x4`), enforcing `NTH >= 32` and `W >= N_Xe_cores`; downshape `128x128 -> 64x64` or `32x64` when `W < 28`.
2. Fuse dequant scales and activations directly into the `dpas` loop (`<= 4` FP32 `mad` per `dpas.8x8` = free co-issue).
3. Store quantized activations in `32 B`-aligned SoA (`qs` separate from `d`/`s`), replace `uint64_t >>` LUTs with `esimd::simd<int8_t,16>::iselect`, and unpack `M=1..2` decode GEMV into `half2`/`short2` instead of SYCL `dot_acc` or `int32` `mach`.

## Verification & Falsifier

- Run `gpu_diag.py xe-isa-verify --expect zero_spill no_private_mem no_fp64 dpas simd8_xmx no_int32_mul_emul`.
- Verify `cos >= 0.99999` (or bit-exact `diff=0`) against FP32 reference and check `W >= N_Xe_cores` across both dense (`N=4096`) and MoE (`N=512`) shapes.
- **Falsifier:** On Xe2 (`bmg-g21`/`g31`), XMX widens to `SIMD16` and `M_cross` shifts; re-measure `M_cross` and PL1 clocks per generation.

## Pitfalls

- Applying `128x128` tiles blindly to narrow MoE matrices (`N=512`) causes severe wave underfill (`4` WGs on `28` Xe-cores = `1.77x` slowdown).
- Using `ESIMD 2-slice s8` on 16-element split-scale `Q6_K` is slower (`990.6` vs `879.1 us`) than `joint_matrix FP16 <8,4,2>` with `VNNI-tile`.
- Using `uint64_t >>` bit-shift LUTs or `static constexpr` dynamic-index tables explodes per-thread private/ALU overhead (`3.48x` slower than GRF `iselect`).

## Related Recipes

- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma](../cuda-microarch/consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma.md)
- [byte-perm-16entry-register-lut-and-packed-3bit-sign-fold](../gemm-quant/byte-perm-16entry-register-lut-and-packed-3bit-sign-fold.md)
