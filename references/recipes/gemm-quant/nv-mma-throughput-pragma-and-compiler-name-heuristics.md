---
id: nv-mma-throughput-pragma-and-compiler-name-heuristics
op: gemm.projection
bottleneck: scheduling
backend: cuda
verdict: CONDITIONAL
source: core
effect: Applying `#pragma nv_mma_throughput` (CUDA 13.x+, emitting PTX `.pragma "mma_throughput"`) activates the compiler's MMA-throughput scheduler without kernel-name hacks, accelerating SwapAB IMMA/IMMA.S4 kernels by +3.2% to +11.5% on sm_89 (`trellis_4b` +11.52%, `imma_s4/w4a4` +11.10% at 254.35 TOPS, `int8+fwht128` +5.61%, `lut16+fwht128` +3.73%), while regressing or spilling tight-register codecs (5/122 codegen kernels spilled 8-72 B; `int4_g128` -4.03%) unless ptxas-gated and A/B-ablated.
model-scope: any
preconditions: CUDA 13.x+ (`__CUDACC_VER_MAJOR__ >= 13`) compiling an MMA-heavy kernel (`IMMA`/`HMMA`/`BMMA`/`QMMA`/`WGMMA`/`OMMA`/`UTCMMA`) with zero spills and non-regressing occupancy after enabling `#pragma nv_mma_throughput`, verified by paired clock-locked A/B ablation.
failure-modes: Enabling unconditionally on register-tight kernels triggers new stack/local spills (`mxfp4` 40/72 B, `q4_0` 32/56 B, `w158a4` 24/60 B, `plain8_g32` 16/32 B, `mxfp4_prmt` 8/8 B) or +16 register jumps (`train_bwd`); applying to ALU/address-heavy kernels swaps `IMAD.WIDE` for extra `LEA`+`LEA.HI.X.SX32` pairs (-1.2% to -4.0%); relying on `"cutlass"` in kernel/file names is brittle and accidentally fires through anonymous-namespace filename mangling (`_GLOBAL__N__...cutlass_...`).
---

## Hardware & Mathematical Mechanism

Both `cicc` and `ptxas` contain undocumented MMA-scheduling fast paths originally keyed on the `"cutlass"` substring in the PTX `.entry` symbol name (verified in both CUDA 12.4 and CUDA 13.5 binaries), and in **CUDA 13.x+** exposed cleanly via **`#pragma nv_mma_throughput`**:

1. **Front-end to PTX lowering (`cudafe++` -> `cicc` -> `ptxas`):**
   - Placing `#pragma nv_mma_throughput` immediately before a `__global__` (or `extern "C" __global__`) definition compiles with zero warnings in CUDA 13.x, attaches the `nv_mma_throughput` function attribute in `cicc`, and emits `.pragma "mma_throughput";` inside the PTX `.entry { ... }` body.
   - In `cicc`, `nv_mma_throughput` (or `Function::getName().find("cutlass") != npos`) modifies `Memory Dependence Analysis` (`memdep`) and bypasses an IR optimization pass.
   - In `ptxas`, `.pragma "mma_throughput";` produces **bit-for-bit identical SASS** to renaming the kernel to contain `"cutlass"` (verified via isolated `ptxas` assembly of identical PTX).
   - On **CUDA 12.4**, `#pragma nv_mma_throughput` is not yet implemented (silently ignored with zero warnings; only the `"cutlass"` substring fires). Guarding with `#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)` keeps builds portable across CUDA 12.x and 13.x.

2. **SASS micro-architectural effect (`sm_80` / `sm_89` / `sm_100a` / `sm_120a`):**
   - **LDSM/IMMA interleaving:** On a `128x128x64` `IMMA.16832.S8` GEMM (`sm_89` at unlocked `~2620-2655 MHz` boost; at pinned `2535 MHz` the `sm_89` `IMMA.16832.S8` ceiling is `176.52 TOPS`, 296 SASS ops, 142 regs), plain scheduling front-loads 11 back-to-back `LDSM` loads before 28 consecutive `IMMA` instructions (`imma_stall = 232`, `0.782-0.793 ms` / `173.4-175.7 TOPS`). With `#pragma nv_mma_throughput`, `ptxas` interleaves `LDSM` and `IMMA` (`LDSM x8`, then alternating `IMMA`/`LDSM` + earlier `BAR`), cutting `imma_stall` to `218` and speeding up to **`0.755 ms` (`181.9-182.4 TOPS` at boost, `+4.4%`)**.
   - **FMA/TC pipe offload:** On 64-bit address arithmetic, `ptxas` shifts `IMAD.WIDE` (`4.0c` shared/heavy pipe) to pairs of `LEA` + `LEA.HI.X.SX32` (ALU pipe) and restructures register allocation — reducing total SASS ops by `-32..-368` on complex SwapAB decoders (`imma/trellis_4b` `-368 ops`, `imma/int8+fwht128_out` `IMAD.WIDE 26->6`), but increasing live register pressure on tight kernels.

3. **Verified live silicon sweep (122 codegen kernels on CUDA 13.5, pinned `2535 MHz` RTX 4060 Ti `sm_89`, `32L x 2048x4096x4096`):**
   - **Verified wins (`0 B` stack/spills, same CTA/SM occupancy):**
     - `imma/trellis_4b`: `23.780 -> 21.041 ms` (**`+11.52%`**, `128->128r`, `-368 ops`)
     - `imma_s4/w4a4`: `9.730 -> 8.650 ms` (**`+11.10%`**, **`254.35 TOPS`**, `122->126r`, `-96 ops`)
     - `imma/int8/fwht128_out`: `20.265 -> 19.128 ms` (**`+5.61%`**, `116->128r`, `IMAD.WIDE 26->6`)
     - `imma/lut16/fwht128_out`: `20.489 -> 19.725 ms` (**`+3.73%`**, `121->126r`, `IMAD.WIDE 27->9`)
     - `imma_s4/w2a4`: `9.180 -> 8.890 ms` (**`+3.16%`**, `245.48 TOPS`, `116->128r`, `-80 ops`)
   - **Verified regressions & spill traps (must reject automatically):**
     - 5/122 codegen kernels introduced new stack/local spills (`imma/mxfp4` `40/72 B`, `imma/q4_0` `32/56 B`, `imma_s4/w158a4` `24/60 B`, `imma/plain8_g32` `16/32 B`, `imma/mxfp4_prmt` `8/8 B`).
     - `imma/int4_g128`: `22.897 -> 23.819 ms` (`-4.03%`); `imma/lut16/plain`: `18.549 -> 18.773 ms` (`-1.21%`).
     - `train_bwd/*` jumped `112 -> 128` regs (`+112 ops`, `IMAD.WIDE 2->12`).

4. **Verified compiler-flag anti-traps for `#pragma nv_mma_throughput` spills (CUDA 13.5 `sm_89`):**
   - **`-Xptxas=--register-usage-level=0..3` worsens pragma spills:** On 4/5 spilling SwapAB kernels (`mxfp4` `40/72 -> 48/96 B`, `q4_0` `32/56 -> 48/96 B`, `plain8_g32` `16/32 -> 32/64 B`, `mxfp4_prmt` `8/8 -> 8/16 B`), lowering register-usage-level inhibits register-reuse/remat passes while levels `6..10` are `0`-diff. By contrast, on **non-pragma** kernels sitting `1..4` regs above an occupancy cliff, `--register-usage-level=2` can shave a few regs (`attn_verify/q8_verify`: `89 -> 86r`, `0 B` spill).
   - **`-Xptxas=-O2` and `-Xptxas=--Ofast-compile=min|mid` silently disable `nv_mma_throughput`:** They drop spills to `0 B` solely because the `-O3`-only `mma_throughput` pass is skipped (`prag_ptxO2 == base_O3`, `prag_Ofc_min == base_Ofc_min` by SASS hash).
   - **`-Xcicc -Xopt=...` / `-Xllc=...` (`-sched4reg`, `-remat-block`, `-do-licm=0`) are silent no-ops in release CUDA 13.5 (`0`-diff SASS):** Release `cicc` obfuscates internal LLVM `cl::opt` names; `-Xcicc -O1` breaks scalarization (`128 B` stack).
   - **`--anti-licm` (`pin_reg_anti_hoist`), `--allow-expensive-optimizations=false`, `--extra-device-vectorization`, and `--disable-optimizer-constants` are `0`-diff on these spills:** Pragma spills stem from `ptxas` fragment-interleaving live-range expansion, not SMEM-pointer LICM; cure via `#pragma unroll 1`/`2`, `UR` promotion, `stages 3->2` / `BN 128->64`, or dropping the pragma (`codegen --mma-throughput auto`).

5. **Other verified compiler name heuristics & internal pragmas (CUDA 12.4 & 13.5):**
   - **Anonymous-namespace filename leak:** Plain `cutlass_*.cu` filenames do **not** alter normal `__global__` symbols, **except** when a kernel lives inside `namespace { ... }` (NVCC mangles the filename into `_GLOBAL__N__<hash>_cutlass_*`, accidentally triggering the `"cutlass"` heuristic).
   - **CUB `SweepKernel` heuristic (`ptxas`, CUDA 12.4 & 13.5):** Kernels whose symbol contains `"cub"` AND any of `"sweepKernel"`, `"SweepKernel"`, `"KeyKernel"`, `"RegionKernel"` set internal instruction flag bit `0x100000` on global loads, hoisting `LDG.E.STRONG.GPU` (`ld.global.cg`) to the top of the schedule on `sm_70`, `sm_75`, `sm_80`, `sm_89`, and `sm_90`.
   - **Useful CUDA 13.x+ attributes/pragmas:** `__attribute__((nv_pure))` on `extern __device__` declarations enables CSE across `-rdc=true` calls (verified `2 -> 1` `call.uni` in PTX); `__attribute__((nv_inline_hint))` compiles cleanly on both 12.4 and 13.5; PTX `.pragma "used_bytes_mask"` and `"sw4166479"` are accepted in `ptxas`. By contrast, `#pragma nv_abi`, `__attribute__((nv_register_params))`, and `#pragma nvopt` are internal/disabled in release builds.

## Actionable Rule

1. **Never use `"cutlass"` or `"cub"+"SweepKernel"` in kernel or anonymous-namespace filenames as a scheduler hack.** Always use the explicit, version-guarded pragma on CUDA 13.x+:
   ```cpp
   #if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
   #pragma nv_mma_throughput
   #endif
   extern "C" __global__ __launch_bounds__(...) void k_gemm(...)
   ```
2. **Gate every adoption with `ptxas-matrix` + `audit` + clock-locked `ablate`:**
   - Reject immediately if `STACK > 0 B`, `spill > 0 B`, occupancy drops, or `IMAD.WIDE` rises.
   - Use `gpu_diag.py codegen --mma-throughput auto` (default for MMA ops) to automatically A/B-probe `ptxas` + `audit` and keep the pragma only when zero-spill, non-regressing occupancy, and static SASS improvements (`ops`/`IMAD.WIDE`/`regs`) hold — then confirm live wall-clock gain with `gpu_diag.py ablate`.
3. **Avoid blind application on non-MMA or register-tight kernels:** Only keep `#pragma nv_mma_throughput` on MMA-heavy kernels (or after proven ablation win), and annotate evaluated kernels where it regressed with `// MMA_THROUGHPUT_CHECKED(reason=ablation_regression|ptxas_spill, proof=<numeric >=20 chars>)` to silence `audit`/`hygiene` advisories.
4. For `-rdc=true` device libraries with repeated pure helper calls, test `__attribute__((nv_pure))` on `extern __device__` declarations and verify call deduplication in PTX.

## Verification & Falsifier

- **PTX check:** `nvcc -O3 -arch=sm_89 -ptx` emits `.pragma "mma_throughput";` inside the `.entry` body on CUDA 13.x and compiles with zero warnings on CUDA 12.4.
- **Zero-spill & occupancy gate:** `gpu_diag.py ptxas-matrix <file.cu> --archs sm_89` asserts `0 B` stack, `0` spills, `0` occupancy cliff vs baseline.
- **Silicon falsifier:** `gpu_diag.py ablate --champion "<with_pragma>" --variant base="<without_pragma>" --clocks <SM_MHZ> --iters 5 --strict` — revert the pragma whenever median latency regresses (e.g., `int4_g128` `-4.03%`).
