# `texture-tmu-and-rt-core-ttu-offload-boundaries`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** On `sm_89`, L1-resident `tex2D` (`TEX`) hardware bilinear filtering hits `231.57 Gsamp/s` (`1.05x` over 4-tap `LDG+FFMA`, eliminating ~14 bounds/interp ops) and overlaps `4x FFMA` at only `+4.5%` overhead, but is capped at **9-bit (`1.8` fixed-point) precision (`max_abs = 0.001945 ~ 2^-9`)**; RT Cores (`TTU`, absent on `sm_80`/`sm_90`/`sm_100` DC GPUs) pay off strictly for amortized high-query spatial/kNN/BVH lookups, never 1D DP or per-step rebuilds.

## Mechanism & Math
Consumer and workstation NVIDIA GPUs include two fixed-function lookup/traversal engines inside/adjacent to the SM that remain completely idle in standard CUDA compute kernels:
1. **Texture Mapping Unit (`TMU` — `TEX`, `TLD`, `TLD4`):**
   - Executes 1D/2D/3D hardware address clamping/wrapping (`cudaAddressModeClamp`/`Border`/`Wrap`, zero branch overhead) and bilinear/trilinear interpolation (`cudaFilterModeLinear`) in dedicated L1TEX filtering hardware while the SM's FP32/INT/TC pipes execute in parallel.
   - **Hard precision ceiling (`1.8` 9-bit fixed-point weights):** TMU interpolation weights are quantized to 8 fractional bits (`1/256` step -> worst-case error `1/512 = 0.001953`). Measured directly on `sm_89`: **`max_abs = 0.001945` (`1/514.0`), `mean = 0.000977`**.
   - **L1TEX / `MIO2RF` contention boundary:** `TLD` (unfiltered `tex1Dfetch`) and `TEX` still return data through `L1TEX -> MIO2RF`. In 1D `LDS`-saturated DP/Viterbi loops (no interpolation, no 2D spatial locality), replacing `LDG`/`LDS` with `TLD` buys zero extra bandwidth and still contends on `MIO2RF`. Conversely, when mixing `TEX` with heavy SM arithmetic (`4x FFMA` per `TEX`), TMU filtering overlaps `>95%` (`+4.5%` wall-time overhead on `sm_89`!).
   - **`TLD4` (`tex2Dgather`):** Fetches 4 neighboring scalar texels into a `float4` in one instruction (`152.26 Gsamp/s` = `609 Gfloats/s` on `sm_89`) when you need full FP32 software interpolation weights without 4 separate `LDG` address calculations.
2. **Ray Tracing Cores (`TTU` — `TTUOPEN`/`TTUST`/`TTUGO`/`TTULD`/`TTUCLOSE`, OptiX):**
   - Fixed-function BVH tree traversal and ray-AABB/triangle intersection engine available on **`sm_75`, `sm_86`, `sm_89`, `sm_120`** (GeForce / RTX Workstation / L40S), and **physically omitted on datacenter `sm_80` (A100), `sm_90` (H100), and `sm_100` (B200)**!
   - Non-graphics offload wins (e.g., *RTNN*, *Arkade*, spatial/point-cloud k-NN, radius search, point-in-mesh, database range joins): encode data points/intervals as tiny AABBs/triangles in a static BVH and cast zero-length or probe rays so `TTU` executes irregular pointer-chasing tree traversal off-SM.
   - **Break-even & SAME-SM vs Cross-Context concurrency law (live `sm_89` Vulkan `VK_KHR_ray_query` + `VK_KHR_cooperative_matrix` proof):**
     - **BVH build vs trace:** BVH construction runs `O(N log N)` on SMs (`0.414 ms` for `4K`, `0.722 ms` for `32K`, `1.394 ms` for `128K` primitives), while hardware `TTU` traversal reaches `4.24 / 1.13 / 0.535 Grays/s` (`0.24 / 0.88 / 1.87 ns/ray`).
     - **CRITICAL SAME-SM DISCOVERY (`100%` Tensor Core + RT Core overlap!):** Running Vulkan `TTU` and CUDA `IMMA` in **two separate processes/contexts** time-slices the GPU (`0.333 + 0.651 = 0.984`, `0%` overlap). Running them **inside the SAME context / SAME shader** (`GL_EXT_ray_query` + `GL_KHR_cooperative_matrix` `IMMA.16832.S8`, or OptiX + CUDA `mma.sync`) yields **~100% free overlap**: `TTU` solo `5.542 ms` + `IMMA.S8` solo `4.057 ms` (`9.60 ms` serial) finishes in **`5.449 ms` (`-43.2%`, `-1.7%` vs `max`)** via warp-specialization (even warps = `TTU`, odd warps = `IMMA.S8` on the same SM) and **`5.629 ms` (`-41.4%`, `+1.6%` vs `max`)** intra-warp!
     - **Practical LLM/VQ boundary:** `TTU` is strictly 3D (`ray-AABB` / `ray-triangle`), and `0.72–1.39 ms` BVH builds exceed an entire 1-bit `BMMA` KV scan — so `TTU + IMMA` co-execution wins **only on static or rarely-rebuilt 3D indices** (e.g., 3D Product-Quantization / VQ sub-codebooks, spatial ANN, static corpus indices amortized over `>= 10^5–10^6` queries per build), never per-token dynamic KV rebuilds.

## Actionable Rule
1. **Use `TEX` (`tex2D`/`tex3D` `cudaFilterModeLinear`)** for 2D/3D LUTs, neural hash-grids/feature planes, image resampling, and coarse quantized activation tables where `<= 2e-3` (`9-bit`) interpolation error is acceptable and SM FP32/TC pipes are busy.
2. **Use `TLD4` (`tex2Dgather`)** when you want 2D hardware clamping + 4-neighbor fetch in 1 instruction with **full FP32** software interpolation precision.
3. **Do NOT use `TLD` (`tex1Dfetch`)** hoping to bypass `MIO2RF` in 1D DP/GEMV kernels — use aligned `LDG.E.128` (`__ldg`) + SMEM/register staging instead.
4. **Gate any `TTU` / OptiX compute offload** on (a) runtime check for RT-core presence (fallback path for `sm_80`/`sm_90`/`sm_100` DC GPUs) and (b) `t_bvh_build + t_ttu_queries < t_sm_kernel` (static/amortized index only).

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `136 CTAs x 256t`, `64x64` L1-resident float texture) silicon proof:**
  - `TEX` (`tex2D` bilinear): **`231.57 Gsamp/s`** (`0.6158 ms`) vs manual 4-tap `LDG + 3xFFMA`: `220.80 Gsamp/s` (`0.6459 ms`, **`1.05x`** while deleting ~14 clamp/interp ALU ops).
  - `TLD4` (`tex2Dgather`): **`152.26 Gsamp/s`** (`0.9366 ms`, 4 floats/sample).
  - Loop-variant co-issue: `TEX` alone `0.5592 ms` vs `TEX + 4xFFMA` `0.5845 ms` (**`+4.5%`** -> 95%+ SM FP32 overlap!), `TEX + 1xLDS` `0.5616 ms` (`+0.4%`, hidden inside TMU latency when `LDS` is not saturated).
  - Exact TMU `1.8` fixed-point ramp error (`65,536` points): **`max_abs = 0.001945` (`1 / 514.0`)**, `mean = 0.000977`.
  - **Live Vulkan `VK_KHR_ray_query` (`TTU`) scaling (`sm_89 @ 2535 MHz`, `4.19M` rays/dispatch):**
    - `4,096` prims (`BLAS = 285.2 KB`): build **`0.414 ms`**, trace `0.989 ms` (**`4.241 Grays/s`**, `0.24 ns/ray`).
    - `32,768` prims (`BLAS = 2.24 MB`): build **`0.722 ms`**, trace `3.705 ms` (**`1.132 Grays/s`**, `0.88 ns/ray`).
    - `131,072` prims (`BLAS = 8.96 MB`): build **`1.394 ms`**, trace `7.847 ms` (**`0.535 Grays/s`**, `1.87 ns/ray`).
  - **Same-SM `TTU` + `IMMA.16832.S8` (`VK_KHR_ray_query` + `VK_KHR_cooperative_matrix`, 1 shader, `sm_89 @ 2535 MHz`):**
    - `TTU` solo (`4.19M` rays, `32K` prims): `5.542 ms`; `IMMA.S8` solo: `4.057 ms` (serial sum `9.60 ms`); `FFMA` solo: `1.035 ms`.
    - **`TTU + IMMA.S8` warp-specialized (even warps `TTU`, odd warps `IMMA.S8`):** **`5.449 ms`** (**`-43.2%`** vs sum, **`-1.7%`** vs `max` -> `~100%` free RT+Tensor overlap!).
    - **`TTU + IMMA.S8` intra-warp interleaved:** **`5.629 ms`** (**`-41.4%`** vs sum, **`+1.6%`** vs `max`).
    - **`TTU + FFMA` intra-warp / warp-specialized:** `5.917 ms` (`-10.0%` vs sum) / `6.635 ms` (`-0.9%` — ALU/ray-gen contention).
  - **Cross-context contrast (separate Vulkan process + CUDA process, `165 W` TDP, unpinned):** Solo `RT` `3.429 ms` (`1.223 Grays/s`, `64.5 W`) & Solo `IMMA` `162.80 TOPS` (`84.3 W`) -> Concurrent `RT` slows `3.00x` (`10.293 ms`, `0.407 Grays/s`) and `IMMA` drops `-34.9%` (`106.05 TOPS`, `87.5 W`, `2535 MHz` — `0 MHz` TDP throttle, pure cross-context GPU time-slicing: `0.333 + 0.651 = 0.984`). **Always co-locate `TTU` and `MMA` inside the same context/kernel!**
- **Falsifier:** If your kernel requires `< 1e-4` interpolation accuracy (e.g., FP32 softmax/RoPE) or is DRAM-bandwidth-bound on 1D contiguous arrays, `TEX` gives `0%` speedup or fails parity.

## Pitfalls
- Forgetting the `0.5` texel-center coordinate offset (`u = (x + 0.5f) / W`) in normalized `tex2D` lookups shifts every bilinear sample by half a cell.
- Deploying a `TTU`/OptiX-only kernel without an SM fallback breaks completely on A100/H100/B200 datacenter GPUs that lack RT Cores.
