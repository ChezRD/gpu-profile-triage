# `nvrtc-pch-persistent-worker-for-fast-kernel-tuning`

- **Op:** `campaign.method`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replacing cold per-candidate `nvcc` spawns during multi-tile autotuning / Z3 candidate sweeps (`50-200+` template instantiations) with a persistent `nvrtc` worker process using CUDA 12.8+ Precompiled Headers (`--create-pch`/`--use-pch` + `nvrtcSetPCHHeapSize` retry on error `14`) and adjacent `libnvrtc-builtins.so` preloading cuts sweep compilation latency `3x-5x`.

## Mechanism & Math
During offline kernel autotuning or cross-tile search (`tune-batch`), every candidate typically shares 95%+ identical C++/CUDA headers (MMA wrappers, datatype definitions, SMEM pipelines) and differs only in 10–20 lines of template parameters `(BM, BN, BK, STAGES, WARPS)`. Spawning a fresh `nvcc` process per candidate re-parses the full header tree and forks `cicc`/`ptxas` every time.

CUDA `12.8+` exposes NVRTC Precompiled Header (PCH) APIs (`nvrtcGetPCHCreateStatus`, `nvrtcGetPCHHeapSizeRequired`, `nvrtcSetPCHHeapSize`) that compile the shared header prefix once into a `.pch` file and reuse it across all template variants inside a persistent worker process:
1. **Dynamic Symbol Probing:** Load `nvrtcGetPCHCreateStatus`, `nvrtcGetPCHHeapSizeRequired`, and `nvrtcSetPCHHeapSize` optionally via `dlsym` so builds remain compatible with older `< 12.8` toolkits.
2. **Automatic Heap-Exhaustion Retry:** If PCH creation returns error code `14` (`NVRTC_ERROR_PCH_CREATE_HEAP_EXHAUSTED`), query `nvrtcGetPCHHeapSizeRequired(&req)`, call `nvrtcSetPCHHeapSize(req)`, and retry automatically.
3. **`libnvrtc-builtins` Preload:** When loading `libnvrtc.so` from a non-system path without `RUNPATH`, query `nvrtcVersion(&major, &minor)` and `dlopen(lib_dir / "libnvrtc-builtins.so.<major>.<minor>", RTLD_NOW | RTLD_LOCAL)` before the first compile so NVRTC's internal `dlopen` resolves the matching toolkit version instead of failing or grabbing a mismatched system library.

## Actionable Rule
1. For offline autotuners compiling `>= 10` template variants of the same CUDA header stack, run a persistent stdin/stdout `nvrtc` worker with CUDA 12.8+ PCH (`--create-pch` / `--use-pch`) instead of shelling out to `nvcc` per candidate.
2. Keep production runtime AOT-compiled (`cubin` embedded/cached) — use NVRTC PCH strictly for offline forge/autotuning build throughput or warm JIT caches.

## Pitfalls & Falsifiers
- **PCH flag mismatch:** PCH files are invalidated if preprocessor defines (`-D...`), `-arch`, or `-std` flags differ between `--create-pch` and `--use-pch`; key the PCH cache path by `(arch, toolkit_version, sorted_base_flags, headers_sha256)`.
- **Mismatched `libnvrtc-builtins`:** Failing to preload `libnvrtc-builtins.so.<major>.<minor>` next to a bundled `libnvrtc.so` causes cryptic runtime compile failures when multiple CUDA versions exist on the host.
