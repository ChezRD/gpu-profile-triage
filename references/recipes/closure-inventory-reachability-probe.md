---
id: closure-inventory-reachability-probe
op: e2e.pipeline
technique: runtime-binary-and-kernel-reachability-inventory
bottleneck: memory-capacity
hardware: NVIDIA GPU (CUDA, Linux host)
regime: fixed deployment target separating build-time, startup-only, steady-state, and unreached binary/JIT dependencies
verdict: WIN
effect: Classifies deployment closure by clean-process memory-map and eager kernel-launch reachability, isolating removable runtime-JIT toolchains (e.g., 373.2 MiB installed + 1.9 MiB cache, 4.16% of an 8.77 GiB non-weight footprint) for AOT cubin replacement without altering steady-state latency.
model-scope: any
preconditions: reproducible cold-start runtime process supporting boot, prefill, and decode steps; Linux `/proc/self/maps` inspection; GPU kernel profiler run in eager mode (outside graph replay)
failure-modes: classifying driver-loaded cubins (`cuModuleLoad`) as startup-only or unused because they do not appear as `.so` entries in `/proc/self/maps`; profiling inside captured CUDA graph replay (which collapses all kernels into an opaque `cudaGraphLaunch`); classifying dependencies by static imports alone without checking mapped shared objects and executed GPU kernels
---

## Hardware & Mathematical Mechanism

Runtime GPU stacks conflate four distinct dependency classes inside one package closure:
1. **Build-only (runtime JIT toolchains):** Compilers, assemblers, and build drivers (`nvcc`, `nvvm`, PTX/SASS assemblers, build executors) invoked solely on cold start to compile custom kernels inline. Their binaries are never mapped into steady-state execution.
2. **Startup-only:** Loader/configuration code and cubin unpackers executed once during model initialization.
3. **Steady-state:** Shared libraries actively mapped in `/proc/self/maps` during decode/prefill (including runtime libraries such as `libnvrtc`/`libnvjitlink` dynamically opened by vendor BLAS/math libraries) plus GPU cubins loaded into the CUDA driver via `cuModuleLoad`.
4. **Unreached:** Installed packages neither imported, mapped, nor invoked across all workload shapes.

Because a captured CUDA graph hides internal device kernels behind a single `cudaGraphLaunch` event, GPU kernel reachability must be recorded during **eager** execution (before graph capture), while host binary residency is snapshotted via `/proc/self/maps` across discrete lifecycle phases: `boot -> model load -> decode step -> batched prefill step`.

In a measured `sm_100` deployment (8.77 GiB non-weight closure), this classification proved that 373.2 MiB of runtime-JIT toolchain + 1.9 MiB JIT cache existed solely to compile four custom kernels at first decode, whereas `libnvrtc`/`libnvjitlink` remained genuinely mapped at steady state. Precompiling those four kernels AOT into hash-verified cubins removes the JIT toolchain cleanly while preserving byte-identical outputs.

## Actionable Rule

1. Spawn a clean child process to avoid inherited module/library state, and snapshot loaded modules and `/proc/self/maps` at each lifecycle boundary (`boot`, `init`, `decode`, `prefill`).
2. Capture launched device kernel names during **eager** warmup/execution (never during CUDA graph replay) using a CUDA profiler (`nsys` / CUPTI).
3. Classify every artifact deterministically: unmapped compiler toolchains -> `build-only`; mapped `.so` during steady decode -> `steady-state`; driver-loaded cubin data packages -> `steady-state` (verify via kernel launch trace, not `/proc/self/maps`).
4. Target `build-only` JIT seams first by precompiling target-architecture cubins AOT keyed by source/arch hash, then validate in an isolated rootfs with compilers removed.

## Verification & Falsifier

- Compare eager profiler kernel traces against `/proc/self/maps` to ensure every executed GPU kernel is accounted for by either a mapped `.so` or an explicit `cuModuleLoad` cubin asset.
- Falsify any removal candidate by running cold-start boot, prefill, and decode in an isolated environment where the removed toolchain binaries are absent; require byte-identical outputs and <=1% latency parity.

## Pitfalls

- `cuModuleLoad` loads GPU binaries through the CUDA driver without `dlopen`, so cubin data packages are invisible in `/proc/self/maps` even when executed every token.
- Removing a package from a dependency lockfile without proving isolated execution in a stripped environment does not validate removability.
- Profiling only one batch regime (e.g., $B=1$ decode) misses steady-state libraries/kernels dispatched exclusively during batched prefill.
