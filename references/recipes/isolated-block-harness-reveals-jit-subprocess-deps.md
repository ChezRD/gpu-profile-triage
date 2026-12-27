---
id: isolated-block-harness-reveals-jit-subprocess-deps
op: e2e.pipeline
technique: process-level-dependency-block-harness
bottleneck: memory-capacity
hardware: NVIDIA sm_100 (Blackwell); general Linux GPU deployment hosts
regime: startup and deployment-footprint auditing of GPU runtimes with mixed AOT and header-JIT kernels
verdict: CONDITIONAL
effect: Clean-process /proc/self/maps + eager (non-graph) kernel-launch inventory isolates build-only vs steady-state GPU dependencies, but a process-level import/PATH/subprocess/dlopen block-and-boot harness is mandatory to prove removability — falsifying a 373.2 MiB reachability-probe claim down to 0 B actually removable when un-AOT'd ops still shell nvcc/ninja or dlopen an FFI loader at boot.
model-scope: any
preconditions: Static or dynamic reachability probes (loaded module lists + /proc/self/maps) claim a GPU JIT compiler toolchain can be stripped after AOT compilation
failure-modes: /proc/self/maps misses subprocess-invoked compilers (nvcc, ninja, IR compilers) that never map into the serving process address space; AOT-compiled binaries may still require a resident FFI module-loader shared library at startup; partial AOT coverage of a subset of ops leaves 0 B removable
---

## Hardware & Mathematical Mechanism
Auditing a deployment closure into `build-only` (runtime JIT compilers), `startup-only`, `steady-state` (mapped `.so` + `cuModuleLoad` cubins), and `unreached` requires two complementary stages — because in-process reachability (`/proc/self/maps` + eager non-graph kernel launch traces) alone has three OS-level blind spots:
1. **CUDA Graph & `cuModuleLoad` opacity:** Captured CUDA graphs collapse all device kernels into one `cudaGraphLaunch` (so kernel reachability must be recorded during **eager** boot/prefill/decode), and driver-loaded cubins (`cuModuleLoad`) never appear in `/proc/self/maps` even when executed every token.
2. **Subprocess-invoked compiler toolchains:** Header-JIT kernel systems invoke compiler drivers and build tools (`nvcc --version`, `ninja`, PTX/IR compilers) via `fork`/`execve` child processes. Because those binaries execute in transient child address spaces, their shared objects never appear in the serving process's `/proc/self/maps`—even when invoked unconditionally on every warm-cache boot to probe compiler flags or regenerate build files.
3. **Resident FFI loader coupling:** Even when kernels are pre-compiled ahead-of-time (AOT), a co-resident kernel library may load *all* compiled modules (both AOT and JIT) through a shared FFI loader library (`lib*_ffi.so`), making that loader a hard runtime dependency despite being misclassified as "startup-only."

In a concrete `sm_100` serving audit claiming `373.2 MiB` removable after AOT-compiling four fused kernels, all four target kernels ran cleanly in isolation under a full toolchain block—yet booting the full serving path failed sequentially on: (a) a co-resident activation kernel shelling `nvcc`, (b) a 5th un-AOT'd fused QK-norm/RoPE/KV-store op invoking inline compilation, (c) a rotary kernel invoking `nvcc`, and (d) the attention backend `dlopen`-ing the FFI loader library. Actual removable footprint was `0 B` until every resident JIT consumer was eliminated.

## Actionable Rule
1. Never claim deployment-footprint bytes as removable based solely on `/proc/self/maps` or in-process import snapshots.
2. Construct a non-destructive, process-local **block-and-boot harness** before stripping any toolchain component, combining:
   - import interception raising load errors on blocked build/FFI modules,
   - `PATH` shadowing replacing compiler/build executables (`nvcc`, `ninja`) with failing stubs, and
   - process-level audit hooks intercepting `subprocess`/`execve` and `dlopen` (catching absolute-path invocations that bypass `PATH`).
3. Boot the **complete serving path** (prefill + decode) under the block harness. Treat every failure traceback as the next real consumer to AOT-compile or replace; count bytes as removable only once full serving boots and passes parity under the active block.

## Verification & Falsifier
- Execute full startup + prefill + decode warmup under the active import/PATH/`exec`/`dlopen` block harness with a fresh temporary cache directory.
- Falsifier: any single `exec` of `nvcc`/build tools or `dlopen` of a blocked FFI loader proves the claimed bytes are NOT removable.

## Pitfalls
- Passing isolated unit tests for AOT-compiled ops proves nothing about full-pipeline toolchain independence if another resident library still triggers JIT on boot.
- Never delete shared environment directories during probing—build tools often share `bin/` directories with core runtime executables; always use process-local `PATH` shadows and audit hooks.
