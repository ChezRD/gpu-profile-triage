---
id: isolated-block-harness-reveals-jit-subprocess-deps
op: e2e.pipeline
technique: process-level-dependency-block-harness
bottleneck: memory-capacity
hardware: NVIDIA sm_100 (Blackwell); general Linux GPU deployment hosts
regime: startup and deployment-footprint auditing of GPU runtimes with mixed AOT and header-JIT kernels
verdict: CONDITIONAL
effect: A process-level import/PATH/subprocess/dlopen block harness falsified a 373.2 MiB reachability-probe removal claim, exposing 0 B actually removable because un-AOT'd ops and co-resident kernel libraries still shell out to nvcc/build tools and dlopen the JIT module loader at boot.
model-scope: any
preconditions: Static or dynamic reachability probes (loaded module lists + /proc/self/maps) claim a GPU JIT compiler toolchain can be stripped after AOT compilation
failure-modes: /proc/self/maps misses subprocess-invoked compilers (nvcc, ninja, IR compilers) that never map into the serving process address space; AOT-compiled binaries may still require a resident FFI module-loader shared library at startup; partial AOT coverage of a subset of ops leaves 0 B removable
---

## Hardware & Mathematical Mechanism
Deployment footprint audits based solely on in-process reachability (inspecting loaded module tables and `/proc/self/maps`) systematically under-count runtime GPU-JIT dependencies due to two OS-level blind spots:
1. **Subprocess-invoked compiler toolchains:** Header-JIT kernel systems invoke compiler drivers and build tools (`nvcc --version`, `ninja`, PTX/IR compilers) via `fork`/`execve` child processes. Because those binaries execute in transient child address spaces, their shared objects never appear in the serving process's `/proc/self/maps`—even when invoked unconditionally on every warm-cache boot to probe compiler flags or regenerate build files.
2. **Resident FFI loader coupling:** Even when kernels are pre-compiled ahead-of-time (AOT), a co-resident kernel library may load *all* compiled modules (both AOT and JIT) through a shared FFI loader library (`lib*_ffi.so`), making that loader a hard runtime dependency despite being misclassified as "startup-only."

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
