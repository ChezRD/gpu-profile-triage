---
id: aot-header-jit-ops-tvm-ffi-free-load
op: e2e.pipeline
technique: aot-precompile-with-self-contained-abi
bottleneck: deploy-footprint
hardware: NVIDIA sm_100 (Blackwell)
regime: decode and prefill, any batch — static build/load deployment optimization
verdict: CONDITIONAL
effect: AOT-compiling finite header-JIT CUDA ops into a self-contained shared library with local stream-getter binding removes ~365 MiB of runtime compiler toolchain and JIT-loader imports at 0 ms decode delta (2.677/2.819 ms/tok at 4K/8K unchanged)
model-scope: any
preconditions: finite, enumerable (op, template-specialization) set for the target (model, hardware, workload); kernel host wrappers depend only on a minimal hot-path runtime symbol set (e.g. current-stream query) re-implementable locally
failure-modes: dynamic symbol interposition when a JIT runtime is co-resident; assuming one op family is the sole process importer of the JIT runtime; non-bitwise output drift if AOT compiler flags or SM architecture diverge from the JIT build; anonymous-namespace symbol clashes when merging ops into one translation unit
---

## Hardware & Mathematical Mechanism

Header-only JIT GPU libraries compile CUDA `.cuh` templates at process startup, pulling the entire build toolchain (`ninja`, `nvcc`, `nvvm`, PTX/SASS assemblers — `~365 MiB`) and the JIT FFI loader into the runtime deployment closure purely to emit and load a small, fixed set of `.so` binaries.

Precompiling the `.so` alone is insufficient if the application still invokes the JIT runtime's module loader, because that loader re-imports the JIT library at startup. True elimination requires replacing both compilation and ABI binding:

1. **Direct C/DLPack host wrapper:** Wrap each specialized `Kernel<...>::run` entry point behind a thin native host ABI converting caller tensor descriptors directly into stack-allocated `DLTensor` views, bypassing the JIT export macro.
2. **Minimal local runtime shim:** Inspect undefined symbols in the compiled kernel object. On the valid-input hot path, kernel launch typically requires only the active CUDA stream getter. Re-implement that single symbol locally to return the active execution stream so kernels enqueue onto the exact same stream and CUDA Graph capture context; stub cold error-reporting symbols.
3. **Symbol isolation:** Link with `-Wl,-Bsymbolic` and load with `RTLD_LOCAL` so intra-library calls resolve to the local stream shim even if the JIT runtime is co-resident in the process.
4. **One translation unit per op:** Compile each `.cuh` op in its own `.cu` file before linking into the combined `.so` to avoid anonymous-namespace global collisions.

## Actionable Rule

- Enumerate the exact `(op, dtype, shape/template)` specializations exercised by the target workload and compile them AOT with identical compiler flags, math flags, and `-arch=sm_XX` as the JIT build.
- Link the AOT `.so` against only the CUDA runtime and core host tensor runtime; enforce zero JIT-runtime `DT_NEEDED` entries.
- Keep a clean fallback path for uncompiled specializations without changing the default stream or graph-capture topology.

## Verification & Falsifier

- Run `objdump -p libaot_ops.so | grep NEEDED` and verify zero JIT-runtime shared library dependencies; inspect `/proc/<pid>/maps` in an isolated process to confirm neither the JIT loader nor compiler binaries are mapped.
- Assert bitwise equality (`0` ULP diff) between AOT and JIT outputs across all target shapes, including in-place residual and KV-cache mutations.
- Confirm end-to-end decode latency delta is within measurement noise (e.g. `0 ms` delta on `2.677 / 2.819 ms/tok` at `4K / 8K` context) and that kernels remain capturable in the same CUDA Graph.

## Pitfalls

- **Non-sole importer:** Removing the JIT runtime from one op set does not shrink process closure if another co-resident DSL or kernel package still imports it at boot; audit the full process dependency graph.
- **Compiler flag drift:** Any mismatch in `--use_fast_math`, FMA contraction, or target `-arch` breaks bitwise parity against the JIT baseline.
- **Missing `-Wl,-Bsymbolic`:** Without local symbol binding, a co-resident JIT runtime can interpose the stream getter during A/B parity tests and mask linking bugs.
