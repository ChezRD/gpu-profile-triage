---
id: header-jit-source-fusion
op: e2e.pipeline
technique: header-jit-epilogue-and-kernel-fusion
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: adjacent memory-bound pointwise/epilogue ops separated by a header-JIT library boundary (e.g., BF16 GEMM + SwiGLU at B=16, T=512)
verdict: WIN
effect: Enables cross-operator HBM traffic elimination without rewriting tuned Tensor Core GEMM inner loops; fusing a SwiGLU epilogue into a header-JIT GEMM achieved -9.6% end-to-end BF16 prefill time at B=16, T=512.
model-scope: dense GQA decoder, diffusion transformer, any GEMM+pointwise backbone
preconditions: Adjacent kernels compile from editable device headers via JIT (NVRTC/NVCC); compilation cache key hashes header contents; fusion lives in the store epilogue or adjacent pointwise headers rather than opaque precompiled heuristics
failure-modes: Assuming open-source libraries are editable when shipped as precompiled shared binaries; mixing incompatible FP8 quantization/norm conventions across library boundaries without strict numerical gating; extracting a standalone kernel that loses architecture-specific sm_100 MMA tuning
---

## Hardware & Mathematical Mechanism
When an execution pipeline crosses an ABI boundary between two precompiled kernels ($A \to \text{HBM} \to B$), operator fusion stops at global memory: kernel $A$ writes intermediate activations $Y$ out to HBM and kernel $B$ immediately reloads $Y$:
$$\Delta \text{Bytes}_{\text{wasted}} = 2 \cdot |Y| \cdot b_{\text{elem}}$$
If kernel $A$ is compiled at runtime from device C++/CUDA source headers (header-JIT via `NVRTC`/`NVCC`), the Tensor Core MMA mainloop remains untouched while the register-resident epilogue (before global store) can directly consume accumulator fragments, apply pointwise nonlinearities or gating (e.g., `SwiGLU(gate, up)`), and write only the reduced output tensor. The speedup (`-9.6%` on BF16 `B=16, T=512` prefill for GEMM+SwiGLU epilogue fusion) comes from **deleted HBM read/write traffic**, not faster MMA instruction issue.

## Actionable Rule
Apply this four-branch fusion decision tree:
1. **Two adjacent header-JIT kernels in the same codebase:** merge their `.cuh` device headers (or invoke an existing fused entry) in a private vendored copy whose cache key folds header content hashes.
2. **Header-JIT GEMM followed by pointwise activation/quantization:** inject the pointwise op directly into the GEMM value epilogue so intermediates never materialize in HBM.
3. **Opaque precompiled pointwise-only chain:** extract the memory-bound loop into a standalone fused CUDA kernel under your own boundary.
4. **Opaque precompiled attention or vendor GEMM heuristics:** do not attempt source-level fusion; either substitute the kernel implementation or accept the global-memory boundary.

## Verification & Falsifier
- Confirm in `ncu` that DRAM bytes written by the producer plus bytes read by the eliminated consumer drop by `~2 * |Y| * b_elem`, while MMA pipe utilization stays unchanged.
- Verify the JIT cache key incorporates the modified header hash so stale cubins cannot be silently loaded.
- Check FP8/BF16 numerical parity against an FP64 reference before enabling fused epilogues by default.

## Pitfalls
- Open-source does not imply header-JIT: libraries distributed as precompiled `.so` objects cannot be source-fused without full recompilation.
- Under captured command-graph replay, merging kernels purely to reduce launch count (e.g., whole-layer megakernels without HBM byte reduction) yields minimal gain (`~1%`).
- Re-evaluating a previously rejected fusion requires checking whether the downstream consumer's stride/layout contract changed.
