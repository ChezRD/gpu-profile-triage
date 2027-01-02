---
id: standalone-native-operator-c-abi-seam
op: rmsnorm
technique: precompiled-cubin-c-abi-operator-and-bf16-residual-variance
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell)
regime: prefill and decode (per-token independent fused add-RMSNorm, BF16)
verdict: CONDITIONAL
effect: Compiles zero-JIT, framework-independent cubin-only C ABI norm shared libraries (fused add-RMSNorm and zero-SMEM warp-per-head QK-Norm with strided 3-D QKV views) linked solely against libcudart/libc with bit-exact residual stream, <=1-2 BF16 ULP norm accuracy (1.56e-2 add-RMSNorm, 0.0 at N<=16 QK-Norm), and decode latency parity within <=1% (2.668->2.658 ms/tok).
model-scope: dense GQA decoder
preconditions: Fixed dtype/architecture target allowing precompiled SASS cubin embedding without runtime PTX JIT, per-token independent operator, caller passes raw device pointers/strides/stream across a C ABI seam, and first launch occurs during eager warmup before GPU graph capture.
failure-modes: Linking host framework runtime symbols into the operator .so breaks standalone portability; issuing device allocations or host syncs inside the C entry point breaks GPU graph capture; triggering lazy CUDA module loading for the first time inside graph capture fails capture; assuming a prefill-wired seam improves decode latency when decode dispatches a different path.
---

## Hardware & Mathematical Mechanism
Shipping hot GPU primitives (such as fused add-RMSNorm) as standalone precompiled C ABI shared libraries isolates hardware execution from host-framework runtime and JIT toolchains:

1. **Zero-JIT cubin-only binary boundary:** Compiling with target-specific SASS embedding and shared CUDA runtime:
   `nvcc -gencode arch=compute_100,code=sm_100 --cudart shared -Xcompiler -fPIC -shared`
   embeds native `sm_100` SASS with **no PTX**, allowing the GPU driver to load the module directly with zero `ptxas` runtime compilation and minimal dynamic linkage (`libcudart` + standard C/C++ runtime libraries only).
2. **Graph-capturable C ABI contract:** Accepting a flat C struct containing raw device pointers, explicit shape/stride metadata, dtype enum, and `cudaStream_t`, and launching via `cudaLaunchKernel` / `<<<>>>` on the provided stream with **zero device allocations and zero host synchronizations**, makes the operator natively compatible with static GPU command-graph capture—provided the very first call executes during eager warmup so CUDA's lazy module loader initializes outside capture.
3. **BF16-rounded residual variance accumulation:** Independent fused add-RMSNorm kernels differ in FP32 warp-reduction order from third-party libraries and should be judged against an FP32/FP64 mathematical reference rather than bitwise against another kernel. Performing the residual add in BF16 (`r_bf16 = bf16(x + residual)`) and then accumulating the FP32 sum-of-squares over **`r_bf16`** (the exact tensor written back to memory) delivers:
   - **Bit-exact residual stream** (zero cross-layer residual drift).
   - **`~1` BF16 ULP normalized output** (`1.56e-2` max-abs vs `6.25e-2` for paths reducing pre-round FP32 sums—`4x` tighter accuracy) and decode latency within `<= 1%` (`2.668 -> 2.658 ms/tok` at 4k, `2.808 -> 2.807 ms/tok` at 8k).
4. **Zero-SMEM warp-per-head QK-Norm variant (`head_dim <= 256`):** Assign one 32-lane warp to each `(token, head)` row (`head_dim / 32` BF16 elems/lane in registers, 5-stage `__shfl_down_sync` FP32 reduction, `0 B` SMEM, `0` `__syncthreads()`) behind a strided 3-D descriptor `{ptr, tokens, heads, head_dim, stride_t, stride_h}` operating in-place on packed QKV slices with zero copies (`<= 2` BF16 ULP: `0.0` at `N <= 16`, `3.125e-2` max at `N = 8192`, `~2.79 ms/tok` decode parity; always verify via `nsys` that the standalone op is not bypassed by a fused QK+RoPE path).

## Actionable Rule
1. Compile standalone native CUDA operators as cubin-only `.so` binaries (`code=sm_XX`, `--cudart shared`) behind a flat C ABI (`device ptrs + strides + dims + dtype + cudaStream_t`) with an explicit arch and ABI-version handshake on load.
2. Forbid memory allocations, host syncs, and framework runtime symbol dependencies inside the C entry point; ensure the first kernel call runs during eager warmup prior to GPU graph capture.
3. In fused add-RMSNorm, round the residual sum to BF16 first and compute FP32 variance over that BF16-rounded value so the residual stream stays bit-exact and normalized outputs stay within `~1` BF16 ULP of the FP32 mathematical reference.
4. Wire an explicit runtime fallback for unsupported shapes, strides, or GPU compute capabilities.

## Verification & Falsifier
- **Linkage & memory-map audit:** Verify `objdump -p <lib>.so | grep NEEDED` (only `libcudart` + `libc`/`libstdc++`/`libgcc_s`), `nm -D -u <lib>.so` (zero host-framework symbols), and `/proc/self/maps` in a clean process after a real GPU invocation.
- **Numerical oracle test:** Assert residual output is bit-exact against `bf16(x + residual)` and normalized output is within `<= 1` BF16 ULP (`<= 1.56e-2`) of an FP32/FP64 reference, plus end-to-end teacher-forced token parity (`>= 98.4%`).
- **Graph-capture & latency guardrail:** Verify clean execution under GPU graph capture after eager warmup and confirm end-to-end latency remains within `<= 1%` of baseline.

## Pitfalls
- **Lazy module load inside graph capture:** Invoking a newly loaded `.so` kernel for the first time while a CUDA stream is capturing fails capture; always execute one eager warmup call first.
- **Prefill-only wiring vs decode metrics:** Replacing an add-RMSNorm seam exercised only in prefill cannot accelerate a decode graph that calls a different kernel directly; treat substrate bring-up as a parity/enablement milestone, not a decode speedup.
- **Comparing bitwise against a different reduction tree:** Warp-shuffle reduction order differs across implementations; judge against the mathematical FP32/FP64 oracle, not bitwise against another GPU library.
