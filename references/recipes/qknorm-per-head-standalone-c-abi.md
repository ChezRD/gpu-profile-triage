---
id: qknorm-per-head-standalone-c-abi
op: rmsnorm
technique: warp-per-head-row-standalone-cubin-c-abi
bottleneck: deploy-footprint
hardware: NVIDIA sm_100 (Blackwell)
regime: decode (N=1..64) and batched prefill (N<=8192), per-head Q/K RMSNorm (head_dim=128, BF16)
verdict: CONDITIONAL
effect: A standalone AOT cubin kernel using one warp per (token, head) row with register-only __shfl_down_sync FP32 reduction and a strided 3-D C ABI delivers <=2 BF16 ULP parity (0.0 at N<=16, 3.125e-2 max at N=8192) and zero decode latency penalty (~2.79 ms/tok) with zero runtime JIT or framework library dependencies
model-scope: dense GQA decoder (and any per-head QK-Norm transformer)
preconditions: fixed head_dim (e.g. 128) and unit stride along the inner head_dim axis; separate per-head Q and K norm weights; non-fused Q/K norm execution path active
failure-modes: non-unit inner stride breaking vectorized BF16 loads; expecting bitwise equality against a different warp/CTA reduction order; performing host allocations or stream syncs inside the C entry point (breaks CUDA Graph capture); verifying on a code path where QK-Norm is fused into another kernel and never reaches the standalone op
---

## Hardware & Mathematical Mechanism

Per-head Q/K RMSNorm normalizes each `(token, head)` slice of length `head_dim` independently: for GQA with `32` Q heads and `8` KV heads of `head_dim = 128`, the workload is simply `T * H` independent 128-element reductions.

- **Zero-SMEM warp-per-row mapping:** Assign one 32-lane warp to each `(token, head)` row. Each lane holds `head_dim / 32 = 4` BF16 elements in registers, accumulates `sum(x^2)` in FP32, reduces across the 32 lanes via `__shfl_down_sync` (`5` shuffle stages, `0 B` shared memory, `0` `__syncthreads()`), broadcasts `rsqrt(mean + eps)`, and scales in-place by the 1-D head weight.
- **Zero-copy strided 3-D C ABI:** Describing inputs as `{ptr, tokens, heads, head_dim, stride_t, stride_h}` (requiring only unit stride on `head_dim`) operates directly on Q and K views sliced inside a packed QKV projection buffer without copying. Two back-to-back launches (Q weight stream, then K weight stream) keep weight loading simple and match single-grid persistent variants on latency (`~2.79 ms/tok` decode).
- **Zero-dependency cubin deployment:** Compiling directly to an AOT SM cubin `.so` linked only against `libcudart` and standard C/C++ runtime removes all JIT compiler and host-framework shared library dependencies while remaining fully CUDA-Graph capturable.

## Actionable Rule

1. Map per-head RMSNorm (`head_dim <= 256`) to one warp per `(token, head)` row using register-resident vectorized loads and FP32 warp shuffles (`0 B` SMEM).
2. Accept explicit `{tokens, heads, head_dim, stride_t, stride_h}` descriptors in the C ABI so packed QKV buffers execute in-place without contiguous copies.
3. Keep the C entry point pure async launch-only (accepting the caller's `cudaStream_t`, performing zero allocations or synchronizations) and perform initial symbol loading/warmup before CUDA Graph capture.

## Verification & Falsifier

- Audit shared-library closure with `objdump -p <lib.so>` (`DT_NEEDED` limited strictly to `libcudart` and `libc`/`libstdc++`/`libgcc_s`) and `nm -D -u` to verify zero external runtime imports.
- Validate against a flattened `(T*H, head_dim)` FP32/FP64 reference: expect `<= 2` BF16 ULPs (`0.0` at `N <= 16`, `<= 3.125e-2` worst-case at `N = 8192`) and `>= 99.2%` end-to-end top-1 agreement across decode and prefill stages.
- Confirm with `nsys`/`ncu` that the standalone kernel is actually invoked on the active execution path (not bypassed by a fused QK+RoPE kernel) and captures cleanly into CUDA Graphs.

## Pitfalls

- **Unexercised dispatch path:** If the default decode path already fuses QK-Norm + RoPE into a single kernel, testing only default decode will never invoke the standalone QK-Norm kernel; verify kernel execution traces explicitly.
- **Non-bit-exact reduction order:** Warp-shuffle FP32 reduction order differs from sequential or multi-warp CTA reductions by `1-2` BF16 ULPs; judge correctness against an FP32/FP64 per-head reference and end-to-end top-1 parity rather than strict bit equality with another kernel.
