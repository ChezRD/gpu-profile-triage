---
id: swiglu-activation-standalone-c-abi
op: mlp.activation
technique: 128bit-vectorized-fp32-single-round-swiglu
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell) / NVIDIA sm_89 (Ada)
regime: decode and static-batched MLP SwiGLU over concatenated [gate|up] (N, 2*inter) BF16 tensors with inter % 8 == 0
verdict: CONDITIONAL
effect: A minimal C-ABI CUDA kernel issuing 128-bit vectorized loads/stores (LDG.E.128/STG.E.128) with FP32 expf + single BF16 round achieves 0.0 error vs FP32 reference and matches or beats fused library decode latency (-0.81..-0.85% TG@4K/8K); batching 64 rows in one 2D grid on sm_89 yielded 41.79x over 64 single-row launches.
model-scope: dense and MoE transformers using SwiGLU/GeGLU MLPs with concatenated `[gate | up]` layout
preconditions: Concatenated `[gate | up]` `BF16` input with unit last-dimension stride, `inter % 8 == 0`, and 16-byte aligned row strides; caller retains leading tensor dimensions while dispatching a 2D `(n_rows, inter/8)` view; zero host sync or allocation inside the C ABI entry point.
failure-modes: Scalar BF16 loads or 1-CTA-per-token grids at B=1 starve bandwidth/occupancy and regress timed decode; using fast-math `__expf` introduces ~1 ULP BF16 drift with zero speedup (memory-bound); reshaping input to 2D before allocating output loses leading 3D `(B, T, inter)` shape.
---

## Hardware & Mathematical Mechanism

`SwiGLU` computes `out[r, j] = silu(gate[r, j]) * up[r, j]` where `gate` sits at columns `[0, inter)` and `up` sits at columns `[inter, 2 * inter)` of the same row. With only `~5` arithmetic ops per `6` bytes transferred (`2` `BF16` reads + `1` `BF16` write), the kernel is strictly **memory-bandwidth and L1-request-rate bound**.

Three CUDA microarchitectural choices match hardware roofline with exact `FP32`-reference parity:
1. **128-bit vectorized memory transactions (`uint4` = 8 `BF16` elements/thread):** Each thread issues one `LDG.E.128` from `gate`, one `LDG.E.128` from `up`, and one `STG.E.128` to `out`, cutting L1/TEX request count `8x` vs scalar loads. Because `inter % 8 == 0` (e.g., `9728 = 1216 * 8`) and row bases are 32-byte aligned (`2 * inter` is a multiple of 16 elements), both `gate` and `up` loads stay strictly 16-byte aligned with zero ragged tail.
2. **2D launch grid (`blockIdx.y = row`, `blockIdx.x = col_vec_block`):** Avoids integer division/modulo for row indexing and scales seamlessly from `B = 1` decode (`gridDim.x` covers `inter / 8` across multiple CTAs for SM occupancy) to batched prefill. On `sm_89` (`[64, 2 * 17408]`), dispatching one `M = 64` 2D grid instead of `64` single-row launches ran `41.79x` faster (bitwise identical, recovering `66.5..98.7 ms` across `69,632` launches).
3. **Full-accuracy `FP32` `expf` + single `BF16` round:** Computing `siluf(x) = x / (1.0f + expf(-x))` in `FP32` and converting once via `__float22bfloat162_rn(silu(g) * u)` reproduces an `FP32`-accumulated reference with **`0.0` max abs/rel error** (well inside `rtol = 2^-7, atol = 2^-6`). Because global memory loads completely hide SFU latency, full-precision `expf` is free relative to `__expf`, whereas `__expf` risks 1-ULP `BF16` drift.

On `sm_100` timed decode, this standalone cubin-only C-ABI kernel (`gate_up_ptr, out_ptr, n_rows, inter, in_row_stride, out_row_stride, dtype, cudaStream_t`, linking only `libcudart`) achieved `2.6907 -> 2.6677 ms/tok` (`-0.85%`) at `4K` and `2.8308 -> 2.8077 ms/tok` (`-0.81%`) at `8K`.

## Actionable Rule

1. Vectorize elementwise `SwiGLU` to `uint4` (`8` `BF16` elements/thread, `LDG.E.128` / `STG.E.128`) with a 2D grid `(ceil(inter / (8 * TPB)), n_rows)` so `B = 1` still spans multiple CTAs across SMs.
2. Compute `silu(gate) * up` in `FP32` using `expf` (never `__expf`) with a single round-to-nearest-even conversion to `BF16`.
3. Keep the C ABI pure and graph-capture-safe: accept raw device pointers, element strides, dtype enum, and `cudaStream_t`, perform zero device allocations or host syncs inside the kernel wrapper, and fail closed to a fallback whenever `inter % 8 != 0`, last-dim stride `!= 1`, or `row_stride % 8 != 0`.

## Verification & Falsifier

- Inspect SASS with `nvdisasm` / `cuobjdump -sass` to verify `LDG.E.128` and `STG.E.128` emission and zero local-memory spills.
- Check max abs/rel error against an `FP32`-accumulated CPU/GPU reference across contiguous and row-strided shapes (`max|Δ| == 0.0`, within `rtol = 2^-7, atol = 2^-6`).
- Verify via `nsys` / kernel call counters that the standalone kernel actually executes on the timed decode path (preventing silent dispatch fallback) and check `ldd`/`objdump -p` for minimal runtime dependencies (`libcudart` only).
- Falsifier: if `ncu` shows achieved DRAM bandwidth well below memory-copy roofline at `B = 1`, check CTA count along `inter / 8` or misaligned `up` pointers breaking 128-bit coalescing.

## Pitfalls

- Allocate `out` using the caller's original leading shape `gate_up.shape[:-1] + (inter,)` before taking a 2D `(n_rows, inter)` view for kernel launch; collapsing to 2D first breaks 3D `(B, T, inter)` callers.
- Silently falling back on unregistered dispatch names or alignment mismatches can pass correctness gates while never executing the custom kernel; always confirm execution in traces.
- On `B = 1` decode, `SwiGLU` is a small fraction of total step time, so matching DRAM roofline is a parity/enabling substrate rather than a standalone large speedup unless collapsing excessive micro-launches.
