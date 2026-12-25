---
id: native-elementwise-256bit-vectorization
op: rmsnorm
technique: 256-bit-aligned-union-vector-loads-and-bf16-residual-register-retention
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: batched memory-bound BF16 elementwise + reduction (RMSNorm, add-RMSNorm, QKNorm, RoPE, SwiGLU; hidden=2560, N=B*T tokens)
verdict: WIN
effect: Emitting sm_100 256-bit LDG.E.ENL2.256 / STG.E.ENL2.256 cuts L1 load requests 8x (245,760 -> 30,720 at 32 sectors/request) and accelerates standalone fused add-RMSNorm 3.2x (2254 -> 7267 GB/s at (2048, 2560), surpassing 128-bit 6533 GB/s baselines).
model-scope: any
preconditions: NVIDIA sm_100 supporting 256-bit global memory instructions, BF16 contiguous tensors with hidden % 16 == 0, 32-byte-aligned base pointers, and one CTA per token.
failure-modes: Using a bare __nv_bfloat162[8] array (even with __align__(32)) or passing pack pointers (pack_t*) to a helper silently degrades SASS to scalar 32-bit LDG.E (8x L1 requests, ~1/3 bandwidth) with zero compiler warnings and zero register spills; stale build artifacts from suppressed compiler errors hide codegen regressions.
---

## Hardware & Mathematical Mechanism
For memory-bound BF16 elementwise+reduction kernels, throughput is governed by **L1/TEX LSU request issue rate**, not just raw DRAM bytes: moving the same bytes in fewer wide transactions dramatically reduces LSU/MIO stalls. On `sm_100` (Blackwell), native 256-bit vector memory ops (`LDG.E.ENL2.256` / `STG.E.ENL2.256`) move 16 BF16 elements (32 bytes) per thread—1 request per warp covering 32 cache sectors, compared to 2 requests for 128-bit loads and 16 requests for 32-bit scalar loads.

At `(2048, 2560)` BF16 fused add-RMSNorm, transitioning from degraded scalar 32-bit loads to true 256-bit loads cuts L1 global load requests `8x` (`245,760 -> 30,720`, 32 sectors/request) and raises achieved bandwidth `3.2x` (`2254 -> 7267 GB/s`, exceeding `6533 GB/s` 128-bit baselines).

**Compiler lowering constraints (`ptxas`):** `ptxas` emits `LDG.E.ENL2.256` / `STG.E.ENL2.256` **only** when the 32-byte vector is treated as a first-class aligned aggregate kept strictly in registers. Violating any of three rules causes a silent fallback to scalar 32-bit `LDG.E` with `REG:32, LOCAL:0` (zero errors, zero spills):
1. Define a 32-byte-aligned union wrapping two `uint4`s—NOT a bare `__nv_bfloat162 v[8]` array:
   `struct __align__(32) u256 { uint4 a, b; };`
   `union V256 { u256 raw; __nv_bfloat162 p[8]; };`
2. Load and store `.raw` as a single aggregate (`v.raw = ptr[tid]`), then unpack inline through `.p[j]`.
3. Never pass a pointer (`V256*`) into a helper function inside the pack loop (taking the address forces reloads); inline elementwise math or pass by value/reference, confining helpers to scalar `float` warp/CTA reductions.

**Thread mapping & numerics bonus:** Map 1 CTA per token with `threads = round_up_warp(hidden / 16)` (`160` threads for `hidden = 2560`), accumulate sum-of-squares in FP32 via warp-shuffle -> SMEM -> single-warp CTA reduce, and keep the **BF16-rounded residual** in registers across the barrier so normalization needs zero second global load. Reducing over the BF16-rounded residual (the exact value written to memory) yields a bit-exact residual and tighter normed error (`7.8e-3–1.6e-2` max-abs vs `~6.25e-2` when reducing pre-round FP32 sums).

## Actionable Rule
1. Use the `union V256 { u256 raw; __nv_bfloat162 p[8]; }` aggregate load/store idiom on `sm_100` for every contiguous BF16 elementwise/norm kernel with `hidden % 16 == 0` and 32-byte alignment.
2. Keep all packed vector operations inlined in registers (no `V256*` helper parameters) and retain the BF16-rounded residual in registers across the CTA reduction barrier.
3. Gate every build on SASS inspection (`LDG.E.ENL2.256`) and L1 request counters; never infer wide loads from `__align__(32)` syntax or `LOCAL:0` resource usage alone.

## Verification & Falsifier
- **SASS audit:** Run `cuobjdump -sass <cubin> | grep LDG.E` and verify `LDG.E.ENL2.256` / `STG.E.ENL2.256` (zero bare scalar `LDG.E` in the inner loop).
- **L1 request count (`ncu`):** Measure `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`; verify `~N_elements / 16` per tensor (32 sectors/request), NOT `N_elements / 2`.
- **Parity check:** Verify residual output is bit-exact and normalized output stays within `<= 1.56e-2` (`<= 1` BF16 ULP) against an FP64/FP32 reference.

## Pitfalls
- **Silent scalar fallback with zero spills:** `ptxas` prints no warning and allocates `0` bytes of local memory when degrading a `bf16x2[8]` array or pointer-passed union to scalar `LDG.E`; only SASS or `ncu` exposes the `3x` bandwidth loss.
- **Silent stale `.so` trap:** Piping `nvcc` output to `/dev/null` or ignoring non-zero compiler exit codes lets benchmarks keep loading an old shared library; always fail fast on build errors and stamp artifact mtimes.
