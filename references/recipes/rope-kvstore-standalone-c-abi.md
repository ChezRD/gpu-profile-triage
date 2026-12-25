---
id: rope-kvstore-standalone-c-abi
op: rope
technique: warp-per-row-neox-rope-with-fused-kv-scatter-behind-c-abi
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell)
regime: batched prefill (per-token independent, N=B*T up to 8192), BF16 Q/K/V with FP32 cos/sin cache
verdict: CONDITIONAL
effect: Delivers a zero-JIT, framework-independent cubin C ABI kernel for NeoX RoPE + KV-cache scatter with <=2 BF16 ULP rotation accuracy (~1.0 ULP = 1.56e-2 worst at N>=2048; 0.0 at pos 0) and bitwise-exact KV writes at latency parity (within ~1%) with existing fused prefill seams.
model-scope: dense GQA decoder
preconditions: Fixed head_dim/rope_dim/dtype with a shared FP32 half-width cos/sin cache, unit-stride last dimension on Q/K/V views (supports zero-copy packed QKV slices), and strictly distinct out_loc KV slot indices per call.
failure-modes: Duplicate out_loc indices in one batch cause undefined write races; storing cos/sin cache in BF16 instead of FP32 exceeds the <=2 BF16 ULP rotation error bound; testing only the rotation tolerance while forgetting bitwise verification of unwritten and written KV slots; expecting a decode speedup when decode uses a separate non-prefill KV write path.
---

## Hardware & Mathematical Mechanism
Fused NeoX rotary embedding plus paged/indexed KV-cache scatter combines **two distinct numerical correctness classes** inside a single per-token-independent operator:

1. **Approximate elementwise rotation (ULP-bounded):**
   The shared FP32 `cos_sin_cache` has shape `(max_pos, rope_dim)` where `[0, half)` stores `cos` and `[half, rope_dim)` stores `sin` (`half = rope_dim / 2`, avoiding redundant duplication of identical halves). For each pair `j in [0, half)`, NeoX rotation pairs element `j` with `j + half` in FP32 and rounds to BF16:
   `out[j]        = bf16(fp32(x) * cos[pos, j] - fp32(y) * sin[pos, j])`
   `out[j + half] = bf16(fp32(x) * sin[pos, j] + fp32(y) * cos[pos, j])`
   Evaluating in FP32 from an FP32 cache keeps error within `<= 2` BF16 ULP (`~1.0` ULP = `1.56e-2` worst at `N >= 2048`, `0.0` at position 0) relative to an FP32 reference.
2. **Exact KV scatter-store (bitwise-identical):**
   The kernel scatters the **exact rounded BF16 bytes** produced for in-place `k` directly into `k_cache[out_loc]` at offset `kv_head * rope_dim`, and copies `v` verbatim into `v_cache[out_loc]`. Thus `k_cache[out_loc]` and `v_cache[out_loc]` are bitwise-equal to rotated `k` and input `v`, while all non-targeted slots remain untouched.

**Warp mapping & zero-copy C ABI:**
Because tokens and heads are completely independent, launching **1 warp per `(token, head)`** covers `rope_dim / 2` pairs (`2` pairs/lane at `head_dim = 128`). K-head warps fuse the `k_cache[out_loc]` scatter directly without an extra read, paired with a tiny companion kernel scattering `v -> v_cache`. Passing a flat C descriptor of raw device pointers, explicit element strides (supporting slices of a packed QKV buffer with unit-stride last dimension), dimensions, dtype/index-dtype (`int32`/`int64`) enums, and CUDA stream eliminates copies, allocations, host syncs, and runtime JIT (`libcudart` + `libc` only).

## Actionable Rule
1. Split verification of any fused rotate+scatter kernel cleanly by correctness class: assert `<= 2` BF16 ULP on rotated `Q`/`K` against an FP32 reference, and assert **bitwise equality** on `k_cache[out_loc]`, `v_cache[out_loc]`, and non-targeted KV slots.
2. Keep `cos_sin_cache` in **FP32** (never BF16) and reproduce the exact `[0..half) = cos`, `[half..rope_dim) = sin` indexing layout.
3. Pass explicit element strides in the C ABI descriptor so packed QKV views run zero-copy, and forbid device allocations, host syncs, or JIT compilation inside the C entry point (warm up module loading before GPU graph capture).

## Verification & Falsifier
- **Binary dependency audit:** Run `objdump -p <lib>.so | grep NEEDED` and `nm -D -u <lib>.so` (plus `/proc/self/maps` in a clean process) to verify only `libcudart` and standard C/C++ runtime libraries are linked.
- **Dual-class numerical test:** Check rotated `Q`/`K` max-abs ULP vs FP32 reference (`<= 2` BF16 ULP, `0.0` at `pos = 0`), bitwise equality of scattered `k_cache`/`v_cache` rows against rotated `k` and `v`, and bitwise invariance of all untouched KV slots.
- **Dispatch & parity guardrail:** Verify latency stays within `~1%` of the baseline seam and confirm the kernel actually fires (is not bypassed by a broader megakernel like fused QKNorm+RoPE+store).

## Pitfalls
- **Duplicate `out_loc` data race:** Two tokens writing the same KV slot index in a single launch race non-deterministically; real prefill/decode slot tables must have unique `out_loc` per token.
- **Decode path non-overlap:** If graph-captured decode writes KV via a separate indexed copy + standalone RoPE path, optimizing a prefill-only RoPE+KV-store seam cannot improve decode latency.
- **BF16 trig table drift:** Downcasting `cos_sin_cache` to BF16 pushes rotated `Q`/`K` past the `<= 2` BF16 ULP budget.
