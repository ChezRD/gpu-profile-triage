---
id: zeros-like-preserve-format-keeps-stride-permutation
op: kv-cache
technique: explicit-contiguous-allocation-under-copy-elision
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic; measured on NVIDIA sm_100 Blackwell)
regime: eliding an upstream contiguous copy on a strided view that also shapes a persistent KV or activation cache via preserve-format *_like allocation
verdict: ANTI
effect: Deleting a .contiguous() copy on a fused-QKV V slice saves 0.490 ms/frame (1.74%, scatter 22.62 -> 9.58 us) with 0.000e+00 rel-L2 error, yet silently causes preserve-format zeros_like(v) at T>1 to allocate a non-contiguous T-major persistent cache ([1024, 64, 147456, 1] instead of [32768, 2048, 64, 1]) baked into captured GPU graphs.
model-scope: diffusion transformer
preconditions: An elided contiguous copy produces a non-dense strided view (e.g., channel chunk of a fused QKV projection) that both feeds a copy/attention op AND shapes a long-lived persistent buffer (KV cache or graph-captured workspace) via a preserve-format *_like allocator.
failure-modes: Probing buffer contiguity only at incremental T=1 shapes where the stride permutation collapses to contiguous ([1024, 64, 64, 1]); trusting value equality alone (0.000e+00 rel-L2) while missing a permanent layout inversion in graph-captured hot-path buffers; keying cache reallocation solely on K's shape so mis-ordered V is never repaired.
---

## Hardware & Mathematical Mechanism
Eliding a redundant `.contiguous()` copy on a strided tensor view (such as the 3rd slice of a fused `QKV` projection carrying a row pitch of `3072` over `64` elements) is a valid local bandwidth win (`0.490 ms/frame` = `1.74%`, cache scatter `22.624 -> 9.575 us`) and produces bit-identical values (`0.000e+00` rel-L2 over 200 autoregressive frames).

The hidden trap lies in **preserve-format `*_like` allocators** (`zeros_like`, `empty_like`, `ones_like`) when the same live view shapes a persistent KV cache. For a **non-dense strided input**, `preserve_format` does **not** fall back to contiguous row-major layout; instead, it extracts the **dimension permutation implied by the input strides** and re-densifies the new buffer along that permuted order:

| Case | Input `v` Stride | `zeros_like(v)` Stride | `is_contiguous()` |
| --- | --- | --- | --- |
| Fill (`T > 1`), dense `v` (baseline) | `[32768, 2048, 64, 1]` | `[32768, 2048, 64, 1]` | `True` |
| Fill (`T > 1`), strided `v` (copy elided) | `[3072, 64, 442368, 1]` | **`[1024, 64, 147456, 1]`** | **`False`** (T-major!) |
| Incremental (`T = 1`), strided `v` (copy elided) | `[3072, 64, 64, 1]` | `[1024, 64, 64, 1]` | `True` (degenerate!) |

Even though output values remain bit-exact, the persistent `V` cache silently flips to a non-contiguous T-major layout permanently:
1. Captured GPU command graphs bake raw device pointers and stride assumptions into that buffer.
2. Every subsequent denoising/decode attention step reads the entire `V` cache in the unintended layout.
3. If cache-reuse logic checks only `K`'s shape, the permuted `V` cache is never reallocated or corrected.

## Actionable Rule
1. Before deleting any `.contiguous()` copy, audit **every consumer** of that tensor—especially persistent buffer/cache allocators (`zeros_like`, `empty_like`, `ones_like`).
2. Explicitly enforce canonical contiguous memory layout (`contiguous_format` or explicit `(shape, dtype, device)` allocation) on every persistent cache and graph-captured buffer so copy elision remains a pure copy deletion with zero layout side effects.
3. If a permuted cache layout is genuinely desired for coalescing, adjudicate and benchmark it deliberately as an explicit layout change—never inherit it accidentally from a copy-elision optimization.

## Verification & Falsifier
- **Wide-shape stride assertion:** Assert `cache.is_contiguous()` and exact expected strides at the **widest multi-token prefill/fill shape (`T > 1`)**, not just at `T = 1` where singleton dimensions collapse stride permutations to `True`.
- **Graph-buffer invariant check:** Log `(ptr, shape, stride, is_contiguous)` of all persistent KV/workspace buffers before GPU graph capture and fail closed if any buffer diverges from expected row-major/canonical strides.

## Pitfalls
- **Degenerate `T = 1` blind spot:** At `T = 1`, stride `[3072, 64, 64, 1]` re-densifies to contiguous `[1024, 64, 64, 1]`, so an incremental-only audit falsely certifies the optimization clean while `T > 1` fill silently corrupts cache layout.
- **Value-equality false security:** Passing `0.000e+00` rel-L2 and bitwise output equality does not verify memory layout; downstream attention kernels or TMA descriptors with contiguous stride assumptions can degrade in bandwidth or break later.
