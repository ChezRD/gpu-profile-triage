---
id: kv-write-fusion-combined-buffer
op: kv_cache.write
technique: combined-kv-layout-single-scatter
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell) / CUDA GPUs
regime: graph-captured autoregressive decode (B=1 to B>=16) across short and long contexts
verdict: WIN
effect: Co-locating K and V in one (B, max_len, 2, n_kv, d) buffer halves per-layer KV scatter launches (72 -> 36 on 36 layers), reducing B=16 decode step time by 3.7-3.9% (2.715 -> 2.610 ms short, 3.442 -> 3.315 ms long) with bitwise-identical output.
model-scope: dense GQA / MQA decoders with separate KV-write scatter kernels
preconditions: Upstream fused QK-norm + RoPE leaves `[K | V]` contiguous in the trailing `2 * n_kv * d` columns of the QKV output; downstream attention kernel natively reads a strided `seqlen` dimension without copying.
failure-modes: Separate non-adjacent K and V tensors force a concatenation copy that erases the launch saving; attention kernels requiring contiguous K/V trigger an implicit full-buffer copy on every step; no benefit when KV writes are already fused into paged attention.
---

## Hardware & Mathematical Mechanism

In static-buffer graph-captured decode, scattering each step's `K` and `V` vectors into separate `(B, max_len, n_kv, d)` caches executes **two** tiny scatter kernels per layer (`72` launches for a 36-layer model). Each kernel writes only `~16 KB` (`B * n_kv * d`), so runtime is dominated by per-kernel fixed startup/tail overhead rather than DRAM bandwidth—and GPU graph replay eliminates CPU submission cost, **not** GPU-side kernel startup and tail drain.

Co-locating `K` and `V` into a single combined cache buffer `(B, max_len, 2, n_kv, d)` exposes zero-copy views for attention (`K = kv[:, :, 0]`, `V = kv[:, :, 1]`, doubling only the `seqlen` stride). Whenever an upstream fused QK-norm + RoPE kernel leaves `[K | V]` contiguous in the trailing columns of the QKV projection buffer, a single zero-copy view `kv_src = qkv[:, q_size:].view(B, 2, n_kv, d)` enables one scatter kernel to write both `K` and `V` simultaneously:

```text
Launches:   2 * N_layers  ->  1 * N_layers   (72 -> 36 on 36 layers)
B=16 short: 2.715 ms/step ->  2.610 ms/step  (-0.105 ms, -3.9%)
B=16 long:  3.442 ms/step ->  3.315 ms/step  (-0.127 ms, -3.7%)
```

Because identical values land at identical logical indices, decode trajectories are algebraically and bitwise identical.

## Actionable Rule

1. Allocate per-layer static KV caches as a unified `(B, max_len, 2, n_kv, d)` tensor when upstream QK-norm + RoPE produces contiguous `[K | V]` slices.
2. Slice `K` and `V` as strided views along axis `2` for the attention kernel and issue a single combined scatter write per layer.
3. Retain a two-write fallback whenever separate `K`/`V` producers make `[K | V]` non-adjacent (never insert a `concat` kernel to manufacture adjacency) or when KV writes are already fused into the attention kernel.

## Verification & Falsifier

- Assert bitwise equality of full decode token trajectories and KV buffer contents between combined-write and split-write paths.
- Profile with `nsys` to confirm KV scatter kernel count halves (`2 * N_layers -> N_layers`) and verify zero implicit contiguous-copy kernels appear before attention.
- Falsifier: if paired A/B timing shows attention latency increasing under strided `seqlen` views, the attention kernel does not handle strided KV natively and the combined layout must be rejected.

## Pitfalls

- A downstream attention kernel that expects contiguous `(B, max_len, n_kv, d)` buffers will silently allocate and copy the entire KV history on every step, causing severe latency and VRAM regressions.
- On the source tensor `qkv[:, q_size:]`, dim-0 (batch/row) stride may exceed `2 * n_kv * d`; the view `(B, 2, n_kv, d)` remains zero-copy valid as long as the trailing `2 * n_kv * d` columns within each row are contiguous.
- Gain scales with the fixed-overhead tail share of the step—most valuable once body GEMMs are already at the DRAM bandwidth roofline.
