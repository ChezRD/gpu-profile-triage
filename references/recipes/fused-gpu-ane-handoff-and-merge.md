---
id: fused-gpu-ane-handoff-and-merge
op: gemm.projection
technique: fused-heterogeneous-gpu-npu-handoff-merge
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, M1 Pro / M4)
regime: single-token decode splitting an MLP projection across GPU (BF16/FP16) and NPU (static FP16 tiles)
verdict: CONDITIONAL
effect: Makes heterogeneous GPU+NPU MLP execution profitable by fusing GPU row packing with NPU channels-first tile emission into one kernel, batching all per-layer NPU tiles into one call, and fusing FP32 scale restoration + BF16 output merge.
model-scope: dense decoder / MLP-heavy transformer on heterogeneous unified-memory SoC
preconditions: Unified physical memory accessible by both GPU and NPU without PCIe copies; NPU accepts static channels-first FP16 tiles; request owns a mutable BF16 output buffer
failure-modes: Separate layout-conversion and padding kernels double memory traffic and host handoff latency; dispatching NPU tiles one-by-one per split explodes host-sync overhead; reordering async queue submission or dropping materialization barriers causes silent data races or output-buffer lifetime corruption
---

## Hardware & Mathematical Mechanism
Splitting an MLP GEMV/projection across a unified-memory GPU and an on-die NPU can theoretically add NPU bandwidth/compute to GPU throughput, because total step time is:
$$t_{\text{split}} = t_{\text{handoff}} + \max(t_{\text{GPU\_part}},\, t_{\text{NPU\_part}}) + t_{\text{merge}}$$
If $t_{\text{handoff}} + t_{\text{merge}}$ requires separate GPU format-conversion kernels (BF16 $\to$ padded FP16 rows for GPU, BF16 $\to$ channels-first FP16 tiles for NPU), per-tile NPU submissions, and separate dequantize/cast/add kernels on return, then $t_{\text{handoff}} + t_{\text{merge}}$ easily exceeds the latency saved by offloading part of the matrix multiply.

Fusing the producer and consumer boundaries collapses overhead to two GPU kernels and one batched NPU call per layer:
1. **Single producer handoff kernel:** reads the input activation once and simultaneously writes (a) padded FP16 rows for the GPU partition and (b) channels-first FP16 tiles for the NPU partition.
2. **Overlapped asynchronous dispatch:** submits the packed GPU partition asynchronously to the GPU command queue while dispatching **all** per-layer NPU tiles in a single batched NPU invocation.
3. **Single consumer merge kernel:** waits on both completions, restores per-tile quantization/output scales in FP32, and accumulates the combined result directly into the caller-owned BF16 output buffer.

## Actionable Rule
1. Never split a projection across GPU and NPU using separate unfused format-conversion kernels or unbatched per-tile NPU calls.
2. Emit both the GPU-padded input and the NPU channels-first tiles from a single fused GPU kernel so activations are read only once from unified memory.
3. Queue the GPU compute partition asynchronously before invoking a single batched NPU execution covering all tiles of the layer.
4. Treat the final scale-restore-and-sum merge kernel as a synchronization and lifetime barrier, not a pure elementwise op: preserve exact submission order, materialization waits, and request-owned output buffer lifetimes.

## Verification & Falsifier
- Profile GPU and NPU timelines concurrently to verify genuine temporal overlap ($t_{\text{split}} < t_{\text{GPU\_only}}$) and confirm `t_handoff + t_merge` does not exceed the offloaded compute savings.
- Verify numerical parity of FP32 scale restoration + BF16 accumulation against an FP64 reference across multiple back-to-back requests to catch output-buffer aliasing or missing completion barriers.

## Pitfalls
- Allowing a lazy graph scheduler or compiler pass to reorder the merge kernel relative to NPU submission serializes the two accelerators or reads uninitialized NPU output buffers.
- Omitting FP32 accumulation during scale restoration introduces BF16 rounding overflow/underflow when combining scaled GPU and NPU partial sums.
- Reusing a shared staging buffer across overlapping requests without explicit wait barriers corrupts in-flight outputs.
