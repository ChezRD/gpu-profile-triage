---
id: flux-vae-convolution-geometry-sm100
op: convolution.fprop
technique: vendor-plan-knob-vs-physical-kernel-audit
bottleneck: scheduling
hardware: NVIDIA sm_100 (Blackwell)
regime: B=1 fixed-shape BF16 VAE decoder 3x3 convolutions (128x128 latent -> 1024x1024 RGB)
verdict: ANTI
effect: Enumerating 44 vendor library convolution plans with distinct cluster/CGA knob descriptors still dispatched the identical sm_100 64x256x16 weight-stationary kernel entry point, saving only 0.0043 ms across ten hot calls (3.0085 -> 3.0042 ms).
model-scope: diffusion VAE decoders with fixed-shape BF16 2D/3D convolutions
preconditions: Incumbent convolution already dispatches an architecture-native sm_100 weight-stationary Tensor Core kernel; alternative high-level library plans expose different knobs without proving a distinct physical PTX/SASS implementation or cluster schedule.
failure-modes: Treating distinct high-level plan knob objects as proof of distinct GPU kernels; assuming identical symbol names guarantee identical dynamic-CGA launch grids without checking runtime metadata; inflating projections by summing overlapping host/GPU intervals or crediting immutable weight-repack caching as a convolution compute win.
---

## Hardware & Mathematical Mechanism

In a fixed-shape `BF16` diffusion VAE decoder (`128x128` latent to `1024x1024` RGB), the two dominant 3x3 convolution geometry buckets are:
- `5 x (256 -> 256 @ 512x512)`: `1.479 ms/decode`
- `5 x (128 -> 128 @ 1024x1024)`: `1.530 ms/decode`

Both buckets already execute an `sm_100` weight-stationary Tensor Core kernel (`64x256x16` tile family) with zero auxiliary workspace. Enumerating 44 vendor frontend execution plans exposed multiple distinct knob objects (including varying cluster/CGA-N parameters), yet paired order-balanced AB/BA timing revealed:
- All tested plan configurations dispatched the **exact same named physical kernel entry point** with zero workspace and bit-identical outputs (`0.3275 -> 0.3265 ms` and `0.3363 -> 0.3363 ms`).
- Even optimistically projecting those ratios across all 10 calls saved only `0.0043 ms` (`3.0085 -> 3.0042 ms`).

Separately, repacking immutable `3x3 OIHW` weights into channels-last layout on every decode (`33` pure reorder launches moving `92.12 MiB` BF16 payload) cost `0.114 ms` GPU-active (`~96.6 MB` to cache permanently). Even deleting 100% of that reorder overhead saves at most `~0.60%` e2e—too small to justify a custom convolution rewrite on its own.

## Actionable Rule

1. Group traced convolutions strictly by exact contract match (shapes, strides, storage offsets, dtype, weight layout, epilogue, and output seam).
2. When benchmarking vendor library execution plans, log **physical kernel symbol names**, **runtime launch grid/cluster (CGA) dimensions**, workspace bytes, and paired AB/BA latency—never equate distinct high-level plan knob objects with distinct GPU schedules.
3. Measure immutable weight-repack overhead separately from convolution compute; cache prepacked weights only with strict pointer/version/device guards and report the extra resident VRAM cost.
4. Reject library-knob tuning early when paired non-overlapping projections fall below the e2e threshold; reserve deep `ncu`/SASS work for a genuinely distinct tile, cluster, tail, or fused-epilogue implementation.

## Verification & Falsifier

- Capture `nsys` traces for candidate plans and inspect exact kernel names plus dynamic `gridDim` / `clusterDim` launch metadata (`cuobjdump`/`nvdisasm` if source-visible).
- Confirm non-overlapping paired speedup on frozen real tensors before integrating into the full decoder.
- Falsifier: this ANTI reverses only if a library revision or custom Tensor Core kernel proves a distinct PTX/SASS path (different tile, cluster schedule, or fused residual/norm/upsample epilogue) whose disjoint projection clears the e2e target after preparation overhead.

## Pitfalls

- Identical binary symbol names do not strictly prove identical schedules on dynamic-CGA Blackwell kernels (which read cluster dimensions at launch); inspect runtime cluster metadata *and* paired timing.
- Never credit bias, residual-add, upsample, or normalization time to a convolution substitution unless the candidate kernel actually fuses and eliminates those launches.
- Adding host API wall time to overlapping GPU-active time double-counts latency and produces impossible speedup projections.
