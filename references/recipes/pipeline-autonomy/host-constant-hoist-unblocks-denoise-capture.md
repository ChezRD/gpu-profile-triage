---
id: host-constant-hoist-unblocks-denoise-capture
op: e2e.pipeline
technique: host-sync-and-constant-recomputation-hoist
bottleneck: host-sync
hardware: NVIDIA sm_100 (Blackwell) / CUDA graph-capable GPUs
regime: iterative diffusion/world-model denoising rollout, B=1, fixed window, 10 steps/frame
verdict: WIN
effect: Hoisting shape/schedule-invariant helper constants eliminates 32/32 per-forward device-to-host syncs (320 pipeline drains/frame) and trims host launches (2447 -> 2206) with rel-L2 = 0.0, unblocking full-step GPU graph capture.
model-scope: diffusion transformers and iterative denoisers with runtime rotary/timestep helper modules
preconditions: Hoisted tensors depend strictly on static shapes or fixed step schedules (never on activation state `x_t`); original reference builder is invoked once to materialize cached device tables; cached buffers stay pinned at stable device addresses for the lifetime of the captured graph.
failure-modes: Re-implementing closed-form frequency formulas instead of memoizing the original builder introduces numerical drift; freeing or reallocating cached tables while a captured GPU graph retains baked pointers causes silent memory corruption; hoisting secretly data-dependent values breaks correctness.
---

## Hardware & Mathematical Mechanism

GPU graph capture fails whenever a forward pass performs device-to-host synchronization or unpinned host-to-device transfers. In iterative denoisers, these blockers typically hide inside auxiliary positional/timestep helpers rather than core attention or GEMM layers:

1. **GPU-backed cache-validity probes (D2H syncs):** Checking `(offset + seq_len) <= cached_len_gpu.scalar()` reads a GPU buffer back to the CPU on every call. Across 16 transformer blocks x `{Q, K}` temporal attention, this triggered **32 device-to-host syncs per denoiser forward** (`320` pipeline drains per 10-step frame, `~541k` drains over a 200-frame rollout)—even when the cache hit 100% of the time.
2. **Uncached static frequency synthesis:** Spatial/axial rotary embeddings excluded from caching rebuilt `linspace`/outer-product/broadcast tables across all 16 blocks on every forward pass despite depending solely on static `(H, W)`.
3. **Per-step CPU constant construction + H2D copy:** Building sinusoidal timestep frequency vectors on the CPU and copying them synchronously to the GPU on every step fails graph capture and inserts host-side stalls.

Removing all three eliminated `32 -> 0` device-to-host syncs and cut host launches `2,447 -> 2,206` with exact bitwise parity (`rel-L2 = 0.0`, `cosine = 1.000000`). While the standalone hoist saves a modest fraction of eager frame time, its primary value is **categorical**: it unlocks full GPU graph capture (often unlocking `>3x` end-to-end speedup on launch-bound denoisers).

## Actionable Rule

1. Audit per-step profiler traces for device-to-host scalar readback events (`cudaMemcpyDtoH` / local scalar reads). A count equal to a multiple of `N_layers` (e.g. `2 * N_layers`) pinpoints a per-layer cache probe.
2. **Memoize by invoking the original builder once**, cloning the resulting constant tensors onto persistent GPU memory rather than re-deriving closed-form trig/frequency formulas—guaranteeing `rel-L2 = 0.0` by construction.
3. Bind the lifetime of every hoisted constant buffer directly to the owning captured GPU graph instance so baked device pointers remain valid across graph replays and A/B configuration switches.

## Verification & Falsifier

- Profile with `nsys` and confirm `cudaMemcpyDtoH` / host-sync count drops to `0` inside the denoising step, and verify GPU graph capture succeeds without capture-illegal stream errors.
- Compare hoisted vs original rollout outputs across full multi-frame sequences (`rel-L2 == 0.0`, `cosine == 1.000000`).
- Falsifier: if a supposed "constant" depends on dynamic input lengths or sample-conditioned guidance `x_t`, memoizing it causes immediate numerical divergence on varied inputs.

## Pitfalls

- Distinguish genuine GPU->CPU scalar readbacks from harmless CPU-resident scalar reads (which can appear under the same high-level profiler op name without synchronizing the GPU stream), and avoid double-counting wrapper + inner scalar-read events.
- Never evaluate a sync-elimination hoist purely on its standalone eager latency delta; its real ROI includes the GPU graph capture it unblocks.
- Re-allocating constant caches when toggling between execution paths frees device addresses still referenced by previously captured GPU graphs, causing use-after-free corruption on replay.
