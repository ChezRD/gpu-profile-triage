---
id: concurrent-gpu-work-during-diffusion-determinism-risk
op: e2e.pipeline
technique: deterministic-stream-isolation
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M5-class, 96 GB)
regime: byte-exact multi-step video diffusion (20 denoising steps, 1344x768) under cold OS page cache
verdict: CONDITIONAL
effect: Adding concurrent GPU contexts or multi-threaded 18 GiB buffer fills alongside denoising caused sporadic non-exact full-output divergence on cold-cache runs despite passing 28 isolated warm runs.
model-scope: diffusion transformer (video/audio multimodal)
preconditions: Correctness acceptance requires strict bit/byte-identical outputs across repeated runs on a unified-memory SoC
failure-modes: Concurrent GPU contexts or heavy host-to-GPU page-in traffic interact with subtle memory barriers or scheduling nondeterminism; single-repeat warm local tests fail to reproduce cold-cache races
---

## Hardware & Mathematical Mechanism
Iterative diffusion pipelines exhibit strong sensitivity amplification across denoising steps: a 1-ULP or single-byte memory-ordering glitch during an early denoising step propagates through attention and residual blocks, diverging every output frame and audio sample by step 20.

On unified-memory SoCs where CPU page-cache eviction, multi-threaded file `pread` fills (e.g., `18 GiB` across `4` threads into shared GPU buffers), and multiple GPU command contexts contend for the same memory controller and system-level cache (SLC):
- Overlapping a secondary GPU context (such as building or running a decoder concurrently during denoising) or heavy asynchronous buffer fills changes memory-controller timing and can expose latent missing-barrier races or non-deterministic scheduling artifacts.
- Warm-cache local repeats (`28/28` exact) do not exercise the same page-fault and DMA/SLC contention timings as a cold-cache production state where the OS page cache has been evicted by a full-model-sized read.

## Actionable Rule
1. Do not overlap independent GPU contexts, asynchronous weight uploads, or heavy concurrent memory-allocator activity with a byte-exact iterative denoising pass.
2. Serialize buffer population and secondary-context initialization strictly outside the denoising critical section, separated by explicit command-buffer and memory barriers.
3. Require any optimization introducing concurrent host/GPU memory activity to pass at least `8` consecutive cold-page-cache runs at maximum target resolution before promotion.

## Verification & Falsifier
- Evict the OS file/page cache using a baseline-sized read before each run, then execute `>= 8` consecutive full-resolution (`1344x768`, 20-step) runs and assert identical cryptographic hashes across all output frames and PCM buffers.
- Falsifier: even 1 non-exact run out of 8—regardless of whether an immediate warm rerun passes—convicts the concurrent overlap as non-deterministic.

## Pitfalls
- Treating a single clean retry after a failed determinism run as "transient noise" masks genuine cross-context memory races.
- Testing determinism only on warm page cache or downscaled resolutions misses SLC and unified-memory controller contention present at full working-set size.
