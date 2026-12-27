---
id: ane-resident-mlp-gain-needs-unified-memory-headroom
op: gemm.projection
technique: accelerator-offload
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, 16 GiB)
regime: long-context prefill (4K-8K tokens) MLP offloaded to NPU while attention and decode remain on GPU
verdict: CONDITIONAL
effect: Isolated per-layer FP16 NPU MLP runs 2.05-2.18x faster than GPU at 8192 tokens (0.47x GPU latency), yet keeping NPU programs resident alongside GPU BF16 weights triggers host swap on 16 GiB unified memory (2.25-3.78x slower TTFT at 2.94 GB resident) and FP16 precision drift breaks long-context free-running semantics.
model-scope: dense GQA decoder with heterogeneous GPU+NPU execution on unified memory
preconditions: sum of resident NPU weight programs plus GPU working set stays strictly below the OS page-out threshold (zero swap-outs during measured pass); free-running end-to-end semantic parity passes on long prompts
failure-modes: extrapolating isolated per-layer NPU speedup without accounting for duplicate resident weight copies; sizing offloaded layer count K by latency alone; relying solely on top-1 or RMS numerical gates that miss multi-token semantic drift; per-channel INT8 NPU weights (2.9-6.9x higher error than GPU without speed or memory win)
---

## Hardware & Mathematical Mechanism
On unified-memory SoCs, an NPU (neural coprocessor) executes fixed-shape FP16 1x1 convolutions / MLP projections with higher compute-per-watt and lower per-layer latency than the GPU at long sequence lengths (e.g., 82.99 ms vs 176.50 ms per layer at 8192 tokens, a $2.13\times$ isolated speedup). However, NPU compiled programs retain their own private FP16 weight buffers alongside the GPU's BF16/Q4 weight buffers in the same physical memory pool.

When total resident bytes $M_{\mathrm{GPU}} + K \cdot M_{\mathrm{NPU\_layer}} + M_{\mathrm{act}} + M_{\mathrm{KV}}$ approach physical RAM capacity, the OS virtual memory subsystem pages out active buffers, collapsing effective memory bandwidth by orders of magnitude:

| Unified-Memory Host | Resident NPU Layers $K$ | Extra NPU Resident Bytes | End-to-End Outcome |
|---|---:|---:|---|
| 16 GiB Gen-4 SoC | 39 | 2.94 GB | Swap in both passes; long-context TTFT 2.25-3.78x slower |
| 16 GiB Gen-4 SoC | 21 | 1.59 GB | 35,208 swap-outs in one arm; clean arm 0.62% slower |
| 16 GiB Gen-4 SoC | 12 | 0.91 GB | Swap-clean, below end-to-end speedup floor |
| 16 GiB Gen-4 SoC | 12 (length-gated) | 0.91 GB | 8.2% TTFT gain, but failed long-answer semantic parity |
| 16 GiB Gen-1 Pro SoC | 12 | ~1.30 GB | TTFT +10-14%, TPOT +39-60% under pre-existing swap pressure |

A column-split alternative partitions the MLP intermediate dimension (e.g., 5,632 of 12,288 columns on NPU using 512-token tiles with K-split down projection while GPU computes the remaining columns via on-the-fly Q4 decode with zero retained dense copy, normalizing SwiGLU factors before multiplication and restoring scales in FP32 on GPU). Even then, ~2.2 GB of NPU weights reside outside GPU allocator accounting and require explicit host-memory headroom guards.

## Actionable Rule
1. Size the offloaded layer count $K$ by verified wired-memory headroom first—require at least 1.5 GB of spare physical headroom above peak GPU working set, or stream/evict NPU programs per request instead of holding them resident.
2. Monitor OS page-out/swap counters across the entire end-to-end pass, not only per-layer microbenchmarks.
3. Avoid per-channel INT8 NPU weights when they increase numerical error (2.9-6.9x vs GPU) without reducing total resident footprint or latency.
4. For any BF16-to-FP16 heterogeneous offload, require full free-running long-context semantic verification beyond per-layer RMS or single-token top-1 thresholds.

## Verification & Falsifier
- Sample OS virtual memory swap-out counters (`vm_stat` / pageout deltas) before and after every timed pass; disqualify any run with non-zero swap-outs.
- Track total process physical footprint (including NPU allocations invisible to the GPU allocator) and verify long-context free-running output consistency against GPU-only control.

## Pitfalls
- Multiplying isolated per-layer NPU wins by layer count $L$ while ignoring duplicate resident weight memory.
- Assuming GPU allocator memory statistics capture NPU-resident program weights.
- Trusting per-layer cosine/RMS error gates alone when FP16 accumulation drift changes discrete numeric answers over long chains.
