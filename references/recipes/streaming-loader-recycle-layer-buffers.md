---
id: streaming-loader-recycle-layer-buffers
op: e2e.pipeline
technique: ring-recycled-prefetch-layer-buffers
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 96 GB unified memory)
regime: layer-streamed 50-layer BF16 encoder (prefetch depth 3 x 8 lanes) executing once per fresh process
verdict: WIN
effect: Replacing per-layer fresh device-buffer allocations (47.1 GiB cumulative anonymous allocations vs 3.9 GiB peak) with a fixed pool of recycled prefetch-slot buffers eliminated ~1.6-1.8 s/process of OS zero-fill first-touch page faults and cut full end-to-end latency by -2.42% (-1.6% to -3.9% across all cells, 100% bit-exact).
model-scope: any layer-streamed transformer or encoder with uniform layer buffer shapes
preconditions: Streaming loader allocates and frees fresh GPU/unified-memory weight buffers per layer; layer tensor sizes are uniform (or bounded by a max layer size); consumer waits for GPU layer completion before releasing a buffer back to the prefetch ring.
failure-modes: Recycling a buffer before the GPU has finished reading the prior layer corrupts in-flight weights (synchronization must gate handoff); replacing explicit buffered reads with zero-copy file mmap regresses on unified-memory OSes due to fault-granular page-in stalls.
---

## Hardware & Mathematical Mechanism

On unified-memory operating systems, allocating a fresh device buffer for every streamed layer and freeing it afterward forces the OS virtual memory subsystem to back every new allocation with freshly faulted, zero-filled anonymous physical pages before the loader even copies weight bytes into them.

Across a 50-layer BF16 encoder with prefetch depth $D = 3$:
- **Fresh allocation per layer:** `47.1 GiB` of cumulative anonymous allocations for only `3.9 GiB` peak live memory. Every fresh anonymous page pays `~1.8x` write cost on first touch (kernel zero-fill page fault + weight copy), wasting **`~1.6–1.8 s` per fresh process**.
- **Recycled prefetch ring ($D + 1$ buffer sets):** Pre-allocating one buffer set per prefetch slot plus one active compute slot (`3 + 1 = 4` sets total, `~3.9 GiB` allocated once) faults physical pages only on the first 4 layers; layers `5..50` overwrite already-mapped, already-faulted resident physical pages with zero kernel page-fault overhead.

Because the weight bytes, memory layout, and compute kernels are completely unchanged, outputs are **100% bit-identical** while end-to-end runtime drops **`-2.42%`** (`-1.6%` to `-3.9%` across every benchmark cell).

## Actionable Rule

1. In any layer-streaming weight loader, allocate a fixed ring of `prefetch_depth + 1` reusable device buffer sets sized to the maximum layer footprint rather than allocating/freeing buffers per layer.
2. Synchronize buffer handoff strictly at the GPU layer completion barrier (`submit-wait` or hardware event): return a buffer set to the prefetch refill queue only after the GPU has finished executing the layer that consumed it.
3. Avoid zero-copy file `mmap` as a substitute for explicit buffered streaming into recycled buffers when OS fault-granular reads stall prefetch throughput.

## Verification & Falsifier

- Monitor per-process cumulative virtual/anonymous allocations and minor page-fault counts (`vm_stat` / OS profiler): confirm cumulative allocations collapse from `O(L * layer_bytes)` (`47.1 GiB`) to `O((D + 1) * layer_bytes)` (`~3.9 GiB`) and minor faults drop proportionally.
- Assert 100% bit-exact output equality against fresh-buffer loading across full multi-layer encodes to verify zero buffer-reuse race hazards.

## Pitfalls

- Returning a recycled buffer to the background prefetch thread immediately after command encoding (instead of after GPU execution completion) creates nondeterministic weight corruption races.
- Assuming `mmap` zero-copy automatically beats explicit reads into recycled pre-faulted buffers ignores OS page-fault granularity and read-ahead stalls on large sequential weight streams.
