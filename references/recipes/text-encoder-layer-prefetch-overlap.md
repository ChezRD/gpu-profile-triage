---
id: text-encoder-layer-prefetch-overlap
op: e2e.pipeline
technique: bounded-window-async-weight-prefetch-and-page-eviction
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (16 GB unified memory, mmap-backed storage)
regime: layer-wise streaming text-encoder phase (one-layer-at-a-time mmap lifecycle, 14-15.1 GB BF16 checkpoint)
verdict: WIN
effect: Prefetching 1 layer ahead via sequential background `read()` and asynchronously evicting consumed layers via `mmap(MAP_SHARED)+msync(MS_INVALIDATE)` cut long-prompt encode time by 22.7% (14.149 -> 10.938 s, -3.21 s; ~73% of theoretical overlap bound), held page-cache residency at 0.1-0.5 GB (vs ~3 GB legacy), eliminated +12.26M swapouts, and preserved bit-exact outputs.
model-scope: dense transformer text encoders and layered models streaming weights one layer at a time from mmap storage
preconditions: weights load lazily via mmap per layer; per-layer GPU compute is comparable to or exceeds per-layer disk read (long prompts); host OS file-page eviction primitive is verified to actually free pages; live free-RAM floor and swap ceiling gate prefetch admission
failure-modes: unbounded prefetch streams 15.1 GB into page cache and triggers severe swap thrashing (+12.26M swapouts on 16 GB host); assuming `madvise(MADV_DONTNEED/MADV_FREE)` evicts file-backed pages on macOS (both are silent no-ops); running `mmap+msync+munmap` inline on the compute thread adds 0.8-3.1 s contention; CPU prefaulting through weight mappings slows execution (+22-27 s)
---

## Hardware & Mathematical Mechanism

Under a low-RAM layer-wise streaming lifecycle (`load layer i -> compute layer i -> release -> load layer i+1`), lazy mmap-backed arrays trigger synchronous disk page-ins on the requesting thread at each layer's evaluation boundary. While per-layer disk read time is nearly constant and prompt-independent (~125 ms $\times$ 36 layers = 4.5 s for a 14-15.1 GB BF16 encoder), per-layer GPU compute scales with sequence length (0.9 s at $T=69$ up to 9.2 s at $T=2048$). Serializing I/O and compute leaves the GPU idle during every weight read.

**Overlap ceiling:** Moving layer $i+1$'s disk read onto a background I/O thread via sequential `read()` of exact shard byte ranges (parsed from checkpoint headers and merged per file) into the OS page cache turns the subsequent mmap evaluation into a hot page-cache hit with identical bytes and execution order (bit-exact by construction). The maximum hideable time is:

$$\Delta t_{\max} = \sum_{i=0}^{L-2} \min\!\left(t_{\text{load}, i+1},\; t_{\text{compute}, i}\right)$$

Measured long-prompt overlap achieved **~73% of $\Delta t_{\max}$** (-3.21 s, 14.149 -> 10.938 s; embedding and layer-0 loads remain non-hideable). On short disk-bound prompts ($T=69$, $t_{\text{compute}} \ll t_{\text{load}}$), overlap naturally caps at ~0.2-0.3 s. The same overlap principle also transfers to overlapping text-independent backbone weight loading + precomputation behind preceding encoder stages (-7.63% e2e, byte-identical), whereas forcing CPU page-prefaulting directly through mappings caused severe contention (+22-27 s).

**Bounded window + verified OS eviction:** Unbounded prefetching leaves all 15.1 GB resident in the OS page cache, causing **+12.26M swapouts** during subsequent high-resolution denoising on a 16 GB unified-memory host. Bounding prefetch to a **1-layer lookahead window** (~0.8 GB) and immediately evicting consumed layers keeps steady-state page cache at **0.1-0.5 GB** (vs ~3 GB un-evicted) with **0 swapouts**.

Critical OS memory-management fact on macOS/Darwin:
- `madvise(MADV_DONTNEED)` and `madvise(MADV_FREE)` on file-backed mmap pages are **no-ops** (inactive page delta = 0).
- Deterministic eviction requires **page-aligned interior whole pages** using `mmap(MAP_SHARED)` + `msync(MS_INVALIDATE)` + `munmap` (~2 ms per 386 MB).
- Executing eviction inline on the compute thread incurs **0.8-3.1 s** of lock contention against the reader thread; queueing purge jobs asynchronously to the single prefetch worker thread reduces critical-path overhead to a channel send.

## Actionable Rule

1. Run a single background I/O worker thread per encode pass servicing `{Warm(ranges), Purge(ranges), Quit}` messages.
2. Warm layers `0..window` (default `window = 1`) at entry and layer `i + window + 1` as each layer `i` begins compute, using sequential `read()` over merged shard byte ranges (never CPU prefaulting through live weight mappings).
3. As soon as layer `i` finishes compute and releases its mmap, enqueue `Purge(ranges)` to the **same** background worker using page-aligned interior whole-page `mmap(MAP_SHARED) + msync(MS_INVALIDATE) + munmap` (never evicting partial boundary pages shared with active tensors).
4. Gate prefetch admission on live host memory telemetry (e.g., instantly reusable pages $\ge 4$ GB and swap used $\le 3$ GB); under memory pressure, disable warming while **keeping purge enabled**.
5. Join the worker thread before returning from the encode phase so no I/O or purge leaks into downstream pipeline stages.

## Verification & Falsifier

- Before deploying on any OS, microbenchmark the eviction primitive directly and verify via OS VM counters (`vm_stat` / `/proc/meminfo`) that file-backed inactive pages actually drop to free pool.
- Sample page-cache residency (e.g., 4 Hz) and swapouts across full end-to-end runs at maximum resolution; require 0 added swapouts and bit-exact SHA-256 output parity.
- Compare achieved encode reduction against $\sum \min(t_{\text{load}, i+1}, t_{\text{compute}, i})$ across short and long prompts.

## Pitfalls

- Silently ineffective eviction (`madvise` on macOS file-backed pages) converts bounded prefetch back into unbounded 15 GB cache pollution with extra overhead.
- Evicting unaligned boundary pages that overlap the next layer's tensor headers or weights forces double reads.
- Ambient background swap churn from co-tenant processes contaminates paging metrics; isolate measurements before attributing swapouts to prefetching.
