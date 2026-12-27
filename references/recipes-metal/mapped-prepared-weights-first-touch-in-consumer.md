---
id: mapped-prepared-weights-first-touch-in-consumer
op: e2e.pipeline
technique: sequential-pread-residency-prefetch
bottleneck: memory-latency
hardware: Apple Silicon unified-memory GPU (96 GB) / unified-memory mmap GPUs
regime: fresh-process single-shot diffusion denoising (20 steps, B=1, 896x512 and 1344x768) with 20.8 GB of zero-copy file-mapped prepared weights
verdict: CONDITIONAL
effect: Zero-copy mmap weights cold in OS page cache trigger 1.27M major GPU page faults in denoise step 1 (+2.3-3.3 s); overlapping an 8 MiB background pread pass during upstream encoders runs at 13.3 GB/s and cuts e2e latency -2.02% (vs +4.6 s regression from a 1-byte/page touch walk at 1.66 GB/s).
model-scope: unified-memory GPU pipelines mapping multi-GB offline-prepared weight files zero-copy
preconditions: Weight files are mapped zero-copy (`mmap(MAP_PRIVATE)` into GPU buffers); working set exceeds cross-process OS page cache so files start cold; an independent upstream phase (e.g. text/image encoders lasting >= 1.5 s) exists to hide sequential SSD reads.
failure-modes: Per-page CPU touch walks serialize 16 KiB fault reads (8x slower than sequential pread); zero-copy mapping a once-read streaming encoder stalls >400 s vs 40-47 s; zero-copy file mappings still retain ~1 s excess overhead vs private GPU buffers at low-compute resolutions.
---

## Hardware & Mathematical Mechanism

Mapping offline-prepared weight files directly into unified GPU address space (`mmap(MAP_PRIVATE)` + zero-copy GPU buffer wrapping) avoids upfront copy memory, but loads **zero bytes** at map time. When the prepared weight set (`20.8 GB`) exceeds warm OS page-cache residency across fresh process invocations, the first GPU consumer step faults every `16 KiB` page on demand:

```text
Major GPU page faults  =  20.8 GB / 16 KiB  ~=  1.27 million faults
Step-1 stall penalty   =  +2.3 to +3.3 s  (GPU queues idle while OS services faults)
```

Prefetch strategy determines whether SSD bandwidth is harnessed or wasted:

| Strategy | Effective Read Bandwidth | Impact on Cold Fresh Process |
| --- | ---: | --- |
| Demand GPU faulting (no prefetch) | Fault-serialized | `+2.3..3.3 s` stall inside step 1 |
| CPU 1-byte-per-page touch walk (`16 KiB` stride) | `1.66 GB/s` | **ANTI**: `+4.6 s` load-window regression |
| Background sequential `pread()` in `8 MiB` chunks during encoders | `13.3 GB/s` | **WIN**: hidden behind encoder phase; step-1 excess drops to `~1.0 s` (`-2.02%` e2e) |
| Copy into private GPU-allocated buffers | Sequential copy | Eliminates final `~1.0 s` mapping excess at `896x512` (hidden by compute at `1344x768`) |

The GPU observes identical weight bytes; only virtual-memory residency timing changes.

## Actionable Rule

1. Whenever large prepared weight files (`> 4 GB`) are mapped zero-copy on a cold page cache, spawn a background sequential `pread()` worker reading `8 MiB` chunks overlapped with independent upstream phases (encoders/preprocessing).
2. Never warm an `mmap` region with a 1-byte-per-page CPU touch loop (which triggers synchronous `16 KiB` random-like fault reads at `~1/8` SSD bandwidth).
3. Never zero-copy map single-pass streaming models (e.g. text encoders read once and discarded); read them sequentially into reusable buffers instead (avoiding `> 400 s` vs `40-47 s` fault collapse).

## Verification & Falsifier

- Measure process major page faults (`getrusage` / OS VM counters) and step-1 vs step-2..20 GPU latency; confirm major faults drop to `~0` inside the denoising loop once `pread` completes before step 1.
- Verify bit-exact output parity against un-prefetched execution.
- Falsifier: if there is no `>= 1.5 s` independent upstream phase to overlap the `pread` pass, sequential prefetch shifts I/O earlier without hiding total wall time; in that case, evaluate private GPU buffer allocation vs total VRAM budget.

## Pitfalls

- Even when 100% resident in OS page cache, file-backed zero-copy GPU buffers can still incur `~1 s` extra overhead on low-compute resolutions (`896x512`) compared to privately allocated GPU buffers due to page-table/translation overhead; at higher compute resolutions (`1344x768`), compute hides that residual.
- Benchmarking on a warm OS page cache completely hides the `+2.3..3.3 s` fresh-process fault wall; always test cold-cache starts (`purge` / fresh process exceeding RAM cache).
