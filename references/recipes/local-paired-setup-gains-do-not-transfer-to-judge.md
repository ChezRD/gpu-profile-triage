---
id: local-paired-setup-gains-do-not-transfer-to-judge
op: e2e.pipeline
technique: matched-environment-setup-cost-measurement
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (96 GB unified memory)
regime: fresh-process end-to-end benchmarks measuring per-process shader/pipeline compilation and host initialization overlap
verdict: ANTI
effect: Two setup-time optimizations with large local paired gains (-4.9 to -6.8 s/cell shader caching; -5% to -9% async host decoder construction) collapsed to <= 0.2 s and -0.07%/+0.28% under repeated-process production benchmarking because OS/driver shader caches were already warm and background host uploads contended with GPU execution.
model-scope: any fresh-process inference workload (diffusion, video generation, CLI serving)
preconditions: optimization targets one-time per-process setup (shader/pipeline compilation, weight/context initialization, decoder setup) rather than steady-state GPU kernels; local benchmarking state differs from production in resident memory pressure or OS shader-cache warmth
failure-modes: pricing per-process shader compile savings on a cold cache when steady repeated processes hit warm driver/OS pipeline caches; benchmarking with extra 20 GB working sets resident in unified memory (distorting baseline setup by 2-12 s); overlapping host memory allocation/uploads behind a GPU-bound phase where unified-memory/queue contention slows the GPU phase by as much as it hides
---

## Hardware & Mathematical Mechanism

Total fresh-process wall time decomposes into cold/warm per-process host setup plus steady GPU execution:

$$t_{\text{total}} = t_{\text{setup}}(\text{cache\_state}, \text{mem\_pressure}) + t_{\text{GPU}} + t_{\text{contention}}$$

Two hardware/OS state mismatches make local paired benchmarks systematically overstate setup-phase optimizations:

1. **OS/driver shader & pipeline cache warmth:** Back-to-back executions of the same binary populate persistent OS/GPU-driver binary shader caches. A process-wide in-memory shader/pipeline cache that saved **4.9-6.8 s per cell** on a cold/dirty local host shrank to **<= 0.2 s** when the driver cache was already warm.
2. **Unified-memory residency & host-GPU overlap contention:** Having extra 20 GB prepared working sets resident on a unified-memory host slowed baseline host setup by **2-12 s** (e.g., stretching a **1.3 s** true host prefix to **3.9 s** locally). Attempting to hide decoder setup behind a GPU-bound denoising phase appeared to save 5%-9% locally, but delivered **-0.07% to +0.28%** on a clean system because the background thread's allocations and buffer uploads contended for unified memory bandwidth and command queues, slowing the concurrent GPU phase by roughly the hidden duration.

## Actionable Rule

1. Price every setup/startup optimization directly from clean, steady-state repeated-process timing breakdowns (with warm OS/driver caches and zero extraneous resident working sets) **before** implementing it.
2. Treat local single-machine paired deltas on setup/init paths strictly as coarse screening, never as proof of transferable wall-time savings.
3. When overlapping host initialization with GPU work on unified-memory architectures, measure **both** total wall time and the GPU-phase duration independently to detect hidden memory/queue contention.

## Verification & Falsifier

- Run repeated fresh-process warmup passes until OS/driver shader caches and page caches stabilize, then measure the remaining host setup fraction ($t_{\text{setup}} / t_{\text{total}}$) to bound maximum possible gain.
- Falsify background-thread overlap by comparing GPU-phase wall time with and without the concurrent host task; if $\Delta t_{\text{GPU}} \ge t_{\text{hidden}}$, the overlap is net zero or negative.

## Pitfalls

- Paired A/B alternation on a memory-pressured local host removes drift between A and B, but still measures the **wrong operating point** if resident memory pressure inflates the setup cost both arms pay.
- Cold-cache measurements reflect first-install latency, not steady-state fresh-process latency; state explicitly which regime is being optimized.
- Even zero-cost host threads can stall unified-memory GPU kernels if they trigger page faults, large allocations, or synchronous buffer uploads during active GPU compute.
