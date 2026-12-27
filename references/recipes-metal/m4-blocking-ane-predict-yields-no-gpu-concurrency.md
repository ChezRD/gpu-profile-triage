---
id: m4-blocking-ane-predict-yields-no-gpu-concurrency
op: e2e.pipeline
technique: asynchronous-gpu-npu-wavefront-overlap
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, M4-class, 16 GiB RAM)
regime: long-context prefill (B=1, 2K rows, 42 layers, PAD1024 static NPU MLP programs)
verdict: CONDITIONAL
effect: Submitting GPU work asynchronously before a blocking NPU call achieves true hardware overlap (11.62/14.11 ms composed vs 20.97/23.34 ms serial sum) and cuts 42-layer prefill by 34.25%/31.72% (only 2.85/1.96 ms residual GPU wait across 83 calls), whereas synchronous GPU submission serializes completely (21.74/24.66 ms).
model-scope: dense decoder / hybrid transformer on heterogeneous GPU+NPU SoCs
preconditions: GPU command queue supports non-blocking asynchronous submission prior to invoking a blocking NPU execution call; NPU program runs 100% resident on NPU hardware; unified memory accommodates both GPU buffers and compiled NPU program footprints
failure-modes: Calling synchronous GPU eval/wait before a blocking NPU call serializes both accelerators and mimics an absence of hardware concurrency; keeping 42 compiled PAD1024 NPU programs resident simultaneously adds 2.95 GiB (75.5 MB/layer) on top of 10.13 GiB GPU peak, breaching a 12 GiB process cap on 16 GiB hardware
---

## Hardware & Mathematical Mechanism
On a unified-memory SoC with independent GPU and NPU execution engines, executing layer attention on the GPU and MLP blocks on the NPU obeys:
$$t_{\text{composed}} = \begin{cases} t_{\text{GPU}} + t_{\text{NPU}} & \text{(synchronous GPU wait before blocking NPU call)} \\ \max(t_{\text{GPU}},\, t_{\text{NPU}}) + t_{\text{wait\_tail}} & \text{(async GPU submit } \to \text{ blocking NPU call } \to \text{ GPU wait)} \end{cases}$$

Empirical decomposition on M4-class hardware (`PAD1024` MLP programs, 100% NPU-placed):
- **Per-unit NPU speedup:** NPU FP16 MLP runs `~1.9x` faster than GPU BF16 MLP (`11.9 / 11.3 ms` vs `22.3 / 22.7 ms`). Idle ramp-up after `60 ms` inactivity is minor (`13.4 / 13.8 ms`), so residency warm-up is not the bottleneck.
- **Synchronous submission (serialized):** composed unit took `21.74 / 24.66 ms` against `21.27 / 23.63 ms` serial sum (`0%` overlap).
- **Asynchronous submission (overlapped):** `async_submit(GPU) -> blocking_execute(NPU) -> wait(GPU)` dropped composed unit time to `11.62 / 14.11 ms` against `20.97 / 23.34 ms` serial sum.
- **Full 42-layer wavefront prefill:** across `83` NPU invocations per long cell, GPU attention retired almost entirely underneath NPU execution, leaving only `2.85 / 1.96 ms` of total post-NPU GPU wait and reducing full prefill latency by `34.25% / 31.72%`.
- **Memory-capacity constraint:** each resident compiled `PAD1024` NPU program consumes `75.5 MB`, so `42` layers require `2.95 GiB` in addition to a `10.13 GiB` GPU working set (`13.08 GiB` combined), exceeding a `12 GiB` process ceiling on a `16 GiB` host unless programs are streamed or shared.

## Actionable Rule
1. Always enqueue GPU command buffers **asynchronously** immediately before invoking a blocking NPU call, and place the GPU completion wait strictly *after* the NPU call returns.
2. Instrument the post-NPU GPU wait interval explicitly: true hardware overlap is proven only when `t_wait_after_NPU ≈ 0` and `t_composed ≈ max(t_GPU, t_NPU) < t_GPU + t_NPU`.
3. Before promoting a full-model wavefront schedule, budget total resident NPU program footprint (`N_layers * size_per_program`) plus peak GPU memory against the physical unified-memory limit.

## Verification & Falsifier
- Run a 4-arm interleaved probe on identical layer inputs: (1) GPU alone, (2) NPU alone, (3) sync GPU + NPU, and (4) async GPU + NPU + post-wait. Rotate arm order per round and confirm non-overlapping distributions with near-zero post-NPU wait in arm (4).
- Falsifier: if `t_composed ≈ t_GPU + t_NPU`, inspect every synchronization call between GPU enqueue and NPU launch before concluding hardware lacks concurrency.

## Pitfalls
- A single misplaced synchronous GPU flush before a blocking NPU call produces a clean, statistically well-calibrated (`4.65%` false admission, `98.6%` power at `0.5%`), reproducible, yet **completely wrong** "no hardware concurrency" conclusion.
- Extrapolating isolated per-unit NPU speedups (`1.9x`) without measuring composed overlap and checking unified-memory residency (`+2.95 GiB`) leads to unrunnable OOM/swapping designs.
