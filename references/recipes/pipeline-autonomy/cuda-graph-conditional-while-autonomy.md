---
id: cuda-graph-conditional-while-autonomy
op: e2e.pipeline
technique: cuda-graph-conditional-while-device-autonomy
bottleneck: host-sync
hardware: NVIDIA CUDA 12.4+ GPUs (sm_80..sm_120)
regime: autoregressive decode and speculative draft/verify loops with variable step counts and dynamic verify batch size M
verdict: WIN
effect: Moving outer decode and inner speculative draft/verify control flow into nested CUDA Graph Conditional WHILE/IF nodes achieves 1 graph launch per generation, 0 H2D copies, <=1 D2H readback, and <=2% GPU idle (eliminating 10-70% host-sync bubbles and ~1.5 ms/round 7-way SWITCH overhead).
model-scope: any autoregressive decoder (dense, MoE, or hybrid SSM/attention) with or without speculative decoding
preconditions: CUDA 12.4+ runtime supporting conditional graph nodes; stopping criteria (EOS/max tokens) and dynamic batch size M are computed in device memory; all per-step buffers use fixed pre-allocated device addresses.
failure-modes: Using a multi-way conditional SWITCH node to branch across discrete verify batch sizes M reintroduces ~1.5 ms/round idle overhead; leaking even one synchronous D2H token readback per step breaks device autonomy and stalls the GPU pipeline.
---

## Hardware & Mathematical Mechanism

Host-driven decode loops serialize every token step across CPU-GPU boundaries:

$$t_{\text{step}} = t_{\text{GPU}} + t_{\text{launch}} + t_{\text{D2H\_sync}} + t_{\text{host\_branch}}$$

On low-batch decode where $t_{\text{GPU}}$ is a few hundred microseconds to a few milliseconds, per-step `cudaGraphLaunch`, synchronous `cudaMemcpy` D2H token/acceptance readbacks, and host branching leave **10–70% GPU idle bubbles** between steps.

CUDA 12.4+ Graph Conditional nodes (`cudaGraphNodeTypeConditional`) relocate loop control directly to the GPU command processor:
- An outer `WHILE` conditional node executes the full decode generation loop inside a single `cudaGraphLaunch`.
- Inner `WHILE`/`IF` conditional nodes control speculative draft steps and verification passes.
- Device kernels update loop continuation flags in-place via `cudaGraphSetConditional(handle, cont)` without notifying the host.
- For variable speculative verification batch sizes $M \in [1, M_{\max}]$, reading runtime `*d_m_ptr` inside unified kernels avoids a multi-branch `SWITCH` graph topology (a 7-way `SWITCH` incurs `~1.5 ms/round` command-processor/dispatch overhead).

## Actionable Rule

1. Capture the entire multi-token decode loop inside an outer CUDA Graph `WHILE` node and nest speculative draft/verify control in inner `WHILE`/`IF` nodes.
2. Evaluate EOS, max-length, and acceptance counts on-device and call `cudaGraphSetConditional(handle, cont)` directly from a lightweight control kernel.
3. Pass dynamic verify batch size $M$ via a device pointer `*d_m_ptr` read by active kernels (early-exiting excess blocks/warps) instead of duplicating graph subgraphs behind a `SWITCH` node.
4. Defer host token readback to a single D2H transfer at generation completion (or asynchronous ring-buffer streaming without host sync on the hot stream).

## Verification & Falsifier

- Profile a multi-token generation with `nsys` (`cuda`, `nvtx`, `osrt` traces) and assert:
  - Total `cudaGraphLaunch` count $= 1$ per generation.
  - Per-step H2D memory transfers $= 0$ and synchronous D2H transfers $\le 1$ (end-of-generation only).
  - GPU stream idle fraction $\le 2\%$ across active decode steps.
- Compare per-round latency of single-graph `*d_m_ptr` execution vs multi-way `SWITCH` to confirm elimination of the `~1.5 ms/round` overhead.

## Pitfalls

- Any host-side `cudaStreamSynchronize`, pageable `cudaMemcpy`, or host allocator call inside the decode loop forces a graph split and reintroduces the full host-sync stall.
- Conditional graph body kernels must use device-side ring/step indexing rather than baking step counters as host kernel arguments.
- Oversizing the fixed grid for `M_max` without fast CTA early-exit on `blockIdx >= *d_m_ptr` wastes SM launch waves when actual $M$ is small.
- **CUPTI `--cuda-graph-trace=node` observer overhead on `WHILE` back-edges:** Profiling a conditional `WHILE` loop with `--cuda-graph-trace=node` adds `~95–105 us/iter` of CUPTI re-entry instrumentation on the loop back-edge (`+20.8 ms` / `~25%` artificial idle across 200 iterations on Ada `sm_89`). Use `--cuda-graph-trace=graph` (`CUPTI_ACTIVITY_KIND_GRAPH_TRACE`) to measure true zero-overhead wall-clock and GPU autonomy, and reserve `--cuda-graph-trace=node` for per-kernel breakdown.
- **`BatchMemOpNode` and `HostNode` are forbidden inside `WHILE`/`IF` Conditional Graphs and `DeviceLaunch` graphs (verified `sm_89`, CUDA 13.5):** Although `cuGraphAddNode(CU_GRAPH_NODE_TYPE_BATCH_MEM_OP | HOST)` inside a `WHILE`/`IF` body returns `CUDA_SUCCESS`, `cuGraphInstantiate` fails with **`CUDA_ERROR_INVALID_VALUE`** (same for `CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH` + `BatchMemOpNode`). Keep `BatchMemOpNode` (`3.13 us/rt`) and `HostNode v2 SPINWAIT` (`2.77 us/pair`) in top-level graphs or streams; inside a 1-launch `WHILE` body that needs a detached-CPU mailbox, use a 1-thread SM doorbell on `cudaHostAllocMapped` (`__threadfence_system()` + `__nanosleep(64)`, `9.88 us/rt`, `256/256` fresh, `0.998x` IMMA), and use CUDA 13 **Device-Updatable Kernel Nodes** (`cudaLaunchAttributeDeviceUpdatableKernelNode` + `cudaGraphKernelNodeSetParam`/`SetGridDim`/`SetEnabled`, verified `dev_err=0` on `sm_89`) for GPU-side dynamic parameter/grid mutation ([cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)).
