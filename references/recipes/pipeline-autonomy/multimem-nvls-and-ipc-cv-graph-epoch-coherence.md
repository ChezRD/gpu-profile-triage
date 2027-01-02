# `multimem-nvls-and-ipc-cv-graph-epoch-coherence`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On multi-GPU NVSwitch fabrics (sm_90+), two-shot multimem.ld_reduce.add + multimem.st collapses all-reduce traffic to O(2N) inside the switch, while CUDA-Graph-replayed P2P/IPC buffers require alternating epoch&1 slots and L1-bypassing .cv loads (ld.global.cv) to prevent stale cross-epoch cache lines.

## Mechanism & Math
1. **Single-Stream Dependent Tail Overlap:** See companion recipe `pdl-gdc-prologue-overlap-vs-sm-saturation-cliff` for single-stream `sm_90+` Programmatic Dependent Launch (`ACQBULK`/`PREEXIT`) rules.
2. **Multi-GPU NVLS `multimem` & IPC coherence:** On `sm_90+` NVSwitch fabrics, two-shot `multimem.ld_reduce.add` + `multimem.st` performs reduction inside the switch (`O(2N)` NVLink traffic vs `O(2(p-1)/p * N)` + multi-hop ring latency). On direct P2P/IPC buffers replayed inside CUDA Graphs, alternating double-buffered IPC slots (`epoch & 1`) and reading peer-written flags/payloads with L1-bypassing `.cv` loads (`__ldcv` / `ld.global.cv.*`) prevents stale L1 cache lines across graph epochs.

## Actionable Rule
- **PDL (`sm_90+`):** Only trigger `cudaTriggerProgrammaticLaunchCompletion()` *after* all global outputs are written (and fenced if needed), and always place `cudaGridDependencySynchronize()` in the secondary kernel before consuming upstream buffers. **Never** write a primary->secondary back-channel spin-wait assuming concurrent execution — PDL overlap is opportunistic and non-guaranteed.
- **IPC / Graph replay (`sm_80+`):** Use advancing per-epoch flags (never wait on a non-advancing cumulative threshold), alternating `epoch & 1` receive slots, and `.cv` loads (`ld.global.cv`) for cross-GPU/cross-epoch reads inside captured graphs.

## Verification & Falsifier
- **Doc & production kernel verification:** Verified against CUDA multi-GPU IPC/NVLS specifications and empirical validation (`0` errors across 50.7M elements with advancing epochs and `.cv` loads; see `pdl-gdc-prologue-overlap-vs-sm-saturation-cliff` for single-stream PDL tail overlap).
- **Falsifier:** On `sm_89` and older, `cudaLaunchAttributeProgrammaticStreamSerialization` provides no cross-kernel overlap (hardware requires `sm_90+`), and `multimem.*` requires NVSwitch + `sm_90+`.

## Pitfalls
- Calling `cudaTriggerProgrammaticLaunchCompletion()` on only a subset of CTAs or inside a branch stalls/blocks downstream launch until all CTAs exit.
- In collective communicator buffer registration / IPC buffer registration, registration success does not guarantee zero-copy transport; retain buffer lifetimes until all ranks complete.
