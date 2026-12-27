---
id: ane-offload-needs-independent-gpu-work
op: gemm.projection
technique: heterogeneous-accelerator-offload
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU/ANE)
regime: split MLP / projection execution concurrently across GPU and NPU
verdict: CONDITIONAL
effect: Offloading a projection leg to the neural coprocessor yields net wall-clock speedup only when the GPU executes strictly independent work overlapping the full offload interval; otherwise transfer, sync, and merge overhead exceeds any NPU compute gain.
model-scope: dense transformer / MLP blocks
preconditions: DAG exposes independent GPU work concurrent with the offloaded subgraph; end-to-end offload latency (marshaling + NPU execution + barrier + merge) is strictly bounded by the concurrent GPU critical path
failure-modes: offloading an operation on a serial critical path with no parallel GPU work; ignoring unified-memory layout conversion, synchronization, and merge overhead across sequence lengths
---

## Hardware & Mathematical Mechanism

Let $t_{\text{gpu\_leg}}$ be the execution time of a subgraph on the GPU, $t_{\text{gpu\_indep}}$ the duration of strictly independent GPU work that can execute before the offloaded output is consumed, and $t_{\text{npu\_total}} = t_{\text{marshal}} + t_{\text{npu}} + t_{\text{sync}} + t_{\text{merge}}$ the full end-to-end latency of running the leg on the neural coprocessor (including tensor layout conversion, cross-engine synchronization, and output recombination).

- Without offload, the combined latency is $t_{\text{gpu\_indep}} + t_{\text{gpu\_leg}}$.
- With heterogeneous split execution, the latency is $\max(t_{\text{gpu\_indep}},\, t_{\text{npu\_total}}) + t_{\text{merge\_serial}}$.
- Net speedup requires $t_{\text{npu\_total}} < t_{\text{gpu\_indep}} + t_{\text{gpu\_leg}}$ and, to avoid stalling the GPU pipeline, $t_{\text{npu\_total}} \le t_{\text{gpu\_indep}}$.

Even on unified-memory SoCs where physical DRAM is shared, crossing from the GPU to the NPU still incurs layout repacking (channel/tile format), command-queue handoff latency, and completion barriers. A long *dependent* GPU kernel cannot hide the NPU leg because it cannot begin until the NPU barrier clears.

## Actionable Rule

1. Construct the exact data-dependency DAG around the candidate offload subgraph before implementing heterogeneous dispatch.
2. Count only strictly independent GPU operations whose inputs do not depend on the offloaded subgraph and whose outputs are not required to launch the offloaded subgraph.
3. Measure $t_{\text{marshal}} + t_{\text{npu}} + t_{\text{sync}} + t_{\text{merge}}$ separately at every target sequence length and batch size, and gate offload dispatch to regimes where $\max(t_{\text{gpu\_indep}}, t_{\text{npu\_total}}) + t_{\text{merge\_serial}} < t_{\text{gpu\_indep}} + t_{\text{gpu\_leg}}$.

## Verification & Falsifier

- Capture a unified hardware timeline trace showing concurrent GPU and NPU execution tracks; verify true temporal overlap rather than back-to-back serialization.
- Falsifier: measure wall-clock step time across deployed sequence lengths with offload enabled vs. GPU-only; if GPU-only matches or beats split execution at any sequence length, disable offload for that shape bucket.

## Pitfalls

- Counting downstream dependent GPU compute as overlap capacity; serial dependencies cannot hide coprocessor latency.
- Extrapolating a win measured at a large prefill sequence length to small-batch decode, where fixed dispatch and synchronization latency dominates $t_{\text{npu\_total}}$.
- Overlooking shared unified-memory bandwidth contention when both GPU and NPU stream large weight matrices simultaneously.
