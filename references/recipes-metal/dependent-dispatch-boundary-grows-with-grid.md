---
id: dependent-dispatch-boundary-grows-with-grid
op: e2e.pipeline
technique: grid-aware-fusion-cost-modeling
bottleneck: launch-overhead
hardware: Apple M5 Ultra (80-core GPU, dual-die unified memory, 96 GB)
regime: decode and speculative verify (B=1), back-to-back dependent dispatches inside a single command buffer
verdict: CONDITIONAL
effect: Dependent dispatch boundary latency is not a constant (~1.5 us) but grows super-linearly with producer grid size: 0.67-1.04 us at 16-256 threadgroups, 1.72 us at 1,024, 2.44 us at 4,096, and 7.60 us at 13,824; in a 118 us NVFP4 MoE visit, 9.2 of 12.8 us of boundary cost sits immediately after the two 6,912-threadgroup expert kernels (4.6 us each) vs ~1.2 us after small router/top-k kernels.
model-scope: MoE and dense transformer decoders with mixed tiny-grid and wide-grid kernels
preconditions: consecutive kernels have a true data dependency inside one GPU command buffer with no host submission gap; GPU clocks are held active during measurement
failure-modes: pricing every kernel fusion at a flat constant boundary cost (overvalues tiny-kernel fusions and undervalues boundaries after wide-grid kernels); assuming the single-threadgroup boundary (4.61 us) reflects grid-drain scaling rather than pipeline latency; fusing a boundary that sits off the critical path
---

## Hardware & Mathematical Mechanism

Between two dependent GPU dispatches inside a single command buffer, the hardware barrier must drain every in-flight threadgroup of the producer kernel and fill execution units with the consumer kernel. On wide, multi-die GPUs, drain latency grows with the producer's grid size $G_{\text{prod}}$ because tail threadgroups finish asynchronously and cross-die coherence/barrier synchronization must wait for both dies to complete before releasing the consumer.

Measured via a model-free probe (256 threads/threadgroup, 8 FMAs/thread; boundary cost $= (T_{256\text{ dep}} - T_{256\text{ indep}}) / 256$):

| Producer threadgroups ($G_{\text{prod}}$) | 1 | 4 | 16 | 64 | 256 | 1,024 | 4,096 | 13,824 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Boundary latency (us) | 4.61 | 1.85 | 0.91 | 1.04 | 0.67 | 1.72 | 2.44 | 7.60 |

The same scaling governs full-model shader timelines:
- Weighted median inter-kernel gap after heavy kernels ($\ge 20\text{ us}$): **4.84 us** (144/cycle) vs. **2.48 us** after small kernels ($< 5\text{ us}$, 722/cycle).
- Inside one 118 us NVFP4 MoE layer visit: boundaries around router and top-k cost **1.2 / 1.3 / 1.2 us**, whereas the two boundaries immediately following the 6,912-threadgroup expert GEMMs cost **4.6 / 4.6 us** (72% of the layer's 12.8 us total boundary overhead).

## Actionable Rule

1. Price every candidate kernel fusion using an empirical lookup curve $t_{\text{boundary}}(G_{\text{prod}})$ indexed by the *producer's* threadgroup count, never a flat per-dispatch constant.
2. Expect fusions between small auxiliary kernels ($16 \le G_{\text{prod}} \le 256$) to reclaim only $\sim 0.7\text{--}1.3\text{ us}$ per boundary on dual-die GPUs; prioritize fusing consumers onto wide-grid producers (e.g., epilogue fusion into expert GEMMs) where single boundaries cost $4\text{--}8\text{ us}$, provided the consumer does not require a full global reduction of the producer's output.
3. Verify the target boundary lies on the critical execution path and is not already masked by a host gap or command-buffer commit.

## Verification & Falsifier

- Run the synthetic dependent-vs-independent 256-dispatch sweep across $G \in \{1, 4, 16, 64, 256, 1024, 4096, 13824\}$ on the target GPU to calibrate $t_{\text{boundary}}(G)$.
- Cross-check predicted boundary times against hardware GPU shader timeline traces (`xctrace` / `nsys`) segmented by producer kernel duration and grid size.
- Falsifier: on a single-die GPU, if the sweep curve stays flat within $\pm 0.3\text{ us}$ from $G=16$ to $G=16384$, grid-drain scaling is negligible on that architecture and a constant boundary term suffices.

## Pitfalls

- Extrapolating from $G = 1$ (4.61 us), which reflects underfilled-pipeline latency rather than multi-die drain tail.
- Assuming boundaries after wide-grid kernels are always fusable; when the consumer requires a global cross-tile reduction (e.g., full expert output sum across hidden dims), producer-consumer fusion requires split-K or atomic accumulation tradeoffs.
- Measuring the probe without keeping GPU clocks warm, which conflates DVFS ramp-up with dispatch barrier cost.
