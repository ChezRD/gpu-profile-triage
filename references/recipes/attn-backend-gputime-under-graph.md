---
id: attn-backend-gputime-under-graph
op: attention.prefill
technique: kernel-substitution-under-graph-capture
bottleneck: compute-bound
hardware: NVIDIA sm_100 (Blackwell)
regime: batched prefill (B=16, T=512, H=32, H_kv=8, D=128, causal GQA, BF16) under captured graph replay
verdict: ANTI
effect: Eager wall-clock showed a 1.5x win for a drop-in dense attention kernel, but GPU-only event time tied at 0.0686 ms (1.001x) and captured-graph end-to-end prefill improved by only -0.33 ms (1.007x).
model-scope: dense GQA decoder
preconditions: Production execution replays a captured command graph; incumbent attention kernel already saturates Tensor Core roofline at the target shape
failure-modes: Benchmarking a single op with eager host wall-clock credits host launch-overhead savings that graph replay already eliminates, producing false-positive speedups
---

## Hardware & Mathematical Mechanism
Total eager execution time of a single isolated kernel is:
$$t_{\text{eager}} = \max(t_{\text{launch\_host}},\, t_{\text{GPU}}) \quad \text{or} \quad t_{\text{launch\_host}} + t_{\text{GPU}}$$
When a workload executes inside a captured GPU command graph, per-operator host dispatch overhead approaches zero ($t_{\text{launch\_host}} \to 0$), so only pure device execution time $t_{\text{GPU}}$ and surrounding memory-layout conversions transfer to end-to-end latency.

At medium batched prefill (`B=16, T=512, H=32, H_kv=8, D=128`, causal GQA, BF16 on `sm_100`), arithmetic intensity saturates Tensor Core throughput:
- Incumbent vs candidate GPU-only event time: `0.0686 ms` vs `0.0685 ms` (`1.001x`, tie).
- Eager host wall-clock ratio: `1.5x` (pure host-dispatch artifact).
- End-to-end captured-graph delta: `-0.33 ms` (`1.007x`), attributable solely to avoiding an output layout transpose/copy via native token-major (`NHD`) output.
- Short-sequence regime (`T=128`): tail effects and kernel launch structure give `1.77x` GPU-time speedup, but attention occupies too small a fraction of total step time to move end-to-end latency materially (`-0.37 ms`).

Even under direct-launch execution with large attention exposure (e.g., `~3.67 ms` long-sequence attention), GPU exposure only establishes eligibility; actual wins still require GPU-event plus end-to-end proof.

## Actionable Rule
1. Never accept a same-precision kernel swap based on isolated eager host wall-clock timing when the target workload runs under graph replay.
2. Require two measurements before adopting an attention kernel replacement: (a) device-only GPU event timing across target `(B, T, H, H_kv, D)` shapes, and (b) full end-to-end timing in the actual execution mode (captured graph or direct launch).
3. Only pursue same-precision attention substitution when the incumbent is well below Tensor Core roofline, or when the candidate eliminates adjacent layout transposes or fuses a lower-precision (e.g., FP8) epilogue.

## Verification & Falsifier
- Bracket only the candidate kernel with hardware GPU events (`cudaEventRecord` / `nsys` kernel duration) after warmup and compute the GPU-time ratio.
- Verify numerical parity (`max_abs <= 5e-4` in BF16) and deterministic graph replay (`max_abs = 0.0` across repeated replays).
- Falsifier: if GPU-time ratio is `~1.0x` and no surrounding transpose/copy is removed, end-to-end graph replay cannot exceed layout-savings delta.

## Pitfalls
- Comparing eager wall-clock across two kernels with different host wrapper depths measures CPU API overhead, not SM efficiency.
- Tail-effect wins at short `T` (e.g., `T=128`) rarely scale to end-to-end gains because GEMMs dominate step wall time at short contexts.
- Graph-replay eligibility requires verifying zero dynamic host allocations or stream synchronizations inside the kernel wrapper.
