---
id: metal-shader-registration-history
op: e2e.pipeline
technique: launch-history-pc-sample-attribution
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M4-class)
regime: GPU hardware program-counter (PC) sampling and host-vs-device timeline attribution during diffusion/image-generation workloads
verdict: CONDITIONAL
effect: Retaining shader-registration history from process launch turned 0 mapped shader intervals (3 s circular window) into 1,017 mapped intervals (and 5,523 rows on a 35 s capture), while exposing why unresolved sample intervals cannot prove GPU idle or end-to-end GEMM share.
model-scope: diffusion transformer, any GPU compute pipeline
preconditions: GPU profiler collects periodic PC samples and maps addresses via pipeline-creation registration events
failure-modes: Rolling/circular capture windows discard earlier pipeline registration records so samples appear unnamed; stale profiler device IDs invalidate capture metadata; equating uncovered sample gaps to GPU idle or equating enclosing wall spans to pure GEMM work fabricates false optimization ceilings
---

## Hardware & Mathematical Mechanism
Hardware PC-sampling profilers resolve raw instruction addresses to human-readable kernel/shader names by joining periodic counter samples against pipeline-registration metadata emitted when each shader binary is compiled or loaded at startup:
$$\text{Symbolized Sample} = \text{PC\_Sample}(t) \bowtie \text{Pipeline\_Registry}(t_{\text{load}} \le t)$$
If a profiler uses a short rolling circular ring buffer (e.g., `3 s`), pipeline registration events emitted during startup are evicted while later execution samples survive—producing `0` symbolized intervals on the exact same workload that yields `1,017` mapped intervals (`5,523` rows over a `35 s` full capture) when full launch history is preserved.

Crucially, even fully symbolized PC-sample intervals do **not** directly establish an end-to-end speedup ceiling:
- **Uncovered sample time $\ne$ GPU idle:** In a `340.276 ms` execution block, the union of resolved shader intervals covered `193.819 ms`, leaving `146.457 ms` uncovered. Uncovered time reflects sampling blind spots, unmapped dispatch overhead, or sub-sample intervals—not proven SM idleness.
- **Sample work $\ne$ enclosing span:** Resolved GEMM sample time (`155.616 ms`) cannot be inflated to its larger enclosing wall interval or extrapolated directly as full-workload GEMM share.
- **Conflated host sync time:** On a host-only trace where synchronous stream `eval`/wait calls accounted for `430.665 s` out of `430.989 s` (`0.324 s` host graph construction outside sync), that `eval` bucket combines host scheduling, JIT compilation, actual GPU execution, and synchronization waits—so it cannot distinguish host overhead from device compute.

## Actionable Rule
1. Disable rolling circular buffers when collecting GPU PC-sample traces; capture from process launch (bounded to fit host memory) so all shader/pipeline registration records remain intact.
2. Verify the target GPU device ID, process PID filter, and recording metadata in a fresh task-local capture configuration rather than reusing stale host templates.
3. Keep three metrics strictly separated in analysis: (a) resolved per-kernel sample-work ranking, (b) interval coverage ratio (`covered / block_wall`), and (c) end-to-end wall latency. Never infer ALU/memory saturation or idle-gap ceilings from kernel names or sampled durations alone.
4. Label truncated captures explicitly as partial when hitting a time or memory recording cap, and preserve both device-completion status and post-validation status.

## Verification & Falsifier
- Confirm non-zero symbolized shader rows (`> 0` mapped intervals) and matching target PID/device metadata before interpreting any hardware-counter trace.
- Falsifier: if `covered_interval_union << enclosing_wall_time`, cross-check against hardware command-buffer timestamps (`GPU busy` vs `wall`) before claiming GPU idle gaps.

## Pitfalls
- Late attachment after model warmup misses shader registration events identically to a circular buffer eviction, yielding unmapped raw PC samples.
- Long unbounded launch captures grow rapidly in host RAM during trace save; bound capture duration to a representative warmup + steady-state window.
- Treating host synchronous-wait time (`430.665 s`) as "host wrapper overhead" misdirects optimization away from actual device kernels executing underneath the wait.
