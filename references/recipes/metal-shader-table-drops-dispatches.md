---
id: metal-shader-table-drops-dispatches
op: profiling.methodology
technique: dual-table-gpu-trace-coverage-reconciliation
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core)
regime: GPU system trace profiling with shader-profiler intervals and command-buffer GPU execution intervals across decode, verify, and 100K prefill
verdict: CONDITIONAL
effect: Shader-profiler trace tables can silently omit executed dispatches (e.g., recording 24/48 loop-mix dispatches and 0/64 attention-side RMSNorms), creating phantom 4-39 us "stall" gaps and overstating 100K prefill GPU idle threefold (5.5 s from shader rows vs 1.8 s true idle from command-buffer intervals).
model-scope: any GPU workload profiled with per-shader sampling/interval tables
preconditions: GPU trace captures both a per-shader execution table and a process-level command-buffer GPU busy interval table.
failure-modes: Treating shader-free windows inside a command encoder as GPU stalls; computing total GPU idle time as wall_time minus the union of shader-table intervals; trusting per-operator shader totals without reconciling recorded dispatch counts against actual code-issued dispatch counts.
---

## Hardware & Mathematical Mechanism

Unified-memory GPU system profilers (e.g., `xctrace` GPU system traces) emit two distinct timeline tables with different fidelity guarantees:
1. **Command-buffer GPU-interval table:** Hardware-level process execution spans recording when the GPU was actively executing work for the process (accurate total GPU busy/idle time, no per-kernel names).
2. **Shader-profiler interval table:** Per-dispatch kernel attribution records. Under dense dispatch streams—especially immediately after specific copy/residual pipelines—the shader profiler can **silently drop** executed dispatches even when other dispatches sharing the exact same pipeline name are recorded normally.

Dropped shader rows create two severe attribution errors:

| Workload | Shader-Profiler Observation | Ground Truth Reconciliation | Diagnostic Error Avoided |
| --- | --- | --- | --- |
| `1K` speculative verify | Loop-mix recorded `24/48` dispatches; attention-side `rms_fused` `0/64`; apparent gaps of `30.5 / 11 / 4.2 us` | Untraced cost of missing kernels = `38.4–39.0 us`, matching gap durations | Falsified phantom GPU stall hypothesis |
| `100K` long prefill | Union of shader rows = `20.40 s` busy $\Rightarrow$ apparent idle `5.5 s` | Command-buffer GPU intervals = `23.92 s` busy $\Rightarrow$ true idle `1.8 s` | Prevented `3x` overstatement of GPU idle headroom |

Mathematically, if $B_{\text{CB}}$ is total command-buffer GPU busy time and $B_{\text{shader}} \le B_{\text{CB}}$ is the union of recorded shader intervals, the unattributed duration $\Delta B = B_{\text{CB}} - B_{\text{shader}}$ is **unrecorded GPU work**, not idle time:

$$T_{\text{idle,true}} = T_{\text{wall}} - B_{\text{CB}}, \qquad T_{\text{dropped\_work}} = B_{\text{CB}} - B_{\text{shader}}$$

## Actionable Rule

1. Always reconcile per-kernel dispatch counts in the shader-profiler table against static/runtime dispatch counts from the executed layer schedule before trusting operator breakdowns.
2. When recorded counts fall short of dispatched counts, measure the missing kernel chain untraced at production shapes and assign its time to an explicit unrecorded-kernel bucket.
3. Compute GPU utilization and idle headroom **exclusively** from the process-level command-buffer GPU-interval table, never from the union of shader-profiler rows.
4. Investigate a timeline gap as a real hardware/host stall **only** if it appears as idle in both the command-buffer table and after accounting for all dispatched kernels.

## Verification & Falsifier

- Compare `count(shader_rows[kernel])` vs `expected_dispatches[kernel]` for every kernel family in one full step; flag any ratio `< 1.0`.
- Assert `(B_CB - B_shader) / B_CB` is reported explicitly on every profile summary; if `> 2%`, shader-only percentages cannot be used to close optimization headroom.

## Pitfalls

- Assuming that because some instances of a shader pipeline appear in the trace, all instances of that pipeline were captured—drops can correlate deterministically with the immediately preceding kernel.
- Launching host-dispatch or barrier optimizations to chase a `5.5 s` "idle gap" that is actually `3.7 s` of active, unrecorded GPU kernels.
