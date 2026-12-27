---
id: metal-profiler-enablement-needs-recorded-device-evidence
op: e2e.pipeline
technique: profiler-capture-readiness-verification
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M1 Pro; generalizes to any GPU hardware-counter profiler)
regime: headless GPU hardware-counter and shader-timeline profiling
verdict: CONDITIONAL
effect: Valid trace captures with Shader Timeline explicitly Enabled can still export zero timed shader rows when the selected hardware counter profile is unsupported on the target GPU; recorded config flags and non-empty timed device rows must be verified independently before drawing any performance conclusion.
model-scope: any GPU workload profiled for kernel timing, occupancy, or memory-traffic attribution
preconditions: exclusive GPU ownership during capture; device profiler plugins initialized; both recorded trace settings and exported timed-shader schema inspected on the target SKU
failure-modes: treating CLI `--help` or license acceptance as capture readiness; assuming an enabled template boolean guarantees supported counter collection; interpreting empty timed-shader tables as zero GPU work; joining shader metadata to timed events by non-unique numeric shader ID
---

## Hardware & Mathematical Mechanism

GPU hardware-counter profilers have three distinct failure layers between invocation and valid attribution:

1. **Device-plugin initialization:** A profiler binary can pass license checks and list templates while failing to enumerate the GPU device due to uninitialized first-launch components or unresolved weak symbols in device plugins.
2. **SKU-specific counter profile support:** Enabling a public trace setting (e.g., `Shader Timeline = Enabled`) in a local template only instructs the recorder to *request* collection. If the requested hardware counter group is unsupported on the specific GPU silicon generation (e.g., M1 Pro vs newer Apple Silicon), the trace completes cleanly with `Enabled` recorded in metadata while exporting **zero timed shader rows**.
3. **Non-unique schema keys:** Shader registration records provide pipeline identity only—never execution cost—and numeric shader IDs can be reused across distinct pipelines or passes, making raw numeric ID unsafe as a unique relational join key.

Consequently, an empty timed-shader table conveys **zero attribution information**: no inference about bottlenecks, DRAM traffic, register spills, or kernel runtime can be drawn from it.

## Actionable Rule

1. Require three separate receipts before trusting any headless GPU profile:
   - Exact target device enumeration confirmed in trace metadata (under exclusive GPU ownership).
   - Actual *recorded* trace settings inspected from the captured archive (not the requested CLI/template input).
   - Non-empty timed shader rows (`row_count > 0`, non-zero total GPU duration) for the target process.
2. Archive original tool errors, recorded device/settings metadata, raw trace files, parsed schema headers, and target-process-filtered records together.
3. Join timed execution events to shader/kernel identities using composite keys (e.g., pipeline address/UUID + command-buffer/encoder sequence), never a bare numeric shader ID.
4. When a counter profile reports unsupported on a specific GPU SKU, downgrade to a supported counter set or fall back to GPU timestamp queries / command-buffer duration probes rather than declaring the device unprofilable.

## Verification & Falsifier

- Run a minimal synthetic GPU kernel (known non-zero runtime, e.g., 5 ms matmul) through the exact profiling pipeline first; assert `timed_shader_rows > 0` and sum of shader durations matches wall-clock GPU time within $\pm 10\%$.
- Falsifier: if the synthetic 5 ms kernel produces `0` timed shader rows despite `Shader Timeline = Enabled` in the trace metadata, the selected counter profile is unsupported on that hardware and all captures using it are invalid.

## Pitfalls

- Interpreting an empty timed-shader export as "kernel was elided or took 0 us" instead of a counter-profile failure.
- Concluding that *all* hardware counters or profilers are broken on a GPU SKU when only one specific counter-profile selection was unsupported.
- Modifying global installed profiler templates instead of passing an explicit local template and verifying the recorded settings inside the output trace.
