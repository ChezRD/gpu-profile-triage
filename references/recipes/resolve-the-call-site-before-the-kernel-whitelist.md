---
id: resolve-the-call-site-before-the-kernel-whitelist
op: e2e.pipeline
technique: call-site-dispatch-audit
bottleneck: measurement
hardware: GPU (architecture-agnostic)
regime: vendor/runtime kernel dispatch across prefill and decode phases
verdict: ANTI
effect: Inspecting static configuration flags or kernel whitelists without tracing the live call site falsely diagnoses missing fast paths; in audited reviews, zero of three suspected dispatch gaps survived live call-site and device-trace verification.
model-scope: any
preconditions: diagnosing suspected kernel fallback, sub-optimal dispatch, or missing fused path across prefill/decode
failure-modes: reading model/runtime config flags as proof of which GPU kernel executed; checking a dispatch whitelist without capturing actual runtime shape, stride, alignment, dtype, and execution phase; patching a dead or unreached dispatch branch
---

## Hardware & Mathematical Mechanism
GPU kernel dispatchers select implementations dynamically from a multi-dimensional runtime tuple:
$$\text{kernel} = \mathcal{D}(\text{call\_site},\; \text{phase},\; \text{shape}(B, T, H, D),\; \text{strides},\; \text{alignment},\; \text{dtype},\; \text{arch})$$
A static configuration flag or model hyperparameter constrains at most one coordinate of that tuple. Two common illusions arise when auditing whitelists from configuration alone:
1. **Unreached branches:** The suspected "slow" path is never invoked at the live call site because an earlier fusion, shape guard, or phase branch already routes execution to a fast kernel.
2. **Hidden disqualifiers:** Even when a config flag enables a fast kernel, a non-contiguous stride, misaligned row width, unexpected `T=1` vs `T>1` phase, or promoted dtype silently forces fallback inside the dispatcher.

In empirical audits of suspected dispatch gaps, tracing the actual call site and device execution showed that **0 of 3** suspected missing-kernel gaps existed in reality—saving wasted kernel-engineering cycles.

## Actionable Rule
1. Always trace the exact live call site first and log `(phase, shape, strides, dtype, alignment)` on real workload inputs before inspecting or modifying any kernel dispatch whitelist.
2. Confirm the exact physical GPU kernel symbol executing on device via a hardware profiler trace (`nsys` / `ncu` / GPU command-buffer profiler) rather than inferring execution from config flags or static source inspection.
3. Only patch a dispatch whitelist or write a replacement kernel after the hardware trace proves a slow fallback symbol is actively running on the hot path and accounts for a material fraction of GPU time.

## Verification & Falsifier
- Capture a device kernel trace (`nsys profile` or platform GPU profiler) on the exact target prompt/decode shape and match each hot kernel symbol back to its host call site.
- Assert call-site hit counters (`calls > 0`) for any newly wired fast path; if `calls == 0`, the patch never executed.

## Pitfalls
- Auditing a prefill dispatch table when the bottleneck actually occurs in a separate decode call site (or vice versa).
- Assuming a contiguous tensor layout from logical shape `(B, T, H, D)` without inspecting physical byte strides and pointer alignment.
