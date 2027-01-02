---
id: xe1-igc2644-split-work-group-barrier-early-return-miscompile
op: gemm.projection
technique: igc-2644-split-work-group-barrier-early-return-miscompile-guard
bottleneck: accuracy-parity
hardware: Intel Arc / Xe1 (acm-g10 / DG2; Level Zero / IGC 26.44.40734.11)
regime: double-buffered OpenCL XMX/DPASW GEMM kernels using `cl_intel_split_work_group_barrier` (`intel_work_group_barrier_arrive`/`wait`)
verdict: ANTI
effect: Inserting any uniform early `return` or `continue` before `intel_work_group_barrier_arrive`/`wait` compiles cleanly with `0 B` spill and `0` warnings on IGC 26.44 yet silently corrupts 1.08M-9.65M output floats (`+33%..5.97x` slower) or hard-hangs the GPU past 120 s (`RC=124`); replacing kernel early-returns with host persistent grid sizing (`ny=N_Xe_cores`) achieves `4.18x` sparse pass-2 speedup (`-67.3 ms`, `diff=0`) while restricting `fused_eu_h2d` early-returns strictly to regular `barrier()` kernels.
model-scope: any OpenCL / SYCL / Level Zero XMX GEMM kernel using `cl_intel_split_work_group_barrier` on Intel IGC 26.44
preconditions: kernel enables `cl_intel_split_work_group_barrier` and contains a per-work-group `return;` or `continue;` (even uniform `get_group_id(1) < n_cp` before `__local` declarations) preceding `intel_work_group_barrier_arrive`/`wait`
failure-modes: silent multi-million-element numerical corruption with `0` compiler warnings and `0 B` spill, `2.6-5.97x` latency blowup, and hardware barrier deadlock exceeding `120 s` (`timeout RC=124`)
---

## Hardware & Mathematical Mechanism

Confirmed across three independent double-buffered XMX OpenCL kernels on live Intel Arc A750 (`acm-g10` / DG2, Level Zero / IGC `26.44.40734.11`):

| Kernel Class (`split_work_group_barrier`) | Inserted Uniform Guard | Build Diagnostics | Live Silicon Outcome |
|---|---|---|---|
| Persistent MoE fused gate+up XMX | Early `return`/`continue` on empty tile | `0 B` spill, `0` warnings | **`1,078,016-1,448,448` corrupted floats**, `2.521 -> 3.346 ms` (`+33%`) |
| Persistent MoE down-projection XMX | Early `return`/`continue` on empty tile | `0 B` spill, `0` warnings | **`9,652,213` corrupted floats**, `1.657 -> 2.270 ms` (`+37%`) |
| Fused MoE XMX + head-WG copy (`get_group_id(1) < n_cp`) | Early `return;` even above `__local` decls | `0 B` spill, `0` warnings | **`6,333,140-6,333,556` corrupted floats**, `2.60-5.97x` slower |
| Dense double-buffered `dpasw` GEMM | Uniform WG early `return;` before loop | `0 B` spill, `0` warnings | **Hard GPU barrier deadlock (`> 120 s`, `RC=124`)** |

1. **IGC `26.44` Split-Barrier CFG Miscompilation:** IGC's split-barrier lowering assumes uniform arrival/wait pairing across the kernel CFG. Introducing any early `return;` or `continue;` ahead of `intel_work_group_barrier_arrive` / `intel_work_group_barrier_wait` — even on a 100% work-group-uniform predicate placed before `__local` declarations — miscompiles barrier synchronization without emitting any warning or register spill.
2. **Safe Host-Side Persistent Grid Sizing (`WIN`):** Instead of skipping empty persistent tiles with a kernel early-exit inside `split_work_group_barrier` kernels, cap the host launch grid directly to the physical Xe-core count (`ny = 28` on 28-XC DG2 for fused gate+up, `ny <= 336` for down-projection): sparse pass-2 runtime dropped **`4.18x`** (`1.636 -> 0.391 ms/L`, `-67.3 ms` over 40 layers, **`diff=0` bit-exact**).
3. **Regular `barrier()` Boundary for `fused_eu_h2d`:** Intra-kernel head-WG early-return (`if (wg < n_cp) { ...; return; }`) is safe strictly in kernels using standard `barrier(CLK_LOCAL_MEM_FENCE)` (verified `diff=0`, `0 B` spill across recurrent scan, norm+quant, and codebook-dequant kernels). Note that whole-grid trivial exits (`if (iters <= 0) return;`) where zero work-groups reach the barrier do not trigger the bug.

## Actionable Rule

1. Forbid any per-work-group `return;` or `continue;` preceding `intel_work_group_barrier_arrive` / `intel_work_group_barrier_wait` (`cl_intel_split_work_group_barrier`) on IGC `26.44`.
2. Control empty-tile skipping from the host dispatch grid (`ny = N_Xe_cores`) instead of kernel-side early returns, and inject intra-kernel `fused_eu_h2d` head-WG copy exits exclusively into standard `barrier()` kernels.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src>` — statically flags `SPLIT_BARRIER_EARLY_RETURN` / `AUDIT_XE_SPLIT_BARRIER_RETURN` (`HIGH`).
- Gate any edit to a `cl_intel_split_work_group_barrier` kernel with an isolated bit-exact (`diff=0`, seeded PRNG) microbenchmark and bounded timeout (`<= 30 s`) before integration.
- **Falsifier:** On future IGC releases (`> 26.44`), re-run the isolated `diff=0` + bounded-timeout probe with an early-return kernel before lifting this ban.

## Pitfalls

- Because IGC `26.44` emits `0` warnings and `0 B` spill on the miscompiled binary, relying on build logs or latency-only microbenchmarks misses millions of silently corrupted output floats.
- Moving a uniform early-return guard (`get_group_id(1) < n_cp`) above `__local` declarations does **not** avoid the miscompile.

## Related Recipes

- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [compute-sanitizer-cp-async-and-divergent-sync-hazards](../cuda-microarch/compute-sanitizer-cp-async-and-divergent-sync-hazards.md)
