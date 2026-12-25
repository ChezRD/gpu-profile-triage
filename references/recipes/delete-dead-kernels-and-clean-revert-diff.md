---
id: delete-dead-kernels-and-clean-revert-diff
op: kernel.hygiene
technique: dead-kernel-elimination-and-binary-audit
bottleneck: measurement
hardware: GPU (architecture-agnostic)
regime: iterative CUDA/GPU kernel development and rollback verification
verdict: WIN
effect: Deleting rejected __global__ kernels immediately and diff-verifying rollbacks guarantees zero dead-code fatbin bloat, constant-bank drift, or stale dispatch paths leaking into baseline benchmarks.
model-scope: any
preconditions: Iterative kernel optimization workflow with compiled device binaries (`cubin`/PTX/metallib) and version-controlled source snapshots.
failure-modes: Retaining rejected kernels behind dead flags bloats binary/JIT compile time, shifts constant memory or symbol tables, and causes silent baseline regressions via partial manual rollbacks.
---

## Hardware & Mathematical Mechanism

When rejected experimental `__global__` kernels or fallback variants are left in compiled translation units behind inactive branches or compile-time switches:

1. **Device binary & constant-bank pollution:** Unused kernels remain embedded in the fatbin/PTX sections, increasing module load time, driver JIT compilation latency, and static constant-memory / symbol-table footprints (`__constant__` arrays, LUT tables) shared across the translation unit.
2. **Partial-rollback drift:** Manually reverting a failed optimization without diffing against the clean pre-experiment baseline frequently leaves behind mutated constants, altered launch-bound attributes (`__launch_bounds__`), or residual shared-memory declarations that silently alter register allocation or numerical outputs in surviving kernels.

Removing rejected device code immediately enforces a 1:1 bijection between live dispatch targets and compiled device entry points.

## Actionable Rule

1. Delete every rejected `__global__` kernel, unused `__constant__` table, and dead fallback branch immediately upon rejecting an experiment rather than gating it behind an inactive flag.
2. Diff-verify every rollback against the clean pre-experiment snapshot or commit so zero residual edits to constants, tile dimensions, or launch bounds survive.
3. Audit compiled device binaries to confirm that every emitted kernel symbol has at least one live dispatch site.

## Verification & Falsifier

- Inspect compiled device binaries with `cuobjdump --list-text <binary>` or `cuobjdump -elf <binary>` and cross-check against active kernel launch sites (`dead_global_kernel_count == 0`).
- Verify rollback cleanliness with a full source diff (`git diff <baseline>`) confirming zero unintended deltas in kernel headers, constant tables, or launch configurations.
- Falsifier: if `cuobjdump` lists entry points unreachable from live dispatch code, or if post-rollback register count/SASS (`nvdisasm`) differs from pre-experiment baseline, rollback hygiene has failed.

## Pitfalls

- Dead `__constant__` arrays in the same `.cu` file still consume constant cache bank space and can change compiler constant-bank offsets even if no active kernel reads them.
- Keeping "just in case" fallback kernels doubles compile-time PTX verification burden and obscures which kernel variant actually executed in a trace.
