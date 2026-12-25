---
id: metal-mpp-cooperative-operand-contract
op: gemm.projection
technique: cooperative-matrix-operand-and-lifetime-verification
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M4+, Metal Performance Primitives / cooperative matrix ISA)
regime: custom cooperative-tensor GEMM and staged threadgroup-memory attention/projection kernels
verdict: CONDITIONAL
effect: Enforces explicit SDK/ISA verification of cooperative operand qualifiers, bounds-mask predicates, execution scope, and collective scratch completion before kernel deployment, preventing compile faults and silent shared-memory reuse races.
model-scope: transformer projections and attention kernels using cooperative matrix primitives
preconditions: exact GPU SDK/compiler version pinned; supported device/threadgroup operand type overloads and execution scopes inspected directly in SDK headers; collective completion semantics verified prior to overwriting staged threadgroup scratch
failure-modes: passing unsupported `const` qualified BF16 operands to cooperative matrix overloads; calling guessed bounds-mask APIs instead of verified predicates (e.g., `is_valid_element`); assuming multi-SIMD GEMM execution scope transfers to cooperative input reductions in attention; overwriting staged threadgroup scratch after thread exit without an explicit collective completion barrier
---

## Hardware & Mathematical Mechanism

Hardware cooperative matrix primitives (e.g., Metal Performance Primitives / SIMD-group tensor ops) distribute matrix tiles across threads in a SIMD group or threadgroup with strict static ABI and synchronization contracts:

1. **Operand qualification and bounds predicates:** Cooperative tensor descriptors bind directly to hardware tile load/store instructions whose compiler overloads are strictly typed. Passing `const`-qualified BF16 device/threadgroup pointers or calling non-existent mask helpers causes front-end compilation failure; valid boundary handling requires the SDK's exact supported predicate (e.g., `is_valid_element`) and exact non-const/typed overload signatures.
2. **Execution-scope non-transferability:** A cooperative GEMM operator validated at multi-SIMD threadgroup scope does **not** imply that cooperative input-staging or cooperative reduction primitives (such as attention softmax/QK staging) support the same execution scope or tensor constructor/stride layout.
3. **Collective completion vs scratch lifetime:** Hardware cooperative ops may permit independent thread entry/exit at the language level, which is **necessary** for divergence tolerance but **insufficient** to guarantee that all lanes have finished consuming staged threadgroup scratch memory. Overwriting shared scratch immediately upon a lane's return from a cooperative op without an explicit collective completion guarantee or `threadgroup_barrier` produces silent data races.

## Actionable Rule

1. Pin the exact GPU compiler/SDK version and audit the installed primitive headers directly before designing a cooperative-operand kernel; never extrapolate API names, overload qualifiers, or tensor stride representations from documentation summaries.
2. Verify both the overload signature **and** whether its implementation body is concrete vs an opaque external declaration before relying on staged device/threadgroup BF16-to-FP32 cooperative paths.
3. Explicitly separate **thread-level return** from **collective scratch consumption completion**: insert full threadgroup memory barriers before reusing any staged scratch buffer unless the hardware/SDK explicitly documents collective completion on return.
4. Benchmark paired end-to-end and op-level latency only after compilation and exact numerical parity succeed; never treat a single completed run or aborted compile duration as latency evidence.

## Verification & Falsifier

- Compile against the exact pinned SDK/architecture target and inspect emitted GPU shader disassembly/register counts to confirm hardware cooperative matrix instructions actually emit (not scalar fallback).
- Verify exact or machine-epsilon numerical parity (e.g., exact decoded output / FP64 reference) across boundary/non-tile-multiple shapes to exercise `is_valid_element` masking.
- Stress-test staged threadgroup scratch reuse under randomized/repeated runs (and GPU race-checking tools where available) to falsify missing completion barriers.

## Pitfalls

- Compilation faults from wrong qualifiers (`const` BF16) or API names reflect interface errors, not hardware inability of cooperative primitives to accelerate GEMM.
- Treating header comments about independent thread entry/exit as a memory-lifetime guarantee causes nondeterministic shared-memory corruption.
- Validating a cooperative GEMM kernel at one tile shape does not prove cooperative attention reductions share the same supported execution scope.
