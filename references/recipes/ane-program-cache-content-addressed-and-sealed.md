---
id: ane-program-cache-content-addressed-and-sealed
op: e2e.pipeline
technique: content-addressed-sealed-program-cache
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, M1-M4)
regime: model load initialization vs steady-state request execution (heterogeneous GPU + NPU)
verdict: CONDITIONAL
effect: Moves NPU graph compilation entirely off the request critical path and prevents silent artifact drift via content-addressed caching, atomic directory publish, and post-load sealing.
model-scope: any heterogeneous GPU + NPU model
preconditions: NPU compiles static-shape FP16 programs ahead of inference; runtime supports separate host-accessible artifact storage and immutable sealing after load
failure-modes: Missing compiler or serializer version in cache key serves stale binaries; non-atomic writes corrupt shared cache; assuming on-disk cache presence implies live NPU residency causes hidden first-request latency spikes; omitting NPU memory from unified-memory budgets triggers OS memory pressure
---

## Hardware & Mathematical Mechanism
Heterogeneous unified-memory SoCs partition execution across a GPU (often BF16/FP16) and a dedicated neural coprocessor (NPU, typically static-shape FP16). NPU graph compilation is expensive and non-trivial in wall-clock latency, so compiling lazily inside request timing corrupts latency distributions and masks true kernel execution time.

On unified memory, total physical footprint is:
$$M_{\text{total}} = M_{\text{GPU\_allocator}} + M_{\text{NPU\_runtime}} + M_{\text{host\_buffers}}$$
The NPU runtime allocates its own private wired/managed buffers outside the GPU allocator's accounting ledger. Furthermore, a compiled program stored on disk only eliminates compilation overhead; loading and making the executable resident on the NPU hardware is a distinct state transition.

## Actionable Rule
1. Compile and warm NPU programs strictly during model load, never inside timed request execution.
2. Key the content-addressed artifact cache by a cryptographic digest of **every** compilation input: weight digest, static tensor shapes/dtypes, internal serialization format version, and NPU compiler/OS runtime version.
3. Publish compiled packages atomically by writing into a sibling temporary directory and committing via atomic directory rename.
4. Seal the program registry after load completion so subsequent code paths cannot silently recompile or swap the measured NPU binary.
5. Track GPU allocator memory and NPU runtime memory independently against the unified physical RAM ceiling.

## Verification & Falsifier
- Verify zero NPU compilation calls occur after the load barrier by tracing runtime compile entrypoints during request loops.
- Falsify cache-key completeness by perturbing a weight tensor, shape, or format version and confirming a cache miss and clean rebuild.
- Verify live NPU residency via first-request vs steady-state latency deltas; measure unified RSS at OS level (`vmmap` / memory footprint counters) alongside GPU allocator counters.

## Pitfalls
- An existing on-disk compiled package proves only that a prior build completed, not that the executable is loaded or resident in NPU SRAM/DRAM.
- Unsealed caches allow fallback recompilation under shape mismatch to silently invalidate benchmark attribution.
- Ignoring NPU runtime allocations underestimates peak unified-memory pressure and can induce swap or GPU buffer eviction.
