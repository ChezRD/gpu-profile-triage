---
id: mlx-foreign-provider-ordering-and-array-lifetime
op: gemm.projection
technique: untracked-buffer-event-bracketing-and-completion-lifetime-pinning
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1 Pro)
regime: BF16 batch=1 linear projections (M=1, M=2) interoperating a lazy GPU runtime with a foreign GPU compute library on a shared command buffer
verdict: CONDITIONAL
effect: Achieves 100% bit-exact operator parity across 1,560 saved-input calls (3,407,872 values exact vs 308 diffs on baseline) with zero data races under allocator pressure, while establishing that isolated operator exactness does not guarantee full-model parity or speedup.
model-scope: any
preconditions: Host lazy runtime uses untracked GPU buffers and concurrent compute encoders sharing a command buffer with an external/foreign GPU library under fixed shape, dtype, layout, and single-stream contracts.
failure-modes: Assuming a shared command buffer implies memory ordering across untracked buffers and concurrent encoders; retaining only a native GPU buffer handle without keeping the host allocator's data-owner alive until GPU completion; validating only on drained/synchronized inputs (hides hazards); marking outputs as runtime temporaries (skips fence publication).
---

## Hardware & Mathematical Mechanism
When a lazy unified-memory GPU runtime delegates a single operator (e.g., BF16 linear projection) to a foreign GPU library on the same command buffer, two independent hardware/runtime hazards arise:

1. **Hazard ordering across concurrent encoders & untracked buffers:** Modern GPU command encoders can execute dispatches concurrently when buffers are marked *untracked* (bypassing driver automatic hazard tracking). Encoding a foreign compute library call directly onto the shared command buffer without explicit encoder boundaries and GPU events creates read-after-write and write-after-read races against upstream lazy producers and downstream consumers.
2. **Allocator lifetime vs GPU completion:** A lazy runtime's caching allocator may recycle backing memory as soon as host-side tensor references drop—*before* the GPU command buffer finishes executing. Retaining only a raw low-level GPU buffer wrapper does not keep the runtime allocator's owning block handle alive unless explicitly pinned until command-buffer completion.

A sufficient race-free, lifetime-safe bridge protocol executes entirely asynchronously (zero CPU commit/wait inside the encode step):
1. Encode a tracked input-marker dispatch on the runtime's compute encoder, then close that encoder.
2. Bracket the foreign library's encoding with fresh same-buffer GPU event `signal` and `wait` operations (closing the foreign encoder on exception paths too).
3. Allocate the output as a **non-temporary** tensor (so runtime temporary-cleanup does not exclude it from fence sets) and publish it with a tracked output-marker dispatch.
4. Register a GPU command-buffer completion handler retaining the runtime allocator's ownership handles (inputs, output, scratch) plus native buffer aliases until the GPU completes.

## Actionable Rule
1. Before bridging a foreign GPU library into an untracked-buffer lazy runtime, audit four contracts: allocator ownership type, encoder hazard tracking mode, public GPU event APIs (headers alone do not prove dynamic symbol export), and command-buffer submission ownership.
2. Never commit or CPU-wait inside the foreign operator's GPU encode callback; enforce ordering strictly via tracked marker dispatches + GPU events and retain allocator data owners in the command-buffer completion callback.
3. Require end-to-end model accuracy and latency validation separately from operator parity—bit-exact isolated GEMM substitution (`3,407,872 / 3,407,872` exact) can still fail full-model downstream parity or yield zero speedup.

## Verification & Falsifier
- **Live-hazard stress suite (never test drained inputs alone):** Validate across:
  1. Unsynchronized lazy upstream producers and earlier command-buffer producers.
  2. Fan-out to multiple downstream consumers and chained native operators.
  3. Non-zero buffer byte offsets and strided views (plus negative controls).
  4. Dropping host input/scratch references immediately under aggressive allocator reuse pressure to trigger use-after-free races if ownership pinning is missing.
  5. Controlled host exception paths to confirm clean encoder teardown.
- **Full-model gate:** Verify end-to-end model outputs and latency separately; do not extrapolate from `M = 1, 2` single-stream operator parity to arbitrary shapes, multi-stream execution, or full-model gains.

## Pitfalls
- **Drained-input false green:** Calling synchronize/eval on inputs before invoking the foreign op eliminates all in-flight command-buffer overlap and completely conceals missing event fences.
- **Header-vs-symbol trap:** Internal runtime event wrappers may appear in C++ headers without being exported in the dynamic library; rely on public GPU event primitives.
- **Sufficient != minimal:** Including input/output marker dispatches plus event signal/wait guarantees safety, though tighter barrier elimination requires a dedicated hazard-minimality audit per runtime version.
