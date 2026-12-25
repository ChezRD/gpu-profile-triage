# `default-stream-implicit-sync-serializes-side-streams`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Launching any kernel or copy on the legacy default stream (`stream 0`) implicitly acts as a full barrier across all blocking streams (`cudaStreamCreate`), serializing independent multi-stream kernels (`21.21 ms` vs `9.55 ms` concurrent, `2.22x` slowdown) and aborting CUDA Graph capture (`cudaErrorStreamCaptureImplicit`).

## Mechanism & Math
Under CUDA's legacy default-stream semantics, `stream 0` synchronizes implicitly with every *blocking* stream created via `cudaStreamCreate(&s)` (or `cudaStreamDefault`). When stream `A` and stream `B` execute independent small-grid kernels (e.g., `4 CTAs` each on a 34-SM GPU), any intervening work issued on `stream 0` (even a 1-thread kernel, `cudaMemset`, or a library call unaware of the caller's stream) forces `stream 0` to wait for `A` to drain and forces `B` to wait for `stream 0` to drain:
$$T_{\text{serialized}} = T_A + T_{0} + T_B \approx 2 T_{\text{concurrent}}.$$
Compiling with `--default-stream per-thread` only isolates `stream 0` across *different host threads* — on the **same** host thread, `cudaStreamCreate` blocking streams still serialize against that thread's default stream. Furthermore, during CUDA Graph capture on a side stream, touching legacy `stream 0` (including lazily initializing allocator/vendor GEMM library state on `stream 0`) immediately invalidates capture with `cudaErrorStreamCaptureImplicit` (906).

## Actionable Rule
1. Allocate all worker/side streams with `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` — never bare `cudaStreamCreate(&s)`.
2. Ensure every kernel, `cudaMemcpyAsync`, `cudaMemsetAsync`, and external library handle (`vendor-library stream binding`, custom C-ABI op) explicitly receives the active non-blocking stream; treat `stream == 0` in hot paths as a defect.
3. Warm up lazy library handles and allocator pools on the non-blocking capture stream *before* entering `cudaStreamBeginCapture`, and use `cudaEventRecord(ev, stream)` + `cudaStreamWaitEvent(other_stream, ev, 0)` (never `cudaEventRecord(ev)` with default stream 0) for fork/join dependencies.

## Verification & Falsifier
- **Silicon probe (`sm_89`, RTX 4060 Ti):** Two independent 4-CTA compute kernels across 10 iterations took `21.211 ms` with an intervening 1-thread `stream 0` kernel on blocking streams (`18.910 ms` even under `--default-stream per-thread`), vs `11.456 ms` (`1.85×`) with `cudaStreamNonBlocking` (`9.306 ms` under per-thread) and `9.552 ms` (`2.22×`) with zero `stream 0` calls.
- **Falsifier:** Inspect `nsys` `CUPTI_ACTIVITY_KIND_KERNEL` by `streamId`: if kernels on distinct `streamId`s never overlap in `[start, end]` and `streamId == 0` / default-stream operations appear between them, legacy stream serialization is confirmed.

## Pitfalls
- Calling `cudaEventRecord(ev)` without the second `stream` argument silently records on `stream 0`, creating a cross-stream barrier on blocking streams.
- Side-stream fork/join inside CUDA Graph capture requires *both* entry wait (`side.wait(capture)`) and exit wait (`capture.wait(side)`) before `cudaStreamEndCapture`, otherwise capture fails with `StreamCaptureUnsupported` (900) or `StreamCaptureUnjoined` (904).
