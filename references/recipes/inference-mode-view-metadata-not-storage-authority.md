---
id: inference-mode-view-metadata-not-storage-authority
op: e2e.pipeline
technique: physical-storage-alias-verification
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic, CUDA/unified memory)
regime: autograd-disabled inference graphs validating zero-copy tensor views for in-place/fused kernels
verdict: ANTI
effect: Relying on private autograd view-tracking metadata (`base`/`is_view`) as a zero-copy alias guard falsely aborts valid zero-copy inference graphs because autograd-disabled modes clear view provenance while preserving identical device storage pointers, byte offsets, and shared mutations.
model-scope: any
preconditions: runtime executes with differentiation/autograd tracking disabled; fused or in-place kernels require verified zero-copy aliasing between input/output tensor views
failure-modes: rejecting valid zero-copy views when autograd-disabled execution clears private view-tracking flags; accepting element `data_ptr` equality alone without checking storage offset, byte span, and strides; proving static pointer identity without verifying shared mutation visibility or zero-allocation construction
---

## Hardware & Mathematical Mechanism

Runtime tensor frameworks separate **differentiation provenance metadata** (whether a tensor was derived via a differentiable view op from a parent tensor) from **physical device memory aliasing** (whether two tensor descriptors address the same device allocation).

When inference executes with autograd disabled to eliminate host graph-tracking overhead, zero-copy contiguous views intentionally clear provenance fields (`base == null`, `is_view == false`) even though:
- Both tensors share the exact same underlying device allocation (`storage_ptr`) and element address (`data_ptr`),
- Their byte offsets, logical spans (`nbytes`), shapes, strides, and dtypes match, and
- Any device write through one descriptor is immediately visible through the other.

Using provenance flags to gate zero-copy kernel fusion therefore fails deterministically in inference mode while silently passing in autograd-enabled unit tests.

## Actionable Rule

Validate zero-copy aliasing strictly through physical memory and behavioral invariants rather than autograd metadata:

1. **Base & element addresses:** Assert identical `data_ptr` and underlying allocation base pointer (`storage_ptr`).
2. **Span & layout:** Assert identical `storage_offset`, logical byte span (`nbytes`), shape, strides, dtype, device, and contiguity contract.
3. **Pre-mutation byte identity:** Confirm raw contents match immediately prior to the consuming kernel.
4. **Shared-mutation proof:** Mutate a sentinel element through one handle and observe the change through the aliased handle.
5. **Zero-copy construction:** Confirm view creation triggers zero device allocations, zero `cudaMemcpy`, and zero copy kernels.

## Verification & Falsifier

- Run the alias validation suite explicitly under autograd-disabled inference mode (not only default eager mode) and inside captured GPU graph replay.
- Inspect allocator counters and `nsys` traces during view construction to prove zero allocations and zero device copy kernels.
- Note that proving physical storage aliasing verifies memory safety only — downstream fused kernel math and end-to-end latency must still be verified independently.

## Pitfalls

- Checking `data_ptr` alone is unsound: two views can share a starting address while differing in strides, contiguity, or logical byte span (e.g., sliced or transposed views).
- Checking pointer identity at graph setup time without testing shared mutation misses silent copy-on-write fallbacks triggered inside a consumer op.
- Passing zero-copy alias validation never waives numerical parity or end-to-end latency verification for the fused kernel consuming the view.
