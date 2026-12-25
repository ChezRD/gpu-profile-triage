---
id: attention-decode-kernel-swap
op: attention.decode
technique: attention-kernel-substitution-and-paged-scheduling
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell)
regime: decode, batch=1 short context (~384 tok) under static GPU graph capture vs paged batch decode (B=32-128, KV=1024-8192)
verdict: ANTI
effect: No measurable end-to-end win at B=1 short context because attention is ~2% of step time (~0.29 ms / 13.63 ms) and host-scalar kv_len breaks static graph capture; in the flipped paged-batch regime (B=32-128, KV=1k-8k), opaque BF16 pipe balancing (-11.7% to -13.7%) plus 2x wave oversubscription (-14.1%) yield up to -28.1% attention latency.
model-scope: any
preconditions: ANTI holds for static-graph decode where KV traffic is negligible relative to weight traffic; revisit only when paged KV, long context, or large batch makes KV reads dominant and the replacement kernel is graph-capturable and exact across all batch/context buckets.
failure-modes: Swapping to a kernel requiring host-side kv_len breaks static GPU graph capture (forcing zero-padding overhead or illegal mid-graph host sync); transferring warp-level sync/phase-fusion edits across occupancy shapes regresses latency; altering split-KV reduction counts or decode kernels changes floating-point rounding order and silently diverges greedy outputs.
---

## Hardware & Mathematical Mechanism
Decode attention optimization is governed by two hard constraints:

1. **Amdahl criticality (KV vs weight traffic):**
   `KV_bytes_per_step = batch * context * layers * 2 * kv_heads * head_dim * dtype_bytes`
   At `batch = 1`, `context = 384`, KV traffic is `~57 MB/step` vs `~8.8 GB/step` of dense model weights. Attention consumes `~0.29 ms/tok` (`~2%` of a `13.63 ms/tok` step), so even a zero-cost attention kernel cannot exceed a ~2% end-to-end speedup.
2. **Static graph capture compatibility:**
   Shape-dynamic decode kernels that read `kv_len` as a host scalar cannot execute inside a captured static GPU command graph without either padding to a worst-case length (destroying the cost model) or inserting an illegal host-device synchronization mid-graph.

When the regime flips to **paged batch decode** (`B = 32..128`, `KV = 1024..8192`, graph-compatible device-side sequence lengths), KV reads dominate and two hardware-level mechanisms pay off on `sm_100` CUDA-core paged decode kernels:
- **Pipe balancing via opaque BF16 conversion:** Rewriting BF16-to-FP32 conversion to route off a saturated ALU pipe onto spare `IMAD`/`FMA` issue slots reduces kernel time by `11.7%–13.7%` across every `(B, KV)` cell with identical numerical error.
- **Wave oversubscription for mixed-length batches:** Allowing `~2x` wave oversubscription in CTA-to-request work partitioning improves mixed-length `B = 64` batches by `14.1%` (combined `-28.1%` with pipe balancing), avoiding tail stragglers left by single-wave packing of heterogeneous sequence lengths.

Conversely, synchronization micro-edits do not transfer blindly across kernel shapes: named barriers are structurally unavailable in 4-warp batch kernels, and fusing K/V load phases regresses `2.9%–4.5%` because delaying `Q*K^T` compute until `V` arrives eliminates K/V overlap.

## Actionable Rule
1. Compute `KV_bytes_per_step / weight_bytes_per_step` before attempting any decode-attention kernel swap; skip if attention accounts for `< 5%` of step time or if the candidate requires host-side sequence lengths inside a captured graph.
2. In KV-dominated paged batch decode (`B >= 32` or long context), verify the exact executed symbol (CUDA-core paged kernel vs tensor-core/vendor SDPA path) before applying ALU-to-FMA conversion balancing or `~2x` mixed-length wave oversubscription.
3. Treat split-KV reduction count (`kv_splits`) and decode kernel selection as numerical changes, not pure occupancy knobs: changing split count (e.g., `8 -> 4` or `16`) alters partial-sum reduction order and rounding paths.

## Verification & Falsifier
- **Criticality check:** Measure attention share of total decode step time with `nsys` and verify against the `KV_bytes_per_step` roofline before profiling isolated kernels.
- **Symbol reachability & stall audit:** Confirm the actual dispatched kernel symbol and ALU/IMAD pipe utilization in `ncu`; verify zero mid-graph host syncs in `nsys`.
- **Exactness-before-timing gate:** Validate bit-exact or reference-locked outputs across every target batch/context bucket (`B=1, 8, 32, 108+`) before recording timing; a kernel or split-KV setting that passes `B=1` can still diverge at `B=8` and must be rejected.

## Pitfalls
- **Isolated microbenchmark illusion:** A `1.2–1.8x` faster standalone kernel yields `0%` end-to-end gain when attention is `2%` of step time or forces fallback out of GPU graph capture.
- **Head-dimension hardware constraints:** Some fast `sm_100` attention paths reject `head_dim = 256` with ragged sequence-length buffers (`seqused_q/seqused_k`).
- **Silent reduction-order drift:** Keeping the same kernel source while tuning `kv_splits` changes floating-point associativity across batches; never extrapolate `B=1` parity to larger batch buckets.
