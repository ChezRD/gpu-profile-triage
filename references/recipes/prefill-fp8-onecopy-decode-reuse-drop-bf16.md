---
id: prefill-fp8-onecopy-decode-reuse-drop-bf16
op: gemm.projection
technique: single-copy-weight-residency
bottleneck: memory-capacity
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: single-sequence 4K prefill + CUDA-graph decode on 8 GB VRAM with rowwise FP8 prefill projections
verdict: CONDITIONAL
effect: Reusing prefill's resident rowwise-FP8 mlp_gate_up weights directly in graph decode and freeing the redundant 1,104 MiB BF16 backing cuts peak reserved VRAM from 5,464 to 4,360 MiB (free headroom 1,213 -> 2,583 MiB) and boosts 4K decode throughput +11% (87.3 -> 97.3 tok/s) at 126/128 parity, while prefill stays flat and widening to GDN roles breaks parity (124/128).
model-scope: hybrid linear-attention (GDN) + periodic full-attention decoder
preconditions: target role uses rowwise FP8 on every layer across both prefill and decode so its BF16 backing is strictly dead after graph capture; deferred BF16 eviction occurs only after any in-process BF16 reference/oracle pass and prefill graph capture complete; role subset passes teacher-forced accuracy gate
failure-modes: freeing BF16 weights at model construction breaks in-process BF16 reference verification; widening the dropped-BF16 role set is non-monotonic in accuracy (mlp_gate_up passes at 126/128, adding gdn_qkv+gdn_out drops to 124/128); expecting prefill throughput gains when VRAM already has >1 GiB free headroom (prefill is GEMM-efficiency bound, not paging-bound); reloading BF16 before decode restores peak VRAM and negates savings
---

## Hardware & Mathematical Mechanism
When a hybrid quantization scheme runs selected projections in rowwise FP8 during prefill while keeping BF16 weights resident for decode (or fallback), total weight VRAM becomes additive:
$$M_{\text{dual}} = M_{\text{BF16\_all}} + M_{\text{FP8\_prefill}}$$
On an 8 GB `sm_120` GPU, the redundant BF16 backing of FP8-prefill roles totals `1,680 MiB` (`mlp_gate_up`: `1,104 MiB`, `gdn_qkv`: `432 MiB`, `gdn_out`: `144 MiB`), pushing reserved memory after prefill to `5,464 MiB` vs `~3.16 GB` for a pure FP8-native stack.

**Single-copy residency:** Binding the static graph decode path to the **exact same FP8 weight tensors** already resident for prefill (avoiding a separate decode-prepared FP8 copy) renders the BF16 backing completely dead across the entire steady-state pipeline. Offloading/freeing that dead BF16 tensor on `mlp_gate_up` (excluding numerically sensitive layer 15):
- **VRAM footprint:** Reserved `5,464 -> 4,360 MiB` (`-1,104 MiB`), allocated `5,083 -> 3,979 MiB`, GPU free headroom `1,213 -> 2,583 MiB`.
- **Decode throughput:** `87.3 -> 97.3 tok/s` (`+11%`) because `M=1` FP8 GEMV reads half the bytes of BF16.
- **Prefill throughput:** Unchanged within noise (`11,397` vs `10,673 tok/s`) because `1,213 MiB` free headroom meant prefill was already free of PCIe paging; remaining prefill gap is FP8 Tensor Core GEMM utilization, not memory capacity.
- **Non-monotonic numerical razor:** Dropping BF16 on `mlp_gate_up` alone passed at `126/128` (vs `127/128` BF16 baseline, negative control `111–113/128`), whereas extending decode FP8 reuse + BF16 drop to `gdn_qkv + gdn_out` (`-576 MiB` more) caused 2 extra flips (`124/128` fail).

## Actionable Rule
1. Point both prefill and graph-decode projections to the single resident FP8 weight buffer—never allocate a second decode-specific FP8 copy.
2. Defer freeing/offloading dead BF16 weight tensors until **after** prefill graph capture (and after any in-process BF16 reference checks) completes.
3. Restrict single-copy BF16 eviction to role subsets individually verified by the decode trajectory accuracy gate (e.g., `mlp_gate_up` with sensitive layers excluded); never assume role masks compose monotonically.
4. Classify single-copy eviction as a VRAM-footprint and `M=1` decode-bandwidth win; do not expect prefill speedup unless profiling proves active VRAM paging/thrashing.

## Verification & Falsifier
- Record peak reserved/allocated VRAM and free device memory before and after prefill+decode graph capture; verify exact reduction matches the evicted BF16 byte census (`1,104 MiB` here).
- Run a teacher-forced multi-step accuracy gate (`>= 98%` top-1 agreement) plus a known-bad negative control for every proposed evicted role mask.

## Pitfalls
- Dropping BF16 weights during model load before an in-process reference verifier executes, causing silent wrong-precision reference baselines or crashes.
- Mistaking a GEMM compute/MFU bottleneck during prefill for a memory-capacity bottleneck when $> 1\text{ GiB}$ of VRAM is already free.
