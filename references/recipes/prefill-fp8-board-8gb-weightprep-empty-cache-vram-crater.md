---
id: prefill-fp8-board-8gb-weightprep-empty-cache-vram-crater
op: gemm.projection
technique: pre-graph-allocator-flush-under-vram-oversubscription
bottleneck: memory-capacity
hardware: NVIDIA sm_120 (Blackwell 8 GB Laptop GPU under WSL2 host-backed oversubscription)
regime: T=4096 B=1 prefill using dual-copy BF16 (decode) + FP8 (prefill) weights under captured-graph execution
verdict: CONDITIONAL
effect: Flushing the host-side GPU caching allocator once after FP8 weight preparation and before graph-pool allocation deterministically drops reserved VRAM from 8.9-10.5 GB to 5.2 GB on an 8.15 GB GPU, preventing 25x PCIe-paging prefill craters (~322 tok/s -> ~10,500 tok/s, 1.24x BF16); remaining gap vs FP8-native (~12,338 tok/s) is VRAM-footprint asymmetry (5.3 vs 3.16 GB), not FP8 GEMM speed.
model-scope: hybrid linear-attention (GDN) + periodic full-attention decoders holding dual BF16/FP8 weight copies on 8 GB GPUs
preconditions: GPU has <= 8 GB physical VRAM with silent host-memory oversubscription (e.g., WSL2); one-time FP8 weight quantization creates large transient FP32/BF16 buffers retained in the caching allocator; prefill graph pools are allocated immediately afterward.
failure-modes: Evaluating single cold-process runs without tracking allocator reserved vs physical VRAM (throughput is bimodal: cold 5.7-7.1K, warm 9.4-11.2K, crater 322 tok/s); misreading a warmed flush-OFF run as "flush does nothing" (the crater is session-memory-state dependent); chasing faster sm_120 FP8 GEMMs when row-wise FP8 GEMM is already 1.5-2.45x BF16; widening more roles to FP8 while keeping BF16 copies pushes reserved memory back into PCIe oversubscription.
---

## Hardware & Mathematical Mechanism

When an inference runtime keeps BF16 weights resident for decode while preparing quantized FP8 copies for compute-bound prefill, total live weights reach `~5.3 GB` on an `8.15 GB` physical GPU. One-time FP8 preparation (concatenating `gate/up` weights and running FP32 `amax` + division quantization) allocates `~3.7 GB` of transient buffers. Even after those temporaries are freed, a host-side GPU caching allocator retains the freed segments in its **reserved** pool—pushing `reserved` VRAM to **`8.9–10.5 GB > 8.15 GB` physical VRAM**.

On driver stacks that silently oversubscribe overflow pages into host RAM (such as WSL2), allocating the prefill CUDA graph workspace on top of a `9–10.5 GB` reserved pool forces active prefill tensors to page across PCIe (`~16–32 GB/s` vs hundreds of GB/s VRAM), collapsing `T=4096` prefill throughput by **`25x`** (`~10,500 -> ~322 tok/s`, `0.04x` BF16).

Calling a single device allocator cache flush **after** FP8 weight preparation and **before** graph-pool allocation returns the `~3.7 GB` of dead transient segments to the driver:
- **Deterministic effect:** `reserved` drops from `8.9–10.5 GB` to **`5.2 GB`** (`< 8.15 GB` physical).
- **Throughput recovery:** Warmed `T=4096` prefill stabilizes at `~10,500 tok/s` (`1.24x` BF16) with identical numerical outputs.

### Footprint Roofline vs GEMM Compute Roofline

| Configuration (`sm_120` 8 GB, `T=4096`) | Resident Weights | Warmed Prefill | Bottleneck |
| --- | ---: | ---: | --- |
| Dual BF16 + FP8 (unflushed allocator) | `5.3 GB` (`8.9–10.5 GB` reserved) | `~322 tok/s` (crater) | PCIe host-memory paging |
| Dual BF16 + FP8 (post-prep flush) | `5.3 GB` (`5.2 GB` reserved) | `~10,566 tok/s` | VRAM headroom + non-GEMM glue |
| Native FP8-only weights (no BF16 copy) | `3.16 GB` | `~12,338 tok/s` | Fits with `> 3 GB` headroom |

Microbenchmarks confirm row-wise FP8 GEMM on `sm_120` already achieves **`1.5–2.45x`** over BF16 across every layer shape. Therefore, the `0.86x` gap (`10,566` vs `12,338 tok/s`) is caused by **dual-weight VRAM pressure** and remaining BF16 roles/graph glue—not FP8 GEMM efficiency. Adding more FP8 roles (e.g., `full_o`) while retaining BF16 copies increases resident VRAM toward the oversubscription cliff and loses to allocator noise.

## Actionable Rule

1. Immediately after any one-time weight quantization, repacking, or concatenation phase—and strictly **before** capturing CUDA graphs or allocating KV/workspace pools—flush the host-side GPU caching allocator to return freed transient blocks to the driver.
2. Treat `allocator_reserved_bytes < physical_vram_bytes` (with safety margin for graph pools) as a hard deterministic invariant on 8 GB / oversubscribing GPUs, rather than trusting a single lucky wall-time sample.
3. On memory-constrained GPUs, never add dual-copy quantized projections to chase prefill speed; drop or share the redundant BF16 weight copy first so resident footprint stays well below physical VRAM.

## Verification & Falsifier

- Log `allocated_bytes` and `reserved_bytes` before weight prep, immediately after weight prep, after allocator flush, and after graph capture; verify `reserved_bytes` drops deterministically (e.g., `8.9 -> 5.2 GB`) and stays strictly below physical VRAM.
- Confirm isolated FP8 GEMM microbenchmark ratio vs BF16 (`1.5–2.45x`) before attributing end-to-end prefill shortfalls to GEMM kernels.

## Pitfalls

- Comparing flush-ON vs flush-OFF in a warmed session that avoided oversubscription makes the fix appear like a no-op; the failure is state-dependent, while the `reserved` VRAM drop is deterministic.
- Silencing OOM via WSL2/unified-memory host oversubscription turns hard allocation bugs into silent `25x` PCIe throughput craters.
