---
id: kvstore-scatter-standalone-c-abi
op: kv-cache
technique: standalone-c-abi-scatter
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: batched-prefill KV-cache scatter (N = B*T up to several thousand rows, per-row independent byte copy)
verdict: CONDITIONAL
effect: A standalone, framework-free C-ABI CUDA scatter kernel achieves byte-exact (0-bit error) KV cache writes with latency within 1% of existing fused/JIT paths using coalesced warp-per-(row x split) 128-bit vector copies; because it is a pure scatter without arithmetic, correctness is strictly bitwise.
model-scope: dense GQA decoder or hybrid decoder with paged/slotted KV cache
preconditions: per-row independent scatter with distinct target slot indices (no duplicate slot IDs within one launch); uniform row byte width (num_kv_heads * head_dim * elem_bytes) and matching row byte stride across K and V caches; caller validates slot bounds or enables fail-fast OOB assert
failure-modes: duplicate slot indices in one batch create an undefined write race; differing K and V cache row strides silently mis-scatter V if assumed identical; dynamic memory allocation or stream sync inside the C entry point breaks CUDA graph capture
---

## Hardware & Mathematical Mechanism
KV-cache insertion executes:
$$K_{\text{cache}}[\text{idx}[t]] = K[t], \qquad V_{\text{cache}}[\text{idx}[t]] = V[t] \qquad \forall t \in \{0, \dots, N-1\}$$
Unlike RoPE or RMSNorm, bare KV scatter performs **zero arithmetic** (no rounding, no reduction, no dtype conversion). Consequently:
1. **Dtype-agnostic byte ABI:** The kernel interface requires only `row_bytes`, byte strides (`src_row_stride_bytes`, `cache_row_stride_bytes`, `idx_stride`), index width (`int32` vs `int64`), `size_limit`, and a `num_split` hint—never an element dtype enum.
2. **Coalesced warp-per-`(row x split)` mapping:** Splitting each row across `num_split` warps lets warp $w$ own `(row = w / num_split, split = w % num_split)` and copy a contiguous chunk of `row_bytes / num_split` bytes using the widest aligned vector width (`16 B uint4 -> 4 B uint32 -> 1 B uint8`). For `num_kv = 8, head_dim = 128, 2 B/elem` (`row_bytes = 2048 B`), `num_split = 4` assigns each warp `512 B` = exactly one coalesced 128-bit (`uint4`) transaction per lane across all 32 threads.
3. **`num_split` invariance:** `num_split` tunes SM occupancy and memory-level parallelism without altering any written bit (fallback to `num_split = 1` whenever `row_bytes % num_split != 0`).

Because the standalone shared object links only against the CUDA runtime and standard C/C++ runtime (compiled directly to target cubin), it eliminates runtime JIT compilation overhead and heavy framework library dependencies while remaining graph-capture safe (zero allocations, zero host syncs).

## Actionable Rule
1. Define the standalone KV-scatter C ABI strictly in byte widths/strides plus index integer width (`int32`/`int64`), rejecting calls (fail-closed fallback) if `k_cache` and `v_cache` row strides disagree.
2. Map warps to `(row, split)` chunks and vectorize inner copy loops as `uint4` (16 B) when pointer alignment and chunk size are 16-byte multiples, stepping down to `uint32` / `uint8` only for unaligned tails.
3. Keep the C ABI entry point completely allocation-free and synchronization-free, and warm up the first launch during eager initialization outside graph capture.
4. Preserve fail-fast out-of-bounds slot assertions (`idx[t] < size_limit`) rather than silently clamping invalid slots.

## Verification & Falsifier
- Assert 100% **bitwise equality** (`0` differing bytes) on all addressed cache rows and verify all unaddressed cache slots remain completely untouched across contiguous, scattered, high-index, and reused-slot patterns.
- Inspect dynamic symbol dependencies (`objdump -p`, `nm -D -u`) to confirm zero unintended runtime library linkage, and run `compute-sanitizer` (memcheck + racecheck) on distinct-slot batches.

## Pitfalls
- Allowing duplicate slot IDs in a single launch produces a non-deterministic data race across warps; validate uniqueness at the scheduler level rather than testing "last writer wins".
- Expecting an end-to-end decode speedup from a prefill-only scatter seam when decode writes KV through a fused RoPE+store kernel or separate index-copy path.
