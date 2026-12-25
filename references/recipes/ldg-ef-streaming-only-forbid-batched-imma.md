---
id: ldg-ef-streaming-only-forbid-batched-imma
op: gemm.projection
technique: l2-evict-first-streaming-loads-and-group-m-swizzle-bound
bottleneck: memory-bandwidth
hardware: NVIDIA sm_80+ (Ampere / Ada / Hopper / Blackwell)
regime: M=1 streaming GEMV vs batched IMMA GEMM (M >= 16)
verdict: CONDITIONAL
effect: Emitting LDG.E.EF (evict-first) on non-reused M=1 GEMV weights preserves L2 residency for hot activations and KV cache, while forbidding .EF on batched IMMA and bounding GROUP_M by 0.5*L2 protects multi-CTA weight-tile reuse.
model-scope: any
preconditions: GPU architecture supporting L2 cache-eviction policy hints (LDG.E.EF / cache-streaming operators) with shared L2 serving both weight matrices and hot activation/KV working sets.
failure-modes: Applying .EF (evict-first) to batched IMMA GEMM destroys cross-CTA L2 weight reuse and multiplies DRAM traffic; choosing GROUP_M swizzle footprints exceeding 0.5*L2 thrashes L2 across concurrent waves.
---

## Hardware & Mathematical Mechanism
GPU L2 cache is shared across all SMs and simultaneously caches streaming weights, reused activation/KV tensors, and cross-CTA GEMM tiles. Optimal L2 eviction policy flips sharply by arithmetic intensity (`M`):

1. **Streaming `M=1` GEMV (zero weight reuse):**
   Each weight byte is read exactly once per token step. Default allocate-normal (`LDG.E`) loads stream gigabytes of one-shot weights through L2, evicting hot activations, norms, and KV-cache lines that *are* reused within the same layer or step. Marking weight loads evict-first (`LDG.E.EF` / `evict_first`) keeps weight lines at the front of the L2 replacement queue, preserving L2 capacity for reused activations and KV state.
2. **Batched `IMMA` GEMM (`M >= 16`, high cross-CTA reuse):**
   Multiple CTAs tiling along the `M` dimension read the exact same `K x N` weight tile. Marking those weight loads `.EF` forces immediate eviction before sibling CTAs arrive, collapsing L2 hit rate and converting L2-resident reads into repeated DRAM fetches.
3. **L2-bounded CTA swizzling (`GROUP_M`):**
   Grouping CTA dispatch along `M` (`GROUP_M` rows per N-stripe) improves weight reuse only while the active group's combined activation + weight working set fits comfortably inside L2:
   `working_set(GROUP_M) <= 0.5 * L2_capacity`
   Exceeding `0.5 * L2` causes capacity thrashing before the stripe finishes, negating swizzle benefits.

## Actionable Rule
1. Emit evict-first (`LDG.E.EF` / L2 streaming hint) **exclusively** on single-use streaming weight loads in `M=1` (or tiny-M) GEMV kernels.
2. **Forbid** `.EF` hints on all batched `IMMA` / Tensor Core GEMM kernels where multiple `M`-tiles share the same weight panel; use normal or persist/evict-last policies on the reused operand.
3. Bound CTA tile-swizzle parameter `GROUP_M` so the live working set of a swizzle group never exceeds `0.5 * L2_bytes` on the target GPU.

## Verification & Falsifier
- **SASS audit (`nvdisasm`):** Disassemble compiled cubins and verify `LDG.E.EF` appears on `M=1` GEMV weight loads and `0` `.EF` weight loads appear inside batched `IMMA` GEMM main loops.
- **L2 hit-rate & DRAM traffic (`ncu`):** Compare `lts__t_sector_hit_rate.pct` and `dram__bytes_read.sum` with and without `.EF` and across `GROUP_M` values; batched GEMM must show higher L2 hit rate and lower DRAM read bytes without `.EF`.

## Pitfalls
- **Shared template leakage:** Parameterizing GEMV and batched GEMM from the same load helper often leaks `.EF` into batched kernels silently—always gate eviction hints on a compile-time `IS_STREAMING_GEMV` predicate.
- **SKU-dependent L2 sizes:** Consumer GPUs have widely varying L2 capacities (e.g., 32 MB on RTX 4060 Ti vs 72 MB on RTX 4090 vs 4–6 MB on older SMs); derive the `0.5 * L2` `GROUP_M` bound from queried device L2 size rather than a single constant.
