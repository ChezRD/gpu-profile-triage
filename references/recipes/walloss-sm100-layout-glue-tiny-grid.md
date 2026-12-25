---
id: walloss-sm100-layout-glue-tiny-grid
op: e2e.pipeline
technique: cold-certified-identity-routing-glue-deletion
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell, 148 SMs)
regime: fixed-contract B=1 iterative action generation under captured CUDA graphs (32 tokens, static identity expert routing)
verdict: WIN
effect: Deleting identity routing glue (zero-fills, slice copies, and long-index gathers) via cold-certified view aliasing removed 2,610 graph nodes (17,234 -> 14,624) and cut paired e2e latency by -5.97% (64.868 -> 60.993 ms) with 100% bit-exact parity; ncu confirms tiny glue grids hit 0.027 waves/SM and 1.6% memory BW, proving deletion—not kernel tuning—is the only valid lever.
model-scope: fixed-routed or statically routed multi-expert transformer action heads
preconditions: Cold setup certifies that routing is an identity permutation (e.g., one active expert owns all tokens with permutation map [0..T-1]); producer projection output stays alive across all downstream consumer views; fixed-address CUDA graph capture is used.
failure-modes: Non-identity or dynamic routing invalidates aliasing; consumer requiring a contiguous layout silently triggers a replacement .contiguous() copy that erases the saving; alias lifetime shorter than graph replay causes use-after-free/overwrites; inspecting device routing indices inside the hot captured path breaks graph capture.
---

## Hardware & Mathematical Mechanism

When a multi-expert or routed decoder executes under a static fixed contract where one expert owns all $T=32$ tokens and both permute/unpermute index maps equal the identity `[0, 1, ..., 31]`, keeping generic eager routing glue wastes thousands of dependency-serialized tiny kernels per captured graph: allocating zero-filled Q/K/V buffers, copying projection slices into them, and running indexed gathers back to original order on every layer and flow step.

Hardware counter profiling (`ncu`) on `sm_100` (`148 SMs`) reveals why tuning such tiny copy/gather kernels is mathematically futile:

| `ncu` Hardware Metric (Surviving BF16 Copy Kernel) | Measured Value | Hardware Interpretation |
| --- | ---: | --- |
| Grid launch geometry | `64 blocks x 128 threads` | `0.027 waves/SM` across `148 SMs` |
| Registers / spills | `20 regs/thread`, `0 B` spill | Not register-limited |
| Peak memory bandwidth utilization | `~1.6%` | Severe tail/latency dominance |
| Long-scoreboard issue stall cycles | `~60%` | Fixed memory-latency bound |

When a kernel runs at `0.027 waves/SM` and `1.6%` peak bandwidth, vector-width or occupancy tuning cannot recover meaningful time—every launch pays fixed graph-dependency and latency overhead. The only physical lever is **deleting the nodes** (or aggregating them).

### Measured Node Deletion & End-to-End Impact

Keeping the combined QKV projection buffer alive and passing zero-copy split views directly (returning tensor aliases for identity `permute`/`unpermute` strictly under cold-certified metadata) deleted **`2,610`** CUDA graph child nodes (`17,234 -> 14,624`):
- BF16 zero-fills: `2,539 -> 1,567` (`-972` nodes; conservative projection `1.178 ms`).
- Long-index gathers: `1,472 -> 158` (`-1,314` nodes; conservative projection `2.258 ms`).
- Concatenations (`cat`): `648 -> 648` (unchanged—proving work was genuinely deleted rather than relocated).
- End-to-end paired latency: **`64.868 -> 60.993 ms` (`-5.97%`)**, 100% bit-exact outputs.

## Actionable Rule

1. Audit captured CUDA graph child counts by kernel class (`fill`, `copy`, `gather`, `cat`) before attempting kernel micro-optimization on tiny grids (`< 0.1 waves/SM`).
2. Certify static identity routing/permutation conditions once during **cold setup** (never read device index tensors in the hot captured path), and bypass `fill`/`copy`/`permute`/`unpermute` by passing zero-copy aliased views of the live producer buffer.
3. Retain a generic fallback path for any input that violates the identity-routing contract, and verify no downstream consumer materializes a hidden `.contiguous()` copy on the aliased views.

## Verification & Falsifier

- Compare captured graph node counts per kernel class before and after (`fill`, `gather`, `copy`, `cat`) to verify total node deletion rather than work migration.
- Check `ncu` waves/SM and memory throughput on surviving copy/glue ops; confirm paired end-to-end latency reduction and 100% bit-exact output parity.

## Pitfalls

- Claiming savings from deleting an explicit slice copy while a downstream op quietly triggers an implicit `.contiguous()` copy of the strided view.
- Allowing a producer workspace buffer to be overwritten or recycled while downstream consumer aliases still reference it inside the captured graph.
- Benchmarking an isolated tiny copy kernel instead of full captured-graph e2e latency—isolated tests miss the cumulative latency of thousands of dependency-ordered graph edges.
