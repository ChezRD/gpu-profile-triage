---
id: mlx-int-index-is-gather-use-views
op: indexing
technique: zero-copy-slice-squeeze-view-replacing-static-gather
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (80-core M5 Ultra, 96 GB unified memory)
regime: dispatch-bound single-token decode and speculative verification (B=1, L=3 rows) under lazy-graph compilation
verdict: WIN
effect: Replacing 181 static leading-axis integer indices with slice+squeeze metadata views removes 181 copy-kernel dispatches per verify cycle (2844 -> 2663 primitives), saving 0.43 ms/cycle (2.38 us/dispatch) and improving paired TPOT by +1.92% at 1K context (12.00 -> 11.78 ms) and +1.27% at 100K context with bit-exact outputs.
model-scope: any dispatch-bound transformer running on a lazy-graph GPU runtime
preconditions: index is a compile-time/static scalar integer on a leading axis; downstream consumer accepts the resulting contiguous view without forcing an implicit copy; workload is dispatch-bound so each kernel launch lies on the critical path
failure-modes: attempting to replace dynamic data-dependent index arrays (which are true gathers); replacing gathers consumed by kernels that require re-striding/copying anyway (relocates the copy with zero gain); removing copies off the critical path; creating excessive per-element slice nodes on a host-graph-build-bound path where view construction overhead dominates
---

## Hardware & Mathematical Mechanism

In lazy-graph GPU runtimes, indexing a leading axis with a static scalar integer (`x[0]`, static convolution-tap lags `w[lag]`, or tuple unpacking `a, b, c = arr`) frequently lowers to a device **`Gather` kernel launch** (e.g., `gather_front`) rather than pointer arithmetic, even inside compiled graph regions.

In contrast, indexing a contiguous leading axis with a unit slice followed by a rank-reducing squeeze (`x[i:i+1].squeeze(0)`, or `x.squeeze(0)` when axis size is 1) lowers purely to **`Slice + Squeeze` metadata views**:
- Zero GPU kernel launch,
- Zero DRAM read/write copy traffic,
- Row-contiguity preserved automatically (any single leading-axis slab of a contiguous tensor is contiguous in memory), and
- Bit-identical values by construction.

On a dispatch-bound depth-2 speculative verification cycle, removing **181 static `Gather` kernels** across projection inputs, 8 static conv lags per full-attention visit, stacked Q/K/V unpacks, and MLP message mixes cut total graph primitives from 2844 -> 2663 and saved **0.43 ms/cycle = 2.38 us per removed dispatch**, matching an independent calibrated dispatch-floor measurement of **2.4-2.6 us/dispatch** obtained by injecting identity kernels into the same cycle.

## Actionable Rule

1. Export and audit the compiled/lazy execution graph of the hot decode/verify step, counting `Gather` primitive nodes per call site.
2. Distinguish static scalar indices from dynamic index-array gathers (e.g., MoE routing indices, dynamic bias windows).
3. Replace static leading-axis scalar indexing and array unpacking with contiguous unit-slice + squeeze views (or a single multi-output `split` when host graph-build overhead is sensitive to node count).
4. Verify in the exported graph that `Gather` nodes drop to zero at those sites and no downstream consumer inserts an implicit `Copy`/`Contiguous` node.

## Verification & Falsifier

- Compare graph IR/primitive census before and after: confirm exact reduction in `Gather` kernel launches and zero added copy primitives.
- Assert bit-exact equality across full logits, hidden taps, KV rows, and conv states over multi-step decode/verify rollouts.
- Measure paired TPOT at short (1K) and long (100K) contexts; compare saved time per removed dispatch against the hardware's calibrated single-dispatch latency floor (~2.4-2.6 us on Apple Silicon).

## Pitfalls

- Dynamic index arrays (expert selection, gathered scales, runtime window indices) are genuine hardware gathers and cannot become zero-copy views.
- Replacing a gather with a non-contiguous view that a downstream GEMM/attention kernel must immediately copy into a contiguous buffer saves zero launches and zero bytes.
- If the workload is compute- or DRAM-bandwidth-bound rather than dispatch-bound (or the copies overlap other critical-path work), removing launches yields negligible wall-time gain.
- Replacing one unpacking operation with dozens of separate slice nodes can increase host graph-construction time when host build overhead dominates.
