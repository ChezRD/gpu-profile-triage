# `piecewise-cuda-graph-pool-vram-bloat-and-exec-update`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-capacity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Capturing monolithic + piecewise CUDA graphs across many fine-grained batch sizes pins gigabytes of unshrinkable VRAM inside framework-level `graph_pool` buffers (causing post-profiling OOMs on 16–24 GB cards), while re-instantiating graphs on pointer/shape updates costs `4.5×` more host latency than in-place `cudaGraphExecUpdate` (`109.1 us` vs. `24.0 us` measured on `sm_89`); use sparse power-of-2 capture buckets sharing one pre-allocated static workspace and update node parameters in place.

## Mechanism & Math
1. **Why piecewise CUDA graphs bloat VRAM on consumer GPUs:**
   - When non-capturable dynamic ops (ragged attention, dynamic MoE dispatch, host-side routing) prevent a single whole-step graph, serving engines capture **piecewise subgraphs** between dynamic boundaries across a table of batch-size buckets (`--cudagraph-capture-sizes`).
   - While CUDA's native `cudaMallocAsync`/`cudaFreeAsync` inside a single captured graph reuses driver-owned pool memory across sequential captures, **framework-managed capture pools** keep live intermediate/input/output tensors allocated per captured bucket and per piecewise boundary to preserve static pointer addresses. Across 16–64 batch buckets, reserved graph pools cannot be shrunk back to the general allocator without destroying the graphs — silently stealing gigabytes from the KV cache and triggering OOMs right after startup profiling.
2. **In-place updates (`cudaGraphExecUpdate` / `cudaGraphExecKernelNodeSetParams`) vs. re-instantiation:**
   - Whenever tensor pointers, sequence lengths, or KV page-table addresses change between steps, tearing down and calling `cudaGraphInstantiate` pays full graph validation and driver upload overhead (`~109 us` for 64 nodes).
   - Keeping the topology fixed and updating node parameters in place via `cudaGraphExecUpdate` (or `cuGraphExecKernelNodeSetParams` / device-resident parameter structs read directly by GPU kernels) cuts host overhead by **`4.5×`** (`24.0 us` on 64 nodes) — or to **`0 us`** when dynamic pointers/lengths live in a fixed GPU metadata struct updated via a tiny GPU kernel.

## Actionable Rule
1. **Share one pre-allocated static scratch workspace across all captured batch-size buckets** (sized once to the largest bucket) instead of letting each captured bucket retain private intermediate allocations, and cap capture buckets tightly (e.g., powers of 2: `1, 2, 4, 8, 16`) on 16–24 GB GPUs.
2. **Prefer `FULL_DECODE_ONLY` or tight `PIECEWISE` mode on tight VRAM budgets:** Reserve full-graph capture for latency-sensitive decode/verify buckets (`M <= 16..32`) and leave large compute-bound prefill chunks ungraphed (where kernel duration already hides 3–5 us launch latency).
3. **Never re-instantiate graphs in the hot loop:** Use GPU-resident parameter tables (zero host graph edits) or `cudaGraphExecUpdate` / `cudaGraphExecKernelNodeSetParams` when host-side pointer changes are unavoidable; call `cudaDeviceGraphMemTrim` after destroying obsolete graphs.

## Verification & Falsifier
- **Evidence (live RTX 4060 Ti `sm_89 @ 2535 MHz`, CUDA 13.5 silicon probe):**
  - **64-node graph host latency:** `cudaGraphInstantiate` + destroy = **`109.1 us`** vs. **`cudaGraphExecUpdate` = `24.0 us` (`4.5×` faster)**; steady-state `cudaGraphLaunch` = `72.6 us` (for 64 D2D memcpy nodes).
  - **Workspace memory pooling (`16` buckets × `32 MiB`):** Pre-allocated shared static workspace consumed exactly **`32.0 MiB`** (`1×`, constant regardless of bucket count), confirming zero per-bucket VRAM growth when intermediate pointers are bound to one shared arena; driver-native `cudaMallocAsync`/`cudaFreeAsync` inside-graph reuse consumed `34.0 MiB`, whereas framework-retained per-bucket arenas scale linearly (`16 × 32 MiB = 512 MiB+` plus fragmentation).
- **Falsifier:** Measure `cudaMemGetInfo` before and after graph capture across all buckets (`delta_vram` must be bounded by `1×` max-bucket workspace + small graph metadata, not `N_buckets × workspace`), and check `nsys` for `cudaGraphInstantiate` calls inside the decode window (must be `0`).

## Pitfalls
- Profiling activation memory with a single dummy batch before capturing 32 piecewise graph buckets underestimates actual reserved `graph_pool` VRAM and causes startup OOMs when KV cache allocation runs next.
- Padding `M = 5` up to a `16`-token graph bucket wastes `3.2×` MoE/GEMM work if bucket spacing is too coarse; keep fine spacing only in the low-latency decode zone (`1, 2, 4, 8, 16`) and skip graphing large prefill sizes.
