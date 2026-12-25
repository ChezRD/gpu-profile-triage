# `cuda-graph-padding-bucket-overshoot`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Appending a distant upper CUDA Graph capture bucket (e.g., `65536` tokens above `13914`, or `8x` element overshoot) forces every intermediate request to execute worst-case graph compute, turning a `-2.3x` launch-overhead win into a `2.8x` to `34.8x` latency regression vs eager execution.

## Mechanism & Math
Pad-to-nearest-bucket CUDA Graph dispatch maps an actual input size $M$ to the smallest captured bucket $B_i \ge M$. The cost model for graph replay vs eager execution is:
$$T_{\text{graph}}(B_i) = T_{\text{launch,graph}} + c \cdot B_i \quad \text{vs} \quad T_{\text{eager}}(M) = N_{\text{kernels}} \cdot T_{\text{launch,eager}} + c \cdot M.$$
When the gap ratio $B_i / B_{i-1}$ is large (e.g., an auto-appended `max_tokens` ceiling `65536` after `13914`, ratio `4.71×`), every input $M \in (B_{i-1}, B_i]$ pays $c \cdot B_i \gg N_{\text{kernels}} \cdot T_{\text{launch,eager}} + c \cdot M$. Adding a high bucket is **not monotonically safe**: if $(B_i - M) \cdot c$ exceeds the saved host launch tax $N_{\text{kernels}} \cdot (T_{\text{launch,eager}} - T_{\text{launch,graph}})$, graph replay is strictly slower than eager execution and serializes concurrent decode traffic behind oversized prefill/batch steps.

## Actionable Rule
1. Cap capture buckets strictly by **clamping** oversized candidates to the reachable hardware/workload ceiling — never auto-append a distant ceiling bucket beyond the dense ladder.
2. Bound adjacent bucket ratio $B_i / B_{i-1} \le 1.5\text{--}2.0$ inside the graph-worthwhile region where $N_{\text{kernels}} \cdot T_{\text{launch,eager}}$ is significant (`>= 10%` of $T_{\text{eager}}$); above the compute-bound crossover where GPU execution dominates launch overhead, fall back to eager execution rather than padding across a wide gap.
3. Audit the *effective* runtime bucket table (after clamping/filtering), not just the user-supplied config list.

## Verification & Falsifier
- **Silicon probe (`sm_89`, RTX 4060 Ti):** For 32 tiny 4-CTA kernels, graph capture accelerated step time `2.30×` (`58.56 us -> 25.52 us`). However, padding a `4 MiB` bandwidth workload (`8.26 us` eager) into an `8×` oversized `32 MiB` graph bucket regressed latency to `287.72 us` (**`34.83×` slower than true-size eager**).
- **Falsifier:** Measure per-step GPU duration across true input sizes $M \in (B_{i-1}, B_i]$: flat device execution time pinned at $T(B_i)$ that exceeds true-size eager time confirms bucket overshoot.

## Pitfalls
- Benchmarking only at exact bucket sizes $M = B_i$ hides overshoot regressions completely; always benchmark mid-gap sizes $M = B_{i-1} + 1$.
- Capturing too many buckets exhausts device VRAM via per-graph memory pools unless sequential graphs share a single allocator pool (`cudaGraphMemAttr` / shared graph pool).
