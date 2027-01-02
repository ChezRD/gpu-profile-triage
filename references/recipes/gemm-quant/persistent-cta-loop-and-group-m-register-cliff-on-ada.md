# `persistent-cta-loop-and-group-m-register-cliff-on-ada`

- **Op:** `gemm.projection`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Software persistent CTA tile-loops without TMA/WGMMA hardware drain-amortization regress `sm_89` GEMM by `-13% to -19%` (`0.84x-0.87x`), while unconstrained `GROUP_M` swizzling adds `IDIV`/modulo registers (`96 -> 128 regs`, `-20%` occupancy) when working sets fit L2.

## Mechanism & Math
1. **Persistent tile-loops (`grid = k * NUM_SMS`):** On `sm_90+`, TMA + WGMMA pipelines avoid multi-stage drain/refill penalties across tiles. On `sm_89` (and non-TMA GPUs), the hardware CTA scheduler already overlaps CTA epilogues/prologues across SMs with near-zero dispatch cost, whereas a software `for (pid = blockIdx.x; pid < total; pid += gridDim.x)` loop keeps accumulator/tile-iterator state live across outer iterations, prevents tail-tile work stealing if an SM stalls, and increases register pressure.
2. **L2 tile-swizzle (`GROUP_M`) sizing:** Grouping $G$ consecutive M-rows column-major before advancing N targets L2 working set:
 $$W_{\text{L2}}(G) = \left(G \cdot B_M + \left\lceil \frac{N_{\text{SM}}}{G} \right\rceil \cdot B_N\right) \cdot B_K \cdot \text{bytes}$$
 When total matrix footprint $\le C_{\text{L2}}$ (`32 MiB`), `GROUP_M > 1` yields `0%` L2 hit improvement while introducing integer `div/mod` (`IMAD`/`IADD3`) and register expansion (`96 -> 128` regs in empirical verification).

## Actionable Rule
- On `sm_80..sm_89` non-TMA GEMMs, use standard 1-CTA-per-tile hardware grid dispatch (do **not** wrap in a persistent tile-loop unless NCU/NSYS proves kernel-launch boundaries dominate `>10%` of wall time).
- Enable `GROUP_M` swizzling only when `A_bytes + B_bytes > 1.2 * l2CacheSize`, choosing `G in {2, 4, 8, 16}` that minimizes $G \cdot B_M + \lceil N_{\text{SM}}/G \rceil \cdot B_N$ subject to `G * BM * K * elem_bytes <= 0.5 * l2CacheSize`, and verify `ptxas` register tier does not jump across an occupancy cliff.

## Verification & Falsifier
- **Empirical probe:**
 - `M=N=K=2048`: `GM=1` (`96 regs`) = `1.057 ms` vs `GM=8` (`128 regs`) = `1.070 ms (0.99x)` vs **`Persist_GM8 = 1.223 ms (0.87x, -14.3%)`**.
 - `M=N=K=4096`: `GM=1` = `8.527 ms` vs `GM=8` = `8.788 ms (0.97x)` vs **`Persist_GM8 = 10.472 ms (0.84x, -19.2%)`**.
- **Cross-source corroboration:** Independent `sm_89` RTX 4090 FP16 GEMM sweep (`1024..8192`) also measured `-1.5% to -4.4%` regression from persistent tile-loop scheduling.
- **Falsifier:** On `sm_90+` TMA/WGMMA or `sm_100+` CLC (`Cluster Launch Control`) kernels with `4–6` deep pipeline stages, persistent scheduling eliminates drain/refill bubbles and wins.

## Pitfalls
- Replacing `GROUP_M` runtime `%` / `/` with fast magic-number reciprocal (`divmod`) eliminates the `~20` instruction `IDIV` overhead, but still cannot pay off if `A + B <= L2`.
