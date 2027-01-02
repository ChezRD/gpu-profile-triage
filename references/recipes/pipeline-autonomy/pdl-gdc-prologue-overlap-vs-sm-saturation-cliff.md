# `pdl-gdc-prologue-overlap-vs-sm-saturation-cliff`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `launch-overhead`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Programmatic Dependent Launch (sm_90+, SASS ACQBULK/PREEXIT) hides ~2-7 us inter-kernel tail drain only when the secondary kernel has useful independent prologue work (state/mask/pointer init) and the primary tail frees SM slots; on SM-saturated prefill kernels it yields ~0% or regresses via L2/SM contention.

## Mechanism & Math
Starting on Hopper (`sm_90+`), `griddepcontrol.launch_dependents` (lowering to SASS `PREEXIT`) inside primary kernel $K_1$ permits a secondary kernel $K_2$ launched with `cudaLaunchAttributeProgrammaticStreamSerialization` on the same stream to start early. $K_2$ executes any independent prologue (grid/block indexing, RoPE/max/denom register initialization, descriptor setup) before blocking at `griddepcontrol.wait` (lowering to SASS `ACQBULK`) until $K_1$ completes all global memory writes. Let $T_{\text{tail}}(K_1)$ be $K_1$'s epilogue/tail-wave drain time (`~2–7 us` on medium/large grids) and $T_{\text{pro}}(K_2)$ be $K_2$'s pre-`ACQBULK` work. Maximum theoretical gain per boundary is $\min(T_{\text{tail}}, T_{\text{pro}})$ — **and only when $K_1$'s draining CTAs free enough SM slots/registers/SMEM for $K_2$ to co-reside**. On heavy compute-bound prefill kernels that saturate 100% of SM resources until the final microsecond, $K_2$ is serialized by hardware resource limits (`~0%` gain); triggering `launch_dependents` too early before $K_1$'s mainloop finishes steals SM occupancy and L2 cache lines from $K_1$.

## Actionable Rule
1. Enable PDL strictly on `sm_90+` small/medium-grid chains (e.g., decode attention -> merge-states, LayerNorm/quant -> skinny decode GEMM) where $K_2$ has a non-trivial address/state initialization prologue before its first dependent `LDG`.
2. Place `griddepcontrol.launch_dependents` **after** $K_1$'s mainloop completes (right before/around final epilogue store, never at kernel entry), and place `griddepcontrol.wait` immediately **before** the first global load in $K_2$ that consumes $K_1$'s output.
3. Guard compilation with `__CUDA_ARCH__ >= 900` (fails `ptxas` on `sm_89` and earlier) and A/B benchmark the exact kernel pair; disable PDL if `nsys` shows overlap `< 1 us` or $K_1$ duration increases due to resource contention.

## Verification & Falsifier
- **PTX/SASS probe (verified empirically):** `griddepcontrol.wait` + `griddepcontrol.launch_dependents` fail on `sm_89` (`requires .target sm_90 or higher`) and compile on `sm_90` / `sm_100` to **`ACQBULK`** and **`PREEXIT`**.
- **Falsifier:** On long-running compute-bound prefill kernels where $K_1$ occupies 100% of SMs, `nsys` shows 0 net wall-clock gain from PDL; similarly, if `PREEXIT` is placed inside $K_1$'s prologue and $K_2$ competes for SMEM/L2, $K_1$ slows down.

## Pitfalls
- Reading any global buffer produced by $K_1$ **before** `griddepcontrol.wait` (`ACQBULK`) creates a silent cross-kernel RAW race condition even within the same CUDA stream.
- Assuming ordinary back-to-back stream launches opt into PDL automatically (host **must** pass `cudaLaunchAttributeProgrammaticStreamSerialization`).
