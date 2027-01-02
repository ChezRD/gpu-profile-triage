# `cp-async-stage-depth-vs-48kb-optin-and-smem-occupancy-cliff`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-capacity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Increasing `cp.async` pipeline depth from `3` (`48 KiB`) to `4` (`64 KiB`) on `100 KiB` `sm_89` SMs triggers `cudaErrorInvalidValue` without `cudaFuncSetAttribute` and cuts occupancy `2 -> 1 CTA/SM`, regressing latency `+9.6%`.

## Mechanism & Math
An $S$-stage `cp.async` pipeline (`cp.async.wait_group<S-2>`) requires:
$$\text{SMEM}_{\text{CTA}}(S) = S \cdot \text{stage\_bytes} + \text{smem}_{\text{reserved}}$$
where $\text{smem}_{\text{reserved}} = 1024\text{ B}$ per CTA on `sm_89+` (leaving `99 KiB` usable of `100 KiB`/SM). Active CTAs per SM are bounded by:
$$\text{CTA/SM}_{\text{smem}} = \left\lfloor \frac{\text{SMEM}_{\text{SM}}}{\text{SMEM}_{\text{CTA}}(S)} \right\rfloor$$
1. Any $\text{SMEM}_{\text{CTA}} > 48\text{ KiB}$ (`49,152 B`) fails launch with `cudaErrorInvalidValue` unless both `cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` and `cudaFuncAttributePreferredSharedMemoryCarveout` (`100`) are set.
2. On `100 KiB` SMs (`sm_86`/`sm_89`), crossing `50 KiB` per CTA (e.g., `S=3 -> S=4` at `16 KiB/stage`: `48 -> 64 KiB`) collapses $\text{CTA/SM}_{\text{smem}}$ from `2 -> 1`, halving active warps/SM (`16 -> 8`) and stripping cross-CTA memory-latency hiding.
3. `cp.async.wait_group<N>` is **per-thread**; a `__syncthreads()` is mandatory after `wait_group` before any warp reads SMEM written by another warp, and `STAGES == 1` requires a second barrier (WAR guard) before overwriting SMEM.

## Actionable Rule
- Check $\lfloor \text{SMEM}_{\text{SM}} / (S \cdot \text{stage\_bytes} + \text{reserved}) \rfloor$ before increasing `STAGES`. Never push `STAGES` past the `2 -> 1 CTA/SM` cliff unless the single CTA already exposes enough warp-level ILP (`>= 8` independent MMA tiles per warp) to hide latency alone.
- Whenever $\text{SMEM}_{\text{CTA}} > 48\text{ KiB}$, explicitly call `cudaFuncSetAttribute` for `MaxDynamicSharedMemorySize` and `PreferredSharedMemoryCarveout = 100`, or check `cudaDevAttrMaxSharedMemoryPerBlockOptin` and fall back gracefully to `S-1`.

## Verification & Falsifier
- **Empirical probe:**
 - `S=1 (16 KiB)`: `5 CTA/SM (40 warps)`, `0.548 ms`.
 - `S=2 (32 KiB)`: `3 CTA/SM (24 warps)`, `0.558 ms`.
 - `S=3 (48 KiB)`: `2 CTA/SM (16 warps)`, `0.562 ms`.
 - `S=4 (64 KiB)`: `occ_before = 0`, `cudaErrorInvalidValue` without opt-in; with opt-in `1 CTA/SM (8 warps)`, **`0.616 ms (+9.6% slower)`** (`40` `LDGSTS`, `0 B` stack).
- **Falsifier:** On `164 KiB` (`sm_80`) or `228 KiB` (`sm_90+`) SMs, `S=4` (`64 KiB`) still fits `2–3 CTAs/SM`, so the `2 -> 1` cliff shifts to `> 82 KiB` (`sm_80`) or `> 114 KiB` (`sm_90`).

## Pitfalls
- Issuing `cp.async.wait_group<S-2>` without trailing `__syncthreads()` passes on `1`-warp tests and silently races on multi-warp CTAs.
