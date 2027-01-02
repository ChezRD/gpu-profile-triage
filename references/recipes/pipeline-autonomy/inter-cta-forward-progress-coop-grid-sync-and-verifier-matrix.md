# `inter-cta-forward-progress-coop-grid-sync-and-verifier-matrix`

- **Op:** `e2e.verification`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** Spinning an active CTA on a signal from another CTA deadlocks permanently under grid oversubscription unless co-residency is guaranteed (`cudaLaunchCooperativeKernel` with `grid <= maxActiveBlocksPerSM * numSMs`); furthermore, no single CUDA verifier covers every sync defect (`Faial` proves SMEM/global DRF with `--ignore-warp-ops`, LLVM `UniformityAnalysis` proves static CTA barrier divergence, `compute-sanitizer` checks executed runtime paths), so sound verification requires combining all three layers.

## Mechanism & Math
1. **Inter-CTA Forward Progress & Oversubscription Deadlock:**
   - Standard CUDA launches (`<<<grid, block>>>`) do **not** preempt running CTAs to schedule waiting CTAs from later waves.
   - If CTA `A` (resident in wave `0`) spins waiting for a flag, partial sum, or tile handoff from CTA `B` (queued in wave `1`), the GPU deadlocks permanently whenever `grid > maxActiveBlocksPerSM * numSMs`.
   - This applies to **`grid.sync()`**, **persistent work queues**, **Stream-K fixup waits**, and **decoupled lookback** (single-pass prefix scan) unless the launch enforces co-residency via `cudaLaunchCooperativeKernel` (bounded by `cudaOccupancyMaxActiveBlocksPerMultiprocessor`) or ensures every producer precedes every consumer strictly in CTA launch/wave order without cyclic or backward dependencies.
   - When co-residency cannot be guaranteed across arbitrary batch/sequence sizes, replace inter-CTA spinning with a bounded multi-pass reduction or **CUDA Graph Conditional `WHILE`/`SWITCH`** nodes (zero host sync, zero forward-progress deadlock risk).
2. **Formal & Dynamic Verification Coverage Matrix (Eliminating Blind Spots):**
   - **Faial (`faial-drf` / `faial-cost`):** Static MAP + Z3 proof of SMEM/global data-race freedom and symbolic bank-conflict/uncoalesced cost bounds. **Blind spots:** runs with `--ignore-warp-ops` and identity warp shims, so it does **not** prove `__syncwarp` mask validity, `__activemask()` soundness, `mbarrier` phase/proxy rules, `asm "memory"` clobbers, or inter-CTA acquire-release visibility.
   - **LLVM `UniformityAnalysis` (`clang --cuda-device-only` + `opt -passes='print<uniformity>'`):** Static compiler-grade CFG uniformity analysis (including irreducible loops and post-inlining interprocedural paths) proving that every CTA-wide barrier (`__syncthreads*`, `bar.sync 0`) executes in a uniform control-flow region — catching conditional barriers and `threadIdx`-dependent early returns even on branches never executed by unit tests. **Blind spots:** does not model `ptxas` SASS reordering, `mbarrier` runtime phases, or dynamic values loaded from global memory.
   - **GPUVerify / Weft (academic static provers):** 2-thread synchronous delayed-visibility (SDV) DRF + barrier divergence (`GPUVerify`) and PTX named-barrier deadlock analysis (`Weft`); valuable conceptual models, though weak on `sm_80..sm_120` async pipelines (`cp.async`, `mbarrier`, TMA, cluster).
   - **`compute-sanitizer --tool synccheck`:** Runtime detection of divergent `__syncthreads()`, unmasked executing lanes in `__syncwarp(mask)`, invalid barrier arguments, and `mbarrier` double-init without `inval` (CUDA 12/13). **Blind spots:** observes only executed branches/shapes; cannot detect lanes named in `mask` that never reach `__syncwarp` or threads taking an early `return` before `BAR.SYNC`.
   - **`compute-sanitizer --tool racecheck --racecheck-report hazard`:** Runtime detection of `__shared__` WAW/WAR/RAW hazards, missing `cp.async.wait_group`, and missing `fence.proxy.async.shared` before `cp.async.bulk`. **Blind spots:** does **not** detect `__global__` races; defaults to `WARNING` with exit `0` unless explicitly gated fail-closed.
   - **ScoRD / iGUARD (academic NVBit tools) & `cuobjdump`/`nvdisasm` SASS audit:** Scope-insufficiency (`ScoRD`) and ITS/cooperative-group race research detectors (`iGUARD`), complemented in production by deterministic SASS inspection (`LDGSTS` without `DEPBAR`, `CCTL.IVALL` inside spin loops, `SHFL_TRAMPOLINE_SPILL`).

## Actionable Rule
1. **Enforce strict co-residency before any inter-CTA wait:** Launch `grid.sync()`, persistent rings, and inter-CTA producer-consumer kernels strictly with `cudaLaunchCooperativeKernel` (asserting `grid <= maxActiveBlocksPerSM * numSMs` at runtime), or eliminate inter-CTA spinning via multi-pass / CUDA Graph Conditional `WHILE`.
2. **Compose the 4-layer verification stack (never trust one tool alone):**
   - **Layer 1 (`gpu_diag.py hygiene --strict`):** Catch inline PTX missing `volatile`/`"memory"`, legacy warp ops, `__activemask()` masks, named-barrier ID/alignment bugs, unlooped `mbarrier.try_wait`, `volatile` spins, and unguarded `grid.sync()`.
   - **Layer 2 (`gpu_diag.py sync-check`):** Run LLVM `UniformityAnalysis` on `.cu`/`.cuh` to statically prove zero `DIVERGENT` CTA barriers across all CFG paths (including early returns).
   - **Layer 3 (`gpu_diag.py faial --mode all` + `ptxas-matrix`):** Prove SMEM DRF + `0` bank conflicts statically and confirm `0` `L1_WIPE_IN_SPIN_LOOP`, `0` unawaited `LDGSTS -> BAR.SYNC`, and `0` `SHFL_TRAMPOLINE_SPILL` in SASS.
   - **Layer 4 (`gpu_diag.py sanitize`):** Run all 4 `compute-sanitizer` tools (`memcheck`, `initcheck`, `racecheck[hazard]`, `synccheck`) on edge shapes (`N % 32 != 0`, non-aligned tiles, multi-wave grids).

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `34` SMs) Evidence:**
  - **Inter-CTA barrier latency (`64` global barriers across `34` CTAs × `128t`, quiet box):** `cudaLaunchCooperativeKernel` `grid.sync()` = **`47.84 us` isolated NCU (`0.75 us/bar`)** / **`59.97 us` stream event (`0.94 us/bar`)**, while a **64-pass CUDA Graph** of separate launches takes **`52.76 us` (`0.82 us/pass`, `1.14×` faster on quiet silicon)** — matching or beating cooperative `grid.sync()` while carrying **zero oversubscription deadlock risk** at arbitrary grid sizes.
  - **Oversubscription boundary:** With `2` active CTAs/SM (`68` resident CTAs max on `34` SMs), launching `grid = 136` with a naive cross-CTA spin-wait deadlocks permanently on wave 0 waiting for wave 1; capping `grid <= 68` under `cudaLaunchCooperativeKernel` or switching to a multi-pass CUDA Graph completes deterministically with `0` hangs.
- **Falsifier:** Test every inter-CTA kernel both at `grid == max_resident_ctas` and at non-divisible edge shapes under `sanitize` + `sync-check` + `faial`; any hang, `BARRIER_DIVERGENCE_CTA`, `synccheck` error, or `racecheck` hazard fails the gate.

## Pitfalls
- Assuming a `faial-drf` PASS proves barrier-divergence freedom or `__syncwarp` mask correctness: `faial` ignores warp ops and cannot see ITS mask mismatches.
- Testing a cooperative/persistent kernel only on small problem sizes where `grid <= numSMs` accidentally fits in 1 wave, then shipping a silent deadlock when larger batch/context sizes push `grid` past `maxActiveBlocksPerSM * numSMs`.
- Treating `compute-sanitizer --tool racecheck` exit code `0` as clean without parsing `WARNING` lines (`--racecheck-report hazard`).
