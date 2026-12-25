# `sm89-sm90-sm100-sm120-cross-rung-execution-cliffs`

- **Op:** `gemm.projection`
- **Bottleneck:** `kernel-selection`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** sm_120 (consumer Blackwell) lacks tcgen05/TMEM/2-CTA MMA (sm_100a-only) and runs sm_90-style register accumulators plus CLC/OMMA.SF; meanwhile sm_100a tcgen05.alloc is warp-collective (.sync.aligned) while tcgen05.mma is single-thread, and cta_group::2 halves CTATileShapeM relative to MMATileShapeM.

## Mechanism & Math
Architecture families across `sm_89 -> sm_90a -> sm_100a -> sm_120a` have **non-transitive hardware units and issue granularities**:
1. **`sm_100a` (Datacenter Blackwell) vs `sm_120a` (Consumer/Workstation Blackwell):** `sm_100a` introduces 5th-gen `tcgen05.mma` (accumulator in 2D CTA-visible `TMEM`: `512 cols x 128 lanes x 32b`) and `cta_group::2` 2-SM cooperative MMA. `sm_120a` **does not have `tcgen05` or `TMEM` or cluster multicast**; it combines Hopper-like register-accumulator mainloops (`sm_90` TMA/warp-specialized) + Blackwell block-scaled instructions (`OMMA.SF`, `N=32/64` decode tiles) + `CLC` (`clusterlaunchcontrol.try_cancel`). Guarding `sm_120` kernels with `sm_100` `TileScheduler` APIs or `tcgen05` instructions breaks compilation or launches wrong grids.
2. **Asymmetric issue granularity on `sm_100a`:** `tcgen05.mma` and `tcgen05.commit` are **single-thread** (`elect_one`), whereas `tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.ld`, and `tcgen05.st` are **warp-collective `.sync.aligned`** (every active lane in the warp must execute with identical operands; a `threadIdx.x == 0` guard on `alloc`/`dealloc` is invalid UB).
3. **`cta_group::2` GridDim cliff:** With 2-CTA cooperative MMA, `CTATileShapeM = MMATileShapeM / 2` (e.g. `256 / 2 = 128`). Computing `gridDim.x = ceil_div(M, MMATileShapeM)` and rounding up by cluster size silently drops half the M-tiles whenever `ceil_div(M, CTATileShapeM) > cluster_m`.
4. **Target-suffix compatibility cliff:** Arch-conditional `.target sm_90a` / `sm_100a` cubins and PTX are **not forward-compatible** across major revisions (unlike plain `compute_90` / `compute_100` virtual PTX).

## Actionable Rule
1. Separate device dispatch cleanly into: `sm_89` (`IMMA.16832` / `QMMA.16832`), `sm_90a` (`WGMMA` + TMA), `sm_100a` (`tcgen05` + TMEM + 2-CTA), and `sm_120a` (register-acc TMA + `OMMA.SF` / `IMMA` + `N=32/64` decode tiles, 0 `tcgen05`, 0 cluster multicast).
2. On `sm_100a`, always execute `tcgen05.alloc/dealloc/ld/st` with a converged full warp (`32` lanes), publish the allocated TMEM SMEM address via barrier/fence before `elect_one` MMA issue, and size `gridDim.x = ceil_div(M, MMATileShapeM / (use_2cta ? 2 : 1))`.
3. Ship plain `compute_XX` virtual PTX alongside `sm_XXa` cubins when forward JIT portability is required, and verify with `CUDA_FORCE_PTX_JIT=1`.

## Verification & Falsifier
- **Toolchain probe (CUDA 13.4 `ptxas`, Probe D):**
 - `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` + `clusterlaunchcontrol.try_cancel`: **PASS on `sm_100a`**.
 - Same `tcgen05.alloc` on `sm_120a`: **FAIL** (`Instruction 'tcgen05.alloc' not supported on .target 'sm_120a'`).
 - `clusterlaunchcontrol.try_cancel` standalone on `sm_120`: **PASS**.
 - `.target sm_90a` PTX passed to `ptxas -arch=sm_100a`: **FAIL** (`Program with .target 'sm_90a' cannot be compiled to future architecture`).
- **Falsifier:** A binary fails to load (`CUDA_ERROR_NO_KERNEL_IMAGE_FOR_DEVICE`) or fails `ptxas` cross-rung check if `sm_120a` routes through `sm_100a` `tcgen05` headers or `sm_90a` PTX is fed to `sm_100`.

## Pitfalls
- Treating `tcgen05.mma`'s 32-bit `idesc` operand as an optional/zero scale descriptor (it encodes mandatory MMA shape/type/sparsity metadata).
- Repeatedly calling `tcgen05.alloc` inside one CTA with a larger column count than the prior allocation (prohibited by PTX ISA).
