---
id: hybrid-shared-register-state-residency
op: gdn.recurrent
technique: hybrid-smem-register-state-partitioning-and-paired-norm-barriers
bottleneck: memory-bandwidth
hardware: NVIDIA sm_89 (Ada)
regime: prefill, batch=1, M=8 ordered GDN/SSM recurrence (short 1K and long 32K contexts)
verdict: WIN
effect: Splits 128-row recurrent state into 92 SMEM rows + 36 register elements (0 B stack, 0 local loads) to accelerate M=8 recurrence 2.43x (77.64 -> 31.98 us, first-1K TTFT -14.27%); fusing paired Q/K norm reductions cuts CTA barriers 9 -> 7 (29.37 us, 2.64x vs base), reducing 32K TTFT by 5.17% and GDN share from 8.90% to 3.89%.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: Ordered recurrent state tile is reused across multiple sequential token steps (e.g. M=8), total state fits in SMEM plus bounded registers without local spills, SMEM layout is bank-conflict-free, and grid CTA count <= SM count so 1-CTA/SM residency does not hurt concurrency.
failure-modes: Holding all 128 state values in registers hits REG255 with 104 B stack spill and destroys speed; hardcoding the 92/36 split onto architectures with different SMEM or register limits breaks occupancy; altering 0..127 reduction order breaks bitwise equivalence.
---

## Hardware & Mathematical Mechanism
In an ordered `M = 8` recurrent state-space / Gated DeltaNet (GDN) kernel, the naive implementation reloads and writes back the same `[key_dim, val_dim]` state column from global memory at every token step (`77.64 us`).

1. **Why full-register residency fails:** Keeping all `128` FP32 state elements per thread in registers on `sm_89` saturates the 255-register ceiling (`REG255`) and forces a `104 B` local stack frame (`LDL`/`STL` spilling to local memory, vs `REG38 / STACK0` baseline), negating residency gains.
2. **Bank-conflict-free hybrid SMEM + register split:** Partitioning the `128` rows into **92 rows in shared memory** plus **36 elements per thread in registers** eliminates all spills while keeping state on-chip across all 8 causal transitions:
   - Layout: `smem[key_dim][val_dim]` ensures threads in a warp access contiguous `val_dim` columns with zero bank conflicts.
   - Resource footprint on `sm_89`: `REG96`, `STACK0`, `LOCAL0`, `SHARED = 48,160 B` (`92` rows + `1,056 B` scratch, fitting inside the `49,152 B` default SMEM/CTA budget).
   - Occupancy math: the grid launches `48` CTAs across `128` SMs (`48 < 128`), so 1 resident CTA/SM loses zero grid concurrency.
   - Exactness: retains exact `0..127` reduction order and all 8 causal updates -> bitwise-identical BF16 outputs and FP32 final state.
   - Speedup: `77.64 -> 31.98 us` (`2.429x`), realizing `94.7%` of projection on first-1K TTFT (`2.335 -> 2.002 s`, `-14.27%`; E2E `-6.31%`).
3. **Paired Q/K norm barrier fusion:** Fusing the two independent query and key square-sum reductions preserves each scalar's exact warp and cross-warp summation order while sharing CTA synchronization barriers. In `sm_89` SASS, `BAR.*` drops from `9 -> 7` (with identical `SHFL=31`, `FFMA=125`, `LDG/STG=45/41`, `0 LDL/STL`, `REG96/STACK0/SHARED48160`). Kernel time drops `30.31 -> 29.37 us` (`2.644x` vs base), cutting 32K TTFT `-5.17%` (`156.20 -> 148.13 s`) and compressing late-prefill GDN wall share from `8.90% -> 3.89%` (`28.71 -> 12.08 ms` per M64 tile, `-57.93%`).

## Actionable Rule
1. Profile repeated recurrent state traffic first and reject any full-register resident candidate at compile time if `cuobjdump`/`nvdisasm` reports `STACK > 0` or any `LDL`/`STL` instructions.
2. Derive the `(R_smem, R_reg)` row split analytically for the target GPU from:
   - `bytes(R_smem) + bytes(scratch) <= SMEM_per_CTA_limit`
   - `regs(R_reg) <= target_reg_cap` (with `0 B` stack spill)
   - Verify `grid_CTAs <= active_CTAs_per_SM * num_SMs` so SMEM residency does not serialize waves.
3. Store the SMEM state as `[key_dim][val_dim]` so warp lanes stride unit-step along `val_dim` with zero bank conflicts.
4. Fuse independent per-step reductions (such as Q and K norms) to share `BAR.SYNC` points without changing either scalar's warp/CTA summation tree.

## Verification & Falsifier
- **Compile-time SASS/resource gate:** Inspect `cuobjdump --resource-usage` and `nvdisasm`; require `STACK = 0`, `LOCAL = 0`, zero `LDL`/`STL`, and reduced `BAR.*` count before running GPU timings.
- **Bitwise parity:** Assert exact bit equality of both BF16 step outputs and FP32 final recurrent state before and after timing loops.
- **Post-integration re-profile:** Re-capture GPU kernel timeline (`nsys`) after integrating to verify realized wall reduction matches operator projection (`~94–95%`) and confirm whether residual GDN share has dropped below the optimization floor (`3.89%`).

## Pitfalls
- **Non-portable 92/36 split:** Never copy `92/36` across GPU architectures or head dimensions; SMEM limits, SM counts, and grid sizes change the optimal partition and whether 1-CTA/SM residency hurts occupancy.
- **Partial-route coverage:** Accelerating only the initial chunk path while leaving later long-context chunks on the base kernel leaves `~8.9%` of 32K prefill time unoptimized; verify all prefill length routes dispatch the resident kernel.
- **Hidden accumulation reorder:** Simplifying paired norm reductions into a single mixed accumulator changes floating-point rounding and breaks bitwise equivalence.
