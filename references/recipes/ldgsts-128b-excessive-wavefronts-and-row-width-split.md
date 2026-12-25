# `ldgsts-128b-excessive-wavefronts-and-row-width-split`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** `LDGSTS.E.BYPASS.128` (`cp.async.cg`) reading `64 B/row` (`4` lanes/row) across 8 strided global rows emits `sh_exc = 8.0w` (`UncoalescedSharedAccess`) even when SMEM has `0` store bank conflicts (`shared_st_bc == 0`); SMEM XOR-swizzle cannot remove it, `cp.async.ca` inflates shared wavefronts `2.42x`, and only `128 B/row` (`BK = 128`), contiguous global layout, or `LDG.128 + STS.128` eliminates it.

## Mechanism & Math
A single warp executing `cp.async.cg.shared.global` (`LDGSTS.E.BYPASS.128`) transfers `32 lanes x 16 B = 512 B`. At SMEM's `128 B/cycle` (`32 banks x 4 B`), the theoretical minimum is **4 full-width wavefronts per warp**:
- When global rows are `>= 128 B` wide (`8` lanes/row, `BK = 128`) or contiguous across the warp (`k_pad == 64` linear), the warp fetches **4 full 128 B global cache lines** -> each L2 response fills all 32 SMEM banks -> `4` full-width wavefronts (`sh_exc = 0`, `UncoalescedSharedAccess` absent).
- When a GEMM tile uses `BK = 64 B/row` (`4` lanes/row) on strided global activations (`k_pad >= 128 B`), one 32-thread warp spans **8 disjoint 64 B half-cache-line slices** across 8 rows. Because `LDGSTS` streams each returning global cache-line response directly into SMEM without re-coalescing across separate cache lines, each 64 B arrival writes only 16 banks -> **8 half-width SMEM write transactions instead of 4 full-width ones**. Nsight Compute attributes the extra 4 wavefronts/warp to `memory_l1_wavefronts_shared_excessive` (`sh_exc = 8.0w` / `UncoalescedSharedAccess`), even though `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum == 0`!
- **Critical profiler trap (`nway` vs `sh_exc`):** In `gpu_diag.py sass-conflicts`, a `128-bit` instruction (`LDSM.16.M88.4`, `STS.128`, `LDGSTS.128`) showing `nway=4.0w` with **no `sh_exc`** is **100% conflict-free** (4 quarter-warps x 32 banks = baseline 4 wavefronts/warp). Likewise, `64-bit` `LDS.64`/`STS.64` has baseline `nway=2.0w` (`0` conflicts). Only `sh_exc > 0` or `nway > baseline_waves` indicates excessive wavefronts.

## Actionable Rule
When `ncu` reports `UncoalescedSharedAccess` and `gpu_diag.py sass-conflicts` pins `sh_exc = 7.0w..8.0w` onto `LDGSTS.E.BYPASS.128`:
1. **Check `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` first:** If `shared_st_bc == 0` (or tiny relative to `sh_exc`) and `LDGSTS` reads `< 128 B/row` strided global rows, **stop tuning SMEM XOR-swizzle** — swizzling cannot fix global-row `LDGSTS` splitting (`swizzled` and `unswizzled` produce identical `sh_exc = 8.0w`). Inspect the epilogue (`sm_out`) separately if `shared_ld_bc` / `shared_st_bc > 0`.
2. **Primary fix — widen `BK` to `128 B/row` (`8` lanes/row):** Doubles contiguous bytes per row to a full 128 B L2 cache line (`sh_exc -> 0`), doubles `kSbCount` (`2 -> 4` for `IMMA.16832`), and pairs cleanly with `Swizzle<3,4,3>` (`col16 ^ (row & 7)`).
3. **Layout fix — make global rows contiguous (`FlatK16B` or `128 B`-row packed activations):** Eliminates cross-row cache-line splits (`sh_exc -> 0`) even at `BK = 64`.
4. **Register-buffered alternative when `BK = 64` is fixed (`LDG.E.128 + STS.128`):** Decouples global loads from SMEM stores so `STS.128` merges 8 half-rows into 4 full-width SMEM wavefronts (`sh_exc -> 0`, `1.76x` faster in L2-hit unpipelined probe). Only keep if `+8..16` temp registers do not trigger an occupancy cliff or hurt DRAM-latency hiding vs async `cp.async`.
5. **Never switch `cp.async.cg` -> `cp.async.ca` (`LDGSTS.E.128`)** to chase `LDGSTS` `sh_exc`: `.ca` keeps `sh_exc = 8.0w`, inflates total shared wavefronts `2.42x`, and worsens MIO stalls `1.79x`.
6. **Avoid partial-warp `cp.async` predication (`lane < 20`):** When staging small weight/scale chunks (`< 32` `uint4`s/warp), pack multiple chunks per warp or issue full-warp contiguous `cp.async` to avoid partial-wavefront overhead (`sh_exc = 4.0w`).

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `256t`, `k_pad = 4096`, `64` iters) NCU + `sass-conflicts` proof:**
  - `k_bk64_cpasync_ldsm` (`64 B/row`, 4 lanes/row, swizzled `cp.async.cg`): `LDGSTS sh_exc = 69,632 (8.0w)`, `shared_ld_bc = 0`, `shared_st_bc = 0`, `wavefronts_shared = 505,920`, `50.02 us`.
  - `k_ldgsts_64b_noswz` vs `k_ldgsts_64b_swz`: identical `LDGSTS sh_exc = 34,816 (8.0w)` — proving SMEM swizzle has zero effect on `LDGSTS` `8.0w`.
  - `k_ldgsts_64b_contig_gmem` (same `64 B` SMEM swizzle, contiguous global source): `LDGSTS sh_exc = 0` (`UncoalescedSharedAccess` eliminated).
  - `k_bk128_cpasync_ldsm` (`128 B/row`, 8 lanes/row, strided `k_pad = 4096`, `cp.async.cg`): `LDGSTS sh_exc = 0`, `shared_ld_bc = 0`, `shared_st_bc = 0`, `wavefronts_shared = 505,920`, `50.11 us`.
  - `k_ldgsts_64b_ca_swz` (`cp.async.ca`): still `LDGSTS sh_exc = 34,816 (8.0w)`, `wavefronts_shared` surged `392,224 -> 949,280` (`2.42x`), `MIO` stall `2.97x -> 5.33x`.
  - `k_bk64_ldgsts128_ldsm` (`LDG.E.128 + STS.128`): `sh_exc = 0`, `shared_st_bc = 0`, `28.45 us` (`1.76x` vs unpipelined `50.02 us` `cp.async.cg`).
- **Falsifier:** In a pipelined GEMM where `BK = 64` `LDGSTS` reports `sh_exc = 8.0w` (`shared_st_bc == 0`) AND `mio_stall_ratio < 1.0x`, widening to `BK = 128` may yield `~0%` speedup if `505,920` hardware wavefronts are already hidden behind Tensor Core math (`50.02 vs 50.11 us` parity); always confirm net end-to-end speedup with pinned-clock NCU (`2535 MHz`) before paying extra SMEM for `BK = 128`.

## Pitfalls
- Confusing `LDGSTS` `UncoalescedSharedAccess` (`sh_exc = 8.0w`, `shared_st_bc == 0`) with a broken `LDSM` swizzle wastes iterations rewriting conflict-free SMEM indexing while leaving the actual epilogue `shared_ld_bc`/`shared_st_bc` unfixed.
- Treating `nway = 4.0w` on `LDSM.16.M88.4`/`STS.128` (with `sh_exc == 0`) as a 4-way bank conflict leads to false-positive rewrites; `4.0w` is the exact theoretical floor for 128-bit warp accesses.
