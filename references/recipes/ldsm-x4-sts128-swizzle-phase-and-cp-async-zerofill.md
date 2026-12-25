# `ldsm-x4-sts128-swizzle-phase-and-cp-async-zerofill`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Matching the SMEM XOR shift to `uint4` row width (`(row >> 2)` at 32 B, `(row >> 1)` at 64 B, `row & 7` at 128 B) eliminates 2-to-8-way `LDSM.16.M88.4` and `STS.128` bank conflicts (where naive `col ^ (row & mask)` or `+16 B` padding still conflicts 2-way), while 4-operand `cp.async` removes predicated `STS.128` tail zeroing.

## Mechanism & Math
Shared memory executes 128-bit (`uint4`) loads/stores (`STS.128`, `LDSM.16.M88.4`) across **8-lane quarter-warps**, where each lane reads 4 consecutive 32-bit banks ($8 \times 4 = 32$ banks = 1 conflict-free wavefront). When row width is $W_{\text{B}} < 128\text{ B}$ ($C = W_{\text{B}} / 16 \in \{2, 4\}$ `uint4` columns), consecutive rows step by only $4C$ banks:
- At $W_{\text{B}} = 32\text{ B}$ ($C = 2$), `LDSM.x4` touches 16 rows $\times$ 2 columns; naive `c ^ (r & 1)` repeats the same 8-bank phase every 4 rows, leaving **2-way conflicts (`8/4` waves)**. Shifting by `r >> 2` (`c ^ ((r >> 2) & 1)`) achieves **1-way (`4/4` waves)** for both `STS.128` and `LDSM.x4`.
- At $W_{\text{B}} = 64\text{ B}$ ($C = 4$), `none` gives **4-way (`16/4` waves)** and naive `c ^ (r & 3)` still leaves **2-way (`8/4` waves)** on `LDSM.x4`. Shifting by `r >> 1` (`c ^ ((r >> 1) & 3)`) or using the 8x4-to-4x8 `permuted` index `(r/2)*C*2 + (c/4)*8 + (r%2)*4 + ((c%4) ^ ((r/2)%4))` yields **1-way (`4/4` waves)** for both `STS.128` and `LDSM.x4`.
- Adding `+16 B` padding fixes `LDSM.x4` at 32 B/64 B but **regresses `STS.128` to 2-way (`8/4` waves)**.
- For boundary zeroing, `if (valid) cp.async else st.shared.v4` compiles to a warp-convergence branch (`BSSY`/`BSYNC`) plus predicated `@P0 STS.128 [addr], RZ`; passing `valid ? 16 : 0` as the 4th operand (`src-size`) of `cp.async.cg.shared.global` compiles to a single branchless `LDGSTS.E.BYPASS.128 ..., !P0`.

## Actionable Rule
1. Set `shift = (cols_u4 <= 2) ? 2 : (cols_u4 == 4 ? 1 : 0)` in `col_swizzled = col ^ ((row >> shift) & (cols_u4 - 1))` (or use the 8x4-to-4x8 permuted layout for 64 B rows), and verify both `STS.128` and `LDSM.x4` with `faial-cost --metric bc`.
2. Replace `if (valid) cp.async ... else st.shared.v4(..., {0,0,0,0})` with `cp.async.cg.shared.global [dst], [src], 16, valid_bytes`.

## Verification & Falsifier
- **Empirical probe:** `xor_shift` drops `LDSM.x4` from `2-way (8/4)` -> `1-way (4/4)` at 32 B and `4-way (16/4)` -> `1-way (4/4)` at 64 B while keeping `STS.128` at `1-way (4/4)` (vs `+16 B` pad regressing `STS.128` to `2-way`).
- **Empirical probe:** `cp.async` with `valid_bytes` removed `BSSY`/`BSYNC`, `@P0 BRA`, and `@P0 STS.128`, emitting one `LDGSTS.E.BYPASS.128 [R5], [R2.64], !P0`.
- **Falsifier:** On `128 B` (`8 uint4` cols) rows, `r >> 1` causes `2-way` `LDSM.x4` conflicts — switch `shift = 0` (`r & 7`).

## Pitfalls
- Checking only `LDSM` wavefronts hides `STS.128` regressions from `+16 B` padding; always check both store and load instructions via `memory_l1_wavefronts_shared_excessive` / `faial-bc`.
