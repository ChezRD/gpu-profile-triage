# `tma-emulation-oob-zero-fill-and-store-overhead`

- **Op:** `cuda.kernel`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Relying on Hopper/Blackwell hardware TMA OOB zero-filling without explicit cp.async zfill predicates silently injects garbage/NaNs on sm_80..sm_89 fallbacks, while using TMA SMEM-staged stores for regular contiguous row-wise writes incurs avoidable fence/staging overhead vs direct coalesced STG.128/256.

## Mechanism & Math
Hardware TMA (`cp.async.bulk.tensor` on `sm_90+`) performs descriptor-driven bounds checking and automatically zero-fills out-of-bounds SMEM elements. On pre-Hopper GPUs (`sm_80..sm_89`), TMA-style tile abstractions fall back to `cp.async` (`LDGSTS`) or register-staged `LDG -> STS`, which do **not** zero-fill OOB coordinates unless the kernel supplies the 4-operand `cp.async.* [dst], [src], 16, src_bytes` (`src_bytes = pred ? 16 : 0`) or explicit predicate zeroing; otherwise OOB garbage propagates as `NaN` through `exp2`/softmax/GEMM accumulators. Conversely, on regular contiguous row-wise stores (e.g. RMSNorm, pointwise epilogues without SMEM tile reuse), routing writes through SMEM -> fence -> TMA bulk store (`STG` bypass via TMA S2G) adds SMEM bank traffic, `fence.proxy.async`, and bulk-group commit waits compared to direct register-to-global coalesced `STG.E.128`/`256`.

## Actionable Rule
1. On any kernel targeting `sm_80..sm_89` (or shared `sm_80+` fallbacks) with partial/ragged/paged tiles, always emit explicit `src_size = valid ? 16 : 0` in 4-operand `cp.async` (or explicit `0` store when `!valid`) and verify with `compute-sanitizer --tool initcheck` + odd non-tile-multiple shapes.
2. For regular contiguous row-wise kernels with no SMEM output reuse, emit direct coalesced `STG.E.128` (or `STG.E.256` on `sm_100+`) instead of SMEM-staged TMA stores, and benchmark `allow_tma=False` on stores.
3. For ragged/paged indices on `sm_90+`, never fall back to per-element `LDG` across the entire tile when page-base addresses are aligned: gather only the scalar page ID, then issue aligned `cp.async`/`TMA` for the contiguous page payload.

## Verification & Falsifier
- **Silicon / SASS check (`sm_89` Probe B):** 4-operand `cp.async.cg [dst], [src], 16, src_bytes` compiles to predicated `LDGSTS.E.BYPASS.128 [R9], [R2.64], !P0` (hardware zero-fill on `src_bytes=0`), whereas unpredicated `LDG -> STS` leaves uninitialized or stale data on partial tiles.
- **Cross-source evidence:** Explicit zero-init fix in sparse paged KV tiled-copy (`sm_90`) eliminated NaNs on ragged KV boundaries, and disabling TMA on row-wise RMSNorm stores recovered `+10..30%` throughput.
- **Falsifier:** If `compute-sanitizer --tool initcheck` passes on ragged lengths (`seq_len % TILE_N != 0`) and direct `STG.128` is within 2% of TMA store, no remediation is needed.

## Pitfalls
- Multiplying OOB elements by `0.0f` after loading garbage fails when the garbage bit pattern is `NaN` or `Inf` (`NaN * 0.0f == NaN`); always zero via `cp.async` `src_bytes=0` or `pred ? val : 0.0f` selection.
