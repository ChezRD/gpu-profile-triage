---
id: sm90-wgmma-scaled0-st-async-fence-proxy-and-c7515-hazards
op: gemm.projection
technique: sm90-wgmma-scaled0-st-async-fence-proxy-swizzle128b-and-c7515
bottleneck: coherence-and-sync
hardware: NVIDIA sm_90a (Hopper)
regime: Hopper warpgroup WGMMA GEMM/attention pipelines using TMA, `st.async.shared::cluster`, and `SWIZZLE_128B` descriptors
verdict: CONDITIONAL
effect: [UNTESTED ON LOCAL HARDWARE -- multi-source Hopper sm_90a synthesis] Setting `scale-d=0` on the first K-tile skips accumulator register zero-init/reads; `st.async.shared::cluster` enables asynchronous cluster SMEM transfers with mbarrier tracking; `fence.proxy.async.shared::cta` + 1024B `SWIZZLE_128B` alignment + `C7512..C7520` hard-fail checks prevent silent Hopper WGMMA/TMA memory hazards.
model-scope: any `sm_90a` Hopper WGMMA + TMA GEMM, FlashAttention-3, or cluster-reduction kernel
preconditions: target architecture is `sm_90a` (`-gencode=arch=compute_90a,code=sm_90a`), warpgroup-level 128-thread MMA (`wgmma.mma_async`), and async-proxy SMEM descriptors
failure-modes: omitting `fence.proxy.async.shared::cta` after generic SMEM writes lets `wgmma`/TMA read stale data; misaligning `SWIZZLE_128B` SMEM base below `1024 B` silently scrambles swizzle bits; ignoring `ptxas` `C7512|C7515|C7518|C7519|C7520` warnings leaves live WGMMA register/barrier hazards in cubins
---

## Hardware & Mathematical Mechanism

> **[UNTESTED ON LOCAL HARDWARE — multi-source Hopper `sm_90a` synthesis]**
> Synthesized and cross-verified across multiple independent Hopper `sm_90a` PTX/SASS architecture references and production `sm_90a` kernel implementations; re-verify timing and exact `ptxas` behavior on live `sm_90a` silicon before promoting defaults.

1. **`wgmma.mma_async` `scale-d = 0` First-Tile Accumulator Initialization:**
   - The `scale-d` immediate operand in `wgmma.mma_async` (`0` = overwrite `D = A*B`, `1` = accumulate `D = A*B + D`) eliminates explicit accumulator register zeroing (`MOV Rd, RZ` across 32..128 accumulator registers) on `kt == 0` and avoids reading uninitialized accumulator operands before the first warpgroup MMA completes.
   - Always pair `wgmma.mma_async` inline PTX with `: "memory"` clobber and `wgmma.fence.sync.aligned` before the warpgroup group begins, then `wgmma.commit_group` + `wgmma.wait_group` before reading `D` registers or reusing SMEM tiles.

2. **Cluster Async Store (`st.async.shared::cluster`) & `fence.proxy.async.shared::cta`:**
   - Hopper `mapa.shared::cluster.u32` + `st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32` (`STAS`) performs asynchronous shared-memory stores to peer CTAs in a threadblock cluster while signaling transaction bytes on the receiving CTA's `mbarrier` with **zero sender release barrier** (avoiding waiting out in-flight atomics that otherwise cause ~14% backward stalls).
   - Generic SMEM stores (`STS`) and async-proxy consumers (`TMA` / `wgmma` SMEM descriptors) live in **distinct PTX memory proxies**: any CTA-local generic SMEM write consumed by `wgmma` or TMA store MUST be separated by `fence.proxy.async.shared::cta;` (with `: "memory"` clobber).
   - Likewise, Hopper `LDSM.16.M88.4` does NOT stall `SYNCS.ARRIVE [xEmpty]` (`ptxas` can hoist `ARRIVE` above consumer instructions unless ordered after the dependent `wgmma.commit_group` / scheduling barrier, and every `ldmatrix` must carry `: "memory"` clobber).

3. **`SWIZZLE_128B` `1024 B` Base Alignment & `ptxas` `C7512..C7520` Hazards:**
   - Hopper `SWIZZLE_128B` TMA/WGMMA descriptors XOR bits `[9:7]` with bits `[6:4]`, requiring the SMEM base address to be **`1024 B`-aligned** (not merely `128 B`-aligned); misalignment below `1024 B` silently permutes columns and can produce `NaN`s in block-scaled FP8 GEMMs.
   - `ptxas` emits Hopper WGMMA/pipeline hazard codes **`C7512`** (wide accumulator split), **`C7515`** (accum register hazard — avoid by peeling `k=0` with `scale-d=0`), **`C7518`**, **`C7519`** (omitted `wgmma.fence` causes `ptxas` to reinsert up to 11 barriers), and **`C7520`** (conditional `if (idx==0) barWait()` between `wgmma`s serializes the pipeline). Treat all five codes as hard failures in `ptxas-matrix`.

## Actionable Rule

1. Use `scale-d = 0` on the initial K-tile of `wgmma.mma_async` (switching to `scale-d = 1` for subsequent tiles) and include `: "memory"` clobber on every `wgmma.mma_async`, `ldmatrix`, `stmatrix`, and `st.async` inline PTX statement.
2. Insert `fence.proxy.async.shared::cta` between generic SMEM writes and TMA/`wgmma` async-proxy reads, and align every `SWIZZLE_128B` SMEM tile base to `1024 B`.
3. Fail builds automatically whenever `ptxas` emits any `C7512|C7515|C7518|C7519|C7520` diagnostic (enforced by `ptxas_tool.py`).

## Verification & Falsifier

- Compile with `-gencode=arch=compute_90a,code=sm_90a -Xptxas=-v,-Werror` via `gpu_diag.py ptxas-matrix` and verify `0` `C7512..C7520` warnings, `0 B` stack, and expected `WGMMA`/`STAS` opcodes.
- Run `gpu_diag.py hygiene <src> --strict` to verify `SYNC-01` (`: "memory"` clobber on `wgmma`/`ldmatrix`/`st.async`).
- On live `sm_90a` silicon, run `compute-sanitizer --tool racecheck` and FP64 differential parity across multi-K tiles and cluster sizes.

## Pitfalls

- Aligning a `SWIZZLE_128B` SMEM buffer to only `alignas(128)` passes compilation cleanly yet corrupts data silently when the linker places the buffer at an odd `128 B` offset modulo `1024 B`.
- Treating `C7515` as a harmless warning allows `ptxas` to leave register-reuse hazards between `wgmma.mma_async` and subsequent `FFMA`/`FADD` epilogue instructions.
