# `flat-k16b-zero-swizzle-weight-layout-orthogonal-gemv-and-imma`

- **Op:** `gemm.projection`
- **Bottleneck:** `smem-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Storing quantized weights in a single flat `[K_bytes / 16, N, 16 B]` layout eliminates 100% of weight SMEM XOR-swizzle/padding across every `(BM, BN, BK, STAGES, WARPS)` tile (`offset = ks * BN + row`, mathematically `0` bank conflicts on `LDSM.M88.4` / `LDSM S4->S8` / `LDSM S2->S4`) while serving BOTH `M=1` coalesced `dp4a` `WarpGemv` (`252.8 GB/s = 87.8%` DRAM peak, `0 BAR.SYNC`, `0` SMEM) AND batched `IMMA` (`150.49 TOPS`, `TC=88.64%`, beating `cuBLAS INT8` `147.3 TOPS` on `sm_89`) from the exact same VRAM buffer.

## Mechanism & Math
Complex tile-specific weight swizzles (`W_SWIZZLE_SHIFT`, `W_SWIZZLE_MASK`, `W_PAD_BYTES`) couple the VRAM weight layout tightly to `(BN, BK, STAGES)` and frequently regress bank conflicts whenever tile dimensions change.

Laying out resident weights in `[K_bytes / 16, N, 16 B]` (`FlatK16B`, i.e., `K`-chunks outer, `N` rows inner, `16 B` = one `uint4` per `(kc, n)`):
1. **Mathematically Zero Weight Bank Conflicts (Zero Swizzle, Zero Padding):**
   - In SMEM, store weight tiles linearly as `addr = sw_st + (ks * BN + row) * 16`.
   - Each row occupies `16 B` = `4` consecutive 32-bit SMEM banks (`(row * 4 .. row * 4 + 3) mod 32`).
   - Any 8 consecutive rows `0..7` accessed by `LDSM.16.M88.4`, `LDSM S4->S8` (`half = (lane >> 3) & 1`), or `LDSM S2->S4` map bijectively onto all 32 banks `0..31` with **0 conflicts** regardless of `BM`, `BN`, `BK`, `STAGES`, or `WARPS`.
2. **100% Orthogonal Single VRAM Buffer (`M=1` GEMV + All Batched `IMMA` Tiles + SW `LOP3`):**
   - **`M = 1` `WarpGemv` (`1 thread = 1 output row n`):** 32 threads in a warp read `W_flat[kc * N + (bn + 0..31)]` = `32 × 16 B = 512 B` perfectly contiguous coalesced `LDG.128.EF`, accumulate via `dp4a` in registers with **`0 BAR.SYNC`, `0` SMEM, `0` warp-reduce**.
   - **`M >= 16` `IMMA` GEMM:** every tile shape (`32×128×64`, `128×128×64`, `128×128×128`, `256×128`) streams the exact same `W_flat` buffer via `cp.async.cg` into unswizzled SMEM (`offset = ks * BN + r`), feeding either hardware `LDSM S4->S8`/`S2->S4` or SW `LOP3` with zero repacking.
3. **Live Silicon Verification (`sm_89`, `2535 MHz`, ONE shared `W_flat` buffer, `RING=6` cold DRAM, `faial-drf` PASS, `4x compute-sanitizer` PASS, `FP64 max_abs = 0.0`):**
   - `M = 1` `gemv_flat_w4a8_m1` (`14336×4096`): `38 regs`, `0 BAR`, `116.38 us` -> **`252.8 GB/s` (`87.8%` of `288 GB/s` peak)**, `smem_st_bc = 0`, `smem_ld_bc = 0`.
   - `M = 32` `32×128×64 s3` (`4096×4096`): `48 regs`, `28.29 TOPS`, **`238.3 GB/s` (`82.7%` peak)**.
   - `M = 128` `128×128×128 s2` (`4096×14336`): `128 regs`, **`118.51 TOPS`**, **`262.5 GB/s` (`91.1%` peak)**.
   - `M = 4096` `128×128×128 s2` (`4096×4096`): `128 regs`, **`150.49 TOPS`** (**beats `cuBLAS INT8` `147.3 TOPS`**), `TC = 88.64%`, `mio_throttle = 3.88%`, `smem_st_bc = 0`, `smem_ld_bc = 0.3%`.

## Actionable Rule
1. Standardize resident quantized weights (`W8A8`, `W4A8`, `W2A4`, `FP8`, `FP4`) on `[K_bytes / 16, N, 16 B]` (`FlatK16B`) with **zero weight SMEM swizzle** (`offset = ks * BN + r`).
2. Keep `M = 1` N-coalesced `dp4a` `WarpGemv` (`blockDim = 64/128`) and all batched `IMMA` tile schedules (`SmallM` through `PrefillCompute`) reading the exact same `W_flat` pointer with zero layout conversion.
3. Keep separate layouts only for zero-copy cold offload (`RawGguf`), 2-limb `Ozaki-2`, or native hardware block-scaled `OMMA.SF`/`UTCOMMA`.

## Pitfalls & Falsifiers
- **Activation `X`-tile swizzle width mismatch (caught by `ncu`):** Even with `0` conflicts on `W_flat`, using `X` swizzle `(c ^ (r & 3))` on `BK = 64` (`64 B/row`) causes **`8.4M` `smem_ld_bc`** because `64 B/row` requires `(r >> 1) & 3` (`128 B/row` `BK = 128` uses `r & 3`, dropping conflicts to `~0.3%`). Always match `X`-tile XOR shift to row width in bytes (`32B -> r>>2`, `64B -> r>>1`, `128B -> r&7`).
