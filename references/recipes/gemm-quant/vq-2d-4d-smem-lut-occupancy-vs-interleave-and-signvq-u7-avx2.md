# `vq-2d-4d-smem-lut-occupancy-vs-interleave-and-signvq-u7-avx2`

- **Op:** `gemv.quant`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replicating a 256-entry 2D VQ codebook `32x` (`16 KiB` SMEM) to eliminate bank conflicts drops `sm_89` occupancy from `12 -> 5 CTAs/SM` (`100% -> 41.7%`) and loses to a modest `4x` copy (`2 KiB` SMEM, `12 CTAs/SM`, `261.7 GB/s` cold DRAM vs `255.2 GB/s`); on CPU AVX2 without VNNI, `vpmaddubsw` (`u8 x s8 -> i16`) saturates `3.50%` of pairs unless unsigned codes/activations are clamped to `u7 [0..127]` (`0.00%` saturation).

## Mechanism & Math
1. **GPU SMEM VQ LUT replication cliff (`d1` vs `p4` vs `p32`):**
   A 256-entry 2D `int8x2` (`uint16_t`) VQ codebook occupies only `512 B` (`d1`). Under uniform random codes `0..255`, 32 warp lanes trigger multi-way SMEM bank conflicts, tempting full 32-copy per-lane replication (`p32 = 16 KiB` SMEM). On consumer GPUs (`sm_89`, `100 KiB` SMEM, `48` warps/SM), `16 KiB` per 128-thread CTA caps residency at `5 CTAs/SM` (`41.7%` theoretical occupancy vs `100.0%` at `12 CTAs/SM`) and increases per-CTA SMEM fill overhead by `32x`. Under cold-DRAM `M = 1` GEMV (`DRAM >= 90%`), a modest `4x` copy (`p4 = 2 KiB`, keeping full `12 CTAs/SM`) captures the latency-hiding sweet spot without paying the occupancy cliff.
2. **CPU AVX2 `vpmaddubsw` signed-16 saturation boundary (`u8` vs `u7`):**
   On AVX2 hosts lacking `AVX-VNNI` (`vpdpbusd`), the fast byte dot-product instruction `_mm256_maddubs_epi16` (`vpmaddubsw`) computes pairs $a_0 b_0 + a_1 b_1$ with **signed 16-bit saturation** `[-32768, 32767]`. For full `u8 [0..255] x s8 [-128..127]`, sums reach `[-65280, +64770]` and silently clamp on `3.50%` of input pairs (even excluding `-128` still saturates `3.44%`). Restricting the unsigned operand to `u7 [0..127]` (matching FBGEMM/oneDNN/GGML safe-dot conventions) bounds every pair sum strictly to `127 * (-128) * 2 = -32512 >= -32768` and `127 * 127 * 2 = 32258 <= 32767` — **mathematically zero saturations**.

## Actionable Rule
1. **GPU VQ SMEM LUT sizing:** Do **not** blindly replicate `256`-entry VQ LUTs to `32` copies (`16 KiB`) if it cuts CTA/SM residency; benchmark `d1` (`512 B`) and `p4` (`2 KiB`, zero occupancy loss) on **cold PRNG codes** (`>= 2x L2`) with `>= 16` rows/CTA amortizing LUT fill. Never benchmark VQ LUTs with `memset` constant codebytes (causes artificial 100% broadcast).
2. **CPU AVX2 fallback (no VNNI):** Whenever using `vpmaddubsw` for quantized/VQ dot products, guarantee the unsigned operand lies in `u7 [0..127]` (or split into 2 passes / accumulate via `vpdpbusd` on VNNI/AVX-512 VNNI CPUs). Never feed arbitrary `u8 [0..255]` into `vpmaddubsw`.

## Verification & Falsifier
- **Independent `sm_89 @ 2535 MHz` silicon proof** (`32768 x 4096` = `64.0 MiB` 4b uniform PRNG codes, `16 rows/CTA`, `0` output diffs, `0 B` stack, `faial DRF PASS`, `4/4 sanitize PASS`, `ncu` pinned `2535 MHz`):
  - `VQ2D d1` (`512 B` SMEM, `max 12 CTA/SM`, `regs=40`): `266.90 us` (`251.4 GB/s` DRAM, NCU `DRAM=90.4%`, `occ=61.7/100%`).
  - **`VQ2D p4` (`2 KiB` SMEM, `max 12 CTA/SM`, `regs=40`):** **`256.41 us` (`261.7 GB/s` DRAM, `1.04x` vs `d1`, NCU `DRAM=91.1%`, `occ=61.6/100%`)**.
  - `VQ2D p32` (`16 KiB` SMEM, `max 5 CTA/SM`, `regs=58`): `263.00 us` (`255.2 GB/s` DRAM, `1.01x` vs `d1` — loses to `p4`, NCU theoretical occupancy drops `100.0% -> 41.7%`, `occ=34.3/41.7%`, `DRAM=88.4%`; on 4-row L2-warm CTAs, `16 KiB` fill caused `14.52x` regression `210.5 us` vs `14.5 us`).
  - **Persistent-CTA FP32 `128`-entry `p32` confirmation (`102 × 256t`, `CUDA 13.5`):** `p1 (512 B) = 0.8264 ms`, `p4 (2 KiB) = 0.8305 ms`, `p32_cpp (16 KiB) = 0.8540 ms`, `p32_ptx (16 KiB, ld.shared.f32) = 0.8530 ms` (**`0.97×`** vs `p1`/`p4`; inline PTX matches C++ within `0.1%`).
- **Independent CPU AVX2 proof** (Ryzen AVX2, `-O3 -mavx2 -Wall -Werror`, exhaustive 2-pair check):
  - `u8[0..255] x s8[-128..127]`: `1,148 / 32,768` saturations (`3.50%`, `max_err = 25,691`, range `[-65280, +64770]`).
  - `u8[0..255] x s8[-127..127]`: `1,127 / 32,768` saturations (`3.44%`).
  - **`u7[0..127] x s8[-128..127]`:** **`0 / 32,768` saturations (`0.00%`, `max_err = 0`, exact range `[-32512, +32258]`, `68.71 GMAC/s`)**.
- **Falsifier:** On compute-bound batched VQ (`M >= 16`, where `DRAM% < 60%` and SMEM bank conflicts dominate MIO stalls), higher replication (`p8`/`p16`) can win if SMEM per CTA still sustains `>= 4 CTAs/SM` (`>= 16` warps/SM) and LUT preload is amortized over `>= 64` K-tiles.

## Pitfalls
- Initializing VQ benchmark buffers with `cudaMemset(dCodes, 0x37, ...)` makes all 32 lanes hit the same LUT entry (hardware broadcast = 0 conflicts), hiding bank-conflict behavior completely.
- Skipping `u7` clamping on AVX2 `vpmaddubsw` passes small unit tests with low-magnitude weights and silently corrupts high-magnitude outlier channels.
