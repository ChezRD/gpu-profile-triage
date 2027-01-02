# `sparse-page-split-soa-ballot-fc2-and-tau-streaming-topk`

- **Op:** `attention.decode`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Four verified sparsity/layout levers on `sm_89 @ 2535 MHz`: Head-Major Split-SoA sparse page index (`272 + 144 B` vs `416 B` AoS) yields **`3.66×`**, neuron-major `w2_col` `__ballot_sync`-sparse FC2 yields **`5.26×`** at `90%` exact zeros (`3.40×` at `82%`, **`0.73×`** loss at `0%`), reverse-order `tau`-gated writes + selective `discard.global.L2` drop written tiles **`-90.6%`** (`1.23×`), and a `1024`-bit SMEM Bloom penalty filter beats linear scan **`1.20×`** only at sparse `n <= 32`.

## Mechanism & Math
1. **Head-Major Split-SoA sparse page index (`0` extra VRAM):**
   - Interleaved `[page][head]{sk[272], mean[144]}` AoS cards force a `3,328 B` stride across consecutive pages and drag `35%` unused `mean` bytes during scoring. Splitting into contiguous head-major `sk[head][page][272]` and `mean[head][page][144]` shrinks stride `12.2×` / `23.1×` and keeps active metadata L2-resident.
2. **Neuron-major `w2_col` + `__ballot_sync`-sparse FC2 (for exact-zero activations like `ReLU`/`ReLU²`):**
   - Transpose FC2 weights in-place at load time (`0` extra VRAM) to `[E, H_exp, D_out]`. One `__ballot_sync(0xFFFFFFFFu, (__float_as_uint(hv) & 0x7FFFFFFFu) != 0u)` inspects 32 neurons at once (handling `-0.0` identically to `+0.0`); zero tiles skip all DRAM reads, while active bits step via `__ffs` + `mask &= mask - 1` and broadcast via `__shfl_sync` into coalesced row loads.
   - Regime boundary: with single-token zero rate `p`, batched union activity is `1 - p^T` (dense `HMMA` wins once `p < 0.35` or `T` grows past `4–8`).
3. **Reverse-order `tau`-gated streaming + selective `discard.global.L2`:**
   - Processing most-recent chunks first establishes a high running Top-K threshold `tau` on chunk 0, skipping writes for entire 32-key tiles when `max < tau` (1-byte `tile_has_gt` bitmap). Issue `discard.global.L2 [ptr], 128` strictly on 128 B lines containing written tiles to prevent DRAM writeback.
4. **SMEM Bloom filter guarding sparse Top-K repetition/presence penalties:**
   - Build a `1024`-bit (`128 B`) SMEM bitset via `atomicOr` before scanning vocabulary logits; skip the linear penalty scan whenever the bit is `0` (`0` false negatives). Always mark the linear penalty scan `#pragma unroll 1` to avoid register blowup (`REG:74..77` -> `16`). At `256` bits and `n=256`, false positives reach `63.3%`, wiping out any benefit.

## Actionable Rule
1. Split sparse-attention page descriptors into hot (`sk`) and cold (`mean`) head-major SoA arrays.
2. Enable `w2_col` ballot-sparse FC2 strictly for exact-zero activations (`ReLU`/`ReLU²`) at small batch `T` where union sparsity stays `>= 50%`; route dense activations (`SiLU`/`SwiGLU`) to dense GEMM.
3. Sweep long-context Top-K score chunks in reverse (newest-first) order with a tile bitmap + selective `discard.global.L2`.
4. Use a `1024`-bit SMEM Bloom filter only when per-slice penalty count `n <= 32` (linear scan ties at `n >= 64`).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `Split-SoA` (`16K × 8` heads): `AoS416B = 0.368 ms` -> **`SplitSoA272B = 0.100 ms` (`3.66×`)**.
  - `w2_col` (`4096 × 1024` FP32): `0%` zeros `0.441 -> 0.602 ms` (**`0.73×` loss**), `50%` `0.442 -> 0.315 ms` (**`1.40×`**), `82%` `0.442 -> 0.130 ms` (**`3.40×`**), `90%` `0.441 -> 0.084 ms` (**`5.26×`**).
  - `SDSA tau-gate` (`CTX=131K, CHUNK=32K, tau=0.90`): `gate=0` `0.0276 ms` (`2,048` written tiles) -> **`gate=1` `0.0225 ms` (`1.23×`, `192` written tiles, `-90.6%`)**.
  - SMEM Bloom (`32 CTAs × 256t`, `#pragma unroll 1`, `REG:14..16`): `n=32`: `lin = 0.0368`, `b256 = 0.0377 (0.98×)`, **`b1024 = 0.0306 (1.20×)`**; `n=64`: `0.0635 vs 0.0635 (1.00×)`; `n=256`: `0.2263 vs 0.2263 (1.00×)`.
- **Falsifier:** Running `w2_col` on SwiGLU (`~0%` exact zeros) loses `27%`; omitting `#pragma unroll 1` on `s_pt[]` at `n=64` explodes registers (`REG:16 -> 74..77`) and halves latency.

## Pitfalls
- Checking `hv != 0.0f` instead of masking the sign bit can miss negative-zero optimizations or differ across PTX FTZ modes; mask `0x7FFFFFFFu` (FP32) or `0x7FFFu` (FP16).
- Using `256`-bit 1-hash Bloom at `n >= 64` saturates the bitset and pays extra SMEM overhead with zero speedup.
