# `quarter-warp-flipped-sts128-and-stride40-epilogue`

- **Op:** `attention.prefill`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Rotating two `uint4` write halves across quarter-warps (`flip = ((lane >> 2) & 1) << 2`) eliminates 2-way `STS.128` SMEM bank conflicts on XOR-swizzled 128B tiles at `+0 B` SMEM (`ncu` store BC **`2,228,224 -> 1`**, **`1.68×` speedup**); for `float2` (`STS.64`) epilogues, `+1` (`stride=33`) crashes with `CUDA_ERROR_MISALIGNED_ADDRESS` — use `+2` (`34`) or `+8` (`40`, **`3.87×`**); for `cp.async` quantized KV staging, **splitting interleaved 17-chunk (`16 val + 1 scale`) loops into contiguous 16-val + 1-scale phases** cuts NCU L2 read sectors **`40,960 -> 34,816` (`-15.0%`, up to `1.53×` on strided KV)** and runs **`1.16×` faster** (`2.7 -> 2.3 us`).

## Mechanism & Math
1. **Why XOR-swizzled tiles still suffer 2-way `STS.128` conflicts:**
   - On NVIDIA GPUs, `STS.128` (`uint4`, 16 B = 4 banks per thread) executes in **4 quarter-warp wavefronts** (8 lanes × 4 banks = 32 banks/wavefront).
   - Consider a 128B-wide (`8 × uint4`) XOR-swizzled SMEM tile where each warp writes 8 rows × 4 lanes (`row = base + (lane >> 2)`, `c = lane & 3`), with each lane issuing two `STS.128` stores (`col_a = c ^ (r & 3)` and `col_b = (c ^ (r & 3)) ^ 4`).
   - Within quarter-warp 0 (`lanes 0..7`): `lanes 0..3` sit on `row r0` and write `cols 0..3` (**banks `0..15`**), while `lanes 4..7` sit on `row r0+1` and *also* write `cols 0..3` (**banks `0..15`**) — leaving banks `16..31` completely empty and triggering a **2-way store bank conflict on every `STS.128`**!
   - **Quarter-warp flip fix (`+0 B` SMEM):** Add `qflip = ((lane >> 2) & 1) << 2`: `lanes 0..3` store their first `uint4` into `cols 0..3` (banks `0..15`) while `lanes 4..7` store their second `uint4` into `cols 4..7` (banks `16..31`), then swap halves on the second `STS.128`. All 8 lanes in every quarter-warp cover **all 32 distinct banks (`0..31`) = 1-way (`0` conflicts)** while writing the exact same final SMEM layout!
2. **Why `float2` (`STS.64`) epilogues break `+1` float padding (`stride=33`) and need `stride=34` or `40`:**
   - A `[4][16][32]` float epilogue buffer written with `float2` (`STS.64`, 8 B = 2 banks/thread, half-warp = 16 lanes × 2 banks = 32 banks) puts adjacent rows `32` banks apart -> massive bank conflicts (`540.3 us`).
   - Applying the textbook scalar `+1` pad (`stride = 33` floats = `132 B`) makes every odd row **4-byte aligned, NOT 8-byte aligned**, causing immediate **`CUDA_ERROR_MISALIGNED_ADDRESS`** on `float2*` `STS.64`!
   - Padding by `+2` floats (`stride = 34`, `136 B`, 8B-aligned, `34 % 32 == 2`) or **`+8` floats (`stride = 40`, `160 B`, 16B-aligned for both `float2` `STS.64` AND `float4`/`uint4` `STS.128`, `40 % 32 == 8`)** makes `STS.64` conflict-free (`3.85–3.87×` faster).
3. **Why interleaved 17-chunk (`16 val + 1 scale`) `cp.async` loops amplify L2 read sectors (`1.18×..1.53×`):**
   - A flat loop `for (idx = tid; idx < 32 * 17; idx += blockDim.x)` branching `(idx % 17 < 16) ? &vals[...] : &scales[...]` mixes payload-tensor and scale-tensor addresses inside the same warp `cp.async.cg` wave, shattering 128 B coalescing.
   - Splitting into Phase 1 (all `32 × 16` contiguous value chunks, 512 B/warp) followed by Phase 2 (all `32` contiguous scale chunks) drops `ncu` `lts__t_sectors_op_read.sum` **`40,960 -> 34,816` (`-15.0%`, up to `1.53×` on strided KV pages)** and cuts latency **`2.7 -> 2.3 us` (`1.16×`)** on `sm_89`.

## Actionable Rule
1. Whenever a warp issues 2× `STS.128` per lane across a 128B (`8 × uint4`) XOR-swizzled tile with 4 lanes per row, flip the write order on odd rows (`qflip = ((lane >> 2) & 1) << 2`, `col_a = ((c ^ (r & 3)) + qflip) & 7`, `col_b = col_a ^ 4`). Costs `+0 B` SMEM and drops `STS.128` conflicts to 0.
2. Never use `+1` float (`stride = 33`) padding on SMEM tiles accessed with `float2`/`uint2` (`STS.64`/`LDS.64`) or `float4`/`uint4` (`STS.128`/`LDS.128`). Use `+2` (`stride = 34`) minimum for 8B accesses and **`+8` (`stride = 40` floats / `160 B`)** whenever 16B alignment is also needed.
3. Verify with `gpu_diag.py faial --mode bc` (which natively evaluates 8B/16B half/quarter-warp wavefronts) and `gpu_diag.py sass-conflicts`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `272 CTAs × 128t`, `256` iters, `ncu` bank-conflict counters):**
  - `k_sts128_swz<FLIP=false>` (naive XOR): `117.82 us`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum = 2,228,224`.
  - `k_sts128_swz<FLIP=true>` (quarter-warp flip, `+0 B` SMEM): **`70.29 us` (`1.68×` speedup)**, **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum = 1`** (`99.99995%` elimination!).
  - `k_sts64_epilogue<STRIDE>` (`float2` `STS.64`):
    - `STRIDE = 32`: `540.30 us` (severe conflicts).
    - `STRIDE = 33`: **`CUDA_ERROR_MISALIGNED_ADDRESS`** (crash on odd row).
    - `STRIDE = 34` (`+2` pad): **`140.43 us` (`3.85×` speedup)**.
    - `STRIDE = 40` (`+8` pad, 16B-aligned): **`139.61 us` (`3.87×` speedup)**.
- **Falsifier:** If a tile is populated via `cp.async.cg` (global->SMEM bypassing registers) and read exclusively via `ldmatrix`, `STS.128` is not emitted; apply the quarter-warp flip only when threads store register tiles (e.g., transposed/quantized staging or epilogues) into SMEM via `STS.128`.

## Pitfalls
- Remember to apply the matching `qflip` only to the **write order** (which of `v0`/`v1` goes first), NOT to the logical address of `v0` vs `v1` — i.e., if `qflip != 0`, write `v1` to `col_a` (`cols 4..7`) and `v0` to `col_b` (`cols 0..3`) so the stored SMEM contents remain byte-for-byte identical!
- Adding `+8` floats per row increases epilogue SMEM by `+25%`; verify CTA SMEM + `reserved_smem_per_cta` (`+1024 B` on `sm_89+`) does not drop active CTAs/SM.
