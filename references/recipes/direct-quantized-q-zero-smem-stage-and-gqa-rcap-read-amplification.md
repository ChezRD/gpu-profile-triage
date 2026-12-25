# `direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification`

- **Op:** `attention.decode`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Loading pre-rotated `int8 + block-scale` queries directly as `int32` (`char4`) into `dp4a` registers—paired with a Pure-INT epilogue (`REDUX.MAX` + `+12582912.0f` magic-bias + `cvt.pack.sat.s8.s32.b32`)—eliminates the SMEM Q-staging buffer (`3.0×` lower SMEM `1,632 -> 544 B`, `636×` fewer bank conflicts `1,273 -> 2`, `-6.0%` latency); for GQA `R_CAP` vs `rep = H_q / H_kv`, raising SIMT `R_CAP` to `rep` wins up to `rep = 8` (`89 -> 138.4 GB/s` on `D = 256, 256K`, `168r / 0 B`), whereas at `rep = 16` (`D = 128`) widening SIMT `R_CAP` (`8`/`16`) or adding SMEM `1read + BAR.SYNC` regresses `-32%..-41%` because `rep = 16` SIMT decode is compute-bound (`DRAM = 19.7%, fp32_fma = 25.1%, 5.75×` above DRAM floor) and must pivot to Tensor Core `IMMA.16832.S8` (`M = 16`).

## Mechanism & Math
1. **Direct Quantized `Q` Register Load & Zero-`F2I` Pure-INT Epilogue:**
   - When the upstream Q-projection / rotation already emits `int8` + per-head block scale (`UE8M7` / `FP16`), staging FP32 `Q` through `__shared__` to quantize on-the-fly wastes `~1 KiB` SMEM, adds `LDS.128` bank conflicts, and emits mutable `float*` global traffic.
   - Loading `int32_t` (`char4`) via `__ldg` straight into `q0[g], q1[g]` registers feeds `__dp4a` with **zero** SMEM staging for `Q`.
   - Folding `q_factor = 0.5f * rsqrt(head_dim * 32) * log2(e)` into the per-head scale once before the KV loop keeps the hot loop free of redundant scalar scaling, and the epilogue reuses a compact `sm_o[128]` scratch for inverse rotation + `REDUX.MAX` (`__reduce_max_sync`) + magic-bias `+12582912.0f` + `cvt.pack.sat.s8.s32.b32` (`0` `F2I`, `0` `SHFL` amax, `0` mutable `float*` outputs).
2. **GQA `R_CAP < rep` Read Amplification & the Exact `rep = 8` vs `rep = 16` SIMT-to-IMMA Boundary:**
   - **Moderate GQA (`rep <= 8`, e.g. `D = 256, rep = 8`):** Capping `R_CAP = 6` yields `grid.x = ceil(8 / 6) = 2`, launching two independent CTAs per KV head that stream the entire KV cache twice—cutting effective logical bandwidth in half (`177.7 -> 89.2 GB/s`) even with `l2_hit = 55.9%`. Raising `R_CAP = 6 -> 8` (`168 regs, 0 B stack`) eliminates the 2nd pass and restores `138.4 GB/s` (`1.212 ms` on `160 MiB 256K K5V4`).
   - **High GQA (`rep = 16`, e.g. `H_q = 32, H_kv = 2, D = 128` at `256K = 80 MiB K5V4`):** Splitting into `grid.x = 4` (`R_CAP = 4`) causes `4.12×` L1 read amplification (`l1_ld = 371.2 MB` vs `dram = 90.0 MB`, `l2_hit = 60.8%`), **yet naive SIMT `1read` attempts regress sharply**:
     - `R_CAP = 8` (`153r / 0 B`) loses `-31.9%` (`2.41` vs `1.83 ms`) by halving occupancy;
     - `R_CAP = 16` (`252r / 640 B stack`) loses `-40.9%` (`2.58` vs `1.83 ms`) to local stack spills;
     - SMEM-tiled `1read` SIMT (`64 tok`, `2× BAR.SYNC`, `111r / 0 B`) wins `1.28×` on short `2K` sliding windows (`0.0306` vs `0.0392 ms`), but loses `-36.2%` on `256K` (`2.55` vs `1.87 ms`) due to barrier overhead and lower occupancy.
   - **Root cause (NCU proof):** On `256K`, `1×` physical DRAM read of `80 MiB` costs only **`0.329 ms`**, whereas `R_CAP = 4` SIMT takes **`1.894 ms` (`5.75×` above DRAM floor)** with `DRAM = 19.7%`, `SM = 54.2%`, `fp32_fma = 25.05%`, `TC = 0.0%`—the serial 16-head SIMT FP32/exp2/SHFL loop is **SIMT-compute-bound**, not DRAM-bound. Because `rep = 16` matches the native height `M = 16` of **`IMMA.16832.S8`** (`174.7 TOPS` vs `18.7 TFLOPS` SIMT), the real fix at `rep >= 16` is switching to Tensor Core `IMMA.16832.S8` (`1×` KV read + `9.3×` compute ceiling, cutting `256K` `6L`/`13L` floors from `11.0 / 23.8 ms` toward `~2.5 / ~5.5 ms`).

## Actionable Rule
1. **Consume pre-rotated quantized `Q` (`int8` + scale) directly via `int32` `__ldg` into `dp4a` registers** whenever the producer already outputs quantized activations; keep attention outputs in quantized `int8 + scale` using `REDUX.MAX` + magic-bias + `cvt.pack.sat.s8.s32.b32` (respecting PTX operand order: `(q3, q2, 0)` then `(q1, q0, hi)`).
2. **Choose GQA decode architecture strictly by `rep = H_q / H_kv`:**
   - **`rep <= 8`:** Set `R_CAP = rep` (`grid.x = 1`, `0 B` stack) so each CTA reads KV once (`l1_global_ld_bytes / theoretical_kv_bytes <= 1.25`).
   - **`rep >= 16` (or `rep * M_draft >= 16`):** Do **NOT** force `R_CAP = 16` or SMEM-tiled `BAR.SYNC` in SIMT on long context (`>= 32K`); pivot directly to Tensor Core **`IMMA.16832.S8`** (`M = 16`, see `multiquery-imma-single-kv-read`). Reserve SMEM `1read` SIMT only for short L2-resident sliding windows (`<= 2K`).
3. **Avoid `640 B`/`704 B` per-token stride sector waste on global loads:** check `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio` (`>= 28/32 B` target) and `UncoalescedGlobalAccess` excessive sector percentage (`< 5%` target); align or group-transpose token planes into 128-byte-aligned SoA blocks inside each `4 KiB`–`20 KiB` page.

## Verification & Falsifier
- **Live Silicon Evidence #1 — Direct `int8` Q/O (`sm_89 @ 2535 MHz`, `bs = 48`, `2,048` sparse tok, `D = 256, rep = 8`, `0 B` stack, 4/4 `compute-sanitizer` PASS):**

| Variant | NCU Duration | SMEM | Stack | Bank Conflicts | MIO (`pcsamp`) | `audit --strict-int` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `K5V5 p4` (FP32 Q/O, `sm_q`) | `806.21 us` | `1,632 B` | `0 B` | `1,111` | `0.15% (0.13%)` | FAIL (`float*`) |
| `K5V4 p32` (FP32 Q/O, `sm_q`) | `772.00 us` | `1,632 B` | `0 B` | `1,273` | `0.15% (0.15%)` | FAIL (`float*`) |
| **Pure-INT `K5V4 p32` (direct `int8` Q/O)** | **`758.05 us` (`-6.0%`)** | **`544 B` (`3.0×`↓)** | **`0 B`** | **`2` (`636×`↓)** | **`0.01%`** | **`PASS` (`0` err, `0` warn)** |

- **Live Silicon Evidence #2 — GQA `R_CAP` Crossover (`sm_89 @ 2535 MHz`, dense `256K` `K5V4`):**
  - **`D = 256, rep = 8` (`160 MiB`):** `R_CAP = 6` (`grid.x = 2`) `~89 GB/s` -> `R_CAP = 8` (`grid.x = 1`, `168r / 0 B`) **`1.2120 ms` (`138.4 GB/s`, `+55%`)**.
  - **`D = 128, rep = 16` (`80 MiB`, `DRAM floor = 0.329 ms`):**

| SIMT Variant (`D = 128, rep = 16, 256K`) | `regs / stack` | `sp = 32` | `sp = 64` | Logical BW | Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`R_CAP = 4` (`grid.x = 4`, `4.12×` L1 amp)** | **`103r / 0 B`** | **`1.8727 ms`** | **`1.8284 ms`** | **`45.9 GB/s`** | Best SIMT (`DRAM=19.7%, fp32_fma=25.1%`) |
| `R_CAP = 8` (`grid.x = 2`) | `153r / 0 B` | `2.9394 ms` | `2.4114 ms` | `34.8 GB/s` | Occupancy cliff (`-31.9%`) |
| `R_CAP = 16` (`grid.x = 1`) | `252r / 640 B` | `2.5501 ms` | `2.5763 ms` | `32.6 GB/s` | Local stack spill (`-40.9%`) |
| SMEM-tiled `1read` (`64 tok`, `2× BAR.SYNC`) | `111r / 0 B` | `2.5509 ms` | — | `32.9 GB/s` | Wins `1.28×` on `2K` SWA, loses on `256K` |

- **Pure-INT parity vs FP64 reference (`128` tok):** `K5V5_p4` `cos = 0.998016` (`relL2 = 0.0634`), `K5V4_p32` `cos = 0.995214` (`relL2 = 0.0979`).
- **Falsifier:** Run `gpu_diag.py ncu --kv-bytes <logical_kv_bytes>`. Check `l1_global_ld_bytes / dram_bytes_read`, `fp32_fma_pct`, and `tensor_pct`: if `KV_GQA_MULTI_READ` fires alongside `fp32_fma_pct >= 20%` and `DRAM < 30%`, do not widen SIMT `R_CAP` past `8`—implement `IMMA.16832.S8` (`M = 16`).

## Pitfalls
- **PTX `cvt.pack.sat.s8.s32.b32 d, a, b, c` byte ordering:** PTX packs `d = {c[15:0], clamp(a), clamp(b)}` (`b` in byte 0, `a` in byte 1, `c[15:0]` in bytes 2..3). Calling `(q0, q1, 0)` then `(q2, q3, hi)` silently reverses byte order and destroys parity (`cos = -0.019`); always pack `(q3, q2, 0)` first, then `(q1, q0, hi)`.
- **Misdiagnosing register-limited `short_scoreboard + wait` as SFU-bound:** when `regs >= 120` (`33%` occupancy) and `xu_pipe < 10%`, `short_scoreboard ~28% + wait ~25%` is instruction-dependency latency from too few warps/SMSP, not transcendental SFU saturation—reduce register footprint or hoist loads instead of rewriting nonexistent SiLU/exp epilogues.
- **Assuming `1×` KV read in SIMT always beats `4×` L1 read at `rep = 16`:** at `rep = 16`, SIMT is compute-bound (`5.75×` above DRAM floor), so cutting occupancy or adding `BAR.SYNC` to save L2/L1 bandwidth makes wall time slower until compute moves to Tensor Core `IMMA.16832`.
