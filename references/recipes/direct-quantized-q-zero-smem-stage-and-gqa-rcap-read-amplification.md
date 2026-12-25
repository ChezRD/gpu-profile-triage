# `direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification`

- **Op:** `attention.decode`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Loading pre-rotated `int8 + block-scale` queries directly as `int32` (`char4`) into `dp4a` registers—paired with a Pure-INT epilogue (`REDUX.MAX` + `+12582912.0f` magic-bias + `cvt.pack.sat.s8.s32.b32`)—eliminates the SMEM Q-staging buffer (`3.0×` lower SMEM `1,632 -> 544 B`, `636×` fewer bank conflicts `1,273 -> 2`, `-6.0%` latency, `0` audit warnings); simultaneously, capping GQA query heads per CTA below the model's `rep = n_heads / n_kv` (`R_CAP = 6 < rep = 8`, `grid.x = 2`) silently forces `2×` duplicate KV reads (`177.7 -> 89.2 GB/s`) even when L2 absorbs half the second pass (`l2_hit = 55.9%`).

## Mechanism & Math
1. **Direct Quantized `Q` Register Load & Zero-`F2I` Pure-INT Epilogue:**
   - When the upstream Q-projection / rotation already emits `int8` + per-head block scale (`UE8M7` / `FP16`), staging FP32 `Q` through `__shared__` to quantize on-the-fly wastes `~1 KiB` SMEM, adds `LDS.128` bank conflicts, and emits mutable `float*` global traffic.
   - Loading `int32_t` (`char4`) via `__ldg` straight into `q0[g], q1[g]` registers feeds `__dp4a` with **zero** SMEM staging for `Q`.
   - Folding `q_factor = 0.5f * rsqrt(head_dim * 32) * log2(e)` into the per-head scale once before the KV loop keeps the hot loop free of redundant scalar scaling, and the epilogue reuses a compact `sm_o[128]` scratch for inverse rotation + `REDUX.MAX` (`__reduce_max_sync`) + magic-bias `+12582912.0f` + `cvt.pack.sat.s8.s32.b32` (`0` `F2I`, `0` `SHFL` amax, `0` mutable `float*` outputs).
2. **Hidden `2×` KV Read Amplification When `R_CAP < GQA rep`:**
   - High-`head_dim` (`D = 256`) multi-head decode kernels hold `o_acc[R_CAP][8]` in registers; capping `R_CAP = 6` to stay under `128 regs/thread` (`121–126 regs`, `0 B` spill) works cleanly when `rep <= 6`, but on `rep = 8` (`n_heads = 16, n_kv = 2`), `grid.x = ceil(8 / 6) = 2` launches **two independent CTAs per KV head** that each stream the entire KV cache from memory.
   - Even with a `32 MiB` L2 cache (`l2_hit = 55.9%`, `DRAM = 27.8%`), total L1TEX/L2 global load traffic doubles (`2×` KV bytes) and effective logical KV bandwidth collapses by **`2.0×`**: `44 MiB` (`D = 256, rep = 8, gx = 2`) takes the exact same time (`0.5173 ms`, `89.2 GB/s`) as `88 MiB` (`D = 128, gx = 1`, `0.5192 ms`, `177.7 GB/s`).
   - Because `122 regs/thread` caps occupancy at `33.3%` (`4 warps/SMSP`), NCU also reports `short_scoreboard = 28.4%` + `wait = 25.4%` with `xu_pipe = 4.1%` (register-limited issue latency, **not** SFU saturation).

## Actionable Rule
1. **Consume pre-rotated quantized `Q` (`int8` + scale) directly via `int32` `__ldg` into `dp4a` registers** whenever the producer already outputs quantized activations; keep attention outputs in quantized `int8 + scale` using `REDUX.MAX` + magic-bias + `cvt.pack.sat.s8.s32.b32` (respecting PTX operand order: `(q3, q2, 0)` then `(q1, q0, hi)`).
2. **Audit `grid.x == 1` per `(kv_head, batch)` for every GQA decode kernel when `L_ctx` exceeds L2:** verify `l1_global_ld_bytes / theoretical_kv_bytes <= 1.25` (not only `dram_bytes_read`, because partial L2 hits hide `2×` re-reads). When `rep > R_CAP`, split `head_dim` or `K/V` across warps inside **one** CTA (sharing one KV load in SMEM/warp) rather than splitting `rep` across `blockIdx.x`.
3. **Avoid `640 B`/`704 B` per-token stride sector waste on global loads:** check `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio` (`>= 28/32 B` target) and `UncoalescedGlobalAccess` excessive sector percentage (`< 5%` target); align or group-transpose token planes into 128-byte-aligned SoA blocks inside each `4 KiB`–`20 KiB` page.

## Verification & Falsifier
- **Live Silicon Evidence (RTX 4060 Ti `sm_89 @ 2535 MHz`, `bs = 48`, `2,048` sparse tokens, `D = 256`, `rep = 8`, `0 B` stack, 4/4 `compute-sanitizer` PASS):**

| Variant | NCU Duration | SMEM | Stack | Bank Conflicts | MIO (`pcsamp`) | `audit --strict-int` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `K5V5 p4` (FP32 Q/O, `sm_q`) | `806.21 us` | `1,632 B` | `0 B` | `1,111` | `0.15% (0.13%)` | FAIL (`float*`) |
| `K5V4 p32` (FP32 Q/O, `sm_q`) | `772.00 us` | `1,632 B` | `0 B` | `1,273` | `0.15% (0.15%)` | FAIL (`float*`) |
| **Pure-INT `K5V4 p32` (direct `int8` Q/O)** | **`758.05 us` (`-6.0%`)** | **`544 B` (`3.0×`↓)** | **`0 B`** | **`2` (`636×`↓)** | **`0.01%`** | **`PASS` (`0` err, `0` warn)** |

- **GQA `R_CAP = 6` vs `rep = 8` proof (dense `64K`, `32` splits):** `Q4_D256_64K` (`44 MiB`, `gx = 2`) `0.5173 ms` (`89.18 GB/s`) vs `GQA_D128_64K` (`88 MiB`, `gx = 1`) `0.5192 ms` (`177.71 GB/s`) — exact `2.0×` read amplification.
- **Pure-INT parity vs FP64 reference (`128` tok):** `K5V5_p4` `cos = 0.998016` (`relL2 = 0.0634`), `K5V4_p32` `cos = 0.995214` (`relL2 = 0.0979`).
- **Falsifier:** Run `gpu_diag.py ncu --kv-bytes <logical_kv_bytes>` and verify `KV_GQA_MULTI_READ` does not trigger, `shared_bc_ld < 100`, `global_ld_bytes_per_sector >= 28`, and `cos >= 0.995` against an FP64 reference.

## Pitfalls
- **PTX `cvt.pack.sat.s8.s32.b32 d, a, b, c` byte ordering:** PTX packs `d = {c[15:0], clamp(a), clamp(b)}` (`b` in byte 0, `a` in byte 1, `c[15:0]` in bytes 2..3). Calling `(q0, q1, 0)` then `(q2, q3, hi)` silently reverses byte order and destroys parity (`cos = -0.019`); always pack `(q3, q2, 0)` first, then `(q1, q0, hi)`.
- **Misdiagnosing register-limited `short_scoreboard + wait` as SFU-bound:** when `regs >= 120` (`33%` occupancy) and `xu_pipe < 10%`, `short_scoreboard ~28% + wait ~25%` is instruction-dependency latency from too few warps/SMSP, not transcendental SFU saturation—reduce register footprint or hoist loads instead of rewriting nonexistent SiLU/exp epilogues.
