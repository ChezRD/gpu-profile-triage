---
id: xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv
op: ssm.recurrent
technique: xe1-tile-major-l3-dedup-256grf-gdn-residency-wy-binary-inversion-and-kv-reg-stream
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 16 MiB L3, 128/256-GRF, OpenCL 3.0 NEO / IGC 26.44)
regime: speculative-verify MoE dispatch (`L=4`), `128`-row GDN/SSM recurrent state residency, `C=32` WY `(I+L)^-1` inversion, and `D=256` KV attention streaming on Intel Xe1
verdict: WIN
effect: Remapping `L=4` verify MoE WGs from pair-major `(tile, row)` to **tile-major `(row, tile)`** on a `64 MiB` expert pool (`> 16 MiB` L3) yields **`2.286x`** (`942.9` vs `412.4 GB/s` effective); for `128`-row GDN recurrence, Xe1 inverts CUDA's `92/36` SMEM split — **`256-GRF` `100%` GRF (`0.554 ms`)** and `64/64` (`0.567 ms`) beat `92/36` **`1.58-2.14x`** and `100%` SLM **`2.43x`**; `O(log2 C)` WY Binary Block Inversion + `+1` bank-pad beats sequential **`1.19x`** (`0.843` vs `1.001 ms`, whereas `+1` pad on sequential regresses `1.89x`); and on `D=256` KV streaming, `Single32K` (`2 WGs/XC`) beats `Double64K` (`+8.1%`) while `0 B` SLM `RegDirect` wins **`2.82-3.04x`** (`8.08` vs `22.74-24.58 ms`).
model-scope: any speculative-verify MoE GEMM, GDN/Mamba/linear-attention recurrent layer, or long-context `D=128/256` KV attention kernel targeting Intel Xe1
preconditions: MoE verify launches repeated experts across `L >= 2` rows exceeding DG2's `16 MiB` L3, GDN maintains a `128`-row state per head, WY inverts `C=32` triangular chunks, or attention streams `D=256` KV tiles
failure-modes: launching pair-major `(tile, row)` MoE WGs thrashes DG2's `16 MiB` L3 `L` times (`412` vs `943 GB/s`); porting CUDA's `92/36` SMEM-heavy GDN split onto Xe1 leaves `2.14x` on the table vs `256-GRF` GRF-heavy residency; adding `+1` SLM stride pad to sequential WY breaks pow2 indexing (`1.89x` slowdown); double-buffering `D=256` KV crosses `32 -> 64 KiB` (`1 WG/XC` cliff); `memory_order_acq_rel` + `memory_scope_device` emits `fence.ugm.evict.tile` + `fence.ugm.invalidate.tile`
---

## Hardware & Mathematical Mechanism

Direct silicon probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, 16 MiB L3, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` verify four architectural transfer laws across MoE, GDN/SSM, and Attention:

| Workload & Variant (`acm-g10 @ 2400 MHz`) | `SLM` / `GRF` / `ISA` | Measured Time | Effective Throughput / Speedup |
|---|---|---|---|
| **MoE Verify (`64 MiB` pool > `16 MiB` L3, `L=4`):** `pair_major (tile, row)` | `0 B` SLM, `128-GRF` | `0.621 ms` | `412.4 GB/s` eff (L3 thrash) |
| **MoE Verify (`64 MiB`, `L=4`):** **`tile_major (row, tile)`** | Same kernel body, swapped `gid_x/y` | **`0.272 ms`** | **`942.9 GB/s` eff (`2.286x` WIN!)** |
| **GDN `128`-row State (`SIMD16`):** `s128_r0` (`100%` SLM) | `0` scr, `128` / `256-GRF` | `1.348 / 1.375 ms` | Worst (`2.43x` slower) |
| **GDN `128`-row State:** `s92_r36` (CUDA `sm_89` optimum) | `0` scr, `128` / `256-GRF` | `1.185 / 0.876 ms` | `1.58-2.14x` slower than GRF-heavy |
| **GDN `128`-row State:** `s64_r64` / **`s0_r128` (`256-GRF`)** | `4` scr (`s64_r64`) / `55` scr (`s0_r128`) | **`0.567 / 0.554 ms`** | **`2.14x` WIN** (`256-GRF` = `8 KiB/thr`!) |
| **WY `C=32` `(I+L)^-1`:** `seq_p0` / `seq_p1` / `bin_p0` / **`bin_p1`** | `31` vs **`5` barriers** (`O(log2 32)`) | `1.001` / `1.894` / `0.986` / **`0.843 ms`** | **`bin_p1` `+18.7%`** (`seq_p1` `1.89x` trap!) |
| **`D=256` KV Stream (`64+64 MiB`):** `Double64K` / `Single32K` / **`RegDirect`** | `64 KiB` (`1 WG`) / `32 KiB` (`2 WGs`) / `0 B` | `24.58` / `22.74` / **`8.08 ms`** | `Single32K +8.1%`, **`RegDirect 3.04x`** |
| **Lazy-Binade (`RMARGIN=2`) inside `XMX dpasw` loop** (`T=4K`) | `sub_group_any` skips `511/512` `native_exp2` | **`0.382 ms`** vs `0.397 ms` | **`+3.8%`**, `rel_L2 = 6.59e-08` |
| **Last-WG atomic (`acq_rel`, `memory_scope_device`)** | `fence.ugm.evict.tile` + `invalidate.tile` | `20` insts, L3-flushing fence emitted | Keep outside hot inner loops |

1. **Why Tile-Major MoE Hits `2.286x` on DG2's `16 MiB` L3:** With `64 MiB` of active expert tiles (`> 16 MiB` L3), pair-major scheduling (`gid_x = tile`, `gid_y = row`) finishes all `256` tiles for `row 0` before starting `row 1`, evicting every tile from L3 before reuse (`412.4 GB/s`). Swapping grid axes to `tile_major` (`gid_x = row`, `gid_y = tile`) schedules all `L=4` verify rows of the same tile back-to-back while that `256 KiB` tile is hot in L3 (`942.9 GB/s` eff).
2. **Why GDN State Residency Inverts CUDA (`256-GRF` Beats `92/36` `2.14x`):** NVIDIA `sm_89` caps each thread at `255` 32-bit regs (`1 KiB/thr`), forcing `92` of `128` state rows into SMEM. On Xe1, `256-GRF` (`-cl-intel-256-GRF-per-thread`) provides `8 KiB` of register file per SIMD16 thread — keeping `64–128` rows in GRF (`0.554–0.567 ms`) eliminates `128` per-step SLM traffic bursts and beats `92/36` (`1.185 ms` in `128-GRF`) by `2.14x`.
3. **Why WY Binary Block Inversion Needs `+1` Pad While Sequential Regresses `1.89x`:** Cutting `31` sequential barriers to `5` (`O(log2 32)`) + `+1` column pad removes 32-bank conflicts during `M[k][c]` column reads (`0.843 ms`, `+18.7%`), whereas `+1` stride in sequential forward-substitution replaces shift indexing with integer multiply in a `31`-barrier serial loop (`1.894 ms`).

## Actionable Rule

1. **Schedule Speculative-Verify / Multi-Row MoE WGs Tile-Major (`gid_x = row, gid_y = tile`):** Captures `2.29x` L3 expert dedup on DG2's `16 MiB` L3 with zero kernel-body changes; avoid unnecessary `acq_rel + memory_scope_device` fences inside hot loops (`fence.ugm.evict.tile`).
2. **Use `256-GRF` GRF-Heavy Residency (`s0_r128` or `s64_r64`) for `128`-Row GDN/SSM States on Xe1:** Do not port CUDA's `92/36` SMEM-heavy split (`2.14x` slower in `128-GRF`); pair chunked WY `(I+L)^-1` with `O(log2 C)` Binary Block Inversion + `+1` bank-pad (`0.843 ms`).
3. **Avoid `64 KiB` Double-Buffered SLM on `D=256` Attention:** Keep SLM `<= 32 KiB` (`Single32K` `2 WGs/XC`, `+8.1%`) when SLM reuse is required, stream straight into registers (`RegDirect`, `3.04x`) for low-reuse decode, and apply Lazy-Binade (`RMARGIN=2`) inside XMX attention loops to skip `native_exp2` (`+3.8%`, `rel_L2 = 6.59e-08`).

## Verification & Falsifier

- Measure `pair_major` vs `tile_major` on cold `>= 32 MiB` expert pools (`> 16 MiB` L3) and confirm effective BW exceeds GDDR6 ceiling (`> 500 GB/s`).
- Check `.ze_info` `slm_size` (`<= 32768`) and `ocloc disasm` (`fence.ugm.evict.tile` count) via `gpu_diag.py xe-audit --dump-dir <disasm>`.
- **Falsifier:** When total active expert footprint fits completely inside `16 MiB` L3 (`<= 12 MiB`), `pair_major` and `tile_major` converge to identical L3 speed; for `M >= 16` prefill attention where each `K/V` tile is reused `>= 16x` across `Q` rows, `Single32K` SLM reuse overtakes `RegDirect`.

## Pitfalls

- Porting CUDA's `92/36` SMEM/register GDN split verbatim onto Xe1 `128-GRF` sacrifices `2.14x` throughput vs `256-GRF` GRF-heavy residency (`0.554` vs `1.185 ms`).
- Adding `+1` bank padding to a sequential `O(C)` WY forward-substitution loop on Xe1 causes a `1.89x` regression (`1.894` vs `1.001 ms`); only apply `+1` padding with `O(log2 C)` Binary Block Inversion (`0.843 ms`).

## Related Recipes

- [xe1-28xc-wave-quantization-l3-group-m-and-halfsplit-butterfly](xe1-28xc-wave-quantization-l3-group-m-and-halfsplit-butterfly.md)
- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [tile-major-dispatch-dedups-repeated-expert-reads](../metal/tile-major-dispatch-dedups-repeated-expert-reads.md)
- [hybrid-shared-register-state-residency](../ssm-recurrent/hybrid-shared-register-state-residency.md)
- [gdn-wy-binary-block-inversion-log-depth](../ssm-recurrent/gdn-wy-binary-block-inversion-log-depth.md)
- [lazy-binade-softmax-rebase-skips-acc-rescale](../attention-kv/lazy-binade-softmax-rebase-skips-acc-rescale.md)
