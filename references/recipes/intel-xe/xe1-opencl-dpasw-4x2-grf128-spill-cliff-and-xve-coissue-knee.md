---
id: xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee
op: gemm.int8
technique: opencl-dpasw-grf128-spill-avoidance-and-xmx-xve-coissue-budget
bottleneck: register-pressure
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 EUs, 16 XMX/XC, OpenCL 3.0 NEO / IGC 26.44, xe KMD 7.0)
regime: register-tight SIMD8 OpenCL INT8/INT4/BF16 XMX GEMM tiles (4x2 accumulators) and fused XMX+XVE dequant/epilogue inner loops
verdict: WIN
effect: Switching a 4x2 SIMD8 XMX tile from `dpas` to split `dpasw` cuts A-tile GRFs (`32->16`), eliminating `1,024 B` scratch spills (`27` stores + `27` loads) inside `128-GRF` (`192.29 -> 213.11 TOPS`, `+10.8%`, `93.0%` of `229.4 TOPS` peak @ `2400 MHz`) while preserving `8 threads/EU`; in `128-GRF` up to `8` SIMD8 FP32 FMAs per `dpasw.8x8` co-issue at `0.961-1.001x` (100% free), whereas `256-GRF` (`4 threads/EU`) degrades dual-issue starting at `2` FMAs (`+6.1%`) and loses `+27.2%` at `8` FMAs.
model-scope: any OpenCL or SYCL XMX GEMM, quantized weight dequantization + matmul, or fused activation/scale inner loop on Intel Xe1
preconditions: kernel targets Xe1 `SIMD8` (`intel_reqd_sub_group_size(8)`) with `intel_sub_group_*_split_matrix_mad_k*` (`dpasw`) and pairs even/odd threads inside a workgroup
failure-modes: using full `dpas` on a 4x2 accumulator tile in `128-GRF` triggers `1,024 B` scratch spills (`-9.8%` even with zero memory traffic), forcing `-cl-intel-256-GRF-per-thread` halves EU thread occupancy (`8 -> 4 threads/EU`) and collapses free XMX+XVE dual-issue headroom (`+27.2%` tax at 8 FMA/dpasw), and exceeding `8` FMA per `dpasw.8x8` turns XVE into the bottleneck (`1.66x` slower at `16` FMA/dpasw)
---

## Hardware & Mathematical Mechanism

Direct silicon sweep on `Intel Arc A750 (acm-g10, locked 2400 MHz, 448 groups x 128 items = 7,168 SIMD8 subgroups, 512 iters x 32 dpas/iter = 481 Gops, theoretical INT8 peak = 229.4 TOPS @ 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)`:

### 1. `4x2` Accumulator Tile GRF Spill Crossover (`dpas` vs `dpasw` in `128-GRF` vs `256-GRF`)

A `4x2` `SIMD8` XMX tile holds `8` accumulators (`8 x 8 = 64` GRFs) plus `2` B-tiles (`2 x 8 = 16` GRFs) plus `4` A-tiles (`32` GRFs for `dpas` vs `16` GRFs for `dpasw`). Together with addressing/loop live state, `dpas` crosses the `128-GRF` ceiling while `dpasw` stays comfortably below it:

| Mode + Kernel (`4x2` tile) | `.ze_info` Scratch | ISA Spill Sends | Runtime | Achieved INT8 TOPS | `%` of `229.4 TOPS` Peak | EU Threads |
|---|---|---|---|---|---|---|
| `128-GRF` `dpas` (`matrix_mad_k32`) | **`1,024 B`** | **`27` st + `27` ld** | `2.502 ms` | `192.29 TOPS` | `83.8%` | `8/EU` |
| **`128-GRF` `dpasw` (`split_matrix_mad_k32`)** | **`0 B`** | **`0`** | **`2.257 ms`** | **`213.11 TOPS` (`+10.8%`)** | **`92.9%`** | **`8/EU`** |
| `256-GRF` `dpas` (`matrix_mad_k32`) | `0 B` | `0` | `2.260 ms` | `212.89 TOPS` | `92.8%` | `4/EU` |
| `256-GRF` `dpasw` (`split_matrix_mad_k32`) | `0 B` | `0` | `2.255 ms` | `213.31 TOPS` | `93.0%` | `4/EU` |

### 2. XMX (`dpasw.8x8`) + XVE FP32 FMA Co-Issue Knee (`128-GRF` vs `256-GRF`)

One `dpasw.8x8` occupies the XMX systolic pipeline for `8` cycles, while the SIMD8 XVE FPU issues `1` `mad` per cycle. Dual-issuing XMX and XVE instructions concurrently requires enough ready hardware threads per EU (`8 threads/EU` in `128-GRF`) to feed both pipes without scoreboard bubbles:

| Interleaved FP32 FMAs per `dpasw.8x8` | `128-GRF` (`8 thr/EU`) Time & Ratio | `128-GRF` XMX TOPS | `256-GRF` (`4 thr/EU`) Time & Ratio | `256-GRF` XMX TOPS |
|---|---|---|---|---|
| `0` FMA/`dpasw` (`co0`) | `2.818 ms` (`1.000x`) | `170.71 TOPS` | `2.688 ms` (`1.000x`) | `178.99 TOPS` |
| `2` FMA/`dpasw` (`co2`) | **`2.709 ms` (`0.961x` faster!)** | **`177.57 TOPS`** | `2.853 ms` (`1.061x`) | `168.63 TOPS` |
| `4` FMA/`dpasw` (`co4`) | **`2.722 ms` (`0.966x` free)** | **`176.73 TOPS`** | `2.975 ms` (`1.107x`) | `161.71 TOPS` |
| **`8` FMA/`dpasw` (`co8`)** | **`2.821 ms` (`1.001x` free knee)** | **`170.49 TOPS`** | **`3.420 ms` (`1.272x`, `-21.4%`)** | **`140.67 TOPS`** |
| `16` FMA/`dpasw` (`co16`) | `4.681 ms` (`1.661x` XVE-bound) | `102.76 TOPS` | `5.062 ms` (`1.884x`) | `95.02 TOPS` |

1. **Why `co2`/`co4` Beat `co0` in `128-GRF`:** Interleaving `2-4` independent XVE FP32 `mad` ops between `dpasw.8x8` instructions breaks XMX SWSB read-after-write stalls and raises sustained XMX throughput from `170.7` to `177.6 TOPS` (`+4.0%`).
2. **Exact Free Co-Issue Ceiling (`8` FMAs / `dpasw.8x8`):** Up to `8` SIMD8 FP32 FMAs per `dpasw.8x8` hide completely behind the `8`-cycle systolic tenure in `128-GRF` (`1.001x`). At `16` FMAs/`dpasw`, XVE FPU cycles (`16`) exceed XMX cycles (`8`), dropping XMX throughput to `102.8 TOPS` (`1.661x`).
3. **Why `256-GRF` Kills Dual-Issue Headroom:** Halving EU occupancy from `8` to `4` threads/EU starves the Xe1 dual-issue scheduler. Even `2` FMAs/`dpasw` incur `+6.1%` overhead, and `8` FMAs/`dpasw` degrade by `+27.2%` compared to `+0.1%` in `128-GRF`.

## Actionable Rule

1. **Prefer `dpasw` (`split_matrix_mad`) Over `256-GRF` to Fix `128-GRF` XMX Spills:** Whenever an Xe1 `SIMD8` XMX GEMM spills in `128-GRF` (`spill_size > 0` with `dpas > 0` and `dpasw == 0`), switch A-operand loads to `int4` (`short2` on Xe2) and use `intel_sub_group_*_split_matrix_mad_k*` (`dpasw`) BEFORE resorting to `-cl-intel-256-GRF-per-thread`.
2. **Keep Fused XVE Work Within `<= 8` SIMD8 Ops per `dpasw.8x8` in `128-GRF`:** Fuse INT4/INT8 dequantization, scale application, or bias/activation work directly into the `dpasw.8x8` K-loop up to `8` XVE ops per `dpasw.8x8` (`0%` XMX penalty in `128-GRF`).
3. **Budget Co-Issue Tax When `256-GRF` Is Unavoidable:** Only opt into `256-GRF` when the register footprint exceeds `128-GRF` even with `dpasw`, and keep interleaved XVE ALU ops minimal inside `256-GRF` XMX loops (`2-4` FMAs already cost `+6-11%`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <disasm>` and `gpu_diag.py xe-ocloc-matrix <kernel.cl> --archs acm-g10`: assert `0 B` scratch spills (`spill_size == 0`) in `128-GRF` and check `AUDIT_XE_DPAS_SPILL_TRY_DPASW` when a `128-GRF` `dpas` kernel spills without using `dpasw`.
- Verify `dpasw` pairing in `.ze_info` (`grf_count: 128`, `simd_size: 8`) and confirm `dpasw.8x8` count in `.text.*.asm`.
- **Falsifier:** On a pure compute-bound `4x2` tile with `0` interleaved XVE ops and `0` memory stalls, `256-GRF dpas` (`212.89 TOPS`) matches `128-GRF dpasw` (`213.11 TOPS`); the `128-GRF dpasw` advantage appears as soon as XVE dequant/epilogue co-issue (`+27%` at 8 FMAs) or GDDR6/SLM latency hiding is active.

## Pitfalls

- Reaching immediately for `-cl-intel-256-GRF-per-thread` when a `dpas` GEMM spills in `128-GRF`: it removes the spill on paper (`0 B`) while silently sacrificing `2x` thread occupancy and turning free `8-FMA/dpasw` dequant co-issue into a `+27.2%` stall.
- Forgetting that `dpasw` requires workgroup size to be an even multiple of subgroups (`>= 2` SIMD8 subgroups = `>= 16` work-items, paired even/odd threads sharing the A-tile).
- Stuffing `16+` scalar unpack/scale ops per `dpasw.8x8` into the inner loop and assuming XMX+XVE co-issue is unbounded (`16` FMAs costs `1.66x` even in `128-GRF`).

## Related Recipes

- [xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16](xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16.md)
- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
