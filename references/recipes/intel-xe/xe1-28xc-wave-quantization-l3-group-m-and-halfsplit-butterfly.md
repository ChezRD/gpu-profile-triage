---
id: xe1-28xc-wave-quantization-l3-group-m-and-halfsplit-butterfly
op: gemm.projection
technique: l3-16mib-group-m-swizzle-28xc-wave-sizing-and-sg16-grf-shuffle
bottleneck: scheduling
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, 28 Xe-cores, 16 MiB unified L3, 512 GB/s GDDR6)
regime: GEMM/tiled B-matrix reuse across the `16 MiB` unified L3 boundary, high-SLM (`64 KiB`) vs low-SLM (`8 KiB`) wave quantization, and `SIMD16` multi-row MV reductions
verdict: WIN
effect: Tile swizzling (`GROUP_M`) speeds up `32 MiB` B-matrix GEMM (`> 16 MiB` L3) by `3.64x` (`2.697 ms` at `gm=1` -> `0.740 ms` at `gm=32`) while hurting `4 MiB` B-matrix GEMM (`< 16 MiB` L3) by `-18.5%` (`0.092 -> 0.109 ms`); `64 KiB` SLM exhibits a hard `2.0x` wave step at `33 -> 36` WGs (`1.272 -> 2.536 ms`) whereas `8 KiB` SLM stays flat through `57` WGs (`1.309 ms`) and runs `2.84x` faster at `112` WGs (`1.840` vs `5.218 ms`); `SIMD16` half-split butterfly cuts MV ISA `-18.3%` (`389 -> 318` lines, `0.000` diff) but gives only `1.006-1.015x` on GDDR6-bound MV because DG2 lowers `SIMD16` shuffles to 1-cycle GRF regioning.
model-scope: any tiled GEMM, MoE expert projection, or subgroup-reduced GEMV kernel on Intel Arc DG2/Battlemage GPUs
preconditions: GEMM B-matrix working set exceeds the `16 MiB` unified L3 capacity without raster swizzling, or grid sizes cross high-SLM wave boundaries on 28 Xe-cores
failure-modes: 3.64x L3 thrashing when launching row-major `gm=1` grids on `> 16 MiB` weight matrices; `-18.5%` slowdown from applying `GROUP_M=32` unconditionally to `<= 4 MiB` L3-resident matrices; `2.0x-2.84x` wave-quantization tail latency from `64 KiB` SLM at `36..112` WGs
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, `28` Xe-cores, `16 MiB` unified L3, IGC `26.44`, `DMESG_DELTA=0`)**:

### 1. `16 MiB` Unified L3 Raster `GROUP_M` Swizzle Cliff (`A/B/B/A`)
| `GROUP_M` | `B = 4 MiB` (`< 16 MiB` L3) | Delta vs `gm=1` | `B = 32 MiB` (`> 16 MiB` L3) | Speedup vs `gm=1` |
|---|---|---|---|---|
| `1` (row-major) | **`0.092 ms` (best)** | `1.000x` | `2.697 ms` | `1.00x` |
| `2` | `0.095 ms` | `0.968x` | `1.486 ms` | `1.81x` |
| `4` | `0.097 ms` | `0.948x` | `1.003 ms` | `2.69x` |
| `8` | `0.103 ms` | `0.893x` | `0.837 ms` | `3.22x` |
| `16` | `0.106 ms` | `0.868x` | `0.785 ms` | `3.44x` |
| `32` | `0.109 ms` | **`0.844x` (`-18.5%`)** | **`0.740 ms` (best)** | **`3.64x`** |

### 2. `28`-Xe-Core Wave Quantization (`WGS=256`, `iters=40,000`)
| `n_wgs` | `64 KiB` SLM (`SIMD32`) | `64 KiB` SLM (`SIMD16`) | `8 KiB` SLM (`SIMD32`) | `8 KiB` Speedup vs `64 KiB` |
|---|---|---|---|---|
| `24..33` | `1.271-1.273 ms` (`1` wave) | `1.171-1.172 ms` (`1` wave) | `1.309 ms` | `0.97x` |
| `36..58` | **`2.536-2.538 ms` (`2` waves, `2.0x`)** | **`2.336-2.338 ms` (`2` waves, `2.0x`)** | `1.309 ms` (`<=57`) | **`1.94x`** |
| `84..85` | `3.915 ms` (`3` waves) | — | `1.523 ms` | **`2.57x`** |
| `112..113` | `5.218 ms` (`4` waves) | — | `1.840 ms` | **`2.84x`** |

### 3. `SIMD16` Half-Split Butterfly vs Naive `sub_group_reduce_add` (`M=65,536`, `max_abs_diff = 0.000e+00`)
| `K` | Naive `sub_group_reduce_add` (`389` insns, `64` shuffles) | Half-Split Butterfly (`318` insns `-18.3%`, `30` shuffles) | Speedup |
|---|---|---|---|
| `32` | `0.0320 ms` | `0.0315 ms` | `1.015x` |
| `64` | `0.0567 ms` | `0.0564 ms` | `1.006x` |
| `128` | `0.1176 ms` | `0.1167 ms` | `1.008x` |
| `256` | `0.2495 ms` | `0.2496 ms` | `0.999x` |

1. **L3-Gated `GROUP_M` Swizzling:** When `B` exceeds the `16 MiB` unified L3 (`32 MiB`), row-major `gm=1` sweeps across all `N` columns before returning to the next `M` strip, evicting `B` from L3 on every row (`2.697 ms`). Grouping `16-32` M-tiles per N-column keeps `B` hot in the `16 MiB` L3 (`0.740 ms`, **`3.64x`**). When `B <= 8 MiB` fits wholly in L3, `GROUP_M` adds index/dispatch skew with zero cache benefit (`-18.5%`).
2. **Harvested DG2 Wave Quantization:** At `64 KiB` SLM, `n_wgs` up to `33` completes in `1` wave (`1.272 ms`), then snaps **`2.0x`** at `36..58` WGs (`2.537 ms`), `3.0x` at `84` (`3.915 ms`), and `4.0x` at `112` (`5.218 ms`). Keeping SLM `<= 8-16 KiB` allows multi-WG residency per Xe-core, staying flat at `1.309 ms` up to `57` WGs and reaching `2.84x` faster throughput at `112` WGs.
3. **Why Xe1 Half-Split Butterfly Is Only `1.01x` (Unlike CUDA's `~3x`):** Half-split butterfly eliminates `18.3%` of ISA instructions (`389 -> 318`) and cuts shuffle ops `2.13x` (`64 -> 30`) with bit-exact `0.000` parity, which is still cleaner for register pressure and I-cache; however, on DG2 `SIMD16` `intel_sub_group_shuffle_xor` lowers to 1-cycle GRF register regioning (`mov`), not CUDA's MIO-throttled `SHFL.BFLY`, so GDDR6 bandwidth completely dominates FP32 MV even at `K=32`.

## Actionable Rule

1. Gate `GROUP_M` tile swizzling on working-set size relative to the `16 MiB` unified L3: use `GROUP_M = 1` when `B_bytes <= 8 MiB`, and enable `GROUP_M = 16..32` when `B_bytes > 16 MiB` (up to `3.64x` speedup).
2. Keep SLM `<= 16 KiB` (avoiding `> 32 KiB` / `64 KiB` SLM) whenever grid sizes land in `36..112` WGs on 28-Xe-core DG2 to prevent `2.0x-2.84x` wave-quantization tail stalls.
3. Use `SIMD16` half-split butterfly for cleaner ISA (`-18.3%` instructions, zero scalar broadcast) when reduction epilogues are compute- or I-cache-bound, but do not expect `3x` speedups on GDDR6-bandwidth-bound GEMV.

## Verification & Falsifier

- A/B/B/A benchmark `gm in {1, 4, 8, 16, 32}` at both `B <= 4 MiB` and `B >= 32 MiB`: assert `gm=1` wins on `B <= 4 MiB` and `gm=16..32` beats `gm=1` by `>= 3.0x` on `B >= 32 MiB`.
- For any kernel using `> 32 KiB` SLM (`AUDIT_XE_SLM_POW2_CLIFF`), verify `n_wgs` either fits in `1` wave (`<= 28..32`) or trim SLM to `<= 16 KiB` and verify `>= 1.9x` speedup at `n_wgs = 56`.
- **Falsifier:** On fused register-resident reductions (e.g., online softmax / quantized dequant epilogues with zero DRAM bottleneck), half-split butterfly's `-18.3%` instruction cut can yield larger compute gains than on DRAM-bound FP32 MV.

## Pitfalls

- Enabling `GROUP_M=32` globally across all GEMM shapes silently regresses small-matrix decode/projection kernels (`<= 4 MiB`) by `18.5%`.
- Copying CUDA `3x` half-split butterfly expectations blindly onto GDDR6-bound Xe1 GEMV wastes optimization cycles when the real bottleneck is DRAM bandwidth or `28`-XC wave quantization.

## Related Recipes

- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [xe1-l3-16mib-warm-queue-illusion-event-flush-and-fill-parity](xe1-l3-16mib-warm-queue-illusion-event-flush-and-fill-parity.md)
- [l2-aware-group-m-tile-swizzle-and-cta-rasterization](../gemm-and-tc/l2-aware-group-m-tile-swizzle-and-cta-rasterization.md)
- [multivalue-half-split-warp-butterfly-sum](../reductions-and-sampling/multivalue-half-split-warp-butterfly-sum.md)
