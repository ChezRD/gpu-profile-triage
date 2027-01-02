---
id: xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover
op: gemm.projection
technique: xe1-pow2-slm-hardware-granularity-cliff-and-grf128-vs-256-crossover
bottleneck: occupancy
hardware: Intel Arc / Xe1 (acm-g10 / DG2, 28 Xe-cores, 64 KiB max SLM/WG, 128 vs 256 GRF)
regime: barrier-heavy SLM-tiled kernels near 8/16/32 KiB SLM boundaries and register-pressure tuning between `128-GRF` (8 threads/XVE) and `256-GRF` (4 threads/XVE)
verdict: WIN
effect: DG2 allocates SLM per work-group in strict hardware power-of-2 steps (`8/16/32/64 KiB`) — adding just `+4 B` past `8,192 B` (`1.56x`), `16,384 B` (`1.81x`), or `32,768 B` (`1.93x`, collapsing to `1 WG/XC`) instantly halves resident WGs/Xe-core; trimming SLM below a pow2 ceiling or widening `WGS` (`128 -> 256 -> 512`) recovers `1.49-2.80x`; for GRF mode, `128-GRF` beats `256-GRF` `+30.2%` on low-register kernels (`16` live floats), breaks even (`1.007x`) at `48` live floats, and loses `1.403x` at `80` live floats where `256-GRF` preserves `SIMD16` over `SIMD8`.
model-scope: any SLM-tiled GEMM, attention, norm, or high-register compute kernel on Intel Xe1
preconditions: kernel allocates SLM near `8/16/32 KiB` (`+1` padding element or scalar spillover) or selects `-cl-intel-128-GRF-per-thread` vs `-cl-intel-256-GRF-per-thread`
failure-modes: silent `1.56-1.93x` occupancy collapse from `+4 B` SLM spillover across `8,192`/`16,384`/`32,768 B`, `2.80x` throughput loss from pairing `WGS=64-128` with `32-64 KiB` SLM, and `-23.2%` slowdown from blindly forcing `256-GRF` on low-register kernels
---

## Hardware & Mathematical Mechanism

Measured on live Intel Arc A750 (`acm-g10` / DG2, `28` Xe-cores, fixed total work `N = 229,376` work-items, `128` barrier-staggered SLM+FMA steps, `0 B` spill, `DMESG_DELTA = 0`):

| SLM / WG (Exact Bytes) | Hardware Rounded Allocation | `WGS = 64` | `WGS = 128` | `WGS = 256` | `WGS = 512` | Cliff Impact (`WGS=128`) |
|---:|---:|---:|---:|---:|---:|---|
| `4,096 B` (`4 KiB`) | `4 KiB` | `0.2149 ms` | `0.1881 ms` | `0.1894 ms` | `0.1906 ms` | Saturated occupancy |
| `8,192 B` (`8 KiB`) | `8 KiB` | — | `0.2181 ms` | — | — | Exact `8 KiB` ceiling |
| **`8,196 B` (`+4 B`!)** | **`16 KiB` (2x jump)** | — | **`0.3397 ms`** | — | — | **`1.56x` instant slowdown** (matches `16 KiB` `0.3392 ms`) |
| `16,384 B` (`16 KiB`) | `16 KiB` | `0.5958 ms` | `0.3392 ms` | `0.2139 ms` | `0.1907 ms` | Exact `16 KiB` ceiling |
| **`16,388 B` (`+4 B`!)** | **`32 KiB` (2x jump)** | `1.1527 ms` (`24K`) | **`0.6132 ms`** | `0.3256 ms` (`24K`) | `0.2188 ms` (`24K`) | **`1.81x` instant slowdown** (`20/24/32 KiB` identical `0.613 ms`) |
| `32,768 B` (`32 KiB`) | `32 KiB` | `1.1528 ms` | `0.6133 ms` | `0.3250 ms` | `0.2186 ms` | Exact `32 KiB` ceiling (`2 WGs/XC`) |
| **`32,772 B` (`+4 B`!)** | **`64 KiB` (`1 WG/XC`!)** | `2.2997 ms` (`48/64K`) | **`1.1842 ms`** | `0.6102 ms` (`48/64K`) | `0.3400 ms` (`48/64K`) | **`1.93x` instant slowdown** (`48/64 KiB` identical `1.184 ms`) |

| Register Pressure Tier (`0 B` spill) | `128-GRF` (`.ze_info` SIMD / time) | `256-GRF` (`.ze_info` SIMD / time) | Ratio (`128 / 256`) | Verdict |
|---|---|---|---|---|
| Low (`16` live floats) | **`SIMD16`, `0.0751 ms`** | `SIMD32`, `0.0978 ms` | **`0.768x`** (`128-GRF` `+30.2%` faster) | **Keep `128-GRF`** (8 vs 4 hw threads/XVE) |
| Medium (`48` live floats) | `SIMD16`, `0.2197 ms` | `SIMD16`, `0.2182 ms` | `1.007x` (break-even) | Prefer `128-GRF` unless near spill |
| Heavy (`80` live floats) | `SIMD8`, `0.5056 ms` | **`SIMD16`, `0.3603 ms`** | **`1.403x`** (`256-GRF` `+40.3%` faster) | **Use `256-GRF`** to avoid `SIMD8` downgrade / spills |

1. **Power-of-2 SLM Hardware Rounding Trap:** DG2 rounds every work-group's SLM footprint up to the next power of two (`8 -> 16 -> 32 -> 64 KiB`). Adding even a single `4 B` scalar or `+1`-element padding stride to an `8/16/32 KiB` SLM tile wastes nearly 50% of the subslice SLM bank and cuts active WGs/Xe-core in half (`1.56x`, `1.81x`, and `1.93x` measured jumps). At `> 32 KiB`, a subslice drops to `1 WG/XC`, stalling all threads on every `barrier()`.
2. **Thread-Count Compensation & `128` vs `256` GRF Crossover:** When a tile genuinely requires `32 KiB` SLM (`2 WGs/XC`), widening `WGS` from `128 -> 256 -> 512` refills hardware thread slots (`0.6130 -> 0.3250 -> 0.2186 ms`, **`2.80x` faster**). Conversely, `-cl-intel-256-GRF-per-thread` halves hardware threads/XVE (`8 -> 4`), penalizing low-register kernels `-23.2%`, and should be enabled **only** when `128-GRF` downgrades an XVE kernel to `SIMD8` or spills (`+40.3%` win at `80` live floats).

## Actionable Rule

1. Keep per-WG SLM strictly `<= 8,192 B`, `<= 16,384 B`, or `<= 32,768 B` — never cross a power-of-2 SLM boundary by a few bytes (`+4 B` to `+4 KiB` costs `1.56x-1.93x` occupancy); reuse/union SLM buffers across non-overlapping phases to stay below the cliff.
2. Whenever SLM must sit in `17-32 KiB` or `33-64 KiB`, pair it with `WGS = 256-512` (never `64-128`) so resident threads/Xe-core remain high (`1.49-2.80x` faster).
3. Keep `128-GRF` as the default for low/medium-register kernels (`+30.2%` vs `256-GRF`); switch to `-cl-intel-256-GRF-per-thread` only when `.ze_info` shows `128-GRF` spilling or downgrading a non-XMX kernel to `SIMD8` (`+40.3%` win).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <dir>` (flags `AUDIT_XE_SLM_POW2_CLIFF` whenever `.ze_info` `slm_size` sits in a wasted pow2 overhang `8-12 KiB`, `16-24 KiB`, or `> 32 KiB`) and `gpu_diag.py xe-isa-verify --expect no_slm_pow2_cliff`.
- Compare `128-GRF` vs `256-GRF` via `.ze_info` (`simd_size`, `spill_size`) and interleaved `A/B/B/A` timing.
- **Falsifier:** On Xe2 (`bmg-g21`/`g31`, larger SLM/subslice), probe `16,384` vs `16,388 B` and `32,768` vs `32,772 B` live to confirm hardware SLM rounding granularity.

## Pitfalls

- Adding a 4-byte scalar reduction buffer (`__local float s_val;`) alongside a `16 KiB` or `32 KiB` SLM tile silently pushes `slm_size` to `16,388` or `32,772 B` and cuts throughput nearly in half (`1.81-1.93x`).
- Enabling `-cl-intel-256-GRF-per-thread` globally in build flags silently slows every low-register elementwise/norm kernel by `-23.2%`.

## Related Recipes

- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe](xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe.md)
- [smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering](../cuda-microarch/smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering.md)
- [occupancy-targets-by-kernel-class-same-tile-reg-cap-vs-tile-shrink](../cuda-microarch/occupancy-targets-by-kernel-class-same-tile-reg-cap-vs-tile-shrink.md)
