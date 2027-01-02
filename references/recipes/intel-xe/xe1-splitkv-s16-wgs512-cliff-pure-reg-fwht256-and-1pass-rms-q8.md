---
id: xe1-splitkv-s16-wgs512-cliff-pure-reg-fwht256-and-1pass-rms-q8
op: attention.decode
technique: xe1-splitkv-wgs128-28xc-sizing-pure-reg-simd16-fwht256-and-fused-rms-fwht-q8
bottleneck: occupancy
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 16 MiB L3, OpenCL 3.0 NEO / IGC 26.44)
regime: long-context Split-KV decode/verify attention (`64 MiB` KV, `L=4`), QuaRot/SpinQuant `FWHT256`, fused `RMSNorm+FWHT+INT8` quant, and `INT8` softmax accuracy on Intel Xe1
verdict: WIN
effect: On `64 MiB` KV (`H_kv=4, G=8, D=128, L=4`), scaling `Split-KV` to `S=16` (`WGS=128`) speeds up decode **`9.10x`** (`14.37 -> 1.58 ms`), whereas co-locating `G*L=32` subgroups into one `WGS=512` WG (Metal idiom) hits DG2's `1 WG/XC` wave-quantization cliff at `S=8..16` and regresses **`1.58-1.98x`** (`3.12` vs `1.58 ms`); pure-register `SIMD16` `FWHT256` (`0 B` SLM, `0` barriers, `0` spills) beats SLM butterfly **`1.972x`** (`0.163` vs `0.321 ms`, saturating **`413 GB/s`** GDDR6, `max_diff=9.54e-7`), fusing `RMSNorm + FWHT256 + magic-bias Q8` in 1 pass gives **`2.606x`** (`0.214` vs `0.556 ms`), and fixed-127 `INT8` softmax loses `98.4-100.0%` mass at `4K-64K` vs `0.01-0.11%` for per-block dynamic `u8`.
model-scope: any long-context GQA decode/verify attention kernel or rotated-quantization (`QuaRot`/`SpinQuant`/`TurboQuant`) runtime targeting Intel Xe1
preconditions: kernel runs Split-KV decode/verify on DG2's `28` XCs, applies `D=256` FWHT + RMSNorm + INT8 quantization, or quantizes softmax `P` for `dpas.u8.s8`
failure-modes: packing `G*L=32` subgroups (`WGS=512`) into one WG on DG2 drops residency to `1 WG/XC` and regresses `Split-KV` `1.98x` at `S=16`; running `Split-KV` at `S=1` wastes `9.10x` on `H_kv=4`; using SLM butterfly for `FWHT256` or 3 separate passes for `RMSNorm+FWHT+Q8` leaves `1.97-2.61x` on the table; fixed `round(p*127)` `INT8` softmax collapses `100%` of diffuse long-context mass at `16K-64K`
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, 28 Xe-cores, 16 MiB L3, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` calibrate long-context Split-KV wave packing, register-resident FWHT, and INT8 softmax scaling:

### 1. Multi-Row Verify `Split-KV` Sweep (`H_kv=4, G=8, D=128, KV=16K = 64 MiB > 16 MiB L3, L=4`, `0` Spill)

| Split Factor `S` | `sep_row` (`WGS=128`, `4 WGs/XC`) | `coloc_1wg` (`WGS=512`, `1 WG/XC`) | `coloc / sep` Ratio | Wave Occupancy Physics (`28` XCs) |
|---:|---:|---:|---:|---|
| `S = 1` | `14.365 ms` (`4.7 GB/s`) | `14.235 ms` (`4.7 GB/s`) | `1.009x` | Severe XC starvation (`4`–`16` WGs < `28` XC) |
| `S = 4` | `3.639 ms` (`18.4 GB/s`) | `3.349 ms` (`20.0 GB/s`) | `1.087x` | `coloc` fits `16` WGs in 1 wave |
| `S = 8` | **`2.002 ms` (`33.5 GB/s`)** | `3.163 ms` (`21.2 GB/s`) | **`0.633x` (ANTI)** | `coloc` `32` WGs spills into `2` full waves on `28` XC! |
| **`S = 16`** | **`1.579 ms` (`42.5 GB/s`, `9.10x`!)** | `3.124 ms` (`21.5 GB/s`) | **`0.505x` (`1.98x` slower!)** | `sep` `256` WGs packs smoothly; `coloc` stalls at `1 WG/XC` |
| `S = 32` | `2.530 ms` (`26.5 GB/s`) | `2.278 ms` (`29.5 GB/s`) | `1.111x` | Oversplitting regresses vs `S=16` `sep_row` |

### 2. Pure-Register `SIMD16` `FWHT256` & Fused 1-Pass `RMSNorm + FWHT256 + Magic-Bias Q8` (`32K` Rows, `64 MiB` RW, `0` Spill)

| Rotation / Epilogue Pipeline (`128-GRF`, `0` Spill) | `SLM` / Barriers | Time | Effective BW | Speedup | Accuracy |
|---|---|---:|---:|---:|---|
| `k_fwht256_slm` (`256t` SLM butterfly) | `1 KiB` SLM, `16` barriers | `0.321 ms` | `209 GB/s` | `1.00x` | baseline |
| **`k_fwht256_reg` (`SIMD16`, `16` regs/lane, `shuffle_xor`)** | **`0 B` SLM, `0` barriers** | **`0.163 ms`** | **`413 GB/s` (GDDR6 peak!)** | **`1.972x` WIN** | `max_diff = 9.54e-7` |
| Unfused 3-pass (`RMSNorm` + `FWHT256` + `Q8`) | 3 DRAM round-trips | `0.556 ms` | — | `1.00x` | baseline |
| **`k_fused_rms_fwht_q8` (1-Pass Pure-Reg)** | **`0 B` SLM, 1 DRAM pass** | **`0.214 ms`** | — | **`2.606x` WIN** | exact magic-bias |

### 3. Fixed-127 vs Per-Block Dynamic `u8` Softmax (`ctx = 4K..64K`, Diffuse + Peak `4.0`)

- Fixed `round(p * 127)` loses **`98.4%`** probability mass at `4K` and **`100.0%` (`0.0000`)** at `16K` and `64K`.
- Per-block (`B=64`) dynamic `u8` scaling (`max_b / 255.0`) preserves probability mass within **`0.01–0.11%`** across `4K..64K`.

1. **Why Metal's `WGS=512` Multi-Row Co-Location Inverts on DG2 at `S=8..16`:** Each DG2 Xe-core runs up to `512` threads in `128-GRF`. Packing `G*L=32` subgroups (`512` threads) into one WG drops occupancy to `1 WG/XC` (`28` WGs/wave), so `S=8` (`32` WGs) and `S=16` (`64` WGs) suffer massive partial-wave stalls (`3.124` vs `1.579 ms`, `1.98x` slower). Keeping `WGS=128` (`4 WGs/XC`) lets `S=16` (`256` WGs) achieve `9.10x` over `S=1`.
2. **Why Pure-Register `SIMD16` `FWHT256` Hits `413 GB/s` (100% GDDR6 Ceiling):** Holding `16` floats per lane across `16` SIMD lanes (`256` elements/SG) requires only `16` GRFs (`0` spills in `128-GRF`), executes 4 stages in-register + 4 `sub_group_shuffle_xor` stages with `0 B` SLM and `0` WG barriers (`1.972x` faster than SLM butterfly), and fuses `RMSNorm + FWHT256 + magic-bias Q8` in a single GDDR6 pass (`2.606x`).

## Actionable Rule

1. **Size DG2 `Split-KV` With `WGS <= 128..256` and `S` Targeting `~112–256` Total WGs (`S=16` for `H_kv=4`, `9.10x` vs `S=1`):** Never pack `G*L` verify rows into a single `WGS=512` WG when `H_kv * S` exceeds `28` WGs (`1.98x` regression).
2. **Use Pure-Register `SIMD16` `FWHT256` (`16` regs/lane + `shuffle_xor`, `0 B` SLM) and Fuse `RMSNorm + FWHT256 + Magic-Bias Q8` Into 1 Pass:** Saturates `413 GB/s` GDDR6 (`1.97x` vs SLM) and delivers `2.61x` end-to-end speedup over 3 unfused passes.
3. **Never Use Fixed `round(p * 127)` `INT8` Softmax for `dpas.u8.s8` Attention:** Always apply per-block dynamic `u8` scaling (`<= 0.11%` mass error vs `98.4–100%` mass collapse).

## Verification & Falsifier

- Sweep `S in {1, 2, 4, 8, 16, 32}` on target `(H_kv, L, KV_len)` and assert `0 B` spill in `.ze_info` for `k_fwht256_reg` / `k_fused_rms_fwht_q8` (`max_diff <= 1e-6` vs SLM FWHT).
- **Falsifier:** For very small `S <= 4` (`H_kv * S <= 16` WGs) or `M >= 4` with `WGS <= 256` (e.g. `G=4, L=4 -> 256t`), co-located multi-row WGs avoid the `1 WG/XC` cliff and yield `+8.7%` L1/L3 sharing.

## Pitfalls

- Porting Metal's `512`-thread multi-row Split-KV threadgroup directly onto DG2 (`28` XCs) at `S=8..16` causes a `1.58–1.98x` wave-quantization slowdown.
- Leaving `RMSNorm`, `FWHT256`, and `INT8` quantization as 3 separate kernels wastes `2.61x` GDDR6 bandwidth on A750.

## Related Recipes

- [xe1-28xc-wave-quantization-l3-group-m-and-halfsplit-butterfly](xe1-28xc-wave-quantization-l3-group-m-and-halfsplit-butterfly.md)
- [xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv](xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv.md)
- [multirow-split-k-decode-attention-rows-share-one-threadgroup](../metal/multirow-split-k-decode-attention-rows-share-one-threadgroup.md)
- [pure-reg-rhad256-rowstats-regcache-and-paired16-shfl](../epilogue-norm-math/pure-reg-rhad256-rowstats-regcache-and-paired16-shfl.md)
- [int8-softmax-fixed-p127-underflow-collapse](../attention-kv/int8-softmax-fixed-p127-underflow-collapse.md)
