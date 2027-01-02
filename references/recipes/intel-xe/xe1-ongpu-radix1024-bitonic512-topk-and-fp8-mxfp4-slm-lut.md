---
id: xe1-ongpu-radix1024-bitonic512-topk-and-fp8-mxfp4-slm-lut
op: sampling.topk
technique: xe1-ongpu-radix1024-bitonic512-topk-topp-minp-and-fp8-e4m3-mxfp4-slm-lut-vs-dpas-s4
bottleneck: host-sync
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, OpenCL 3.0 / Level Zero NEO / IGC 26.44)
regime: large-vocab non-greedy sampling (`V=245,760, K=64, M=1..8, 0 D2H`) and Xe1 `FP8 (E4M3)` / `MXFP4 (E2M1)` online dequant-to-XMX GEMM (`M=8, N=K=4096`)
verdict: WIN
effect: Two calibrated Xe1 sampling and quant-unpack wins (`2400 MHz`, `0` spills, `0 B` priv, exact parity, `0` dmesg errors): (1) replacing D2H logits copy + CPU `std::nth_element` with on-GPU **`Radix1024 + Bitonic512`** (`64/64 EXACT`, compacts `70/245,760 = 0.03%`, `0` D2H) cuts `V=245K, K=64` sampling **`16.8x` at `M=1` (`2.530 -> 0.151 ms`)** and **`97.2x` at `M=8` (`12.404 -> 0.128 ms`)**, while **`PerWG-512 + Bitonic512`** hits **`0.064 ms` (`39.5x`)** and **`0.074 ms` (`168.7x`)**; (2) on Xe1 (no native FP8/FP4 XMX), **`1 KiB` SLM LUT** beats SWAR bit-shift **`1.54x`** for `FP8 E4M3 -> dpas.f16` (`0.214` vs `0.329 ms`, `78.6` vs `51.0 GB/s`), while **native `INT4 dpas.s4`** (`0.047 ms`, `179.7 GB/s`, `436 TOPS`) beats `MXFP4 E2M1 -> SLM LUT -> dpas.f16` (`0.151 ms`, `55.7 GB/s`) by **`3.23x`**.
model-scope: any large-vocab LLM performing temperature/top-k/top-p/min-p sampling or running FP8/MXFP4 weights on Intel Arc DG2 (Xe1)
preconditions: sampling copies `[M, V]` logits D2H for CPU `nth_element`/`partial_sort`, or an Xe1 kernel unpacks `FP8 E4M3` / `MXFP4 E2M1` weights online before `dpas`
failure-modes: copying `[M, 245K]` FP32 logits D2H and running CPU `std::nth_element` wastes `2.53-12.40 ms/step` (`16.8-97.2x` slower than on-GPU `Radix1024 + Bitonic512`); unpacking `FP8 E4M3` with SWAR bit-shift/branch math loses `1.54x` vs a `1 KiB` SLM LUT (`256 x uint32`); deploying `MXFP4 E2M1` on Xe1 (which lacks hardware `dpas.e2m1`) forfeits `3.23x` vs native `INT4 dpas.s4`
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 / Level Zero NEO / IGC 26.44, 0 spills, 0 B private_size, 0 dmesg errors)`:

### 1. On-GPU Non-Greedy `Top-K(64)` / `Top-P` / `Min-P` + PRNG Sampling (`V = 245,760, K = 64`, `0` D2H)

Copying `[M, 245,760]` FP32 logits (`0.94 MiB` at `M=1`, `7.5 MiB` at `M=8`) over PCIe to run CPU `std::nth_element` injects a host sync barrier plus multi-millisecond CPU sort. Mapping IEEE-754 FP32 logits to order-preserving unsigned keys (`k = bits ^ (-(bits >> 31) | 0x80000000u)`) lets a 10-bit top-bucket histogram (`Radix1024`, `4 KiB` SLM) locate the exact `K=64` threshold bucket and compact only `~70/245,760` (`0.03%`) candidates for a single `Bitonic512` sort + `Top-P` / `Min-P` + Philox/Xorshift PRNG draw — returning a single `4 B` token ID per sequence:

| Sampling Pipeline (`V=245,760, K=64`) | `M = 1` Latency | `M = 1` Speedup | `M = 8` Latency | `M = 8` Speedup | Parity & D2H |
|---|---:|---:|---:|---:|---|
| D2H Logits + CPU `std::nth_element` (**ANTI**) | `2.530 ms` | `1.0x` | `12.404 ms` | `1.0x` | `0.94-7.5 MiB` D2H |
| **`Radix1024 + Bitonic512` (On-GPU, `0` D2H)** | **`0.151 ms`** | **`16.8x` WIN** | **`0.128 ms`** | **`97.2x` WIN** | **`64/64 EXACT`, `0 B` logits D2H** |
| **`PerWG-512 + Bitonic512` (On-GPU, `0` D2H)** | **`0.064 ms`** | **`39.5x` WIN** | **`0.074 ms`** | **`168.7x` WIN** | **Fast approx/exact top-K, `0 B` D2H** |

### 2. Xe1 Online `FP8 (E4M3)` & `MXFP4 (E2M1)` Unpack -> XMX (`M=8, N=K=4096`, `parity_diff = 0.00e+00`)

Unlike Xe2/Xe3 or `sm_89+`, Alchemist DG2 (Xe1) has no native `dpas.bf8`/`dpas.hf8` or `dpas.e2m1` systolic instruction. Unpacking `FP8 E4M3` or `MXFP4 E2M1` into `dpas.f16` on Xe1 reveals two clear rules:

| Format & Unpack Path (`M=8, N=K=4096`) | Weight Size | Latency | Effective BW / Rate | Parity | Speedup |
|---|---:|---:|---:|---|---:|
| `FP8 E4M3` SWAR bit-shift -> `dpas.f16` (**ANTI**) | `16 MiB` | `0.329 ms` | `51.0 GB/s` | `0.00e+00` | `1.00x` |
| **`FP8 E4M3` `1 KiB` SLM LUT (`256 x u32`) -> `dpas.f16`** | **`16 MiB`** | **`0.214 ms`** | **`78.6 GB/s`** | **`0.00e+00`** | **`1.54x` WIN** |
| `MXFP4 E2M1` SLM LUT -> `dpas.f16` | `8 MiB` | `0.151 ms` | `55.7 GB/s` | `0.00e+00` | `1.00x` |
| **Native `INT4 dpas.s4` (`8 MiB` W4, `dpas.8x8.s4`)** | **`8 MiB`** | **`0.047 ms`** | **`179.7 GB/s` (`436 TOPS`)** | **Exact** | **`3.23x` vs MXFP4!** |

- `FP8 E4M3` fits completely in a `256`-entry `1 KiB` `__local uint lut[256]` (holding pre-shifted `half` pairs or `u16` in `u32` lanes to stay `0` `SLM.d16`), avoiding exponent/subnormal branch/shift ALU chains (`1.54x` faster than SWAR).
- `MXFP4 E2M1` unpack-to-`dpas.f16` loses `3.23x` to native `INT4 dpas.s4` (`436 TOPS` peak XMX) because Xe1 executes `dpas.s4` at `4x` the systolic rate of `dpas.f16` with zero unpack ALU overhead.

## Actionable Rule

1. Keep non-greedy `Top-K`/`Top-P`/`Min-P` + PRNG sampling 100% on-GPU via `Radix1024 + Bitonic512` (exact `64/64`, `16.8-97.2x` faster) or `PerWG-512 + Bitonic512` (`39.5-168.7x` faster); never D2H `[M, V]` logits for CPU `nth_element`/`partial_sort` (`AUDIT_XE_TOPK_D2H_CPU_SORT`).
2. When serving `FP8 E4M3` checkpoints on Xe1, unpack via a `1 KiB` 32-bit SLM LUT (`1.54x` over SWAR) into `dpas.f16`; for 4-bit weights on Xe1, prefer native `INT4` (`dpas.s4`, `3.23x` faster) over `MXFP4 E2M1` unless an external checkpoint forces `E2M1`.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src> --dump-dir <bin>`: flags `AUDIT_XE_TOPK_D2H_CPU_SORT` and `AUDIT_XE_LMHEAD_LOGITS_D2H`, and verifies `0` spills and `0` `SLM.d16` on the SLM LUT kernel.
- **Falsifier:** On Xe2/Xe3 (`bmg-g21`, `lnl-m`, `ptl-h`) or future hardware with native FP8/FP4 `dpas` support, switch directly to hardware `dpas.hf8`/`dpas.e2m1` instead of SLM LUT unpack.

## Pitfalls

- Using a 16-bit `__local ushort lut[256]` for the `FP8 E4M3` LUT emits `load.slm.d16` (`AUDIT_XE_SLM_NARROW_D16`); store `uint` entries (`1 KiB` total) and mask/pack into `uint` pairs for `dpas.f16`.
- Applying naive radix sort directly on raw `as_uint(float)` bits mis-orders negative logits; always flip `bits ^ (-(bits >> 31) | 0x80000000u)` before bucketing.

## Related Recipes

- [xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop](xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop.md)
- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
