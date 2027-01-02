---
id: xe1-dpasw-i16-scale-mach-cliff-ozaki-fma-mod-and-u64-atomic
op: gemm.quant
technique: xe1-fp32-dpasw-scale-epilogue-ozaki-fma-modulo-native-u64-atomic-and-prefetch
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX/XVE, OpenCL 3.0 NEO / IGC 26.44)
regime: per-group quantized XMX GEMM epilogues (`kScaleK=32`), Ozaki-II CRT modular reduction, 64-bit VHead exact-argmax atomics, `dpas.f16` subnormals, and streaming `prefetch()`
verdict: WIN
effect: In `kScaleK=32` `dpasw.s8` loops on Xe1, native `convert_float8(c) * sc` hits **`254.6 TOPS`** (`1` `mach`), whereas porting CUDA's `int16` group-scale integer fold crashes **`10.64x`** (`23.9 TOPS`, `65` `mach`, `137` scratch sends) and even `mad24()` crashes **`5.35x`** (`47.6 TOPS`, `65` `mach`, `1,536 B` spill), while `0x4B400000` magic-bias adds `-2.6%` (`248.1 TOPS`); conversely, Ozaki-II FMA magic-modulo (`12582912.0f`) beats `int %` **`1.316x`** (`1` vs `17` `mach`), 64-bit `atom_max(ulong*)` lowers to native `atomic_umax.ugm.d64` (**`1.42x` faster** than `u32`), `dpas.f16` subnormals have **`1.000x` zero penalty**, and `prefetch()` boosts `48 MiB` streaming reads **`+29.2%`** (`261` vs `202 GB/s`).
model-scope: any group-quantized XMX GEMM (`Q4_0`/`W4A8`/`W8A8`), Ozaki-II FP32/FP64 XMX emulator, VHead exact-argmax `lm_head`, or streaming weight reader on Intel Xe1
preconditions: kernel folds per-group `kScaleK=32` scales inside a `dpas`/`dpasw` loop, computes CRT `x mod m_i`, performs 64-bit `(score, idx)` `atom_max`, or streams large weight tensors from GDDR6
failure-modes: folding `int16` scales in integer arithmetic (`acc * (int)short_sc` or `mad24`) inside a `dpas`/`dpasw` loop causes `65+` emulated 32x32 `mach` ops and `1,536 B` scratch spills (`5.35-10.64x` slowdown); using `%` for Ozaki-II moduli emits `17x mach` (`-24%`); assuming 64-bit `atom_max` emulates CAS like `atomic_fadd` in SLM
---

## Hardware & Mathematical Mechanism

Direct silicon probes on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` calibrate five CUDA-to-Xe1 quantized GEMM, Ozaki, and atomic transfers:

| Mechanism Tested (`acm-g10 @ 2400 MHz`) | `ocloc disasm` Lowering | Measured Silicon Result | Delta vs Baseline |
|---|---|---|---|
| **`dpasw.s8` `4x2` `kScaleK=32`:** `convert_float8(c) * sc` | `334` insts, `1` `mach`, `18` scr | **`0.472 ms` (`254.6 TOPS`)** | **Baseline WIN** |
| `dpasw.s8` `0x4B400000` magic-bias (`as_float8 - 12582912.0f`) | `403` insts, `1` `mach`, `18` scr | `0.485 ms` (`248.1 TOPS`) | `-2.6%` (extra sub hurts) |
| **`dpasw.s8` `mad24(c, (int)short_sc, s)` (ANTI!)** | `401` insts, **`65` `mach`**, **`1,536 B` spill (`114` scr)** | **`2.525 ms` (`47.6 TOPS`)** | **`5.35x` SLOWER!** |
| **`dpasw.s8` `c * (int)short_sc` integer fold (ANTI!)** | `431` insts, **`65` `mach`**, **`137` scr** | **`5.024 ms` (`23.9 TOPS`)** | **`10.64x` SLOWER!** |
| **Ozaki-II `x mod {255,253,251,247}`:** FMA `12582912.0f` vs `%` | **`1` `mach`** (`75` insts) vs **`17` `mach`** (`82` insts) | **`0.181 ms`** vs `0.238 ms` | **`1.316x` FASTER** |
| **64-bit `atom_max(ulong*)`** vs `32-bit` `atomic_max(uint*)` | Native **`atomic_umax.ugm.d64.a64`** (`0` CAS!) | **`0.452 ms`** vs `0.643 ms` (`1M -> 64` slots) | **`1.42x` FASTER** |
| **`dpas.f16` subnormals (`0x0001`)** vs normal (`1.0h`) | Non-FTZ `dpas.8x8 :hf` | `0.605 ms` vs `0.605 ms` | **`1.000x` (0 penalty)** |
| **OpenCL `prefetch(&W[k + 2*str], 1)`** on `48 MiB` stream | `+2` UGM prefetch ops (`86` vs `54` insts) | **`0.184 ms` (`261 GB/s`)** vs `0.237 ms` (`202 GB/s`) | **`+29.2%` FASTER** |
| **2D `64 MiB` `uint4` coarsening:** `X` vs `Y` (`128 MiB` RW) | Coalesced `uint4` UGM | `0.320 ms` (`399.5`) vs `0.322 ms` (`397.7 GB/s`) | `0.996x` (parity) |

1. **Why CUDA's `int16` Group-Scale Folding Catastrophically Fails on Xe1 (`5.35-10.64x`):** Unlike NVIDIA's single-cycle `IMAD`, Xe1 XVE emulates 32x32 integer multiplication via `mach` (`acc0` accumulator, `4.88 TOPS`). Inside a `4x2` `dpasw.s8` tile, IGC `26.44` widens both `int8 * (int)short` AND `mad24(int8, (int8)sc, s)` into `65` `mach` ops, thrashing `acc0` and spilling `1,536 B` to scratch (`23.9–47.6 TOPS`). Conversely, Xe1's `mov :f :d` (`convert_float8`) + FP32 `fma` runs natively on the fast FP32 pipe (`254.6 TOPS`), outperforming even CUDA's `0x4B400000` magic-bias (`248.1 TOPS`) because the extra `- 12582912.0f` consumes XVE issue slots.
2. **Native 64-Bit Global `atom_max` & Ozaki-II FMA Modulo:** Global `atom_max` on `ulong` lowers directly to hardware `atomic_umax.ugm.d64.a64` (`0` CAS loops, `1.42x` faster than `d32` under 64-slot contention), directly enabling single-instruction 64-bit `(logit_bits, token_id)` VHead Seed-Best argmax tracking. For Ozaki-II CRT moduli (`m_i <= 256`), replacing `%` (`17` `mach`) with `fma(fx, inv_m, 12582912.0f) - 12582912.0f` eliminates `16/17` `mach` ops (`1.316x`).

## Actionable Rule

1. **Keep Per-Group `kScaleK=32` `dpas`/`dpasw` Scale Accumulation in FP32 (`convert_float8(c) * sc`):** Never fold integer scales via `c * (int)short_sc` or `mad24()` inside Xe1 XMX loops (`5.35–10.64x` slowdown, `AUDIT_XE_DPAS_INT_SCALE_MACH`), and skip `0x4B400000` accumulator seeding (`-2.6%`).
2. **Use FMA Magic-Bias Modulo (`12582912.0f`) for Ozaki-II CRT Reductions and Native 64-Bit `atom_max(ulong*)` for VHead Argmax:** Avoids `mach` division emulation (`1.316x`) and uses native hardware `atomic_umax.ugm.d64.a64` (`0` CAS).
3. **Add `prefetch(&W[k + 2*stride], 1)` on Large Uncached Streaming Loops (`+29.2%`), and Trust `dpas.f16` With Subnormals (`1.000x`):** Do not waste XVE instructions on `PSHIFT` purely to avoid `dpas.f16` subnormal slowdowns (there is none; only `PSHIFT` when underflowing below `2^-24` or using FTZ `dpas.bf16`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <disasm>` and assert `0` `AUDIT_XE_DPAS_INT_SCALE_MACH` (`dpas >= 4` with `int32_mul_emul_ops >= 8`) and verify `atomic_umax.ugm.d64` (zero `atomic_icas`) in `ocloc disasm`.
- **Falsifier:** On Xe2 (`bmg-g21`) or future IGC releases that lower `mad24` to native 16x32 `mad` without `mach`, re-benchmark `k_dpasw_ep_mad24` vs `k_dpasw_ep_i2f`; also verify `prefetch()` does not increase register spills inside already-128-GRF-full XMX loops.

## Pitfalls

- Assuming OpenCL `mad24(int, int, int)` avoids 32-bit `mach` emulation on Xe1 IGC `26.44`: it still emits `65` `mach` ops and `1,536 B` spills inside a `4x2` `dpasw` loop (`47.6` vs `254.6 TOPS`).
- Copying CUDA's `0x4B400000` magic-bias `IMMA` epilogue onto Xe1 without checking `ocloc disasm`: Xe1 pays extra `add -12582912.0f` instructions (`403` vs `334` insts) while `convert_float8` is already faster.

## Related Recipes

- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
- [per-channel-int16-imad-group-scale-fold-and-overflow-bounds](../gemm-quant/per-channel-int16-imad-group-scale-fold-and-overflow-bounds.md)
- [ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction](../gemm-quant/ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction.md)
- [vhead-bitplane-cauchy-schwarz-seed-best-exact-argmax](../speculative-decode/vhead-bitplane-cauchy-schwarz-seed-best-exact-argmax.md)
