---
id: xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win
op: gemm.int8
technique: xe1-igc-phantom-null-src0-dpas-macro-bloat-and-asymmetric-transpose
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, SIMD8, OpenCL 3.0 NEO / IGC 26.44)
regime: asymmetric mixed-width XMX GEMMs (`W4A8`, `W2A8`, `W2A4`) and narrow `1x4` accumulator loops on Intel Xe1
verdict: ANTI
effect: On Xe1 (`acm-g10`, IGC 26.44), placing the wider operand in `A` (`bits(A) > bits(B)` such as `i8_i4`, `u8_i4`, `i8_i2`, `i4_i2`) or reusing a single `(A,B)` pair across 4 accumulators (`1x4`) triggers phantom `dpas.8x8 rX null rX rX {Atomic}` insertions (`8/40 = 20%` wasted XMX ops), cutting throughput `-17.1%` to `-21.2%` (`180.9` vs `208.2-219.9 TOPS`; `361.8` vs `416.3 TOPS`); transposing to put the narrower operand in `A` (`i4_i8`, `i2_i8`, `i2_i4`) eliminates both the phantom bloat and `4x2` `128-GRF` spills (`174.8 -> 219.9 TOPS`, `+25.8%`).
model-scope: any mixed-width quantized LLM GEMM (`W4A8`, `W2A8`, `W2A4`) or narrow-tile XMX kernel targeting Intel Xe1 (DG2)
preconditions: Xe1 `SIMD8` kernel emits `dpas.8x8` with `bits(A) > bits(B)` (`:s4/:u4/:s2/:u2` in `src1` paired with wider `:b/:ub/:s4` in `src2`) or `1x4` single-A/B accumulator chains
failure-modes: silent `20%` XMX throughput loss (`8` phantom `dpas.8x8 rX null rX rX` instructions per `32` real ops) with zero compiler warnings, plus `128-GRF` register spills on `4x2` `i8_i4` tiles (`16` scratch sends via `RetryManager`) that vanish completely in transposed `4x2` `i4_i8` (`0` spills)
---

## Hardware & Mathematical Mechanism

Microbenchmarks clocked at `2400 MHz` on an Arc A750 (`7,168` subgroup waves executing `16,384` matrix-multiply-accumulate ops per lane, IGC `26.44`, zero kernel faults) uncover an undocumented Xe1 IGC macro-workaround penalty that mirrors CUDA's wasted-MMA hazards:

```asm
// Phantom dummy instruction inserted by IGC 26.44 before every 4-op {Atomic} block
// whenever bits(A) > bits(B) (e.g. i8_i4) or 1x4 single-(A,B) chains on Xe1:
dpas.8x8 (8|M0) r49:d  null:d  r49:s4  r49.0:b {Atomic}  // <-- PHANTOM: dst==src1==src2==r49 & src0==null!
dpas.8x8 (8|M0) r49:d  r49:d   r20:s4  r57.0:b {Atomic}  // real op 1
dpas.8x8 (8|M0) r41:d  r41:d   r20:s4  r57.0:b {Atomic}  // real op 2
dpas.8x8 (8|M0) r33:d  r33:d   r20:s4  r57.0:b {$5}      // real op 3
dpas.8x8 (8|M0) r25:d  r25:d   r20:s4  r57.0:b {$6}      // real op 4
```

| Pattern (`acm-g10 @ 2400 MHz`, `32` real ops/iter) | Total `dpas` | Phantom `rX null rX rX` | Scratch Sends | Time | Achieved TOPS | Delta |
|---|---|---|---|---|---|---|
| **ANTI:** `2x2` `i8_i4` (`A=int8`, `B=int4`, `K=32`) | `40` | **`8`** (`20%` waste) | `0` | `2.660 ms` | `180.86 TOPS` | baseline |
| **WIN:** `2x2` `i4_i8` (`A=short8`, `B=int8`, `K=32`) | **`33`** | **`1`** | `0` | **`2.311 ms`** | **`208.15 TOPS`** | **`+15.1%`** |
| **ANTI:** `4x2` `i8_i4` (`128-GRF`, `A=4x8`, `B=2x4`) | `41` | **`9`** | **`16` (SPILL!)** | `2.752 ms` | `174.81 TOPS` | baseline |
| **WIN:** `4x2` `i4_i8` (`128-GRF`, `A=4x4`, `B=2x8`) | **`33`** | **`1`** | **`0` (0 B!)** | **`2.188 ms`** | **`219.87 TOPS`** | **`+25.8%`** |
| **ANTI:** `2x2` `i8_i2` (`A=int8`, `B=int2`, `K=32`) | `40` | **`8`** | `0` | `2.662 ms` | `180.73 TOPS` | baseline |
| **WIN:** `2x2` `i2_i8` (`A=char8`, `B=int8`, `K=32`) | **`33`** | **`1`** | `0` | **`2.213 ms`** | **`217.33 TOPS`** | **`+20.3%`** |
| **ANTI:** `2x2` `i4_i2` (`A=int8`, `B=int4`, `K=64`) | `40` | **`8`** | `0` | `2.659 ms` | `361.77 TOPS` | baseline |
| **WIN:** `2x2` `i2_i4` (`A=short8`, `B=int8`, `K=64`) | **`33`** | **`1`** | `0` | **`2.311 ms`** | **`416.29 TOPS`** | **`+15.1%`** |
| **ANTI:** `1x4` `i8_i8` (single `a0,b0` x 4 accs) | `40` | **`8`** | `0` | `2.800 ms` | `171.82 TOPS` | baseline |
| **WIN:** `2x2` `i8_i8` (`a0,a1` x `b0,b1`) | **`33`** | **`1`** | `0` | **`2.206 ms`** | **`218.08 TOPS`** | **`+26.9%`** |
| Control: Xe2 `bmg-g21` `2x2` `i8_i4` (`SIMD16`) | `32` | **`0`** | `0` | N/A (AOT) | Xe1 errata gone | fixed on Xe2 |

1. **Exact Cause of the `-17.1%` to `-26.9%` Tax:** On Xe1 (DG2), IGC `26.44` inserts a self-referencing dummy `dpas.8x8 rX null rX rX {Atomic}` header before `{Atomic}` macro blocks when `src1` (matrix `B`) has smaller register width than `src2` (matrix `A`), or when `4` consecutive accumulators share identical `(A, B)` operands. Unlike a legitimate zero-initialized `dpas` (`dst != src1 != src2`), this dummy instruction executes an entire `8`-cycle systolic pass whose destination is immediately overwritten on the next instruction (`20%` dead XMX cycles!).
2. **Double Win From Transposing `C^T = B^T x A^T` (`W4A8` -> `i4_i8`):** Because `4x2` tiles hold `4` `A`-tiles and only `2` `B`-tiles, placing the narrower `4`-bit weights in `A` (`short8` = `4` GRFs x `4` = `16` GRFs) and `8`-bit activations in `B` (`int8` = `8` GRFs x `2` = `16` GRFs) saves `8` GRFs over `i8_i4` (`4x8 + 2x4 = 40` GRFs -> `RetryManager` spill!). Thus `4x2` `i4_i8` fits cleanly in `128-GRF` with **`0 B` spill** AND eliminates `8` phantom `dpas` ops, jumping from `174.81` to **`219.87 TOPS` (`+25.8%`)** without needing `dpasw` (which OpenCL does not expose for `i4`/`i2`!).

## Actionable Rule

1. **Always Place the Narrower Quantized Operand in `A` (`src2`) on Xe1 (`bits(A) <= bits(B)`):** Compute `C^T = W^T x X^T` using `i4_i8`/`u4_i8` (`short8` A), `i2_i8`/`u2_i8` (`char8` A), and `i2_i4`/`u2_i4` (`short8` A) instead of `i8_i4`, `i8_i2`, or `i4_i2` (`+15.1%` to `+25.8%` faster and `0 B` spill on `4x2` `128-GRF` tiles).
2. **Use `2x2` or `4x2` Multi-A/B Accumulator Tiles Instead of `1x4` Single-Operand Chains:** Distinct `(a0, a1) x (b0, b1)` operands prevent IGC `26.44` from emitting per-block phantom `dpas.8x8 rX null rX rX` headers (`218.1` vs `171.8 TOPS`, `+26.9%`).
3. **Gate Disassembled Binaries Against Phantom `dpas` Bloat:** Run `gpu_diag.py xe-isa-verify --expect no_dummy_dpas_null_src no_asymmetric_wide_a_dpas` on every Xe1 XMX kernel.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <disasm>` and assert `summary.dummy_dpas_bloat == 0` (`AUDIT_XE_DUMMY_DPAS_BLOAT`, threshold `>= 2` self-referencing `rX null rX rX` ops) and `summary.asymmetric_wide_a_dpas == 0` (`AUDIT_XE_ASYMMETRIC_WIDE_A_DPAS` on `SIMD8`).
- Inspect `ocloc disasm` for `dpas.8x8 ... rN:d null:d rN:* rN.0:*`: a single prologue dummy (`<= 1`) costs `<0.5%`, while `>= 2` inside an unrolled K-loop proves `-17%` to `-21%` XMX waste.
- **Falsifier:** On Xe2 (`bmg-g21`, `SIMD16`), `ocloc disasm` confirms `0` phantom `rX null rX rX` instructions even for `i8_i4`; `AUDIT_XE_ASYMMETRIC_WIDE_A_DPAS` is scoped strictly to Xe1 (`SIMD8`), and a legitimate zero-accumulator first-K-step `dpas` (`dst != src1`) never triggers `AUDIT_XE_DUMMY_DPAS_BLOAT`.

## Pitfalls

- Checking only `.ze_info` `has_dpas: true` and `spill_size: 0` misses the `20%` phantom `dpas.8x8 rX null rX rX` throughput loss completely.
- Assuming `i8_i4` (`W4A8` with weights in `B`) is equivalent to `i4_i8` (`W4A8` with weights in `A`) on Xe1: `i8_i4` both triggers `20%` phantom dummy bloat and spills on `4x2` `128-GRF` tiles (`174.8` vs `219.9 TOPS`).
- Forgetting to transpose the output epilogue store (`C[n][m]`) when flipping `W4A8` from `X x W` (`i8_i4`) to `W^T x X^T` (`i4_i8`).

## Related Recipes

- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
- [xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee](xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee.md)
- [xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16](xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16.md)
- [imma-16832-s8-and-s4-consumer-ceilings](../gemm-quant/imma-16832-s8-and-s4-consumer-ceilings.md)
