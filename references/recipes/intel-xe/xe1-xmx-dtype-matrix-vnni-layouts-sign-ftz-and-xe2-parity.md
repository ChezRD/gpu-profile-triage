---
id: xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity
op: gemm.projection
technique: xmx-dpas-dtype-matrix-vnni-packing-sign-semantics-ftz-and-xe1-xe2-parity
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, SIMD8) & Battlemage Xe2 (bmg-g21, SIMD16, IGC 26.44)
regime: compute-bound FP16, BF16, INT8, INT4, INT2, and mixed-width/mixed-sign XMX GEMMs in OpenCL 3.0 and SYCL ESIMD
verdict: WIN
effect: Complete `acm-g10 @ 2400 MHz` silicon XMX ceilings (`0` spill, `2x2` tile) — `FP16/BF16` (`K=16`, `f32`-acc only on Xe1) `109.1-109.4 TFLOPS` (`1.00x`), `{i8,u8}x{i8,u8}` (`K=32`) `218.1-219.1 TOPS` (`2.00x`), `{i4,u4}x{i4,u4}` (`K=64`) `436.2 TOPS` (`4.00x`), `{i2,u2}x{i2,u2}` (`K=64`) `441.1 TOPS` (`4.00x`, `4+4` GRFs, no 1-bit BMMA); proves `INT32` wrap overflow, `FP16` non-FTZ vs `BF16` hardware FTZ subnormals, `rcount` 1/2/4/8 scaling, and exact OpenCL A-operand width law `(a_bits * K) / sg_size`.
model-scope: any quantized or half-precision dense/MoE GEMM, attention projection, or mixed-precision matmul targeting Intel Xe1 and Xe2 GPUs
preconditions: kernel invokes OpenCL `intel_sub_group_*_matrix_mad_k*` / `split_matrix_mad_k*` or ESIMD `xmx::dpas`/`dpasw` with packed VNNI operands
failure-modes: assuming `2x` `FP16`-accumulator speedup on Xe1 (only `f32` acc exists on Xe1 `SIMD8`; `hf`/`bf` acc arrive on Xe2 `SIMD16`), calling `tf32`/`bf8`/`e2m1` on Xe1 or `dpasw`/`split_matrix_mad` on Xe2 (unsupported), passing `int8` instead of `short8`/`char8` to `i4_i8_k32`/`i2_i2_k64`/`i2_i8_k32`, expecting `8x` peak from `i2_i2` (capped at `K=64` = `4x`), or relying on `BF16` subnormals inside XMX (flushed to `0.0`)
---

## Hardware & Mathematical Mechanism

Direct silicon calibration on `Intel Arc A750 (acm-g10, locked 2400 MHz, 448 groups x 128 items = 7,168 SIMD8 subgroups, 2x2 accumulator tiles, 512 iters x 32 dpas, 0 B spill, OpenCL 3.0 NEO / IGC 26.44, 0 dmesg errors)` plus cross-compilation verification against `Battlemage (bmg-g21, Xe2 SIMD16)`:

### 1. Complete Intel Xe1 (`acm-g10 @ 2400 MHz`) XMX Throughput & Register Matrix vs CUDA `sm_89`

| XMX Family (`A x B -> C`) | `K` | OpenCL `A` / `B` / `C` (`Xe1 SIMD8`) | OpenCL `A` (`Xe2 SIMD16`) | Measured `acm-g10 @ 2400 MHz` | Ratio vs `FP16` | CUDA `sm_89` Analog & Key Difference |
|---|---|---|---|---|---|---|
| `f16 x f16 -> f32` (`dpas` / `dpasw`) | `16` | `int8` / `int8` / `float8` | `short8` (`hf` acc added) | **`109.11 / 109.23 TFLOPS`** | `1.00x` | `HMMA.16816.F32`; **NO `2x` `f16`-acc on Xe1!** |
| `bf16 x bf16 -> f32` (`dpas` / `dpasw`) | `16` | `int8` / `int8` / `float8` | `short8` (`bf` acc added) | **`109.13 / 109.44 TFLOPS`** | `1.00x` | `HMMA.16816.BF16`; **hardware FTZ on BF16 subnormals** |
| `{i8,u8} x {i8,u8} -> i32` (`dpas` / `dpasw`) | `32` | `(u)int8` / `(u)int8` / `int8` | `(u)short8` (`dpasw` removed) | **`218.05 - 219.06 TOPS`** | **`2.00x`** | `IMMA.16832.{S,U}8`; all 4 sign combos identical (`<=0.01%`) |
| `{i4,u4} x {i4,u4} -> i32` | `64` | `(u)int8` / `(u)int8` / `int8` | `(u)short8` | **`436.19 TOPS`** | **`4.00x`** | `IMMA.16864.{S,U}4`; `2.00x` INT8, `4.00x` FP16 |
| `{i2,u2} x {i2,u2} -> i32` | `64` | `(u)short8` / `(u)int4` / `int8` | `(u)char8` | **`441.10 - 441.14 TOPS`** | **`4.04x`** | **Same `4x` peak as `i4_i4`** (`K=64`), but **`2x` fewer A+B GRFs** (`4+4`); **NO 1-bit `BMMA`!** |
| Mixed-width (`{i4,i2} x {i8,i4}`) | `32`/`64` | `(u)short8`/`(u)char8` (narrow `A`) | `(u)int8` | See asymmetric transpose card | `2.0x` / `4.0x` | Always place narrower type in `A` (`bits(A) <= bits(B)`) on Xe1 |
| `tf32 x tf32 -> f32` / `bf8,hf8` / `e2m1` | `8`/`32`/`64` | **Unsupported on Xe1 (`SIMD8`)** | `float4`/`short8` (`bmg-g21`) | N/A on `acm-g10` | Xe2+ only | `dpas.8x8 (16\|M0) :tf32` compiles on `bmg-g21`, fails on `acm-g10` |

### 2. Universal OpenCL A-Operand Width Law & VNNI Bit-Exact Layout Proof

Every OpenCL `intel_sub_group_<a_t>_<b_t>_matrix_mad_k<K>(A, B, C)` packs `K` elements of one row of `A` across `sg_size` subgroup lanes (`8` on Xe1, `16` on Xe2), so the scalar element type of `A` is strictly determined by:
$$\text{a\_bits\_per\_lane} = \frac{\text{bits}(a\_t) \times K}{\text{sg\_size}} \in \{32 \Rightarrow \text{(u)int}, \; 16 \Rightarrow \text{(u)short}, \; 8 \Rightarrow \text{(u)char}\}$$
- **Xe1 `SIMD8`:** `256 b/row` (`f16/bf16 k16`, `i8 k32`, `i4 k64`) -> `(u)int8`; `128 b/row` (`i4 k32`, `i2 k64`) -> `(u)short8`; `64 b/row` (`i2 k32`) -> `(u)char8`.
- **Xe2 `SIMD16`:** halves every A scalar type (`int -> short`, `short -> char`), and **removes `split_matrix_mad` (`dpasw`) completely** while adding `hf`/`bf` accumulators (`dpas.8x8 (16|M0) :hf/:bf`) and `tf32`.
- **VNNI packing & bit-exact silicon verification (`k_verify_semantics`, all 8 canary tests exact):**
  - `A[m][k]` (`m = 0..rcount-1`): component `a.s<m>` on lane `l` holds consecutive `k` elements `[l * (K/sg) .. (l+1)*(K/sg) - 1]` LSB-first.
  - `B[k][n]` (`n = 0..7` on lane `l = n`): packed along `k` LSB-first into `int` words (`2x f16/bf16`, `4x i8/u8`, `8x i4/u4`, or `16x i2/u2` per 32-bit word).
  - **OpenCL integer accumulator type:** ALWAYS signed `int8` even for `u8_u8`, `u4_u4`, `u2_u2` (passing `uint8` as 3rd arg fails OpenCL overload resolution; ESIMD allows both `d` and `ud`).
  - **Integer overflow (`T1`):** strictly **2's-complement wrap-around** (`0x7fffffff + 1 = 0x80000000`, never saturating).
  - **Signed/unsigned sub-byte encodings (`T2–T6`):** `i8/u8` `0x80 = -128/+128`; `i4/u4` `0x8 = -8/+8`, `0xF = -1/+15`; `i2/u2` `0b10 = -2/+2`, `0b11 = -1/+3`.
  - **Subnormal FTZ divergence (`T7`):** `FP16` XMX preserves subnormals (`0x0001 * 1.0 = 5.960464e-8`, **non-FTZ**), whereas **`BF16` XMX flushes subnormals to `0.0`** (`0x0001 * 1.0 = 0.0`, **hardware FTZ**)!
  - **Repeat-count (`rcount`) scaling on `i8_i8`:** `rcount=1/2/4` reach `212.15 / 222.94 / 222.76 TOPS` (`2.59 / 4.94 / 9.89 cyc/dpas/EU`) in isolated register loops with `0` dummy ops, but `rcount=8` (`dpas.8x8`/`dpasw.8x8`) maximizes A/B reuse and avoids IGC `26.44` `dpas.8x2` SLM-tiled hang hazards.

## Actionable Rule

1. **Select XMX Precision Tier by Quantization Class (Never Dequantize INT to FP16):** Use `i4_i4`/`u4_u4` (`436 TOPS`, `4x` FP16) for W4A4, `i2_i2` (`441 TOPS`, `4+4` GRFs) for 2-bit weights+activations, narrow-`A` mixed-width `i4_i8`/`i2_i8` for W4A8/W2A8, and `{i8,u8}x{i8,u8}` (`218-219 TOPS`, `2x` FP16) for W8A8/Ozaki-2; do not look for 1-bit `BMMA` or `2x` `FP16`-acc on Xe1.
2. **Compute OpenCL A-Operand Type From `(a_bits * K) / sg_size`:** Use `(u)int*` for `32 b/lane`, `(u)short*` for `16 b/lane` (including `i4_i8_k32` and `i2_i2_k64` on Xe1 `SIMD8`!), and `(u)char*` for `8 b/lane` (`i2_i8_k32` on Xe1, `i4_i8_k32`/`i2_i2_k64` on Xe2).
3. **Account for `BF16` Hardware FTZ and `INT32` Wrap:** Never rely on `BF16` subnormals surviving `dpas.8x8 :bf` (use `FP16` or scale before XMX), and bound per-K-block integer accumulations below `2^31 - 1` to avoid silent wrap-around.
4. **Guard Xe1 vs Xe2 Feature Split Explicitly:** Keep `split_matrix_mad` (`dpasw`) behind Xe1 `SIMD8` guards and `tf32`/`hf`-acc/`bf`-acc/`bf8`/`e2m1` behind Xe2+ `SIMD16` guards.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <disasm> --src-dir <src>` and `gpu_diag.py xe-isa-verify --expect dpas zero_spill no_dummy_dpas_null_src no_asymmetric_wide_a_dpas` to verify exact `dpas` dtype lowering (`dpas_int8`/`dpas_int4`/`dpas_int2`/`dpas_fp16`/`dpas_bf16`/`dpas_tf32`) and valid `(a_bits * K) / sg_size` OpenCL operand widths.
- Run a single-subgroup bit-exact canary kernel checking `(m, k)` and `(k, n)` index recovery, signed/unsigned extremes (`0x80`, `0x8`, `0b10`), and subnormal handling before integrating any new VNNI packing format.
- **Falsifier:** On Xe2 (`bmg-g21`, `SIMD16`), `hf` and `bf` accumulators, `tf32`, and `dpas`-without-`dpasw` are native; re-measure Xe2 `hf`-acc vs `f32`-acc throughput on live Battlemage silicon rather than extrapolating Xe1 `1:1` limits.

## Pitfalls

- Checking only `int*` vs `short*` on Xe1 `SIMD8` without accounting for `(a_bits * K) / sg_size` falsely rejects valid `i4_i8_k32(short8, int8, int8)` and `i2_i2_k64(short8, int4, int8)` calls.
- Passing `uint8` as the accumulator (`3rd` argument) to OpenCL `u8_u8`/`u4_u4`/`u2_u2_matrix_mad` fails compilation; OpenCL requires signed `int8` accumulators for all unsigned integer XMX builtins.
- Expecting `i2_i2_matrix_mad_k64` to double `i4_i4` peak throughput (`8x` FP16): both execute `K=64` per `dpas.8x8` (`436` vs `441 TOPS`); `i2_i2`'s real advantage is `2x` smaller A/B GRF footprint (`4+4` vs `8+8` GRFs) and `2x` less weight bandwidth.

## Related Recipes

- [xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win](xe1-xmx-asymmetric-dpas-phantom-null-src0-bloat-and-transpose-win.md)
- [xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16](xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16.md)
- [xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee](xe1-opencl-dpasw-4x2-grf128-spill-cliff-and-xve-coissue-knee.md)
- [imma-16832-s8-and-s4-consumer-ceilings](../gemm-quant/imma-16832-s8-and-s4-consumer-ceilings.md)
