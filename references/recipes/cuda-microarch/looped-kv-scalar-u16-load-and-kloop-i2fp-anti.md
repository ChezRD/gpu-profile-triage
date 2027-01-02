# `looped-kv-scalar-u16-load-and-kloop-i2fp-anti`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** 4-bit outer-dimension KV GEMV kernels that emit per-element `LDG.E.U16` scalar half loads, runtime integer division (`IMAD.HI.U32`), and inner-loop `I2FP.F32.U32` nibble-to-float dequantization (`12 LDG.U16 + 32 I2FP + 6 IMAD.HI + 9 IMAD.WIDE` on `sm_89`) stall SFU/LSU/INT pipes instead of saturating DRAM bandwidth.

## Mechanism & Math
Custom quantized KV-cache GEMV kernels often unpack 8 packed 4-bit weights per `uint32_t` directly into `float` registers inside the inner `K`-loop (`static_cast<float>(packed & 0x0F)`) while reading FP16 `input`, `scale`, and `zero` arrays element-by-element (`half`), and computing `group_idx = oc_start / group_size` and `kv_head = head / head_ratio` via runtime integer division.

Compiled for `sm_89` (`Ada`), this pattern forces the compiler to emit:
- **Scalar 16-bit loads (`12× LDG.E.U16`)** instead of coalesced `uint32_t`/`uint4` (`LDG.E.128`) vector loads (`4×–8×` higher L1TEX request rate).
- **Inner-loop `32× I2FP.F32.U32` + `64× FFMA`** (`I2FP` competes on the `8.0`-cycle `SFU`/`VQ_MUFU` or half-rate conversion pipe rather than `1.27–2.0`-cycle `IDP.4A` / `IMMA` integer arithmetic).
- **Runtime integer division (`6× IMAD.HI.U32` + `9× IMAD.WIDE`)** at `4.0 cyc/warp` per division instead of compile-time power-of-two shifts or host-precomputed `uint32_t` reciprocal magic multipliers.

## Actionable Rule
1. Never convert sub-5-bit quantized KV codes to `float` (`I2FP`) inside the inner K-loop; quantize the query/score vector to `int8` in prologue/SMEM, accumulate `int32` dot products via `__dp4a` (`IDP.4A`) or `IMMA` with `lop3.b32` + `__vsub4`, and apply `scale` + `zero` (`bsums` integer subtraction) **once** per group/epilogue.
2. Vectorize `half` input/scale/zero loads to 32-bit/128-bit (`half2` / `uint4`, `LDG.E.64` / `LDG.E.128`) with alignment guards.
3. Replace runtime `/ group_size` and `/ head_ratio` in device code with bit-shifts (power-of-2) or precomputed integer fast-div (`mulhi` shift passed as kernel args / `UR` uniform registers).

## Verification & Falsifier
- **SASS Probe (`nvcc 13.4 -O3 -arch=sm_89 -cubin` + `cuobjdump -sass` on 4-bit outer-dimension KV GEMV):** Observed `40 regs`, `0 B` stack, **`12 LDG.E.U16.CONSTANT`**, **`32 I2FP.F32.U32`**, **`6 IMAD.HI.U32`**, **`9 IMAD.WIDE`**, and **`64 FFMA`** per unrolled iteration.
- **Falsifier:** Inspect `cuobjdump -sass` / `nvdisasm` for any custom quantized GEMV/KV kernel; reject if `LDG.E.U16 > 4`, `I2FP` appears inside the K-loop SCC, or `IDP.4A`/`IMMA` is zero on `sm_61+`.

## Pitfalls
- Microbenchmarking such a kernel at small batch/context hides `I2FP` and `LDG.U16` stalls behind dispatch latency; under saturated multi-head long-context KV streaming, `alu_decode + sfu_pipe` caps attainable bandwidth well below the `288 GB/s` DRAM roofline.
