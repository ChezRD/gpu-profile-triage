---
id: imma-16832-s8-and-s4-consumer-ceilings
op: gemm.projection
technique: native-int8-int4-imma-tensor-core-dispatch
bottleneck: compute-bound
hardware: NVIDIA sm_89 (Ada)
regime: compute-bound quantized GEMM (large-M prefill or batched decode) using INT8/INT4 weights or Ozaki FP32-emulated mantissa slicing
verdict: WIN
effect: Direct IMMA.16832.S8 and IMMA.16864.S4.S4 execution eliminates >50% Tensor Core throughput loss from FP16 dequant+HMMA, achieving Ada physical TC ceilings of >=80% (kScaleK=0), >=60% (kScaleK=128), >=40-45% (kScaleK=32), and >=75% for 1-copy 3xIMMA Ozaki-2
model-scope: any
preconditions: quantized INT8/INT4 weights packed in MMA fragment-compatible layouts; register budget fits accumulator and operand fragments with 0 B local spills
failure-modes: dequantizing integer weights to FP16 for HMMA or falling back to SIMT FFMA; fine-grained scale overhead (kScaleK=32) saturating FP32/SFU pipes; register spills to local memory collapsing pipeline issue rate
---

## Hardware & Mathematical Mechanism

On Ada (`sm_89`), integer Tensor Cores deliver `2x` the dense throughput of FP16 `HMMA` for INT8 (`IMMA.S8`) and `4x` for INT4 (`IMMA.S4`). Dequantizing quantized weights into FP16 to feed `HMMA` (or falling back to SIMT `FFMA`) wastes more than half of the SM's matrix throughput and burns extra register/ALU issue slots on conversion instructions.

Using native PTX MMA instructions:
- `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`IMMA.16832.S8`) for INT8 activations × INT8 weights.
- `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` (`IMMA.16864.S4.S4`) for INT4 × INT4 tiles.
- For high-precision FP32 emulation on integer Tensor Cores, **Ozaki-2** (`3x IMMA.S8`), **Ozaki-3** (`6x IMMA.S8`), or **CRT** mantissa slicing decomposes floating-point inputs into integer slices and accumulates exact integer products before FP32 reconstruction.

As quantization group size (`kScaleK`) shrinks, per-group dequantization/rescaling FP32 instructions dilute the Tensor Core issue ratio, establishing physical Ada TC Speed-of-Light (SOL) ceilings:

| Kernel / Scale Granularity | Ada `sm_89` Physical TC SOL Ceiling |
| --- | --- |
| Unscaled / per-tensor (`kScaleK = 0`) | `>= 80%` |
| Group-scaled (`kScaleK = 128`) | `>= 60%` |
| Fine-grained scaled (`kScaleK = 32`) | `>= 40-45%` |
| Ozaki-2 (1-copy `3x IMMA.S8`) | `>= 75%` |

## Actionable Rule

- Emit `mma.sync.aligned.m16n8k32.s8.s8` (`IMMA.S8`) or `m16n8k64.s4.s4` (`IMMA.S4`) directly on packed integer tiles; never upcast integer weights to FP16 purely to call `HMMA` in compute-bound regimes.
- Keep scale application amortized over `kScaleK >= 128` whenever model accuracy permits; treat `40-45%` TC SOL as the physical ceiling at `kScaleK = 32`.
- Use Ozaki-2/Ozaki-3/CRT slicing on `IMMA.S8` when FP32 accuracy is required on consumer GPUs with throttled native FP32/TF32 throughput.

## Verification & Falsifier

- Disassemble the cubin with `nvdisasm` and verify `IMMA.16832.S8.S8` or `IMMA.16864.S4.S4` SASS instructions dominate the inner K-loop (no `HMMA` or `FFMA` fallback).
- Run `cuobjdump --dump-resource-usage` and assert `0` bytes stack/local spills.
- Measure Tensor Core pipe SOL% with `ncu` at pinned clocks; investigate MIO/bank-conflict/scale-ALU stalls whenever achieved SOL falls below the table ceiling for the kernel's `kScaleK`.

## Pitfalls

- Fine-grained `kScaleK = 32` rescaling forces an FP32 multiply-add epilogue every K-tile, making `> 50%` TC SOL physically unreachable even with zero stalls.
- Misaligned or non-swizzled SMEM layouts feeding `ldmatrix` introduce bank conflicts that starve `IMMA` pipes long before register pressure hits.
