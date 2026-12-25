# `large-acc-4stage-reg-spill-and-consumer-hmma-f16-acc`

- **Op:** `gemm.projection`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Staging `128x128` `int32` accumulators (`64 KB` = `128 regs/thr`) + 4-stage `cp.async` fragments spills registers on `sm_89`; single-buffering `A` at `BM > 16` prevents spills, while `HMMA.F16`-acc (`2x` rate on `sm_86`/`sm_89` only) recovers `+14%` small-M TC throughput via per-K-slice FP32 folds.

## Mechanism & Math
1. **Accumulator + Pipeline Register Explosion:** A `128x128` `int32` (or `fp32`) accumulator tile across 8 warps occupies `64 KB` (`64 regs/thr` for accumulators alone). Adding `4`-stage `cp.async` index registers and double-buffered `A`/`B` fragments pushes register demand above `128 regs/thr` (`32,768 regs/CTA` = `2 CTAs/SM` max on `sm_89`'s `65,536` RF, dropping to `1 CTA/SM` or `STL`/`LDL` spills at `>128`). Switching `A` fragments from double-buffered (`FRAG_STAGES`) to single-buffered whenever `TILESIZE_M > 16` (`TILEBLOCKS_M` row fragments sharing each dequantized `B` fragment) keeps `STACK == 0 B`.
2. **Consumer `HMMA.16816.F16` (2x) vs `HMMA.16816.F32` (1x) Scope:** On `sm_86` and `sm_89` GeForce/consumer Ada (unlike `sm_80` A100 or `sm_90` H100 where F32-acc is full rate), `HMMA.16816.F32` runs at **half rate** (`44.1` vs `88.3` TFLOPS on RTX 4060 Ti). Accumulating inner `k`-slices in FP16 (`HMMA.16816.F16`) and folding into FP32 accumulators once per K-slice restores full TC rate (`~14%` faster at `M=1` when `HMMA`-bound) with `~1%` RMS error at `K=4096`, provided slice sums stay well below FP16 max (`65,504`).
3. **Trellis ALU Ceiling:** Multi-multiply trellis decoders (`2` 16-bit muls + shifts + table lookup) hit an `ALU-issue` wall (`78-83%` ALU peak, `0.62x` INT4) once DRAM BW stops dominating (`M > 1` or high-BW GPUs), and `128 KiB` state-table variants fail outright on `sm_89`'s `100 KiB` SMEM cap.

## Actionable Rule
1. Enforce `STACK == 0 B` (register cap `<= 128` for `2-CTA` or `<= 240` for `1-CTA`); when `BM > 16` in dequant-fused GEMMs, single-buffer `A` fragments instead of `4`-stage double-buffering `A`+`B`.
2. Use `HMMA.F16`-acc + per-K-slice FP32 fold **only** on `sm_86`/`sm_89` dense FP16/trellis-FP16 paths where `IMMA.S8` is inapplicable and slice dynamic range is bounded; never enable it on `sm_80`/`sm_90+` or Pure-INT `IMMA` paths.

## Verification & Falsifier
- **Empirical probe:** `HMMA.16816.F16` and `HMMA.16816.F32` both emit natively on `sm_89`; Empirical consumer-GPU benchmarks confirm `2:1` consumer rate ratio (`~14%` small-M speedup) and `A` single-buffer threshold at `TILESIZE_M > 16`.
- **Falsifier:** On `M >= 4` quantized linear layers where `IMMA.16832.S8` (`176.5 TOPS`) applies, `HMMA.F16` (`88.3 TFLOPS`) is strictly 2x slower and forbidden (Pure-INT Tensor Core rules).

## Pitfalls
- Unbounded `HMMA.F16` accumulation across long `K >= 4096` without per-slice FP32 folding risks FP16 saturation (`65,504`).
