---
id: sm100-sm120-mxfp8-unity-scale-tmem-p-and-2cta-tma
op: gemm.projection
technique: sm100-sm120-mxfp8-unity-scale-tmem-p-and-2cta-tma
bottleneck: compute-bound
hardware: NVIDIA sm_100a / sm_120a (Blackwell Datacenter & Consumer)
regime: Blackwell block-scaled MXFP8/NVFP4 GEMM and FlashAttention pipelines distinguishing `sm_100a` `tcgen05`/TMEM/2CTA from `sm_120a` `OMMA.SF`
verdict: CONDITIONAL
effect: [UNTESTED ON LOCAL HARDWARE -- multi-source Blackwell sm_100a/sm_120a synthesis] Packing `UE8M0` unity scales (`0x7F` = 1.0, `0x7F7F7F7F` per 4 groups) feeds block-scaled MXFP8 hardware without dynamic scale overhead; `sm_100a` `tcgen05` TMEM keeps attention `P` / MMA accumulators off SMEM and pairs with `UTMALDG.3D.2CTA` (`cta_group::2`) to halve TMA traffic, whereas `sm_120a` (100 KiB SMEM, 48w/SM) routes to `OMMA.SF K=64` + `LDSM.MT1616` without TMEM or 2CTA multicast.
model-scope: any Blackwell `sm_100a` or `sm_120a` block-scaled FP8/FP4 GEMM or FlashAttention kernel
preconditions: targeting `sm_100a` (`-gencode=arch=compute_100a,code=sm_100a`) for `tcgen05`/TMEM/`cta_group::2`, or `sm_120a` (`-gencode=arch=compute_120a,code=sm_120a`) for `OMMA.SF` block-scaled MMA
failure-modes: emitting `tcgen05`, TMEM, `cta_group::2`, or `.multicast::cluster` on `sm_120a` fails compilation/execution because consumer Blackwell lacks TMEM and 2CTA multicast; assuming `sm_120a` has 128 KiB SMEM (actual hardware limit is 100 KiB = 102,400 B) causes launch failures or 1-CTA occupancy collapse
---

## Hardware & Mathematical Mechanism

> **[UNTESTED ON LOCAL HARDWARE — multi-source Blackwell `sm_100a`/`sm_120a` synthesis]**
> Synthesized and cross-verified across multiple independent Blackwell `sm_100a`/`sm_120a` PTX/SASS and `cuda_occupancy.h` sources; re-verify occupancy and throughput on live Blackwell silicon before locking dispatch thresholds.

1. **`MXFP8` (`E4M3 + UE8M0`) Unity Scale & Branchless `UE8M0` Encoding:**
   - `UE8M0` stores an unbiased exponent offset by `127`: byte `0x7F` encodes exact $2^{127-127} = 1.0$ (and `0x7F7F7F7Fu` packs four consecutive unity 32-element group scales into one 32-bit scale register).
   - For dynamic MXFP8 quantization, branchless `ue8m0Of = clamp(((u >> 23) & 0xFF) - 8 + ((u & 0x7FFFFF) > 0x600000), 1, 253)` and exact inverse `ue8m0Inv = (254u - code) << 23` avoid FP divisions; on pre-normalized tensors, packed `0x7F7F7F7Fu` unity scales keep the native block-scaled Tensor Core pipeline active at zero scale overhead.

2. **Datacenter Blackwell (`sm_100a`): `tcgen05` Tensor Memory (`TMEM`) & `UTMALDG.3D.2CTA` (`cta_group::2`):**
   - `sm_100a` (`228 KiB` SMEM, `64` warps/SM) executes asynchronous single-thread `tcgen05.mma` (`UTCIMMA`/`UTCOMMA`) whose accumulators reside in dedicated **Tensor Memory (`TMEM`)** rather than general-purpose registers or SMEM, synchronized with `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64`, `tcgen05.fence::{before,after}_thread_sync`, and `mbarrier.try_wait.parity.shared::cta.b64` with a `suspend_time_hint` (e.g. `0x989680`) so waiting warps park instead of burning issue slots.
   - In FlashAttention on `sm_100a`, staging softmax probabilities `P` or intermediate `QK` accumulators directly inside `TMEM` (and packing `e4m3` `1.0` rows `0x38383838u` right after `V` so one MMA yields both `O` and `row_sum`) eliminates SMEM write+read round-trips across `QK -> softmax -> PV`.
   - Pairing `cta_group::2` (`tcgen05.mma.cta_group::2`) with `UTMALDG.3D.2CTA` lets two peer SMs share one wide MMA tile (`256 x N`), cutting each CTA's TMA B-tile load bandwidth in half.

3. **Consumer Blackwell (`sm_120a`) Architectural Boundary (`100 KiB` SMEM, `OMMA.SF`):**
   - Despite sharing the `sm_12x` Blackwell generation name, `sm_120a` has **`100 KiB` SMEM (`102,400 B` max, `99 KiB` opt-in + `1 KiB` reserved per CTA, `48` warps/SM)** and does **NOT** implement `tcgen05`, `TMEM`, `cta_group::2`, `CREDUX.F32`, or `.multicast::cluster`.
   - Consumer Blackwell routes block-scaled FP4/FP8 GEMMs through warp-synchronous **`OMMA.SF` (`mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale`)**, paired with `ldmatrix.m16n16.x2.trans.b8` (`LDSM.MT1616`), `STSM`, `LDG.256`, and `256` uniform registers (`UR`/`UFFMA`).

## Actionable Rule

1. Split `sm_100a` (`r4_bw_dc`: `tcgen05` + `TMEM` + `cta_group::2` + `228 KiB` SMEM) and `sm_120a` (`r5_bw_rtx`: `OMMA.SF K=64` + `LDSM.MT1616` + `100 KiB` SMEM) into strictly separate compilation rungs with single-pass `-gencode=arch=compute_<v>,code=sm_<v>`.
2. Use packed `0x7F7F7F7Fu` `UE8M0` unity scales for pre-scaled `MXFP8` inputs to avoid needless dynamic scale computation.
3. Budget `sm_120a` CTA SMEM against the true `100 KiB` (`<= 49 KiB` for `2 CTA/SM` including `+1 KiB` reserved) ceiling, never `128 KiB`.

## Verification & Falsifier

- Compile both rungs offline via `gpu_diag.py ptxas-matrix <file.cu> --archs sm_100a,sm_120a` and verify `0 B` stack, `0` warnings, and expected `UTC*`/`OMMA.SF` SASS instructions.
- On live `sm_100a`/`sm_120a` silicon, verify `UE8M0` unity-scale GEMM outputs against FP64 reference and confirm `2 CTA/SM` occupancy on `sm_120a` via `ncu`.

## Pitfalls

- Assuming `sm_120a` inherits `sm_100a`'s `tcgen05`/TMEM or `128 KiB` SMEM causes immediate compile errors or silent `2 -> 1 CTA/SM` occupancy drops.
- Mixing `0x00` (which encodes $2^{-127}$ in `UE8M0`, NOT `1.0`!) instead of `0x7F` as a default scale silently zeros the entire `MXFP8` output matrix.
