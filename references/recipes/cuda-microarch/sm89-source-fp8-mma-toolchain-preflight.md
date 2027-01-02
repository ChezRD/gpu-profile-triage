---
id: sm89-source-fp8-mma-toolchain-preflight
op: cuda.mma
technique: standalone-mma-atom-ptxas-preflight
bottleneck: compile-support
hardware: NVIDIA sm_89 (Ada), CUDA 12.3 vs >=12.4
regime: source-compiled inline-PTX FP8 E4M3 Tensor Core kernels (W4A8 / FP8 GEMM)
verdict: CONDITIONAL
effect: CUDA 12.3.52 emits K32 E4M3 PTX without error yet ptxas rejects mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 before any GPU run, making a 24-line standalone ptxas preflight mandatory before kernel integration.
model-scope: any source-compiled Ada FP8/W4A8 quantized model
preconditions: Locally installed nvcc and ptxas must assemble the exact target FP8 MMA atom for -arch=sm_89, or a precompiled binary must match the full quantization/scale/output ABI
failure-modes: Treating successful vendor GEMM library FP8 execution as proof of local nvcc/ptxas source support; checking only PTX emission without running ptxas assembly; allocating GPU time or building full kernel templates before verifying the bare MMA atom
---

## Hardware & Mathematical Mechanism
On Ada (`sm_89`) hosts, precompiled vendor GEMM binaries can execute FP8 Tensor Core instructions even when the locally installed CUDA compiler toolchain cannot assemble equivalent inline-PTX source kernels. Specifically, CUDA `12.3.52` frontend compilation emits PTX for the `sm_89` FP8 K32 Tensor Core atom:
```ptx
mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
```
but `ptxas` rejects the instruction during assembly with `Unexpected instruction types specified for mma`. Both a full W4A8-FP8 kernel template instantiation and a dependency-free 24-line standalone probe fail identically at `ptxas` time, producing zero executable cubin. Source-built `sm_89` E4M3 MMA kernels therefore require CUDA `>= 12.4` (or a precompiled kernel matching the exact ABI).

## Actionable Rule
1. Record exact local `nvcc --version` and `ptxas --version` before writing or porting any source-compiled FP8 Tensor Core kernel.
2. Compile a minimal, dependency-free (~24-line) `.cu` probe containing the exact target `mma.sync.aligned...` atom with production `-arch=sm_89` all the way to `.cubin` (requiring `ptxas` exit `0`, not merely `-ptx`).
3. If `ptxas` rejects the atom, stop immediately without building full adapters or reserving GPU benchmarking time; reopen only after upgrading to CUDA `>= 12.4` or validating a precompiled kernel whose ABI matches activation scales, weight packing, accumulation dtype, and output dtype.

## Verification & Falsifier
- Run `nvcc -arch=sm_89 -cubin probe_e4m3_mma.cu -o /tmp/probe.cubin && cuobjdump -sass /tmp/probe.cubin` and verify the emitted `QMMA`/`HMMA`/FP8 MMA SASS instruction.
- Falsifier: `ptxas` error `Unexpected instruction types specified for mma` statically proves the local toolchain cannot compile the source kernel regardless of whether precompiled vendor libraries run FP8 on the same GPU.

## Pitfalls
- Passing `-ptx` only checks frontend emission and misses `ptxas` ISA validation failures.
- Seeing a precompiled vendor library achieve high FP8 TFLOP/s on an `sm_89` card says nothing about whether local `nvcc`/`ptxas` supports compiling custom inline-PTX FP8 MMA kernels.
- Upgrading the toolchain to clear `ptxas` still requires full numerical parity, SASS/register auditing, and paired operator/model verification.
