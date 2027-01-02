# `nonuniform-iq2-iq3-pack-kernel-coverage-cliff`

- **Op:** `gemm.projection`
- **Bottleneck:** `kernel-selection`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Replacing uniform 4-bit weights (23.0 GB) with non-uniform mixed 2/3-bit packs (14.03 GB) improves perplexity (8.538 -> 8.369), cuts T=1 active traffic by 16% (2.509 -> 2.098 GB), and frees ~9 GB VRAM, but missing even one low-bit fused prefill kernel collapses layers to FP16 dequant fallback (502 vs 23 ms) while `cp.async` SMEM staging overflows 100 KB SMEM on 128-row tiles.

## Mechanism & Math
Non-uniform sensitivity-allocated quantization packs (e.g., assigning `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ1_M` across sensitive vs insensitive MoE projections) pack higher bit-precision into critical layers while shrinking total weight footprint (`23.0 -> 14.03 GB` on a 35B-A3B MoE). On a 24 GB GPU, this frees `~9 GB` of VRAM—fitting 256K INT8 KV, a ~213 MiB drafter, and 16–24 batch slots simultaneously without CPU offload—while cutting $T=1$ active weight reads (`2.509 -> 2.098 GB`, lowering a 936 GB/s bandwidth floor from `2.68 ms` to `2.24 ms`).

However, mixed-format packs create a sharp **kernel-coverage cliff**:
1. **Fallback amplification:** If a fused INT8 Tensor Core (`IMMA.16832.S8`) prefill path lacks a kernel for *any* single format present in the mix (e.g., `IQ2_S` or `IQ3_XXS` down-projection), the dispatcher drops that entire layer to standalone FP16 dequantization + dense GEMM (`502 ms` dequant + `179 ms` down out of `1,111 ms` at 2K tokens, capping prefill at `1,497–1,857 tok/s`). Covering all 5 signed formats collapses dequant `502 -> 23 ms` (`179 -> 3 ms` down GEMM) and, with `chunk=1024`, lifts prefill to `4,594–5,021 tok/s`.
2. **SMEM staging limit (`sm_86`/`sm_89`):** Fused `IQ2/IQ3` INT8 TC kernels already consume up to `78,080 B` SMEM on 64-row tiles (`1 CTA/SM` under `101,376 B` opt-in SMEM). Adding 2-stage `cp.async` SMEM weight staging on a 128-row tile exceeds `100 KB` (`~114.7 KB -> 0 CTAs/SM`) or stalls occupancy (`2.289 ms` staged vs `2.245 ms` direct at `T=1024`).

## Actionable Rule
1. Audit the exact set of per-tensor quantization types in any mixed-precision pack before deployment and verify that 100% of present formats map to fused integer TC prefill kernels (zero FP16 materialization fallback).
2. Keep 64-row production tiles with direct global-to-register down-weight loads on `sm_86`/`sm_89` rather than `cp.async` SMEM weight staging once LUT/activation staging approaches `~78 KB/CTA`.
3. Size prefill chunking to `~1024` tokens when resident VRAM permits to saturate the fused grouped-MoE TC tiles.

## Verification & Falsifier
- **Probe 2B & 5:** Confirmed `14.03 GB` frees `9.97 GB` on `24 GB` VRAM (`2.24 ms` floor vs `2.68 ms`), and `128-row` 2-stage `cp.async` SMEM (`114,688 B`) exceeds the `101,376 B` `sm_86`/`sm_89` hardware limit (`0 CTAs/SM`), matching field measurements (`2.289 vs 2.245 ms` at `T=1024`; `dequant 502 -> 23 ms`).
- **Falsifier:** Trace prefill with `nsys`/`ncu` and assert zero standalone `dequantize_*_to_f16` kernel launches in MoE down-projections (`>95%` of layers on fused integer TC kernels).

## Pitfalls
- Evaluating a non-uniform quant pack on `T=1` decode only—missing a `2.5–3×` prefill regression caused by one missing format kernel.
- Porting 128-row `cp.async` weight-staging templates onto SMEM-heavy codebook kernels (`IQ2_S`) on 100 KB SMEM consumer GPUs.
