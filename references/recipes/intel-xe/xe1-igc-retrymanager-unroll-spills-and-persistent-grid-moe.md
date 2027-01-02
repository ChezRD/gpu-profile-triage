---
id: xe1-igc-retrymanager-unroll-spills-and-persistent-grid-moe
op: gemm.projection
technique: igc-retrymanager-zero-spill-persistent-moe-grid-and-per-kernel-tuning
bottleneck: register-pressure
hardware: Intel Arc / Xe1 (acm-g10 / DG2; re-validate Xe2 bmg-g21/g31 SIMD16 boundaries)
regime: quantized LLM/MoE prefill and decode kernels compiled by Intel IGC 26.44 on 28-Xe-core DG2 (`64 KiB` SLM/WG, `424 GB/s` GDDR6)
verdict: WIN
effect: Adding `#pragma unroll 1` on heavy quant/subbyte-KV loops and moving per-thread arrays to SLM eliminates IGC `[RetryManager]` recompilations (`32 -> 0` spilled kernels, `256 B -> 0 B` KV spill); fusing MoE gate+up with persistent `ny=N_Xe_cores` cuts sparse pass-2 `4.18x` (`-67.3 ms`), register-resident `256 GRF` `vload8` norm+quant hits `412-425 GB/s` (`97-100%` GDDR6), `DP4a` beats 8-lane XMX `2.7-4.1x` on non-transposed `int8` KV, and `native_exp2` wins `-13.7..-17.5%` on recurrent/upmix while regressing `+17%` on MoE up.
model-scope: any quantized dense, hybrid-recurrent, or sparse-MoE LLM engine targeting Intel Xe1 (OpenCL / SYCL / Level Zero)
preconditions: IGC emits `[RetryManager] Start recompilation` or nonzero `spill_size`/`private_size`, or sparse MoE/attention/norm prefill kernels underperform GDDR6/XMX ceilings
failure-modes: silent register spills from loop unrolling or per-thread local arrays, `+60-170%` slowdown from applying `TN=64` to `FP32`-weight small-`N` GEMMs, `+17%` regression from blanket `native_exp2`, and `2.7-4.7x` slowdowns from Xe1 chunk-64 WY or non-transposed 8-lane XMX attention
---

## Hardware & Mathematical Mechanism

Silicon-verified via interleaved `A/B/B/A` microbenchmarks (`0 B` spill, seeded PRNG, `DMESG_DELTA=0`) and 40-layer sparse MoE prefill on Intel Arc A750 (`acm-g10` / DG2, `28` Xe-cores, `64 KiB` SLM/WG, `424 GB/s` GDDR6, IGC `26.44`, total GPU time `1,650 -> 891-903 ms`):

| Optimization / Dead-End | Verdict | Verified Silicon Impact (`acm-g10`) | Key Invariant |
|---|---|---|---|
| `#pragma unroll 1` + SLM arrays | WIN | `32 -> 0` spilled kernels; subbyte KV `256 B -> 0 B` spill (`-21.7..-27.9%` at 32K-64K decode, `+22..74` VRAM slots) | Eliminates IGC `[RetryManager] Start recompilation` and `PF>=2` `5.9-11.3 KiB` spills |
| Fused MoE gate+up + persistent `ny=28` (`G=256`) | WIN | Sparse pass-2 `1.636 -> 0.391 ms/L` (`4.18x`), total gate+up `161.6 -> 94.3 ms` (`-67.3 ms`, `69.1 TOPS`, `diff=0`) | Cap `ny=N_Xe_cores` (`ny<=336` down); shrinking `G<256` regresses `+2.8..+108.4%` |
| Register-resident multi-stream RMSNorm+Quant (`256 GRF`, `vload8`) | WIN | `51.4 -> 40.5 ms` (`412-425 GB/s` = `97-100%` GDDR6, bit-exact) | Eliminates second global read pass across RMS reduction |
| SFU `native_exp2` / `native_log2` | CONDITIONAL | WIN on linear recurrence (`-13.7%`, `max_abs=1.4e-9`) & upmix (`-17.5%`, `7.5e-9`); **LOSE** on MoE up (`+17%`, `66.5 -> 77.9 ms`) | Must `A/B/B/A` per kernel; keep `exp()` on MoE up |
| BF16-split FP32 GEMM (`f32` vs `bf16` weights) | WIN | `TM=64` fast RNE BF16 cuts small-`N` `-47.6..-50.8%`; `TN=64` + `128 GRF` (`BF16`, `N>=1024`) cuts `-33.7%` (`10.3 TFLOPS`) | `TN=64` on `FP32` weights regresses `+60-170%` |
| Codebook dequant stride/GRF (PRNG-verified) | WIN | `IQ4_XS`/`Q4_K` down `+18%`/`+49.2%` (`341-380 GB/s`) at `lx=16 @ 256 GRF`; `IQ3_S` gate `383 GB/s` at `lx=32 @ 128 GRF` | Always benchmark with seeded PRNG (constant fill fakes `lx=8`) |
| Chunk-64 WY linear-attention scan | ANTI | `255-361 ms`, `608-768 B` spill at `256 GRF` (`3.3-4.7x` slower than fused recurrent `75.9 ms`) | Register pressure breaks WY on Xe1 |
| 8-lane XMX `int8` attention on non-transposed KV | ANTI | `93.7-124.8 ms` (`2.7-4.1x` slower than `DP4a` `hs=4, tpw=16, k=4` = `24.6-34.4 ms`, `0 B` spill) | 1-dword SLM loads + `4x` duplicated QK/softmax |

1. **Eliminating IGC `[RetryManager] Start recompilation` & Register Spills:** Per-thread local arrays (e.g. `float h[64]`) and aggressive unrolling over quantized/subbyte inner loops (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, 5-bit/4-bit packed KV decode, or unrolled recurrent prefetch `PF>=2`) blow the GRF file and trigger IGC `[RetryManager]` recompilation with `256 B-11.3 KiB` scratch spills. Applying `#pragma unroll 1` on heavy quant/KV loops and staging per-thread arrays in subgroup-cooperative SLM drops spilled kernels to zero.
2. **Sparse MoE Fusion & Persistent Grid Discipline:** Fusing MoE `gate + up` reuses existing scratch (`0` extra VRAM, `-17.7..29.8 ms`). Capping persistent grid height to `ny = 28` (`1` WG/Xe-core) on fused gate+up and `ny <= 336` on down-projection eliminates empty-tile scheduling overhead without touching kernel barriers. Over-tiling `TM=32` on sparse MoE (tile padding `73.7 -> 96` eats `+9.8%` TOPS), raw un-dequantized MoE XMX (`7.5 TOPS`), `SLM` activation staging (`391` scratch ops), and splitting tail launches on in-order queues (`+15-20 ms`) are all verified Xe1 dead-ends.

## Actionable Rule

1. Treat any IGC `[RetryManager] Start recompilation` diagnostic as a hard register-pressure defect: apply `#pragma unroll 1` on heavy quant/KV loops and move per-thread arrays into SLM until `0 B` spill and `0` `[RetryManager]` warnings.
2. Fuse MoE `gate + up`, cap persistent sparse grids to `ny = N_Xe_cores` (`<= 336` on down), keep `G=256`, and keep `DP4a` (`hs=4, tpw=16, k=4`) for non-transposed `int8` KV attention on Xe1.
3. Gate `TN=64` + `128 GRF` strictly to `BF16` weights with `N >= 1024`, tune codebook dequantizers with seeded PRNG (`lx=16 @ 256 GRF` for 4-bit down, `lx=32 @ 128 GRF` for 3-bit gate), and `A/B/B/A`-test `native_exp2` per kernel instead of enabling it globally.

## Verification & Falsifier

- Run `gpu_diag.py xe-ocloc-matrix <kernel.cl> --archs acm-g10` (must report `retry_manager_recompiled == False` and `spills == 0`) and `gpu_diag.py xe-audit --dump-dir <dir>` (`spill_size == 0`, `private_size == 0`).
- **Falsifier:** On Xe2 (`bmg-g21`/`g31`, wider `SIMD16` XMX and larger GRF/SLM), re-benchmark chunked WY linear attention and `SIMD16` XMX attention before applying Xe1 dead-end rules.

## Pitfalls

- Applying `TN=64` indiscriminately to `FP32`-weight small-`N` GEMMs causes wave collapse and `+60-170%` slowdown.
- Substituting `native_exp2` globally without per-kernel `A/B/B/A` measurement silently regresses MoE up-projection by `+17%`.
- Benchmarking codebook dequantizers with constant byte fill instead of seeded PRNG fabricates false `lx=8` winners that fail on real weights.

## Related Recipes

- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-slm-32bank-uint4-and-grf128-vs-256-simd8](xe1-slm-32bank-uint4-and-grf128-vs-256-simd8.md)
- [xe1-igc2644-split-work-group-barrier-early-return-miscompile](xe1-igc2644-split-work-group-barrier-early-return-miscompile.md)
- [moe-monolithic-4kib-expert-block-and-gate-up-vs-down-fusion](../moe-distributed/moe-monolithic-4kib-expert-block-and-gate-up-vs-down-fusion.md)
- [gdn-wy-m16-smem-cliff-and-split-dv-waves](../ssm-recurrent/gdn-wy-m16-smem-cliff-and-split-dv-waves.md)
