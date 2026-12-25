---
id: walloss-sm100-m32-gemm-portfolio
op: gemm.projection
technique: instruction-family-sass-gate-before-tile-tuning
bottleneck: compute-bound
hardware: NVIDIA sm_100 (Blackwell)
regime: fixed small-M (M=32) BF16 NT projections under GPU graph replay
verdict: ANTI
effect: A DSL-generated small-M BF16 GEMM portfolio lowered to legacy HMMA.16816 + LDGSTS reached only 0.5008x-0.7503x of the vendor UTCHMMA + UTMA incumbent (weighted busy 7.328 -> 12.491 ms, +5.163 ms regression), proving CTA tile tuning cannot overcome an instruction-family gap.
model-scope: dense and MoE transformers with fixed small-M (M=32) BF16 projections on Blackwell sm_100
preconditions: `sm_100`, native `BF16`, `M=32`, contiguous NT weights where the vendor GEMM library already emits Blackwell 5th-gen Tensor Core (`UTCHMMA` / tcgen05) + `UTMA` instructions while the candidate lowers to legacy `HMMA.16816` + `LDGSTS`.
failure-modes: Assuming small-M grid underfill guarantees smaller custom CTA tiles will beat vendor GEMMs; sweeping tile sizes without inspecting incumbent vs candidate SASS; retaining incorrect narrow tiles (e.g. M16xN16xK64 with rel-L2 = 1.0) without fail-closed gating.
---

## Hardware & Mathematical Mechanism

At `M = 32`, `BF16` NT linear projections appear grid-underfilled, tempting smaller CTA tile sweeps in high-level GPU DSLs. On NVIDIA `sm_100` (Blackwell), however, instruction-family efficiency dominates raw CTA count or register footprint:
- **Vendor incumbent:** Emits native Blackwell 5th-gen Tensor Core (`UTCHMMA` / tcgen05) paired with asynchronous Tensor Memory Accelerator (`UTMA`) loads.
- **DSL-generated tile portfolio:** Lowered matrix multiplies to legacy `HMMA.16816` paired with `LDGSTS`. Even though the candidate kernels consumed **fewer registers and less shared memory**, real-weight GPU graph timings regressed heavily on every role:

| Projection Role (`M = 32`, `BF16` NT) | Vendor (`UTCHMMA` + `UTMA`) | DSL (`HMMA.16816` + `LDGSTS`) | Speedup |
| --- | ---: | ---: | ---: |
| `qkv` `(32x1024) x (1024x2560)` | `6.158 us` | `8.208 us` | `0.7503x` |
| `o/down` `(32x2048) x (2048x1024)` | `6.166 us` | `12.313 us` | `0.5008x` |
| `gate-up` `(32x1024) x (1024x4096)` | `6.158 us` | `8.213 us` | `0.7498x` |

Weighted across exact production call counts, busy time regressed from `7.328 ms` to `12.491 ms` (`+5.163 ms`). Under `ncu`, candidate durations measured `13.15-27.33 us` vs `7.58-8.83 us` for the vendor kernel, with long-scoreboard memory stalls remaining dominant. Lower resource usage and more CTAs cannot compensate for emitting an older Tensor Core + load instruction generation.

## Actionable Rule

1. **Inspect SASS (`cuobjdump -sass` / `nvdisasm`) first** before sweeping CTA tile dimensions for small-`M` GEMM substitutions on `sm_100`.
2. If the incumbent already emits `UTCHMMA` + `UTMA` while the candidate lowers to `HMMA` + `LDGSTS`, reject tile-size sweeping immediately unless the candidate demonstrably exposes native `tcgen05` / `TMA` lowering.
3. Time both arms on captured real weights and activations under GPU graph replay (subtracting empty-graph overhead only as a control) and project exact weighted call-count savings before model integration.
4. Fail-closed gate every invalid tile configuration (e.g., `M16xN16xK64` produced `rel-L2 = 1.0` incomplete outputs).

## Verification & Falsifier

- Run `cuobjdump -sass` / `nvdisasm` on both incumbent and candidate cubins to verify Tensor Core (`UTCHMMA` vs `HMMA`) and async copy (`UTMA` vs `LDGSTS`) instruction emission.
- Collect `ncu` long-scoreboard stall ratios and paired real-weight GPU-graph durations per exact `(M, N, K)` role.
- Falsifier: this ANTI reverses only when a source-level kernel or updated compiler backend demonstrably emits `UTCHMMA` + `UTMA` for `M = 32` `BF16` NT shapes and beats the vendor incumbent on weighted real-weight graph-captured latency.

## Pitfalls

- Fewer registers and smaller shared-memory usage do not guarantee higher throughput when instruction-level memory/MMA pipelining (`UTMA` + `UTCHMMA`) is forfeited.
- Always verify numerical outputs on every candidate tile before timing; narrow tiles (`M16xN16xK64`) can silently drop output fragments (`rel-L2 = 1.0`).
