---
id: vendor-gemm-reshape-problem-not-substitute-kernel
op: gemm.projection
technique: n-concatenation-for-bytes-per-launch-scaling
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell) (with cross-architecture transfer contrast on Apple M4 unified-memory GPU)
regime: multiple sibling linear projections consuming one shared input tensor at small M (M=1..32) under CUDA graph replay
verdict: WIN
effect: Concatenating 33 shared-input sibling projections (1024 -> 6144, M=1) along output dimension N into one vendor GEMM raised bytes-per-launch 32x (12.6 -> 407 MB), boosting achieved DRAM bandwidth from 1.35 TB/s (16.9% peak) to 6.05 TB/s (75.6% peak, ~95% of attainable 407 MB curve) bit-identically and cutting end-to-end frame time 29.688 -> 28.689 ms (+3.37%).
model-scope: block-structured transformers with shared-input sibling heads (AdaLN/AdaRMS modulation, multi-head routers, multi-task projections)
preconditions: N sibling linear layers read the exact same input activation tensor at small M (weight-bandwidth-bound); vendor GEMM already executes native hardware MMA/TMA instructions; concatenation is strictly along output dimension N (not batch axis); VRAM can hold the concatenated weight copy
failure-modes: batching along the batch axis instead of concatenating along N (breaks bit-exactness by 3.9e-3, compounding on feedback rollouts); judging headroom against datasheet peak bandwidth instead of a cold-L2 single-launch memcpy at the kernel's actual bytes-per-launch; blindly applying sibling N-concatenation on unified-memory GPUs where extra weight/consumer costs outweigh launch savings
---

## Hardware & Mathematical Mechanism

When a vendor tiled GEMM at tiny $M$ already executes the optimal hardware instruction mix (`UTCMMA` + `UTMA` on `sm_100`), replacing it with a hand-written kernel on a weaker instruction path (`HMMA` + `LDGSTS`) loses. Yet staying on the vendor kernel can still yield poor hardware utilization when **bytes per launch** are too small to saturate the DRAM memory subsystem.

Measured via `ncu` across 33 shared-input AdaLN projections (`1024 -> 6144` reading the same `silu(c)` vector):

| Variant | Grid (CTAs) | UTCMMA `matrix_a` wavefronts | TMA active cycles | DRAM read | Duration | Achieved BW |
|---|---:|---:|---:|---:|---:|---:|
| Per-site `M=1` (33 launches) | 96 | 98,304 | 52,909 | 12.61 MB | 9.34 us/site | **1.35 TB/s (16.9%)** |
| **N-concat `M=1` (1 launch)** | 1,036 | 3,182,592 | 1,676,192 | 407.27 MB | 67.30 us | **6.05 TB/s (75.6%)** |
| Per-site `M=32` (33 launches) | 96 | 196,608 | 116,833 | 12.68 MB | 8.90 us/site | **1.42 TB/s (17.8%)** |
| **N-concat `M=32` (1 launch)** | 1,036 | 3,182,592 | 2,146,080 | 407.38 MB | 72.13 us | **5.65 TB/s (70.6%)** |

**Why bytes-per-launch—not CTA count or datasheet peak—is the operative variable:**
- On the empirical cold-L2 single-launch `memcpy` curve, 12.6 MB caps near ~4.2 TB/s while 407 MB reaches ~6.4 TB/s. Concatenating 33 weight matrices along $N$ raised bytes-per-launch $32\times$ and moved the kernel from ~32% of its local attainable line to **~95%** of the 407 MB attainable line, delivering `+3.37%` end-to-end (`29.688 -> 28.689 ms`).
- **Refutation of datasheet-peak heuristics:** On the same GPU at $M = 144$, four per-block projections appeared to run at only `10–29%` of the 8 TB/s datasheet peak—yet against a single-launch `memcpy` of their own byte volumes they already ran at `1.15x–1.97x` (essentially optimal; a 2,792-point vendor GEMM algorithm sweep recovered only `0.248 ms/frame`).
- **Bit-exactness asymmetry:** Concatenating along **$N$** adds independent output columns without changing any column's $K$-reduction order, staying **bit-exact** (`max |delta| == 0` across all 33 sites $\times$ 32 window lengths) even when the vendor library picks a different tile. Batching along the **batch axis** altered reduction order (`3.906e-3` max diff), which compounds catastrophically on autoregressive feedback rollouts.

**Cross-architecture transfer contrast (Apple M4 unified-memory GPU, BF16):**
- Sibling N-concatenation of gate/up and QKV projections at B=1 decode measured negative (`-0.37%` to `-1.16%`) because consumer slicing and extra weight traffic outweighed dispatch savings.
- Conversely, reshaping a multi-vector shared-weight problem into a padded vector batch that retained the native `M=1` GEMV reduction pipeline (cutting projection calls `2360 -> 295` at width 8) delivered **~68%** bit-exact speedup (`68.30% / 67.85%`). Always validate problem reshapes on the target hardware's actual consumer graph.

## Actionable Rule

1. Inspect SASS/`ncu` instruction mix first; if the vendor GEMM already uses native tensor/TMA instructions, do not substitute a weaker custom kernel—**reshape the problem** instead.
2. Benchmark a cold-L2 single-launch `memcpy` at the kernel's exact `ncu` DRAM byte volume to establish the true attainable bandwidth ceiling; never size headroom against datasheet peak.
3. When multiple sibling linear layers share one input vector at small $M$, concatenate their weights along **output dimension $N$** (never along the batch axis) to multiply bytes-per-launch into the high-bandwidth regime, and slice the single output tensor downstream.
4. To reduce total weight reads further when the same concatenated weight table is consumed across $K_{\text{steps}}$ known inputs, stack those inputs along $M$ (e.g., `M=9` GEMM) rather than quantizing weights if bit-exactness is required.

## Verification & Falsifier

- Run per-site, per-shape bit-exactness checks (`max |delta| == 0`, `rel-L2 == 0.0`) comparing the sliced N-concatenated output against the original per-site projections, permanently disabling fusion on any mismatch.
- Measure `ncu` `dram__bytes_read.sum` and achieved bandwidth before and after N-concatenation, comparing against the single-launch `memcpy` curve at both byte sizes.
- Falsifier: if sibling projections consume *distinct* inputs, or if single-launch `memcpy` at the current byte size is already within $1.5\times$ of kernel duration, N-concatenation cannot recover bandwidth.

## Pitfalls

- Retaining both original per-site weights and the N-concatenated weight tensor simultaneously consumes substantial extra VRAM (e.g., `+388 MiB`); release or alias originals once verified.
- Using batched GEMM along the batch dimension for shared-input sibling heads when strict bit-exactness is required on iterative rollouts.
- Assuming a `sm_100` CUDA bandwidth win from sibling N-concatenation transfers automatically to Apple Silicon unified-memory GEMVs without measuring end-to-end consumer overhead.
