---
id: moe-masked-grouped-gemm-block-m-by-expected-m
op: moe.grouped-gemm
technique: expected-m-block-m-tile-selection
bottleneck: occupancy
hardware: NVIDIA sm_100 (Blackwell)
regime: MoE decode, FP8 masked swap-AB grouped GEMM, E=32 local experts/rank, expected_m=8..32 rows/expert
verdict: WIN
effect: Scaling the masked grouped-GEMM M-tile height (`block_m`) to expected tokens per expert (`<=32 -> BM32`, `<=64 -> BM64`, else `BM128`) instead of defaulting to BM128 cut w13+w2 latency 235.6 -> 194.2 us/layer (-17.6%) on uniform routing (reaching 83.6% of sustained DRAM peak and within 1.7% of the weight-traffic floor) and -6.3%..-10.3% on skewed routing.
model-scope: MoE decoders using masked grouped FP8/FP4 GEMMs
preconditions: masked swap-AB grouped GEMM layout in weight-streaming decode regime; expected_m << 128; tile config selection uses scheduler-known expected_m without introducing a device-to-host sync
failure-modes: selecting BM16 when actual expert m exceeds 16 (forces 2 M-tiles and rereads expert weights twice, +54% slower on w13); querying runtime routing skew via D2H sync (breaks CUDA graph capture); mutating a process-global alignment state (perturbs unrelated GEMMs)
---

## Hardware & Mathematical Mechanism

In weight-streaming MoE decode with $E = 32$ local experts per rank, each active expert typically receives only $m \in [8, 32]$ tokens. A masked grouped GEMM configured with a fixed alignment tile `block_m = 128` pads $75\%\text{--}94\%$ of every tile with empty rows, wasting compute/epilogue work and selecting a shallower pipeline stage configuration.

The bottleneck is pure tile-height mismatch rather than instruction efficiency:
- Switching from `BM128` to `BM32` cut combined `w13 + w2` operator time from **235.6 to 194.2 us/layer (-17.6%)** under uniform routing, bringing measured DRAM reads within **1.7%** of the theoretical weight-traffic floor and achieving **83.6%** of sustained `ncu` DRAM bandwidth (leaving no meaningful PTX-level headroom on the uniform path).
- Under skewed routing, `BM32` improved latency by **-6.3% / -7.6%**, and `BM64` improved it by **-8.0% / -10.3%**.
- **Why `BM16` is an anti-pattern:** Whenever an expert receives $m > 16$ tokens (e.g., $m = 32$), `BM16` splits the expert into $\lceil m / 16 \rceil = 2$ M-tiles and **streams the full expert weight matrix from DRAM twice**, making `w13` **54% slower** than `BM32`.

## Actionable Rule

1. Replace fixed `BM128` alignment heuristics with a deterministic host-side policy driven by scheduler-known `expected_m` (zero D2H synchronization):
   - `expected_m <= 32` $\to$ `block_m = 32`
   - `expected_m <= 64` $\to$ `block_m = 64`
   - `expected_m > 64` $\to$ `block_m = 128`
2. Exclude `BM16` from the default decode portfolio (retain it only as a weight-reread negative control).
3. Use `BM64` for skewed routing only when skew is already known to the scheduler without adding a graph-breaking D2H sync.
4. Scope tile-size selection to the specific grouped-GEMM call or plan rather than mutating a process-global alignment setting that silently alters unrelated dense GEMMs.

## Verification & Falsifier

- Verify quantized numerical parity against an FP32 reference across all swept `(BM, routing)` cells (`max_rel <= 0.0039 < 0.008`).
- Run process-level interleaved timing sweeps across `{BM16, BM32, BM64, BM128}` on real uniform and skewed routing distributions, and inspect `ncu` `dram__bytes_read.sum` against the theoretical single-pass expert weight bytes.
- Falsifier: if `dram__bytes_read.sum` exceeds $1.1\times$ total active expert weight bytes, tile height is smaller than actual per-expert `m` (triggering weight rereads); increase `block_m` to cover the tail.

## Pitfalls

- Performing low-level PTX/SASS tuning on a masked grouped GEMM before sweeping `block_m` against `expected_m`.
- Adding `BM16` based on `expected_m = 8..12` averages while ignoring router skew that pushes hot experts past 16 tokens, incurring 2x weight DRAM traffic.
- Assuming a `-17.6%` operator-chain speedup translates 1:1 to end-to-end decode throughput without re-measuring full-model step time (attention, communication, and non-MoE layers dilute the share).
