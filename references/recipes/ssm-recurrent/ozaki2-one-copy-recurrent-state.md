---
id: ozaki2-one-copy-recurrent-state
op: linear_attention.recurrent_state
technique: ozaki2-and-int32-single-copy-state-compression
bottleneck: memory-bandwidth
hardware: NVIDIA CUDA GPUs with INT8 Tensor Cores (sm_80 / sm_89 / sm_90 / sm_100)
regime: decode and chunked recurrent updates for GDN/SSM/KDA linear-attention layers where state traffic dominates DRAM bandwidth
verdict: WIN
effect: Compressing double-buffered FP32 recurrent state into single-copy INT32 fixed-point or Ozaki-2 int8 hi/lo slices cuts state footprint 2x (fitting L2 cache) and reduces state commit DRAM traffic by ~2.5x while mapping updates onto 3x IMMA.S8 tensor instructions.
model-scope: hybrid linear-attention (GDN/SSM/KDA) + full-attention decoders
preconditions: Recurrent state size per layer/batch exceeds L2 when stored as double-buffered FP32; target GPU supports high-throughput INT8 MMA (`IMMA.S8` / `s8.s8`); per-block dynamic range fits shared block-exponent representation without catastrophic cancellation.
failure-modes: Shared block exponent underflows small-magnitude state entries when extreme outliers share the same block; omitting long-horizon multi-turn FP64 parity checks masks slow recurrent drift; double-buffering the compressed state forfeits L2 residency.
---

## Hardware & Mathematical Mechanism

Linear-attention and state-space layers (GDN, SSM, KDA) maintain a per-head recurrent matrix state `S` (`d_k x d_v`) that must be read and committed on every decode step. Storing two copies (ping-pong) of `S` in `FP32` (`8 bytes/elem` total footprint) overflows GPU L2 cache on consumer and mid-size GPUs, turning every decode step into a DRAM read-modify-write bottleneck.

Eliminating double buffering and compressing the single in-place state `S` via either `INT32` fixed-point or 2-slice `Ozaki-2` representation yields both cache residency and Tensor Core compute acceleration:

```text
FP32 value x  ->  shared block exponent E = max_block((__float_as_uint(x) >> 23) & 0xFF)
                  two signed 8-bit mantissa slices: (q_hi, q_lo) in int8 x int8
Storage       =   2 bytes/elem (+ amortized 1-byte block exponent)  [2x smaller than 1x FP32, 4x vs 2x FP32]
Dot product   =   s8_hi * a_hi  +  2^-7 * (s8_hi * a_lo + s8_lo * a_hi)   [3x IMMA.S8]
```

Hardware impact:
- **Footprint & L2 residency:** Halving the active state size (`2x` smaller than `FP32`) keeps recurrent states inside L2 across consecutive decode steps, driving down DRAM commit traffic by `~2.5x`.
- **Compute mapping:** Multiplying the hi/lo `int8` slices against quantized input vectors executes on `INT8` Tensor Cores (`3x IMMA.S8`) rather than `FP32` FMA units, preserving `~14-15` bits of mantissa precision (better than `FP16`/`BF16` dynamic accuracy across scaled blocks).

## Actionable Rule

1. Replace double-buffered `FP32` recurrent state updates with a single-copy in-place update using either `INT32` fixed-point accumulation or 2-slice `Ozaki-2` (`int8` hi/lo slices + shared block exponent extracted via `(__float_as_uint(x) >> 23) & 0xFF`).
2. Choose block granularity for the shared exponent to match the Tensor Core MMA tile (`k`-block or head-row tile) so exponent extraction and rescaling fuse into registers without extra SMEM traffic.
3. Execute the recurrent matrix-vector/matrix-matrix projections with `3x IMMA.S8` (`hi*hi`, `hi*lo`, `lo*hi`), discarding the `lo*lo` cross-term whose magnitude sits below the precision floor.

## Verification & Falsifier

- Run multi-turn long-horizon recurrent rollout tests comparing GPU state and output trajectories against an `FP64` CPU reference twin; verify bounded relative L2 drift without exponential divergence.
- Profile with `ncu` (`lts__t_sector_hit_rate.pct`, `dram__bytes_read.sum`, `dram__bytes_write.sum`) and verify L2 hit rate climbs while DRAM commit bytes drop `~2.5x`.
- Inspect SASS via `nvdisasm` to confirm `IMMA.8816.S8` / `IMMA.16832.S8` emission and zero register spills (`LOCAL` / stack bytes `== 0`).
- Falsifier: if a layer's recurrent state exhibits extreme intra-block dynamic range (`>= 2^9` outlier ratio within one exponent block, where `Ozaki-2` degrades `13×` to `3.89e-3`), tighten exponent granularity or step up to `Ozaki-3` / block-scaled 3-pass split-FP16 (see `ozaki3-and-split-fp16-for-high-dynamic-range-recurrence`).

## Pitfalls

- Recurrent errors accumulate multiplicatively across thousands of decode steps; single-step unit parity is necessary but insufficient without multi-turn rollout verification.
- Re-introducing a second scratch copy of the state breaks L2 residency; keep read-modify-write atomic per head CTA in registers/SMEM before committing back in-place.
- Always handle subnormals and exact zero blocks cleanly when extracting `(__float_as_uint(x) >> 23) & 0xFF` so shift amounts stay in `[0, 31]`.
