---
id: batch-independent-rows-to-fill-the-grid
op: rmsnorm.residual_fused
technique: grid-widening-independent-rows
bottleneck: occupancy
hardware: NVIDIA sm_89 (Ada)
regime: B=1 layer-major prefill with M=64 outer tiles and per-row independent fused kernels
verdict: WIN
effect: Collapsing eight serial M=8 fused residual-add + offset-RMSNorm launches into one M=64 launch speeds the operator 7.64x (60.75 -> 7.96 us per group, bitwise identical) and cuts total prefill TTFT by 7.71% (1.851 -> 1.709 s).
model-scope: any transformer layer with row-independent elementwise/norm kernels inside a larger outer tile
preconditions: Kernel maps one independent CTA per row with zero cross-row state; contiguous larger-row input/output buffers already exist; grouping does not cross causal, recurrent, or early-consumer boundaries; current grid size under-fills GPU SMs.
failure-modes: Grouping across rows with cross-row dependencies breaks semantics; widening a grid that already saturates SMs yields no parallelism gain and can worsen L2/SMEM contention; delaying an early consumer can negate launch savings.
---

## Hardware & Mathematical Mechanism

For a row-independent kernel that assigns one thread block (CTA) per token row (`row = blockIdx.x`), launching `M = 8` rows on a 128-SM GPU (`sm_89`) utilizes at most `8 / 128 = 6.25%` of the device per launch. *(On a 34-SM `sm_89` GPU at `2535 MHz`, live RMSNorm `8×M8` vs `1×M64` measured `0.029 -> 0.010 ms = 2.80×`.)* Issuing 8 serial `M = 8` launches inside an outer `M = 64` tile pays 8x fixed launch latency, 8x wave-drain tails, and 8x read/write barriers while running each launch at `6.25%` SM occupancy:

```text
T_serial(8 x M8) = 8 * (t_launch + t_row_bw_underfilled + t_tail)  = 60.75 us
T_batched(1 x M64) = 1 * (t_launch + t_row_bw_parallel   + t_tail)  =  7.96 us  (7.64x)
```

Because `M = 64` still fits within a single wave (`64 <= 128` SMs), all 64 rows execute concurrently with identical per-row arithmetic and memory access patterns, making outputs bitwise identical while eliminating `7/8` of kernel launches (`16,376 -> 2,047` launches across 64 layers x 16 tiles, dropping total family GPU time from `161.28 ms` to `26.21 ms`, `-83.75%`).

End-to-end TTFT improved by `142.7 ms` (`1.851 -> 1.709 s`, `-7.71%`), realizing `132%` of the isolated operator saving (`108.1 ms`) because eliminating `14,329` micro-launches also removed host dispatch jitter and inter-kernel pipeline bubbles.

## Actionable Rule

1. Audit profiles for repeated small-grid (`gridDim.x << num_SMs`) invocations of row-independent kernels nested inside a larger contiguous outer tile (`M_outer`).
2. Verify from kernel source/SASS that `blockIdx.x` indexes only independent rows with no inter-block synchronization, recurrent state, or cross-row reduction.
3. Lift host/wrapper row-count clamps (e.g., `rows <= 8`) so the unmodified kernel launches directly with `gridDim.x = M_outer` while retaining the small-M path for decode and tail tiles.
4. Re-profile immediately after the win: once the kernel family drops from `161 ms` to `26 ms`, further widening yields diminishing returns and the bottleneck has migrated elsewhere.

## Verification & Falsifier

- Compare `8 x M8` vs `1 x M64` on deterministic non-zero `BF16` inputs with real norm weights; assert bitwise equality (`max|Δ| == 0.0`) on both residual and normalized outputs.
- Confirm `nsys` launch count drops `8x` and `ncu` active SM utilization scales from `~6%` to `~50%` on a 128-SM GPU.
- Falsifier: if `gridDim.x` already exceeds `num_SMs` (full wave saturation) or if grouping forces an extra contiguous copy/transpose, launch coalescing will not yield a net win.

## Pitfalls

- Host wrapper guards (`assert(rows <= 8)`) often bottleneck kernels whose GPU body already handles arbitrary `gridDim.x`.
- Never group across recurrent/stateful operators (SSM/GDN recurrence or causal KV-write boundaries) where row `t+1` depends on row `t`.
- Isolated microbenchmarks can slightly under-predict e2e recovery when host launch overhead and inter-kernel synchronization bubbles are also removed, or over-predict if a downstream consumer can no longer overlap with the earlier sub-tiles.
