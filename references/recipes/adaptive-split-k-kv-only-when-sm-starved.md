---
id: adaptive-split-k-kv-only-when-sm-starved
op: attention.decode
technique: adaptive-split-k-kv-occupancy-gating
bottleneck: occupancy
hardware: NVIDIA GPU (CUDA, sm_61-sm_121)
regime: decode attention and small-M reductions where natural grid size can fall below SM count
verdict: CONDITIONAL
effect: Enables deterministic 2-stage Split-K/Split-KV strictly when natural grid < SM count (waves_per_sm < 1.0), restoring full SM utilization without imposing a second reduction launch when already saturated.
model-scope: any
preconditions: natural output-parallel CTA count (e.g., B * H_q or tile count) < SM count; sufficient scratch memory for partial accumulators and log-sum-exp states
failure-modes: unconditionally enabling Split-K/Split-KV when grid >= SM count adds global partial write/read traffic and a second kernel launch that degrades latency; using atomic reductions (`ATOM`/`RED`) breaks bit-exact determinism across runs
---

## Hardware & Mathematical Mechanism

For a GPU with $N_{\text{SM}}$ streaming multiprocessors, an attention or GEMV kernel launching $G_0$ output-parallel CTAs achieves wave utilization:

$$\text{waves}_{\text{SM}} = \frac{G_0}{N_{\text{SM}}}$$

- **SM-starved regime ($G_0 < N_{\text{SM}}$):** A fraction $1 - G_0 / N_{\text{SM}}$ of SMs sit idle, leaving DRAM bandwidth unexploited because too few concurrent memory requests are in flight. Partitioning the reduction axis (KV sequence length or $K$) into $S$ splits increases grid size to $G = G_0 \cdot S$, exposing parallelism across all SMs.
- **Saturated regime ($G_0 \ge N_{\text{SM}}$):** SMs are already occupied. Splitting adds $O(S)$ global partial-accumulator stores, a barrier/second kernel launch, and $O(S)$ global loads during reduction, strictly increasing latency and memory traffic.
- **Tail-wave quantization:** If $G_0 \cdot S$ is not aligned to $N_{\text{SM}}$ (or active CTAs per SM $\times N_{\text{SM}}$), a partial trailing wave executes at full single-wave latency with low utilization.
- **Determinism:** Online softmax / partial dot-product combination via a deterministic 2-stage reduction kernel over fixed split order guarantees zero `ATOM`/`RED` instructions and bit-exact repeatability across runs.

## Actionable Rule

1. Compute natural grid size $G_0$ at dispatch time. Set $S = 1$ (single-pass kernel, zero split overhead) whenever $G_0 \ge N_{\text{SM}}$.
2. When $G_0 < N_{\text{SM}}$, choose $S$ so that $G_0 \cdot S$ equals an integer multiple of $N_{\text{SM}}$ (bounded by minimum work per split so split overhead stays below memory latency hiding gains).
3. Implement stage-2 combination as a deterministic tree/sequential reduction over split indices (`0 ATOM/RED` instructions) using a ping-pong or dedicated partial buffer.

## Verification & Falsifier

- Profile with `ncu`: confirm `waves_per_sm >= 1.0` when split is active and verify DRAM throughput rises relative to $S=1$ in the SM-starved shape.
- Inspect SASS via `cuobjdump`/`nvdisasm`: verify zero `ATOM`/`RED` instructions in both stages.
- Run repeated-execution determinism checks (bit-exact output across repeated invocations) and compare against $S=1$ at the $G_0 = N_{\text{SM}}$ boundary to confirm no regression.

## Pitfalls

- Excessive split count $S$ on short KV caches makes each split launch-overhead- and reduction-bound, reducing net bandwidth efficiency.
- Choosing $S$ without checking `max_active_blocks_per_sm * sm_count` can still create severe tail-wave imbalance when occupancy is $>1$ CTA/SM. See companion recipes `split-kv-makespan-heuristic-and-warp-parallel-merge` (proving `waves in [0.5, 1.0)` such as `32/34` SMs must stay at `S=1` under the `6/5` makespan gate) and `sub-4bit-sm-starved-tile-and-splitk-balance` (for GEMM `grid < sm_count * max_ctas_per_sm` Split-K vs `BN/2`).
- Reusing the same buffer for stage-1 partials and final output without synchronization or separation corrupts results on multi-stage pipelines.
