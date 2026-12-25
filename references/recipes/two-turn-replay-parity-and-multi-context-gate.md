---
id: two-turn-replay-parity-and-multi-context-gate
op: e2e.verification
technique: multi-turn-state-boundary-and-context-matrix-gating
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic)
regime: autoregressive decode across stateful multi-turn boundaries and short/mid/long context lengths (4K, 16K, 64K+)
verdict: WIN
effect: Enforcing exact two-turn replay across a KV/recurrent-state snapshot boundary catches 1-token off-by-one boundary defects that pass Turn 1 100%, while multi-context sweeps prevent short-context threshold tuning from regressing long contexts.
model-scope: any autoregressive decoder with KV cache or recurrent state (GQA, MQA, MLA, SSM/GDN)
preconditions: Deterministic greedy decoding (or fixed RNG seed) with inspectable KV cache / recurrent state persistence between turns and benchmark coverage across multiple context lengths.
failure-modes: Single-turn testing misses state-commit off-by-one bugs; optimizing tile/split-K thresholds at 4K context silently degrades 16K/64K throughput or memory residency.
---

## Hardware & Mathematical Mechanism

Two structural failure classes escape single-turn, single-context validation:

1. **Multi-turn state-boundary asymmetry:** During Turn 1, inference starts from empty KV caches and zeroed recurrent states. Off-by-one position index bugs, stale RoPE offsets, overwritten tail KV slots, or un-flushed recurrent-state snapshots often produce 100% identical outputs on Turn 1—then corrupt Turn 2 immediately upon resuming from the persisted cache/state boundary (`pos_offset = len(turn_1)`).
2. **Context-dependent roofline regime shifts:** As sequence length `L` scales from `4K -> 16K -> 64K`:
   - Attention transitions from compute/launch-bound to KV-cache DRAM-bandwidth-bound (`Bytes_KV ~ L`).
   - L2 cache hit rates drop sharply once active KV + recurrent state exceeds L2 capacity.
   - Split-K / flash-decode partition counts tuned for `L = 4K` either under-fill SMs at `4K` or explode reduction overhead at `64K`.

A configuration is only Pareto-valid if it preserves exact numerical parity across state boundaries and avoids regressions across the full context spectrum.

## Actionable Rule

1. Always validate stateful decode kernels with a **two-turn replay test** containing an explicit cache/recurrent-state continuation boundary (`Turn 1 == exact` AND `Turn 2 == exact` against reference).
2. Gate every default kernel heuristic (split-K factors, tile sizes, prefetch depths, quantization switches) across a **multi-context matrix** spanning short (`4K`), mid (`16K`), and long (`64K+`) sequences.
3. Reject any candidate that fails Turn 2 parity or regresses any single context point in the matrix unless explicitly scoped to a shape-dispatched regime.

## Verification & Falsifier

- Compare token trajectories and final logits across Turn 1 and Turn 2 with a forced cache/snapshot boundary against an unoptimized FP32/FP64 reference; assert zero divergence on both turns.
- Record steady-state latency and `ncu` L2/DRAM counters at `4K`, `16K`, and `64K` under locked GPU clocks.
- Falsifier: a candidate that matches Turn 1 bit-for-bit yet diverges on token 1 of Turn 2 has a state-commit, RoPE-offset, or cache-indexing defect.

## Pitfalls

- Prefix-cache hits can mask Turn 2 bugs if the test accidentally recomputes the full prompt from scratch instead of resuming from the persisted KV/state buffers.
- Benchmarking only at `4K` hides L2 thrashing and split-K reduction overhead that dominate long-context serving.
