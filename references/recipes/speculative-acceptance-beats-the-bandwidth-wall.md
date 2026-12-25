---
id: speculative-acceptance-beats-the-bandwidth-wall
op: speculative.verify
technique: multi-token-weight-read-amortization
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (16 GiB) / memory-bandwidth-bound decode GPUs
regime: B=1 greedy autoregressive decode with short speculative proposal blocks (K=3)
verdict: CONDITIONAL
effect: Amortizing a single DRAM weight sweep across a 3-token speculative proposal block cut B=1 decode latency from 52.52 to 33.01 ms/token (1.59x), demonstrating how verified multi-token acceptance breaks the single-token memory-bandwidth wall.
model-scope: dense autoregressive decoders in memory-bandwidth-bound B=1 decode
preconditions: B=1 decode is strictly DRAM weight-bandwidth-bound (`M = 1` far below the GPU arithmetic-intensity ridge point); verifying `L = K + 1` tokens in parallel reuses the same weight read with near-constant latency; expected accepted tokens per cycle exceeds `(T_draft + T_verify(L) + T_rollback) / T_decode(1)`.
failure-modes: Extrapolating speedup to workloads with lower acceptance rates; applying to sparse MoE models where each added verify token activates additional distinct experts (breaking flat weight-read amortization); omitting draft and KV-rollback time from latency accounting.
---

## Hardware & Mathematical Mechanism

At `B = 1` (`M = 1`), dense transformer decode has arithmetic intensity `I ~ 2 FLOPs / weight_byte`, orders of magnitude below modern GPU compute-to-bandwidth ridge points (`I_ridge ~ 100-400 FLOPs/byte`). Consequently, verifying a small block of `L = K + 1` tokens in parallel reads the **exact same model weights once** from DRAM while utilizing previously idle matrix units:

```text
T_decode(1)   ~=  Bytes_weights / BW_DRAM
T_verify(L)   ~=  Bytes_weights / BW_DRAM + O(L * KV_read)   [nearly flat for small L on dense models]
TPOT_spec      =  (T_draft(K) + T_verify(K + 1) + T_rollback) / E[accepted_tokens]
```

Whenever `E[accepted_tokens]` per weight sweep exceeds `T_cycle / T_decode(1)`, effective decode throughput breaks cleanly past the single-token `Bytes_weights / BW_DRAM` ceiling. On a 16 GiB unified-memory GPU, verifying a `K = 3` proposal block cut end-to-end latency from `52.52` to `33.01 ms/token` (`1.59x`).

## Actionable Rule

1. Choose speculative verification width `L = K + 1` by maximizing `E[accepted_tokens(K)] / (T_draft(K) + T_verify(K + 1) + T_rollback)` on the target model and workload distribution.
2. Always include drafting time, verification time, and rejection KV-rollback overhead in total cycle time—never price verification alone.
3. Re-measure acceptance and `T_verify(L)` whenever changing domain, context length, or model sparsity (dense vs MoE).

## Verification & Falsifier

- Measure `E[accepted_tokens]`, `T_draft`, `T_verify(L)`, `T_rollback`, and full request wall-clock `ms/token` against unassisted `M = 1` decode while verifying exact greedy token equivalence (or lossless rejection-sampling distribution).
- Falsifier: if `T_verify(K + 1)` grows steeply with `K` (e.g., sparse MoE routing new experts per token, or long-context KV reads dominating over weights) or `E[accepted_tokens]` drops near `1.0`, multi-token verification loses its bandwidth-amortization advantage.

## Pitfalls

- Do not extrapolate a recorded speedup (`52.52 -> 33.01 ms/tok`) to a different prompt domain or drafter quality; acceptance distribution shifts dramatically across code, math, and open prose.
- Verifying too wide a block (`L` approaching `I_ridge`) transitions GEMMs from bandwidth-bound to compute-bound and wastes compute on rejected suffix tokens.
