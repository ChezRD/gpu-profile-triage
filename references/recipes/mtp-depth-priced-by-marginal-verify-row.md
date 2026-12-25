---
id: mtp-depth-priced-by-marginal-verify-row
op: speculative.verify
technique: marginal-verify-row-depth-pricing
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (80-core) / sparse-MoE GPUs
regime: B=1 greedy multi-token speculative verification (depths 1-4, L=2..5 verify rows) on sparse MoE (128 experts, top-8) across 1K/10K/100K contexts
verdict: CONDITIONAL
effect: On sparse MoE, raising speculative depth 2 -> 3 adds +1.92/+2.09/+2.58 ms/cycle (+62% from ~4.3 newly routed experts/row) for only +7.7/+4.1/+6.8% tokens/cycle (missing 1.20/0.66/1.38 ms break-evens), regressing TPOT +4.2..+8.6% (depth 4: +21.8..+28.7%).
model-scope: sparse MoE decoders (and any speculative verifier whose GPU cost scales non-flatly with verify length L)
preconditions: Verification cycle is GPU-bound; marginal token acceptance decays sharply beyond depth 2; per-row verification cost is measured at full generation length across all target context lengths.
failure-modes: Forecasting marginal row cost from idealized bytes alone (+0.8 ms forecast vs +1.92 ms measured); mistaking host blocking on a 91%-busy GPU for host graph-build growth; comparing L=1 (different kernel set) against L>=2; tuning depth on short 128/256-token windows where early acceptance is inflated.
---

## Hardware & Mathematical Mechanism

Increasing speculative draft depth from `d` to `d + 1` adds one verify row (`L -> L + 1`) and one draft step per cycle. With `TPOT = T_cycle / E[tokens_per_cycle]`, deeper speculation pays strictly if and only if:

```text
Delta_T_cycle  <  T_cycle * (Delta_E[tokens_per_cycle] / E[tokens_per_cycle])
```

On dense models in the memory-bandwidth-bound decode regime, `T_verify(L)` stays nearly flat across small `L` because all rows share the same weight reads. On **sparse MoE** (`128` experts, `top-8`), this assumption breaks down completely: each added verify row independently activates `~4.3` *new distinct experts* per layer, directly increasing weight-matrix DRAM bytes streamed per cycle.

Measured decomposition for `depth 2 -> 3` (`L = 3 -> 4`) on an 80-core unified-memory GPU at full `1024`-token output length:

| Context | Added Cycle Cost (`Delta_T`) | Token Gain (`Delta_E[tok]`) | Break-Even Budget | Net TPOT Change (`d=3` / `d=4`) |
| --- | ---: | ---: | ---: | ---: |
| `1K` | `+1.92 ms` | `+7.7%` (from `~1.78`) | `1.20 ms` | `+4.2%` / `+21.8%` slower |
| `10K` | `+2.09 ms` | `+4.1%` | `0.66 ms` | `+8.6%` / `+28.7%` slower |
| `100K` | `+2.58 ms` | `+6.8%` | `1.38 ms` | `+5.4%` / `+27.4%` slower |

GPU busy breakdown of the `+1.75 ms` GPU delta at `1K` (host graph stayed completely flat at `1,642` primitives and `2.14 / 2.18 / 2.14 ms` build time for `L = 2, 3, 4`):
- **Sparse MoE experts:** `+1.02 ms` (`62%` of added GPU time; `~4.3` newly routed experts/row)
- **Wide input projection GEMV:** `+0.23 ms`
- **Attention over shared KV:** `+0.17 ms` (per-row arithmetic)
- **Extra draft Markov step:** `+0.11 ms` (`+8.4` dispatches/cycle)
- **Dense GEMV:** `+0.06 ms`

## Actionable Rule

1. Price every speculative depth increment using the exact break-even inequality (`Delta_T_cycle < T_cycle * rel_token_gain`) measured at **full generation length** (`>= 1024` tokens) across short, mid, and long contexts.
2. When the drafter's first `s` proposals do not depend on requested depth `d`, compute `E[tokens]` for all depths `< d` offline from depth `d`'s acceptance histogram as a zero-GPU pre-screen.
3. Separate host graph construction from async GPU submission waits (`eval` of a prebuilt graph on an idle GPU: `+1.65..1.77 ms/row` at `1K`, `+2.25..2.65 ms/row` at `100K`) so host-blocking on a `91%`-busy GPU is never misdiagnosed as host dispatch scaling.
4. Prefer dynamic depth control driven by a running acceptance-rate estimator rather than static context-offset thresholds.

## Verification & Falsifier

- Count submitted GPU primitives at `L` vs `L + 1` and measure idle-GPU prebuilt graph eval time per row to separate dispatch growth from pure GPU byte/compute growth.
- Verify identical generated token sequences across all depths `1..4` under greedy exact verification.
- Falsifier: depth `d + 1` becomes a win only if either (a) marginal verify-row GPU cost drops below break-even (e.g., dense models or high-MLP expert deduplication recovering `> 0.4 ms`), or (b) depth-3 acceptance jumps by `>= 12%`.

## Pitfalls

- Do not extrapolate `L = 1` to `L >= 2` when estimating marginal row cost: `L = 1` often dispatches a completely different single-row GEMV kernel family (`12.10 / 17.04 ms` vs `12.73 / 16.63 ms` for `L = 2`).
- Naive expert deduplication that serializes expert reads across rows can destroy memory-level parallelism and *regress* cycle time (`6.36 -> 9.21 ms/cycle`).
- Measuring acceptance on short `128-256`-token windows overstates early-sequence acceptance and systematically biases optimal depth too high.
