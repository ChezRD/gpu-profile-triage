---
id: prompt-lookup-speculation-acceptance-floor
op: speculative.prompt_lookup
technique: ngram-prompt-lookup-speculation
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU (M1-M5) / general decode GPUs
regime: single-request B=1 greedy document continuation across 1K, 4K, and 16K contexts
verdict: ANTI
effect: Prompt n-gram lookup on greedy document continuation yields only 1.085, 1.103, and 1.280 effective tokens per target forward at 1K, 4K, and 16K contexts—too low to amortize multi-token verification, lookup, and KV rollback overhead.
model-scope: any autoregressive decoder using training-free prompt-lookup (n-gram match) speculation
preconditions: Workload consists of general document continuation rather than verbatim copy-heavy editing/summarization; verification of `K+1` tokens plus lookup and KV rollback adds measurable per-step latency over `M=1` decode.
failure-modes: Assuming moderately repetitive text achieves high enough n-gram acceptance to beat standard M=1 decode; omitting lookup and KV-cache rollback overhead from cost-per-accepted-token accounting.
---

## Hardware & Mathematical Mechanism

Training-free prompt-lookup speculation drafts `K` continuation tokens by matching the recent suffix against earlier n-grams in the prompt/history, then verifies `K + 1` tokens in one target forward pass. Net decode latency improves only when effective accepted tokens per target forward `E[tau]` strictly exceeds the relative step-cost ratio:

```text
E[tau]  >  (T_lookup + T_verify(K + 1) + T_rollback) / T_decode(M = 1)
```

On single-request greedy document continuation, natural text repetition is rarely verbatim long enough to sustain high acceptance:

| Context Length | Effective Tokens / Forward (`E[tau]`) | Outcome vs Standard `M=1` Decode |
| --- | ---: | --- |
| `1K` | `1.085` | Below break-even floor (net slowdown / neutral) |
| `4K` | `1.103` | Below break-even floor |
| `16K` | `1.280` | Marginal; frequently erased by `T_verify(K+1)` + KV rollback |

Even modest per-step overheads (`10-25%` from wider verification attention/MoE routing, CPU n-gram search, and KV-state rollback on rejection) exceed a `1.085..1.280x` token-count yield.

## Actionable Rule

1. Do not enable prompt-lookup speculation by default on general document continuation or open-ended generation workloads.
2. Before deploying prompt lookup for a specific domain (e.g., code editing, structured extraction, RAG verbatim quoting), measure both `E[tau]` and full wall-clock `ms / accepted_token` (including n-gram lookup and KV rollback) across `1K / 4K / 16K` contexts against standard `M = 1` decode.
3. Gate prompt-lookup activation dynamically using an online acceptance-rate monitor that disables drafting whenever rolling `E[tau]` drops below the hardware's measured verification break-even floor.

## Verification & Falsifier

- Measure `E[tau] = total_accepted_tokens / total_target_forwards` alongside wall-clock `TPOT` (including host lookup and KV rollback) paired against unassisted `M = 1` decode on identical greedy outputs.
- Falsifier: this ANTI reverses only on highly verbatim copy-dominant workloads (e.g., diff patching, structured JSON/template copying) where `E[tau]` consistently clears `(T_lookup + T_verify(K+1) + T_rollback) / T_decode(1)` by a wide margin (typically `E[tau] >= 1.5..2.0+`).

## Pitfalls

- Counting only `T_verify(K+1)` without host n-gram scan time and KV/recurrent-state rollback overhead hides the true cost per accepted token.
- Benchmarking prompt lookup solely on synthetic copy-paste prompts dramatically overstates acceptance rates relative to real document continuation.
