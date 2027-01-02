---
id: semantic-review-catches-what-numeric-gate-passes
op: e2e.verification
technique: full-length-free-running-semantic-audit
bottleneck: accuracy-parity
hardware: GPU / NPU (architecture-agnostic)
regime: precision-, offset-, or schedule-changing optimizations on long-context free-running autoregressive generation
verdict: CONDITIONAL
effect: Four optimizations that passed short/teacher-forced numerical gates (including one with lower local RMS error) corrupted long free-running outputs (arithmetic totals, hallucinated facts, 8K financial figures), proving teacher-forced or short-cell numeric checks are insufficient alone.
model-scope: any autoregressive LLM evaluated via short or teacher-forced numerical gates while serving long free-running generation
preconditions: Optimization modifies quantization precision, KV/static buffer capacity, offset arithmetic, or generation scheduling; frozen full-length reference answers exist at production context lengths.
failure-modes: Equating teacher-forced top-1 agreement or lower local RMS error with long-horizon semantic preservation; testing only short contexts for changes that affect long-offset numerics; comparing solely against a frozen reference without checking internal factual consistency against the prompt.
---

## Hardware & Mathematical Mechanism

Teacher-forced gates and short-context `FP32`-oracle RMS checks measure **single-step or short-horizon local error**, whereas production inference runs **long free-running autoregressive rollouts**. In chaotic discrete-sampling trajectories, a rounding or scheduling shift that activates only at long positional offsets (`>= 4K-8K`) or after the first divergent token passes short numerical gates cleanly yet compounds into severe semantic corruption:

| Optimization Class | Local Numerical Gate Result | Long Free-Running Defect Caught |
| --- | --- | --- |
| NPU/coprocessor chunked prefill (`+8.2%` TTFT) | `1.0` gate agreement, negative controls reject | Arithmetic total drifted (`85.10 -> 84.10`), inconsistent with itemized categories |
| Token-only pipelined generation (`TPOT 70.75 -> 67.51 ms`) | Passed numerical gate | Inserted a fabricated factual assertion |
| Widened compiled static KV capacity (`4096 -> 8448`) | Passed short `FP32` cells | Altered `3/4` long streams and both multi-step task answers |
| Widened `INT8` quantization to initial attention (`K0/Q0`) | Passed short gate with **lower local RMS** | Corrupted `8K`-context financial numbers and appended unfinished corrections |

Crucially, even a **lower cumulative local RMS** does not guarantee downstream semantic stability when quantization redistributes attention mass at long offsets.

## Actionable Rule

1. Pair every precision-, capacity-, offset-, or schedule-changing optimization with a **full-length free-running semantic consistency check** at production context lengths (`4K`, `8K`, `16K+`) before investing in full performance sweeps.
2. Evaluate altered outputs both against frozen baseline answers AND for internal logical/arithmetic consistency with the source prompt (because baseline answers can themselves contain errors).
3. Whenever a long-horizon semantic defect appears, execute an exact off-switch control confirming the baseline reproduces the frozen original—isolating the candidate as the causal factor.

## Verification & Falsifier

- Run deterministic greedy generation across full production context and output lengths (`>= 1K-8K` context) comparing baseline vs candidate on arithmetic, extraction, and multi-step reasoning prompts.
- Confirm baseline control reproduces frozen reference outputs byte-for-byte.
- Falsifier: if a candidate passes teacher-forced top-1 / short-cell RMS gates yet alters factual values or internal consistency in long free-running rollouts, the short numeric gate has a blind spot and the candidate must be rejected until the long-offset numerical divergence is fixed.

## Pitfalls

- Retesting an unchanged failing optimization hoping variance clears the semantic defect wastes compute; only a causal numerical/schedule fix justifies re-evaluation.
- Short-context (`<= 512` token) validation completely misses RoPE/attention scaling and quantization drift that emerges at `4K-8K+` offsets.
