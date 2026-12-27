---
id: teacher-forced-tokens-do-not-freeze-stage-conditioning
op: e2e.pipeline
technique: matched-conditioning-boundary-attribution
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: batch-1 BF16 hierarchical autoregressive pipeline where a downstream stage consumes both forced discrete tokens and upstream continuous floating-point hidden states
verdict: CONDITIONAL
effect: In an audited hierarchical predictor frame, teacher forcing held discrete tokens and embeddings bit-exact while 1828/2048 upstream floating hidden values still differed across backends; replacing only that floating conditioning shifted top-1 agreement from 11/15 to 13/15, isolating upstream vs downstream error
model-scope: multi-stage hierarchical autoregressive models (e.g. codec/audio predictors conditioned on upstream transformer hidden states)
preconditions: downstream stage receives continuous floating-point state from an upstream stage alongside discrete tokens; exact input references and execution-context continuity can be captured without perturbing execution
failure-modes: assuming identical teacher-forced discrete tokens guarantee identical downstream inputs; using eager hooks to explain compiled-graph drift without first proving compiled == untapped eager == hooked eager; treating observer-induced perturbations as model bugs; substituting injected-reference conditioning results for real end-to-end acceptance
---

## Hardware & Mathematical Mechanism

Teacher forcing fixes a discrete token trajectory $y_{<t}$, but in hierarchical multi-stage architectures (where Stage 2 predicts sub-tokens conditioned on both forced token embeddings and a continuous hidden vector $h_{\text{up}} \in \mathbb{R}^{D}$ produced by Stage 1), two numerical backends can share identical discrete inputs and weights while feeding **different floating-point conditioning tensors** $h_{\text{up}}$ into Stage 2.

Measured boundary audit on a BF16 `B = 1` hierarchical predictor frame (`4096` BF16 conditioning elements = `2048` embedding + `2048` upstream hidden state):
- **Discrete tokens & embedding row:** `0 / 2048` differences (100% bit-exact).
- **Upstream continuous hidden row:** **`1828 / 2048`** BF16 values differed between backends.
- **Controlled swap:** Replacing **only** the `2048`-element upstream hidden row with the reference tensor (holding forced codes, embeddings, weights, and fresh per-frame cache contract fixed) raised downstream top-1 agreement from `11/15` to `13/15`, while `2` groups (`3` and `4`) still disagreed and all groups retained raw logit deltas. Thus upstream conditioning was a real contributor, but not the sole source of downstream divergence.

## Actionable Rule

To attribute accuracy drift cleanly across a multi-stage boundary:
1. **Non-intrusive capture:** Retain live references to actual stage inputs inside the boundary callback without forcing extra pre-compute materialization; export arrays only after request completion.
2. **Observer & replay continuity gates:** Verify that (a) the instrumented run reproduces the exact uninstrumented request output, and (b) replaying the compiled downstream function on captured inputs reproduces the exact frame output.
3. **Single-variable swap:** Replace **only** the continuous upstream conditioning tensor while keeping discrete codes, embeddings, parameters, and state-ownership contract (e.g. fresh per-frame cache vs persistent cache) unchanged; log all output groups including remaining failures.
4. **Eager-hook continuity gate:** Before using eager-mode hooks to diagnose a compiled-graph discrepancy, prove `untapped_eager == compiled` and `hooked_eager == untapped_eager`. Abort attribution if either continuity check fails.

## Verification & Falsifier

- Compare all `4096` conditioning elements bitwise between reference and candidate before declaring a "matched-input" Stage-2 error.
- Keep injected-reference conditioning strictly as a **diagnostic control** — real end-to-end acceptance must evaluate the candidate using its own actual upstream floating state.

## Pitfalls

- Replacing upstream conditioning can fix some token disagreements while introducing new ones on other frames; never extrapolate a single-frame swap into a whole-model fix.
- Resetting a KV/state cache during replay is valid only if the production stage contract owns a fresh cache per frame; resetting persistent cross-frame state invalidates the replay.
- Exact replay continuity validates the diagnostic harness, not model quality — it never replaces end-to-end teacher-forced or full-pipeline acceptance thresholds.
