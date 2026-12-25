---
id: speculative-attention-arithmetic-changes-cycle-count
op: attention.decode
technique: kernel-substitution
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (16 GiB)
regime: BF16 single-sequence (B=1) hidden-tap-conditioned speculative decoding (7 proposals / 8 verification rows)
verdict: CONDITIONAL
effect: Replacing 84 attention GEMMs with native vector SDPA at verification width 8 cut per-call verification latency (70.98 -> 68.98 ms/call) and passed teacher-forced language parity (430/433), yet BF16 rounding differences at widths 5..8 perturbed hidden taps fed to the drafter—increasing verification cycles (9 -> 11) and slowing sensitive requests by +15.8% (1,015.8 -> 1,176.4 ms).
model-scope: speculative decoder whose drafter conditions on target intermediate hidden-state taps
preconditions: attention kernel substitution alters floating-point reduction order / BF16 rounding; drafter proposal distribution consumes target hidden taps; end-to-end evaluation tracks per-request cycle counts, accepted proposals, and output lengths
failure-modes: inferring end-to-end speedup from lower average per-call attention latency when extra verify cycles increase total wall time; allowing natural-EOS output-length shrinkage (e.g., 18 -> 7 tokens, 5 -> 2 cycles) to mask per-case latency regressions in aggregate averages; trusting teacher-forced parity to guarantee unchanged speculative acceptance trajectories
---

## Hardware & Mathematical Mechanism
In hidden-tap-conditioned speculative decoding, total request latency is the product of **cycle count** and **per-cycle latency**:
$$T_{\text{request}} = N_{\text{cycles}} \cdot \bar{t}_{\text{cycle}} \approx \frac{L_{\text{out}}}{\mathbb{E}[\alpha(\text{taps})]} \cdot \left( t_{\text{draft}} + t_{\text{verify}} \right)$$
Even when a faster attention kernel reduces $\bar{t}_{\text{verify}}$, changing the floating-point reduction order in BF16 introduces 1-ULP perturbations in target intermediate hidden taps $h_\ell$. Those taps feed directly into the drafter's next-round proposal logits, shifting speculative acceptance $\alpha(\text{taps})$ and discrete EOS termination points.

Empirical breakdown on a width-8 verification consumer (replacing 84 attention GEMMs with 84 vector SDPA dispatches):
- **Width-dependent numerical divergence:** Verification widths `1..4` preserved exact equality on all 86 arrays; widths `5..8` altered 84 arrays (including hidden taps and logits) while still passing teacher-forced accuracy (`430/433`, `EN 262/262`, `ZH 168/171`).
- **Per-call faster, per-request slower:** On a sensitive code-review prompt, mean verify latency *fell* `70.98 -> 68.98 ms/call` (`-2.8%`), yet accepted proposals dropped `11 -> 8`, verification calls jumped `9 -> 11`, inclusive verify wall climbed `638.78 -> 758.82 ms`, and total request wall regressed `1,015.84 -> 1,176.45 ms` (`+15.8%`).
- **Aggregate masking by EOS length drift:** Overall aggregate wall time appeared to drop (`1,097.7 -> 1,056.0 ms` and `1,099.6 -> 1,059.5 ms`), largely because a retrieval-table prompt terminated earlier (`18 -> 7` output tokens, `5 -> 2` verify cycles)—an output-length artifact rather than a fixed-output kernel speedup.

## Actionable Rule
1. Whenever substituting an attention or projection kernel inside a tap-conditioned speculative decoder, log per-case `(output_tokens, proposals, accepted_tokens, verify_cycles, total_wall_ms)` alongside aggregate latency.
2. Enforce a per-case latency regression guard (e.g., `<= 1.03x`) in addition to aggregate throughput so early-EOS shrinkage on one prompt cannot hide a cycle-count blowup on another.
3. Separate fixed-token / teacher-forced microbenchmarks from free-running speculative benchmarks; require both reduced per-call kernel time and non-degraded acceptance/cycle stability before promotion.

## Verification & Falsifier
- Diff hidden taps, logits, and KV prefixes across all verification widths (`1..K+1`) to identify the exact width threshold where reduction arithmetic diverges.
- Audit every prompt where `N_cycles` or `L_out` shifts between baseline and candidate; compute normalized latency per generated token and per verification cycle independently.

## Pitfalls
- Declaring a kernel substitution a win because average `ms/call` dropped while `N_cycles` increased enough to raise total wall time.
- Accepting an aggregate wall-time improvement driven by shorter free-running outputs (`18 -> 7` tokens) rather than faster execution per token.
