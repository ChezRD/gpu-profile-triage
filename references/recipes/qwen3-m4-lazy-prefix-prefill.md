---
id: qwen3-m4-lazy-prefix-prefill
op: e2e.pipeline
technique: deferred-prefill-sync-to-first-token-boundary
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M4, BF16)
regime: single-chunk B=1 prefill (1 < prompt_len <= 513 at chunk size 512) feeding synchronized autoregressive decode
verdict: CONDITIONAL
effect: Submitting the single-chunk prefix command buffer asynchronously and deferring host synchronization to first-token top-1 completion reduced complete-answer latency slightly (214.81 -> 213.28 ms, ratio 0.9929, upper 95% CI 0.9982) with 100% identical answers, but remains tightly scoped to single-chunk prefixes.
model-scope: dense decoder running on a lazy-graph unified-memory GPU runtime
preconditions: fresh B=1 single-chunk prefix (1 < prompt_len <= 513 for chunk size 512); submitted prefix KV cache roots stay alive and referenced until first-token top-1 retirement or explicit exception/early-close drain
failure-modes: dropping references to asynchronous prefix KV roots before GPU completion causes premature buffer reclamation or corruption; failing to drain pending command buffers on exception or early session close leaks GPU work or races subsequent requests; equating kernel-level overlap with large end-to-end complete-answer speedup
---

## Hardware & Mathematical Mechanism

In a lazy-graph GPU runtime, eagerly synchronizing at the end of a single-chunk prompt prefill forces a host-device barrier (`sync_prefill`) before scheduling first-token logit evaluation and argmax (`sync_top1`), inserting two round-trip host waits back-to-back:

$$t_{\text{eager}} = t_{\text{submit,prefill}} + t_{\text{wait,prefill}} + t_{\text{host,glue}} + t_{\text{submit,top1}} + t_{\text{wait,top1}}$$

When the entire prefix fits in one prefill chunk ($1 < T \le 513$ at chunk size 512), the prefill graph and the first-token selection step share a pure device-side data dependency (prefill logits -> top-1 index; prefill KV roots -> persistent cache). Submitting the prefix chunk asynchronously and deferring host synchronization to the inherited `top1` boundary merges the two barriers into one:

$$t_{\text{deferred}} = t_{\text{submit,prefill+top1}} + t_{\text{wait,combined}}$$

Because the prefill compute dominates at ~213 ms, eliminating one host-sync boundary yields a modest but real end-to-end gain (**214.81 -> 213.28 ms**, **-0.71%**, ratio 0.9929, upper 95% CI 0.9982) while keeping outputs 100% bit-identical.

## Actionable Rule

1. Restrict deferred prefix synchronization strictly to verified fresh single-chunk $B=1$ prefixes ($1 < T \le \text{chunk\_size} + 1$); keep multi-chunk prefills on the standard chunked-drain schedule so intermediate memory does not accumulate unboundedly.
2. Retain explicit ownership references to all submitted prefix KV cache roots until the first-token boundary materializes logits, retires the scalar token ID, and synchronizes.
3. Implement deterministic drain/synchronization in explicit `close()` and exception-unwind paths so aborted sessions never leave dangling asynchronous writes referencing freed KV slots.

## Verification & Falsifier

- Verify 100% identical generated outputs across all prompts and confirm TTFT/TPOT guardrails show no regressions.
- Measure **complete-answer end-to-end latency** (not kernel-overlap time alone) with confidence intervals; confirm the upper 95% CI stays $< 1.0$.
- Exercise error/early-cancellation paths to confirm asynchronous prefix buffers drain cleanly without memory leaks or GPU faults.

## Pitfalls

- Extending deferred synchronization across multiple prefill chunks without bounded flush points increases peak unified-memory footprint by keeping multiple chunks' intermediates live simultaneously.
- Kernel-time overlap on a short host gap does not translate into large complete-answer gains when GPU compute dominates total runtime.
- Forgetting to include the KV cache roots alongside logits in the deferred evaluation root set causes prefix KV writes to be dropped or recomputed lazily during decode.
