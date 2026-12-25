---
id: qwen3-token-lookahead-kv-presizing
op: e2e.pipeline
technique: kv-presizing-and-single-token-async-lookahead
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU (M4, BF16; generalizes to lazy-graph unified-memory runtimes)
regime: autoregressive decode, B=1, 1K / 4K / 16K context with chunked prefill (4096-token chunks)
verdict: CONDITIONAL
effect: Presizing request-owned KV caches to rounded capacity steps, prefilling in 4096-token cache-only chunks, and asynchronously evaluating only the single lookahead token (without evaluating separate KV views that break buffer donation) reduced screening TPOT at 1K/4K/16K from 15.90/19.81/34.96 ms to 14.73/18.80/33.70 ms (bit-exact across 18 paired requests) and suite TPOT 70.75 -> 67.51 ms.
model-scope: dense GQA / MHA autoregressive decoders on lazy-graph runtimes
preconditions: request-owned KV cache allocated upfront to a rounded capacity step within TTFT budget; prefill writes 4096-token chunks with strict written-prefix visibility; lazy-graph runtime supports in-place buffer donation when reference counts equal 1
failure-modes: explicitly evaluating separate KV cache views alongside the next token (increments tensor refcount and disables in-place backing-buffer donation, triggering hidden full-cache copies); over-allocating KV capacity beyond physical unified memory; promoting short-window screening gains without verifying full-range semantic correctness
---

## Hardware & Mathematical Mechanism

Three interacting runtime bottlenecks slow long-context decode on lazy-graph unified-memory GPUs:

1. **Mid-decode KV reallocation:** Growing KV buffers incrementally during generation forces repeated `alloc + memcpy` of the entire historical KV cache. Pre-allocating each request's KV cache to a rounded capacity step upfront pays allocation cost once inside TTFT and keeps device addresses stable across decode.
2. **Host-sync pipeline bubbles:** Waiting for step $t$'s scalar token drain before submitting step $t+1$ leaves the GPU idle during host round-trips. Prefilling in 4,096-token cache-only chunks and issuing an asynchronous submit (`1-token lookahead`) on step $t+1$ before draining step $t$ keeps the GPU command queue continuously fed.
3. **In-place buffer donation vs. extra view evaluation:** Lazy-graph runtimes mutate a KV buffer in place (buffer donation) only when no second live reference observes the pre-update tensor. Explicitly adding separate KV slice views to the `async_eval` target list retains extra references to the backing buffer, **silently disabling donation** and forcing full-buffer copies per token. Evaluating only the single next-token output lets the dependency graph update KV buffers in place through single-reference ownership.

Measured screening TPOT (B=1, 128 decode tokens, bit-exact across 18 paired requests):

| Context length | Baseline TPOT (ms) | Presized + 1-token lookahead (ms) | Delta |
|---|---:|---:|---:|
| 1K | 15.904 | **14.730** | -7.38% |
| 4K | 19.813 | **18.797** | -5.13% |
| 16K | 34.959 | **33.700** | -3.60% |

Composed suite TPOT improved `70.747 -> 67.509 ms` (`-4.58%`), though full end-to-end semantic qualification remains required before shipping across all context lengths.

## Actionable Rule

1. Pre-allocate request-owned KV tensors to rounded capacity buckets at request start (keeping initial allocation inside TTFT and exposing only the written prefix `[0:pos]` to attention).
2. Process long prompts in 4,096-token cache-only chunks, materializing logits only on the final token chunk.
3. Schedule 1-token asynchronous lookahead by submitting **only the next-token dependency** (`async_eval(next_token)`), never separate intermediate KV cache views, so the runtime preserves in-place backing-buffer donation.

## Verification & Falsifier

- Assert 100% bit-exact token output across paired requests at 1K, 4K, and 16K context, and verify full end-to-end semantic/generation quality across the entire declared context range.
- Profile allocator bytes allocated per decode token: with buffer donation intact, per-token KV allocation must be **0 B**; any allocation scaling with `context_len` proves a live KV view broke donation.
- Falsifier: if pre-allocating rounded KV capacity increases TTFT by more than decode savings on short-output requests, tighten the capacity rounding granularity.

## Pitfalls

- Including KV cache arrays explicitly in the per-token evaluation list alongside `next_token`, which breaks single-owner buffer donation and silently triggers $O(\text{context})$ copies every step.
- Exposing unwritten trailing rows of the presized KV buffer to attention masks or prefix-cache snapshots instead of strictly slicing to the written prefix length.
- Treating narrow-context screening speedups as sufficient qualification without running full multi-context semantic and memory-cap verification.
