---
id: mlx-token-lookahead-presized-kv
op: e2e.pipeline
technique: presized-kv-chunked-prefill-and-single-token-async-lookahead
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU (M1-M5)
regime: decode, batch=1, 1K/4K/16K contexts under a lazy GPU graph runtime
verdict: CONDITIONAL
effect: Pre-sizing request-owned KV caches, chunking prefill into 4096-token cache-only blocks, and pipelining 1-token async lookahead cuts 1K/4K/16K decode TPOT from 15.90/19.81/34.96 ms to 14.73/18.80/33.70 ms with exact 128-token outputs, provided backing-buffer donation and full semantic contracts hold.
model-scope: dense GQA decoder
preconditions: Request-owned KV cache pre-allocated to a rounded capacity step inside TTFT, 4096-token cache-only prefill chunks exposing only written rows, and lazy async evaluation triggered strictly on the single next-token scalar tensor.
failure-modes: Evaluating separate KV-slice views alongside the next token breaks in-place backing-buffer donation and triggers full KV copies; treating isolated numeric screening speedups as sufficient without verifying end-to-end semantic and memory-ownership contracts.
---

## Hardware & Mathematical Mechanism
In lazy unified-memory GPU runtimes, batch-1 autoregressive decode suffers two avoidable overheads: repeated KV-cache reallocation/concatenation as sequence length grows, and CPU-GPU pipeline bubbles between host token sampling and submitting the next decode step.

Three coordinated pipeline mechanisms remove both stalls:
1. **Upfront pre-sized KV buffer:** Pre-allocating the request's KV cache to a rounded step size absorbs allocation latency inside TTFT and allows every decode step to write new `(K, V)` slices in place instead of copying the growing history buffer.
2. **4096-token cache-only prefill chunks:** Bounding prefill chunk width caps peak attention scratch memory while advancing KV writes cleanly and exposing only the valid written row range `[0, pos)` to downstream attention.
3. **Single-token asynchronous lookahead (`depth = 1`):** Launching asynchronous evaluation of step `t + 1` before reading step `t`'s sampled token ID onto the host overlaps CPU host encoding with GPU execution, eliminating inter-token queue bubbles. Crucially, the async evaluation target must be **only the next-token tensor** (which pulls KV updates transitively as dependencies). Explicitly adding KV-slice views to the evaluation root retains extra references to the KV tensor and **prevents in-place backing-buffer donation**, silently forcing expensive full-cache copies.

Observed decode TPOT reduction across 18 paired requests (all 128 tokens exact):
- `1K` context: `15.904 -> 14.730 ms` (`-7.4%`)
- `4K` context: `19.813 -> 18.797 ms` (`-5.1%`)
- `16K` context: `34.959 -> 33.700 ms` (`-3.6%`)
- Composed long-context suite: `70.747 -> 67.509 ms` (`-4.6%`).

## Actionable Rule
1. Pre-allocate request-owned KV tensors to a rounded capacity step during TTFT setup and expose only the valid `[0, written_len)` slice to attention kernels.
2. Chunk long prefills into `4096`-token cache-only passes before computing final-token logits.
3. Pipeline decode with 1-token asynchronous lookahead targeting **only** the next-token scalar/logits dependency; never pass live KV view handles as explicit async-eval roots so in-place buffer donation stays active.
4. Keep allocation accounting inside TTFT and validate full end-to-end request lifecycle/semantic invariants (reset, rollback, EOS stop-token timing) before promoting beyond screening.

## Verification & Falsifier
- **Buffer-donation & peak-memory check:** Profile per-step GPU allocation counts and peak unified memory across 1K–16K decode; confirm zero per-token KV reallocations/copies during decode.
- **Exactness & EOS lifecycle check:** Verify 100% bit/token-exact 128-token trajectories across paired requests AND validate exact stop-condition semantics when 1-token lookahead speculatively queues an extra step past EOS.

## Pitfalls
- **Broken buffer donation:** Evaluating `(next_token, kv_cache)` instead of `(next_token)` looks benign in code but creates a second live reference to the KV buffer, disabling in-place update donation and regressing long-context TPOT.
- **Screening != end-to-end qualification:** Passing isolated numeric parity and TPOT screening does not prove end-to-end semantic compliance (e.g., lookahead off-by-one cache advancement on EOS or stream cancellation); always audit full request semantics.
