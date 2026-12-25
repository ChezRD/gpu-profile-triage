---
id: length1-decode-optimizations-strand-the-speculative-verify
op: decode.speculative-verification
technique: multi-row-verify-envelope-and-depth-pricing
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: speculative decode verification, batch=1, greedy, verify widths L=2/4/8 (depths k=2/3/4/7) at 1k and 100k contexts
verdict: CONDITIONAL
effect: Stranded L=8 generic-path verification slows decode by 15.15% (1k) and 21.54% (100k) because L>1 misses length==1 decode optimizations and becomes GPU-bound (33.6 ms GPU vs 9.2 ms host); adding an L-row decode envelope and lowering depth to k=2 flips speculative decode to +4.35% (1k) and +17.93% (100k).
model-scope: MoE
preconditions: Single-token decode optimizations (compiled step envelopes, fused decode attention, M=1 quantized lanes) are gated on seq_len == 1, causing L = k + 1 speculative verification to fall back to a generic prefill path.
failure-modes: Pricing verify cost as equal to one decode step without measuring L-row forward latency; mistaking lazy submission wall time (which mixes host encode with GPU wait under auto-flushed command buffers) for pure host overhead; leaving single-command-buffer diagnostic flushing enabled in production; allowing L>1 kernels to diverge numerically from L=1.
---

## Hardware & Mathematical Mechanism
Speculative decoding improves decode latency if and only if:
`t_cycle = t_draft(k) + t_verify(L) < E[accepted_tokens] * t_step(1)` where `L = k + 1`.

Assuming `t_verify(L) ~= t_step(1)` fails whenever decode fast paths are guarded by `seq_len == 1` (or `M == 1`). An `L = 8` (`k = 7`) verify step bypasses the single-token envelope and lands on a generic prefill path: additive attention masks (`~10` extra ops/layer), sorted-MoE gathers, and zero-row KV concatenation copying `~0.4 GB/visit` across 8 full-attention visits at 100k context. At `1.98` (1k) and `2.26` (100k) accepted tokens/cycle (`t_step = 17.70 / 22.39 ms`), break-even required `t_cycle < 35.0 / 50.6 ms`, but stranded verification cost `40.4 / 59.7 ms` (`2.1–2.5x` a step), regressing TPOT by `-15.15%` (1k) and `-21.54%` (100k).

**Host-vs-GPU misattribution under lazy command-buffer batching:**
Porting the decode envelope to `L` rows (compiled `L`-row blocks, multi-row conv windows, fused attention without zero-row KV concat) cut graph primitives by `30%` (`5371 -> 3744`, vs `3197` for 1-step) yet reduced async submission wall time by only `3%` at 1k (`32.3 -> 31.4 ms`; `50.1 -> 43.3 ms` at 100k). Isolating host encoding from GPU execution via a single command buffer per evaluation revealed why:
- `L = 1` step: `6.8 ms` host encode / `16.8 ms` GPU execution.
- `L = 8` verify: `9.2 ms` host encode / `33.6 ms` GPU execution.

Because default command-buffer size limits flush mid-step, GPU execution wait leaks into host submission time and masquerades as host-dispatch overhead. In reality, `L = 8` verify is **GPU-bound**, and GPU cost rises with `L` (MoE expert streaming + KV traffic). Combining the `L`-row envelope with shallow draft depth `k = 2` (`L = 3`) cut marginal verify GPU cost and flipped TPOT from regression (`k = 7`: `-8.84% / -5.35%`) to net speedup (`k = 2`: `+4.35%` at 1k, `+17.93%` at 100k).

## Actionable Rule
1. Before integrating speculative decoding, audit every decode fast-path guard (`seq_len == 1`, `M == 1`, static compiled shape) and extend the fast envelope to `L = k + 1` rows—eliminating zero-row KV copies and generic masked-attention fallbacks.
2. Measure `t_verify(L)` vs `t_step(1)` on real KV lengths across `L in {2, 3, 4, 8}` and check against `E[accepted_tokens] * t_step(1)`.
3. Separate host-encoding latency from GPU execution time using a diagnostic single-command-buffer-per-eval pass: if host-bound, cut graph primitives; if GPU-bound, shrink draft depth `k` and optimize per-row bytes (expert routing/streaming and KV reads).
4. Enforce bit-exact or per-row kernel identity between `L = 1` and `L > 1` paths; path splits cause greedy token flips (`5–7 / 253` rows at top-2 gaps `0.0–0.58`) even with zero draft tokens.

## Verification & Falsifier
- **Break-even gate:** Measure `t_cycle / E[accepted_tokens]` vs `t_step(1)` across interleaved paired runs at both short (`1k`) and long (`100k`) contexts.
- **Host/GPU split diagnostic:** Run one-buffer-per-eval profiling after every verify change to verify whether remaining verify latency sits on the host encoder or the GPU timeline.
- **No-draft exactness test:** Feed ground-truth sequences through `L = 2, 4, 8` verification with no drafter and assert zero greedy logit/token mismatches against sequential `L = 1` decode.

## Pitfalls
- **Leaving one-buffer mode enabled:** Single-command-buffer flushing serializes host encoding and GPU execution, degrading production throughput; use strictly as a profiling diagnostic.
- **Assuming dense bandwidth rules apply to MoE:** Dense bandwidth-bound models amortize weights across `L` verify rows almost for free, whereas MoE models activate distinct experts per row so verify bytes scale strongly with `L`.
- **Optimizing primitives while GPU-bound:** Cutting 30% of host primitives saves `< 1 ms` when `33.6 ms` is GPU execution time.
