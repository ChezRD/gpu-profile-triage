---
id: decode-attention-context-bucket-graph
op: attention.decode
technique: context-bucketed-decode-graph-capture
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: continuous-batch decode (B < 64) where live sequence length is much shorter than allocated max_len
verdict: WIN
effect: Capturing whole-step decode graphs sliced to discrete context buckets (256/512/1024/max_len) cut B=16 decode step latency from 4.872 to 4.261 ms (-0.611 ms/step) and raised pooled throughput from 2511.4 to 2741.7 tok/s (+9.17%) with 100% bit-exact outputs across mid-stream bucket transitions.
model-scope: dense GQA decoders with static-shape KV-cache decode graphs
preconditions: Decode SDPA scans the full allocated max_len KV buffer behind a causal mask; live batch max position is much smaller than max_len and tracked on host; all bucket graphs share the same persistent KV tensors starting at position 0; decode step is GPU-bound.
failure-modes: Dispatching a bucket with bucket_len <= max(live_pos) causes out-of-bounds KV writes or device asserts; workloads near max_len fall back to the full graph (zero gain); each bucket increases boot capture time and graph-pool memory roughly linearly; assuming batch-size bucketing shares the same bit-exactness guarantee fails when GEMM tile shapes change.
---

## Hardware & Mathematical Mechanism

When a static decode graph reads the full allocated `max_len` KV cache behind a causal mask while the actual maximum live position across the batch is $L_{\text{live}} \ll L_{\max}$, attention wastes a fraction:

$$W_{\text{waste}} \approx 1 - \frac{L_{\text{live}}}{L_{\max}}$$

of its KV-cache memory bandwidth and softmax work on masked-out positions that contribute strictly `0` to $\text{softmax}(Q K^\top / \sqrt{d_k}) V$.

Capturing a small set of whole-step decode graphs at discrete context buckets (e.g., `256, 512, 1024, max_len`)—each referencing sliced views `K[:, :bucket_len]`, `V[:, :bucket_len]`, and `key_pos[:bucket_len]` over the **exact same** persistent KV storage from index `0`—eliminates the wasted KV scan without changing kernel math. Because every masked position $j \ge \text{bucket\_len}$ has zero softmax weight, slicing is **algebraically bit-exact** (verified across `1920/1920` emitted tokens including mid-generation `256 -> 512` transitions).

### Context Bucketing vs Batch Bucketing (Distinct Numerical Contracts)

Bit-exactness of **context** slicing does **not** generalize to **batch-size** bucketing. Replacing a padded 109-row decode graph with an exact 108-row graph on a tensor-parallel (TP2) decoder altered generated tokens, because changing $M$ from `109` to `108` changes GEMM tile partitioning and floating-point accumulation order. Context buckets preserve exact GEMM shapes and alter only zero-weight masked attention tails.

## Actionable Rule

1. Capture whole-step decode graphs for a geometric ladder of context buckets (e.g., `256, 512, 1024, ..., max_len`) backed by shared persistent KV buffers starting at offset `0`.
2. Dispatch each decode step to the smallest bucket satisfying the strict invariant `bucket_len > max(live_pos)` across all active rows in the batch.
3. Measure attention speedup via GPU event timing **inside** the warm captured graph, never from isolated eager microprobes.
4. Validate any **batch-size** bucket addition independently against full numerical/token parity gates at that exact batch size.

## Verification & Falsifier

- Measure warm captured-graph GPU step time across buckets (`ncu`/`nsys` or CUDA events) and confirm `delta_step_ms` scales with `1 - bucket_len / max_len` (isolated eager probes under-report due to fixed launch latency: `-0.23 ms` eager vs `-0.61 ms` true under-graph).
- Verify bit-exact token parity against the full-`max_len` graph across sequences that explicitly cross bucket boundaries (e.g., position `255 -> 256 -> 257`).
- Run `compute-sanitizer --tool memcheck` across bucket transitions to verify zero out-of-bounds KV accesses.

## Pitfalls

- Checking `bucket_len >= max(live_pos)` instead of strict `bucket_len > max(live_pos)` causes an off-by-one out-of-bounds KV write when appending the next token.
- Adding too many fine-grained context buckets inflates startup capture time and device graph-pool VRAM with diminishing bandwidth returns.
- Assuming a newly added exact batch-size bucket is bit-identical to a padded batch bucket can silently break output determinism.
