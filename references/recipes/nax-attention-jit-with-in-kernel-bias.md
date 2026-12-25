---
id: nax-attention-jit-with-in-kernel-bias
op: attention.prefill
technique: in-kernel-bias-sink-causal-attention
bottleneck: memory-bandwidth
hardware: Apple M5 Ultra (80-core unified-memory GPU with matrix-accelerator NAX units, 96 GB)
regime: long-context prefill (B=1, 2048-query chunks over ~98K-102K keys, BF16, D=128, GQA 24/8, banded relative bias R=1024, per-query sinks, causal)
verdict: WIN
effect: Replacing a materialized 9.0 GiB dense additive attention mask with in-kernel causal bounds, banded relative-bias injection, and per-query online-softmax sink initialization cut 98K-key full-attention visit time from 138.3 ms (67.8 ms after 2^31 re-blocking) to 27.8 ms (near the 25.5 ms unmasked floor), reducing 100K TTFT by 29.8-34% (47.53 -> 31.36 s) and memory footprint 73.1 -> 44.3 GB.
model-scope: long-context GQA attention with banded additive relative bias, per-query sinks, and causal masking
preconditions: matrix-accelerator attention kernel template supports custom JIT specialization; additive bias is BF16-representable and nonzero only inside a bounded key-block band R; acceptance allows faithful FP32 re-association (same BF16 logits, different tile reduction grouping) rather than strict bit-identity
failure-modes: assuming per-head sink APIs support per-query sinks; dropping far keys to shrink the mask (200-8600x error vs FP32 reference); padding head dimension D=128 to D=256 for an LSE ones-column trick (107 ms at 98K, 4x slower); materializing a 4.8e9-element dense mask (GPU page fault); shifting greedy tokens on a fixed-trajectory speculative suite
---

## Hardware & Mathematical Mechanism

When full attention combines causal masking, a banded relative bias ($R = 1024$), and per-query sinks, routing through generic masked SDPA forces materialization of a dense $[B, H, L_q, S]$ additive mask tensor. At $S \approx 98\text{K}$ keys, that mask consumes **9.0 GiB per layer visit** and inflates visit latency to **138.3 ms** versus **25.5 ms** for unmasked causal tensor-unit SDPA, via two compounding mechanisms:

1. **Wave quantization from mask-size chunking:** To keep mask allocations under $2^{29}$ elements, the runtime splits a 2,048-query chunk into 10 tiny calls of 227 queries each—far below an 80-core GPU wave. Unmasked tensor-unit SDPA at $S = 98{,}304$ takes `10.2–11.9 ms` for any $L_q \in [64, 1024]$ and `25.3 ms` for $L_q = 2048$. Re-blocking into equal 64-aligned query blocks under a $2^{31}$-element cap (staying safely below the $4.8 \times 10^9$-element GPU page-fault cliff) cut visit time `138.3 -> 67.8 ms` (`+5.95%` 100K TTFT: `47.53 -> 44.77 s`).
2. **Dense mask DRAM traffic:** Even at 704-query blocks, reading the dense mask costs `16.8 ms` vs `10.9 ms` unmasked.

**In-kernel specialization eliminates the mask entirely:**
- Initialize each query row's online softmax state directly with its per-query sink: $m_0 = \log_2(e) \cdot s_q$, $\ell_0 = 1.0$.
- Enforce causality analytically by early-terminating key blocks past the query diagonal.
- Apply $\log_2(e) \cdot \text{bias}_{\text{rel}}$ only on key blocks intersecting the relative band $R$.

This eliminates the 9.0 GiB mask allocation, removes K/V concatenation, and runs in a single dispatch at **27.8 ms** (within 9% of the 25.5 ms unmasked floor), cutting 100K TTFT `47.53 -> 31.36 s` (`+29.81%`, `-34%` end-to-end), 10K TTFT `+8.53%`, 1K TTFT `+3.09%`, and peak footprint `73.1 -> 44.3 GB`. Because removing an explicit sink column shifts key-tile boundaries, FP32 summation grouping changes (faithful, not bit-exact), with error against a dense FP32 reference $\le 1.00\times$ stock (`0.70x` at $S = 98{,}304$).

## Actionable Rule

1. Price the kernel route first by timing unmasked causal SDPA over the exact $(L_q, S, D)$ shape; if masked attention exceeds $2\times$ unmasked time, mask materialization and wave quantization dominate.
2. Specialize the tensor-unit attention kernel with compile-time constants (`causal=true`, `has_mask=false`, `save_lse=false`), per-query online-softmax sink init (`m = log2(e)*sink, l = 1`), and banded bias reads strictly inside the active key band.
3. Guard the specialized kernel behind strict shape/dtype preconditions (BF16, $D = 128$, no left padding, $L_q \ge 32$, unwindowed) with automatic fallback to the stock masked path.
4. Size query blocks to the target GPU's wave width if a masked fallback path is retained, capping mask elements at $\le 2^{31}$ to prevent GPU page faults.

## Verification & Falsifier

- Build a dense FP32 reference harness on real captured `(Q, K, V, bias, sink)` tensors with a pre-registered error bound ($\le 1.5\times$ stock error) and a mandatory must-fail control (dropping far keys, which must fail by $200\text{--}8600\times$).
- Verify long-context TTFT, peak unified-memory footprint, and downstream semantic generation quality across 1K, 10K, and 100K prompts.
- Falsifier: if the target requires strict bit-exact greedy trajectories (e.g., an uncalibrated speculative-decode suite sensitive to late-token drift, where 4K prefill can diverge around token 83/128), faithful key-tile re-grouping is disallowed without re-baselining decode acceptance.

## Pitfalls

- Padding head dimension $D = 128 \to 256$ to smuggle a sink/LSE column into generic SDPA quadruples attention compute and memory (`107 ms` vs `27.8 ms` at 98K).
- Assuming query re-blocking alone is bit-exact; changing block boundaries alters FP32 reduction order at long context ($S = 98{,}304$).
- Passing per-query sink vectors into a vendor API that expects per-head scalar sinks.
