---
id: sparse-hybrid-kv-quant-roi-check
op: kv-cache
technique: analytical-kv-footprint-roi-gating
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic)
regime: single-token decode on sparse-attention hybrid models (SSM/GDN/MLA with few full-attention layers)
verdict: ANTI
effect: Quantizing KV cache on sparse-attention hybrids frees <150 MiB VRAM and yields ~0% decode speedup while introducing quantization noise that flips greedy token trajectories.
model-scope: hybrid linear-attention (GDN/SSM/MLA) + sparse full-attention decoder
preconditions: Model contains only a small fraction of full-attention layers relative to recurrent/SSM layers (e.g., 1:3 or 1:7 ratio) or compressed latent KV (MLA)
failure-modes: Implementing low-bit KV quantization without first checking KV byte share wastes engineering effort and degrades greedy output parity for negligible VRAM or latency gain
---

## Hardware & Mathematical Mechanism
The maximum memory savings and DRAM bandwidth reduction from quantizing the KV cache are strictly bounded by the exact KV footprint across full-attention layers:
$$M_{\text{KV}} = L_{\text{attn}} \cdot 2 \cdot H_{\text{kv}} \cdot D \cdot C_{\text{max}} \cdot b_{\text{elem}}$$
and the decode-step traffic share:
$$s_{\text{KV}} = \frac{L_{\text{attn}} \cdot 2 \cdot H_{\text{kv}} \cdot D \cdot C_{\text{cur}} \cdot b_{\text{elem}}}{B_{\text{weights}} + B_{\text{recurrent\_state}} + L_{\text{attn}} \cdot 2 \cdot H_{\text{kv}} \cdot D \cdot C_{\text{cur}} \cdot b_{\text{elem}}}$$
In hybrid SSM/GDN/MLA architectures where $L_{\text{attn}} \ll L_{\text{total}}$ (or $H_{\text{kv}} \cdot D$ is compressed), FP16/BF16 KV cache often consumes `< 150 MiB` at target context length and represents `< 2%` of per-token DRAM bytes read. By Amdahl's law, halving KV precision from 16-bit to 8-bit can yield at most `< 1%` theoretical speedup—often `0%` in practice after accounting for dequantization ALU overhead—while perturbing attention logits enough to flip greedy argmax tokens over multi-step generation.

## Actionable Rule
1. Before writing any KV-quantization kernel or enabling quantized KV storage on a hybrid model, calculate exact $M_{\text{KV}}$ and per-token KV DRAM traffic share $s_{\text{KV}}$ at the target batch size and context length.
2. Skip KV quantization entirely when $M_{\text{KV}} < 150\text{ MiB}$ and $s_{\text{KV}} < 2\%$ of decode DRAM traffic; keep KV in native FP16/BF16.
3. Revisit KV quantization only when scaling to long contexts or large concurrent batches where $M_{\text{KV}}$ becomes a capacity bottleneck or $s_{\text{KV}}$ exceeds `~10%` of decode bandwidth.

## Verification & Falsifier
- Cheapest analytical falsifier (zero code changes): evaluate $L_{\text{attn}} \cdot 2 \cdot H_{\text{kv}} \cdot D \cdot C_{\text{max}} \cdot b_{\text{elem}}$ and divide by total model weight bytes per decode step.
- Verify in a profiler (`nsys`/`ncu`) that attention kernels on the full-attention layers account for `< 2%` of step wall time before declaring KV quantization out of scope.

## Pitfalls
- Extrapolating KV-quantization ROI from dense full-attention transformers (where $L_{\text{attn}} = L_{\text{total}}$) to sparse-attention hybrids overestimates both VRAM savings and speedup by $4\times\text{--}8\times$.
- Even minor quantization error in a single full-attention layer can flip greedy token hashes early in a sequence, causing divergence without any measurable throughput payoff.
