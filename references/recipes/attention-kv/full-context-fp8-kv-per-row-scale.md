---
id: full-context-fp8-kv-per-row-scale
op: kv-cache
technique: per-row-fp8-e4m3-kv-quantization-direct-append
bottleneck: memory-capacity
hardware: NVIDIA sm_89 (Ada, 24 GB VRAM)
regime: full-context decode and long-context retention up to 128K tokens (B=1)
verdict: WIN
effect: Per-(KV-head, token) E4M3 quantization with FP32 scales halves KV VRAM (e.g., 16 full-attention layers at 128K: 8 GiB BF16 -> 4 GiB E4M3 + 64 MiB scales), cuts decode layer latency 7.4%-25.6% at 1K-32K, and retains 0.999993 cosine / 0.36%-0.39% rel-L2 attention accuracy with 3/3 128K retrieval.
model-scope: GQA decoder and hybrid linear-attention + periodic full-attention decoder
preconditions: model natively supports target sequence positions without unvalidated RoPE extrapolation; all historical KV rows must stay addressable (no token eviction); runtime appends E4M3 rows and FP32 scales directly on write; consumer attention kernel accumulates dot products and online softmax in FP32
failure-modes: rejecting E4M3 based on raw ~2.6% element rel-L2 instead of measuring consumer attention output error (~0.36%); using one-shot BF16-to-FP8 probe conversion without verifying direct-append runtime capacity; running single-query E4M3 decode kernels inside long prefill chunks creates quadratic O(T^2) TTFT blowup (mitigated by sharing KV across a causal query tile)
---

## Hardware & Mathematical Mechanism

For a head-major KV cache shaped $[H_{kv}, T, D]$, quantize each $D$-element $(h, t)$ row independently on append:

$$s_{h,t} = \max\!\left(\frac{\max_d |x_{h,t,d}|}{448.0},\; 10^{-12}\right) \in \text{FP32}, \qquad q_{h,t,d} = \text{sat}_{\text{E4M3}}\!\left(\frac{x_{h,t,d}}{s_{h,t}}\right)$$

During attention, dequantize loaded E4M3 key/value elements inline by multiplying by $s_{h,t}$ while retaining full FP32 dot-product accumulation, online softmax state $(m, l)$, and cross-CTA split-KV merge.

Exact KV memory footprint over the $L_{\text{full}}$ layers that actually retain full-attention KV caches:

$$\text{Bytes}_{\text{payload}} = L_{\text{full}} \cdot 2 H_{kv} T D \cdot b_{\text{elem}}, \qquad \text{Bytes}_{\text{scales}} = L_{\text{full}} \cdot 2 H_{kv} T \cdot 4$$

For a hybrid decoder with $L_{\text{full}} = 16$ full-attention layers, $H_{kv} = 4$, $D = 256$, and $T = 131072$:
- **BF16 ($b=2$):** 8.00 GiB
- **FP8 E4M3 ($b=1$) + FP32 row scales:** 4.00 GiB + 64 MiB (49.2% reduction, fitting full 128K context within 21.86 GiB on a 24 GB GPU with 2.70 GiB headroom).

**Two-level numerical behavior:** Because E4M3 has only 3 mantissa bits, raw quantized K/V vectors exhibit **2.54%-2.58% relative-L2** element error. However, softmax weighting and dot-product averaging attenuate zero-mean quantization noise by ~7x: full attention outputs retain **0.356%-0.388% relative-L2** and **0.9999926-0.9999938 cosine similarity**, preserving teacher-forced agreement (100%) and early/middle/late long-context retrieval at 64K and 128K.

**Bandwidth & prefill regime:** Halving KV DRAM traffic reduces memory-bound decode attention latency by **7.39% / 25.61% / 17.79%** at 1K / 8K / 32K contexts despite inline dequantization math. Conversely, invoking a single-query E4M3 attention kernel inside long prefill chunks causes quadratic $O(T^2)$ KV re-reads (34.67% GPU share, ~832 s quadratic component at 128K); sharing each loaded FP8 KV tile across a causal query tile (e.g., 4 queries/tile) cuts 32K/64K/128K TTFT by **12.3% / ~22% / 30.9%** with exact outputs.

## Actionable Rule

1. Compute exact KV payload and scale bytes counting **only** layers with persistent full-attention KV caches.
2. Quantize K and V rows directly into E4M3 + FP32 per-row scales at append time; never maintain a full BF16 copy in steady state.
3. Apply a two-level numerical gate: use a coarse raw-element check (~3-4% rel-L2, zero NaNs/infs) to verify scaling logic, and enforce tight accuracy (<0.5% rel-L2, cosine >0.9999) on the complete FP32-accumulated attention output and long-context retrieval.
4. For long-context prefill over FP8 KV caches, use a query-tiled consumer that shares each dequantized KV tile across multiple causal queries rather than looping single-query decode kernels.

## Verification & Falsifier

- Screen real projected Q/K/V tensors at 1K, 8K, 32K, and target max context comparing complete FP8-KV attention output against BF16.
- Profile kernel register count, local spills, SMEM, and paired latency in `ncu`/`nsys` to confirm reduced DRAM traffic outweighs inline dequantization ALU cost.
- Run a direct-append capacity staircase (32K -> 64K -> 96K -> 128K) recording peak VRAM headroom plus early/middle/late needle retrieval at max context.

## Pitfalls

- Paging alone fixes fragmentation but does not shrink a single sequence's byte footprint; representation compression (FP8) is required when raw KV bytes exceed VRAM.
- Validating fidelity at 32K does not prove 128K retrieval quality or split-KV launch policy optimality; re-tune split counts and verify retrieval at the full target length.
- Calling a single-query FP8 decode kernel inside prefill multiplies KV read volume by the chunk width; always verify actual launched kernel counts per prefill chunk in `nsys`.
