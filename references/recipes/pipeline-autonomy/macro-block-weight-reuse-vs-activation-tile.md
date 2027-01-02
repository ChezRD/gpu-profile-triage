---
id: macro-block-weight-reuse-vs-activation-tile
op: e2e.pipeline
technique: decoupled-macro-block-weight-reuse-and-chunked-attention
bottleneck: memory-bandwidth
hardware: GPU (architecture-agnostic, VRAM-constrained 8-16 GB)
regime: long-context prefill (4K-256K tokens) under tight VRAM budgets
verdict: WIN
effect: Decoupling macro-block weight reuse (4K-57K tokens per weight stream) from tiled attention/linear-attention chunks (512-2048 tokens) amortizes weight bandwidth without triggering O(T^2) attention score or scratch blowup that evicts resident weights.
model-scope: dense GQA decoder, hybrid linear-attention (GDN/SSM) + full-attention decoder, and MoE
preconditions: prefill pipeline supporting independent outer token macro-blocks (for linear projections/experts) and inner tiled chunks (for attention/state-space kernels); explicit VRAM headroom budget
failure-modes: coupling projection batch size directly to full prefill length T blows up O(T^2) attention scores or intermediate activation scratch and evicts resident weights/experts; shrinking outer macro-blocks to fit naive scratch forces repeated DRAM/PCIe weight reloads
---

## Hardware & Mathematical Mechanism

Prefill execution contains two operators with opposite memory scaling in token count $T$:

- **Linear projections and MoE FFNs:** Weight read volume $B_W$ is constant per layer regardless of batch size, while arithmetic scales as $O(T)$. Weight bandwidth per token falls as $B_W / T$, saturating compute once $T$ exceeds the hardware ridge point (typically $4\text{K}\text{--}57\text{K}$ tokens when streaming offloaded/compressed weights or amortizing expert loads).
- **Attention and chunked linear-attention (GDN/SSM) scratch:** Materialized score matrices scale as $O(T_{\text{chunk}}^2)$ and intermediate activation/state buffers scale as $O(T_{\text{chunk}} \cdot d_{\text{model}})$.

Coupling both to a single chunk size $T$ forces a losing trade-off:
- Large $T$ inflates activation/score scratch beyond free VRAM, evicting resident weights/KV pages and causing thrashing.
- Small $T$ keeps scratch tiny but reloads $B_W$ on every chunk, pinning projections in the memory-bandwidth-bound regime.

Decoupling into a two-level schedule — outer **macro-blocks** of $T_{\text{macro}} \in [4096, 57344]$ tokens for weight-reuse projections and inner **activation tiles** of $T_{\text{tile}} \in [512, 2048]$ tokens for attention/GDN state updates — achieves compute-bound weight amortization while capping peak scratch strictly below the weight-eviction threshold:

$$M_{\text{scratch}}(T_{\text{tile}}) + M_{\text{KV}} + M_{\text{weights,resident}} \le M_{\text{VRAM,budget}}$$

## Actionable Rule

1. Size outer macro-blocks ($T_{\text{macro}}$) large enough to keep weight-streaming GEMMs/MoE projections above the compute ridge point (typically 4K-57K tokens depending on quantization bit-width and PCIe/VRAM bandwidth).
2. Tile attention and GDN/SSM recurrence strictly at inner chunk sizes ($T_{\text{tile}} = 512\text{--}2048$) so scratch remains $O(T_{\text{tile}})$ or bounded $O(T_{\text{tile}}^2)$ and never exceeds free VRAM headroom.
3. Enforce a hard VRAM governor check capping $T_{\text{tile}}$ and $T_{\text{macro}}$ before any allocation can evict resident weights or expert caches.

## Verification & Falsifier

- Profile prefill across increasing context lengths in `nsys` / `ncu`: confirm projection GEMMs stay compute-bound (high tensor-core utilization, flat weight bytes/layer) while attention/GDN scratch stays bounded.
- Monitor peak VRAM allocation and page residency across context lengths (32K -> 128K -> 256K): verify zero weight eviction and monotonic prefill throughput scaling.

## Pitfalls

- Choosing $T_{\text{macro}}$ too large without streaming or checkpointing layer activations can still overflow VRAM via $O(T_{\text{macro}} \cdot d_{\text{model}})$ residual buffers if multiple layers' activations coexist.
- Choosing $T_{\text{tile}}$ smaller than the attention kernel's native MMA tile height (e.g., $< 128$) underutilizes tensor cores and increases KV-tile reload overhead.
- Failing to keep inner-chunk scratch buffers ping-ponged (`in != out`) introduces data races across tiled stages.
