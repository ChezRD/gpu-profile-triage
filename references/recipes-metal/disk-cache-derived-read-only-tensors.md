---
id: disk-cache-derived-read-only-tensors
op: e2e.pipeline
technique: content-addressed-disk-cache-for-derived-tensors
bottleneck: redundant-recompute
hardware: Apple Silicon unified-memory GPU (M4 16 GB)
regime: repeated prompts producing read-only conditioning/text K/V tensors across requests
verdict: WIN
effect: Caching derived read-only prompt K/V tensors on disk reduced warm-hit request latency by 6.35% to 8.21% in paired runs, provided cache keys bind the full input and weight identity.
model-scope: any encoder-decoder, multimodal, or diffusion model with repeated read-only prompt conditioning tensors
preconditions: Prompts or conditioning prefixes repeat across requests; derived K/V tensors are strictly read-only during downstream execution; storage read bandwidth exceeds recomputation throughput for the encoder + projection subgraph.
failure-modes: Incomplete cache keys (omitting encoder version, tokenizer config, or downstream projection weight hashes) serve stale tensors silently after weight updates; cold-miss workloads pay serialization/disk-write overhead with zero amortization.
---

## Hardware & Mathematical Mechanism

When downstream generation layers consume read-only conditioning tensors $K_{\text{text}}, V_{\text{text}} = P_W(E_\theta(\text{tokens}))$ that depend solely on static prompt tokens, encoder weights $\theta$, and projection weights $W$, recomputing them on identical prompts repeats identical compute and memory bandwidth work:

$$t_{\text{recompute}} = t_{\text{encode}} + t_{\text{proj}}, \qquad t_{\text{hit}} = t_{\text{hash}} + \frac{\text{bytes}(K, V)}{\text{BW}_{\text{disk}\rightarrow\text{unified\_mem}}}$$

Caching wins whenever $t_{\text{hit}} < t_{\text{recompute}}$ and the hit rate $p_{\text{hit}}$ amortizes the cold-miss write cost $t_{\text{write}}$:

$$p_{\text{hit}}\,(t_{\text{recompute}} - t_{\text{hit}}) > (1 - p_{\text{hit}})\,t_{\text{write}}$$

On unified-memory systems where memory-mapped or sequential NVMe reads land directly in shared CPU/GPU pages without PCIe host-to-device staging, warm hits eliminated `6.35%–8.21%` of end-to-end request time.

## Actionable Rule

1. Key every cached derived tensor by the **complete mathematical provenance**: exact effective token ID sequence, encoder revision/weights digest, downstream projection weight digest, and tensor dtype/layout.
2. Persist derived tensors only for strictly read-only subgraphs and load them into read-only or copy-on-write buffers so downstream ops cannot mutate cached pages.
3. Benchmark three distinct regimes before enabling by default: (a) cold miss, (b) warm hit, and (c) post-weight-change invalidation.

## Verification & Falsifier

- Measure paired latency separately for cold misses and warm hits, computing the break-even hit rate $p_{\text{hit}}^*$.
- Run an explicit invalidation test that perturbs a single encoder or projection weight and verifies a guaranteed cache miss and bit-exact recomputed output.
- Verify bit-exact tensor equality between cached readback and freshly computed tensors.

## Pitfalls

- Keying only on raw prompt strings misses tokenizer changes, padding/truncation differences, LoRA/adapter merges, and quantization scale changes.
- Evaluating only warm-hit benchmarks hides cold-miss latency regressions and unbounded disk-cache growth under unique-prompt traffic.
