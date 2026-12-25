---
id: checkpoint-derived-tables-prepared-offline
op: e2e.pipeline
technique: weight-preparation
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (96 GB, model weights > RAM)
regime: single-shot video diffusion (20 steps, B=1, fresh process per request, 134 GB weights exceeding 96 GB RAM)
verdict: WIN
effect: Precomputing checkpoint-derived AdaLN modulation tables (replacing 24.2 GiB weight reads with 0.4-1.6 GB tables) cuts end-to-end latency by 9.56%, and offline INT8 weight quantization (replacing 35.9 GiB BF16 read+quantize with 20.8 GB files) cuts a further 6.20% (-21.6% cumulative) with byte-identical outputs while eliminating cross-process page-cache eviction noise.
model-scope: diffusion transformer with per-step modulation tables and load-time weight quantization
preconditions: derived tensor is a pure function of checkpoint weights, compiled kernel code, and request-independent schedule parameters (step count, condition flags); producer uses exact runtime kernel and shapes; per-process weight I/O exceeds physical RAM / OS page cache
failure-modes: zero-copy mmap of prepared files defers page faults into the first GPU consumer; skipping regeneration when output files exist fakes preparation determinism; caching request-dependent activations/latents violates stateless per-request isolation
---

## Hardware & Mathematical Mechanism
When model checkpoint size $M_{\text{ckpt}}$ exceeds physical RAM $M_{\text{RAM}}$ (e.g., $134\text{ GB} > 96\text{ GB}$), fresh-process execution is dominated by storage I/O and OS page-cache thrashing. If a process reads large immutable weight matrices solely to compute compact, request-independent derived tensors—such as:
- Per-step AdaLN modulation tables derived by small-$M$ projections over $24.2\text{ GiB}$ of weights into $\sim 0.4\text{--}1.6\text{ GB}$ of tables;
- Quantized INT8 weight tensors + scales ($20.8\text{ GB}$) derived from $35.9\text{ GiB}$ of BF16 weights on every load;

then the total bytes read exceed physical RAM on every run. Each extra GiB read not only pays storage bandwidth + conversion compute, it also evicts active weights from the OS page cache, inducing severe run-to-run order effects (e.g., measured paired deltas fluctuating from $-4.3\%$ to $-10.9\%$ before preparation, stabilizing to $-15.7\%$ and $-17.3\%$ once the extra $24.2\text{ GiB}$ eviction stream was removed).

Generating derived artifacts offline with the **identical runtime kernel and shapes** guarantees bit-for-bit equality by construction while collapsing total I/O volume:
$$\Delta t_{\text{total}} = \frac{\Delta B_{\text{read}}}{BW_{\text{storage}}} + t_{\text{convert}} + \Delta t_{\text{cache\_eviction}}$$
where $\Delta t_{\text{cache\_eviction}} > 0$ often exceeds the removed compute time.

## Actionable Rule
1. Audit every weight tensor read during startup/prefill by consumer and output size; target large weight streams whose outputs are compact and strictly request-independent.
2. Build an explicit offline preparation pass using the exact production kernel and tensor shapes so outputs are bit-identical by construction.
3. Embed a cryptographic/structural header fingerprint in every prepared artifact (checkpoint config, weight tensor metadata headers, and kernel/shader source digest); validate on load and fall back to in-process generation on mismatch.
4. Keep offline preparation timing separate from per-request latency benchmarks, and verify preparation determinism by running it twice from a clean directory (deleting outputs between runs).

## Verification & Falsifier
- Diff end-to-end outputs bit-for-bit between online computation and offline-prepared loads (expect 100% byte-identical outputs).
- Measure total storage bytes read and OS page-cache eviction rate across alternating AB/BA process pairs; confirm cross-order variance collapses once working set drops closer to RAM capacity.

## Pitfalls
- Memory-mapping (`mmap`) prepared files without prefaulting shifts I/O latency into the first GPU consumer kernel, distorting per-op profiles.
- Reusing existing prepared files during a determinism test masks non-deterministic preparation bugs.
- Accidentally keying prepared caches on prompt embeddings, initial noise, or frame latents instead of pure checkpoint + static schedule invariants.
