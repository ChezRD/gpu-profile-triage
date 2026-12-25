# `looped-transformer-cyclic-kv-and-shallow-decouple`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Wavefront self-speculation across $R$ recurrent loops reads all $R$ loop KV caches per step (and fallback branching inflates batch size to `176–191`), collapsing long-context decode below AR; cyclic single-loop scheduling with selective shallow-layer decoupling cuts KV traffic up to `8×` (`4295 -> 527 MB/tok` @ `8K, R=4`) while keeping exact $R$-loop verification.

## Mechanism & Math
Looped transformers reuse weights across $R$ depth iterations (`R = 4..32`), but each loop step $r \in \{1,\dots,R\}$ maintains distinct keys and values, scaling KV capacity and AR decode DRAM reads by $R\times$ (e.g., `16.0 GiB` @ `32K, R=4, L=32`, overflowing a `16 GB` GPU).

Naive wavefront/pipelined self-speculation batches tokens at depths $1 \dots R$ simultaneously. While this reduces sequential steps, **every global step reads all $R$ distinct KV caches** (plus second-proposal fallback branches can explode effective batch size to `176–191`), making long-context decode **slower than baseline AR** once KV bandwidth dominates.

Three complementary hardware-aware strategies restore long-context speed and VRAM headroom:
1. **Cyclic Single-Loop KV Scheduling + Confidence Draft Updating:** Execute one loop phase cyclically per global step (reading $1$ loop KV cache instead of $R$), refine the single active draft trajectory only when intermediate-loop logit gap $\Delta z_r = z_r(s) - z_r(x) \ge \tau$ (eliminating exponential $2^{R-1}$ branch explosion), and decouple loop-specific KV caches **only for sensitive shallow layers** (where consecutive-loop KV cosine distance is high; deep layers share cross-loop KV).
2. **Shallow Pre-Verify State Reuse:** Run $d \ll R$ loops (e.g. `d=1` of `4`) for draft pre-verification and retain those exact depth-$d$ hidden/KV states so full verification resumes from $d+1 \to R$ without recomputing `1..d`.
3. **Loop-Axis Vector / Residual KV Quantization:** Quantize KV states across the loop axis (`0.25–0.5` bpe loop-axis VQ, or base + low-bit cross-loop residuals) since cross-loop KV correlation is much higher than cross-token correlation.

## Actionable Rule
1. Never deploy naive multi-depth wavefront batching or unconditional multi-branch residual trees on looped models at context $> 4\text{K}$; bound active draft trajectories to `1` via logit-gap gating $\Delta z_r \ge \tau$ and schedule exact verification cyclically by loop phase.
2. Profile per-layer consecutive-loop KV cosine distance; keep independent per-loop KV caches only for high-divergence shallow layers and reuse loop KV across deep layers during drafting (always executing exact loop-specific KV during final verification).
3. On `16 GB` GPUs, apply cross-loop residual or loop-axis KV compression (`<= 0.5–4` bpe) whenever $R \times \text{KV}_{\text{BF16}}$ exceeds `50%` of free VRAM.

## Verification & Falsifier
- **Probe (`8K` context, `R=4, L=32`, `288 GB/s` DRAM):** `AR` / `Wavefront` reads `4295 MB/tok` (`14.91 ms` KV-only floor) vs cyclic single-loop scheduling with `4/32` shallow decoupled layers (`\tau=2.8`) reading `527.3 MB/tok` (**`1.83 ms`, `8.1×` KV traffic reduction**). At `32K`, `0.5`-bit loop-axis VQ shrinks KV footprint from `16.0 GiB` (OOM) to `0.50 GiB`.
- **Falsifier:** Measure `dram__bytes_read.sum` per committed token across `4K` and `32K` contexts; if speculative KV bytes/token exceed `1.0×` baseline AR, replace multi-loop simultaneous step batching with cyclic single-phase scheduling.

## Pitfalls
- Uniformly sharing loop-1 KV across all layers (uniform loop-1) corrupts deep representations and degrades reasoning accuracy; shallow layers must remain decoupled or exactly verified.
- Caching last-loop KV during prefill creates a train/prefill causality mismatch since loop-$R$ keys do not yet exist when loop `1` runs in parallel prefill.
