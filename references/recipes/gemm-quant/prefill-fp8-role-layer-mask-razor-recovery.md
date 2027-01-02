---
id: prefill-fp8-role-layer-mask-razor-recovery
op: gemm.projection
technique: per-role-layer-bisection-fp8-masking
bottleneck: accuracy-parity
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: batch-1 4K prefill on 24-layer hybrid decoder, FP8 MLP gate_up projections with teacher-forced accuracy bar
verdict: CONDITIONAL
effect: All-24-layer FP8 mlp.gate_up speeds 4K prefill 1.22x (8353->10167 tok/s) but drops teacher-forced top-1 to 97.7% (<98%); bisecting and keeping a single sensitive full-attention layer (layer 15) in BF16 restores 98.4% top-1 while retaining 75% of the gain (9488 tok/s, 1.136x)
model-scope: hybrid linear-attention (GDN/SSM) + periodic full-attention decoder (full_attention_interval=4)
preconditions: per-role layer-selective FP8 masking is supported; whole-role FP8 sits within 1-2 argmax flips of the accuracy threshold; VRAM headroom prevents thrashing (7772/8151 MiB)
failure-modes: abandoning FP8 on an entire projection role due to a single outlier layer; hardcoding a model/checkpoint-specific sensitive layer index as a universal default; expecting single-role FP8 masking to match full-model block-scaled FP8 Tensor Core GEMM throughput (~1.82x gap remaining)
---

## Hardware & Mathematical Mechanism

In single-sequence (`B = 1`) long prefill (`4K`), every layer's FP8 quantization noise enters the residual stream and is frozen into the KV cache, which every downstream autoregressive / teacher-forced token attends to. Consequently, quantizing `mlp.gate_up` across all 24 layers yields a strong `+22%` prefill throughput lift (`8353 -> 10,167 tok/s`) yet triggers `~3` argmax flips (`97.7%` top-1 agreement vs a `98%` bar).

Crucially, this argmax sensitivity is **not uniformly distributed across depth**:
- Forward bisection over layer prefixes (`0-11`, `0-12`, `0-13`, `0-14`) maintains `98.4-99.2%` top-1 agreement, whereas extending to `0-15` drops immediately to `97.7%`.
- Layer `15` is a periodic **full-attention layer** (`full_attention_interval = 4`) in the upper half of the network (`layers 12-23`), where residual-stream outliers and global attention amplification peak.
- Keeping **only** layer `15` in BF16 while quantizing the remaining `23/24` layers (`0-14, 16-23`) restores `98.4%` top-1 agreement and preserves `~75%` of the raw speedup: `9488 tok/s` (`1.136x` vs BF16 `8353 tok/s`), with decode throughput within `-1.8%` (`84.9 -> 83.4 tok/s`) and peak VRAM at `7772 / 8151 MiB` (zero paging).

**Throughput ceiling context:** Single-role (`gate_up`) masked FP8 (`9488 tok/s`) still trails full-model block-scaled/rowwise FP8 Tensor Core prefill across `gate_up`, `down`, `q`, and `o` (`~17,238 tok/s`, a `1.82x` gap). Role-layer masking recovers an accuracy-safe partial win, not full FP8 MFU.

## Actionable Rule

1. Whenever whole-role FP8 prefill misses a strict top-1 agreement bar by `1-2` tokens (`~0.5-1.5%`), run a binary layer bisection before abandoning the role — start from the upper half (`layers L/2..L-1`) and check periodic full-attention layers first.
2. Exempt only the minimal argmax-hot layer(s) back to BF16 and re-verify both prompt throughput and decode latency guardrail.
3. Re-bisect per model checkpoint and quantization scale scheme; never hardcode a single layer index across different models or weights.

## Verification & Falsifier

- Run teacher-forced top-1 agreement (plus a known-bad negative control that must fail, e.g. `~85.2%`) alongside `4K` prefill tok/s, decode tok/s, and peak VRAM monitoring.
- Falsify the mask if excluding `> 15-20%` of layers is needed to pass accuracy (at which point per-group/block-scaled FP8 quantization is required instead of layer skipping).

## Pitfalls

- Baking a checkpoint-specific hot layer (`layer 15`) into a global default breaks silently when model weights or upstream quantization schemes change.
- On 8 GB VRAM GPUs (`sm_120`), storing both FP8 and BF16 copies of weights for mixed-precision fallback can breach VRAM limits (`8151 MiB`); release unused BF16 weights for FP8-active layers to avoid PCIe thrashing.
