---
id: decode-attention-at-floor-plus-math
op: attention.decode
technique: three-floor-bandwidth-roofline-audit
bottleneck: memory-bandwidth
hardware: Apple Silicon unified-memory GPU (M1 Pro / M5-class)
regime: single-token decode (B=1, L=1) and multi-query verify (L=3) at long context (1K-16K), BF16 KV cache
verdict: ANTI
effect: At 16K context, native GQA decode attention achieves 123.0 GB/s (1.21x of a flat 148.8 GB/s same-layout read floor; marginal slope 128.8 GB/s = 94.6% of GEMV ceiling), leaving ~1.5 ms arithmetic share and <=1.2% end-to-end headroom.
model-scope: dense GQA decoder
preconditions: KV bytes scale linearly with context length; incumbent attention consumes native GQA views without boolean masks, padding, or contiguous copies
failure-modes: Comparing against datasheet peak bandwidth or a slow generic reduction kernel (80 GB/s vs 148.8 GB/s) fabricates a ~1.9x phantom gap; assuming a small CTA grid is bandwidth-starved without sweeping CTA count wastes kernel engineering on a flat roofline
---

## Hardware & Mathematical Mechanism
Total decode-attention latency decomposes into platform dispatch overhead, KV-cache memory streaming, and score/value arithmetic:
$$t_{\text{attn}}(L_{\text{ctx}}) = N_{\text{layers}} \cdot t_{\text{dispatch}} + \frac{\text{Bytes}_{\text{KV}}(L_{\text{ctx}})}{\text{BW}_{\text{read}}} + t_{\text{math}}(H_q, L_{\text{ctx}})$$

Measured on unified-memory GPU (`163.2 GB/s` datasheet peak, `136.1 GB/s` measured BF16 GEMV ceiling; `28` layers, `8` KV heads, `D=128`, `B=1, L=1`, BF16):

| Context | KV Bytes/Token | Attention Time | Achieved BW | % Datasheet Peak | Same-Layout Read Floor (16 CTAs) | Incumbent / Floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 117.4 MB | 1.446 ms | 81.2 GB/s | 49.8% | 1.115 ms | 1.30x |
| 4K | 469.8 MB | 4.172 ms | 112.6 GB/s | 69.0% | 3.376 ms | 1.24x |
| 16K | 1.879 GB | 15.277 ms | 123.0 GB/s | 75.4% | 12.632 ms | 1.21x |

Key empirical invariants:
- **Flat CTA sweep:** A trivial vectorized read kernel (`vec<T,8>`, 1 accumulator/SIMD group) over the exact live KV views achieves `148.8 GB/s` at 16 CTAs and `140.8 GB/s` at 256 CTAs (`16K`). Because bandwidth is flat across CTA count, split-K over sequence length has zero bandwidth headroom.
- **Marginal slope:** `0.9004 us/KV-token = 128.8 GB/s`, matching `94.6%` of the hardware's `136.1 GB/s` GEMV ceiling.
- **Platform dispatch floor (tiny shapes, 28-call pass):** `argmax` `10.3 us/call`, custom compute kernel `14.5 us/call`, generic reduction `18.0 us/call`, attention `20.3 us/call`. Most of the `~19 us/call` fixed intercept is platform dispatch cost, not kernel overhead.
- **Profiler-free arithmetic share:** Halving query heads (`H_q = 16 -> 8`) over identical KV bytes reduces 16K latency by `0.759 ms/token`, directly bounding full 16-head `QK/softmax/PV` arithmetic at `~1.5 ms/token`.
- **Contrast when a real gap exists:** Applying the exact same read-floor probe to multi-query verify (`L=3` on an M5-class unified GPU) exposed an incumbent running at `2.99x` the read floor (redundant KV re-reads per query row); fusing KV reads dropped it to `1.53x` (pure residual arithmetic).

## Actionable Rule
Run three size-matched measurements **before** writing a custom decode-attention kernel:
1. **Same-layout pure-read floor:** stream the identical live K/V tensor views with a vectorized `vec<T,8>` load kernel and sweep CTA counts (e.g., `16..256`) to check for split-K parallelism headroom.
2. **Platform dispatch floor:** time tiny-shape launches of both the incumbent and an empty/minimal custom kernel to separate unrecoverable dispatch overhead from kernel runtime.
3. **Half-$H_q$ arithmetic probe:** run the same K/V views with `H_q / 2` queries and multiply the latency delta by `2` to isolate true math time.
4. Abort the kernel swap if the incumbent already runs within `~1.2x` of the same-layout read floor and measured arithmetic accounts for the residual gap.

## Verification & Falsifier
- Verify zero hidden layout overhead by timing perturbations at `16K`: padded views (`+0.006 ms`), boolean mask (`+0.39 ms`), padded+mask (`+0.50 ms`), contiguous copy (`+0.00 ms`).
- Falsifier: a candidate kernel swap is viable only if `t_incumbent / t_read_floor >> 1.25` (e.g., `2.99x` from redundant multi-query KV streaming) after subtracting platform dispatch and measured arithmetic.

## Pitfalls
- Never use a generic array-reduction (`sum`) kernel as a bandwidth floor: reduction bandwidth degrades sharply with size (`80 GB/s` at 16K vs `148.8 GB/s` vectorized read), manufacturing a fake `1.9x` optimization target.
- Estimating attention bandwidth by subtracting whole-model times understates true streaming speed (`95-106 GB/s` inferred vs `123.0 GB/s` direct).
- Criticality (KV accounting for `61%` of total 16K decode bytes) is necessary but not sufficient for a speedup when the incumbent already rides the hardware roofline.
