---
id: attention-tile-quantization-not-bandwidth
op: attention.sdpa
technique: tile-quantization-diagnosis
bottleneck: occupancy
hardware: NVIDIA sm_100 (Blackwell) legacy sm_80 HMMA attention path (mechanism is GPU architecture-agnostic)
regime: SDPA where sequence length is far smaller than the selected kernel's row tile (e.g., q_len=32 in a 128-row tile), at any batch x heads count
verdict: ANTI
effect: A short-sequence attention kernel running at 10.42x its DRAM memcpy floor and 420 GB/s (6.7% of a 6.25 TB/s attainable line) is bottlenecked by 16.0x tile-quantized tensor math (1024 vs 64 min HMMA instructions/CTA) and 12.45% occupancy (255 regs/thread), not recoverable bandwidth; 13 call-site layout and split variants produced <=1.002x change.
model-scope: any attention with sequence length << kernel tile height (short temporal-window diffusion denoisers, B=1 decode, sliding-window or per-block cross-attention)
preconditions: vendor attention binary selected by shape heuristic has row/column tile >> q_len/kv_len; achieved DRAM bandwidth and useful FLOP/s are both far below hardware ceilings
failure-modes: interpreting low achieved DRAM bandwidth percentage as recoverable memory-bandwidth headroom; attempting call-site layout permutations or head/batch splitting when tile geometry and register footprint are fixed inside the binary
---

## Hardware & Mathematical Mechanism

A large gap between measured kernel latency and its attainable DRAM-traffic floor proves inefficiency, not that the bottleneck is memory bandwidth. When a selected attention kernel executes a fixed tile height (e.g., 128 rows) on a short sequence ($q\_\text{len} = k\_\text{len} = 32$, $d = 64$) with one CTA per $(b, h)$ problem, two fixed binary properties dominate runtime:

1. **Tile quantization (wasted MMA instructions):** For $32 \times 32 \times 64$ $QK^\top$ plus $32 \times 64 \times 32$ $PV$ using `m16n8k16` HMMA, the minimum useful tensor-core instruction count is 64 per CTA. Measured `sm__inst_executed_pipe_tensor.sum` $= 2{,}359{,}296$ over 2,304 CTAs $= 1{,}024$ tensor instructions/CTA $\Rightarrow 16.0\times$ wasted tensor math.
2. **Register-capped occupancy:** `launch__registers_per_thread = 255` (architectural ceiling) restricts residency to 1 CTA/SM ($12.45\%$ achieved occupancy), preventing latency hiding across warps even when the grid has 2,304 CTAs (15.57 waves).

Sequence-length latency sweep confirming flat tile-bound cost (64x work growth produces +2.3% latency):

| $q\_\text{len} = kv\_\text{len}$ | 8 | 16 | **32** | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Latency (us) | 66.82 | 67.08 | **67.66** | 68.37 | 113.45 | 95.02 |
| Useful TFLOP/s | 0.56 | 2.25 | **8.93** | 35.34 | 85.18 | 406.79 |

At $q\_\text{len} = 256$, the dispatch heuristic switches to a native `sm_100` (`tcgen05`) kernel. A spatial attention control in the same forward pass using that native `tcgen05` path runs in 20.05 us for $4.5\times$ the useful FLOPs (24,576 total tensor instructions, 128 regs/thread, 23.94% occupancy), proving the gap comes solely from kernel selection and tile geometry.

## Actionable Rule

1. Before attempting layout, padding, or batch/head-split tuning on a low-bandwidth attention call, run a cheap sequence-length sweep ($8, 16, 32, 64, 128, 256$) and a Q-padding probe (e.g., pad $32 \to 64$).
2. If latency stays flat across $q\_\text{len} \le 64$ and padding Q by $2\times$ adds $<2\%$ time while yielding bit-identical output on the unpadded slice, classify the kernel as tile-quantized.
3. Close the call-site tuning bucket immediately: improving a tile-quantized attention op requires substituting a kernel binary compiled with a smaller tile height (e.g., 32-row tile) and lower register pressure (subject to numerical parity constraints).

## Verification & Falsifier

- Run `ncu` and compute `sm__inst_executed_pipe_tensor.sum / grid_ctas` against the theoretical minimum MMA count for $(q\_\text{len}, kv\_\text{len}, d)$, alongside `launch__registers_per_thread` and achieved occupancy.
- Rule out alternatives explicitly: check DRAM bandwidth (`420 GB/s` = 6.7% of attainable 6.25 TB/s), concurrent 2-stream overlap (`136.82 us` vs `135.30 us` serial proves one launch saturates the SM slots), and workspace writes (`13,056 B` vs `9.44 MB` output rules out split-K spill).
- Falsifier: if halving sequence length cuts runtime by $\ge 1.5\times$ or a layout permutation changes the dispatched binary, the site is not locked in a single tile-quantized kernel.

## Pitfalls

- Quoting "6.7% of attainable DRAM bandwidth" as actionable headroom when the kernel never approaches the memory roofline.
- Aggregating profiler ratios by kernel symbol name across distinct attention sites with different sequence lengths.
- Splitting heads or batches across launches when latency scales strictly linearly with the number of $(b, h)$ problems; splitting only adds launch overhead.
- Replacing a vendor attention binary with an independently re-ordered custom kernel without checking long-horizon rollout parity; even a more accurate FP32-accumulating custom kernel can compound numerical divergence in autoregressive loops.
