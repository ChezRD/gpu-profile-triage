---
id: decode-m1-gemv-vs-e2e-hbm
op: gemm.projection
technique: m1-gemv-kernel-substitution
bottleneck: memory-bandwidth
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: decode, batch=1, static GPU graph capture over ~O(100) body BF16 GEMVs per token
verdict: ANTI
effect: Custom M=1 GEMV kernels show 2-3.5x speedups on isolated MLP microbenchmarks (packed gate_up <= 1.07x), yet end-to-end decode throughput changes only 1.005-1.012x (or regresses) once body weights already saturate DRAM bandwidth.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: B=1 decode is already GPU-graph captured, dense BF16 projection GEMVs account for >= 80% of GPU-busy time, and total weight bytes streamed per token sit near the memory-bandwidth roofline.
failure-modes: Mistaking isolated warm-cache M=1 microbenchmark speedups for end-to-end gains; splitting packed projections (gate_up -> gate + up) without reducing total weight bytes read from DRAM; optimizing compute tiling when latency is bounded by W_bytes / BW_peak.
---

## Hardware & Mathematical Mechanism
For batch-1 autoregressive decode, every projection reads its full weight matrix once per generated token. The hard physical lower bound for step latency across `L` projection GEMVs is:
`t_step >= (sum_i bytes(W_i) + bytes(KV_read)) / BW_sustained`

Isolated `M=1` GEMV microbenchmarks systematically mislead optimization decisions when a full captured decode graph is already near this bandwidth floor:
1. **Empty-machine vs full-step cache state:** A standalone role benchmark times one small matrix in isolation with a warm L2 cache, idle DRAM channels, and exclusive SM occupancy. A real decode step replays `~O(100)` sequential GEMVs (MLP, GDN/SSM, and attention projections) whose aggregate weight footprint far exceeds L2, pushing every kernel back onto the DRAM bandwidth ceiling.
2. **Bytes-read invariance:** Splitting a packed `gate_up` projection into separate `gate` and `up` GEMVs can show `3x+` local wins on each narrow matrix while still streaming the exact same total weight bytes from memory—leaving the DRAM invoice unchanged (and packed `gate_up` itself improves by `<= 1.07x`).
3. **Amdahl dilution:** Even a genuine `2.5x` micro-win on a single projection role (e.g., `mlp.down`) touches only a small fraction of total weight bytes across all MLP, GDN, and attention layers, capping end-to-end improvement at `1.005–1.012x`—within run-to-run noise.

## Actionable Rule
1. Compute the weight-streaming roofline `sum(bytes(W_i)) / BW_sustained` against measured graph-replayed decode step time before tuning `M=1` GEMV kernels.
2. When `t_gemv` is already within `~15–20%` of the DRAM bandwidth floor across `>= 80%` of GPU-busy time, **do not** invest in BF16 GEMV kernel swaps or megakernel rewrites expecting `>= 3%` end-to-end gain.
3. Prioritize levers that strictly **reduce bytes/token** (lower-bitwidth weight quantization with numerical validation, weight sharing/pruning, or speculative multi-token verification increasing `M > 1`) or eliminate non-bandwidth stalls.
4. Use isolated `M=1` scoreboards strictly as fast sanity filters; require same-session, end-to-end graph-replayed timing before accepting any kernel substitution.

## Verification & Falsifier
- **Roofline audit (`ncu` + `nsys`):** Measure aggregate weight bytes read per token and sustained DRAM throughput (`dram__throughput.avg.pct_of_peak_sustained_elapsed`) inside a full decode step replay—never from a single looped matrix.
- **Cold-L2 microbenchmark discipline:** Flush L2 (write a buffer `>= 2x L2_size`) between iterations in any standalone `M=1` GEMV bench so local timings reflect cold-weight streaming reality.

## Pitfalls
- **L2 residency illusion:** A single `mlp.down` matrix often fits entirely in L2 (32–72 MB), making isolated timings measure L2 bandwidth (terabytes/s) rather than DRAM bandwidth.
- **Packed vs split apples-to-oranges:** Comparing a tuned split `gate` + `up` pair against an untuned baseline without verifying total packed-vs-split step time hides extra kernel launch and activation-read overhead.
