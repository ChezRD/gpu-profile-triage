---
id: gemm-swiglu-epilogue-fusion
op: gemm.projection
technique: gemm-value-epilogue-swiglu-fusion
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: prefill, batched (B > 1) or long single-sequence (T >= 2048), BF16 dense MLP projections with GEMM M >= 2048
verdict: WIN
effect: Eliminates the standalone SwiGLU kernel (~3.9 ms across 36 layers at M=8192, 2I=19456) and halves output store traffic, cutting batched BF16 B=16x512 wall time by 7.0-9.6% (54.05 -> 50.27 ms; 1.20x vs two-kernel) and long B=1 8192-token prefill by 4.3% (68.2 -> 65.3 ms).
model-scope: dense GQA decoder
preconditions: Dense BF16 GEMM kernel supports a two-operand value epilogue with template-visible BLOCK_N >= 256 (M >= ~2048), [gate|up] weights are interleaved at BLOCK_N/2 granularity, and fusible GEMM throughput stays within ~4-5% of peak vendor BLAS.
failure-modes: Small M (< ~2048) selects unfusible BLOCK_N tiles (e.g. BLOCK_N=224 at M=1024); evaluating shape guards after lazy weight interleaving wastes gigabytes of VRAM (+7.53 GB across 32 layers) on an unused fallback; naive IEEE division in the epilogue erases store savings; forgetting to move the TMEM-empty barrier arrival to the halved last store causes deadlock.
---

## Hardware & Mathematical Mechanism
In a SwiGLU MLP, the fused `[gate|up]` projection produces `[M, 2I]` in registers/Tensor Memory (TMEM), writes `[M, 2I]` to HBM, and a separate memory-bound `silu(gate) * up` kernel immediately reads `[M, 2I]` back from HBM and writes `[M, I]`. At `M = 8192, 2I = 19456` on `sm_100`, that standalone round-trip costs `~0.11–0.14 ms/layer` (`~3.9 ms` over 36 layers).

Fusing SwiGLU into the dense GEMM **value epilogue** computes `silu(gate) * up` directly from TMEM/register accumulators and writes only `[M, I]`, eliminating the activation kernel and halving store traffic. Net end-to-end gain obeys:
`delta_t = t_silu_removed - (t_fusible_gemm - t_baseline_gemm)`
On `sm_100`, a header-compiled BF16 dense GEMM reaching `~0.96x` peak vendor BLAS gives `~3.9 ms - 0.7 ms = +3.2 ms` net savings (`B=16 x 512`: `54.05 -> 50.27 ms`, `B=16 x 128`: `14.20 -> 13.32 ms`, `B=1 T=8192`: `68.2 -> 65.3 ms`, `T=4096`: `-1.6%`).

Three hardware constraints determine whether the fusion holds:
1. **Two-operand TMEM tile geometry:** Post-cast single-operand epilogue hooks cannot express gated activations. Interleaving `[gate|up]` weights offline at `BLOCK_N / 2` granularity places each `(gate, up)` pair in the same accumulator tile (`up` at `+BLOCK_N / 2` TMEM columns), allowing the epilogue to load both operands, preserve TMA bank-group store geometry, halve the store trip count, and emit directly into a compact `[M, I]` buffer via an over-declared strided TMA descriptor `(M, 2I), stride (I, 1)`.
2. **Transcendental lowering:** The epilogue must use `0.5 * g * (1 + tanh(0.5 * g))` (`tanh.approx.f32`, 3 SASS instructions) rather than IEEE FP32 division (~60 SASS instructions); otherwise epilogue compute (`+0.009 ms/layer`) eats the store saving instead of flipping negative (`-0.0008 ms/layer`).
3. **Barrier safety:** Halving the TMA store loop count requires moving the TMEM-empty barrier arrival to the new final store iteration; leaving it on the original count deadlocks.

## Actionable Rule
1. Guard applicability (`M >= 2048` and fusible `BLOCK_N`) **before** performing any offline `[gate|up]` weight interleaving or JIT backend state construction—otherwise short-prompt serving (`T = 2..63`) allocates multi-gigabyte interleaved copies (`+7.53 GB` across 32 `[28672, 4096]` layers) only to fall back.
2. Interleave `[gate|up]` weights offline at `BLOCK_N / 2` column granularity once at load time, and bind the compact `[M, I]` output buffer with a strided TMA view to eliminate full-width `[M, 2I]` scratch.
3. Match two-kernel rounding intentionally (round accumulators to BF16 before FP32 activation) when bit-exact parity is required, or validate BF16 parity with hardware `tanh.approx.f32` lowering.
4. Probe each new `M` bucket once against tile-selection heuristics and fall back cleanly to the unfused path when heuristics pick an unfusible `BLOCK_N`.

## Verification & Falsifier
- **Epilogue vs identity-store microbenchmark:** Benchmark the fused-SwiGLU GEMM against the identical GEMM with an identity store at `M = 8192`; verify epilogue overhead is `<= 0 ms/layer`.
- **Long-prompt numerical check:** Run teacher-forced top-1 parity specifically at `T >= 2048` (`4k`, `8k`) since short validation suites (`T < 2048`) never trigger the fused path.
- **Short-prompt allocation check:** Execute a `T < 64` prefill and verify zero interleaved weight buffers are allocated (`< 10 MB` delta vs `> 7 GB` if unguarded).
- **Deadlock & sanitizer check:** Run `compute-sanitizer` across multiple `M` shapes to validate TMA bounds and TMEM-empty barrier arrivals.

## Pitfalls
- **FP8 irrelevance:** FP8 MLP pipelines typically already fuse `silu + per-token FP8 quantization` in a single downstream kernel, leaving no standalone SwiGLU HBM round-trip to remove.
- **Shape-keyed sentinel collision:** Selecting a compile-time SwiGLU epilogue purely by matching output dimension `SHAPE_N == sentinel` will silently corrupt any unrelated GEMM sharing the same `N`.
- **Uncompetitive base GEMM:** If the fusible GEMM trails peak vendor BLAS by `> 5%`, `t_gemm_deficit` exceeds `t_silu_removed` and fusion regresses end-to-end latency.
