---
id: simdgroup-flash-retile-is-mma-bound
op: attention.prefill
technique: simdgroup-mma-flash-attention-retiling
bottleneck: compute-bound
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: prefill, batch=1, 2048-query chunks, sliding window 1024, D=128, BF16, 8x8 simdgroup MMA under a bit-exact acceptance bar
verdict: ANTI
effect: Sweeping 18 bit-exact re-tiles (BQ 32/64/128 x BKS 16/32/64 x plain/prefetch/double-buffer) achieves at most 1.073x (1291 vs 1388 us, BQ=64/BKS=32) because 64 8x8 simdgroup MMAs per block already saturate the exact-preserving MMA ceiling (~18.6 TFLOP/s); only switching to non-bit-exact hardware tensor-matrix units yields 2.39x.
model-scope: dense GQA decoder
preconditions: Flash-attention prefill kernel issuing dense 8x8 simdgroup MMAs between barriers (64 MMAs per simdgroup per 16-key block), useful TFLOP/s already near the simdgroup-MMA rate, and bit-exactness forbidding instruction-unit substitution.
failure-modes: Benchmarking attainable speedup against the GPU's tensor-unit GEMM peak instead of the exact-preserving simdgroup-MMA peak; selecting BQ=128 or BKS=64 tiles (regress to 0.64-0.97x); double-buffering BKS=32 (requires 37.9 KB, exceeding the 32 KB threadgroup memory limit).
---

## Hardware & Mathematical Mechanism
In sliding-window BF16 prefill flash attention (`2048`-query chunks, window `1024`, `D = 128`, `32` queries/threadgroup, `16`-key blocks), each simdgroup executes **64 `8x8` simdgroup MMAs per 16-key block**, sustaining `~18.6 TFLOP/s` useful compute (`1385–1388 us` median).

Under a **bit-exact** acceptance constraint, every simdgroup must replay the exact same per-row sequence of `8x8` MMA accumulations over the same 16-key blocks. Re-tiling can vary only three axes:
- Queries per threadgroup (`BQ in {32, 64, 128}`)
- Key staging width (`BKS in {16, 32, 64}`)
- Staging schedule (plain, register prefetch, or double buffer)

None of these alter the `64` `8x8` simdgroup MMAs executed per 16-key block, which dominate core issue cycles:
- Across all **18 bit-exact re-tiles**, sharing staged K/V across 8–16 simdgroups, register prefetch, and double buffering improved latency by at most **`1.073x`** (`1291 vs 1388 us` at `BQ = 64, BKS = 32`).
- Wider tiles regressed: `BQ = 128` and `BKS = 64` ran **`0.64–0.97x`** (threadgroup-memory pressure and lower occupancy; `BKS = 64` consumes the full `32 KB` threadgroup limit, while double-buffering `BKS = 32` requires `37.9 KB > 32 KB`, restricting double buffering to `BKS = 16`).
- Only switching compute hardware from `8x8` simdgroup MMAs to dedicated **tensor-matrix units** broke the compute wall (`2.39x`), but tensor units group and round multiply-add products differently—changing the numerical class from bit-exact to faithful.

## Actionable Rule
1. Compute the incumbent kernel's **useful TFLOP/s** and compare it strictly against the peak throughput of the **instruction path permitted by the numerical contract** (simdgroup MMA for bit-exact; tensor-matrix units for faithful)—never against the chip's highest GEMM peak.
2. When a simdgroup-MMA attention kernel is already near its per-core MMA rate, cap expected gains from re-tiling, K/V staging, prefetch, and barrier amortization at `~1.05–1.10x`; do not invest in re-tiling expecting `>= 1.5x`.
3. To unlock `> 2x` speedups on MMA-bound prefill attention, change the instruction unit (to tensor-matrix units) and explicitly re-negotiate the acceptance bar from bit-exact to faithful (`<= 1` ULP).

## Verification & Falsifier
- **Useful-TFLOP/s roofline check:** Calculate `FLOPs_useful / t_kernel` (`4 * Q_active * W_eff * D * H / t`) and compare against a microbenchmarked `8x8` simdgroup-MMA saturation loop; if utilization approaches the simdgroup-MMA ceiling, re-tiling is bounded.
- **Threadgroup memory check:** Compute staging bytes before sweeping `(BQ, BKS, stages)` to reject configurations exceeding the hardware `32 KB` threadgroup limit (`37.9 KB` for double-buffered `BKS = 32`).

## Pitfalls
- **Wrong roofline denominator:** Comparing `18.6 TFLOP/s` simdgroup-MMA attention against a `> 50 TFLOP/s` tensor-unit GEMM peak creates a phantom `2.5x` optimization target that is mathematically unreachable without changing rounding semantics.
- **When re-tiling DOES help:** Low MMA density per barrier, tiny `head_dim`, or memory-bandwidth-bound shapes can still benefit from K/V staging and barrier reduction; measure useful TFLOP/s first to distinguish the two regimes.
