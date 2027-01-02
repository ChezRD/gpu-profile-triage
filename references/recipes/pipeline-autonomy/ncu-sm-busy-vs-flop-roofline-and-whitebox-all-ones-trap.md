# `ncu-sm-busy-vs-flop-roofline-and-whitebox-all-ones-trap`

- **Op:** `profiling.methodology`
- **Bottleneck:** `measurement`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Treating `sm__throughput` ("SM busy %") as FLOP roofline % mislabels concurrency-starved `1%-14.5%` FLOP-SoL kernels (`88%-92%` SM busy) as "at-roof", while in-kernel `absmax` probes confound `BATCH < MMA_N` padding garbage for 10x numeric over-amplification.

## Mechanism & Math
1. **SM-busy vs FLOP-SoL illusion:** `sm__throughput.avg.pct_of_peak_sustained_elapsed` (collected by `--set basic`) measures active warp/SM issue cycles, **not** useful Tensor Core / FMA arithmetic rate. A persistent, split-K, or spin-waiting kernel can sustain `88%–92%` SM busy while executing only `1%–14.5%` of peak Tensor Core FLOP/s (`FLOP_SoL = (2 * M * N * K / duration) / peak_FLOPS`).
2. **Padding-confounded white-box trace:** When `BATCH < MMA_N` (e.g., `BATCH=8 < 16` in clamped box loads), SMEM rows `[BATCH .. MMA_N-1]` hold stale/zero garbage. An unguarded in-kernel `absmax` across the full tile reads late-layer outliers or unmasked padding rows and falsely blames the MMA instruction.

## Actionable Rule
1. Never declare a kernel "compute-saturated / at-roof" from `--set basic` `sm__throughput`. Require instruction-level FLOP/TC counters (`sm__pipe_tensor_cycles_active`, `sm__sass_thread_inst_executed_op_*_pred_on.sum`) + `dram__bytes.sum` to place the kernel on `(AI, achieved TFLOP/s)` against hardware peaks.
2. When debugging numeric anomalies in custom MMA/GEMM kernels, gate `if constexpr` SMEM operand dumps strictly to valid rows (`m < M_real`) and first run a **standalone 1-CTA analytic reproducer with all-ones weights and inputs**, verifying `out[m, n] == K` identically before investigating MMA vs descriptor/padding bugs.

## Verification & Falsifier
- **Empirical case evidence:**
 - `a persistent block-scaled FP8/FP4 GEMM` read `88%–92%` SM-busy (`--set basic`) while true FLOP-SoL was `1%–14.5%` across `M=1..256` (concurrency-starved, not compute-exhausted).
 - Suspected `~10x` MMA over-amplification on `K=6144` GEMM was falsified by a standalone all-ones reproducer (`out == 6144`, `relL2 = 0.00182`) — the `~10x` reading came solely from `BATCH=8 < MMA_N=16` stale SMEM rows in an unguarded `absmax` trace.
- **Falsifier:** If `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active >= 80%` AND `achieved_TFLOPS / peak_TFLOPS >= 0.80`, the kernel is genuinely Tensor-Core saturated.

## Pitfalls
- Running `ncu --profile-from-start off` alongside runtime custom-op registration hooks can capture `0` kernels; prefer `--launch-skip <warmup> --launch-count <N> --kernel-name 'regex:...'`.
