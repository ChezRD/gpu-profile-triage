---
id: exact-fp32-gemv-from-bf16-weight-copy
op: gemm.projection
technique: bf16-storage-with-exact-fp32-gemv-order
bottleneck: memory-bandwidth
hardware: Apple M5 Ultra (80-core GPU, dual-die unified memory, 96 GB; generalizes to any GPU)
regime: single-row decode and multi-row speculative verify (L=3, B=1) for small FP32 GEMVs (controllers, MoE routers, gates) whose FP32 weights hold exact BF16 values
verdict: WIN
effect: Reading a pre-verified BF16 weight copy and widening to FP32 in registers while preserving the reference per-column reduction order halved weight bytes bit-identically: controller GEMVs cut verify 19.06 -> 17.80 ms and decode 15.30 -> 14.13 ms (+5.93% short-context, +5.05% long-context TPOT); router GEMV dropped 8.10 -> 5.72 us/call (-28.31 MB/cycle, +1.08% TPOT).
model-scope: any transformer or MoE model whose loader widens BF16 checkpoint weights (routers, controllers, gates) to FP32
preconditions: per-tensor representability check passes (`float32(bf16(w)) == w` bit-for-bit); custom kernel matches exact per-column K-accumulation order (`SM`, `TM`, shuffle tree) of the reference FP32 GEMV; shape divides tile cleanly (`K % (SM*TM) == 0`, `N % (4*TN) == 0`); grid launches one threadgroup row per `(batch, row)` to fill GPU cores
failure-modes: applying to weights with non-zero lower-16 mantissa bits (breaks exactness); folding all rows of a matrix into one threadgroup (leaves ~6 threadgroups on an 80-core GPU, +1.70 ms regression); aggressive column tiling (`TN=4` with prefetch `U=8`) causing register spills (+4.3 ms); shape crossing reference kernel's template dispatch threshold (e.g., `K >= 8192` and `N >= 2048` changing `SM`)
---

## Hardware & Mathematical Mechanism

Model checkpoints frequently store auxiliary projections (MoE routers, loop-mix controllers, gating matrices) in BF16, while runtime initialization widens them to FP32 so the GEMV runs in FP32. Because widening BF16 to FP32 only appends 16 zero mantissa bits, every weight satisfies $\text{fp32}(\text{bf16}(w)) \equiv w$. Storing a BF16 weight copy and widening each loaded value in registers halves DRAM bandwidth ($2\text{ B} \to 1\times\text{BF16}$ vs $4\text{ B}$ FP32) without altering a single FP32 operand bit.

To guarantee **bit-exact** outputs (zero ULP drift, even under multi-step autoregressive feedback), the custom GEMV must replicate only the parameters that affect floating-point associativity:
- **Order-determining (must match reference exactly):** threadgroup K-partition count `SM`, per-thread K-unroll `TM`, inner accumulation order (`thrM*TM + i*SM*TM + tm` with `i` outer, `tm` inner, `acc += v * w`), and SIMD tree reduction order (`simd_shuffle_down` by `SN*4`, `SN*2`, `SN*1`).
- **Order-invariant (free to tune for bandwidth/latency):** output-column tile `TN`, software prefetch depth `U`, removal of redundant per-iteration threadgroup barriers, and batching all `(batch, row)` slices into one dispatch (eliminating per-row launch, contiguous-copy, and concatenation ops).

Measured gains on an 80-core dual-die GPU:
- **Controller GEMVs** (`[2n,1,2304] @ [2n,2304,64]` and `[n,1,64] @ [n,64,4608]`): `TN=1`, `U=8`, no per-iter barrier, one dispatch across all verify rows cut verify `19.06 -> 17.80 ms`, decode `15.30 -> 14.13 ms`, and TPOT by `+5.93%` (1K context) / `+5.05%` (100K context).
- **MoE router GEMV** (`TM=1`): `8.10 -> 5.72 us/call` (`-0.114 ms` and `-28.31 MB` traffic per verify cycle, `+1.08%` TPOT).

## Actionable Rule

1. At weight-load time, test `float32(bf16(w)) == w` per tensor; materialize a BF16 weight copy and enable the BF16-read FP32-compute GEMV only for exact tensors, falling back to FP32 loads otherwise.
2. Audit the reference GEMV template selected for the target `(K, N)` shape; lock `SM`, `TM`, and SIMD shuffle reduction order identically, then tune `TN`, prefetch `U`, and barrier elimination.
3. Keep the dispatch grid wide—allocate one threadgroup row per `(batch, row)` rather than looping over all rows inside one threadgroup—so cold weight loads hide latency across all GPU cores and warm re-reads hit L2/SLC.

## Verification & Falsifier

- Assert exact bit-equality (`max |delta| == 0`, 0 differing bits) per GEMV call on real activations and weights, and across full decode + speculative-verify cycles.
- Benchmark paired alternating A/B runs on both short (1K) and long (100K) contexts; confirm DRAM traffic drop matches $2\text{ B} \times \text{numel}(W)$ per call.
- Falsifier: if widening `TN` or increasing `U` increases latency (e.g., `TN=4, U=8` adds `+4.3 ms`), inspect register count / spill metrics and revert to `TN=1`.

## Pitfalls

- Processing all rows of a small matrix (`K=2304, N=64`) in one threadgroup leaves only ~6 threadgroups on an 80-core dual-die GPU, starving memory-level parallelism (`+1.70 ms` regression).
- Hardcoding `SM`/`TM` across shapes without checking reference template boundaries (e.g., `K >= 8192` and `N >= 2048` switching `SM` to 4), which silently breaks bit-exactness on larger layers.
- Storing an extra BF16 copy without accounting for static memory overhead if the original FP32 tensor cannot be freed.
