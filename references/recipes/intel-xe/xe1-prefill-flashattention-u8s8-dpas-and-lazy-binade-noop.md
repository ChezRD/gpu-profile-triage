---
id: xe1-prefill-flashattention-u8s8-dpas-and-lazy-binade-noop
op: attention.prefill
technique: xe1-prefill-flashattention-u8-p-s8-v-dpas-and-lazy-binade-evaluation
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, OpenCL 3.0 NEO / IGC 26.44)
regime: long-context causal prefill FlashAttention (`S=2K..8K, H=8, D=128`) on Intel Xe1 XMX (`256-GRF`, `0` spills, `0 B` priv)
verdict: WIN
effect: Replacing `dpas.f16` (`109 TFLOPS`, `K=16`, `16 KiB` SLM) with pure-INT8 `Q@K^T` (`dpas.s8`, `218 TOPS`) + register-local unsigned `u8(P)@s8(V)` (`dpas.u8.s8`, `218 TOPS`, `K=32`, `6 KiB` SLM, zero `absmax` since `P in [0, 1]`) speeds up causal prefill FlashAttention **`1.63-1.67x`** (`S=2K: 1.065->0.652 ms`, `S=4K: 3.545->2.151 ms`, `S=8K: 12.695->7.607 ms`, `18.1 TOPS`) at **`rel_L2 = 0.00424` (`cos = 0.999991`, `1.51x` lower MSE than signed `s8(P)`)**; conversely, CUDA FA4's conditional lazy-binade `O *= alpha` skip is bit-exact (`0.00e+00`) yet only **`1.01x`** on Xe1 (`12.695->12.596 ms` at `S=8K`).
model-scope: any causal prefill transformer attention kernel (`D=128`) targeting Intel Arc DG2 / Xe1 XMX
preconditions: prefill sequence length `S >= 2048` where causal `Q@K^T` and `P@V` are compute/XMX-bound and `Q`/`K`/`V` can be quantized to `int8`
failure-modes: running `P@V` in `dpas.f16` leaves half of Xe1's `218 TOPS` XMX throughput and `2.67x` SLM capacity on the table; quantizing nonnegative softmax probabilities `P in [0, 1]` to signed `s8` (`0..127`) wastes 1 bit of precision (`1.51x` higher MSE) vs unsigned `u8` (`0..255`) in `intel_sub_group_u8_i8_matrix_mad_k32`; expecting CUDA FA4 lazy-binade `O *= alpha` skipping to deliver double-digit gains on Xe1 `8`-row `dpas` tiles
---

## Hardware & Mathematical Mechanism

Direct GPU-timestamp measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, H=8, D=128, causal FlashAttention, 256-GRF, 0 spills, 0 B priv, 0 dmesg errors)`:

| Prefill Causal Attention (`H=8, D=128`) | `S = 2048` | `S = 4096` | `S = 8192` | SLM / WG | Speedup vs `f16_eager` |
|---|---:|---:|---:|---:|---:|
| `k_fa_f16_eager` (`dpas.f16`, `K=16`) | `1.065 ms` (`8.1 T`) | `3.545 ms` (`9.7 T`) | `12.695 ms` (`10.8 T`) | `16 KiB` | `1.00x` |
| `k_fa_f16_lazy` (conditional `O *= alpha` skip) | `1.050 ms` (`8.2 T`) | `3.526 ms` (`9.7 T`) | `12.596 ms` (`10.9 T`) | `16 KiB` | `1.01x` (`0.00e+00` err) |
| **`k_fa_u8s8_lazy` (`dpas.s8` + `dpas.u8.s8`, `K=32`)** | **`0.652 ms` (`13.2 T`)** | **`2.151 ms` (`16.0 T`)** | **`7.607 ms` (`18.1 T`)** | **`6 KiB`** | **`1.63-1.67x` WIN** |

- **Accuracy vs FP64 (`S=256, D=128` causal attention):**
  - **`u8(P) @ s8(V)` (`0..255` unsigned `P`):** **`rel_L2 = 0.00424` (`cos = 0.999991`)**.
  - `s8(P) @ s8(V)` (`0..127` signed `P`): `rel_L2 = 0.00521` — unsigned `u8` cuts MSE **`1.51x`** for free!

1. **Why `u8(P) @ s8(V)` (`dpas.u8.s8`) Is Ideal for Xe1 Prefill:** Softmax probabilities `P = exp2(S - m_vec)` lie strictly in `[0, 1]` with known peak `1.0`, so quantizing `P` in registers via `as_uint(convert_uchar4_sat_rte(p4 * 255.0f))` requires **zero `absmax` reductions**. Feeding `uint8` `P` and `int8` `V` into `intel_sub_group_u8_i8_matrix_mad_k32` doubles XMX rate (`218 TOPS` vs `109 TFLOPS`), halves `dpas` issue count (`K=32` vs `K=16`), halves `K`/`V` GDDR6 bytes, and shrinks SLM from `16 KiB` to `6 KiB`.
2. **Why Lazy-Binade `O *= alpha` Skip Yields Only `1.01x` on Xe1:** Each `SIMD8` subgroup computes an `8`-row `dpas` tile (`Br_sg = 8`). Skipping `O *= alpha` requires **all 8 rows** to have `row_m <= m_vec`; whenever any single row updates its maximum, the entire tile rescales, and the 64 FP32 multiplies largely overlap behind `SFU` (`native_exp2`) and `dpas` latency.

## Actionable Rule

1. Use `dpas.s8` (`Q@K^T`) + unsigned `u8(P)@s8(V)` (`intel_sub_group_u8_i8_matrix_mad_k32(uint8, int8, int8)`) for Xe1 prefill FlashAttention (`1.63–1.67x` speedup, `cos = 0.999991`, `2.67x` less SLM).
2. Always pass `uint8` (unsigned `0..255`) — never signed `int8` (`0..127`) — for quantized softmax probabilities `P`, gaining `1.51x` MSE reduction at identical `218 TOPS` rate.
3. Do not invest complex divergence logic in CUDA-style lazy-binade `O *= alpha` skipping on Xe1 (`1.01x`); prioritize integer `dpas.u8.s8` and `block_read8` tiling first.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <kernel_bin>` and assert `spills=0`, `priv=0`, `xmx_scl_slm=0`, and `dpas(XMX) > 0`.
- Validate `u8(P)@s8(V)` output against FP64 reference (`rel_L2 < 0.01`, `cos > 0.9999`).
- **Falsifier:** On long-context heads with extreme attention-sink sparsity where a single initial sink token dominates `m_vec` across `>95%` of subsequent KV tiles, lazy `O *= alpha` skipping can save slightly more than `1%` when `D` accumulators are larger (`D=256`).

## Pitfalls

- Passing `int8` instead of `uint8` as operand `A` to `intel_sub_group_u8_i8_matrix_mad_k32` fails compilation in OpenCL NEO (`CTHeader.h` requires `uint8` for `u8` operand `A` and signed `int8` accumulator).
- Storing `O[8 x 128]` in 128-GRF mode spills to private scratch; split `D` across `2` halves (`64` D-cols per pass) or compile with `-cl-intel-256-GRF-per-thread` and verify `spills=0`, `priv=0`.

## Related Recipes

- [xe1-gqa8-head-in-m-dpasw-k5-bfe-k4-s4-and-dual-residual-q](xe1-gqa8-head-in-m-dpasw-k5-bfe-k4-s4-and-dual-residual-q.md)
- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
- [lazy-binade-softmax-rebase-skips-acc-rescale](../attention-kv/lazy-binade-softmax-rebase-skips-acc-rescale.md)
