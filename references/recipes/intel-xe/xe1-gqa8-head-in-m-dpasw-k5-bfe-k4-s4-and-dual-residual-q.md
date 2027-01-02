---
id: xe1-gqa8-head-in-m-dpasw-k5-bfe-k4-s4-and-dual-residual-q
op: attention.decode
technique: xe1-gqa8-head-in-m-dpasw-k5-bfe-unpack-k4-s4-and-dual-residual-query
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX/XVE, OpenCL 3.0 NEO / IGC 26.44)
regime: long-context `G=8` GQA `Q@K^T` decode scoring (`KV=64K, H_kv=4, D=128`) with `K8`/`K5`/`K4` quantized KV caches and dual-residual 4-bit queries on Intel Xe1
verdict: WIN
effect: Packing all `G=8` GQA query heads of 1 decode token into `M=8` of `dpas.8x8` (`0` row padding, `0` spills) breaks `dp4a`'s compute wall on `KV=64K` (`0.238 ms`, `176 GB/s`) — **`K8 dpasw`** hits **`0.101 ms` (`414.9 GB/s`, `2.36x`)**, **`K5` unpacked with `104x` native `bfe` + `dpasw`** hits **`0.072 ms` (`439.7 GB/s`, `3.33x`, `+40%` vs `K8`)**, and **`K4 dpas.s4`** hits **`0.060 ms` (`421.6 GB/s`, `3.99x`)**; stacking dual-residual `Q = q1 + q2` on `dpas.s4` cuts logit MSE **`2.05x`** (`rel_L2: 0.1016 -> 0.0709`).
model-scope: any GQA (`G=4..8`) long-context LLM decode/verify attention kernel with 8-bit, 5-bit (`K5V5`), or 4-bit (`K4V4`) KV cache on Intel Xe1
preconditions: model uses GQA (`G >= 4`, ideally `G = 8`) with `D = 128` and quantized `K` cache (`K8`/`K5`/`K4`) where `dp4a` saturates XVE before GDDR6
failure-modes: scoring `G=8` GQA heads sequentially with `dp4a` caps effective KV throughput at `176 GB/s` (`42%` of GDDR6) instead of `415-440 GB/s` (`2.36-3.99x` slower); using naive shift-mask instead of `bitfield_extract_signed` (`bfe`) for 5-bit KV unpack; running single-pass 4-bit `Q` on `dpas.s4` when `2G <= 8` leaves `2.05x` logit MSE reduction unused
---

## Hardware & Mathematical Mechanism

Direct GPU-timestamp measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, H_kv=4, G=8, D=128, KV=65,536, OpenCL 3.0 NEO / IGC 26.44, 0 spills, 0 dmesg errors)`:

| `GQA G=8` `Q@K^T` Kernel (`KV=64K, H_kv=4, D=128`) | `ocloc disasm` (`tot / dpas / bfe / scr`) | GPU Time | Effective `K+S` BW | Speedup vs `dp4a` |
|---|---|---:|---:|---:|
| `k_gqa8_k8_dp4a` (`8` SGs x `dp4a`, `32 MiB` K) | `75 / 0 / 0 / 0` | `0.238 ms` | `176.0 GB/s` | `1.00x` (XVE-bound!) |
| **`k_gqa8_k8_dpasw`** (`G=8 -> M=8`, `4x dpasw.8x8`) | **`47 / 5 / 0 / 0`** | **`0.101 ms`** | **`414.9 GB/s` (GDDR6 peak)** | **`2.36x` WIN** |
| **`k_gqa8_k5_bfe_dpasw`** (`22 MiB` K5 + **`104x bfe`**) | **`417 / 5 / 104 / 0`** | **`0.072 ms`** | **`439.7 GB/s`** | **`3.33x` WIN (`+40%` vs K8!)** |
| **`k_gqa8_k4_dpas_s4`** (`16 MiB` K4, `2x dpas.s4`) | **`35 / 3 / 0 / 0`** | **`0.060 ms`** | **`421.6 GB/s`** | **`3.99x` WIN** |

- **Dual-Residual 4-Bit Query Precision (`D=128`, `4,096` vectors vs FP64):** Single 4-bit `Q` on `dpas.s4` yields `rel_L2 = 0.1016`; stacking `Q = q^(1)*s_1 + q^(2)*s_2` into `2G` rows of `M=8` cuts logit MSE **`2.05x`** (`rel_L2 = 0.0709`) at `0` extra `dpas.s4` ops whenever `2G <= 8` (`G <= 4`).

1. **Why `G=8` Head-in-M `dpas.8x8` Unlocks `2.36–3.99x` Even at `B=1` Decode:** Even for a single decode token (`M_tok = 1`), `G=8` GQA heads share the exact same `K` vector and therefore form an exact `8 x D` matrix that fills `rcount = 8` of Xe1's `dpas.8x8` (`M = 8`) with **zero padding**. While `dp4a` hits XVE throughput limits at `176 GB/s`, `dpasw.8x8` saturates DG2's full `415–440 GB/s` GDDR6 ceiling (`0.101 ms` for `K8`, `0.060 ms` for `K4`).
2. **Why `K5` + Native `bfe` + `dpasw` Hits `439.7 GB/s` (`3.33x` vs `dp4a`):** Because Xe1 lowers `bitfield_extract_signed(w, off, 5)` to a 1-op fast ALU `bfe` (`4.53 cyc`, `3,801 Gops/s`) that co-issues cleanly behind `dpasw.8x8` (`0` spills across `104` `bfe` ops!), unpacking 5-bit keys on the fly is 100% hidden by GDDR6 bandwidth (`0.072 ms`, `+40%` faster than `K8`!).

## Actionable Rule

1. **Route `GQA G=8` Decode/Verify `Q@K^T` Through Head-in-M `dpasw.8x8` / `dpas.s4` (Not `dp4a`):** Delivers `2.36x` (`K8`), `3.33x` (`K5` via native `bfe`), and `3.99x` (`K4` via `dpas.s4`) at `0` spills and `415–440 GB/s` effective GDDR6 bandwidth.
2. **Use `bitfield_extract_signed` (`bfe`) for `K5V5` Sub-Byte KV Unpacking Into `dpasw.8x8`:** `104` native `bfe` instructions hide completely behind GDDR6 reads (`0.072 ms` vs `0.101 ms` `K8`).
3. **Pack Dual-Residual `Q = q1 + q2` Into Unused `M`-Rows of `dpas.s4` When `2G <= 8`:** Cuts 4-bit attention logit MSE `2.05x` (`rel_L2: 0.1016 -> 0.0709`) with zero additional XMX instructions.

## Verification & Falsifier

- Inspect `ocloc disasm` for `k_gqa8_k5_bfe_dpasw` / `k_gqa8_k4_dpas_s4`: assert `0` spills, `dpas > 0`, and native `bfe` lowering; confirm effective `K+S` BW `>= 380 GB/s` on `KV >= 32K`.
- **Falsifier:** For MHA (`G = 1`), `dpas.8x8` wastes `7/8` of `M`-rows unless `M_tok >= 4..8` (speculative verify); keep `G = 1, B = 1` on `dp4a` GEMV.

## Pitfalls

- Assuming `B=1` decode attention is always memory-bound under `dp4a`: with `G=8` GQA heads sharing `K`, `dp4a` becomes XVE compute-bound at `176 GB/s` (`2.36x` below `dpasw.8x8`).
- Forgetting to VNNI-pack `K` along `D` (`4x i8` or `8x i4` per `int` word) when storing KV cache pages for `dpasw.8x8` / `dpas.s4`.

## Related Recipes

- [xe1-hidden-xve-bitops-bfe-bfn-sfu-xmx-clash-and-tmu-snorm8-dequant](xe1-hidden-xve-bitops-bfe-bfn-sfu-xmx-clash-and-tmu-snorm8-dequant.md)
- [xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity](xe1-xmx-dtype-matrix-vnni-layouts-sign-ftz-and-xe2-parity.md)
- [gqa-head-in-m-tile-and-tc-rowsum-prefill](../attention-kv/gqa-head-in-m-tile-and-tc-rowsum-prefill.md)
- [dual-residual-query-stacked-mma-for-4bit-attn](../attention-kv/dual-residual-query-stacked-mma-for-4bit-attn.md)
