# `attn-prefill-64k-compute-and-sfu-roofline`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** At 64K causal prefill on consumer Ada (`sm_89`), attention arithmetic intensity is ~26,214 FLOP/B (`149 ms` KV DRAM vs `25.51 s` `HMMA.F32`, `12.76 s` `HMMA.F16`, `6.38 s` `IMMA.S8`, and `1.59 s` SFU `MUFU.EX2` floor), making Tensor Core precision, causal block skipping, and `exp2` SFU count—not DRAM bandwidth—the sole determinants of prefill speed.

## Mechanism & Math
For causal attention with $L$ layers, $H_q$ query heads, $H_{kv}$ KV heads, head dimension $D$, and sequence length $S$:
- Causal FLOPs $= 2 L H_q S^2 D$. At $L=32, H_q=32, H_{kv}=8, D=128, S=65536$, this equals **1,125.90 TFLOPs** against **42.95 GB** of FP16 Q/K/V/O traffic (`AI = 26,214 FLOP/B`).
- On consumer Ada `sm_89` (34 SMs @ 2535 MHz): `HMMA.16816.F32` (FP32 acc) is half-rate at `44.13 TFLOP/s` (`25.51 s` floor), `HMMA.16816.F16` (FP16 acc) and `QMMA.16832.F32` peak at `88.26 TFLOP/s` (`12.76 s` floor; `17.01 s` at 75% efficiency), `IMMA.16832.S8` / `QMMA.16832.F16` peak at `176.52 TOP/s` (`6.38 s` floor), and SFU (`MUFU.EX2`, 16 ops/clk/SM) peaks at `1.379 T-ops/s` (`1.59 s` floor for 1 `exp2` per score — **25%** of the `IMMA` floor!).
- Note also the Ada GeForce asymmetry: `QMMA.F32acc` (`mma.m16n8k32.f32.e4m3.e4m3.f32`) runs at **half rate** (`88.26 TFLOP/s`, same as HMMA), whereas `IMMA.16832.S8` (`s32` acc) and `QMMA.F16acc` run at **full rate** (`176.52 TOP/s`).

## Actionable Rule
1. Never apply KV-only DRAM compression expecting to accelerate dense 64K prefill (`<1%` DRAM share); attack `2 * L * H_q * S^2 * D` FLOPs via: (a) causal upper-triangle block skipping (`n_block_max` clamped per `m_block`), (b) `IMMA.16832.S8` on `QK^T` (`2x` TC peak on `sm_89`), (c) lazy softmax rescaling (`RMARGIN`/`RTHRESH`) to cut `MUFU.EX2` + accumulator `FMUL`s, or (d) block-sparse indexing where task accuracy permits.
2. On `sm_89`, do **not** emit `ex2.approx.f16x2` expecting half SFU cost (it lowers to two `MUFU.EX2.F16` + `PRMT`), and do **not** rely on `QMMA.F32acc` for a 2× speedup over FP16 HMMA.

## Verification & Falsifier
- Empirical probe verified exact FLOPs (`1125.90 TFLOPs`), DRAM floor (`149.12 ms`), `HMMA.F32` floor (`25.51 s`), `HMMA.F16` floor (`12.76 s` / `17.01 s` @ 75%), `IMMA` floor (`6.38 s`), and SFU `MUFU.EX2` floor (`1.59 s`).
- Empirical probe falsified `ex2.approx.f16x2` SFU packing on `sm_89`, showing `MUFU.EX2.F16 R6, R0` + `MUFU.EX2.F16 R7, R0.H1` + `PRMT`.

## Pitfalls
- Oversizing `BM`/`BN` tiles (`BM=128` at `D=128/256`) blows `100 KB` SMEM/SM on `sm_89`, dropping occupancy to 1 CTA/SM and stalling latency hiding.
- Using `INT8` `PV` with fixed `p * 127` breaks long-context accuracy (see `int8-softmax-fixed-p127-underflow-collapse`).
