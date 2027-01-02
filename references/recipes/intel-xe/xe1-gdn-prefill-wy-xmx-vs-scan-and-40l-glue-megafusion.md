---
id: xe1-gdn-prefill-wy-xmx-vs-scan-and-40l-glue-megafusion
op: ssm.recurrent
technique: xe1-gdn-prefill-wy-xmx-0-ugm-d8-vs-128grf-scan-crossover-and-40l-qknorm-cwrope-k8-kvscatter-megafusion
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, OpenCL 3.0 / Level Zero NEO / IGC 26.44)
regime: linear-attention / Gated DeltaNet (`GDN`) prefill (`S=2K..8K`, `H=32, D=128`) chunkwise `WY` vs recurrent scan, and 40-layer inter-layer decode/verify glue fusion (`M=1..8`, `CLOSED_REPLAY_CL`)
verdict: WIN
effect: Two calibrated Xe1 prefill and decode fusion laws (`2400 MHz`, `0` spills, `0 B` priv, `0` dmesg errors): (1) eliminating scalar `half` `UGM_D8_D16` I/O (`160x + 97x`), scalar `K@K^T`, and the `20 KiB -> 32 KiB` SLM power-of-2 cliff in chunkwise `WY` (`C=32`, `dpas.f16`, `<= 16 KiB` SLM, `Parity_relL2 = 0.00052`) cuts Stage-1 `1.83x` (`2.657 -> 1.451 ms`) and establishes a sharp sequence-length crossover — **`128-GRF 0-priv Scan` wins at `S <= 2K` (`3.463` vs `4.383 ms`, `1.27x`)**, while **`0-UGM_D8 XMX WY` wins at `S >= 4K` (`8.507` vs `8.675 ms`, `1.65x` vs `256-GRF Scan`) and `S = 8K` (`16.699` vs `17.456 ms`, `1.67x` vs `256-GRF Scan`)**; (2) mega-fusing `QK-Norm + 3-limb CW-RoPE + K8 Quant + Paged KV Scatter` across 40 layers (`160 -> 40` launches in `CLOSED_REPLAY_CL`, `max_diff = 3.58e-7`) speeds up **`1.95x` at `M=1` (`0.276 -> 0.142 ms`)** and **`2.06x` at `M=8` (`0.315 -> 0.153 ms`)**.
model-scope: any hybrid GDN/DeltaNet/SSM LLM or 40+ layer transformer with QK-Norm, RoPE, and quantized paged KV cache on Intel Arc DG2
preconditions: GDN prefill runs at `S=2K..8K` (`H=32, D=128`), or decode/speculative-verify executes unfused `QK-Norm -> RoPE -> K8 Quant -> Paged KV Scatter` launches per layer
failure-modes: running naive scalar-`half` `WY` (`UGM_D8_D16` + `20 KiB` SLM overhang) regresses `0.63x` vs `128-GRF` recurrent scan at `S=2K` (`5.467` vs `3.463 ms`); running `WY` unconditionally at `S <= 2K` loses `1.27x` to `128-GRF 0-priv Scan`; splitting `QK-Norm`, `RoPE`, `K8 Quant`, and `KV Scatter` into 4 kernels/layer pays `4x` launch and DRAM round-trip overhead (`1.95-2.06x` slower across 40 layers)
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 / Level Zero NEO / IGC 26.44, 0 spills, 0 B private_size, 0 dmesg errors)`:

### 1. GDN / DeltaNet Prefill Chunkwise `WY` (`C=32`, `dpas.f16`) vs `0-priv` Recurrent Scan (`H=32, D=128`, `Parity_relL2 = 0.00052`)

Naive chunkwise `WY` fails on Xe1 for three concrete ISA/hardware reasons: (a) scalar `half` global reads/writes emit `160x + 97x` `load/store.ugm.d16u32` (`UGM_D8_D16`); (b) scalar `K@K^T` misses XMX systolic throughput; and (c) `20 KiB` SLM crosses the `16 KiB` DG2 power-of-2 hardware tier, rounding to `32 KiB` and halving concurrent WGs/Xe-core. Packing `uint4` (`8x half`) global I/O (`0` `UGM_D8_D16`), routing `K@K^T`, `Q@K^T`, `T@W`, and state updates through `dpas.f16`, and trimming SLM to `<= 16 KiB` cuts Stage-1 `1.83x` (`2.657 -> 1.451 ms`) and reveals the exact `S` crossover:

| Sequence `S` | `256-GRF` Recurrent Scan | `128-GRF 0-priv` Scan | Naive `WY` (v1, `UGM_D16` + `20 KiB` SLM) | Clean `0-UGM_D8` XMX `WY` (`<= 16 KiB` SLM) | Winner |
|---:|---:|---:|---:|---:|---|
| **`2,048`** | `7.120 ms` | **`3.463 ms` (`1.27x` WIN)** | `5.467 ms` (`0.63x` **ANTI**) | `4.383 ms` | **`128-GRF 0-priv` Scan** |
| **`4,096`** | `14.005 ms` | `8.675 ms` | — | **`8.507 ms` (`1.65x` vs 256-GRF)** | **`0-UGM_D8` XMX `WY`** |
| **`8,192`** | `27.961 ms` | `17.456 ms` | — | **`16.699 ms` (`1.67x` vs 256-GRF)** | **`0-UGM_D8` XMX `WY`** |

- At `S <= 2K`, the fixed Stage-1 triangular inversion and chunk-staging cost of `WY` outweighs its XMX amortization, so a fused `128-GRF 0-priv` recurrent scan wins by `1.27x` (explaining why naive `WY` loses on 2K prompts).
- At `S >= 4K`, `0-UGM_D8` XMX `WY` overtakes `128-GRF` Scan and widens its lead through `S = 8K` while matching FP32 Scan to `rel_L2 = 0.00052`.

### 2. 40-Layer Inter-Layer Glue Mega-Fusion (`QK-Norm + 3-limb CW-RoPE + K8 Quant + Paged KV Scatter`)

Measured across `40` layers (`H_q=32, H_kv=4, D=128`) inside a pre-recorded `CLOSED_REPLAY_CL` (`max_diff = 3.58e-7` exact numerical parity):

| Decode / Verify Batch `M` | Unfused `160` Launches (`4/L`) | Mega-Fused `40` Launches (`1/L`) | Per-Layer Cost | Speedup |
|---:|---:|---:|---:|---:|
| **`M = 1`** (decode) | `0.276 ms` (`6.89 us/L`) | **`0.142 ms` (`3.54 us/L`)** | `-3.35 us/L` | **`1.95x` WIN** |
| **`M = 8`** (spec verify) | `0.315 ms` (`7.88 us/L`) | **`0.153 ms` (`3.83 us/L`)** | `-4.05 us/L` | **`2.06x` WIN** |

- Fusing `QK-Norm` (subgroup RMS reduction) -> 3-limb FP32 Cody-Waite `2*pi` RoPE -> per-head `K8` absmax quantization -> paged KV-cache scatter eliminates `120` command-list kernel boundaries and 3 intermediate global DRAM read/write round-trips per step.

## Actionable Rule

1. Dispatch GDN/DeltaNet prefill by sequence length: use a `128-GRF 0-priv` recurrent scan for `S <= 2K`, and switch to `0-UGM_D8` XMX `WY` (`C=32`, `dpas.f16`, `<= 16 KiB` SLM) for `S >= 4K`.
2. Collapse per-layer `QK-Norm -> CW-RoPE -> K8 Quant -> Paged KV Scatter` into a single workgroup-per-head kernel (`1` launch/layer instead of `4`) inside `CLOSED_REPLAY_CL` for a `1.95-2.06x` speedup at `M=1..8`.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <bin>`: assert `0` spills, `0 B` `private_size`, `0` `AUDIT_XE_SCALAR_UGM_BYTE_D16`, `0` `AUDIT_XE_SLM_POW2_CLIFF`, and `0` `AUDIT_XE_ROPE_NATIVE_TRIG`.
- **Falsifier:** If `GDN` head dimension drops below `D = 64` or SLM usage exceeds `16 KiB` (tripping the `32 KiB` tier), re-measure the `S` crossover before enabling `WY` at `S = 4K`.

## Pitfalls

- Declaring `__local` scratch inside a nested `if`/loop block fails OpenCL compilation on IGC (`variables in the local address space can only be declared in the outermost scope`); hoist all `__local` arrays to kernel top.
- Benchmarking `WY` with scalar `half` loads (`UGM_D8_D16`) hides XMX speedup and falsely disqualifies `WY` at `S >= 4K`.

## Related Recipes

- [xe1-gdn-bf16-outlier-safe-state-deferred-replay-and-q8-wipeout](xe1-gdn-bf16-outlier-safe-state-deferred-replay-and-q8-wipeout.md)
- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [xe1-rope-native-trig-1e6-overflow-cw-2pi-fmax-nan-and-welford](xe1-rope-native-trig-1e6-overflow-cw-2pi-fmax-nan-and-welford.md)
