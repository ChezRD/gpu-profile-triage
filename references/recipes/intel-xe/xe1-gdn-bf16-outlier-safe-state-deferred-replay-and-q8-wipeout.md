---
id: xe1-gdn-bf16-outlier-safe-state-deferred-replay-and-q8-wipeout
op: ssm.recurrent
technique: xe1-gdn-bf16-packed-state-outlier-safety-and-non-mutating-deferred-replay
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, OpenCL 3.0 / Level Zero NEO 26.44)
regime: recurrent GDN / DeltaNet state compression (`FP32` vs `BF16` vs `FP16` vs `Q8`) under heavy-tailed outliers and `M=8/16` speculative verify rollback on Intel Xe1
verdict: WIN
effect: On `30`-layer GDN (`H=32, 128x128`, `acm-g10 @ 2400 MHz`), splitting `D_k=128` across `4` k-quarters (`0 B` priv) + packing `2x bf16` in `uint` (`0` `UGM_D8_D16`) beats naive `priv=4096B` + `ushort` by **`2.71x`** (`1.164->0.429 ms`) and cuts `M=1` latency **`1.72x`** vs `FP32` (`0.737->0.429 ms`, `-30 MiB` VRAM); under heavy-tailed `100x` bimodal sink outliers (`256` steps vs FP64), **`BF16` is the ONLY safe compressed state (`NonOutlier S rel_L2 = 0.00658`, `0` overflow on `80K` spikes)**, whereas **`Q8 per-128` wipes out `100.0%` (`rel_L2 = 1.00000`)**, **`Q8 per-32` loses `48.0%`**, **`Q8+FWHT128` smears the spike (`1.13318`)**, and **`FP16` overflows to `Inf->NaN`**; pairing `BF16` state with **Non-Mutating Deferred-Replay** (`M=8, n_accept=4`) cuts speculative verify **`2.01x`** vs FP32 snapshot-copy (`2.613->1.302 ms`, `-90 MiB` VRAM).
model-scope: any hybrid GDN / DeltaNet / linear-attention LLM (dense or MoE) running decode or speculative verify on Intel Xe1
preconditions: model maintains per-layer `H x D_k x D_v` recurrent state matrices (`60+ MiB` in FP32 across 30 layers) that exceed L3 and must survive heavy-tailed channel/sink outliers and speculative rollbacks
failure-modes: compressing recurrent state to `Q8` (per-128, per-32, or even FWHT-rotated) destroys `48-100%` of non-outlier recurrent memory whenever a single `100x` sink outlier enters a column; compressing to `FP16` hits `Inf->NaN` above `65,504`; keeping `float s[128]` in one thread triggers `priv=4096B` (`2.71-4.11x` slower); using scalar `ushort` BF16 loads hits `UGM_D8_D16`; cloning `60 MiB` state snapshots for speculative rollback wastes `2.01x` time and `+60 MiB` VRAM
---

## Hardware & Mathematical Mechanism

Direct silicon measurements (`Intel Arc A750, locked 2400 MHz, 30 layers x 32 heads x 128x128, 0 B priv, 0 UGM_D8_D16, 0 dmesg errors`) paired with a 256-step FP64 heavy-tail outlier stress suite:

### 1. Recurrent State Outlier Stress Test (`256` Steps vs FP64 — Non-Outlier Memory Survival `S[1..127]`)

| State Format | Gaussian (No Outliers) | Heavy Channel (`20x k` + `25x v`) | **Extreme `100x` Bimodal Sink** (`S[1..127] rel_L2`) | **`80K` Spike** (`> 65,504`) | Verdict |
|---|---:|---:|---:|---|---|
| **`BF16` (`2x` packed `uint`)** | `0.00653` | **`0.00671`** | **`0.00658` (`0.66%` — SAFE!)** | **`SAFE` (`3.4e38` range)** | **WIN** |
| `FP16` (`5`-bit exp) | `0.00080` | `0.00078` | `0.00093` | **`Inf -> NaN` CRASH!** | **ANTI (overflow risk)** |
| `Q8 per-128` (`1` scale/col) | `0.02537` | `0.04033` | **`1.00000` (`100%` WIPEOUT!)** | clipped | **ANTI** |
| `Q8 per-32` (`4` scales/col) | `0.02014` | `0.02705` | **`0.47959` (`48%` WIPEOUT!)** | clipped | **ANTI** |
| `Q8 + FWHT128` (Hadamard) | `0.02507` | `0.02345` | **`1.13318` (SMEARS SPIKE!)** | clipped | **ANTI** |

### 2. Silicon Throughput & Speculative Verify Rollback (`30` GDN Layers, `CLOSED_REPLAY_CL`, `2400 MHz`)

| GDN Kernel / Verify Mode (`30L x 32H x 128x128`) | Latency | VRAM State | Speedup |
|---|---:|---:|---:|
| Naive `BF16` (`priv=4096B` + scalar `ushort` `UGM_D8_D16`, `M=1`) | `1.164 ms` | `30 MiB` | `0.37x` (**ANTI**) |
| Clean `FP32` `4`-quarter `0-priv` (`M=1`, `120 MiB RW`) | `0.737 ms` | `60 MiB` | `1.00x` |
| **Clean `BF16` `4`-quarter packed `uint` `0-priv` (`M=1`, `60 MiB RW`)** | **`0.429 ms`** | **`30 MiB`** | **`1.72x` WIN (`2.71x` vs `priv`)** |
| Naive Snapshot-Copy Rollback (`FP32, M=8, n_acc=4`, `+60 MiB` snap) | `2.613 ms` (`653 us/acc`) | `120 MiB` | `1.00x` (**ANTI**) |
| Non-Mutating Deferred-Replay (`FP32, M=8, n_acc=4`, `0` snap) | `1.845 ms` (`461 us/acc`) | `60 MiB` | `1.42x` vs Snap |
| **Non-Mutating Deferred-Replay (`BF16, M=8, n_acc=4`, `0` snap)** | **`1.302 ms` (`326 us/acc`)** | **`30 MiB`** | **`2.01x` vs Snap (`-90 MiB`!)** |
| Non-Mutating Deferred-Replay (`BF16, M=16, n_acc=4` / `tau=6.5`) | `1.715 ms` (`264 us/tok`) | `30 MiB` | `2.80x` vs `FP32 M=1` |

1. **Why `BF16` Beats Both `Q8` (Even FWHT-Rotated!) and `FP16` Under Real Outliers:** Linear block quantization (`Q8`) shares one exponent across `32-128` entries; a single `100x` sink outlier sets `sc = 100/127 = 0.79` and zeros out every `0.2`-scale memory entry in that block (`100%` wipeout). Hadamard rotation (`FWHT128`) spreads the `100x` spike into `~8.8` amplitude across all 128 entries, raising quantization noise above the `0.2` signal (`rel_L2 = 1.133`!). `BF16` gives every element an independent 8-bit exponent (`FP32` dynamic range) so small signals survive at `0.66%` error right next to `100x` or `80K` spikes.
2. **Eliminating `priv=4096B` + Snapshot Rollback:** Splitting `D_k=128` across `4` k-quarters (`256` threads/WG = `64` v-cols x `4` quarters, `32` floats/thread in registers, 4-way SLM sum) removes `priv=4096B` completely (`2.71–4.11x` faster). Running `Verify(M)` read-only (`WRITE_STATE=0`) followed by a single `Commit(n_accept)` pass eliminates both `60 MiB` snapshot buffers and `2x` D2D state copies (`2.01x` faster).

## Actionable Rule

1. Compress GDN/SSM recurrent state to **packed `uint` `2x BF16`** (`0` `UGM_D8_D16`, `0 B` priv via `4` k-quarters, FP32 in-register accumulation) — never `Q8` (catastrophic outlier wipeout) and never unguarded `FP16` (`Inf->NaN` overflow).
2. Always evaluate recurrent state compression under heavy-tailed `100x` bimodal sink outliers (checking non-outlier subspace `rel_L2`), never only on uniform/Gaussian noise.
3. For speculative verify on GDN layers (`M=8/16`), use **Non-Mutating Deferred-Replay** (`Verify(M, RO)` -> `on_gpu_accept` -> `Commit(n_accept, RW)`) instead of state snapshot copies.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <kernel_bin>` and assert `spills=0`, `priv=0`, `ugm_d8_16=0`.
- Run a 256-step heavy-tail `100x` bimodal sink test against FP64 and require `NonOutlier S rel_L2 < 0.01` and `0` NaN/Inf.
- **Falsifier:** If a model explicitly bounds `|S|` below `100` via activation clamping and splits top-`k` outlier channels into a separate FP32 residual table, `Q8` on the residual channels could be re-evaluated — validate under real token traces before adopting.

## Pitfalls

- Validating `Q8` GDN state only on uniform/Gaussian inputs (`rel_L2 = 0.023`) hides `100%` memory wipeout under real LLM sink-token spikes.
- Declaring `float s[128]` with partial `#pragma unroll 8` in OpenCL NEO pushes the entire array into `4096 B` private memory (`2.71–4.11x` slowdown).

## Related Recipes

- [xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv](xe1-tile-major-moe-l3-dedup-256grf-gdn-state-and-wy-bininv.md)
- [non-mutating-deferred-state-rollback](../speculative-decode/non-mutating-deferred-state-rollback.md)
- [gdn-deferred-replay-conv-ring-and-bank-parity](../speculative-decode/gdn-deferred-replay-conv-ring-and-bank-parity.md)
