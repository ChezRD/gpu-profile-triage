---
id: single-launch-bytes-set-the-bandwidth-roofline
op: gemm.projection
technique: transfer-size-calibrated-bandwidth-roofline
bottleneck: memory-bandwidth
hardware: NVIDIA sm_100 (Blackwell)
regime: small-M weight-streaming GEMMs under CUDA graph replay reading a few MiB of weights per launch
verdict: ANTI
effect: On sm_100, cold-L2 single-launch memcpy reaches only 1.53 TB/s at 2 MiB, 3.49 TB/s at 8 MiB, and 6.42 TB/s at 512 MiB (80.3% of the 8 TB/s datasheet peak), so naive "% of 8 TB/s" overstated small-M projection headroom by 4-8x; incumbents already ran at 1.15x-1.97x of pure memcpy, and a 2,792-algorithm vendor GEMM sweep recovered only 0.248 ms/frame (+0.63% e2e).
model-scope: any model with small-M weight-streaming GEMMs (<32 MiB/launch: small-batch decode, diffusion denoisers, per-block projections)
preconditions: headroom claim relies on achieved DRAM bandwidth divided by datasheet peak; per-launch memory footprint sits below the memory-system saturation knee (~32 MiB on sm_100)
failure-modes: dividing by datasheet peak (8.0 TB/s) instead of measured attainable peak (6.42 TB/s) introduces 25% error before transfer size is counted; probing bandwidth with a multi-stage reduction (`sum`) adds a ~10 us fixed floor that reports 0.21 TB/s at 2 MiB; applying an isolated cold-L2 fixed launch cost (2.10 us) blindly to back-to-back in-graph pointwise kernels (1.95 us floor) or L2-resident intermediates overstates DRAM fusion savings
---

## Hardware & Mathematical Mechanism

Memory bandwidth on modern GPUs is **not** a flat horizontal line equal to the datasheet peak. Measuring single-launch coalesced copy (`2 * bytes` traffic, cold 126 MB L2) under CUDA graph replay on `sm_100` reveals two distinct ceilings:

| Traffic / launch | Latency (us) | Achieved BW | % of 8.0 TB/s datasheet |
|---:|---:|---:|---:|
| 2 MiB | 2.737 | 1.53 TB/s | 19.2% |
| 6 MiB | 4.106 | 3.06 TB/s | 38.3% |
| 8 MiB | 4.812 | 3.49 TB/s | 43.6% |
| 16 MiB | 7.414 | 4.53 TB/s | 56.6% |
| 32 MiB | 12.757 | 5.26 TB/s | 65.8% |
| 128 MiB | 44.457 | 6.04 TB/s | 75.5% |
| 388 MiB | 127.436 | 6.39 TB/s | 79.8% |
| 512 MiB | 167.165 | 6.42 TB/s | 80.3% |

1. **Attainable asymptotic peak is 6.42 TB/s (80.3% of datasheet 8.0 TB/s).**
2. **Below ~32 MiB, latency follows an affine fixed-overhead model:**
   $$t_{\text{launch}}(\mu\text{s}) \approx t_{\text{fixed}} + \frac{\text{bytes}}{\text{BW}_{\text{slope}}} \approx 2.10 + 0.167 \times \text{traffic}_{\text{MiB}}$$
   At 4 MiB, the fixed 2.10 us launch/ramp term dominates; no GEMM tile, cluster, or split-K choice can remove it.

Sizing small-$M$ ($M=144$) transformer projections against their own transfer-size memcpy floor exposes the illusion of naive "% of datasheet":

| Projection | DRAM traffic | Memcpy floor | Measured | Ratio to memcpy | Naive "% of 8 TB/s" |
|---|---:|---:|---:|---:|---:|
| `to_qkv` ($1024\to 3072$) | 7.48 MB | 3.29 us | 3.902 us | **1.19x** | 23.9% |
| `to_out` ($1024\to 1024$) | 2.71 MB | 2.53 us | 3.282 us | **1.30x** | 10.2% |
| `fc1` ($1024\to 4096$) | 9.89 MB | 3.67 us | 4.241 us | **1.15x** | 29.1% |
| `fc2` ($4096\to 1024$) | 9.89 MB | 3.67 us | 7.239 us | **1.97x** | 17.0% |

Even reducing all four projections to a physically impossible pure memcpy saves only **1.584 ms/frame** (5.5% of a 28.73 ms step). Exhaustively sweeping 2,792 vendor GEMM algorithm/tile/stage/cluster/split-K configurations recovered only **0.248 ms/frame (+0.63% e2e)**.

**Transfer refinements:**
- **Reshaping works by increasing bytes per launch, not tile layout:** Concatenating 33 shared-input adaLN projections jumped achieved bandwidth from 1.35 -> 6.05 TB/s because bytes/launch grew from **12.6 MB** (capped near 4.2 TB/s) to **407 MB** (capped near 6.4 TB/s, landing at ~95% of the transfer-size roof). Where projections consume distinct block activations, no concatenation exists.
- **In-graph fixed floor & L2 residency:** Back-to-back pointwise kernels inside a replayed CUDA graph overlap part of the launch ramp: `rope` / `residual` / `modulate_scale` measured **2.11 / 2.01 / 1.95 us** vs cold-L2 predictions of 2.16 / 2.19 / 2.20 us (ratios 0.98/0.91/0.89). Use **1.95-2.10 us** as the in-graph fixed floor. Moreover, when an intermediate tensor is L2-resident (e.g., 1.125 MiB logical FP32 in+out, only 0.585 MiB reaching DRAM), fusing a preceding normalization recovers only the fixed launch term (~1.14-1.23 ms/frame = 4.06-4.37%), not full DRAM byte savings.

## Actionable Rule

1. Calibrate a single-pass, cold-L2 coalesced copy latency ladder across $[1\text{ MiB}, 512\text{ MiB}]$ under CUDA graph replay on the target GPU and fit $t = t_{\text{fixed}} + \text{bytes} / \text{BW}_{\text{slope}}$.
2. Express every memory-bound kernel's gap as `measured_us / memcpy_floor(ncu_dram_bytes)`, never as `% of datasheet peak`.
3. Only pursue kernel substitution or tile search when `ratio >> 1.3x` **and** `(measured - memcpy_floor) * calls / e2e_time` exceeds the target speedup threshold.
4. When a kernel already sits near `1.1x-1.3x` of its transfer-size memcpy floor, the only lever that moves the curve is increasing **bytes per launch** (e.g., fusing shared-input projections or batching) or deleting launches altogether via fusion.

## Verification & Falsifier

- Measure `ncu` actual DRAM read+write bytes per launch (distinguishing logical tensor bytes from L2-filtered DRAM bytes) and compare against the calibrated copy ladder.
- For in-graph pointwise fusion ceilings, calibrate $t_{\text{fixed}}$ from the fastest measured back-to-back in-graph pointwise kernel (e.g., 1.95 us on `sm_100`), not an isolated cold launch.

## Pitfalls

- Never use a multi-stage reduction (`sum`) as a bandwidth probe: its ~10 us two-stage floor reports ~0.21 TB/s at 2 MiB and falsely makes GEMMs appear faster than DRAM.
- Quoting naive "% of datasheet peak" hides both the 20% asymptotic gap and the 3-5x small-transfer ramp penalty, misdirecting optimization onto already-optimal kernels.
- Fusing operators whose intermediate already hits in L2 removes only $t_{\text{fixed}}$ (~2 us/launch), not full logical-tensor DRAM time.
