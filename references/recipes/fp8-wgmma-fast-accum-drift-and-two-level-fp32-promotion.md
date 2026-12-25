# `fp8-wgmma-fast-accum-drift-and-two-level-fp32-promotion`

- **Op:** `gemm.projection`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Hopper/Blackwell FP8 WGMMA 14-bit fast-accumulation doubles issue throughput but inflates K=4096 RMS error 52.15x (3.02 vs 0.058) under outliers; promoting to FP32 registers every N=4 MMA groups (K=128) restores accuracy at ~0.85x speed, and capability checks must never rely on monotonic sm >= 100 inequalities.

## Mechanism & Math
1. **Two-level FP8 accumulation (`sm_90+` WGMMA):** Certain FP8 Tensor Core pipelines perform internal accumulation at reduced mantissa width (~13–14 bits total precision). Keeping all `K`-tiles in the fast-accum register state doubles TC issue throughput (`fast_accum`) but suffers severe cancellation/rounding drift (`1–2%` relative error on long `K` or outlier channels). Promoting the low-precision MMA partial accumulator into FP32 CUDA-core registers (`FFMA` / `F2F`) every $N=4$ MMA K-groups (`K_group = 128`) bounds rounding drift while paying only ~15% throughput overhead (`0.85×` vs `fast_accum`). On consumer Ada (`sm_89`), `QMMA.F32` already accumulates in FP32 (at half-rate vs `IMMA.16832.S8`), so `two-level` promotion is unnecessary there — prefer load-time repacked `IMMA.S8` for throughput or `QMMA.F32` when FP8 arithmetic is mandatory.
2. **Consumer vs Datacenter `sm_arch` capability cliff** (see `sm89-qmma-f16-acc-2x-ceiling-and-fp32-promotion` and `sm89-sm90-sm100-sm120-cross-rung-execution-cliffs`): Numeric `sm >= 90` or `sm >= 100` feature checks are **broken** for consumer GPUs:
 - `sm_120` (consumer Blackwell RTX 50xx) has `major=12 > 10` (`sm_100`), yet **does NOT support datacenter `tcgen05.mma`/TMEM/`WGMMA` or 2-CTA cluster multicast**, and throttles `dp4a` (`4.0 cyc` vs `2.0 cyc` on `sm_89`).
 - `sm_89` (consumer Ada) runs `QMMA.F32acc` at half-rate (`88.26 TFLOPS` vs `176.52 TOPS` `IMMA.S8`).
 - **Rule:** Gate hardware features by explicit architecture/capability tables (e.g., `has_tma`, `has_wgmma`, `has_tcgen05`, `has_imma_s4`), never monotonic `sm >= X` inequalities!

## Actionable Rule
1. On `sm_90`/`sm_100` FP8 GEMMs: default to `fast_accum` only for accuracy-tolerant inference verified `< 0.5%` rel-L2 against FP64/BF16; whenever rel-error `> 0.5%` (or on training/long-`K` projections), switch to two-level FP32 promotion every `N=4` MMA groups (`K=128`).
2. On `sm_89` (`Ada`): do not blindly emit FP8 `QMMA` over `IMMA.16832.S8`; benchmark `W8A8_G128` `IMMA` (`~102.8 TOPS`) vs `QMMA` (`54.7–102.9T`).
3. Replace every `sm >= 90` / `sm >= 100` capability guard with explicit per-architecture capability predicates distinguishing datacenter (`sm_90a`, `sm_100a`) from consumer GeForce (`sm_89`, `sm_120a`).

## Verification & Falsifier
- **Numerical probe (`probe_fp8_accum.py`, 64 rows × `K=4096` E4M3 with 8× outliers vs FP64 oracle):**
 - 13-bit mantissa `fast_accum`: `rms_err = 3.015674e+00`, `max_err = 1.082150e+01`.
 - Two-level promotion every `K=128` to 23-bit FP32: `rms_err = 5.783002e-02`, `max_err = 1.513821e-01` (**`52.15×` error reduction**).
 - Full FP32 accum (`sm_89` `QMMA.F32`): `rms_err = 6.406774e-06`, `max_err = 2.193451e-05`.
- **Falsifier:** Any FP8 kernel showing `> 0.5%` relative error against FP64 on `K >= 2048` despite exact input quantization indicates 14-bit fast-accum saturation; any runtime `CUDA_ERROR_INVALID_IMAGE` / illegal instruction on `sm_120` traces to monotonic `sm >= 100` TMA/TMEM gates.

## Pitfalls
- Applying a single global FP8 format or `fast_accum` toggle across `lm_head`, `mlp_down`, and sensitive first/last layers; always gate lossy accum/format changes per role and verify on long-`K` inputs.
