# `nvfp4-ampere-tc-two-limb-fp16-input-and-warp-splitk`

- **Op:** `gemv.nvfp4`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On pre-Blackwell GPUs without native FP4 Tensor Cores (`sm_80`/`sm_86`/`sm_89`), `NVFP4` (`E2M1` + `UE4M3` block-16) weights dequantize **exactly** into FP16 registers (`0.0` rounding error) for `mma.m16n8k16.f32.f16` — and splitting the FP32 decode activation into **two FP16 limbs (`x_hi + x_lo`) placed in 2 of the 8 idle MMA columns** cuts relative L2 error **`506×`** (`KL` `43,000×`) at **zero extra MMA instructions or weight bytes**, while 8-warp split-K across 16 rows saturates DRAM (`745 GB/s`).

## Mechanism & Math
1. **Exact register-only NVFP4 weight decode to FP16:**
   - Every `E2M1` nibble is in `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}` (exact with at most 3 mantissa bits) and every `UE4M3` sub-block-16 scale lies in `[2^-10, 240]` (at most 4 mantissa bits).
   - Their product requires at most `7` mantissa bits and stays well inside normal FP16 exponent range (`10`-bit mantissa, `[-14, 15]` exponent), so `code × scale` converts into **exact FP16 directly in registers** (`0.0` rounding error, no decoded SMEM or global copy).
2. **Zero-cost two-limb FP16 activation splitting inside unused MMA columns:**
   - For `M=1` decode (or small `M <= 4` batches), `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` computes `N=8` output columns simultaneously, leaving columns `1..7` idle.
   - Splitting FP32 input $x$ into $x_{\text{hi}} = \text{fp16}(x)$ and residual $x_{\text{lo}} = \text{fp16}(x - x_{\text{hi}})$ expands effective activation mantissa from `11` bits to `~22` bits. Placing $x_{\text{hi}}$ in MMA column `0` and $x_{\text{lo}}$ in column `1` evaluates $W x_{\text{hi}}$ and $W x_{\text{lo}}$ in the **same single `HMMA.16816` instruction**, summing `d0 + d1` once at epilogue with zero extra weight reads or MMA cycles.
3. **8-warp split-K over 16 rows eliminates single-warp memory-latency stalls:**
   - Assigning only 1 warp to 16 rows stalls waiting on each 16-element block's global load before issuing the next, running slower than scalar decode (`100` vs. `118 tok/s`).
   - Striding `8` warps across `K` for the same 16 rows with lookahead prefetch keeps memory pipelines full (`745 GB/s` on `sm_86`) and reduces partial sums once in SMEM at epilogue.

## Actionable Rule
1. **Use exact register FP16 unpack + 2-limb MMA columns on pre-Blackwell FP16-TC NVFP4 decode engines** (whenever running native `NVFP4` checkpoints on `sm_80`/`sm_86`/`sm_89` without requantizing to a lossy second 4-bit format).
2. **Always parallelize across K with `>= 4–8` warps per 16-row tile** (`split-K` + next-block prefetch) so DRAM latency is hidden; never ship a 1-warp-per-16-row `HMMA` decode kernel.
3. **Respect architecture boundaries:** On Blackwell (`sm_100a`/`sm_120a`), route `NVFP4` directly to native hardware `OMMA.SF`/`UTCOMMA` (`K=64`, `.ue4m3`). Inside strict Pure-INT-only pipelines (`0 HMMA` policy), use `IMMA.16816` (`K=16`) or quality-gated `Macro-128` `IMMA.16832` instead of `HMMA`.

## Verification & Falsifier
- **Evidence (exact IEEE-754 calculation + `sm_86` silicon runs):**
  - **Exact IEEE-754 verification (`4096 × 4096`, `E2M1 × UE4M3` block-16, `N(0,1)` activations + `1%` `12σ` outliers vs. FP64 reference):**
    - Weight FP16 exactness: `max_err = 0.000e+00` (exact in FP16 registers).
    - `1-limb FP16` (`HMMA` col `0`): `max_err = 8.438e-02`, `rel_L2 = 2.016e-04`, `softmax_KL = 1.978e-07`.
    - **`2-limb FP16` (`HMMA` col `0 + 1`):** `max_err = 3.008e-04` (**`280×`** lower), `rel_L2 = 3.984e-07` (**`506×`** lower), `softmax_KL = 4.594e-12` (**`43,000×`** lower — beating single-pass FP32 scalar `rel_L2 = 1.091e-06`, `softmax_KL = 1.651e-11`).
  - **Silicon (`sm_86` 24 GB GPU):** 1 warp/16 rows regressed (`100` vs. `118 tok/s` scalar); 8-warp split-K hit `745 GB/s` and improved decode `121.2 -> 127.2 tok/s`. Two-limb FP16 reduced forced-position top-1 flips from `9/399` (1-limb) to `5/399` (`median KL = 5.7e-5`, smaller than TC attention's `1.7e-4`) and scored `74/96` on GSM8K vs. `73/96` scalar.
- **Falsifier:** Measure effective DRAM GB/s (`bytes_read / kernel_us`) and forced-position KL vs. FP64/scalar on real outlier-heavy hidden states. Reject 1-limb FP16 if `rel_L2 > 1e-4` or top-1 flips exceed tolerance; reject `HMMA` decode if DRAM efficiency trails scalar decode or violates a Pure-INT kernel policy.

## Pitfalls
- Requantizing an official `NVFP4` checkpoint into another 4-bit GGUF format incurs double quantization loss with zero decode bandwidth gain (same `0.5625 B/w` footprint).
- Measuring two-limb activation KL while simultaneously changing KV cache precision (e.g., FP16 -> FP8 KV adds `KL ~ 2.5e-3`, masking the `~5e-5` activation effect) invalidates the A/B comparison — always hold KV format fixed.
