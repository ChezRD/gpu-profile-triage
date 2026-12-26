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
- **Evidence (live RTX 4060 Ti `sm_89 @ 2535 MHz` NCU + SASS + exact FP64 + `sm_86` silicon):**
  - **Live `sm_89` NCU + SASS (`16,384 × 4,096` = `37.7 MiB > 32 MiB L2`, pure-register ALU `E2M1`/`UE4M3` unpack -> `mma.sync.aligned.m16n8k16`, `0 B` stack, `1%` `12σ` outliers vs FP64 ref):**
    - `1-warp / 16 rows` (`1-limb`): `214.8 us` (`DRAM = 85.23%`) -> `4-warp` (`200.6 us`, `90.79%`) -> **`8-warp split-K` (`198.5 us`, `DRAM = 91.80%`, `+8.2%` vs 1-warp)**.
    - **`1-limb` vs `2-limb` FP16 at `91%` DRAM:** `1-limb` (`col 0`: `198.5 us`, `38.15 MB` read, `1× HMMA`, `38` regs, `rel_L2 = 2.375e-04`, `max_err = 3.399e-01`) vs **`2-limb` (`col 0 + 1`: `200.5 us` = `+1.0%`, `38.19 MB` read, identical `1× HMMA` in SASS, `36` regs, `rel_L2 = 4.354e-07` = `545.6×` lower error, `max_err = 7.429e-04`!)**.
    - **Constant-cache LUT trap verified on `sm_89`:** placing the 16-entry `E2M1` table in `__constant__` (`LDC` serialization) regressed the exact same kernel **`3.56×`** (`198.5 -> 706.6 us`, `DRAM 91.8% -> 27.5%`).
  - **Exact IEEE-754 KL check (`4096 × 4096`):** weight FP16 unpack `max_err = 0.000e+00`; `1-limb` `softmax_KL = 1.978e-07` vs `2-limb` `softmax_KL = 4.594e-12` (**`43,000×`** lower — beating single-pass FP32 scalar `1.651e-11`).
  - **End-to-end `sm_86` 24 GB silicon:** 1 warp/16 rows regressed (`100` vs. `118 tok/s` scalar); 8-warp split-K hit `745 GB/s` (`121.2 -> 127.2 tok/s`); 2-limb cut forced-position top-1 flips `9/399 -> 5/399` (`median KL = 5.7e-5`).
- **Falsifier:** Measure effective DRAM GB/s (`bytes_read / kernel_us`) and forced-position KL vs. FP64/scalar on real outlier-heavy hidden states. Reject 1-limb FP16 if `rel_L2 > 1e-4` or top-1 flips exceed tolerance; reject `HMMA` decode if DRAM efficiency trails scalar decode or violates a Pure-INT kernel policy.

## Pitfalls
- **Putting the 16-entry `E2M1` decode LUT in `__constant__` memory:** divergent per-lane nibble indices serialize Constant Cache (`LDC`) and cut throughput **`3.56×`** on `sm_89` (`706.6` vs `198.5 us`); always decode `E2M1` via pure register bit-ops or warp-register `__shfl_sync` / `PRMT`.
- Requantizing an official `NVFP4` checkpoint into another 4-bit GGUF format incurs double quantization loss with zero decode bandwidth gain (same `0.5625 B/w` footprint).
- Measuring two-limb activation KL while simultaneously changing KV cache precision (e.g., FP16 -> FP8 KV adds `KL ~ 2.5e-3`, masking the `~5e-5` activation effect) invalidates the A/B comparison — always hold KV format fixed.
