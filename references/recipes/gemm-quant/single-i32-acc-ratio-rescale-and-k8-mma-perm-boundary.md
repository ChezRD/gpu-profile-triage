# `single-i32-acc-ratio-rescale-and-k8-mma-perm-boundary`

- **Op:** `gemm.projection`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Keeping **one** `int32` accumulator across multi-segment `IMMA.16832.S8` tiles via ratio rescaling with row-max floor `kQ8Floor = 1/16` eliminates **`112 B` stack spills (`81 STL + 54 LDL -> 0/0`)** at **`relL2 = 8.15e-08`** (vs **`4.73e-02`** without floor!); separately, `mma.m16n8k16` on `sm_89` is bit-exact for **within-`K=8`** lane permutations (`0` errs) but **breaks** across the `K=8` boundary (`30,308–31,602` errs, unlike single-pass `sm_121a`).

## Mechanism & Math
1. **Single-`int32`-accumulator multi-segment `IMMA.16832.S8` with `kQ8Floor = 1/16`:**
   - Standard multi-segment (`kQSeg = 512`) INT8 GEMM holds both `int32 c[NT][4]` and `float f[NT][4]`, doubling accumulator registers (`128` live GPRs at `NT = 16`, spilling `112 B` at 2 CTAs/SM).
   - Flooring every segment scale at `s[seg] = max(amax_seg, amax_row / 16.0f) / 127.0f` caps inter-segment rescale ratios `r = s[seg-1] / s[seg] ∈ [1/16, 16]`, enabling a **single** `int32 c[NT][4]` rescaled at each segment boundary via `c = __float2int_rn((float)c * r)` with one FP32 scale multiply at the epilogue.
   - Without the `1/16` floor, a `64×` jump between segments either overflows `int32` or destroys 24-bit mantissa precision when multiplying back down.
2. **`mma.m16n8k16.row.col.f32.f16.f16.f32` `K=8` sub-pass boundary on `sm_89`:**
   - Ada `sm_89` executes `m16n8k16` as **two sequential `K=8` sub-passes**: `(a0, a1, b0)` covers `K=0..7` and `(a2, a3, b1)` covers `K=8..15`.
   - Permuting operands **within** each `K=8` half preserves bitwise `0-ULP` equality; swapping the two `K=8` halves or moving elements across `K=8` changes IEEE-754 intermediate rounding order and breaks bit-exactness (unlike single-pass architectures such as `sm_121a`).

## Actionable Rule
1. In multi-segment `IMMA.16832.S8` GEMMs where dual `(int32 + float)` accumulators spill or drop an occupancy tier, switch to one `int32` accumulator rescaled with `kQ8Floor = 1/16` (`s[seg] >= amax_row / 16`), and verify `rel-L2` under adversarial `64×` segment spikes.
2. Never assume full-`K=16` operand permutation invariance for `mma.m16n8k16` on Ampere/Ada (`sm_80..sm_89`): restrict sparse K-slot repacking and bit-exact tree permutations strictly within each `K=8` sub-pass.

## Verification & Falsifier
- **Silicon + SASS (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `single_i32_acc` (`256 × 1024 × 4096`, `16× m16n8k32 = 64` acc regs, `64×` scale spike across segments):
    - `dual (int32 + float)`: `0.143 ms`, `REG:128`, **`STACK:112 B`, `STL:81`, `LDL:54`**.
    - **`floor16` (`kQ8Floor = 1/16`):** **`0.135 ms` (`1.06×`), `REG:128`, `STACK:0 B`, `STL:0`, `LDL:0`, `relL2 = 8.15e-08`**.
    - `floor0` (`floor = 0`): `0.135 ms`, `STACK:0 B`, **`relL2 = 4.73e-02`** (`580,000×` worse!).
  - `mma.m16n8k16` permutation (`16,384 × 4` trials, `[2^-5, 2^2]` dynamic range):
    - `within_K8`: **`0` errors**.
    - `swap_K8`: **`31,602` errors**.
    - `cross_K8`: **`30,308` errors**.
- **Falsifier:** For extreme dynamic-range outliers (`> 10^4×` between segments) or `K > 32,768` where accumulated magnitude nears `2^24`, `kQ8Floor = 1/16` loses `int8` resolution in quiet segments (raise floor or switch to `dual` accumulator with smaller `NT`).

## Pitfalls
- Dropping `kQ8Floor` to `0` passes uniform Gaussian tests cleanly while silently producing `~5%` `rel-L2` corruption on spiky activations.
- Porting sparse K-slot compaction validated on `sm_121a` to `sm_89` breaks bit-exact regression checks when indices cross the `K=8` sub-pass boundary.
