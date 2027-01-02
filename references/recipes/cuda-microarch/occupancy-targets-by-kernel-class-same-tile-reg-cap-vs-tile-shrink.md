# `occupancy-targets-by-kernel-class-same-tile-reg-cap-vs-tile-shrink`

- **Op:** `cuda.kernel`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Good occupancy is class-dependent, not a flat percentage: on `sm_89 @ 2535 MHz` (`2048x4096x4096`, cold L2, CUDA Graph, `max_abs=0`), tightening `NVFP4 QMMA` (`128x64x64`, `29,952 B`) at the **same tile** from `lb(256,2) 103r` (`33.3%`, `2 CTA/SM`) to `lb(256,3) 77r` (`50.0%`, `3 CTA/SM`) with `wp[i] += 9u` wins **`-11.76%`** (`1185.56 -> 1040.20 us`, `57.96 -> 66.06 T`), whereas chasing `50%-66.7%` by halving `BN 128->64` or setting `#pragma unroll 1` on compute-bound large-M GEMMs (`Q3_K`, `MXFP4`, `INT8`, `INT4_G128`, `FQ5`) regresses **`+5.65% .. +113.85%`**.

## Mechanism & Math

### 1. Normative Occupancy Targets by Kernel Class
Percentages below are for `48w/SM` GPUs (`sm_86`, `sm_89`, `sm_120a`); values in brackets are for `64w/SM` GPUs (`sm_80`, `sm_90a`, `sm_100a`):

| Kernel Class | Healthy Target | Red Flag / Do Not Do |
|---|---|---|
| **Compute / Tensor Core GEMM (large-M prefill: IMMA, QMMA, SwapAB)** | **`33.3%` (`2 CTA/SM x 256t`, `<= 128r`)** [`25.0%` on 64w]. **`50.0%` (`3 CTA/SM`, `<= 80r`)** is a win **only at identical tile & unroll**. | `16.7%` (`1 CTA/SM`) with `__syncthreads()` and no TMA/named-barrier ping-pong (`-27.8%` vs `2 CTA x 128t`). Halving `BN 128->64` or adding `#pragma unroll 1` to reach `50%-67%` halves A-reuse arithmetic intensity and regresses `+6%..+114%`. |
| **Memory-bound / streaming (M=1 GEMV, KV Decode, Norm/Quant, Repack)** | **`50.0%-66.7%`** (`24-32w/SM`, `<= 64r`, `4-8 CTA/SM x 128t`); **`>= 33.3%`** minimum when `ILP >= 4` (`uint4` / 4-row unroll). | `< 25%` starves DRAM latency hiding (`stall_long_scoreboard` dominates). |
| **Attention Prefill / GDN-SSM / Mixed (TC + SFU + SMEM)** | **`25.0%-50.0%`** (`>= 2 CTA/SM`). | Accidental `2 -> 1 CTA/SM` cliff from `+1..+12` extra regs (`128 -> 135r`) or `+1,024 B` reserved SMEM crossing `50,176 B` on `100 KiB` SMs. |
| **Small-M / Narrow-N / Split-K (`M <= 64`)** | **`50.0%-66.7%`** (`3-4 CTA/SM`, compact `BN=64`, `<= 80r`). | Large `BN=128` tile leaving `grid < sm_count * ctas_per_sm` (wave starvation). |

### 2. The 1-Arg `__launch_bounds__(T)` Silent Override Trap & Exact 4-SMSP Inverse
- Emitting 1-argument `__launch_bounds__(256)` causes `ptxas 13.x` to **silently ignore `-maxrregcount=80`** (allocating `113-128` regs and dropping `3 -> 2 CTA/SM`).
- Naive `65536 // (threads * min_ctas)` is also wrong: for `(256, 3)` it yields `85 > 80`, and for non-power-of-2 `(192, 3)` (`18` warps -> `ceil(18/4) = 5` warps/SMSP) it yields `112` when real 4-SMSP hardware caps at **`96` regs**.
- Always compute exact 2-arg `__launch_bounds__(T, C)` from 4-SMSP subpartition math (with `R255 = RZ` hardware ceiling `255` regs/thread):
  $$W_{\text{subp}} = \left\lceil \frac{C \cdot \lceil T / 32 \rceil}{4} \right\rceil, \qquad R_{\max}(T, C) = \min\!\left(255,\; \frac{\lfloor (16384 / W_{\text{subp}}) / 256 \rfloor \cdot 256}{32}\right)$$
  - `256t`: `C=2 -> 128r`, `C=3 -> 80r`, `C=4 -> 64r`; `128t`: `C=4 -> 128r`, `C=5 -> 96r`, `C=6 -> 80r`, `C=8 -> 64r`; `192t`: `C=3 -> 96r`.

## Actionable Rule
1. **Enforce `>= 2 CTA/SM` first** on any kernel with `__syncthreads()` inside the K-loop (barrier staggering beats raw warp count).
2. **Try same-tile register tightening (`103..128r -> <= 80r`) ONLY when SMEM already fits `3 CTA/SM`** (SMEM-Reg parity) and **without** disabling K-loop `#pragma unroll` or shrinking `BN` on large-M compute-bound GEMMs; eliminate live pointer arrays via in-loop pointer increments (`wp[i] += stride;`).
3. **Always emit 2-arg `__launch_bounds__(kThreads, kMinCtas)`** (clamped to the strictest SM in the target rung) so standalone builds and `ptxas` enforce the exact occupancy tier without fragile per-file `-maxrregcount` overrides.
4. **Never chase occupancy percentages blindly:** check `ncu` (`tensor_pipe_active`, `stall_long_scoreboard`, `stall_barrier`) and prove every tile/unroll/register change with clock-locked `ablate`.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `128 MiB` cold L2, CUDA Graph, `2048x4096x4096`, plain `nvcc -O3`, `max_abs=0.000e+00`):**
  - **WIN (same tile, `33.3% -> 50.0%`):** `NVFP4 QMMA` (`128x64x64`, `29,952 B`): `lb(256,2) 103r` `1185.56 us (57.96 T)` -> `lb(256,3) 77r` with `wp[i] += 9u` **`1040.20 us (66.06 T, -11.76%)`**, `0 B` spill on `sm_89`/`sm_100a`/`sm_120a`.
  - **LOSS (tile shrink or `unroll 1` on compute-bound large-M):**
    - `Q3_K`: `64x128 128r (33.3%)` `1735.14 us (39.60 T)` vs `64x128 unroll 1` `2021.79 us (+16.52%)` vs `64x64 80r (50.0%)` `2511.45 us (+44.74%)`.
    - `MXFP4`: `64x128x128 127r (33.3%)` `1333.04 us (51.55 T)` vs `64x128 unroll 1 lb2` `1441.97 us (+8.17%)` vs `64x64 79r (50.0%)` `1653.69 us (+24.05%)`.
    - `INT8`: `128x128 114r (33.3%)` `575.87 us (119.33 T)` vs `64x128 74r (50.0%)` `608.41 us (+5.65%)` vs `64x64 63r (66.7%)` `759.79 us (+31.94%)`.
    - `INT4_G128`: `64x128 s3 126r (33.3%)` `685.51 us (100.25 T)` vs `64x64 s3 72r (50.0%)` `788.67 us (+15.05%)` vs `64x64 s2 64r (66.7%)` `879.18 us (+28.25%)`.
    - `FQ5`: `128x128 s3 128r (33.3%)` `923.08 us (74.45 T)` vs `128x64 s3 96r` `1055.96 us (+14.40%)` vs `64x64 s3 u1 63r` `1974.03 us (+113.85%)`.
- **Falsifier:** At small `M <= 64` or narrow `N` where `64x128` produces fewer CTAs than `sm_count * ctas_per_sm`, halving `BN 128->64` (`2x` CTAs + `3-4 CTA/SM`) **does** win by eliminating SM wave starvation and avoiding Stage-2 Split-K traffic.

## Pitfalls
- Relying on `-maxrregcount=80` with 1-arg `__launch_bounds__(256)` silently drops the cap (`LAUNCH_BOUNDS_CAP_IGNORED`); always inspect `ptxas -v` / `audit --binary` actual register count and `ctas_per_sm`.
- Squeezing registers to `80r` when SMEM (`> 33,792 B` on `100 KiB` SMs) already caps occupancy at `2 CTA/SM` (`REG_SMEM_IMBALANCE`) burns instruction count or spills for `0` extra CTAs/SM.
