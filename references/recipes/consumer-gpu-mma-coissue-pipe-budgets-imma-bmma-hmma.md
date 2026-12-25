# `consumer-gpu-mma-coissue-pipe-budgets-imma-bmma-hmma`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** On consumer Ada (`sm_89 @ 2535 MHz`), `IMMA.16832`, `BMMA.168256`, and `HMMA.16816` all run at `16.0 cyc/MMA/SMSP` with exact co-issue budgets: `<= 2.0` LSU ops (`SHFL+LDS+LDSM`) and `<= 2.0` `MUFU` ops hide at `~0%` overhead (hard `2x-4x` cliff above `2.0`), `6-8` `LOP3`/`PRMT`/`IMAD` unpack ops hide at `+6%..+15%`, and `LOP3`/`IMAD` interfere **less** with `IMMA` than `FFMA` (`+12.7%/+14.6%` vs `+23.0%`).

## Mechanism & Math
Consumer NVIDIA GPUs (`sm_86`, `sm_89`, `sm_120`) execute half-rate consumer Tensor Core instructions (`16.0 cyc/MMA/SMSP` for `IMMA.16832.S8`, `BMMA.168256.XOR.POPC`, and `HMMA.16816.F16`), leaving 15 warp-issue slots per SMSP between consecutive MMA issues on a single subcore. Maximizing consumer-GPU throughput in Pure-INT (`IMMA`/`BMMA`) and FP16 (`HMMA`) sub-5-bit LLM pipelines requires saturating **all five orthogonal subcore pipes simultaneously** without crossing any hard per-pipe cliff:

| Co-Issued Pipe Behind `16-cyc` MMA (`sm_89`) | Free / Low-Overhead Budget per `MMA` | Hard Saturation Cliff | Measured `sm_89` Overhead (`4w/SMSP`) | Best Use in Sub-5-Bit `IMMA`/`BMMA`/`HMMA` K-Loops |
|---|---|---|---|---|
| **ALU / INT (`LOP3`, `PRMT`, `SHF`, `IMAD`)** | **`6–8` ops / `MMA`** | `> 8` ops (`12x IMAD = +54.6%`) | `4x LOP3/PRMT: +6.1%`; `8x: +12.7%`; `8x IMAD: +14.6%` | Primary sub-5-bit SWAR/bitstream/hash-trellis weight unpack (`0` TC pipe clash) |
| **SFU / XU (`MUFU.EX2/RCP/RSQ/TANH`)** | **`<= 2.0` ops / `MMA`** (`16 / 8 cyc`) | **`> 2.0` ops (`4x = +107.5%`)** | `1x: -0.8%`; `2x: +1.5%`; `4x: +107.5%` | Fused online softmax `EX2`, `TANH` SiLU, scale reciprocals overlapped with previous tile's MMA |
| **LSU / MIO (`LDSM + LDS + SHFL`)** | **`<= 2.0` ops / `MMA`** (`16 / 8 cyc`) | **`> 2.0` ops (`4x = +95.5%`, `8x = +288.4%`)** | `1x SHFL: -3.0%`; `2x: -0.1%`; `4x: +95.5%`; `8x: +288.4%` | `LDSM.16.M88.4` (`1` slot each); leaves at most `2 - LDSM/MMA` slots for `SHFL`! |
| **UDP (`UIADD3`, `UIMAD`, `ULOP3`, `USHF`, `ULDC`)** | **`4–6` ops / `MMA`** (`0` per-thread GPRs) | Issue-slot share (`8x: +18.1%`) | `4x UIADD3: +6.1%`; `8x: +18.1%` | K-loop pointers, tile strides, stage wrap, constant bitmasks, group-scale addresses |
| **FP32 (`FFMA`) & Hybrid `IDP.4A` (`dp4a`)** | **`4–6` ops / `MMA`** | `> 8` ops (`12x FFMA = +52.1%`) | `4x FFMA: +11.5%`; `8x: +23.0%`; `4x dp4a: +16.9%` | Side-band outlier/residual dot products (`dp4a`) or per-group `FFMA` scale folds; **do NOT offload `INT` unpack to `FFMA` behind `IMMA`**! |

**Critical consumer-GPU silicon law (`INT` vs `FP32` behind `IMMA`):**
- Intuition suggests offloading `50%` of sub-5-bit weight unpack onto `FFMA` (`FP32` pipe) during a Pure-INT `IMMA` loop. Live `sm_89` silicon proves the **opposite**: `IMMA` shares collector/dispatch resources with the `FMA` pipe, so `8x LOP3/PRMT` (`+12.7%`) and `8x IMAD` (`+14.6%`) interfere **less** with `IMMA` than `8x FFMA` (`+23.0%`), and `12x IMAD` (`25.54 cyc`) beats a `6x IMAD + 6x FFMA` split (`28.22 cyc`)!
- Conversely, **5-pipe simultaneous co-issue** (`IMMA + 4x LOP3/PRMT + 4x FFMA + 1x MUFU.EX2 + 1x SHFL + 2x UIADD3` = `12` diverse ops per `IMMA`) runs in `22.72 cyc` (`+37.5%` total = only `0.52` extra cycles per heterogeneous op).
- **The `2.0 LSU/MMA` small-M trap:** When sub-5-bit bitstream decoding uses `10–14` warp `SHFL.IDX` instructions per `K=32` weight tile, large tiles (`16` `IMMA`s -> `1.0 LDSM + 0.88 SHFL = 1.88 LSU/MMA`) stay under the `2.0` cliff, whereas small-M / verify tiles (`4` `IMMA`s -> `1.0 LDSM + 3.5 SHFL = 4.5 LSU/MMA`) fall `2.25x` over the cliff and throttle Tensor Cores below `45%`!

## Actionable Rule
1. **Enforce `(LDSM + LDS + SHFL) <= 2.0` per 16-cycle `IMMA`/`BMMA`/`HMMA`:** On small-M (`BM <= 64`) sub-5-bit tiles, eliminate cross-lane `SHFL.IDX` bitstream assembly by pre-packing weights into lane-aligned words (`0` `SHFL`) so LSU stays strictly below `2.0/MMA`.
2. **Keep sub-5-bit weight unpack on `ALU`/`INT` (`<= 8` `LOP3`/`PRMT`/`SHF`/`IMAD` per `MMA`) + `UDP` (`UR`):** Do NOT split pure-integer bit-unpack onto `FFMA` behind `IMMA` on consumer `sm_86`/`sm_89`.
3. **Exploit the free `<= 2.0 MUFU / MMA` and side-band `IDP.4A`/`FFMA` budget:** Overlap online softmax `EX2`, activation `TANH`, or sparse outlier `dp4a` residuals directly inside the `16`-cycle `IMMA`/`HMMA`/`BMMA` shadow instead of launching separate post-pass kernels.
4. **Match TC family to bit-width on consumer GPUs:** `BMMA.168256` (`1.40 POPS`, `16.3 cyc`) strictly when `p * q < 8` (1-bit KV coarse scoring, binary planes); `IMMA.16832.S8` / `IMMA.16864.S4` (`16.3 cyc`) for sub-5-bit / INT8 / Ozaki-2; `HMMA.16816` (`16.0 cyc`) for native FP16/BF16 with `LOP3+HADD2` or `cvt.rn.f16x2.e4m3x2`/`e2m1x2` unpack.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `34 CTAs x 512t = 4 warps/SMSP`, `2048` iters, `asm volatile`) proof:**
  - `Baseline Pure IMMA.16832`: `16.27–16.52 cyc/IMMA`; `Pure BMMA.168256`: `16.26 cyc`; `Pure HMMA.16816.F16`: `16.01 cyc`.
  - **LSU cliff:** `IMMA + 1x SHFL = 16.02 (-3.0%)`, `2x = 16.51 (-0.1%)`, `4x = 32.30 (+95.5%)`, `8x = 64.18 (+288.4%)`.
  - **SFU cliff:** `IMMA + 1x MUFU.EX2 = 16.14 (-0.8%)`, `2x = 16.51 (+1.5%)`, `4x = 33.76 (+107.5%)`.
  - **ALU vs FP32 behind `IMMA`:** `8x LOP3/PRMT = 18.35 (+12.7%)`, `8x IMAD = 18.64 (+14.6%)`, `8x FFMA = 20.02 (+23.0%)`, `8x IDP.4A = 20.26 (+24.5%)`; `12x IMAD = 25.54 (+54.6%)` beat `6x IMAD + 6x FFMA = 28.22 (+70.8%)`.
  - **5-pipe co-issue (`12` ops across ALU+FP32+SFU+LSU+UDP per `IMMA`):** `22.72 cyc (+37.5%)`.
- **Falsifier:** On datacenter `sm_80`/`sm_90a`/`sm_100a` where Tensor Core issue rate is `8.0 cyc/MMA` (`2x` faster than consumer `16.0 cyc`), halve every per-MMA budget (`<= 1.0` LSU, `<= 1.0` MUFU, `<= 4` ALU ops per MMA) and verify with `ncu` `smsp__pipe_tensor_cycles_active` + `stall_mio_throttle`.

## Pitfalls
- Benchmarking `SHFL` co-issue without `asm volatile` or a data-dependent accumulation lets `nvcc` DCE repeated shuffles and hides the `> 2.0 SHFL/MMA` LSU cliff.
- Counting only `LDSM` and ignoring warp `SHFL`s inside weight decoders causes unexpected `mio_throttle` collapses when down-shaping from `BM=128` to `BM=32/64`.
