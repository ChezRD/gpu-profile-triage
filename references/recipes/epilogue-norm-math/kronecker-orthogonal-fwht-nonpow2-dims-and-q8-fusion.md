# `kronecker-orthogonal-fwht-nonpow2-dims-and-q8-fusion`

- **Op:** `norm.rotation`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** For non-power-of-2 model dimensions `D = m * 2^k` (e.g. `768 = 3 x 256`, `1152 = 9 x 128`, `1280 = 5 x 256`, `1536 = 3 x 512`, `2304 = 9 x 256`, `3072 = 3 x 1024 = 24 x 128`), joint Kronecker orthogonal rotation `(W R^T)(R x)` with `R = (Q_m (x) FWHT_{2^k}) diag(s)` eliminates `+33%..+78%` power-of-2 padding waste, runs **`3.96x` faster** than padded `FWHT_4096` on `sm_89` (`153.6` vs `608.4 us`, `57x` fewer SMEM bank conflicts, `9 KiB` vs `16 KiB` SMEM), and cuts quantized matmul `relMSE` across both fine-group (`NF4 g=128`, `INT4 g=64/128`: **`1.03x..1.49x` vs block-diag `m x FWHT_{2^k}`**, **`1.13x..3.66x` vs `FWHT_128`**) and per-row quantization (`1.60x..2.63x`); fusing the Q8 output tail with `REDUX.MAX + 12582912.0f + cvt.pack.sat.s8` eliminates all `56` `F2I` and `21` `PRMT` instructions.

## Mechanism & Math
1. **Why naive FWHT fails on non-power-of-2 dimensions (`D = m * 2^k`):**
   - **Zero-padding `D -> 2^{k+1}`** (e.g., `2304 -> 4096`, `+77.8%` waste; `3072 -> 4096`, `+33.3%` waste) bloats SMEM (`16 KiB` vs `9 KiB`), inflates weight/activation matrices for downstream GEMMs, requires cross-chunk SMEM transposes (`16.8M` bank conflicts at 128-stride), and quadruples warp shuffles (`160` vs `40` `SHFL`).
   - **Block-diagonal `m x FWHT_{2^k}` (or per-head `FWHT_128`)** avoids padding, **but traps outlier heads/channels inside their own block**: when a projection like `o_proj` (`3072 = 3 x 8 x 128`) has attention-sink heads or `down_proj` (`2304 = 9 x 256`) has SwiGLU channel spikes, block-diagonal rotation cannot equalize energy across chunks, leaving both `||x_j||` and `||W_j||` concentrated in the hot block.
2. **Joint Kronecker Orthogonal Factorization `y = W x = (W R^T)(R x)`:**
   - Decompose `D = m * C` where `C = 2^k` (`m in {3, 5, 6, 9}`) and pick a **flat-entry orthogonal matrix `Q_m`** (`m x m`, e.g. exact DCT-II with `max |Q_m[i,j]| <= sqrt(2/m)`, or balanced Householder/circulant orthogonal — flat `Q_m` beats random Haar QR by `+22%..+37%` on per-vector outlier spreading).
   - Because `R = (Q_m (x) FWHT_C) diag(s)` satisfies `R^T R = I_D` (`rel energy err = 4.04e-16`, matmul `orth_err < 1e-29` in FP64), offline-rotating `W' = W R^T` and online-rotating `x' = R x` preserves `y = W x` identically while equalizing energy across all `m` chunks in **both** operands at `O(D * (m + log2 C))` cost.
   - Launch `m` warps per token (`288` threads for `9 x 256`): each warp `w in 0..m-1` holds `Q_m[w, 0..m-1]` in registers, accumulates `C/32` (`8`) mixed elements from `s_buf[0..m-1][off]`, executes in-register `FWHT_256` (`5x shfl.xor` + radix-8 butterfly, **zero extra SMEM transpose!**), writes back to `s_buf`, and fuses directly into online Q8 (`int8x4`) quantization.
3. **Fine-Group (`g = 64 / 128`) vs Isolated-Vector Caveat:**
   - Evaluating an isolated vector (`E[||x - Q(x)||^2]` on synthetic step-outliers in 1 chunk) is misleading for fine groups because `sum_j sigma_j^2` is invariant while sub-Gaussian step-outliers regain Gaussian tails (`0.92x` on isolated `INT4 g=256`, `1.00x` on `NF4 g=128`).
   - On the **actual matmul objective `||W x - Q(W R^T) Q(R x)||^2`**, joint `(W R^T)(R x)` equalization reduces error in `E[sum_j ||Delta W_j||^2 ||x_j||^2]` whenever `W` and `x` have correlated hot heads/channels (e.g. `o_proj` sink heads, `down_proj` SwiGLU spikes) — winning across `NF4 g=128`, `INT4 g=64/128`, `W4A8` (`per-row` and `g=128`), and `W4A4`.
   - The **only true failure regime for fine-group weight-only `g == head_dim`** is **uncorrelated or anti-correlated per-head scales** (a high-energy activation head paired with tiny weight columns, where cross-head mixing imports weight quantization noise from loud heads into the hot activation head). Always gate rotation scope (`Q_m (x) FWHT_C` vs local `FWHT_128`) with real-weight matmul/PPL/KLD A/B rather than isolated-vector heuristics.
4. **Zero-`F2I` Q8 Epilogue Tail (`sm_80+`):**
   - Replace `5x SHFL.BFLY` amax + scalar `__float2int_rn` (`F2I`, `8.0 cyc` on `VQ_MUFU`) + `3x PRMT` packing with `__reduce_max_sync` (`REDUX.MAX`) + `+12582912.0f` magic-bias (`FFMA`) + `2x cvt.pack.sat.s8.s32.b32` (`I2IP`). Exact PTX operand order: `hi16 = cvt.pack.sat.s8.s32.b32(q3, q2, 0)` then `pk = cvt.pack.sat.s8.s32.b32(q1, q0, hi16)` yields `[q3, q2, q1, q0]`.

## Actionable Rule
1. **Use `R = (Q_m (x) FWHT_{2^k}) diag(s)` with flat orthogonal `Q_m` (DCT-II / balanced orthogonal)** instead of zero-padding to `2^{k+1}` on non-power-of-2 projections (`768`, `1152`, `1280`, `1536`, `2304`, `3072`, `5120`), applying `R` jointly to both `W` (offline `W R^T`) and `x` (online `R x`).
2. **Do not dismiss `Q_m (x) FWHT_C` for fine-group `g=64/128` (`NF4`/`INT4`) based on isolated-vector tests:** on `o_proj` / `down_proj` with correlated head or channel outliers, joint `Q_m (x) FWHT_C` outperforms both block-diagonal `m x FWHT_C` and local `FWHT_128` on `NF4 g=128`, `INT4 g=64/128`, `per-row` (`W4/trellis`, `A8`), and `W4A4`. Gate the choice on **real-weight layer matmul `relMSE` / PPL / KLD A/B** to catch the sole exception (uncorrelated/anti-correlated per-head `W` vs `X` scales under `g == head_dim` weight-only).
3. **Fuse the Q8 output stage** with `REDUX.MAX + magic-bias + cvt.pack.sat.s8` to eliminate all `F2I` (`VQ_MUFU`) instructions.

## Verification & Falsifier
- **Exact FP64 matmul & vector verification (`y = W x = (W R^T)(R x)`, DCT-II `Q_m`, `orth_err <= 1.03e-29`):**
  - **Correlated `o_proj` (`D = 3072 = 3 x 1024 = 24 x 128`, 2 hot sink heads `X*8, W*2.5`):**
    - `W=NF4 g128` (weight-only & `A=INT8 per-row`): `raw=0.00923`, `fwht128=0.00916`, `bd(3x1024)=0.00364`, **`kron=0.00256` (`1.42x` vs `bd`, `3.58x` vs `fwht128`, `3.61x` vs `raw`)**.
    - `W=INT4 g128` / `g64`: **`kron=0.00376 / 0.00321` (`1.45x..1.49x` vs `bd`, `3.57x..3.66x` vs `fwht128`)**.
    - `W=NF4 g128, A=INT4 per-row`: **`kron=0.00922` (`1.72x` vs `bd`, `4.78x` vs `fwht128`)**.
  - **Correlated `down_proj` (`2304 = 9 x 256`, `768 = 3 x 256`, `1280 = 5 x 256`, SwiGLU spikes `X*15..25, W*2.5..3`):**
    - `W=NF4 g128`, `INT4 g128`, `INT4 g64` (weight-only, `A=INT8 per-row`, `A=INT8 g128`): `kron` beats `bd` **`1.03x..1.17x`** and `fwht128` **`1.10x..1.19x`** (`1.34x..2.92x` vs `raw`); `W=NF4 g128, A=INT4 per-row`: **`1.33x..1.88x` vs `bd`**, **`1.95x..2.80x` vs `fwht128`**.
  - **Isotropic `W`, outliers in `X` only (`3072` & `2304`):** `kron` matches or beats `bd`/`fwht128` on `g=64/128` (`1.00x..1.09x`) and wins **`1.61x..1.77x` vs `bd`** (`2.59x..3.72x` vs `fwht128`) on `W=NF4 g128, A=INT4 per-row`.
  - **Uncorrelated per-head boundary (`o_proj`, independent log-normal `W` and `X` head scales + 1 sink head):** `kron` still beats `bd(3x1024)` **`1.31x..1.33x`** across all configs, wins **`3.30x..4.14x`** vs `fwht128` on `W=INT4 per-row` / `A=INT4 per-row`, but loses **`0.54x..0.63x`** vs `raw`/`fwht128` on weight-only `g == head_dim == 128` because cross-head mixing contaminates quiet weight heads aligned with the sink head.
  - **Flat `Q_m` vs Haar QR (per-vector `D=2304` heavy-tailed + hot head):** DCT-II `Q_9` cuts per-vector INT4/INT8 MSE **`2.63x` vs `bd`** vs `1.92x` for random Haar QR (and `1.93x` vs `1.58x` on 6-channel localized spikes; `1.11x` on single `60x` spike with `NF4 g=128`).
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `4,096` tokens, isolated NCU counters + `cuobjdump -sass`, `0` parity diffs `> 1 LSB`):**
  - Padded `FWHT_4096` + Q8 (`16 KiB` SMEM, `160` `SHFL`, `1,128` SASS insts): `608.4 us` (`1,533,171` cyc, `21.4%` DRAM, `16,798,827` SMEM BC, `33.46M` insts).
  - Kronecker `Q_9 (x) FWHT_256` + orig Q8 tail (`9 KiB` SMEM, `45` `SHFL`, `56` `F2I`, `30` `PRMT`): **`155.4 us`** (`388,993` cyc, **`3.91x` faster**, `74.1%` DRAM, `294,912` SMEM BC = `57x` fewer, `19.19M` insts).
  - **Kronecker `Q_9 (x) FWHT_256` + `REDUX` + magic-bias + `I2IP` (`9 KiB` SMEM, `40` `SHFL`, `0` `F2I`, `9` `PRMT`):** **`153.6 us`** (`386,000` cyc, **`3.96x` faster**, `73.7%` DRAM, `18.95M` insts, `0 B` stack).
- **Falsifier:** Verify `||R x||_2 == ||x||_2` to `< 1e-5` FP32, confirm `0` `F2I` and `0 B` stack in `gpu_diag.py audit`, and run a real-weight layer matmul `relMSE` + PPL/KLD A/B (`Q_m (x) FWHT_C` vs local `FWHT_128`) whenever downstream weights use fine `g == head_dim` scaling.

## Pitfalls
- **Evaluating rotation on isolated-vector MSE instead of joint `(W R^T)(R x)` matmul:** Isolated synthetic tests miss the `||Delta W_j||^2 ||x_j||^2` coupling that makes cross-chunk `Q_m` pay off on `NF4 g=128` and `INT4 g=64/128` for correlated head/channel outliers.
- **Using random Haar QR instead of flat orthogonal `Q_m`:** Uneven column magnitudes in random QR leave partial energy concentration; use DCT-II or balanced orthogonal `Q_m` (`max |Q| <= sqrt(2/m)`).
- **Reversed `cvt.pack.sat.s8.s32.b32` word order:** `cvt.pack.sat.s8.s32.b32 d, a, b, c` places `b` in bits `[7:0]`, `a` in `[15:8]`, and `c[15:0]` in `[31:16]`. Passing `lo16` as `c` swaps `(q0, q1)` and `(q2, q3)` silently — always pack `(q3, q2, 0)` first, then `(q1, q0, hi16)`, and verify bitwise parity against reference.
- **Unpadded cross-chunk transpose in `FWHT_4096`:** Stride-128 column access across `s_buf[4096]` causes severe 32-way SMEM bank conflicts (`16.8M` in NCU); Kronecker `Q_m (x) FWHT_256` avoids the cross-chunk transpose completely because each warp finishes all 8 stages of `FWHT_256` in registers.
