# `hc-pre-rmsnorm-mul-register-fusion`

- **Op:** `rmsnorm.residual_fused`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda,metal`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Fusing multi-stream hyper-connection gather (`n_hc <= 4` residual streams), `RMSNorm`, and post-norm scaling into one 1-CTA-per-token register-resident kernel eliminates 2 global DRAM `[T, H]` round-trips per layer and cuts active residual-seam time by `-23%` (`-160+` dispatches/token).

## Mechanism & Math
In multi-stream Hyper-Connection (`HC` / `mHC`) decoders, each layer reads $n_{\text{hc}}$ (typically `4`) residual streams `X[token, stream, H]`, contracts them with learned per-token weights (`HC_PRE`: $s = \sum_{i=0}^{n_{\text{hc}}-1} w_i x_i$), applies `RMSNorm`, and multiplies by `norm_w` before projections — then scatters/mixes the residual output back (`HC_POST` with `2 * sigmoid(alpha)`). Running these as separate kernels materializes `[T, H]` intermediates to DRAM twice per norm seam and launches `2 * L` tiny glue kernels.

Fusing `HC_PRE + RMS_NORM + MUL` into one CTA-per-token kernel (`256` threads, `VPT_MAX = 4` `float4` vectors/thread for $H \le 4096$):
1. Loads the `n_hc <= 4` scalar mixing weights once into `lanes 0..3` and broadcasts them into `w_reg[4]` via `__shfl_sync` (`0` SMEM).
2. Streams `x[stream][i4]` via 128-bit `float4` loads, computes `s = fma(xv, w_reg[ih], s)` directly in registers (`xs[VPT_MAX]`), and accumulates `dot(s, s)` in the same pass.
3. Reduces `sum_sq` across warps (`1` SMEM barrier for `8` warps), computes `rsqrtf(tot / H + eps)`, and writes `xs[k] * rms_scale * norm_w[i4]` once to DRAM.
Similarly, fusing `sigmoid + scale(2.0) + HC_POST` on the scatter path keeps all `n_hc` output stream updates in one pass without intermediate gate buffers.

## Actionable Rule
1. Fuse `HC_PRE + RMS_NORM + MUL` (and `SIGMOID + SCALE(2.0) + HC_POST` on residual scatter) whenever `H` fits in `VPT * blockDim.x * 4` registers per CTA (`<= 16` floats/thread -> `0` spills, `1` DRAM read of `n_hc` streams + `1` DRAM write).
2. Broadcast static/un-gated `n_hc <= 4` mixing weights via warp shuffle (`w_reg[4]`) rather than re-reading scalar global weights inside the `VPT` loop.
3. Preserve exact `FP32` accumulation and `norm_w` cast order against the unfused reference (`0` extra BF16 rounding boundaries inside the gather sum).

## Verification & Falsifier
- Measured on a 4-stream multi-head hyper-connection decoder: fusing `HC_POST` cut op time `645 -> 437 us` (`1.48x` at `N=1`) and `936 -> 545 us` (`1.72x` at `N=8`); full `HC_PRE+RMS_NORM+MUL` + `HC_POST` fusion removed `160+` dispatches and cut active GPU time `-3.79 ms` (`16.50 -> 12.71 ms`).
- Assert `STACK == 0` (`VPT_MAX <= 4` -> `<= 16` live floats in `xs`) and bit-exact/1-ULP parity vs unfused `FP32` reference.
- **Falsifier:** If `H > 4096` increases `VPT_MAX > 4` and causes register spills (`STACK > 0`), either widen CTA threads to `512` (`H <= 8192`) or split into a two-pass SMEM-buffered tile rather than spilling `xs[]` to local memory.

## Pitfalls
- Hardcoding `VPT_MAX = 4` (`256 * 4 * 4 = 4096`) silently truncates layers with `H > 4096` unless gated by `static_assert` or dynamic `VPT` / thread count.
- Re-reading `x` from global memory a second time after computing `rms_scale` forfeits half the bandwidth gain; keep `xs[k]` in registers (`VPT_MAX <= 4`) across the warp reduction.
