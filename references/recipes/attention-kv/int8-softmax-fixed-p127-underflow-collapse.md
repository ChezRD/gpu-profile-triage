# `int8-softmax-fixed-p127-underflow-collapse`

- **Op:** `attention.prefill`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Quantizing online-softmax probabilities to INT8 via `round(exp2(S - m) * 127)` without per-block dynamic scaling flushes `95%–100%` of diffuse long-context attention mass (`4K–64K`) to exact zero, while per-channel `V` scaling forces `S32->F32` rescale per `kBlockN` step and lacks 8-bit `LDSM.T` on `sm_80..sm_89`.

## Mechanism & Math
Full-INT8 tiled attention (`Q, K, P, V` in `int8` -> `IMMA.16832.S8`) exhibits three coupled flaws on long-context prefill:
1. **Catastrophic Probability Underflow**: Setting $P_{\text{int8}} = \text{round}(p \cdot 127)$ with a fixed global scale `1/127` forces every token with $p_j < 0.5 / 127 \approx 0.003937$ to exact `0`. At sequence length $S \ge 4096$, diffuse attention weights ($p_j \sim 1/S \in [1.5 \times 10^{-5}, 2.4 \times 10^{-4}]$) fall more than `16×–256×` below the `0.00394` rounding floor!
2. **Broken `kBlockN` Accumulator Reuse**: Per-channel `V` scaling (`scale_col[d] * acc_o_int / 127.0f`) varies across `K`-tiles (`V` tokens) only if `V` is quantized per-tensor or per-block; per-block `V` forces clearing `acc_o_int`, converting `S32 -> F32`, and multiplying by `scale_col` on *every* `kBlockN` iteration, erasing `IMMA` accumulator efficiency.
3. **Missing 8-bit `LDSM.T`**: On `sm_80..sm_89`, `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` only transposes 16-bit elements (`b16`), forcing `SmemCopyAtomTransposed_Int8` down to scalarized `DefaultCopy` SMEM loads (`sm_120a` adds `ldmatrix.m16n16.x2.trans.b8`, not Ada/Ampere).

## Actionable Rule
**NEVER** quantize softmax probabilities `P` with fixed `round(p * 127)` for `ctx > 512`. If using `IMMA.16832.S8` on `sm_80..sm_89` for `QK^T` (`half_qi8`), keep `V` and `P` in `FP16`/`BF16` (`HMMA` `PV`) OR quantize `P` per-block with `s_P = max(P_tile)/127` and pre-transpose `V` in global/SMEM via `b16` swizzled pack or `PSHIFT`-scaled `E4M3` .

## Verification & Falsifier
- Empirical probe: `round(p * 127)` zeroed **`99.91%`** of tokens (`95.28%` mass lost) at `ctx=4096` and **`100.00%`** (`100.00%` mass lost) at `ctx=65536`.
- Verified on full-INT8 attention kernel implementations where `SmemCopyAtomTransposed_Int8` falls back to scalar `DefaultCopy` on `sm_80..sm_89` and short-context (`N_CTX=32`) checks hide `>= 4K` diffuse underflow.

## Pitfalls
- Short-context (`N_CTX <= 128`) or low-entropy synthetic needle tests pass `round(p * 127)` cleanly and completely hide the `>= 4K` diffuse-tail collapse.
