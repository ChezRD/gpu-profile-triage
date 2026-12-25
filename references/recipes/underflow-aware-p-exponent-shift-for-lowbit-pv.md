# `underflow-aware-p-exponent-shift-for-lowbit-pv`

- **Op:** `attention.decode`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Folding a constant power-of-2 bias shift (`+8..+11` for E4M3, or `c=8` + adaptive $\kappa \in \{2,6\}$ for NVFP4) directly into online softmax `exp2(S - m + PSHIFT)` prevents long-context diffuse weights from flushing to zero in low-bit `P @ V` at zero arithmetic cost.

## Mechanism & Math
In long-context attention ($N \ge 16K$) with a strong attention sink, almost all non-sink probabilities satisfy $p_j = 2^{S_j - m} \ll 10^{-3}$.
- **E4M3 `P`**: E4M3's smallest normal is $2^{-6} = 0.0156$ and smallest subnormal is $2^{-9} = 0.00195$. Unshifted `p` flushes `>95%` of tokens to exact `0`! Multiplying by $2^{\text{PSHIFT}}$ ($\text{PSHIFT} \in \{8, 10, 11\}$) inside the exponent `exp2f(S - m + PSHIFT)` maps `p = 1.0` to `256` (within E4M3 max `448` for `PSHIFT=8`; or scale unnormalized `p` after `PSHIFT=10` if normalizing per-split) and pushes the subnormal floor down **$256\times–2048\times$** (`2^-17 = 7.6e-6`).
- **NVFP4 `P`**: For `B=16` E4M3 scales $s_b = c \cdot \max(p_b) / \kappa_b$, choosing $c = 8$ inside `exp2f(S - m + 3)` and switching $\kappa_b = 2$ when $\max(p_b) \le \tau / c$ (else $6$) triples the smallest representable scale and drops the zero-flush threshold **$24\times$** (`5.86e-3 -> 2.44e-4`).
Because every `P` entry and the row sum `l` (or final `O / l`) share the exact same constant $2^{\text{PSHIFT}}$ factor, it **cancels identically** during `O / l` normalization or split-KV LSE merge.

## Actionable Rule
Whenever `P` in `P @ V` is narrowed to `E4M3` or `NVFP4`/`FP16` in long-context attention, always fold `+PSHIFT` (`8` for E4M3 `p in (0, 256]`, `10` for FP16, `3` + $\kappa \in \{2,6\}$ for NVFP4) into `exp2(S - m + PSHIFT)` and carry the unrounded `l` sum (or identical bias in `l`) into normalization/merge.

## Verification & Falsifier
- **Probe 3B & 3F**: Unshifted `p` lost `100%` of diffuse 64K blocks under E4M3 (`<2^-9`), whereas `PSHIFT=8` reduced mass loss to `0.0042%` (`4K`) / `0.51%` (`16K`); NVFP4 `c=8, \kappa=2` lowered the scale zeroing threshold `24x`.
- Confirmed across FP8 (`PSHIFT = 8..11`) and NVFP4 (`c = 8`, adaptive $\kappa \in \{2, 6\}$) long-context decode implementations.

## Pitfalls
- If a sink-subtraction merge subtracts unshifted or differently quantized 4-bit sink weights in Stage 2, `PSHIFT` mismatch causes up to `1/16` sink-weight error — mask sinks inside Stage 1 and add BF16 sinks as an independent partial in Stage 2.
