# `lazy-binade-softmax-rebase-skips-acc-rescale`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Buffering the online-softmax reference 2 binades above the running tile maximum (`m_ref = m_tile + RMARGIN`) and rebasing only via `__any_sync` when a new tile approaches within 1 binade skips ~98% of 64-register accumulator rescales and warp max-shuffles at `2.1e-4` rel-L2 vs FP64.

## Mechanism & Math
Standard online softmax tracks the exact running max $m_{\text{cur}} = \max(m_{\text{prev}}, \max(S_{\text{tile}}))$, forcing a cross-lane warp shuffle (`__shfl_xor_sync`), an `exp2f` scale factor, and `O` accumulator multiplication (`acc[j][0..3] *= scale`, up to 64 `FMUL`s) on every tile where any lane sees a slightly higher logit.
Because softmax is shift-invariant ($\text{softmax}(S - m_{\text{ref}}) \equiv \text{softmax}(S)$ for any $m_{\text{ref}}$), initialize $m_{\text{ref}} = m_{\text{tile},0} + \text{RMARGIN}$ where $\text{RMARGIN} = \frac{2}{\text{scale} \cdot \log_2 e}$ (2 binades above $m_{\text{tile},0}$), and $\text{RTHRESH} = \frac{1}{\text{scale} \cdot \log_2 e}$ (1 binade). On subsequent tiles:
1. Check `if (__any_sync(0xffffffffu, n_max > m_ref - RTHRESH))` using each thread's local tile max `n_max` **before** any warp shuffle.
2. Only when the predicate is true: reduce `n_max` across the quad/warp, set `m_new = n_max + RMARGIN`, compute `sc = exp2f((m_ref - m_new) * scale_log2e)`, and rescale `l *= sc`, `acc *= sc`.
Because `m_ref - s >= RTHRESH` (1 binade, i.e., $p \le 0.5$) and at most `RMARGIN` above the dominant peak (`2^-2 = 0.25` at start), probabilities stay in `[2^-14, 0.5]`, avoiding FP16 overflow and keeping normal precision.

## Actionable Rule
In prefill FlashAttention inner loops (`FP16`/`BF16` `P`), replace unconditional per-tile `max`-shuffle + `exp2f` + `acc` rescale with the `RMARGIN = 2 * RTHRESH` lazy rebase gated on `__any_sync(0xffffffffu, n_max > m_ref - RTHRESH)`. Do **not** set `RMARGIN > 3` binades if `P` is stored in `FP16` (risks shifting small weights into FP16 subnormals `< 2^-14`).

## Verification & Falsifier
- Empirical probe: only `1/63` tiles rebased (**`98.4%` skipped**), with output rel-L2 = **`2.11e-4`** vs exact FP64 attention.
- Validated on long-context prefill kernels (`RTHRESH = 7.84207f`, `RMARGIN = 15.68414f` for $D=128$).

## Pitfalls
- For `E4M3` `P` (narrower exponent than FP16), pair `m_ref` with an appropriate positive `PSHIFT` so `exp2(s - m_ref + PSHIFT)` does not flush to zero (`2^-9` floor).
- Always handle `t == 0` separately so `acc` is not multiplied by `exp2(-inf)`.
