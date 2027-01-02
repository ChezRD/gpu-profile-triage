# `speculative-draft-quant-outlier-kl-and-preverify`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Uniform MSE low-bit draft quantization degrades speculative acceptance via activation-outlier deflection; scoring mixed-precision sublayers with outlier-weighted MSE + cosine + softmax-KL (`0.6/0.3/0.1`) cuts draft $\text{TV}(q, \hat{q})$ by `57.7%`, and pairing with empirical pre-verification $M=W_{\text{emp}}$ overlaps draft suffix latency.

## Mechanism & Math
For target distribution $p$, full-precision draft $q$, and quantized draft $\hat{q}$, expected single-token acceptance $a(p, q) = 1 - \text{TV}(p, q)$ obeys the reverse triangle inequality:
$$|a(p, \hat{q}) - a(p, q)| \le \text{TV}(q, \hat{q})$$
Standard PTQ minimizes uniform output MSE $\|W X - \hat{W} X\|_F^2$, which permits large perturbations on high-magnitude outlier channels that shift draft logits and trigger both soft flips (top-3 reorder) and fatal rejections (outside top-6), collapsing Mean Accepted Tokens (`MAT`).

Protecting sensitive attention/MLP sublayers via an acceptance-aligned composite score:
- **Outlier-weighted MSE:** $S = (|Y| + \epsilon)^\alpha / \text{mean}((|Y| + \epsilon)^\alpha)$ ($\alpha=1.5$), $L_{\text{W-MSE}} = \text{mean}(S \odot (Y - \hat{Y})^2)$
- **Directional cosine & channel-profile KL:** $L_{\text{cos}} = 1 - \cos(Y, \hat{Y})$, $L_{\text{KL}} = D_{\text{KL}}(\text{Softmax}(h/\tau) \| \text{Softmax}(\hat{h}/\tau))$ ($\tau=10$)
- **Combined allocation (`0.6 / 0.3 / 0.1` outlier / cosine / KL):** Allocates `2–8` bit mixtures per sublayer under a `3–4` bpw cap before Hessian reconstruction, preserving $\text{TV}(q, \hat{q})$.

For large standalone drafts (`tq << tp`), launching an empirical pre-verification pass on the first $M = W_{\text{emp}}$ tokens while the draft concurrently generates the remaining $\gamma - M$ suffix hides draft latency: $T_{\text{ideal}} = d + v + (m - 1)\max(d, v)$.

## Actionable Rule
1. Never quantize speculative draft models with uniform MSE-only PTQ below `4` bits; score sublayer bit-widths using outlier-weighted MSE (`0.6`), cosine similarity (`0.3`), and temperature-scaled feature KL (`0.1`), and validate on $\text{TV}(q, \hat{q})$ and `MAT` rather than PPL alone.
2. When using a standalone draft model (`tq << tp`), profile calibration accepted-length $E[L]$ and overlap pre-verification of $M \approx \lfloor E[L] \rfloor$ tokens with suffix drafting (`Cancel` + KV trim on early mismatch).

## Verification & Falsifier
- **Probe (FP64 ref, 200 trials, `D=128` w/ 4 outlier cols):** `3-bit MSE` gave $\text{TV}(q,\hat{q})=0.1888$, $E[\text{accept}]=0.7920$, `140/200` greedy match; `3.19-bpw` outlier-preserved cut $\text{TV}$ to **`0.0798`** (`-57.7%`), lifting $E[\text{accept}]=0.8801$ and greedy match to `161/200`. Empirical 3-bpw draft benchmarks show `5.105` vs `4.784` MAT (`+6.7%`) and up to `3.76×` vs `3.10×` AR speedup.
- **Falsifier:** Measure $\text{TV}(q, \hat{q})$ and `MAT` on a 128-sample prompt suite against the FP16 draft; reject any quantization allocation that drops `MAT` $>3\%$ even if PPL looks flat.

## Pitfalls
- Parallel pre-verification hurts if draft latency $t_q$ approaches $t_p$ or rejection rate before $M$ is high (paying cancellation + KV-trim overhead); measure $M$ on held-out accepted-length histograms first.
