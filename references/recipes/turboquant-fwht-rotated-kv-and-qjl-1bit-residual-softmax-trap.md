# `turboquant-fwht-rotated-kv-and-qjl-1bit-residual-softmax-trap`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Applying an orthogonal/Walsh-Hadamard rotation (`FWHT`) to KV vectors spreads outlier channels uniformly so calibration-free `3–4`-bit rotated scalar quantization beats unrotated `4`-bit KV (`softmax KL` `4.7×` lower at 4b), **but** spending 1 bit on theoretically unbiased `QJL` (`Quantized Johnson-Lindenstrauss`) sign-projection residual correction is a production **`ANTI`** trap: high sketch variance is exponentially amplified by `softmax`, worsening `KL` **`60×`** vs. spending that same 4th bit on rotated MSE quantization.

## Mechanism & Math
1. **Why orthogonal / FWHT rotation beats unrotated sub-byte KV without per-block metadata:**
   - Natural Key vectors exhibit heavy channel-wise outliers (`5–10×` larger magnitude in a few dimensions), forcing unrotated per-token quantization scales to stretch and crush the remaining channels.
   - Multiplying both $Q$ and $K$ by the same randomized orthogonal Walsh-Hadamard transform $R = H \cdot \mathrm{diag}(s)$ ($s_i \in \{\pm 1\}$) preserves exact inner products $\langle Rq, Rk \rangle = \langle q, k \rangle$ while concentrating coordinates into an isotropic near-Gaussian/Beta distribution — allowing uniform or Lloyd-Max `3–4`-bit codebooks without heavy per-group scale metadata or offline calibration.
2. **Why 1-bit QJL residual correction degrades real LLM attention (`ANTI`):**
   - Adding a 1-bit random sign-projection sketch of the quantization residual $r = k - \hat{k}$ (`sqrt(pi/2)/D * ||r|| * <sign(S r), S q>`) eliminates expected dot-product bias ($\mathbb{E}[\hat{s}] = s$), **but injects large per-key variance** proportional to $\|r\|^2 \|q\|^2 / D$.
   - Inside attention, `softmax(s / sqrt(D))` applies an exponential nonlinearity: positive random noise spikes on irrelevant tokens receive disproportionately large attention weights, inflating output L2 error and perplexity far more than the small bias of pure rotated MSE quantization.
3. **Asymmetric Key/Value bit allocation:**
   - Keys enter the exponential `softmax` (`QK^T`) and are far more distortion-sensitive than Values (`PV` linear combination); asymmetric policies (e.g., `K8V4` or higher-bit rotated `K` with `4`-bit rotated `V`) retain quality while cutting KV footprint `2–4×`.

## Actionable Rule
1. **Use randomized FWHT / orthogonal rotation + scalar/Lloyd-Max MSE quantization** (and asymmetric `K >= V` bit-width such as `K8V4` or rotated `K4V4`) for calibration-free low-bit KV compression.
2. **Disable 1-bit QJL residual correction by default:** Allocate any extra bit budget directly to the primary rotated MSE quantizer (e.g., rotated `4`-bit MSE beats `3`-bit MSE `+ 1`-bit QJL at identical `4`-bit memory cost).
3. **Always gate KV compression on post-softmax KL and long-context perplexity (`>= 2K–8K` tokens)**, never on raw pre-softmax dot-product bias alone.

## Verification & Falsifier
- **Evidence (exact IEEE-754 verification, `L = 2,048`, `D = 128`, `3%` `8×` Key outlier channels):**
  - `Unrotated 4-bit`: `logit_std = 0.5575`, `softmax_KL = 4.114e-02`, `out_relL2 = 0.0999`.
  - `Rotated 3-bit MSE (no QJL)`: `logit_std = 0.4858`, `softmax_KL = 2.624e-02` (beats unrotated 4-bit at `25%` fewer bits), `out_relL2 = 0.0831`.
  - **`Rotated 3-bit MSE + 1-bit QJL (4b total)`:** `logit_std = 0.5924`, **`softmax_KL = 5.268e-01`** (**`20×` worse than 3-bit without QJL**), `out_relL2 = 0.6613`.
  - **`Rotated 4-bit MSE (same 4b budget, no QJL)`:** `logit_std = 0.2120`, **`softmax_KL = 8.764e-03`** (**`60×` lower KL** and `12×` lower output L2 error than `3b + 1b QJL` at identical `4`-bit storage), `out_relL2 = 0.0548`.
- **Falsifier:** Compare candidate KV codecs at equal bits-per-element on `softmax_KL` and `2K+` sequence perplexity; if an unbiased residual sketch raises `softmax_KL` or `logit_std` above pure rotated scalar quantization of the same total bit width, reject the sketch.

## Pitfalls
- Evaluating a KV quantizer only by mean dot-product bias (`E[hat_s - s] ≈ 0`) completely misses softmax variance blowup.
- Rotating `K` without applying the exact same orthogonal rotation `R` to `Q` (after RoPE, not before non-commuting RoPE) silently breaks dot-product invariance.
