# `turboquant-fwht-rotated-kv-and-qjl-1bit-residual-softmax-trap`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Applying a randomized orthogonal/Walsh-Hadamard rotation (`FWHT`) to KV vectors spreads outlier channels uniformly so calibration-free `3–4`-bit rotated Lloyd-Max quantization beats unrotated `4`-bit KV (`3.1×–3.2×` lower `softmax KL` even at 3 bits!); while properly normalized 1-bit `QJL` (`Quantized Johnson-Lindenstrauss`) residual correction does reduce 3-bit KL by `1.5×–2.0×`, spending that exact same `+1` bit directly on **4-bit rotated Lloyd-Max** beats `3b + 1b QJL` by **`1.41×–2.21×` in `softmax KL`** (`1.43×` lower `logit_std`) with zero extra projection matrix or per-token residual norm overhead.

## Mechanism & Math
1. **Why orthogonal / FWHT rotation beats unrotated sub-byte KV without per-block metadata:**
   - Natural Key vectors exhibit heavy channel-wise outliers (`5–10×` larger magnitude in a few dimensions), forcing unrotated per-token quantization scales to stretch and crush the remaining channels.
   - Multiplying both $Q$ and $K$ by the same randomized orthogonal Walsh-Hadamard transform $R = H \cdot \mathrm{diag}(s)$ ($s_i \in \{\pm 1\}$) preserves exact inner products $\langle Rq, Rk \rangle = \langle q, k \rangle$ while concentrating coordinates into an isotropic near-Gaussian distribution — allowing calibration-free Lloyd-Max `3–4`-bit codebooks without heavy per-group scale metadata.
2. **Exact Bit-Budget Math: Why `Rot 4b LM` Beats `Rot 3b LM + 1b QJL` at Identical 4-Bit Storage:**
   - Adding a properly normalized 1-bit random sign-projection sketch of the quantization residual $r = k - \hat{k}$ (`(sqrt(pi/2)/D) * ||r|| * <S q, sign(S r)>`, where `||S||_row = sqrt(D)`) eliminates expected dot-product bias ($\mathbb{E}[\hat{s}] = s$) and cuts residual variance by a factor of $\pi/2 - 1 \approx 0.5708$ (`1.75×` lower variance than bare 3-bit, genuinely improving 3-bit KL by `1.5×–2.0×`).
   - **However, spending that same `+1` bit on 4-bit Lloyd-Max instead of 1-bit QJL cuts Gaussian quantization distortion `3.64×`** (`D_3 = 0.03454 -> D_4 = 0.009497`), giving a theoretical variance ratio of `D_3 * (pi/2 - 1) / D_4 = 2.08×` (**`sqrt(2.08) = 1.44×` lower logit std**).
   - Inside attention, `softmax(s / sqrt(D))` amplifies logit variance exponentially, so `Rot 4b LM` beats `Rot 3b + 1b QJL` across every regime (`1.41×–2.21×` lower KL) while eliminating the extra `S_qjl` projection matrix, per-token residual norm `||r||`, and extra decode dot-product pass.
3. **Asymmetric Key/Value bit allocation & `>= 4b` Value floor at `16K–64K`:**
   - Keys enter the exponential `softmax` (`QK^T`) and have persistent channel-wise outliers (requiring per-channel or rotated quantization, per KIVI / KVQuant / GEAR), while Values (`PV`) exhibit heavy token-wise variance and act as the linear information reservoir.
   - Although Values tolerate slightly fewer bits than Keys at short contexts, dropping uniform rotated `V` below 4 bits (`K4V3` / `K4V2`) at long contexts (`16K–64K`) degrades retrieval fidelity and triggers repetition collapse (`max8g = 64` hard loops & refusals on `64K` decode even on an identical `IMMA.16832` verify kernel), whereas `>= 4b` `V` (`K5V4`, `K4V4`, `K5V5`) maintains coherent long-context generation.

## Actionable Rule
1. **Use randomized FWHT / orthogonal rotation + Lloyd-Max MSE quantization** (and asymmetric `K >= V` bit-width such as `K5V4` or rotated `K4V4`) for calibration-free low-bit KV compression.
2. **Allocate the extra bit to primary rotated quantization (`Rot 4b LM`) rather than `3b + 1b QJL`** whenever total KV bit budget is `>= 4` bits: it wins `1.4×–2.2×` on `softmax KL` and avoids a second projection pass during decode. Only consider 1-bit QJL when constrained to an ultra-low total budget (`<= 2–3` bits) where an unbiased linear inner-product estimator is explicitly required.
3. **Always gate KV compression on post-softmax KL and long-context perplexity (`>= 2K–8K` tokens)**, never on raw pre-softmax dot-product bias alone.

## Verification & Falsifier
- **Multi-regime exact FP64 verification (`D = 128`, orthogonal `S_qjl` normalized to `||S||_row = sqrt(D)`, `4` outlier channels `8–10×`, plus needle token):**
  - **Diffuse (`L = 512, sigma_s ~ 1.0`):** `Unrot 4b` `KL = 1.51e-1` -> `Rot 3b LM` `KL = 4.77e-2` (`std = 0.300`) -> `Rot 3b + 1b QJL` `KL = 3.13e-2` (`std = 0.225`, `1.52×` vs 3b) -> **`Rot 4b LM` `KL = 1.42e-2` (`std = 0.160`, `2.21×` lower KL & `1.40×` lower std than `3b + 1b QJL`)**, `out_relL2 = 0.102` vs `0.153`.
  - **Moderate (`L = 2,048, sigma_s ~ 1.3`):** `Unrot 4b` `KL = 2.94e-1` -> `Rot 3b LM` `KL = 1.09e-1` (`std = 0.406`) -> `Rot 3b + 1b QJL` `KL = 5.44e-2` (`std = 0.305`) -> **`Rot 4b LM` `KL = 3.86e-2` (`std = 0.213`, `1.41×` lower KL & `1.43×` lower std)**.
  - **Peaked (`L = 8,192, sigma_s ~ 1.8`):** `Unrot 4b` `KL = 8.15e-1` -> `Rot 3b LM` `KL = 2.99e-1` (`std = 0.623`) -> `Rot 3b + 1b QJL` `KL = 1.54e-1` (`std = 0.469`, `out_relL2 = 0.280`) -> **`Rot 4b LM` `KL = 7.76e-2` (`std = 0.329`, `1.99×` lower KL & `1.43×` lower std, `out_relL2 = 0.242`)**.
  - Measured `std(3b+QJL) / std(4b)` (`1.40×–1.43×`) matches exact Gaussian theory `sqrt(D_3 * (pi/2 - 1) / D_4) = 1.44×`.
  - **Long-context `16K–64K` apples-to-apples `IMMA.16832` KV floor check (`27B` decoder):** on the identical `IMMA.16832` verify kernel, `K5V4` (`>= 4b` `V`) maintained coherent output (`16K`: `pos1 = 92.0%`, `max8g = 2`), whereas `K4V3` (`3b` `V`) suffered hallucinations at `16K` and a hard repetition loop (`max8g = 64`) + refusal at `64K` despite fast raw throughput (`193.9 tok/s`).
  - **Falsifier:** Compare candidate KV codecs at equal bits-per-element on `softmax_KL`, `out_relL2`, and `2K–8K` perplexity; if a residual sketch fails to beat pure rotated scalar quantization at the same total bit width, drop the sketch and allocate the bit directly to the quantizer.

## Pitfalls
- **Unnormalized QJL projection scale bug:** Forgetting the `1/sqrt(D)` attention factor or mis-scaling `S_qjl` inflates residual logit noise by `sqrt(D)` (`11.3×` at `D = 128`) and causes catastrophic softmax blowup (`KL > 0.5`).
- Evaluating a KV quantizer only by mean dot-product bias (`E[hat_s - s] ≈ 0`) ignores variance scaling (`1.44×` higher std on `3b + 1b QJL` vs `4b LM`).
- Rotating `K` without applying the exact same orthogonal rotation `R` to `Q` (after RoPE, not before non-commuting RoPE) silently breaks dot-product invariance.
