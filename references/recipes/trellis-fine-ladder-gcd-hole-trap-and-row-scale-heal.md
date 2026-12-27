# `trellis-fine-ladder-gcd-hole-trap-and-row-scale-heal`

- **Op:** `gemm.quant`
- **Bottleneck:** `quant-quality`
- **Backend:** `any`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** In two-plane modular/planar integer quantizers (`q = sc * base + delta * fine`), non-coprime parameters (`gcd(sc, delta) > 1`) collapse distinct levels and lose `5.0–9.8 dB` SQNR at identical bitwidth; enforce `gcd(sc, delta) == 1`, verify SQNR claims against Shannon's `6.0206 * R dB` Gaussian ceiling, and apply zero-byte closed-form `row_scale_heal` on calibration activations to cut disjoint-holdout MSE by `3.4%–19.8%` (`-38%` on 4-bit 2D VQ).

## Mechanism & Math
1. **Non-coprime `(sc, delta)` lattice hole trap:**
   When reconstructing a weight from a base plane $b \in [0, B-1]$ and fine refinement plane $f \in [0, F-1]$ via $q = \text{sc}\cdot b + \delta\cdot f$, every reachable value is a multiple of $g = \gcd(\text{sc}, \delta)$. Whenever $g > 1$, fraction $(g-1)/g$ of integer grid points are structurally unreachable, leaving periodic "holes" and duplicate combinations that waste bit budget and degrade SQNR below a lower-bitrate coprime lattice.
2. **Shannon Gaussian Rate-Distortion Sanity Ceiling:**
   After randomized Hadamard / orthogonal incoherence rotation (QuIP#, QTIP, EXL3), LLM weights follow an approximately i.i.d. standard Gaussian distribution $\mathcal{N}(0, 1)$. Information theory bounds achievable SQNR at bitrate $R$ bits/weight by:
   $$\text{SQNR}_{\max}(R) = 10 \log_{10}\!\left(2^{2R}\right) \approx 6.0206 \cdot R \text{ dB}.$$
   Specifically: `2.0b <= 12.04 dB`, `2.5b <= 15.05 dB`, `3.0b <= 18.06 dB`, `4.0b <= 24.08 dB`, `5.0b <= 30.10 dB`, `6.0b <= 36.12 dB`. Any spec or benchmark claiming higher SQNR on i.i.d. Gaussian weights (e.g. `19/26/34/40 dB` at `3/4/5/6 bpw`) is mathematically impossible and indicates a measurement bug or non-Gaussian target.
3. **Zero-byte `row_scale_heal` (activation-weighted per-row scalar refit):**
   Weight-only absmax or MSE quantization systematically biases output magnitude under correlated outlier activations $X_{\text{cal}}$. Refitting each output row's existing scale $s_i \leftarrow \alpha_i^* s_i$ via closed-form least squares on calibration activations:
   $$\alpha_i^* = \frac{\langle X_{\text{cal}} w_i,\; X_{\text{cal}} \hat{w}_i \rangle}{\|X_{\text{cal}} \hat{w}_i\|_2^2}$$
   adds **0 bytes** to storage and **0 instructions** at inference time (folded directly into the row scale), while eliminating systematic shrinkage bias across disjoint holdout data.
4. **Offline MoE Viterbi/LDLQ batching:**
   Quantizing small MoE experts one matrix at a time (e.g., `down_proj` with `48` tiles) leaves `>50%` of SMs idle on consumer GPUs. Batching `8` experts per GPU launch and trimming Viterbi beam width from `keep=512` to `keep=64..128` cuts offline quantization time by `2.5x–8x` with negligible SQNR change.

## Actionable Rule
1. Assert `math.gcd(sc, delta) == 1` statically in every two-plane / split-lattice quantizer config table; reject any non-coprime pair such as `(4, 2)` or `(8, 4)` in favor of coprime pairs such as `(2, 5)`, `(4, 3)`, or `(8, 5)`.
2. Gate every new quantizer's synthetic Gaussian validation against `SQNR <= 6.0206 * R dB` (and track the gap to Shannon as the true efficiency metric).
3. Run closed-form `row_scale_heal` on calibration activations after rounding/LDLQ, fold $\alpha_i^*$ into the stored per-row scale, and verify MSE improvement on a **strictly disjoint** holdout activation set.
4. Batch `>= 8` MoE experts per offline CUDA encoding launch with `keep=64..128` to saturate SMs during quantization.

## Verification & Falsifier
- **Independent FP64 verification (`N=200,000` $\mathcal{N}(0,1)$ samples & correlated outlier activations on disjoint holdout):**
  - `f=5 (sc=4, delta=2, gcd=2)`: only `46/256` unique levels -> **`26.74 dB`** vs coprime `(sc=4, delta=3, gcd=1)`: `100/256` unique -> **`33.15 dB` (`+6.41 dB`)** and `(sc=2, delta=5, gcd=1)`: `102/256` -> **`33.17 dB` (`+6.43 dB`)**.
  - `f=5 (sc=8, delta=4, gcd=4)`: `46` unique (`26.74 dB`) vs `(sc=8, delta=5, gcd=1)`: `168` unique -> **`36.50 dB` (`+9.76 dB`)**.
  - `f=6 (sc=4, delta=2, gcd=2)`: `78` unique (`30.97 dB`) vs `(sc=4, delta=3, gcd=1)`: `164` unique -> **`35.93 dB` (`+4.96 dB`)**.
  - `row_scale_heal` on correlated outlier activations (`512` calib -> `512` disjoint holdout): holdout MSE dropped **`0.8015x` (`-19.8%`)** at 2-bit, **`0.8940x` (`-10.6%`)** at 3-bit, **`0.9659x` (`-3.4%`)** at 4-bit (and `0.618x` on 4-bit 2D VQ real LLM weights).
- **Falsifier:** If `row_scale_heal` fitted on `X_cal` increases MSE or perplexity on a disjoint holdout prompt set (e.g., too few calibration samples `< 64` causing variance), clamp $\alpha_i^* \in [0.85, 1.15]$ or increase calibration token count.

## Pitfalls
- Evaluating `row_scale_heal` on the same calibration tokens used to compute $\alpha_i^*$ overestimates gain; always verify on a disjoint holdout split.
- Tuning `sc` and `delta` as powers of two (`4, 2` or `8, 4`) for convenient bit-shifts silently destroys half to three-quarters of the quantization grid.
